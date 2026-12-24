"""Sauber-Modus: KI-Inpainting nur im gepolsterten Ausschnitt um das Logo.

Ablauf:
1. ROI = Bounding-Box aller Masken + Kontext-Rand, auf ein Vielfaches von 16/8 px gerundet.
2. Backend (ProPainter für zeitlich konsistentes Video-Inpainting, LaMa für Einzelbilder,
   OpenCV als sofortiger Fallback) füllt die Crop-Sequenz in VRAM-schonenden Blöcken.
3. Gefederte Alpha-Maske blendet das Ergebnis nahtlos in das unveränderte Vollbild zurück.
"""
from __future__ import annotations

import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional, Protocol, Sequence

import cv2
import numpy as np
import scipy.ndimage
from PIL import Image

from src.core import video_io

Rect = tuple[int, int, int, int]  # x, y, w, h

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROPAINTER_DIR = PROJECT_ROOT / "third_party" / "ProPainter"
DEFAULT_WEIGHTS_DIR = PROJECT_ROOT / "weights"
REQUIRED_WEIGHTS = (
    "ProPainter.pth",
    "recurrent_flow_completion.pth",
    "raft-things.pth",
)


@dataclass
class Roi:
    x: int
    y: int
    w: int
    h: int

    def slice(self, img: np.ndarray) -> np.ndarray:
        return img[self.y:self.y + self.h, self.x:self.x + self.w]


def build_mask(shape: tuple[int, int], rects: Sequence[Rect], dilate: int = 3) -> np.ndarray:
    mask = np.zeros(shape, np.uint8)
    for x, y, w, h in rects:
        mask[max(0, y):y + h, max(0, x):x + w] = 255
    if dilate:
        mask = cv2.dilate(mask, np.ones((dilate * 2 + 1,) * 2, np.uint8))
    return mask


def _round_up_multiple(val: int, mult: int, limit: int) -> int:
    if limit < mult:
        return max(8, limit - (limit % 8)) if limit >= 8 else limit
    rounded = ((val + mult - 1) // mult) * mult
    max_aligned = (limit // mult) * mult
    return min(rounded, max_aligned)


def compute_roi(
    frame_shape: tuple[int, ...],
    rects: Sequence[Rect],
    pad: int = 48,
    context_scale: float = 1.0,
    min_size: int = 256,
    max_size: int = 512,
    align: int = 16,
) -> Roi:
    """Berechnet den gepolsterten Crop-Ausschnitt um alle Masken (Vielfaches von 16/8 px)."""
    fh, fw = frame_shape[:2]
    x0 = min(r[0] for r in rects)
    y0 = min(r[1] for r in rects)
    x1 = max(r[0] + r[2] for r in rects)
    y1 = max(r[1] + r[3] for r in rects)
    bw, bh = max(1, x1 - x0), max(1, y1 - y0)
    cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0

    margin_x = max(pad, int(bw * context_scale))
    margin_y = max(pad, int(bh * context_scale))
    req_w = max(min_size, bw + 2 * margin_x)
    req_h = max(min_size, bh + 2 * margin_y)
    cap_w = max(max_size, bw + 2 * pad)
    cap_h = max(max_size, bh + 2 * pad)
    size_w = _round_up_multiple(min(req_w, cap_w, fw), align, fw)
    size_h = _round_up_multiple(min(req_h, cap_h, fh), align, fh)

    x = int(np.clip(round(cx - size_w / 2.0), 0, max(0, fw - size_w)))
    y = int(np.clip(round(cy - size_h / 2.0), 0, max(0, fh - size_h)))
    return Roi(x, y, size_w, size_h)


def feather_alpha(mask: np.ndarray, radius: int = 12) -> np.ndarray:
    """Weiche Alpha-Maske (0..1) für nahtloses Zurückblenden ohne sichtbare Crop-Kanten."""
    grown = cv2.dilate(mask, np.ones((radius, radius), np.uint8))
    k = radius * 2 + 1
    alpha = cv2.GaussianBlur(grown.astype(np.float32) / 255.0, (k, k), 0)
    h, w = mask.shape[:2]
    border = min(radius, h // 4, w // 4)
    if border > 1:
        ramp = np.linspace(0.0, 1.0, border, dtype=np.float32)
        wx = np.ones(w, dtype=np.float32)
        wy = np.ones(h, dtype=np.float32)
        wx[:border] = ramp
        wx[-border:] = ramp[::-1]
        wy[:border] = ramp
        wy[-border:] = ramp[::-1]
        if not np.any(mask[0, :] > 0):
            alpha[:border, :] *= wy[:border, None]
        if not np.any(mask[-1, :] > 0):
            alpha[-border:, :] *= wy[-border:, None]
        if not np.any(mask[:, 0] > 0):
            alpha[:, :border] *= wx[None, :border]
        if not np.any(mask[:, -1] > 0):
            alpha[:, -border:] *= wx[None, -border:]
    return np.clip(alpha, 0.0, 1.0)[..., None]


class InpaintBackend(Protocol):
    name: str

    def inpaint(
        self,
        crops: list[np.ndarray],
        masks: list[np.ndarray],
        should_cancel: Optional[Callable[[], bool]] = None,
        on_step: Optional[Callable[[float], None]] = None,
    ) -> list[np.ndarray]:
        ...

    def close(self) -> None:
        ...


class OpenCVBackend:
    """Sofort nutzbarer Fallback ohne GPU (Telea oder Navier-Stokes)."""

    def __init__(self, method: str = "telea", radius: int = 5) -> None:
        self.name = f"OpenCV ({method})"
        self.flag = cv2.INPAINT_TELEA if method == "telea" else cv2.INPAINT_NS
        self.radius = radius

    def inpaint(
        self,
        crops: list[np.ndarray],
        masks: list[np.ndarray],
        should_cancel: Optional[Callable[[], bool]] = None,
        on_step: Optional[Callable[[float], None]] = None,
    ) -> list[np.ndarray]:
        out: list[np.ndarray] = []
        n = max(len(crops), 1)
        for i, (c, m) in enumerate(zip(crops, masks)):
            if should_cancel and should_cancel():
                break
            out.append(cv2.inpaint(c, m, self.radius, self.flag))
            if on_step:
                on_step((i + 1) / n)
        return out

    def close(self) -> None:
        pass


class LamaBackend:
    """LaMa über simple-lama-inpainting (Einzelbild, GPU). Wird erst bei Bedarf geladen."""

    name = "LaMa"

    def __init__(self) -> None:
        from simple_lama_inpainting import SimpleLama  # type: ignore
        self._model = SimpleLama()

    def inpaint(
        self,
        crops: list[np.ndarray],
        masks: list[np.ndarray],
        should_cancel: Optional[Callable[[], bool]] = None,
        on_step: Optional[Callable[[float], None]] = None,
    ) -> list[np.ndarray]:
        out: list[np.ndarray] = []
        n = max(len(crops), 1)
        for i, (c, m) in enumerate(zip(crops, masks)):
            if should_cancel and should_cancel():
                break
            res = self._model(Image.fromarray(cv2.cvtColor(c, cv2.COLOR_BGR2RGB)), Image.fromarray(m))
            arr = cv2.cvtColor(np.array(res), cv2.COLOR_RGB2BGR)
            out.append(cv2.resize(arr, (c.shape[1], c.shape[0])))
            if on_step:
                on_step((i + 1) / n)
        return out

    def close(self) -> None:
        self._model = None


def resolve_weights_dir(weights_dir: Optional[Path] = None) -> Optional[Path]:
    """Sucht das Verzeichnis mit allen drei ProPainter-Gewichtsdateien."""
    candidates = [weights_dir] if weights_dir else [DEFAULT_WEIGHTS_DIR, PROPAINTER_DIR / "weights"]
    for cand in candidates:
        if cand and all((cand / fname).is_file() and (cand / fname).stat().st_size > 0 for fname in REQUIRED_WEIGHTS):
            return cand
    return None


def propainter_available(weights_dir: Optional[Path] = None) -> bool:
    """Prüft ohne GPU-Zugriff, ob ProPainter-Quellcode und alle Gewichte vorhanden sind."""
    return (PROPAINTER_DIR / "model" / "propainter.py").is_file() and resolve_weights_dir(weights_dir) is not None


def _get_ref_index(
    mid_neighbor_id: int,
    neighbor_ids: list[int],
    length: int,
    ref_stride: int = 10,
    ref_num: int = -1,
) -> list[int]:
    ref_index: list[int] = []
    if ref_num == -1:
        for i in range(0, length, ref_stride):
            if i not in neighbor_ids:
                ref_index.append(i)
    else:
        start_idx = max(0, mid_neighbor_id - ref_stride * (ref_num // 2))
        end_idx = min(length, mid_neighbor_id + ref_stride * (ref_num // 2))
        for i in range(start_idx, end_idx, ref_stride):
            if i not in neighbor_ids:
                if len(ref_index) > ref_num:
                    break
                ref_index.append(i)
    return ref_index


class ProPainterBackend:
    """Zeitlich konsistentes Video-Inpainting über ProPainter (optimiert für 8 GB VRAM).

    Standardwerte für RTX 3070 Ti (8 GB VRAM):
    - fp16=True (auf CUDA; RAFT läuft intern in fp32 für stabile Flussberechnung)
    - subvideo_length=50
    - neighbor_length=10
    - ref_stride=10
    - torch.cuda.empty_cache() zwischen Teilblöcken
    """

    def __init__(
        self,
        weights_dir: Optional[Path] = None,
        fp16: bool = False,
        subvideo_length: int = 50,
        neighbor_length: int = 10,
        ref_stride: int = 10,
        raft_iter: int = 20,
        mask_dilation: int = 4,
        flow_mask_dilation: int = 8,
        device: Optional[str] = None,
    ) -> None:
        if not (PROPAINTER_DIR / "model" / "propainter.py").is_file():
            raise FileNotFoundError(
                f"ProPainter nicht gefunden unter {PROPAINTER_DIR}. Bitte setup_env.ps1 ausführen."
            )
        resolved = resolve_weights_dir(weights_dir)
        if resolved is None:
            raise FileNotFoundError(
                f"ProPainter-Gewichte fehlen in {DEFAULT_WEIGHTS_DIR} ({', '.join(REQUIRED_WEIGHTS)})."
            )
        self.weights_dir = resolved
        self.fp16 = fp16
        self.subvideo_length = max(10, subvideo_length)
        self.neighbor_length = max(4, neighbor_length)
        self.ref_stride = max(2, ref_stride)
        self.raft_iter = raft_iter
        self.mask_dilation = mask_dilation
        self.flow_mask_dilation = flow_mask_dilation
        self._requested_device = device

        self._loaded = False
        self._torch = None
        self._device = None
        self._use_half = False
        self._to_tensors = None
        self._fix_raft = None
        self._fix_flow_complete = None
        self._model = None
        self.name = "ProPainter"

    def _ensure_loaded(self) -> None:
        if self._loaded:
            return
        pp_path = str(PROPAINTER_DIR)
        if pp_path not in sys.path:
            sys.path.insert(0, pp_path)

        import torch  # type: ignore
        from core.utils import to_tensors  # type: ignore
        from model.modules.flow_comp_raft import RAFT_bi  # type: ignore
        from model.propainter import InpaintGenerator  # type: ignore
        from model.recurrent_flow_completion import RecurrentFlowCompleteNet  # type: ignore

        dev = torch.device(self._requested_device) if self._requested_device else torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        use_half = bool(self.fp16 and dev.type == "cuda")

        raft_path = str(self.weights_dir / "raft-things.pth")
        flow_path = str(self.weights_dir / "recurrent_flow_completion.pth")
        pp_weights = str(self.weights_dir / "ProPainter.pth")

        fix_raft = RAFT_bi(raft_path, dev)

        fix_flow_complete = RecurrentFlowCompleteNet(flow_path)
        for p in fix_flow_complete.parameters():
            p.requires_grad = False
        fix_flow_complete.to(dev).eval()

        model = InpaintGenerator(model_path=pp_weights).to(dev).eval()

        if use_half:
            fix_flow_complete = fix_flow_complete.half()
            model = model.half()

        self._torch = torch
        self._device = dev
        self._use_half = use_half
        self._to_tensors = to_tensors
        self._fix_raft = fix_raft
        self._fix_flow_complete = fix_flow_complete
        self._model = model
        self._loaded = True
        self.name = f"ProPainter ({'CUDA FP16' if use_half else dev.type.upper()})"

    def _empty_cache(self) -> None:
        if self._torch is not None and self._device is not None and self._device.type == "cuda":
            self._torch.cuda.empty_cache()

    def inpaint(
        self,
        crops: list[np.ndarray],
        masks: list[np.ndarray],
        should_cancel: Optional[Callable[[], bool]] = None,
        on_step: Optional[Callable[[float], None]] = None,
    ) -> list[np.ndarray]:
        if not crops:
            return []
        self._ensure_loaded()
        torch = self._torch
        device = self._device
        assert torch is not None and device is not None

        single_frame = len(crops) == 1
        work_crops = [crops[0], crops[0]] if single_frame else crops
        work_masks = [masks[0], masks[0]] if single_frame else masks

        orig_h, orig_w = work_crops[0].shape[:2]
        proc_w = max(8, orig_w - (orig_w % 8))
        proc_h = max(8, orig_h - (orig_h % 8))
        needs_resize = (proc_w != orig_w) or (proc_h != orig_h)

        pil_frames: list[Image.Image] = []
        ori_frames_rgb: list[np.ndarray] = []
        flow_masks_pil: list[Image.Image] = []
        masks_dilated_pil: list[Image.Image] = []

        for c, m in zip(work_crops, work_masks):
            rgb = cv2.cvtColor(c, cv2.COLOR_BGR2RGB)
            if needs_resize:
                rgb = cv2.resize(rgb, (proc_w, proc_h), interpolation=cv2.INTER_AREA)
                m_proc = cv2.resize(m, (proc_w, proc_h), interpolation=cv2.INTER_NEAREST)
            else:
                m_proc = m
            pil_frames.append(Image.fromarray(rgb))
            ori_frames_rgb.append(rgb.astype(np.uint8))

            m_bin = (m_proc > 127).astype(np.uint8)
            if self.flow_mask_dilation > 0:
                fm = scipy.ndimage.binary_dilation(m_bin, iterations=self.flow_mask_dilation).astype(np.uint8)
            else:
                fm = m_bin
            flow_masks_pil.append(Image.fromarray(fm * 255))

            if self.mask_dilation > 0:
                dm = scipy.ndimage.binary_dilation(m_bin, iterations=self.mask_dilation).astype(np.uint8)
            else:
                dm = m_bin
            masks_dilated_pil.append(Image.fromarray(dm * 255))

        frames = self._to_tensors()(pil_frames).unsqueeze(0) * 2 - 1
        flow_masks = self._to_tensors()(flow_masks_pil).unsqueeze(0)
        masks_dilated = self._to_tensors()(masks_dilated_pil).unsqueeze(0)
        frames = frames.to(device)
        flow_masks = flow_masks.to(device)
        masks_dilated = masks_dilated.to(device)

        video_length = frames.size(1)
        h, w = proc_h, proc_w

        with torch.no_grad():
            if w <= 640:
                short_clip_len = 12
            elif w <= 720:
                short_clip_len = 8
            elif w <= 1280:
                short_clip_len = 4
            else:
                short_clip_len = 2

            if video_length > short_clip_len:
                gt_flows_f_list, gt_flows_b_list = [], []
                for f in range(0, video_length, short_clip_len):
                    if should_cancel and should_cancel():
                        self._empty_cache()
                        return []
                    end_f = min(video_length, f + short_clip_len)
                    if f == 0:
                        flows_f, flows_b = self._fix_raft(frames[:, f:end_f], iters=self.raft_iter)
                    else:
                        flows_f, flows_b = self._fix_raft(frames[:, f - 1:end_f], iters=self.raft_iter)
                    gt_flows_f_list.append(flows_f)
                    gt_flows_b_list.append(flows_b)
                    self._empty_cache()
                gt_flows_bi = (torch.cat(gt_flows_f_list, dim=1), torch.cat(gt_flows_b_list, dim=1))
            else:
                gt_flows_bi = self._fix_raft(frames, iters=self.raft_iter)
                self._empty_cache()

            if on_step:
                on_step(0.25)

            max_flow = float(max(w, h))
            gt_flows_bi = (
                torch.nan_to_num(gt_flows_bi[0], nan=0.0, posinf=0.0, neginf=0.0).clamp(-max_flow, max_flow),
                torch.nan_to_num(gt_flows_bi[1], nan=0.0, posinf=0.0, neginf=0.0).clamp(-max_flow, max_flow),
            )

            if self._use_half:
                frames = frames.half()
                flow_masks = flow_masks.half()
                masks_dilated = masks_dilated.half()
                gt_flows_bi = (gt_flows_bi[0].half(), gt_flows_bi[1].half())

            flow_length = gt_flows_bi[0].size(1)
            if flow_length > self.subvideo_length:
                pred_flows_f, pred_flows_b = [], []
                pad_len = 5
                for f in range(0, flow_length, self.subvideo_length):
                    if should_cancel and should_cancel():
                        self._empty_cache()
                        return []
                    s_f = max(0, f - pad_len)
                    e_f = min(flow_length, f + self.subvideo_length + pad_len)
                    pad_len_s = max(0, f) - s_f
                    pad_len_e = e_f - min(flow_length, f + self.subvideo_length)
                    pred_sub, _ = self._fix_flow_complete.forward_bidirect_flow(
                        (gt_flows_bi[0][:, s_f:e_f], gt_flows_bi[1][:, s_f:e_f]),
                        flow_masks[:, s_f:e_f + 1],
                    )
                    pred_sub = self._fix_flow_complete.combine_flow(
                        (gt_flows_bi[0][:, s_f:e_f], gt_flows_bi[1][:, s_f:e_f]),
                        pred_sub,
                        flow_masks[:, s_f:e_f + 1],
                    )
                    pred_flows_f.append(pred_sub[0][:, pad_len_s:e_f - s_f - pad_len_e])
                    pred_flows_b.append(pred_sub[1][:, pad_len_s:e_f - s_f - pad_len_e])
                    self._empty_cache()
                pred_flows_bi = (torch.cat(pred_flows_f, dim=1), torch.cat(pred_flows_b, dim=1))
            else:
                pred_flows_bi, _ = self._fix_flow_complete.forward_bidirect_flow(gt_flows_bi, flow_masks)
                pred_flows_bi = self._fix_flow_complete.combine_flow(gt_flows_bi, pred_flows_bi, flow_masks)
                self._empty_cache()

            if on_step:
                on_step(0.45)

            pred_flows_bi = (
                torch.nan_to_num(pred_flows_bi[0], nan=0.0, posinf=0.0, neginf=0.0).clamp(-max_flow, max_flow),
                torch.nan_to_num(pred_flows_bi[1], nan=0.0, posinf=0.0, neginf=0.0).clamp(-max_flow, max_flow),
            )
            masked_frames = frames * (1 - masks_dilated)
            sub_img_prop = min(100, self.subvideo_length)
            if video_length > sub_img_prop:
                updated_frames_list, updated_masks_list = [], []
                pad_len = 10
                for f in range(0, video_length, sub_img_prop):
                    if should_cancel and should_cancel():
                        self._empty_cache()
                        return []
                    s_f = max(0, f - pad_len)
                    e_f = min(video_length, f + sub_img_prop + pad_len)
                    pad_len_s = max(0, f) - s_f
                    pad_len_e = e_f - min(video_length, f + sub_img_prop)
                    b, t, _, _, _ = masks_dilated[:, s_f:e_f].size()
                    pf_sub = (pred_flows_bi[0][:, s_f:e_f - 1], pred_flows_bi[1][:, s_f:e_f - 1])
                    prop_imgs_sub, upd_local_sub = self._model.img_propagation(
                        masked_frames[:, s_f:e_f], pf_sub, masks_dilated[:, s_f:e_f], "nearest"
                    )
                    upd_f_sub = (
                        frames[:, s_f:e_f] * (1 - masks_dilated[:, s_f:e_f])
                        + prop_imgs_sub.view(b, t, 3, h, w) * masks_dilated[:, s_f:e_f]
                    )
                    upd_m_sub = upd_local_sub.view(b, t, 1, h, w)
                    updated_frames_list.append(upd_f_sub[:, pad_len_s:e_f - s_f - pad_len_e])
                    updated_masks_list.append(upd_m_sub[:, pad_len_s:e_f - s_f - pad_len_e])
                    self._empty_cache()
                updated_frames = torch.cat(updated_frames_list, dim=1)
                updated_masks = torch.cat(updated_masks_list, dim=1)
            else:
                b, t, _, _, _ = masks_dilated.size()
                prop_imgs, upd_local = self._model.img_propagation(
                    masked_frames, pred_flows_bi, masks_dilated, "nearest"
                )
                updated_frames = frames * (1 - masks_dilated) + prop_imgs.view(b, t, 3, h, w) * masks_dilated
                updated_masks = upd_local.view(b, t, 1, h, w)
                self._empty_cache()

            if on_step:
                on_step(0.60)

            comp_frames: list[Optional[np.ndarray]] = [None] * video_length
            neighbor_stride = max(1, self.neighbor_length // 2)
            ref_num = self.subvideo_length // self.ref_stride if video_length > self.subvideo_length else -1
            steps = list(range(0, video_length, neighbor_stride))
            n_steps = max(len(steps), 1)

            for step_i, f in enumerate(steps):
                if should_cancel and should_cancel():
                    self._empty_cache()
                    return []
                neighbor_ids = list(range(max(0, f - neighbor_stride), min(video_length, f + neighbor_stride + 1)))
                ref_ids = _get_ref_index(f, neighbor_ids, video_length, self.ref_stride, ref_num)
                sel_imgs = updated_frames[:, neighbor_ids + ref_ids, :, :, :]
                sel_masks = masks_dilated[:, neighbor_ids + ref_ids, :, :, :]
                sel_upd_masks = updated_masks[:, neighbor_ids + ref_ids, :, :, :]
                sel_flows = (
                    pred_flows_bi[0][:, neighbor_ids[:-1], :, :, :],
                    pred_flows_bi[1][:, neighbor_ids[:-1], :, :, :],
                )
                l_t = len(neighbor_ids)
                pred_img = self._model(sel_imgs, sel_flows, sel_masks, sel_upd_masks, l_t)
                pred_img = pred_img.view(-1, 3, h, w)
                pred_img = (pred_img + 1) / 2
                pred_np = np.clip(pred_img.float().cpu().permute(0, 2, 3, 1).numpy() * 255.0, 0, 255)
                bin_masks = masks_dilated[0, neighbor_ids, :, :, :].float().cpu().permute(0, 2, 3, 1).numpy().astype(np.uint8)

                for i, idx in enumerate(neighbor_ids):
                    img = pred_np[i].astype(np.uint8) * bin_masks[i] + ori_frames_rgb[idx] * (1 - bin_masks[i])
                    if comp_frames[idx] is None:
                        comp_frames[idx] = img
                    else:
                        comp_frames[idx] = (
                            comp_frames[idx].astype(np.float32) * 0.5 + img.astype(np.float32) * 0.5
                        ).astype(np.uint8)

                if on_step:
                    on_step(0.60 + 0.40 * ((step_i + 1) / n_steps))

            self._empty_cache()

        out_bgr: list[np.ndarray] = []
        limit = 1 if single_frame else video_length
        for idx in range(limit):
            rgb_out = comp_frames[idx] if comp_frames[idx] is not None else ori_frames_rgb[idx]
            if needs_resize:
                rgb_out = cv2.resize(rgb_out, (orig_w, orig_h), interpolation=cv2.INTER_CUBIC)
            out_bgr.append(cv2.cvtColor(rgb_out, cv2.COLOR_RGB2BGR))
        return out_bgr

    def close(self) -> None:
        self._fix_raft = None
        self._fix_flow_complete = None
        self._model = None
        self._loaded = False
        self._empty_cache()


def get_backend(preferred: str = "auto", **kwargs) -> InpaintBackend:
    if preferred in ("auto", "propainter"):
        if propainter_available():
            try:
                return ProPainterBackend(**kwargs)
            except Exception:
                if preferred == "propainter":
                    raise
        elif preferred == "propainter":
            raise FileNotFoundError("ProPainter oder Gewichtsdateien nicht gefunden.")
    if preferred in ("auto", "lama"):
        try:
            return LamaBackend()
        except Exception:
            if preferred == "lama":
                raise
    return OpenCVBackend()


class CropInpainter:
    def __init__(
        self,
        rects: Sequence[Rect],
        frame_shape: tuple[int, ...],
        backend: InpaintBackend | None = None,
        pad: int = 48,
        context_scale: float = 1.0,
    ) -> None:
        self.rects = list(rects)
        self.backend = backend or OpenCVBackend()
        self.roi = compute_roi(frame_shape, self.rects, pad=pad, context_scale=context_scale)
        full = build_mask(frame_shape[:2], self.rects)
        self.mask = self.roi.slice(full).copy()
        self.alpha = feather_alpha(self.mask)

    def process_batch(
        self,
        frames: list[np.ndarray],
        should_cancel: Optional[Callable[[], bool]] = None,
        on_step: Optional[Callable[[float], None]] = None,
    ) -> list[np.ndarray]:
        if not frames:
            return []
        crops = [self.roi.slice(f).copy() for f in frames]
        filled = self.backend.inpaint(
            crops,
            [self.mask] * len(crops),
            should_cancel=should_cancel,
            on_step=on_step,
        )
        if not filled:
            return []
        out: list[np.ndarray] = []
        r = self.roi
        for f, crop, fill in zip(frames, crops, filled):
            res = f.copy()
            blended = crop.astype(np.float32) * (1.0 - self.alpha) + fill.astype(np.float32) * self.alpha
            res[r.y:r.y + r.h, r.x:r.x + r.w] = np.clip(blended, 0, 255).astype(np.uint8)
            out.append(res)
        return out

    def process_frame(self, frame: np.ndarray) -> np.ndarray:
        return self.process_batch([frame])[0]

    def close(self) -> None:
        self.backend.close()


def run_ai_inpaint(
    src: str | Path,
    dst: str | Path,
    rects: Sequence[Rect],
    info: Optional[video_io.VideoInfo] = None,
    use_nvenc: bool = False,
    backend_name: str = "auto",
    chunk_size: int = 50,
    on_progress: Optional[Callable[[float, float, float], None]] = None,
    should_cancel: Optional[Callable[[], bool]] = None,
) -> str:
    """Verarbeitet ein komplettes Video im KI-Crop-Modus und erhält Original-Audio, Auflösung und FPS."""
    vinfo = info or video_io.probe(src)
    backend = get_backend(backend_name, subvideo_length=chunk_size) if backend_name in ("auto", "propainter") else get_backend(backend_name)
    inp = CropInpainter(rects, (vinfo.height, vinfo.width, 3), backend=backend)
    reader = video_io.FrameReader(src)
    writer = video_io.open_ffmpeg_writer(
        dst,
        vinfo.width,
        vinfo.height,
        vinfo.fps,
        audio_source=src if vinfo.has_audio else None,
        use_nvenc=use_nvenc,
    )
    assert writer.stdin is not None
    total = max(vinfo.frame_count, 1)
    t0 = time.time()
    done = 0
    batch: list[np.ndarray] = []
    cancelled = False

    def _flush(frames_chunk: list[np.ndarray]) -> None:
        nonlocal done, cancelled
        if not frames_chunk:
            return
        chunk_len = len(frames_chunk)

        def _chunk_step(sub_frac: float) -> None:
            if on_progress:
                eff = min(total, done + chunk_len * sub_frac)
                fps = eff / max(time.time() - t0, 1e-3)
                eta = max(0.0, (total - eff) / max(fps, 1e-3))
                on_progress(min(0.99, eff / total), fps, eta)

        processed = inp.process_batch(frames_chunk, should_cancel=should_cancel, on_step=_chunk_step)
        if should_cancel and should_cancel():
            cancelled = True
            return
        for f in processed:
            writer.stdin.write(f.tobytes())
        done += len(processed)
        if on_progress:
            fps = done / max(time.time() - t0, 1e-3)
            eta = max(0.0, (total - done) / max(fps, 1e-3))
            on_progress(min(1.0, done / total), fps, eta)

    try:
        for frame in reader.iter_frames():
            if should_cancel and should_cancel():
                cancelled = True
                break
            batch.append(frame)
            if len(batch) >= chunk_size:
                _flush(batch)
                batch = []
                if cancelled:
                    break
        if batch and not cancelled:
            _flush(batch)
    finally:
        try:
            writer.stdin.close()
        except Exception:
            pass
        rc = writer.wait()
        stderr_txt = writer.stderr.read().decode("utf-8", errors="replace").strip() if writer.stderr else ""
        reader.close()
        inp.close()

    if not cancelled and rc != 0:
        raise RuntimeError(f"FFmpeg-Encoder beendet mit Code {rc}: {stderr_txt}")
    return backend.name
