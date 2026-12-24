"""Hauptfenster (deutsch, Dark Mode)."""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from PySide6.QtCore import QPoint, QRect, Qt, QThread, Signal
from PySide6.QtGui import QImage, QPainter, QPen, QColor, QPixmap
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QFileDialog, QHBoxLayout, QLabel, QListWidget, QMainWindow,
    QMessageBox, QProgressBar, QPushButton, QSlider, QVBoxLayout, QWidget, QLineEdit,
)

from src.core import video_io
from src.core.ai_inpainter import CropInpainter, get_backend, propainter_available, run_ai_inpaint
from src.core.detector import detect_logos
from src.core.ffmpeg_delogo import DelogoBox, run_delogo

MODE_FAST = "Schnell: FFmpeg Delogo"
MODE_CLEAN = "Sauber: KI-Inpainting (ProPainter)"


def to_pixmap(frame: np.ndarray) -> QPixmap:
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    h, w, _ = rgb.shape
    return QPixmap.fromImage(QImage(rgb.data, w, h, 3 * w, QImage.Format_RGB888).copy())


class FrameCanvas(QLabel):
    """Zeigt einen Frame und erlaubt das Aufziehen von Masken-Rechtecken."""

    rect_added = Signal(tuple)

    def __init__(self) -> None:
        super().__init__("Video hierher ziehen oder über „Video öffnen“ laden")
        self.setAlignment(Qt.AlignCenter)
        self.setMinimumSize(640, 360)
        self.setStyleSheet("background:#1b1b1f;border:1px solid #333;")
        self.frame: Optional[np.ndarray] = None
        self.rects: list[tuple[int, int, int, int]] = []
        self._start: Optional[QPoint] = None
        self._cur: Optional[QPoint] = None

    def set_frame(self, frame: np.ndarray) -> None:
        self.frame = frame
        self.update()

    def _geom(self) -> tuple[float, int, int]:
        assert self.frame is not None
        fh, fw = self.frame.shape[:2]
        s = min(self.width() / fw, self.height() / fh)
        return s, int((self.width() - fw * s) / 2), int((self.height() - fh * s) / 2)

    def _to_img(self, p: QPoint) -> tuple[int, int]:
        s, ox, oy = self._geom()
        return int((p.x() - ox) / s), int((p.y() - oy) / s)

    def mousePressEvent(self, e) -> None:  # noqa: N802
        if self.frame is not None and e.button() == Qt.LeftButton:
            self._start = self._cur = e.position().toPoint()

    def mouseMoveEvent(self, e) -> None:  # noqa: N802
        if self._start is not None:
            self._cur = e.position().toPoint()
            self.update()

    def mouseReleaseEvent(self, e) -> None:  # noqa: N802
        if self._start is None or self.frame is None:
            return
        (x0, y0), (x1, y1) = self._to_img(self._start), self._to_img(e.position().toPoint())
        self._start = self._cur = None
        fh, fw = self.frame.shape[:2]
        x0, x1 = sorted((max(0, min(fw, x0)), max(0, min(fw, x1))))
        y0, y1 = sorted((max(0, min(fh, y0)), max(0, min(fh, y1))))
        if x1 - x0 > 4 and y1 - y0 > 4:
            r = (x0, y0, x1 - x0, y1 - y0)
            self.rects.append(r)
            self.rect_added.emit(r)
        self.update()

    def paintEvent(self, e) -> None:  # noqa: N802
        if self.frame is None:
            return super().paintEvent(e)
        p = QPainter(self)
        s, ox, oy = self._geom()
        pm = to_pixmap(self.frame)
        p.drawPixmap(QRect(ox, oy, int(pm.width() * s), int(pm.height() * s)), pm)
        p.setPen(QPen(QColor(0, 200, 255), 2))
        for x, y, w, h in self.rects:
            p.drawRect(int(ox + x * s), int(oy + y * s), int(w * s), int(h * s))
        if self._start and self._cur:
            p.setPen(QPen(QColor(255, 180, 0), 2, Qt.DashLine))
            p.drawRect(QRect(self._start, self._cur))
        p.end()


class ExportWorker(QThread):
    progress = Signal(float, float, float)  # Anteil, FPS, ETA
    finished_ok = Signal(str)
    cancelled = Signal()
    failed = Signal(str)

    def __init__(self, info: video_io.VideoInfo, rects: list, out: Path, mode: str, nvenc: bool) -> None:
        super().__init__()
        self.info, self.rects, self.out, self.mode, self.nvenc = info, rects, out, mode, nvenc
        self._cancel = False

    def cancel(self) -> None:
        self._cancel = True

    def run(self) -> None:
        try:
            if self.mode == MODE_FAST:
                boxes = [DelogoBox(*r) for r in self.rects]
                rc = run_delogo(
                    self.info.path,
                    self.out,
                    boxes,
                    self.info.width,
                    self.info.height,
                    self.info.duration,
                    self.nvenc,
                    on_progress=lambda p: self.progress.emit(p.fraction, p.fps, p.eta_seconds),
                    should_cancel=lambda: self._cancel,
                )
                if self._cancel:
                    self.cancelled.emit()
                    return
                if rc != 0:
                    raise RuntimeError(f"FFmpeg beendet mit Code {rc}")
            else:
                run_ai_inpaint(
                    self.info.path,
                    self.out,
                    self.rects,
                    info=self.info,
                    use_nvenc=self.nvenc,
                    backend_name="auto",
                    chunk_size=50,
                    on_progress=lambda frac, fps, eta: self.progress.emit(frac, fps, eta),
                    should_cancel=lambda: self._cancel,
                )
                if self._cancel:
                    self.cancelled.emit()
                    return
            self.finished_ok.emit(str(self.out))
        except Exception as ex:  # noqa: BLE001
            self.failed.emit(str(ex))


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("LogoRemover – Senderlogos entfernen")
        self.resize(1280, 800)
        self.setAcceptDrops(True)
        self.info: Optional[video_io.VideoInfo] = None
        self.reader: Optional[video_io.FrameReader] = None
        self.current: Optional[np.ndarray] = None
        self.worker: Optional[ExportWorker] = None
        self.preview_frame: Optional[np.ndarray] = None

        self.canvas = FrameCanvas()
        self.canvas.rect_added.connect(lambda r: self.mask_list.addItem(self._fmt(r)))
        self.slider = QSlider(Qt.Horizontal)
        self.slider.setEnabled(False)
        self.slider.valueChanged.connect(self.show_frame)
        self.lbl_pos = QLabel("Frame –")

        btn_open = QPushButton("Video öffnen")
        btn_open.clicked.connect(self.open_dialog)
        btn_detect = QPushButton("Logo automatisch erkennen")
        btn_detect.clicked.connect(self.auto_detect)
        self.mask_list = QListWidget()
        btn_del = QPushButton("Maske löschen")
        btn_del.clicked.connect(self.delete_mask)
        btn_clear = QPushButton("Alle Masken entfernen")
        btn_clear.clicked.connect(self.clear_masks)
        self.mode = QComboBox()
        self.mode.addItems([MODE_FAST, MODE_CLEAN])
        self.nvenc = QCheckBox("NVENC (H.264, GPU) verwenden")
        backend_txt = "KI-Backend: ProPainter bereit" if propainter_available() else "KI-Backend: OpenCV-Fallback (Gewichte fehlen)"
        self.lbl_backend = QLabel(backend_txt)
        self.lbl_backend.setStyleSheet("color:#9aa0a6;font-size:11px;")
        self.btn_preview = QPushButton("Vorschau testen (aktueller Frame)")
        self.btn_preview.setCheckable(True)
        self.btn_preview.toggled.connect(self.toggle_preview)
        self.out_edit = QLineEdit()
        btn_out = QPushButton("…")
        btn_out.clicked.connect(self.choose_output)
        self.btn_export = QPushButton("Export starten")
        self.btn_export.clicked.connect(self.start_export)
        self.progress = QProgressBar()
        self.lbl_stats = QLabel("")

        side = QVBoxLayout()
        side.addWidget(btn_open)
        side.addWidget(btn_detect)
        side.addWidget(QLabel("Masken:"))
        side.addWidget(self.mask_list)
        row = QHBoxLayout()
        row.addWidget(btn_del)
        row.addWidget(btn_clear)
        side.addLayout(row)
        side.addWidget(QLabel("Modus:"))
        side.addWidget(self.mode)
        side.addWidget(self.lbl_backend)
        side.addWidget(self.nvenc)
        side.addWidget(self.btn_preview)
        side.addWidget(QLabel("Ausgabedatei:"))
        orow = QHBoxLayout()
        orow.addWidget(self.out_edit)
        orow.addWidget(btn_out)
        side.addLayout(orow)
        side.addWidget(self.btn_export)
        side.addWidget(self.progress)
        side.addWidget(self.lbl_stats)
        side.addStretch()

        left = QVBoxLayout()
        left.addWidget(self.canvas, 1)
        srow = QHBoxLayout()
        srow.addWidget(self.slider, 1)
        srow.addWidget(self.lbl_pos)
        left.addLayout(srow)
        root = QHBoxLayout()
        root.addLayout(left, 3)
        sw = QWidget()
        sw.setLayout(side)
        sw.setFixedWidth(340)
        root.addWidget(sw)
        c = QWidget()
        c.setLayout(root)
        self.setCentralWidget(c)

    @staticmethod
    def _fmt(r: tuple) -> str:
        return f"x={r[0]}, y={r[1]}, {r[2]}×{r[3]}"

    # --- Laden -----------------------------------------------------------
    def dragEnterEvent(self, e) -> None:  # noqa: N802
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dropEvent(self, e) -> None:  # noqa: N802
        urls = e.mimeData().urls()
        if urls:
            self.load_video(urls[0].toLocalFile())

    def open_dialog(self) -> None:
        exts = " ".join(f"*{x}" for x in video_io.VIDEO_EXTENSIONS)
        path, _ = QFileDialog.getOpenFileName(self, "Video öffnen", "", f"Videos ({exts})")
        if path:
            self.load_video(path)

    def load_video(self, path: str) -> None:
        try:
            self.info = video_io.probe(path)
            if self.reader:
                self.reader.close()
            self.reader = video_io.FrameReader(path)
        except Exception as ex:  # noqa: BLE001
            QMessageBox.critical(self, "Fehler", f"Video konnte nicht geladen werden:\n{ex}")
            return
        p = Path(path)
        self.out_edit.setText(str(p.with_name(f"{p.stem}_nologo.mp4")))
        self.slider.setRange(0, max(self.info.frame_count - 1, 0))
        self.slider.setEnabled(True)
        self.clear_masks()
        self.slider.setValue(0)
        self.show_frame(0)

    def show_frame(self, idx: int) -> None:
        if not self.reader:
            return
        f = self.reader.read(idx)
        if f is not None:
            self.current = f
            self.btn_preview.setChecked(False)
            self.canvas.set_frame(f)
            self.lbl_pos.setText(f"Frame {idx}")

    # --- Masken ----------------------------------------------------------
    def auto_detect(self) -> None:
        if not self.reader:
            return
        boxes = detect_logos(self.reader.sample(18))
        if not boxes:
            QMessageBox.information(self, "Erkennung", "Kein statisches Logo gefunden. Bitte manuell markieren.")
            return
        for b in boxes:
            self.canvas.rects.append(b.as_tuple())
            self.mask_list.addItem(self._fmt(b.as_tuple()))
        self.canvas.update()

    def delete_mask(self) -> None:
        row = self.mask_list.currentRow()
        if row >= 0:
            self.mask_list.takeItem(row)
            del self.canvas.rects[row]
            self.canvas.update()

    def clear_masks(self) -> None:
        self.mask_list.clear()
        self.canvas.rects.clear()
        self.canvas.update()

    # --- Vorschau --------------------------------------------------------
    def toggle_preview(self, on: bool) -> None:
        if self.current is None or not self.canvas.rects:
            self.btn_preview.setChecked(False)
            return
        if on:
            inp = CropInpainter(self.canvas.rects, self.current.shape, get_backend("opencv"))
            after = inp.process_frame(self.current)
            self.canvas.set_frame(np.hstack([self.current, after]) if self.current.shape[1] < 1400 else after)
            self.btn_preview.setText("Vorschau beenden (Vorher/Nachher)")
        else:
            self.canvas.set_frame(self.current)
            self.btn_preview.setText("Vorschau testen (aktueller Frame)")

    # --- Export ----------------------------------------------------------
    def choose_output(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "Ausgabe speichern", self.out_edit.text(), "MP4 (*.mp4);;MKV (*.mkv)")
        if path:
            self.out_edit.setText(path)

    def start_export(self) -> None:
        if self.worker and self.worker.isRunning():
            self.worker.cancel()
            self.lbl_stats.setText("Abbruch wird angefordert…")
            return
        if not self.info or not self.canvas.rects:
            QMessageBox.warning(self, "Hinweis", "Bitte zuerst ein Video laden und mindestens eine Maske setzen.")
            return
        self.worker = ExportWorker(
            self.info,
            list(self.canvas.rects),
            Path(self.out_edit.text()),
            self.mode.currentText(),
            self.nvenc.isChecked(),
        )
        self.worker.progress.connect(self._on_progress)
        self.worker.finished_ok.connect(lambda p: self._done(f"Fertig: {p}"))
        self.worker.cancelled.connect(lambda: self._done("Export abgebrochen"))
        self.worker.failed.connect(lambda m: self._done(f"Fehler: {m}"))
        self.progress.setValue(0)
        self.lbl_stats.setText("Export läuft…")
        self.btn_export.setText("Export abbrechen")
        self.worker.start()

    def _on_progress(self, frac: float, fps: float, eta: float) -> None:
        self.progress.setValue(int(frac * 100))
        m, s = divmod(int(eta), 60)
        self.lbl_stats.setText(f"{fps:.1f} FPS – Restzeit {m:02d}:{s:02d}")

    def _done(self, msg: str) -> None:
        self.btn_export.setText("Export starten")
        self.lbl_stats.setText(msg)
        if msg.startswith("Fertig"):
            self.progress.setValue(100)
