from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, QThread, QTimer, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from humanpro.body_warp import apply_body_warp
from humanpro.image_ops import blend_masked_preview, soften_image
from humanpro.model_manager import ensure_required_models
from humanpro.portrait_ai import (
    FaceMasker,
    LiteRTPersonSegmenter,
    build_portrait_mask,
)

PREVIEW_MAX_EDGE = 1024


def prepare_person_mask(image: np.ndarray, segmenter: LiteRTPersonSegmenter) -> np.ndarray:
    probability = segmenter.predict(image)
    mask = np.clip((probability - 0.18) / 0.62, 0.0, 1.0)
    binary = np.uint8(mask > 0.08) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
    feather = max(3, (min(image.shape[:2]) // 160) | 1)
    return cv2.GaussianBlur(binary, (feather, feather), 0)
RASTER_FILTER = "Photos (*.jpg *.jpeg *.png *.tif *.tiff *.bmp *.webp)"



def prepare_mask(image: np.ndarray, masker: FaceMasker,
                 segmenter: LiteRTPersonSegmenter | None) -> np.ndarray:
    height, width = image.shape[:2]
    scale = min(1.0, 1280.0 / max(width, height))
    if scale < 1.0:
        proxy = cv2.resize(
            image, (round(width * scale), round(height * scale)),
            interpolation=cv2.INTER_AREA,
        )
        mask = build_portrait_mask(proxy, masker, segmenter)
        return cv2.resize(mask, (width, height), interpolation=cv2.INTER_LINEAR)
    return build_portrait_mask(image, masker, segmenter)


class ZoomableImageLabel(QLabel):
    """Photo viewport with a fixed-height, width-adjustable reshape frame."""

    body_frame_changed = Signal(float, float)

    def __init__(self) -> None:
        super().__init__("Добавьте фотографию")
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setMinimumSize(640, 480)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setMouseTracking(True)
        self.setScaledContents(False)
        self.setStyleSheet("QLabel { background: #171717; color: #888888; border: 1px solid #414141; }")
        self.source_pixmap: QPixmap | None = None
        self.zoom = 1.0
        self.offset = QPointF(0.0, 0.0)
        self.dragging = False
        self.last_mouse = QPointF()
        self.scaled_pixmap: QPixmap | None = None
        self.body_edit_enabled = False
        self.body_frame = [0.30, 0.12, 0.70, 0.92]
        self.frame_drag: str | None = None
        self.frame_initial = [0.30, 0.70]

    def set_image(self, pixmap: QPixmap) -> None:
        if pixmap.isNull():
            self.source_pixmap = None
            self.scaled_pixmap = None
            self.update()
            return
        self.source_pixmap = pixmap
        self.setCursor(Qt.CursorShape.CrossCursor if self.body_edit_enabled else Qt.CursorShape.OpenHandCursor)
        self._refresh_scaled_pixmap()
        QTimer.singleShot(0, self._refresh_scaled_pixmap)

    def _image_rect(self) -> QRectF | None:
        pixmap = self.scaled_pixmap
        if pixmap is None or pixmap.isNull():
            return None
        left = (self.width() - pixmap.width()) / 2.0 + self.offset.x()
        top = (self.height() - pixmap.height()) / 2.0 + self.offset.y()
        return QRectF(left, top, pixmap.width(), pixmap.height())

    def resizeEvent(self, event: object) -> None:
        super().resizeEvent(event)
        self._refresh_scaled_pixmap()

    def _refresh_scaled_pixmap(self) -> None:
        source = self.source_pixmap
        if source is None or source.isNull() or self.width() <= 0 or self.height() <= 0:
            self.scaled_pixmap = None
            self.update()
            return
        fit = min(self.width() / source.width(), self.height() / source.height())
        scale = max(0.01, fit * self.zoom)
        target = source.size()
        target.setWidth(max(1, round(source.width() * scale)))
        target.setHeight(max(1, round(source.height() * scale)))
        self.scaled_pixmap = source.scaled(
            target, Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self.update()

    def paintEvent(self, event: object) -> None:
        painter = QPainter(self)
        painter.fillRect(self.rect(), self.palette().window())
        image_rect = self._image_rect()
        if image_rect is None:
            super().paintEvent(event)
            return
        painter.drawPixmap(image_rect.topLeft(), self.scaled_pixmap)
        if self.body_edit_enabled:
            left = image_rect.left() + self.body_frame[0] * image_rect.width()
            right = image_rect.left() + self.body_frame[2] * image_rect.width()
            top = image_rect.top() + self.body_frame[1] * image_rect.height()
            bottom = image_rect.top() + self.body_frame[3] * image_rect.height()
            pen = QPen(QColor("#e6e6e6"), 2)
            painter.setPen(pen)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRect(QRectF(left, top, right - left, bottom - top))
            painter.setPen(QPen(QColor("#111111"), 1))
            painter.setBrush(QColor("#f2f2f2"))
            for x in (left, right):
                painter.drawRoundedRect(QRectF(x - 5, (top + bottom) / 2 - 13, 10, 26), 3, 3)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(QColor("#ffffff"), 1, Qt.PenStyle.DashLine))
            painter.drawLine(left, top, left, bottom)
            painter.drawLine(right, top, right, bottom)

    def wheelEvent(self, event: object) -> None:
        if self.source_pixmap is None:
            return
        old_zoom = self.zoom
        factor = 1.15 if event.angleDelta().y() > 0 else 1.0 / 1.15
        new_zoom = min(8.0, max(0.1, old_zoom * factor))
        if new_zoom == old_zoom:
            return
        fit = min(self.width() / self.source_pixmap.width(), self.height() / self.source_pixmap.height())
        old_scale, new_scale = fit * old_zoom, fit * new_zoom
        center = QPointF(self.width() / 2.0, self.height() / 2.0)
        cursor = QPointF(event.position())
        image_point = (cursor - center - self.offset) / old_scale
        self.offset = cursor - center - image_point * new_scale
        self.zoom = new_zoom
        self._refresh_scaled_pixmap()
        event.accept()

    def mousePressEvent(self, event: object) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self.source_pixmap is not None and self.body_edit_enabled:
            rect = self._image_rect()
            if rect is not None and rect.contains(event.position()):
                left = rect.left() + self.body_frame[0] * rect.width()
                right = rect.left() + self.body_frame[2] * rect.width()
                top = rect.top() + self.body_frame[1] * rect.height()
                bottom = rect.top() + self.body_frame[3] * rect.height()
                point = event.position()
                if top <= point.y() <= bottom and abs(point.x() - left) <= 16:
                    self.frame_drag = "left"
                elif top <= point.y() <= bottom and abs(point.x() - right) <= 16:
                    self.frame_drag = "right"
                elif left <= point.x() <= right and top <= point.y() <= bottom:
                    self.frame_drag = "move"
                if self.frame_drag:
                    self.frame_initial = [self.body_frame[0], self.body_frame[2]]
                    self.last_mouse = QPointF(point)
                    event.accept()
                    return
        if event.button() == Qt.MouseButton.LeftButton and self.source_pixmap is not None:
            self.dragging = True
            self.last_mouse = QPointF(event.position())
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: object) -> None:
        if self.frame_drag:
            rect = self._image_rect()
            if rect is None:
                return
            delta = (event.position().x() - self.last_mouse.x()) / rect.width()
            left, right = self.frame_initial
            if self.frame_drag == "left":
                left = float(np.clip(left + delta, 0.03, right - 0.08))
            elif self.frame_drag == "right":
                right = float(np.clip(right + delta, left + 0.08, 0.97))
            else:
                delta = float(np.clip(delta, -left + 0.03, 0.97 - right))
                left, right = left + delta, right + delta
            self.body_frame[0], self.body_frame[2] = left, right
            self.update()
            event.accept()
            return
        if self.dragging:
            current = QPointF(event.position())
            self.offset += current - self.last_mouse
            self.last_mouse = current
            self.update()
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: object) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self.frame_drag:
            self.frame_drag = None
            self.body_frame_changed.emit(self.body_frame[0], self.body_frame[2])
            event.accept()
            return
        if event.button() == Qt.MouseButton.LeftButton and self.dragging:
            self.dragging = False
            self.setCursor(Qt.CursorShape.CrossCursor if self.body_edit_enabled else Qt.CursorShape.OpenHandCursor)
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def leaveEvent(self, event: object) -> None:
        if not self.dragging and not self.frame_drag:
            self.unsetCursor()
        super().leaveEvent(event)

class PreviewWorker(QThread):
    completed = Signal(int, object, object, object)
    failed = Signal(int, str)

    def __init__(self, image: np.ndarray, generation: int) -> None:
        super().__init__()
        self.image = image
        self.generation = generation
        self._cancel_requested = False

    def cancel(self) -> None:
        self._cancel_requested = True

    def run(self) -> None:
        masker = None
        try:
            models = ensure_required_models()
            masker = FaceMasker(models["face_landmarker"])
            if self._cancel_requested:
                return
            segmenter = LiteRTPersonSegmenter(models["selfie_segmentation"])
            mask = prepare_mask(self.image, masker, segmenter)
            person_mask = prepare_person_mask(self.image, segmenter)
            if self._cancel_requested:
                return
            smooth = soften_image(self.image, 100)
            self.completed.emit(self.generation, mask, person_mask, smooth)
        except (RuntimeError, OSError, ValueError, cv2.error) as exc:
            self.failed.emit(self.generation, str(exc))
        finally:
            if masker is not None:
                masker.close()

class ModelDownloadWorker(QThread):
    """Verify model files and execute a real inference pass for each runtime."""

    finished_ok = Signal(str)
    failed = Signal(str)

    def run(self) -> None:
        masker = None
        try:
            models = ensure_required_models()
            masker = FaceMasker(models["face_landmarker"])
            segmenter = LiteRTPersonSegmenter(models["selfie_segmentation"])

            # A deterministic probe exercises the native runtimes without
            # requiring a user photo or writing anything to disk.
            probe = np.zeros((128, 128, 3), dtype=np.uint8)
            face_mask = masker.mask(probe)
            person_mask = segmenter.predict(probe)
            if face_mask.shape != probe.shape[:2] or face_mask.dtype != np.uint8:
                raise RuntimeError("Face Landmarker inference returned an invalid mask")
            if (
                person_mask.shape != probe.shape[:2]
                or not np.isfinite(person_mask).all()
                or float(person_mask.min()) < 0.0
                or float(person_mask.max()) > 1.0
            ):
                raise RuntimeError("LiteRT inference returned an invalid person mask")

            self.finished_ok.emit(
                "AI runtime OK • Face Landmarker + LiteRT: реальный inference пройден"
            )
        except (OSError, ValueError, RuntimeError, cv2.error) as exc:
            self.failed.emit(str(exc))
        finally:
            if masker is not None:
                masker.close()


class BatchWorker(QThread):
    progress = Signal(int, int, str)
    finished_ok = Signal(int, int, str)

    def __init__(self, files: list[Path], output_dir: Path, strength: int) -> None:
        super().__init__()
        self.files = files
        self.output_dir = output_dir
        self.strength = strength
        self._cancel_requested = False

    def cancel(self) -> None:
        self._cancel_requested = True

    def run(self) -> None:
        succeeded = failed = 0
        masker = None
        segmenter = None
        try:
            models = ensure_required_models()
            masker = FaceMasker(models["face_landmarker"])
            segmenter = LiteRTPersonSegmenter(models["selfie_segmentation"])
        except (RuntimeError, OSError, ValueError, cv2.error):
            failed += len(self.files)
            self.finished_ok.emit(0, failed, "failed: AI runtime unavailable")
            return
        self.output_dir.mkdir(parents=True, exist_ok=True)
        total = len(self.files)
        try:
            for index, source_path in enumerate(self.files, start=1):
                if self._cancel_requested:
                    break
                self.progress.emit(index - 1, total, source_path.name)
                try:
                    image = cv2.imread(str(source_path), cv2.IMREAD_COLOR)
                    if image is None:
                        raise ValueError("Unsupported or unreadable image")
                    mask = prepare_mask(image, masker, segmenter)
                    smooth = soften_image(image, 100)
                    result = blend_masked_preview(image, smooth, mask, self.strength)
                    destination = self.output_dir / f"{source_path.stem}_humanpro.png"
                    if not cv2.imwrite(str(destination), result):
                        raise OSError("Could not write output")
                    succeeded += 1
                except (ValueError, OSError, cv2.error, RuntimeError):
                    failed += 1
                self.progress.emit(index, total, source_path.name)
        finally:
            if masker is not None:
                masker.close()
        state = "cancelled" if self._cancel_requested else "completed"
        self.finished_ok.emit(succeeded, failed, state)


class HumanProWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("HumanPro")
        self.resize(1240, 800)
        self.setMinimumSize(900, 620)
        self.original: np.ndarray | None = None
        self.preview_original: np.ndarray | None = None
        self.preview_result: np.ndarray | None = None
        self.preview_mask: np.ndarray | None = None
        self.preview_person_mask: np.ndarray | None = None
        self.preview_smooth: np.ndarray | None = None
        self.body_operations: list[dict[str, object]] = []
        self.image_path: Path | None = None
        self.show_original = False
        self.show_mask = False
        self.batch_files: list[Path] = []
        self.output_dir: Path | None = None
        self.worker: BatchWorker | None = None
        self.preview_workers: list[PreviewWorker] = []
        self.preview_generation = 0
        self.face_masker: FaceMasker | None = None
        self.segmenter: LiteRTPersonSegmenter | None = None
        self.model_worker: ModelDownloadWorker | None = None

        self.setStyleSheet("""
            QMainWindow, QWidget { background: #252525; color: #e6e6e6; }
            QLabel { color: #d7d7d7; }
            QPushButton {
                background: #3a3a3a; color: #eeeeee; border: 1px solid #505050;
                border-radius: 4px; padding: 8px 13px; min-height: 18px;
            }
            QPushButton:hover { background: #4a4a4a; }
            QPushButton:disabled { color: #777777; background: #303030; }
            QListWidget {
                background: #1d1d1d; color: #d9d9d9; border: 1px solid #414141;
                border-radius: 4px; padding: 5px;
            }
            QSlider::groove:horizontal { height: 4px; background: #555555; }
            QSlider::handle:horizontal {
                background: #c5c5c5; width: 13px; margin: -5px 0; border-radius: 6px;
            }
        """)

        self.preview = ZoomableImageLabel()
        self.preview.body_frame_changed.connect(self._set_body_frame)
        self.preview.body_stroke.connect(self._add_body_stroke)
        self.status = QLabel("Готово • колесо: масштаб • перетаскивание: перемещение")
        self.queue_label = QLabel("Очередь пакетной обработки")
        self.queue = QListWidget()
        self.queue.setMinimumWidth(245)
        self.body_toggle = QCheckBox("Режим Reshape тела")
        self.body_toggle.toggled.connect(self._set_body_mode)
        self.body_tool = QComboBox()
        for label, key in (("Reshape / Push", "push"), ("Slim", "slim"),
                           ("Size", "size"), ("Width", "width"),
                           ("Tall", "tall"), ("Enlarge", "enlarge"),
                           ("Recovery", "recovery")):
            self.body_tool.addItem(label, key)
        self.body_strength = QSlider(Qt.Orientation.Horizontal)
        self.body_strength.setRange(1, 100)
        self.body_strength.setValue(30)
        self.body_radius = QSlider(Qt.Orientation.Horizontal)
        self.body_radius.setRange(5, 50)
        self.body_radius.setValue(22)
        self.lock_background = QCheckBox("Lock Background • защита фона")
        self.lock_background.setChecked(True)
        self.body_undo_button = QPushButton("Отменить шаг")
        self.body_clear_button = QPushButton("Сбросить Body")
        self.body_undo_button.clicked.connect(self._undo_body)
        self.body_clear_button.clicked.connect(self._clear_body)
        self.body_undo_button.setEnabled(False)
        self.body_clear_button.setEnabled(False)
        self.body_tool.setEnabled(False)
        self.body_strength.setEnabled(False)
        self.body_radius.setEnabled(False)
        self.lock_background.setEnabled(False)
        self.queue.currentRowChanged.connect(self.open_queued_photo)

        self.preview_timer = QTimer(self)
        self.preview_timer.setSingleShot(True)
        self.preview_timer.setInterval(25)
        self.preview_timer.timeout.connect(self.render)
        self.strength = QSlider(Qt.Orientation.Horizontal)
        self.strength.setRange(0, 100)
        self.strength.setValue(35)
        self.strength.valueChanged.connect(self._schedule_render)

        self.open_button = QPushButton("Открыть")
        self.open_button.clicked.connect(self.open_image)
        self.add_button = QPushButton("Добавить фото")
        self.add_button.clicked.connect(self.add_batch_files)
        self.model_button = QPushButton("Диагностика AI")
        self.model_button.clicked.connect(self.install_model)
        self.mask_button = QPushButton("Маска")
        self.mask_button.clicked.connect(self.toggle_mask)
        self.mask_button.setEnabled(False)
        self.compare_button = QPushButton("До / После")
        self.compare_button.clicked.connect(self.toggle_compare)
        self.compare_button.setEnabled(False)
        self.export_button = QPushButton("Экспорт фото")
        self.export_button.clicked.connect(self.save_image)
        self.export_button.setEnabled(False)
        self.output_button = QPushButton("Папка экспорта")
        self.output_button.clicked.connect(self.choose_output_dir)
        self.run_button = QPushButton("Запустить пакет")
        self.run_button.clicked.connect(self.run_batch)
        self.run_button.setEnabled(False)

        top = QHBoxLayout()
        for button in (self.open_button, self.add_button, self.model_button):
            top.addWidget(button)
        top.addStretch(1)
        top.addWidget(QLabel("Сила ретуши"))
        top.addWidget(self.strength, 1)
        top.addWidget(self.mask_button)
        top.addWidget(self.compare_button)
        top.addWidget(self.export_button)

        side = QVBoxLayout()
        side.addWidget(self.queue_label)
        side.addWidget(self.queue, 1)
        side.addWidget(self.body_toggle)
        side.addWidget(QLabel("Интенсивность"))
        side.addWidget(self.body_strength)
        side.addWidget(self.lock_background)
        body_buttons = QHBoxLayout()
        body_buttons.addWidget(self.body_undo_button)
        body_buttons.addWidget(self.body_clear_button)
        side.addLayout(body_buttons)
        queue_buttons = QHBoxLayout()
        queue_buttons.addWidget(self.output_button)
        queue_buttons.addWidget(self.run_button)
        side.addLayout(queue_buttons)

        center = QHBoxLayout()
        center.addWidget(self.preview, 1)
        side_widget = QWidget()
        side_widget.setLayout(side)
        center.addWidget(side_widget)

        layout = QVBoxLayout()
        layout.addLayout(top)
        layout.addLayout(center, 1)
        layout.addWidget(self.status)
        root = QWidget()
        root.setLayout(layout)
        self.setCentralWidget(root)

    def _set_body_mode(self, enabled: bool) -> None:
        self.preview.body_edit_enabled = enabled
        self.preview.update()
        self.preview.setCursor(Qt.CursorShape.CrossCursor if enabled else Qt.CursorShape.OpenHandCursor)
        self.body_tool.setEnabled(enabled)
        self.body_strength.setEnabled(enabled)
        self.body_radius.setEnabled(False)
        self.lock_background.setEnabled(enabled)
        self.body_undo_button.setEnabled(enabled and bool(self.body_operations))
        self.body_clear_button.setEnabled(enabled and bool(self.body_operations))
        self.preview.setCursor(Qt.CursorShape.CrossCursor if enabled else Qt.CursorShape.ArrowCursor)
        if enabled and self.preview_person_mask is None:
            self.status.setText("Для Body Reshape требуется дождаться сегментации человека.")
        elif enabled:
            self.status.setText("Body Reshape: потяните левую или правую ручку рамки — меняется только ширина")
        self.render()

    def _set_body_frame(self, left: float, right: float) -> None:
        if self.preview_person_mask is None:
            self.status.setText("Маска человека ещё не готова.")
            return
        self.body_operations = [{
            "type": "width",
            "frame": [float(left), 0.12, float(right), 0.92],
            "strength": self.body_strength.value() / 100.0,
        }]
        self.body_undo_button.setEnabled(True)
        self.body_clear_button.setEnabled(True)
        self.render()
        self.status.setText("Body Reshape • ширина рамки изменена")

    def _undo_body(self) -> None:
        if self.body_operations:
            self.body_operations.pop()
            self.body_undo_button.setEnabled(bool(self.body_operations))
            self.body_clear_button.setEnabled(bool(self.body_operations))
            self.render()

    def _clear_body(self) -> None:
        self.body_operations.clear()
        self.body_undo_button.setEnabled(False)
        self.body_clear_button.setEnabled(False)
        self.render()

    def _ensure_ai(self) -> None:
        if self.face_masker is None or self.segmenter is None:
            models = ensure_required_models()
            self.face_masker = FaceMasker(models["face_landmarker"])
            self.segmenter = LiteRTPersonSegmenter(models["selfie_segmentation"])

    def install_model(self) -> None:
        if self.model_worker is not None and self.model_worker.isRunning():
            return
        self.model_button.setEnabled(False)
        self.status.setText("Загрузка и проверка AI-моделей…")
        self.model_worker = ModelDownloadWorker()
        self.model_worker.finished_ok.connect(self._models_ready)
        self.model_worker.failed.connect(self._models_failed)
        self.model_worker.start()

    def _models_ready(self, message: str) -> None:
        self.model_button.setEnabled(True)
        self.status.setText(message)
        if self.original is not None and self.image_path is not None:
            self._load_image_array(self.image_path, self.original)

    def _models_failed(self, message: str) -> None:
        self.model_button.setEnabled(True)
        self.status.setText(f"Не удалось загрузить AI-модели: {message}")
        QMessageBox.warning(self, "HumanPro", message)

    def add_batch_files(self) -> None:
        filenames, _ = QFileDialog.getOpenFileNames(
            self, "Добавить фотографии в пакет", "", RASTER_FILTER
        )
        if not filenames:
            return
        known = set(self.batch_files)
        first_new_row = len(self.batch_files)
        added_any = False
        for filename in filenames:
            path = Path(filename)
            if path not in known:
                self.batch_files.append(path)
                self.queue.addItem(path.name)
                known.add(path)
                added_any = True
        self.queue_label.setText(f"Очередь пакетной обработки • {len(self.batch_files)} фото")
        self._update_run_state()
        if added_any:
            self.queue.setCurrentRow(first_new_row)

    def open_queued_photo(self, row: int) -> None:
        if 0 <= row < len(self.batch_files):
            path = self.batch_files[row]
            try:
                image = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
            except (OSError, cv2.error):
                image = None
            if image is None:
                self.status.setText(f"Не удалось открыть: {path.name}")
                return
            self._load_image_array(path, image)

    def _load_image_array(self, path: Path, image: np.ndarray) -> None:
        self.preview.zoom = 1.0
        self.preview.offset = QPointF(0.0, 0.0)
        self.original = np.ascontiguousarray(image)
        self.image_path = path
        self.show_original = False
        height, width = image.shape[:2]
        scale = min(1.0, PREVIEW_MAX_EDGE / max(width, height))
        self.preview_original = (
            cv2.resize(image, (round(width * scale), round(height * scale)),
                       interpolation=cv2.INTER_AREA)
            if scale < 1.0 else image.copy()
        )
        self._show(self.preview_original)
        self.preview_mask = None
        self.preview_person_mask = None
        self.body_operations = []
        self.body_undo_button.setEnabled(False)
        self.body_clear_button.setEnabled(False)
        self.preview_result = None
        self.preview_smooth = None
        self.show_mask = False
        self.export_button.setEnabled(True)
        self.compare_button.setEnabled(False)
        self.mask_button.setEnabled(False)
        for worker in self.preview_workers:
            worker.cancel()
        self.preview_generation += 1
        generation = self.preview_generation
        self.status.setText(
            f"Анализ фото… {width:,} × {height:,} • {width * height / 1_000_000:.1f} Мп"
        )
        self.preview_worker = PreviewWorker(self.preview_original.copy(), generation)
        self.preview_workers.append(self.preview_worker)
        self.preview_worker.completed.connect(self._preview_ready)
        self.preview_worker.failed.connect(self._preview_failed)
        self.preview_worker.finished.connect(self._cleanup_preview_workers)
        self.preview_worker.start()

    def _preview_ready(self, generation: int, mask: np.ndarray, person_mask: np.ndarray, smooth: np.ndarray) -> None:
        if generation != self.preview_generation:
            return
        self.preview_mask = mask
        self.preview_person_mask = person_mask
        self.preview_smooth = smooth
        self.compare_button.setEnabled(True)
        self.mask_button.setEnabled(True)
        self.render()
        if not np.any(mask):
            self.status.setText("Лицо не обнаружено • проверьте фото или освещение")
        else:
            self.status.setText(f"Готово • {self.image_path.name if self.image_path else ''}")

    def _preview_failed(self, generation: int, message: str) -> None:
        if generation == self.preview_generation:
            self.status.setText(f"Ошибка анализа: {message}")
            QMessageBox.warning(self, "HumanPro", message)

    def _cleanup_preview_workers(self) -> None:
        self.preview_workers = [worker for worker in self.preview_workers if worker.isRunning()]

    def choose_output_dir(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Папка экспорта")
        if folder:
            self.output_dir = Path(folder)
            self.status.setText(f"Папка экспорта: {self.output_dir}")
            self._update_run_state()

    def _update_run_state(self) -> None:
        self.run_button.setEnabled(
            bool(self.batch_files) and self.output_dir is not None and self.worker is None
        )

    def run_batch(self) -> None:
        if not self.batch_files or self.output_dir is None:
            return
        self._set_busy(True)
        self.worker = BatchWorker(
            self.batch_files.copy(), self.output_dir, self.strength.value()
        )
        self.worker.progress.connect(self._batch_progress)
        self.worker.finished_ok.connect(self._batch_finished)
        self.worker.start()

    def _batch_progress(self, done: int, total: int, filename: str) -> None:
        self.status.setText(f"Пакетная обработка: {done}/{total} • {filename}")

    def _batch_finished(self, succeeded: int, failed: int, state: str) -> None:
        self.status.setText(
            f"Пакет {state}: успешно {succeeded}, ошибок {failed} • {self.output_dir}"
        )
        self.worker = None
        self._set_busy(False)

    def _set_busy(self, busy: bool) -> None:
        for button in (
            self.open_button, self.add_button, self.output_button,
            self.export_button, self.model_button,
        ):
            button.setEnabled(not busy)
        self.run_button.setEnabled(
            not busy and bool(self.batch_files) and self.output_dir is not None
        )

    def open_image(self) -> None:
        filename, _ = QFileDialog.getOpenFileName(self, "Открыть фото", "", RASTER_FILTER)
        if not filename:
            return
        try:
            image = cv2.imdecode(np.fromfile(filename, dtype=np.uint8), cv2.IMREAD_COLOR)
        except (OSError, cv2.error):
            image = None
        if image is None:
            QMessageBox.warning(self, "HumanPro", "Не удалось открыть файл.")
            return
        self._load_image_array(Path(filename), image)

    def _schedule_render(self, *_: object) -> None:
        self.preview_timer.start()

    def render(self, *_: object) -> None:
        if self.preview_original is None:
            return
        if self.preview_mask is None or self.preview_smooth is None:
            return
        self.preview_result = blend_masked_preview(
            self.preview_original, self.preview_smooth, self.preview_mask,
            self.strength.value(),
        )
        if self.body_operations and self.preview_person_mask is not None:
            self.preview_result = apply_body_warp(
                self.preview_result, self.preview_person_mask, self.body_operations,
                lock_background=self.lock_background.isChecked(),
            )
        if self.show_mask:
            self._show(cv2.cvtColor(self.preview_mask, cv2.COLOR_GRAY2BGR))
        else:
            self._show(self.preview_original if self.show_original else self.preview_result)
        if not np.any(self.preview_mask):
            self.status.setText("Лицо не обнаружено • проверьте фото или освещение")

    def _show(self, image: np.ndarray) -> None:
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        h, w, _ = rgb.shape
        qimage = QImage(rgb.data, w, h, int(rgb.strides[0]), QImage.Format.Format_RGB888).copy()
        self.preview.set_image(QPixmap.fromImage(qimage))

    def resizeEvent(self, event: object) -> None:
        super().resizeEvent(event)
        self.preview._refresh_scaled_pixmap()

    def toggle_compare(self) -> None:
        if self.preview_original is None or self.preview_result is None:
            return
        self.show_mask = False
        self.show_original = not self.show_original
        self._show(self.preview_original if self.show_original else self.preview_result)

    def toggle_mask(self) -> None:
        if self.preview_mask is None:
            return
        self.show_mask = not self.show_mask
        if self.show_mask:
            self._show(cv2.cvtColor(self.preview_mask, cv2.COLOR_GRAY2BGR))
        else:
            self._show(self.preview_original if self.show_original else self.preview_result)

    def save_image(self) -> None:
        if self.original is None or self.image_path is None:
            return
        filename, selected_filter = QFileDialog.getSaveFileName(
            self, "Экспорт фото",
            str(self.image_path.with_name(f"{self.image_path.stem}_humanpro.png")),
            "PNG (*.png);;JPEG (*.jpg *.jpeg);;TIFF (*.tif *.tiff)"
        )
        if not filename:
            return
        if not Path(filename).suffix:
            filename += ".png" if "PNG" in selected_filter else ".jpg"
        self.export_button.setEnabled(False)
        self.status.setText("Экспорт исходного разрешения…")
        QApplication.processEvents()
        try:
            self._ensure_ai()
            mask = prepare_mask(self.original, self.face_masker, self.segmenter)
            smooth = soften_image(self.original, 100)
            result = blend_masked_preview(
                self.original, smooth, mask, self.strength.value()
            )
            if self.body_operations:
                person_mask = prepare_person_mask(self.original, self.segmenter)
                result = apply_body_warp(
                    result, person_mask, self.body_operations,
                    lock_background=self.lock_background.isChecked(),
                )
            if not cv2.imwrite(filename, result):
                raise OSError("Не удалось записать файл")
        except (OSError, ValueError, cv2.error, RuntimeError) as exc:
            QMessageBox.warning(self, "HumanPro", f"Ошибка экспорта: {exc}")
        else:
            self.status.setText(f"Экспортировано: {Path(filename).name}")
        finally:
            self.export_button.setEnabled(True)

    def closeEvent(self, event: object) -> None:
        if self.worker is not None and self.worker.isRunning():
            self.worker.cancel()
            self.worker.wait()
        for preview_worker in self.preview_workers:
            if preview_worker.isRunning():
                preview_worker.wait()
        if self.model_worker is not None and self.model_worker.isRunning():
            self.model_worker.wait()
        if self.face_masker is not None:
            self.face_masker.close()
        event.accept()


def main() -> int:
    app = QApplication(sys.argv[:1])
    app.setStyle("Fusion")
    if len(sys.argv) > 1 and sys.argv[1] == "research":
        from io import StringIO

        from humanpro.research.cli import main as research_main

        stdout, stderr = StringIO(), StringIO()
        previous_stdout, previous_stderr = sys.stdout, sys.stderr
        try:
            sys.stdout, sys.stderr = stdout, stderr
            result = research_main(sys.argv[2:])
        finally:
            sys.stdout, sys.stderr = previous_stdout, previous_stderr
        message = stdout.getvalue() + stderr.getvalue()
        QMessageBox.information(None, "HumanPro • Research", message or f"Exit code: {result}")
        return result

    window = HumanProWindow()
    window.show()
    return app.exec()
