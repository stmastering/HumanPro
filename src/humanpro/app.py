from __future__ import annotations

import hashlib
import os
import sys
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import QPointF, QRectF, QSettings, Qt, QThread, QTimer, Signal
from PySide6.QtGui import QAction, QColor, QIcon, QImage, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QListWidgetItem,
    QMainWindow,
    QMenu,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSlider,
    QSystemTrayIcon,
    QVBoxLayout,
    QWidget,
)

from humanpro.abpn import get_abpn_engine
from humanpro.batch_grid import (
    CELL_SIZE,
    THUMBNAIL_ROLE,
    BatchGrid,
    ThumbnailWorker,
    collect_image_paths,
)
from humanpro.body_warp import apply_body_warp
from humanpro.image_io import decode_image
from humanpro.image_ops import blend_masked_preview
from humanpro.lut_engine import apply_lut as apply_color_lut
from humanpro.lut_engine import import_lut, list_lut_groups
from humanpro.model_manager import download_asset
from humanpro.onnx_runtime import runtime_diagnostics
from humanpro.portrait_ai import (
    FaceMasker,
    LiteRTPersonSegmenter,
    build_portrait_mask,
)

PREVIEW_MAX_EDGE = 1536  # keep interactive preview memory bounded; exports remain full resolution


def prepare_person_mask(image: np.ndarray, segmenter: LiteRTPersonSegmenter) -> np.ndarray:
    probability = segmenter.predict(image)
    mask = np.clip((probability - 0.18) / 0.62, 0.0, 1.0)
    binary = np.uint8(mask > 0.08) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
    feather = max(3, (min(image.shape[:2]) // 160) | 1)
    return cv2.GaussianBlur(binary, (feather, feather), 0)
RASTER_FILTER = "Photos (*.jpg *.jpeg *.tif *.tiff *.cr2 *.cr3 *.nef *.nrw *.raf)"



def prepare_mask(image: np.ndarray, masker: FaceMasker,
                 segmenter: LiteRTPersonSegmenter | None) -> np.ndarray:
    # Keep the original resolution: FaceMasker performs its own full-frame
    # scaling and overlapping-tile detection for small faces in group photos.
    try:
        return build_portrait_mask(image, masker, segmenter)
    except (RuntimeError, ValueError, cv2.error):
        if segmenter is None:
            raise
        # A broken optional person segmenter must not disable face retouch.
        return build_portrait_mask(image, masker, None)


class ZoomableImageLabel(QLabel):
    """Photo viewport with a fixed-height, width-adjustable reshape frame."""

    body_frame_changed = Signal(float, float)

    def __init__(self) -> None:
        super().__init__("")
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setMinimumSize(640, 480)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setMouseTracking(True)
        self.setScaledContents(False)
        self.setStyleSheet("""
            QMainWindow, QWidget { background:#17191D; color:#F1F2F4; }
            QLabel { color:#A1A7B0; font-size:12px; }
            QPushButton { background:#2C3036; color:#F1F2F4; border:1px solid #383D45; border-radius:8px; padding:8px 13px; min-height:18px; font-size:12px; font-weight:600; }
            QPushButton:hover { background:#383D45; border-color:#59616c; }
            QPushButton:pressed { background:#C96D28; }
            QPushButton:checked, QPushButton[applied="true"] { background:#F28A35; color:#17191D; border:1px solid #F28A35; }
            QPushButton:disabled { color:#69717B; background:#22252A; border-color:#30343B; }
            QGroupBox { background:#22252A; border:1px solid #383D45; border-radius:10px; margin-top:14px; padding:18px 12px 12px; color:#F28A35; font-size:13px; font-weight:700; }
            QGroupBox::title { subcontrol-origin:margin; left:12px; padding:0 6px; }
            QComboBox { background:#2C3036; color:#F1F2F4; border:1px solid #383D45; border-radius:7px; padding:8px; }
            QListWidget { background:#22252A; color:#F1F2F4; border:1px solid #383D45; border-radius:9px; padding:4px; }
            QSlider::groove:horizontal { height:4px; background:#454B54; border-radius:2px; }
            QSlider::handle:horizontal { background:#F28A35; width:14px; margin:-5px 0; border-radius:7px; }
            QProgressBar { background:#2C3036; border:1px solid #383D45; border-radius:5px; text-align:center; color:#F1F2F4; }
            QProgressBar::chunk { background:#00D8D0; border-radius:4px; }
        """)

        self.preview = ZoomableImageLabel()
        self.preview.body_frame_changed.connect(self._set_body_frame)
        self.status = QLabel("Готово • колесо: масштаб • перетаскивание: перемещение")
        # Keep the internal status target for diagnostics, but do not show a
        # permanent service strip in the user interface.
        self.status.hide()
        self.queue_count = QLabel("0 ФОТО")
        self.queue_count.setStyleSheet("color:#b8a18a;font-size:11px;font-weight:600;letter-spacing:1px;padding:3px 4px;")
        self.preview_frame = QWidget()
        preview_layout = QVBoxLayout(self.preview_frame)
        preview_layout.setContentsMargins(0, 0, 0, 0)
        preview_layout.setSpacing(0)
        preview_layout.addWidget(self.preview)
        self.queue = BatchGrid()
        self.queue.setMinimumHeight(126)
        self.queue.setMaximumHeight(146)
        self.queue.files_dropped.connect(self._add_batch_paths)
        self.queue.remove_requested.connect(self._remove_batch_photo)
        self.queue.model().rowsMoved.connect(self._sync_batch_order)
        self.body_toggle = QCheckBox("Режим Reshape тела")
        self.body_toggle.setEnabled(False)
        self.body_toggle.toggled.connect(self._set_body_mode)
        self.body_strength = QSlider(Qt.Orientation.Horizontal)
        self.body_strength.setRange(1, 100)
        self.body_strength.setValue(30)
        self.body_strength.valueChanged.connect(self.render)
        self.lock_background = QCheckBox("Lock Background • защита фона")
        self.lock_background.setChecked(True)
        self.body_undo_button = QPushButton("Отменить шаг")
        self.body_clear_button = QPushButton("Сбросить Body")
        self.body_undo_button.clicked.connect(self._undo_body)
        self.body_clear_button.clicked.connect(self._clear_body)
        self.body_undo_button.setEnabled(False)
        self.body_clear_button.setEnabled(False)
        self.body_strength.setEnabled(False)
        self.lock_background.setEnabled(False)
        self.queue.currentRowChanged.connect(self.open_queued_photo)
        self.queue.currentRowChanged.connect(self._highlight_queue_selection)

        self.preview_timer = QTimer(self)
        self.preview_timer.setSingleShot(True)
        self.preview_timer.setInterval(25)
        self.preview_timer.timeout.connect(self.render)
        self.settings = QSettings("AP", "Auto-Portraits")
        saved_output_dir = self.settings.value("export_directory", "")
        if saved_output_dir:
            self.output_dir = Path(str(saved_output_dir))
        self.photo_strengths: dict[str, int] = {}
        self.strength = QSlider(Qt.Orientation.Horizontal)
        self.strength.setRange(0, 100)
        self.strength.setValue(80)
        self.strength.setTracking(False)
        self.strength.valueChanged.connect(self._strength_changed)
        self.ai_toggle = QPushButton("Запустить AI-ретушь")
        self.ai_toggle.setEnabled(False)
        self.ai_toggle.setToolTip("Запустить нейросетевую ретушь только по нажатию")
        self.ai_toggle.setProperty("applied", False)
        self.ai_toggle.clicked.connect(lambda: self._toggle_ai(True))
        self.lut_strength = QSlider(Qt.Orientation.Horizontal)
        self.lut_strength.setRange(0, 100)
        self.lut_strength.setValue(100)
        self.lut_strength.setTracking(False)
        self.lut_strength.setEnabled(False)
        self.lut_strength.valueChanged.connect(self._lut_strength_changed)
        self.preset_combo = QComboBox()
        self.preset_combo.addItem("Без LUT", None)
        self._reload_lut_presets()
        self.preset_combo.setToolTip("Цветовые профили .cube • только преобразование цвета")
        self.add_lut_button = QPushButton("Добавить LUT")
        self.add_lut_button.clicked.connect(self.import_lut_dialog)
        self.preset_combo.setEnabled(False)
        self.preset_combo.currentIndexChanged.connect(self._preset_changed)

        self.open_button = QPushButton("Открыть фото")
        self.open_button.clicked.connect(self.open_image)
        self.compare_button = QPushButton("До / После")
        self.compare_button.clicked.connect(self.toggle_compare)
        self.compare_button.setCheckable(True)
        self.compare_button.setChecked(True)
        self.compare_button.setEnabled(False)
        self.export_button = QPushButton("Экспортировать")
        self.export_button.clicked.connect(self.save_image)
        self.export_button.setEnabled(False)
        self.run_button = QPushButton("Экспортировать все")
        self.run_button.clicked.connect(self.run_batch)
        self.run_button.setEnabled(False)

        top = QHBoxLayout()
        top.setContentsMargins(2, 0, 2, 2)
        top.setSpacing(6)
        self.open_button.setText("＋  Открыть фотографии")
        self.open_button.setStyleSheet("background:#2C3036; padding:9px 14px;")
        self.export_button.setStyleSheet("background:#F28A35; color:#17191D; border:0; padding:9px 16px;")
        self.run_button.setStyleSheet("background:#2C3036; padding:9px 13px;")
        # Keep the original wordmark styling; only make it clickable.
        self.brand_label = ClickableLabel(
            '<span style="color:#f0f0f0;font-size:23px;font-weight:800;">Auto-</span>'
            '<span style="color:#e8792e;font-size:23px;font-weight:800;">Portraits</span>'
        )
        self.brand_label.setTextFormat(Qt.TextFormat.RichText)
        self.brand_label.setObjectName("brandLabel")
        self.brand_label.setCursor(Qt.CursorShape.PointingHandCursor)
        self.brand_label.setToolTip("О приложении")
        self.brand_label.clicked.connect(self.show_about)
        top.addWidget(self.brand_label)
        top.addWidget(self.open_button)
        top.addStretch(1)
        top.addWidget(self.export_button)
        top.addWidget(self.run_button)

        retouch_group = QGroupBox("01   AI-РЕТУШЬ")
        retouch_layout = QVBoxLayout(retouch_group)
        retouch_layout.setSpacing(9)
        self.ai_toggle.setText("✦  Запустить AI-ретушь")
        self.ai_toggle.setMinimumHeight(42)
        self.ai_toggle.setStyleSheet("background:#F28A35; color:#17191D; border:0; font-weight:700;")
        retouch_layout.addWidget(self.ai_toggle)
        strength_row = QHBoxLayout()
        strength_row.addWidget(QLabel("Интенсивность"))
        self.strength_value = QLabel("80%")
        self.strength_value.setStyleSheet("color:#F1F2F4; font-weight:700;")
        strength_row.addStretch(1)
        strength_row.addWidget(self.strength_value)
        retouch_layout.addLayout(strength_row)
        retouch_layout.addWidget(self.strength)
        self.strength.valueChanged.connect(lambda value: self.strength_value.setText(f"{value}%"))

        color_group = QGroupBox("02   ЦВЕТОКОРРЕКЦИЯ")
        color_layout = QVBoxLayout(color_group)
        color_layout.setSpacing(9)
        color_layout.addWidget(QLabel("Цветовой профиль"))
        color_layout.addWidget(self.preset_combo)
        lut_row = QHBoxLayout()
        lut_row.addWidget(QLabel("Интенсивность LUT"))
        self.lut_value = QLabel("100%")
        self.lut_value.setStyleSheet("color:#F1F2F4; font-weight:700;")
        lut_row.addStretch(1)
        lut_row.addWidget(self.lut_value)
        color_layout.addLayout(lut_row)
        color_layout.addWidget(self.lut_strength)
        self.lut_strength.valueChanged.connect(lambda value: self.lut_value.setText(f"{value}%"))
        self.add_lut_button.setText("＋  Добавить LUT")
        color_layout.addWidget(self.add_lut_button)

        self.edit_panel = QWidget()
        self.edit_panel.setFixedWidth(278)
        edit_layout = QVBoxLayout(self.edit_panel)
        edit_layout.setContentsMargins(0, 0, 0, 0)
        edit_layout.setSpacing(10)
        edit_layout.addWidget(retouch_group)
        compare_title = QLabel("СРАВНЕНИЕ")
        compare_title.setStyleSheet("color:#A1A7B0; font-size:10px; font-weight:700; letter-spacing:1px;")
        edit_layout.addWidget(compare_title)
        self.compare_button.setText("◐  До / После")
        self.compare_button.setMinimumHeight(38)
        self.compare_button.setStyleSheet("background:#2C3036; border:1px solid #00D8D0; color:#F1F2F4;")
        edit_layout.addWidget(self.compare_button)
        edit_layout.addWidget(color_group)
        edit_layout.addStretch(1)

        for control in (
            self.body_toggle, self.body_strength, self.lock_background,
            self.body_undo_button, self.body_clear_button,
        ):
            control.hide()

        self.zoom_out_button = QPushButton("−")
        self.zoom_out_button.setFixedSize(32, 30)
        self.zoom_in_button = QPushButton("+")
        self.zoom_in_button.setFixedSize(32, 30)
        self.fit_button = QPushButton("Вписать")
        self.fit_button.setFixedHeight(30)
        self.zoom_label = QLabel("100%")
        self.zoom_label.setStyleSheet("color:#F1F2F4; font-weight:700; min-width:42px;")
        self.fullscreen_button = QPushButton("⛶")
        self.fullscreen_button.setFixedSize(32, 30)
        self.zoom_out_button.clicked.connect(lambda: self._change_zoom(1 / 1.2))
        self.zoom_in_button.clicked.connect(lambda: self._change_zoom(1.2))
        self.fit_button.clicked.connect(self._fit_preview)
        self.fullscreen_button.clicked.connect(self._toggle_fullscreen)
        preview_toolbar = QHBoxLayout()
        preview_toolbar.setContentsMargins(10, 7, 10, 7)
        preview_toolbar.addWidget(QLabel("ПРЕДПРОСМОТР"))
        preview_toolbar.addStretch(1)
        preview_toolbar.addWidget(self.zoom_out_button)
        preview_toolbar.addWidget(self.zoom_label)
        preview_toolbar.addWidget(self.zoom_in_button)
        preview_toolbar.addWidget(self.fit_button)
        preview_toolbar.addWidget(self.fullscreen_button)
        preview_layout.addLayout(preview_toolbar)
        preview_layout.addWidget(self.preview, 1)

        center = QHBoxLayout()
        center.setContentsMargins(12, 2, 12, 2)
        center.setSpacing(12)
        center.addWidget(self.preview_frame, 1)
        center.addWidget(self.edit_panel)

        layout = QVBoxLayout()
        layout.setContentsMargins(0, 0, 0, 8)
        layout.setSpacing(7)
        layout.addLayout(top)
        layout.addLayout(center, 1)
        queue_header = QHBoxLayout()
        queue_header.setContentsMargins(14, 2, 14, 0)
        gallery_label = QLabel("ФОТОЛЕНТА")
        gallery_label.setStyleSheet("color:#A1A7B0; font-size:10px; font-weight:700; letter-spacing:1px;")
        queue_header.addWidget(gallery_label)
        queue_header.addStretch(1)
        self.queue_count.setStyleSheet("color:#00D8D0;font-size:11px;font-weight:700;letter-spacing:1px;padding:3px 4px;")
        queue_header.addWidget(self.queue_count)
        layout.addLayout(queue_header)
        layout.addWidget(self.queue)
                self.export_progress = QProgressBar()
        self.export_progress.setRange(0, 100)
        self.export_progress.setValue(0)
        self.export_progress.setTextVisible(True)
        self.export_progress.setFormat("Готово")
        self.export_progress.setMaximumHeight(18)
        self.export_progress.hide()
        layout.addWidget(self.export_progress)
        root = QWidget()
        root.setLayout(layout)
        self.setCentralWidget(root)

    def _change_zoom(self, factor: float) -> None:
        if self.preview.source_pixmap is None:
            return
        self.preview.zoom = min(8.0, max(0.1, self.preview.zoom * factor))
        self.preview._refresh_scaled_pixmap()
        self.zoom_label.setText(f"{round(self.preview.zoom * 100)}%")

    def _fit_preview(self) -> None:
        self.preview.zoom = 1.0
        self.preview.offset = QPointF(0.0, 0.0)
        self.preview._refresh_scaled_pixmap()
        self.zoom_label.setText("100%")

    def _toggle_fullscreen(self) -> None:
        if self.isFullScreen():
            self.showNormal()
            self.fullscreen_button.setText("⛶")
        else:
            self.showFullScreen()
            self.fullscreen_button.setText("▣")

    def show_about(self) -> None:
        dialog = QMessageBox(self)
        dialog.setWindowTitle("О приложении")
        dialog.setTextFormat(Qt.TextFormat.RichText)
        dialog.setText(
            "<h2>Auto-Portraits</h2>"
            "<h3>О приложении</h3>"
            "<p>Локальная программа для интеллектуальной ретуши портретных фотографий.</p>"
            "<h3>Возможности</h3>"
            "<ul>"
            "<li>Автоматическое обнаружение лиц.</li>"
            "<li>Сглаживание кожи и удаление дефектов.</li>"
            "<li>Настройка степени ретуши.</li>"
            "<li>Сравнение с оригиналом.</li>"
            "<li>Пакетная обработка и экспорт.</li>"
            "</ul>"
            "<p>Обработка фотографий выполняется локально на компьютере.</p>"
        )
        dialog.addButton("Вернуться к обработке", QMessageBox.ButtonRole.AcceptRole)
        dialog.exec()

    def _set_body_mode(self, enabled: bool) -> None:
        self.preview.body_edit_enabled = enabled
        self.preview.update()
        self.preview.setCursor(Qt.CursorShape.CrossCursor if enabled else Qt.CursorShape.OpenHandCursor)
        self.body_strength.setEnabled(enabled)
        self.lock_background.setEnabled(enabled)
        self.body_undo_button.setEnabled(enabled and bool(self.body_operations))
        self.body_clear_button.setEnabled(enabled and bool(self.body_operations))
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
            "strength": float(np.clip((float(right) - float(left) - 0.40) * 1.5 * self.body_strength.value() / 30.0, -0.65, 0.65)),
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

    def add_batch_files(self) -> None:
        filenames, _ = QFileDialog.getOpenFileNames(
            self, "Добавить фотографии в пакет", "", RASTER_FILTER
        )
        if filenames:
            self._add_batch_paths([Path(filename) for filename in filenames])

    def _add_batch_paths(self, paths: list[Path]) -> None:
        if self.worker is not None:
            return
        known = {path.resolve() for path in self.batch_files}
        first_new_row = len(self.batch_files)
        added: list[Path] = []
        for path in collect_image_paths(paths):
            resolved = path.resolve()
            if resolved in known:
                continue
            known.add(resolved)
            self.batch_files.append(path)
            added.append(path)
            if self.output_dir is None:
                self.output_dir = path.parent / "AP_Export"

            item = QListWidgetItem()
            item.setData(Qt.ItemDataRole.UserRole, str(path))
            item.setSizeHint(CELL_SIZE)
            self.queue.addItem(item)


        self.queue_count.setText(f"{len(self.batch_files)} ФОТО")
        self._highlight_queue_selection()
        self._update_run_state()
        if added:
            self.queue.setCurrentRow(first_new_row)
            worker = ThumbnailWorker(added)
            worker.thumbnail_ready.connect(self._thumbnail_ready)
            worker.finished.connect(self._cleanup_thumbnail_workers)
            self.thumbnail_workers.append(worker)
            worker.start()

    def _remove_batch_photo(self, filename: str) -> None:
        target = Path(filename).resolve()
        row = next(
            (index for index, path in enumerate(self.batch_files)
             if path.resolve() == target),
            -1,
        )
        if row < 0:
            return
        item = self.queue.takeItem(row)
        del item
        self.batch_files.pop(row)
        if self.queue.count():
            self.queue.setCurrentRow(min(row, self.queue.count() - 1))
        else:
            self.queue.setCurrentRow(-1)
            self._clear_active_photo()
        self._sync_batch_order()
        self.status.setText(f"{len(self.batch_files)} ФОТО")

    def _clear_active_photo(self) -> None:
        self.preview_generation += 1
        for worker in self.preview_workers:
            worker.cancel()
        self.original = None
        self.preview_original = None
        self.preview_result = None
        self.preset_combo.setEnabled(False)
        self.lut_strength.setEnabled(False)
        self.preview_mask = None
        self.preview_boxes = []
        self.preview_person_mask = None
        self.preview_smooth = None
        self.preview_ai = None
        self.image_path = None
        self.body_operations.clear()
        self.show_original = False
        self.show_mask = False
        self.preview.zoom = 1.0
        self.preview.offset = QPointF(0.0, 0.0)
        self.preview.processed_border = False
        self.preview.set_image(QPixmap())
        self.ai_requested = False
        self.ai_toggle.setText("Запустить AI-ретушь")
        self.ai_toggle.setEnabled(False)
        self.compare_button.setChecked(True)
        self.compare_button.setEnabled(False)
        self.export_button.setEnabled(False)
        self.body_toggle.setChecked(False)
        self.body_toggle.setEnabled(False)
        self.body_undo_button.setEnabled(False)
        self.body_clear_button.setEnabled(False)
        self.status.setText("Готово • добавьте фотографию")

    def _thumbnail_ready(self, filename: str, image: QImage, width: int, height: int) -> None:
        for index in range(self.queue.count()):
            item = self.queue.item(index)
            if item.data(Qt.ItemDataRole.UserRole) != filename:
                continue
            item.setData(THUMBNAIL_ROLE, QPixmap.fromImage(image))
            self.queue.viewport().update(self.queue.visualItemRect(item))
            break

    def _cleanup_thumbnail_workers(self) -> None:
        self.thumbnail_workers = [
            worker for worker in self.thumbnail_workers if worker.isRunning()
        ]

    def _highlight_queue_selection(self, *_: object) -> None:
        self.queue.viewport().update()

    def _sync_batch_order(self, *_: object) -> None:
        self.batch_files = [
            Path(self.queue.item(index).data(Qt.ItemDataRole.UserRole))
            for index in range(self.queue.count())
        ]
        self.queue_count.setText(f"{len(self.batch_files)} ФОТО")
        self._highlight_queue_selection()
        self._update_run_state()

    def dragEnterEvent(self, event: object) -> None:
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
            return
        super().dragEnterEvent(event)

    def dropEvent(self, event: object) -> None:
        if event.mimeData().hasUrls():
            paths = [
                Path(url.toLocalFile())
                for url in event.mimeData().urls()
                if url.isLocalFile() and url.toLocalFile()
            ]
            self._add_batch_paths(paths)
            event.acceptProposedAction()
            return
        super().dropEvent(event)

    def open_queued_photo(self, row: int) -> None:
        if 0 <= row < len(self.batch_files):
            path = self.batch_files[row]
            try:
                image = decode_image(path)
            except (OSError, RuntimeError, ValueError, cv2.error):
                image = None
            if image is None:
                self.status.setText(f"Не удалось открыть: {path.name}")
                return
            self._load_image_array(path, image)

    def _preview_cache_key(self, path: Path) -> str:
        stat = path.stat()
        return f"{path.resolve()}|{stat.st_mtime_ns}|{stat.st_size}"

    def _cache_preview_state(self) -> None:
        key = self.current_preview_cache_key
        if key is None or self.preview_mask is None:
            return
        # Keep only one previous photo's state. Copy-free references avoid
        # doubling peak RAM; the cache eviction above releases stale buffers.
        self.preview_cache[key] = (
            self.preview_mask,
            self.preview_ai,
            self.preview_person_mask,
            list(self.preview_boxes),
        )
        while len(self.preview_cache) > self.preview_cache_limit:
            self.preview_cache.pop(next(iter(self.preview_cache)))

    def _load_image_array(self, path: Path, image: np.ndarray) -> None:
        self._save_current_photo_settings()
        self.preview.zoom = 1.0
        self.preview.offset = QPointF(0.0, 0.0)
        self.preview.processed_border = False
        self.original = np.ascontiguousarray(image)
        self.image_path = path
        self.show_original = False
        height, width = image.shape[:2]
        scale = min(1.0, PREVIEW_MAX_EDGE / max(width, height))
        self.preview_original = (
            cv2.resize(image, (round(width * scale), round(height * scale)),
                       interpolation=cv2.INTER_AREA)
            if scale < 1.0 else self.original
        )
        self._show(self.preview_original)
        self.preview_mask = None
        self.preview_boxes = []
        self.preview_person_mask = None
        self.body_toggle.setChecked(False)
        self.body_toggle.setEnabled(False)
        self.body_operations = []
        self.body_undo_button.setEnabled(False)
        self.body_clear_button.setEnabled(False)
        self.preview_result = None
        self.preview_smooth = None
        self.preview_ai = None
        self.preview.processed_border = False
        self.preset_combo.setEnabled(True)
        self.lut_strength.setEnabled(True)
        self.render()
        self.current_preview_cache_key = self._preview_cache_key(path)
        self.queue.set_photo_progress(str(path), -1)
        photo_settings = self._get_photo_settings(path)
        self.strength.blockSignals(True)
        self.strength.setValue(int(photo_settings.get("retouch_strength", 80)))
        self.strength.blockSignals(False)
        self.preset_combo.blockSignals(True)
        lut_index = self.preset_combo.findData(photo_settings.get("lut_id"))
        self.preset_combo.setCurrentIndex(max(0, lut_index))
        self.preset_combo.blockSignals(False)
        self.lut_strength.blockSignals(True)
        self.lut_strength.setValue(int(photo_settings.get("lut_strength", 100)))
        self.lut_strength.blockSignals(False)
        self.ai_requested = False
        self.ai_toggle.setProperty("applied", False)
        self.ai_toggle.style().unpolish(self.ai_toggle)
        self.ai_toggle.style().polish(self.ai_toggle)
        self.ai_toggle.setText("AI-ретушь готова" if self.ai_requested else "Запустить AI-ретушь")
        self.ai_toggle.setEnabled(False)
        self.render()
        self.show_mask = False
        self.compare_button.setChecked(True)
        self.export_button.setEnabled(True)
        self.compare_button.setEnabled(False)
        for worker in self.preview_workers:
            worker.cancel()
        self.preview_generation += 1
        generation = self.preview_generation

        cached = self.preview_cache.get(self.current_preview_cache_key)
        if cached is not None:
            mask, ai_result, person_mask, boxes = cached
            self.preview_mask = mask
            self.preview_ai = ai_result
            self.preview_boxes = list(boxes)
            self.preview_person_mask = person_mask
            self.queue.set_photo_progress(
                str(path), 100 if ai_result is not None else -1,
                "Готово" if ai_result is not None else "",
            )
            self.ai_requested = self.preview_ai is not None
            self.ai_toggle.setEnabled(bool(np.any(self.preview_mask)))
            self.ai_toggle.setProperty("applied", self.ai_requested)
            self.ai_toggle.style().unpolish(self.ai_toggle)
            self.ai_toggle.style().polish(self.ai_toggle)
            self.ai_toggle.setText("AI-ретушь готова" if self.ai_requested else "Запустить AI-ретушь")
            self.body_toggle.setEnabled(self.preview_person_mask is not None)
            self.compare_button.setEnabled(True)
            self.render()
            self.status.setText(f"Обработка готова • {path.name}")
            return

        self.status.setText(
            f"Анализ фото… {width:,} × {height:,} • {width * height / 1_000_000:.1f} Мп"
        )
        # Never overlap face parsing with ABPN inference. The old AI
        # worker owns large image/mask arrays until it exits; queue only the
        # newest selected photo and start its analysis after QThread.finished.
        if self.ai_worker is not None and self.ai_worker.isRunning():
            self.pending_preview = (self.preview_original, generation)
            return
        # Keep at most one face-analysis worker alive. Rapid photo switching
        # replaces the pending request instead of creating more model sessions.
        if any(worker.isRunning() for worker in self.preview_workers):
            self.pending_preview = (self.preview_original, generation)
        else:
            self._start_preview_worker(self.preview_original, generation)

    def _start_preview_worker(self, image: np.ndarray, generation: int) -> None:
        worker = PreviewWorker(image, generation)
        self.preview_worker = worker
        self.preview_workers.append(worker)
        worker.completed.connect(self._preview_ready)
        worker.body_mask_ready.connect(self._body_mask_ready)
        worker.body_mask_failed.connect(self._body_mask_failed)
        worker.failed.connect(self._preview_failed)
        worker.finished.connect(self._cleanup_preview_workers)
        worker.start()

    def _preview_ready(
        self, generation: int, mask: np.ndarray,
        boxes: list[tuple[float, float, float, float]],
    ) -> None:
        if generation != self.preview_generation:
            return
        self.preview_mask = mask
        self.preview_boxes = boxes
        self.preview_person_mask = None
        self._cache_preview_state()
        self.ai_toggle.setEnabled(bool(np.any(mask)))
        self.ai_toggle.setText("Запустить AI-ретушь")
        self.body_toggle.setEnabled(False)
        self.compare_button.setEnabled(True)
        self.render()
        if np.any(mask):
            self.status.setText("Лицо найдено • AI-ретушь можно запустить кнопкой")
        else:
            self.status.setText("Лицо не обнаружено • LUT доступен независимо от ретуши")

    def _body_mask_ready(self, generation: int, person_mask: np.ndarray) -> None:
        if generation != self.preview_generation:
            return
        self.preview_person_mask = person_mask
        self._cache_preview_state()
        self.body_toggle.setEnabled(True)
        self.status.setText(f"Готово • {self.image_path.name if self.image_path else ''}")

    def _body_mask_failed(self, generation: int, message: str) -> None:
        if generation == self.preview_generation:
            self.body_toggle.setEnabled(False)
            self.status.setText(f"Ретушь лица готова • Body Reshape недоступен: {message}")

    def _preview_failed(self, generation: int, message: str) -> None:
        if generation == self.preview_generation:
            # Color grading is independent from face analysis and remains usable.
            self.render()
            self.ai_toggle.setEnabled(False)
            self.status.setText(f"Анализ лица недоступен • LUT работает независимо: {message}")

    def _cleanup_preview_workers(self) -> None:
        self.preview_workers = [worker for worker in self.preview_workers if worker.isRunning()]
        if not self.preview_workers and self.pending_preview is not None:
            image, generation = self.pending_preview
            if (
                generation == self.preview_generation
                and self.worker is None
                and self.export_worker is None
            ):
                self.pending_preview = None
                self._start_preview_worker(image, generation)

    def _quiesce_preview_workers(self) -> None:
        """Stop preview-side work before starting a full-resolution job."""
        for worker in self.preview_workers:
            worker.cancel()
        for worker in self.preview_workers:
            if worker.isRunning():
                worker.wait()
        self.preview_workers = [worker for worker in self.preview_workers if worker.isRunning()]
        self.pending_ai_generation = None
        if self.ai_worker is not None and self.ai_worker.isRunning():
            self.ai_worker.wait()
        self.pending_preview = None

    def _resume_current_preview(self) -> None:
        if self.worker is not None or self.export_worker is not None:
            return
        if self.preview_original is None:
            return
        if self.preview_mask is None and not self.preview_workers:
            self.pending_preview = (self.preview_original, self.preview_generation)
            self._cleanup_preview_workers()
        elif (
            self.preview_mask is not None
            and self.preview_ai is None
            and self.preview_boxes
            and self.ai_toggle.isChecked()
        ):
            self._toggle_ai(True)

    def _update_run_state(self) -> None:
        self.run_button.setEnabled(
            bool(self.batch_files) and self.output_dir is not None and self.worker is None
        )

    def run_batch(self) -> None:
        if (
            not self.batch_files
            or self.output_dir is None
            or self.worker is not None
            or self.export_worker is not None
        ):
            return
        selected_dir = QFileDialog.getExistingDirectory(
            self, "Выберите папку для экспорта всех фото", str(self.output_dir or Path.home())
        )
        if not selected_dir:
            return
        self.output_dir = Path(selected_dir)
        self.settings.setValue("export_directory", str(self.output_dir))
        self.settings.sync()
        self._save_current_photo_settings()
        self._quiesce_preview_workers()
        self._set_busy(True)
        photo_lut_settings = {}
        batch_photo_strengths = dict(self.photo_strengths)
        for path in self.batch_files:
            saved = self._get_photo_settings(path)
            photo_lut_settings[str(path.resolve())] = (
                saved.get("lut_id"), int(saved.get("lut_strength", 100))
            )
            batch_photo_strengths.setdefault(
                str(path.resolve()), int(saved.get("retouch_strength", 80))
            )
        self.worker = BatchWorker(
            self.batch_files.copy(), self.output_dir, batch_photo_strengths,
            set(self.ai_enabled_paths), self.preset_combo.currentData(),
            self.lut_strength.value(), photo_lut_settings,
        )
        self.export_progress.setRange(0, 1000)
        self.export_progress.setValue(0)
        self.export_progress.setFormat("Экспорт всех фото • %v/%m")
        self.export_progress.show()
        self.worker.progress.connect(self._batch_progress)
        self.worker.photo_progress.connect(self._batch_photo_progress)
        self.worker.finished_ok.connect(self._batch_finished)
        self.worker.finished.connect(self._batch_worker_finished)
        self.worker.start()

    def _batch_progress(self, done: int, total: int, filename: str) -> None:
        self.export_progress.setRange(0, 1000)
        self.export_progress.setValue(round(done / max(1, total) * 1000))
        self.export_progress.setFormat(f"Экспорт всех фото • {done}/{total} • %p%")
        self.status.setText(f"Пакетная обработка: {done}/{total} • {filename}")

    def _batch_photo_progress(self, filename: str, value: int, status: str) -> None:
        self.queue.set_photo_progress(filename, value, status)
        if value >= 0 and self.batch_files:
            current = next(
                (index for index, path in enumerate(self.batch_files)
                 if str(path) == filename),
                -1,
            )
            if current >= 0:
                fraction = (current + min(100, value) / 100.0) / len(self.batch_files)
                self.export_progress.setValue(round(fraction * 1000))
                self.export_progress.setFormat(
                    f"Экспорт всех фото • {current + 1}/{len(self.batch_files)} • {status}"
                )

    def _batch_finished(self, succeeded: int, failed: int, state: str) -> None:
        if state == "completed":
            self.export_progress.setValue(self.export_progress.maximum())
        self.export_progress.setFormat(f"Экспорт {state} • успешно {succeeded}, ошибок {failed}")
        self.status.setText(
            f"Пакет {state}: успешно {succeeded}, ошибок {failed} • {self.output_dir}"
        )

    def _batch_worker_finished(self) -> None:
        self.export_progress.hide()
        self.worker = None
        self._set_busy(False)
        self._resume_current_preview()

    def _set_busy(self, busy: bool) -> None:
        for button in (
            self.open_button, self.export_button,
        ):
            button.setEnabled(not busy)
        self.queue.setEnabled(not busy)
        self.preset_combo.setEnabled(not busy and self.original is not None)
        self.lut_strength.setEnabled(not busy and self.original is not None)
        self.run_button.setEnabled(
            not busy and bool(self.batch_files) and self.output_dir is not None
        )

    def open_image(self) -> None:
        filenames, _ = QFileDialog.getOpenFileNames(
            self, "Открыть фото", "", RASTER_FILTER
        )
        if not filenames:
            return
        new_paths: list[Path] = []
        for filename in filenames:
            path = Path(filename)
            existing = next(
                (index for index, queued in enumerate(self.batch_files)
                 if queued.resolve() == path.resolve()),
                -1,
            )
            if existing >= 0:
                self.queue.setCurrentRow(existing)
            else:
                new_paths.append(path)
        if new_paths:
            self._add_batch_paths(new_paths)

    def keyPressEvent(self, event: object) -> None:
        if event.key() in (Qt.Key.Key_Left, Qt.Key.Key_Right) and self.queue.count():
            row = self.queue.currentRow()
            row = max(row, 0)
            delta = -1 if event.key() == Qt.Key.Key_Left else 1
            self.queue.setCurrentRow(max(0, min(self.queue.count() - 1, row + delta)))
            event.accept()
            return
        super().keyPressEvent(event)

    def _toggle_ai(self, enabled: bool = True) -> None:
        if self.preview_original is None or self.preview_mask is None:
            self.status.setText("Дождитесь анализа фотографии.")
            return
        if not self.preview_boxes or not np.any(self.preview_mask):
            self.status.setText("Лицо не обнаружено • LUT можно применять без AI-ретуши")
            return
        self.ai_requested = True
        self.ai_toggle.setProperty("applied", False)
        self.ai_toggle.style().unpolish(self.ai_toggle)
        self.ai_toggle.style().polish(self.ai_toggle)
        if self.image_path is not None:
            self.ai_enabled_paths.add(str(self.image_path.resolve()))
        self.ai_toggle.setEnabled(False)
        if self.ai_worker is not None and self.ai_worker.isRunning():
            if self.ai_worker.generation != self.preview_generation:
                self.pending_ai_generation = self.preview_generation
            return
        if self.image_path is not None:
            self.queue.set_photo_progress(str(self.image_path), 0, "AI-ретушь")
        self.ai_worker = ABPNPreviewWorker(
            self.preview_original, self.preview_mask, self.preview_boxes, self.preview_generation
        )
        self.ai_worker.progress.connect(self._ai_progress_update)
        self.ai_worker.completed.connect(self._ai_preview_ready)
        self.ai_worker.failed.connect(self._ai_preview_failed)
        self.ai_worker.finished.connect(self._ai_worker_finished)
        self.ai_worker.start()

    def _ai_worker_finished(self) -> None:
        # QThread.finished is emitted after run() has returned. Drop the
        # finished worker reference so its Python wrapper cannot retain arrays.
        self.ai_worker = None
        pending_generation = self.pending_ai_generation
        self.pending_ai_generation = None
        if self.pending_preview is not None:
            self._cleanup_preview_workers()
            return
        # A queued run exists only when the user explicitly pressed the
        # AI button for the newly selected photo while the previous job ran.
        if (
            pending_generation == self.preview_generation
            and self.preview_mask is not None
            and self.preview_ai is None
        ):
            self._toggle_ai(True)

    def _ai_progress_update(self, generation: int, value: int, maximum: int) -> None:
        if generation != self.preview_generation:
            return
        if self.image_path is not None:
            self.queue.set_photo_progress(
                str(self.image_path), round(value / maximum * 100) if maximum else 0,
                f"AI-ретушь • {value}%",
            )

    def _ai_preview_ready(self, generation: int, result: np.ndarray) -> None:
        if generation != self.preview_generation:
            return
        self.preview_ai = result
        self.ai_requested = True
        self.ai_toggle.setEnabled(True)
        self.ai_toggle.setText("AI-ретушь готова")
        self.ai_toggle.setProperty("applied", True)
        self.ai_toggle.style().unpolish(self.ai_toggle)
        self.ai_toggle.style().polish(self.ai_toggle)
        self._save_current_photo_settings()
        if self.image_path is not None:
            self.queue.set_photo_progress(str(self.image_path), 100, "Готово")
        self._cache_preview_state()
        self.preview.processed_border = True
        self.preview.update()
        self.render()
        diagnostics = runtime_diagnostics()
        self.status.setText("AI • ABPN LiteRT • обработка завершена")
        self.status.setToolTip(
            "ONNX-провайдеры (для BiSeNet): "
            + ", ".join(diagnostics["available_providers"])
            + "\\nПамять процесса (МБ): "
            + str(diagnostics["process_memory_mb"] or "недоступно")
            + "\\nПоследние времена инференса (с): "
            + ", ".join(map(str, diagnostics["recent_inference_seconds"]))
            + ("\\nОшибки DirectML: " + "; ".join(diagnostics["fallback_errors"])
               if diagnostics["fallback_errors"] else "")
        )

    def _ai_preview_failed(self, generation: int, message: str) -> None:
        if generation == self.preview_generation:
            self.ai_requested = False
            self.ai_toggle.setEnabled(bool(self.preview_boxes))
            self.ai_toggle.setText("Повторить AI-ретушь")
            self.ai_toggle.setProperty("applied", False)
            self.ai_toggle.style().unpolish(self.ai_toggle)
            self.ai_toggle.style().polish(self.ai_toggle)
            self._save_current_photo_settings()
            if self.image_path is not None:
                self.queue.set_photo_progress(str(self.image_path), -1, message)
            self.preview.processed_border = False
            self.preview.update()
            self.status.setText(f"AI недоступен: {message}")
            QMessageBox.warning(self, "AI", message)

    def _photo_settings_key(self, path: Path) -> str:
        digest = hashlib.sha256(str(path.resolve()).encode("utf-8")).hexdigest()
        return f"photos/{digest}"

    def _get_photo_settings(self, path: Path) -> dict[str, object]:
        value = self.settings.value(self._photo_settings_key(path), {})
        return dict(value) if isinstance(value, dict) else {}

    def _save_current_photo_settings(self) -> None:
        if self.image_path is None:
            return
        path_key = str(self.image_path.resolve())
        self.photo_strengths[path_key] = self.strength.value()
        self.settings.setValue(self._photo_settings_key(self.image_path), {
            "retouch_strength": self.strength.value(),
            "lut_id": self.preset_combo.currentData(),
            "lut_strength": self.lut_strength.value(),
        })
        self.settings.sync()

    def _strength_changed(self, value: int) -> None:
        if self.image_path is not None:
            self.photo_strengths[str(self.image_path.resolve())] = value
        self._save_current_photo_settings()
        self._schedule_render()

    def _lut_strength_changed(self, value: int) -> None:
        self._save_current_photo_settings()
        self._schedule_render()

    def _preset_changed(self, *_: object) -> None:
        self._save_current_photo_settings()
        self._schedule_render()

    def _schedule_render(self, *_: object) -> None:
        self.preview_timer.start()

    def _reload_lut_presets(self, selected_id: str | None = None) -> None:
        current = selected_id if selected_id is not None else self.preset_combo.currentData()
        self.preset_combo.blockSignals(True)
        self.preset_combo.clear()
        self.preset_combo.addItem("Без LUT", None)
        for group_name, presets in list_lut_groups():
            self.preset_combo.addItem(f"— {group_name} —", None)
            header_index = self.preset_combo.count() - 1
            header_item = self.preset_combo.model().item(header_index)
            if header_item is not None:
                header_item.setEnabled(False)
            for lut_id, lut_name in presets:
                self.preset_combo.addItem(lut_name, lut_id)
        index = self.preset_combo.findData(current)
        self.preset_combo.setCurrentIndex(max(index, 0))
        self.preset_combo.blockSignals(False)

    def import_lut_dialog(self) -> None:
        filename, _ = QFileDialog.getOpenFileName(self, "Добавить пользовательский LUT", "", "3D LUT (*.cube);;Все файлы (*)")
        if not filename:
            return
        try:
            lut_id = import_lut(filename)
            self._reload_lut_presets(lut_id)
            if self.original is not None:
                self.render()
            self.status.setText("LUT добавлен: " + Path(filename).name)
        except (OSError, ValueError) as exc:
            QMessageBox.warning(self, "Не удалось добавить LUT", str(exc))

    def render(self, *_: object) -> None:
        if self.preview_original is None:
            return
        self.preview_result = self.preview_original.copy()
        if self.preview_mask is not None and self.preview_ai is not None:
            self.preview_result = blend_masked_preview(
                self.preview_original, self.preview_ai, self.preview_mask,
                self.strength.value(),
            )
        if self.body_operations and self.preview_person_mask is not None:
            self.preview_result = apply_body_warp(
                self.preview_result, self.preview_person_mask, self.body_operations,
                lock_background=self.lock_background.isChecked(),
            )
        self.preset_combo.setEnabled(True)
        preset_id = self.preset_combo.currentData()
        if preset_id:
            try:
                self.preview_result = apply_color_lut(
                    self.preview_result, preset_id, self.lut_strength.value()
                )
            except (OSError, RuntimeError, ValueError) as exc:
                self.status.setText(f"Ошибка применения LUT: {exc}")
        self._show(self.preview_original if self.show_original else self.preview_result)
        if self.preview_mask is not None and not np.any(self.preview_mask):
            self.status.setText("Лицо не обнаружено • LUT работает независимо от ретуши")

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
        self.compare_button.setChecked(not self.show_original)
        self._show(self.preview_original if self.show_original else self.preview_result)

    def save_image(self) -> None:
        if self.original is None or self.image_path is None:
            return
        if self.worker is not None or self.export_worker is not None:
            return
        filename, selected_filter = QFileDialog.getSaveFileName(
            self, "Экспорт фото",
            str(self.image_path.with_name(f"{self.image_path.stem}_AP.jpg")),
            "JPEG (*.jpg *.jpeg);;TIFF (*.tif *.tiff)"
        )
        if not filename:
            return
        if not Path(filename).suffix:
            filename += ".jpg" if "JPEG" in selected_filter else ".tif"
        elif Path(filename).suffix.lower() not in {".jpg", ".jpeg", ".tif", ".tiff"}:
            filename = str(Path(filename).with_suffix(".jpg" if "JPEG" in selected_filter else ".tif"))

        self._quiesce_preview_workers()
        self.open_button.setEnabled(False)
        self.queue.setEnabled(False)
        self.export_button.setEnabled(False)
        self.run_button.setEnabled(False)
        self.strength.setEnabled(False)
        self.lut_strength.setEnabled(False)
        self.ai_toggle.setEnabled(False)
        self.body_toggle.setEnabled(False)
        self.body_strength.setEnabled(False)
        self.lock_background.setEnabled(False)
        self.body_undo_button.setEnabled(False)
        self.body_clear_button.setEnabled(False)
        self.status.setText("Экспорт исходного разрешения в фоновом потоке…")
        self.export_worker = ExportWorker(
            self.original,
            Path(filename),
            self.strength.value(),
            [dict(operation) for operation in self.body_operations],
            self.lock_background.isChecked(),
            self.preset_combo.currentData(),
            str(self.image_path.resolve()) in self.ai_enabled_paths,
            self.lut_strength.value(),
        )
        self.export_progress.setValue(0)
        self.export_progress.setFormat("%p% • подготовка")
        self.export_progress.show()
        self.export_worker.progress.connect(self._single_export_progress)
        self.export_worker.finished_ok.connect(self._export_succeeded)
        self.export_worker.failed.connect(self._export_failed)
        self.export_worker.finished.connect(self._export_worker_finished)
        self.export_worker.start()

    def _single_export_progress(self, value: int, message: str) -> None:
        self.export_progress.setValue(value)
        self.export_progress.setFormat(f"%p% • {message}")

    def _export_worker_finished(self) -> None:
        self.export_progress.hide()
        self.export_worker = None
        self._finish_export_ui()
        self._resume_current_preview()

    def _finish_export_ui(self) -> None:
        self.open_button.setEnabled(True)
        self.queue.setEnabled(True)
        self.export_button.setEnabled(self.original is not None)
        self.preset_combo.setEnabled(self.original is not None)
        self.strength.setEnabled(True)
        self.ai_toggle.setEnabled(bool(self.preview_boxes))
        self.lut_strength.setEnabled(True)
        self._update_run_state()
        body_available = self.preview_person_mask is not None
        self.body_toggle.setEnabled(body_available)
        body_enabled = body_available and self.body_toggle.isChecked()
        self.body_strength.setEnabled(body_enabled)
        self.lock_background.setEnabled(body_enabled)
        self.body_undo_button.setEnabled(body_enabled and bool(self.body_operations))
        self.body_clear_button.setEnabled(body_enabled and bool(self.body_operations))

    def _export_succeeded(self, message: str) -> None:
        self.status.setText(message)

    def _export_failed(self, message: str) -> None:
        self.export_progress.setFormat("Ошибка экспорта")
        self.status.setText(f"Ошибка экспорта: {message}")
        QMessageBox.warning(self, "Auto-Portraits", message)

    def _setup_tray_icon(self) -> None:
        if not QSystemTrayIcon.isSystemTrayAvailable():
            return
        icon = _application_icon()
        if icon.isNull():
            return
        self.tray_icon = QSystemTrayIcon(icon, self)
        self.tray_icon.setToolTip("Auto-Portraits")
        menu = QMenu(self)
        open_action = QAction("Открыть Auto-Portraits", self)
        open_action.triggered.connect(self.showNormal)
        open_action.triggered.connect(self.raise_)
        open_action.triggered.connect(self.activateWindow)
        exit_action = QAction("Выход", self)
        exit_action.triggered.connect(QApplication.quit)
        menu.addAction(open_action)
        menu.addSeparator()
        menu.addAction(exit_action)
        self.tray_icon.setContextMenu(menu)
        self.tray_icon.activated.connect(self._tray_activated)
        self.tray_icon.show()

    def _tray_activated(self, reason: QSystemTrayIcon.ActivationReason) -> None:
        if reason in (QSystemTrayIcon.ActivationReason.Trigger,
                      QSystemTrayIcon.ActivationReason.DoubleClick):
            self.showNormal()
            self.raise_()
            self.activateWindow()

    def closeEvent(self, event: object) -> None:
        if self.worker is not None and self.worker.isRunning():
            self.worker.cancel()
            self.worker.wait()
        self._quiesce_preview_workers()
        for worker in self.thumbnail_workers:
            if worker.isRunning():
                worker.wait()
        if self.export_worker is not None and self.export_worker.isRunning():
            self.export_worker.wait()
        if self.ai_worker is not None and self.ai_worker.isRunning():
            self.ai_worker.wait()
        event.accept()


def _face_runtime_self_test() -> int:
    """Load the bundled face model and run a synthetic, photo-free inference probe."""
    report = Path(
        os.environ.get(
            "HUMANPRO_SELF_TEST_REPORT",
            str(Path.cwd() / "humanpro-face-runtime-selftest.txt"),
        )
    )
    masker = None
    try:
        model_path = download_asset("face_landmarker")
        masker = FaceMasker(model_path, download_asset("face_parsing"))
        probe = np.zeros((96, 96, 3), dtype=np.uint8)
        mask = masker.mask(probe)
        parsed = masker.parser.predict_labels(probe)
        if parsed.shape != probe.shape[:2] or parsed.dtype != np.uint8:
            raise RuntimeError(f"Unexpected BiSeNet output: {parsed.shape}, {parsed.dtype}")
        if mask.shape != probe.shape[:2] or mask.dtype != np.uint8:
            raise RuntimeError(
                f"Unexpected face-mask output: shape={mask.shape}, dtype={mask.dtype}"
            )
        report.write_text(
            f"OK\\nmodel={model_path}\\nprobe={mask.shape[1]}x{mask.shape[0]}",
            encoding="utf-8",
        )
        return 0
    except (RuntimeError, OSError, ValueError, ImportError, cv2.error) as exc:
        report.write_text(
            f"FAILED\\n{type(exc).__name__}: {exc}",
            encoding="utf-8",
        )
        return 21
    finally:
        if masker is not None:
            masker.close()


def _abpn_runtime_self_test() -> int:
    """Load both pinned ABPN graphs and run a real synthetic inference pass."""
    report = Path(
        os.environ.get(
            "HUMANPRO_ABPN_SELF_TEST_REPORT",
            str(Path.cwd() / "humanpro-abpn-runtime-selftest.txt"),
        )
    )
    try:
        engine = get_abpn_engine()
        probe = np.full((160, 160, 3), 112, dtype=np.uint8)
        mask = np.full((160, 160), 255, dtype=np.uint8)
        output = engine.retouch(probe, mask, [(20, 15, 140, 145)], strength=0.6)
        if output.shape != probe.shape or output.dtype != np.uint8:
            raise RuntimeError(f"Unexpected ABPN output: {output.shape}/{output.dtype}")
        if not np.isfinite(output).all():
            raise RuntimeError("ABPN output contains NaN/Inf")
        report.write_text(
            f"OK\\nshape={output.shape}\\nmodels=ABPN smoothing + blemish detector",
            encoding="utf-8",
        )
        return 0
    except (RuntimeError, OSError, ValueError, ImportError, cv2.error) as exc:
        report.write_text(f"FAILED\\n{type(exc).__name__}: {exc}", encoding="utf-8")
        return 22


def main() -> int:
    if "--self-test-face-runtime" in sys.argv[1:]:
        return _face_runtime_self_test()
    if "--self-test-abpn-runtime" in sys.argv[1:]:
        return _abpn_runtime_self_test()

    app = QApplication(sys.argv[:1])
    app.setStyle("Fusion")
    app.setApplicationName("AP")
    app.setApplicationDisplayName("Auto-Portraits")
    app.setOrganizationName("AP")
    window = HumanProWindow()
    window.show()
    return app.exec()
