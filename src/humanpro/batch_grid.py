from __future__ import annotations

# ruff: noqa: I001

from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import QSize, Qt, QThread, Signal
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QAbstractItemView,
    QLabel,
    QListView,
    QListWidget,
    QToolButton,
    QWidget,
)


SUPPORTED_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp"}


def collect_image_paths(paths: list[Path]) -> list[Path]:
    """Expand dropped files/folders into a stable, de-duplicated image list."""
    collected: list[Path] = []
    seen: set[Path] = set()
    for entry in paths:
        entry = Path(entry)
        if entry.is_dir():
            candidates = sorted(
                (
                    candidate
                    for candidate in entry.rglob("*")
                    if candidate.is_file()
                    and candidate.suffix.lower() in SUPPORTED_IMAGE_SUFFIXES
                ),
                key=lambda candidate: str(candidate).casefold(),
            )
        else:
            candidates = (
                [entry]
                if entry.is_file()
                and entry.suffix.lower() in SUPPORTED_IMAGE_SUFFIXES
                else []
            )
        for candidate in candidates:
            try:
                resolved = candidate.resolve()
            except OSError:
                continue
            if resolved not in seen:
                seen.add(resolved)
                collected.append(candidate)
    return collected


def thumbnail_tile_size(width: int, height: int) -> QSize:
    """Fixed filmstrip card size; the image itself keeps its original aspect ratio."""
    return QSize(166, 124)


class ThumbnailTile(QWidget):
    remove_requested = Signal(str)

    def __init__(self, filename: str, width: int, height: int) -> None:
        super().__init__()
        self.filename = filename
        self.tile_size = thumbnail_tile_size(width, height)
        self.preview = QLabel("Загрузка…", self)
        self.preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview.setStyleSheet(
            "background:#141414;color:#777;border:1px solid #343434;border-radius:6px;"
        )
        self.preview.setToolTip(filename)
        self.close_button = QToolButton(self)
        self.close_button.setText("×")
        self.close_button.setToolTip("Убрать фотографию из плёнки")
        self.close_button.setStyleSheet(
            "QToolButton{background:rgba(20,20,20,220);color:#f0f0f0;border:1px solid #777;"
            "border-radius:11px;font-size:17px;font-weight:bold;}"
            "QToolButton:hover{background:#a34b42;border-color:#e6a49b;}"
        )
        self.close_button.clicked.connect(
            lambda: self.remove_requested.emit(self.filename)
        )
        self._apply_tile_geometry()
        self.setToolTip(filename)

    def _apply_tile_geometry(self) -> None:
        width, height = self.tile_size.width(), self.tile_size.height()
        self.setFixedSize(self.tile_size)
        self.preview.setGeometry(5, 5, width - 10, height - 10)
        self.close_button.setGeometry(width - 29, 4, 23, 23)

    def set_thumbnail(self, pixmap: QPixmap, width: int, height: int) -> None:
        self.tile_size = thumbnail_tile_size(width, height)
        self._apply_tile_geometry()
        if pixmap.isNull():
            self.preview.setText("Не удалось прочитать")
            return
        scaled = pixmap.scaled(
            self.preview.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self.preview.setPixmap(scaled)


class ThumbnailWorker(QThread):
    thumbnail_ready = Signal(str, object, int, int)

    def __init__(self, paths: list[Path]) -> None:
        super().__init__()
        self.paths = paths

    def run(self) -> None:
        for path in self.paths:
            try:
                encoded = np.fromfile(str(path), dtype=np.uint8)
                image = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
                if image is None:
                    continue
                height, width = image.shape[:2]
                scale = min(1.0, 360.0 / max(width, height))
                if scale < 1.0:
                    image = cv2.resize(
                        image,
                        (max(1, round(width * scale)), max(1, round(height * scale))),
                        interpolation=cv2.INTER_AREA,
                    )
                rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                h, w = rgb.shape[:2]
                qimage = QImage(
                    rgb.data, w, h, int(rgb.strides[0]), QImage.Format.Format_RGB888
                ).copy()
                self.thumbnail_ready.emit(str(path), qimage, width, height)
            except (OSError, ValueError, cv2.error):
                continue


class BatchGrid(QListWidget):
    files_dropped = Signal(list)

    def __init__(self) -> None:
        super().__init__()
        # Use a horizontal list with per-item size hints so thumbnails remain
        # visible and selectable without IconMode's implicit grid constraints.
        self.setViewMode(QListView.ViewMode.ListMode)
        self.setFlow(QListView.Flow.LeftToRight)
        self.setWrapping(False)
        self.setResizeMode(QListView.ResizeMode.Fixed)
        self.setMovement(QListView.Movement.Snap)
        self.setUniformItemSizes(False)
        self.setGridSize(QSize())
        self.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.setDragEnabled(True)
        self.setAcceptDrops(True)
        self.setDropIndicatorShown(True)
        self.setDragDropMode(QAbstractItemView.DragDropMode.DragDrop)
        self.setDefaultDropAction(Qt.DropAction.MoveAction)
        self.setSpacing(8)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setHorizontalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.setWordWrap(True)
        self.setStyleSheet(
            "QListWidget{background:#17191d;border:1px solid #353a42;"
            "border-radius:8px;padding:6px;}"
            "QListWidget::item{background:transparent;border:0px;padding:0px;}"
            "QListWidget::item:hover{background:transparent;border:0px;}"
            "QListWidget::item:selected{background:transparent;border:0px;}"
        )

    def wheelEvent(self, event) -> None:
        """Keep the filmstrip scrollbar hidden while preserving wheel navigation."""
        delta = event.angleDelta().y() or event.angleDelta().x()
        if delta:
            bar = self.horizontalScrollBar()
            bar.setValue(bar.value() - delta)
            event.accept()
            return
        super().wheelEvent(event)

    def dragEnterEvent(self, event) -> None:
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
            return
        super().dragEnterEvent(event)

    def dragMoveEvent(self, event) -> None:
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
            return
        super().dragMoveEvent(event)

    def dropEvent(self, event) -> None:
        mime = event.mimeData()
        if mime.hasUrls():
            paths = [
                Path(url.toLocalFile())
                for url in mime.urls()
                if url.isLocalFile() and url.toLocalFile()
            ]
            if paths:
                self.files_dropped.emit(paths)
                event.acceptProposedAction()
            else:
                event.ignore()
            return
        super().dropEvent(event)


__all__ = ["BatchGrid", "ThumbnailTile", "ThumbnailWorker", "thumbnail_tile_size"]
