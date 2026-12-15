from __future__ import annotations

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
    QVBoxLayout,
    QWidget,
)


def thumbnail_tile_size(width: int, height: int) -> QSize:
    """Return a per-photo filmstrip thumbnail size preserving portrait/landscape orientation."""
    width = max(1, int(width))
    height = max(1, int(height))
    ratio = width / height
    if ratio < 0.82:
        return QSize(112, 164)
    if ratio > 1.22:
        return QSize(164, 112)
    return QSize(136, 136)


class ThumbnailTile(QWidget):
    def __init__(self, filename: str, width: int, height: int) -> None:
        super().__init__()
        self.tile_size = thumbnail_tile_size(width, height)
        self.preview = QLabel("Загрузка…")
        self.preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview.setStyleSheet("background:#171717;color:#777;border-radius:4px;")
        self.preview.setMinimumSize(self.tile_size.width() - 12, self.tile_size.height() - 38)
        self.preview.setMaximumSize(self.tile_size.width() - 12, self.tile_size.height() - 38)
        self.name = QLabel(filename)
        self.name.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.name.setToolTip(filename)
        self.name.setStyleSheet("color:#c9c9c9;font-size:10px;")
        self.name.setMaximumWidth(self.tile_size.width() - 8)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(5, 5, 5, 5)
        layout.setSpacing(4)
        layout.addWidget(self.preview, 1)
        layout.addWidget(self.name)
        self.setFixedSize(self.tile_size)

    def set_thumbnail(self, pixmap: QPixmap, width: int, height: int) -> None:
        self.tile_size = thumbnail_tile_size(width, height)
        self.setFixedSize(self.tile_size)
        preview_size = QSize(self.tile_size.width() - 12, self.tile_size.height() - 38)
        self.preview.setMinimumSize(preview_size)
        self.preview.setMaximumSize(preview_size)
        self.name.setMaximumWidth(self.tile_size.width() - 8)
        if pixmap.isNull():
            self.preview.setText("Не удалось\nпрочитать")
            return
        scaled = pixmap.scaled(
            preview_size,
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
        self.setViewMode(QListView.ViewMode.IconMode)
        self.setFlow(QListView.Flow.LeftToRight)
        self.setWrapping(False)
        self.setResizeMode(QListView.ResizeMode.Fixed)
        self.setMovement(QListView.Movement.Snap)
        self.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.setDragEnabled(True)
        self.setAcceptDrops(True)
        self.setDropIndicatorShown(True)
        self.setDragDropMode(QAbstractItemView.DragDropMode.DragDrop)
        self.setDefaultDropAction(Qt.DropAction.MoveAction)
        self.setSpacing(8)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.setWordWrap(True)
        self.setStyleSheet(
            "QListWidget{background:#1b1b1b;border:1px solid #414141;"
            "border-radius:5px;padding:5px;}"
            "QListWidget::item{background:#292929;border:1px solid #3c3c3c;"
            "border-radius:6px;}"
            "QListWidget::item:selected{background:#3a332d;border:1px solid #bd8b5d;}"
        )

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
