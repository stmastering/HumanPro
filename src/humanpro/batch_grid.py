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
    QToolButton,
    QWidget,
)


def thumbnail_tile_size(width: int, height: int) -> QSize:
    """Fixed filmstrip card size; the image itself keeps its original aspect ratio."""
    return QSize(150, 132)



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
        self.name = QLabel(Path(filename).name, self)
        self.name.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.name.setToolTip(filename)
        self.name.setStyleSheet("color:#c9c9c9;font-size:11px;padding:1px 3px;")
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
        self.preview.setGeometry(5, 5, width - 10, height - 34)
        self.name.setGeometry(5, height - 27, width - 10, 20)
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
        # Use each item's sizeHint rather than IconMode's implicit grid cells.
        # Mixed portrait/landscape thumbnails then stay in one non-overlapping row.
        self.setViewMode(QListView.ViewMode.IconMode)
        self.setFlow(QListView.Flow.LeftToRight)
        self.setWrapping(False)
        self.setResizeMode(QListView.ResizeMode.Fixed)
        self.setMovement(QListView.Movement.Snap)
        self.setUniformItemSizes(False)
        self.setGridSize(QSize(158, 140))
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
            "QListWidget::item{background:#252930;border:1px solid #343a44;"
            "border-radius:8px;}"
            "QListWidget::item:hover{background:#303640;border:1px solid #59616e;}"
            "QListWidget::item:selected{background:#332d27;border:2px solid #c58b58;}"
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
