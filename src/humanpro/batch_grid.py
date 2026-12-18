from __future__ import annotations

# ruff: noqa: I001

from pathlib import Path

from PySide6.QtCore import QRect, QSize, Qt, QThread, Signal
from PySide6.QtGui import QImage, QImageReader, QPainter, QPen, QPixmap

from humanpro.image_io import RAW_SUFFIXES, decode_image
from PySide6.QtWidgets import (
    QAbstractItemView,
    QListView,
    QListWidget,
    QStyledItemDelegate,
    QStyle,
    QStyleOptionViewItem,
)

SUPPORTED_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".tif", ".tiff", *RAW_SUFFIXES}
THUMBNAIL_ROLE = int(Qt.ItemDataRole.UserRole) + 1
PROGRESS_ROLE = int(Qt.ItemDataRole.UserRole) + 2
PROGRESS_STATUS_ROLE = int(Qt.ItemDataRole.UserRole) + 3
TILE_SIZE = QSize(166, 108)
CELL_SIZE = QSize(182, 124)


def collect_image_paths(paths: list[Path]) -> list[Path]:
    """Expand dropped files/folders into a stable, de-duplicated image list."""
    collected: list[Path] = []
    seen: set[Path] = set()
    for entry in paths:
        entry = Path(entry)
        if entry.is_dir():
            candidates = sorted(
                (p for p in entry.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED_IMAGE_SUFFIXES),
                key=lambda p: str(p).casefold(),
            )
        else:
            candidates = [entry] if entry.is_file() and entry.suffix.lower() in SUPPORTED_IMAGE_SUFFIXES else []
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
    return TILE_SIZE


class ThumbnailWorker(QThread):
    thumbnail_ready = Signal(str, object, int, int)

    def __init__(self, paths: list[Path]) -> None:
        super().__init__()
        self.paths = paths

    def run(self) -> None:
        for path in self.paths:
            try:
                if path.suffix.lower() in RAW_SUFFIXES:
                    bgr = decode_image(path)
                    rgb = bgr[..., ::-1].copy()
                    height, width = rgb.shape[:2]
                    source = QImage(
                        rgb.data, width, height, int(rgb.strides[0]),
                        QImage.Format.Format_RGB888,
                    ).copy()
                else:
                    reader = QImageReader(str(path))
                    reader.setAutoTransform(True)
                    source = reader.read()
                if source.isNull():
                    continue
                width, height = source.width(), source.height()
                thumbnail = source.scaled(
                    360, 360,
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation,
                )
                self.thumbnail_ready.emit(str(path), thumbnail, width, height)
            except (OSError, RuntimeError, ValueError):
                continue


class BatchGrid(QListWidget):
    """Horizontal filmstrip: thumbnails are painted from item data, not child widgets."""
    files_dropped = Signal(list)
    remove_requested = Signal(str)

    def __init__(self) -> None:
        super().__init__()
        self.setViewMode(QListView.ViewMode.IconMode)
        self.setFlow(QListView.Flow.LeftToRight)
        self.setWrapping(False)
        self.setResizeMode(QListView.ResizeMode.Fixed)
        self.setMovement(QListView.Movement.Static)
        self.setUniformItemSizes(True)
        self.setGridSize(CELL_SIZE)
        self.setIconSize(QSize(1, 1))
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
        self.setWordWrap(False)
        self.setItemDelegate(_FilmstripDelegate(self))
        self.setStyleSheet(
            "QListWidget{background:#17191d;border:1px solid #353a42;border-radius:8px;padding:6px;}"
            "QListWidget::item{background:transparent;border:0;padding:0;}"
        )

    def set_photo_progress(self, filename: str, value: int, status: str = "") -> None:
        """Update one photo's progress indicator by its full path."""
        target = str(Path(filename).resolve())
        for row in range(self.count()):
            item = self.item(row)
            item_path = str(Path(str(item.data(Qt.ItemDataRole.UserRole))).resolve())
            if item_path == target:
                item.setData(PROGRESS_ROLE, max(-1, min(100, int(value))))
                item.setData(PROGRESS_STATUS_ROLE, status)
                self.viewport().update(self.visualItemRect(item))
                return

    def wheelEvent(self, event) -> None:
        delta = event.angleDelta().y() or event.angleDelta().x()
        if delta:
            self.horizontalScrollBar().setValue(self.horizontalScrollBar().value() - delta)
            event.accept()
            return
        super().wheelEvent(event)

    def mousePressEvent(self, event) -> None:
        item = self.itemAt(event.position().toPoint())
        if item is not None and event.button() == Qt.MouseButton.LeftButton:
            rect = self.visualItemRect(item)
            close_rect = QRect(rect.right() - 29, rect.top() + 4, 23, 23)
            if close_rect.contains(event.position().toPoint()):
                self.remove_requested.emit(str(item.data(Qt.ItemDataRole.UserRole)))
                event.accept()
                return
        super().mousePressEvent(event)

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
            paths = [Path(url.toLocalFile()) for url in mime.urls() if url.isLocalFile() and url.toLocalFile()]
            if paths:
                self.files_dropped.emit(paths)
                event.acceptProposedAction()
            else:
                event.ignore()
            return
        super().dropEvent(event)


class _FilmstripDelegate(QStyledItemDelegate):
    def paint(self, painter: QPainter, option: QStyleOptionViewItem, index) -> None:
        rect = option.rect.adjusted(8, 8, -8, -8)
        selected = bool(option.state & QStyle.StateFlag.State_Selected)
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(QPen(Qt.GlobalColor.transparent, 0))
        painter.setBrush(Qt.GlobalColor.black)
        painter.drawRoundedRect(rect, 7, 7)
        pixmap = index.data(THUMBNAIL_ROLE)
        image_area = rect.adjusted(0, 0, 0, -18)
        if isinstance(pixmap, QPixmap) and not pixmap.isNull():
            target = pixmap.size()
            target.scale(image_area.size(), Qt.AspectRatioMode.KeepAspectRatio)
            image_rect = QRect(0, 0, target.width(), target.height())
            image_rect.moveCenter(image_area.center())
            painter.drawPixmap(image_rect, pixmap)

        progress = index.data(PROGRESS_ROLE)
        if isinstance(progress, int) and progress >= 0:
            bar = QRect(rect.left() + 2, rect.bottom() - 10, rect.width() - 39, 5)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(Qt.GlobalColor.darkGray)
            painter.drawRoundedRect(bar, 2, 2)
            fill = QRect(bar)
            fill.setWidth(round(bar.width() * progress / 100))
            if fill.width() > 0:
                painter.setBrush(Qt.GlobalColor.green if progress == 100 else Qt.GlobalColor.cyan)
                painter.drawRoundedRect(fill, 2, 2)
            painter.setPen(Qt.GlobalColor.white)
            painter.drawText(
                QRect(rect.right() - 34, rect.bottom() - 16, 32, 16),
                Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                f"{progress}%",
            )
        elif index.data(PROGRESS_STATUS_ROLE):
            painter.setPen(Qt.GlobalColor.red)
            painter.drawText(
                QRect(rect.right() - 34, rect.bottom() - 16, 32, 16),
                Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                "!",
            )

        border = Qt.GlobalColor.darkGray if not selected else Qt.GlobalColor.cyan
        painter.setPen(QPen(border, 2 if selected else 1))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRoundedRect(rect, 7, 7)
        close_rect = QRect(rect.right() - 25, rect.top() + 4, 21, 21)
        painter.setPen(QPen(Qt.GlobalColor.white, 1))
        painter.setBrush(Qt.GlobalColor.black)
        painter.drawEllipse(close_rect)
        painter.drawText(close_rect, Qt.AlignmentFlag.AlignCenter, "×")
        painter.restore()
