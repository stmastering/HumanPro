from __future__ import annotations

# ruff: noqa: I001

from pathlib import Path

from PySide6.QtCore import QRect, QSize, Qt, QThread, Signal
from PySide6.QtGui import QColor, QImageReader, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QAbstractItemView,
    QListView,
    QListWidget,
    QStyledItemDelegate,
    QStyle,
    QStyleOptionViewItem,
)

SUPPORTED_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp"}
THUMBNAIL_ROLE = int(Qt.ItemDataRole.UserRole) + 1
STRENGTH_ROLE = int(Qt.ItemDataRole.UserRole) + 2
TILE_SIZE = QSize(166, 104)
CELL_SIZE = QSize(182, 164)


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
    strength_changed = Signal(str, int)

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
        self._strength_drag_path: str | None = None
        self.setItemDelegate(_FilmstripDelegate(self))
        self.setStyleSheet(
            "QListWidget{background:#17191d;border:1px solid #353a42;border-radius:8px;padding:6px;}"
            "QListWidget::item{background:transparent;border:0;padding:0;}"
        )

    def wheelEvent(self, event) -> None:
        delta = event.angleDelta().y() or event.angleDelta().x()
        if delta:
            self.horizontalScrollBar().setValue(self.horizontalScrollBar().value() - delta)
            event.accept()
            return
        super().wheelEvent(event)

    def set_photo_strength(self, filename: str, value: int) -> None:
        for row in range(self.count()):
            item = self.item(row)
            if item.data(Qt.ItemDataRole.UserRole) == filename:
                item.setData(STRENGTH_ROLE, int(value))
                self.viewport().update(self.visualItemRect(item))
                return

    def _set_strength_from_position(self, item, x: int) -> None:
        rect = self.visualItemRect(item).adjusted(8, 8, -8, -8)
        left, right = rect.left() + 10, rect.right() - 34
        value = int(round(max(0, min(1, (x - left) / max(1, right - left))) * 100))
        item.setData(STRENGTH_ROLE, value)
        filename = str(item.data(Qt.ItemDataRole.UserRole))
        self.strength_changed.emit(filename, value)
        self.viewport().update(rect)

    def mousePressEvent(self, event) -> None:
        item = self.itemAt(event.position().toPoint())
        if item is not None and event.button() == Qt.MouseButton.LeftButton:
            rect = self.visualItemRect(item)
            close_rect = QRect(rect.right() - 29, rect.top() + 4, 23, 23)
            if close_rect.contains(event.position().toPoint()):
                self.remove_requested.emit(str(item.data(Qt.ItemDataRole.UserRole)))
                event.accept()
                return
            slider_y = rect.bottom() - 27
            if slider_y - 9 <= event.position().y() <= slider_y + 9:
                self.setCurrentItem(item)
                self._strength_drag_path = str(item.data(Qt.ItemDataRole.UserRole))
                self._set_strength_from_position(item, int(event.position().x()))
                event.accept()
                return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:
        if self._strength_drag_path is not None:
            item = next((self.item(i) for i in range(self.count())
                         if self.item(i).data(Qt.ItemDataRole.UserRole) == self._strength_drag_path), None)
            if item is not None:
                self._set_strength_from_position(item, int(event.position().x()))
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self._strength_drag_path is not None:
            self._strength_drag_path = None
            event.accept()
            return
        super().mouseReleaseEvent(event)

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
        image_rect = rect.adjusted(0, 0, 0, -34)
        selected = bool(option.state & QStyle.StateFlag.State_Selected)
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(QPen(Qt.GlobalColor.transparent, 0))
        painter.setBrush(Qt.GlobalColor.black)
        painter.drawRoundedRect(image_rect, 7, 7)
        pixmap = index.data(THUMBNAIL_ROLE)
        if isinstance(pixmap, QPixmap) and not pixmap.isNull():
            target = pixmap.size()
            target.scale(image_rect.size(), Qt.AspectRatioMode.KeepAspectRatio)
            thumb_rect = QRect(0, 0, target.width(), target.height())
            thumb_rect.moveCenter(image_rect.center())
            painter.drawPixmap(thumb_rect, pixmap)
        border = Qt.GlobalColor.darkGray if not selected else Qt.GlobalColor.cyan
        painter.setPen(QPen(border, 2 if selected else 1))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRoundedRect(image_rect, 7, 7)
        strength = int(index.data(STRENGTH_ROLE) if index.data(STRENGTH_ROLE) is not None else 70)
        bar_left, bar_right = rect.left() + 10, rect.right() - 34
        bar_y = rect.bottom() - 19
        painter.setPen(QPen(Qt.GlobalColor.darkGray, 4))
        painter.drawLine(bar_left, bar_y, bar_right, bar_y)
        handle_x = round(bar_left + (bar_right - bar_left) * strength / 100)
        painter.setPen(QPen(QColor("#d97732"), 4))
        painter.drawLine(bar_left, bar_y, handle_x, bar_y)
        painter.setPen(QPen(QColor("#f0a15e"), 1))
        painter.setBrush(QColor("#f0a15e"))
        painter.drawEllipse(QRect(handle_x - 5, bar_y - 5, 10, 10))
        painter.setPen(QPen(Qt.GlobalColor.white, 1))
        painter.drawText(QRect(bar_right + 3, bar_y - 10, 31, 20), Qt.AlignmentFlag.AlignCenter, f"{strength}%")
        close_rect = QRect(rect.right() - 25, rect.top() + 4, 21, 21)
        painter.setPen(QPen(Qt.GlobalColor.white, 1))
        painter.setBrush(Qt.GlobalColor.black)
        painter.drawEllipse(close_rect)
        painter.drawText(close_rect, Qt.AlignmentFlag.AlignCenter, "×")
        painter.restore()
