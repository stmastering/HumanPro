import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtCore import QPoint, QSize, Qt
from PySide6.QtGui import QImage, QPainter, QPixmap
from pathlib import Path
from PySide6.QtWidgets import QApplication, QListView, QListWidgetItem

from humanpro.batch_grid import (
    CELL_SIZE,
    THUMBNAIL_ROLE,
    BatchGrid,
    collect_image_paths,
    thumbnail_tile_size,
)


# Keep the QApplication wrapper alive for the entire test module.  PySide
# can abort during garbage collection if the Python wrapper is collected
# between tests while Qt-owned objects are still being finalized.
_QT_APP = None
_TEST_TMP_ROOT = None


@pytest.fixture(scope="session", autouse=True)
def _prepare_test_tmp_root(tmp_path_factory):
    global _TEST_TMP_ROOT
    _TEST_TMP_ROOT = tmp_path_factory.mktemp("batch-grid")


def _test_tmp_path(name: str) -> Path:
    path = _TEST_TMP_ROOT / name
    path.mkdir(parents=True, exist_ok=True)
    return path


@pytest.fixture(scope="session")
def qt_app():
    global _QT_APP
    if _QT_APP is None:
        _QT_APP = QApplication.instance() or QApplication([])
    yield _QT_APP


def test_portrait_photo_uses_fixed_filmstrip_tile():
    assert thumbnail_tile_size(1200, 1800) == QSize(124, 88)


def test_landscape_photo_uses_fixed_filmstrip_tile():
    assert thumbnail_tile_size(1800, 1200) == QSize(124, 88)


def test_square_photo_uses_fixed_filmstrip_tile():
    assert thumbnail_tile_size(1200, 1200) == QSize(124, 88)


def test_filmstrip_cells_are_compact():
    assert CELL_SIZE == QSize(136, 100)


def test_collect_image_paths_expands_nested_folders_and_filters_files(tmp_path):
    root = tmp_path / "photos"
    nested = root / "nested"
    nested.mkdir(parents=True)
    first = root / "01.jpg"
    second = nested / "02.NEF"
    ignored = nested / "notes.txt"
    unsupported = nested / "preview.png"
    first.write_bytes(b"photo")
    second.write_bytes(b"photo")
    ignored.write_text("not an image", encoding="utf-8")
    unsupported.write_bytes(b"not included")

    assert collect_image_paths([root]) == [first, second]


def test_collect_image_paths_deduplicates_files_and_folder_contents(tmp_path):
    folder = tmp_path / "photos"
    folder.mkdir()
    photo = folder / "one.tiff"
    photo.write_bytes(b"photo")

    assert collect_image_paths([photo, folder, photo]) == [photo]


def test_filmstrip_paints_thumbnail_from_item_data(qt_app):
    queue = BatchGrid()
    queue.resize(760, 190)
    item = QListWidgetItem()
    item.setSizeHint(CELL_SIZE)
    queue.addItem(item)
    pixmap = QPixmap(80, 60)
    pixmap.fill(Qt.GlobalColor.red)
    item.setData(THUMBNAIL_ROLE, pixmap)
    queue.show()
    qt_app.processEvents()

    assert queue.viewMode() == QListView.ViewMode.IconMode
    assert queue.flow() == QListView.Flow.LeftToRight
    assert queue.isWrapping() is False
    item_rect = queue.visualRect(queue.indexFromItem(item))
    assert queue.viewport().rect().intersects(item_rect)

    rendered = QImage(queue.viewport().size(), QImage.Format.Format_ARGB32)
    rendered.fill(Qt.GlobalColor.transparent)
    painter = QPainter(rendered)
    option = queue.viewOptions()
    option.rect = item_rect
    option.widget = queue
    queue.itemDelegate().paint(
        painter, option, queue.indexFromItem(item)
    )
    painter.end()
    assert any(
        rendered.pixelColor(x, y).red() > 180
        and rendered.pixelColor(x, y).green() < 80
        for y in range(rendered.height())
        for x in range(rendered.width())
    )
    queue.close()


def test_thumbnail_worker_reads_and_emits_real_image(qt_app):
    from humanpro.batch_grid import ThumbnailWorker

    image_path = _test_tmp_path("thumbnail") / "миниатюра.jpg"
    image = QImage(320, 240, QImage.Format.Format_RGB32)
    image.fill(Qt.GlobalColor.red)
    assert image.save(str(image_path), "JPEG")

    worker = ThumbnailWorker([image_path])
    received = []
    worker.thumbnail_ready.connect(
        lambda path, thumbnail, width, height: received.append(
            (path, thumbnail, width, height)
        )
    )
    worker.start()
    assert worker.wait(5000)
    qt_app.processEvents()

    assert len(received) == 1
    path, thumbnail, width, height = received[0]
    assert path == str(image_path)
    assert isinstance(thumbnail, QImage)
    assert not thumbnail.isNull()
    assert (width, height) == (320, 240)
    assert not QPixmap.fromImage(thumbnail).isNull()


def test_ctrl_click_selects_without_checking_and_checkbox_applies_to_selection(qt_app):
    from PySide6.QtCore import QPoint
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QListWidgetItem

    queue = BatchGrid()
    queue.resize(420, 140)
    items = []
    for index in range(2):
        item = QListWidgetItem()
        item.setData(Qt.ItemDataRole.UserRole, str(_test_tmp_path("selection") / f"photo-{index}.jpg"))
        item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
        item.setCheckState(Qt.CheckState.Unchecked)
        item.setSizeHint(CELL_SIZE)
        queue.addItem(item)
        items.append(item)
    queue.show()
    qt_app.processEvents()

    first_rect = queue.visualItemRect(items[0])
    second_rect = queue.visualItemRect(items[1])
    QTest.mouseClick(queue.viewport(), Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, first_rect.center())
    QTest.mouseClick(queue.viewport(), Qt.MouseButton.LeftButton, Qt.KeyboardModifier.ControlModifier, second_rect.center())
    assert items[0].isSelected() and items[1].isSelected()
    assert all(item.checkState() == Qt.CheckState.Unchecked for item in items)

    check_point = first_rect.topLeft() + QPoint(15, 15)
    QTest.mouseClick(queue.viewport(), Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, check_point)
    assert all(item.checkState() == Qt.CheckState.Checked for item in items)

    QTest.mouseClick(queue.viewport(), Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, check_point)
    assert all(item.checkState() == Qt.CheckState.Unchecked for item in items)
    queue.close()


def test_checkbox_is_15px_red_and_visible_after_click(qt_app):
    from PySide6.QtCore import QPoint
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QListWidgetItem

    queue = BatchGrid()
    queue.resize(420, 140)
    item = QListWidgetItem()
    item.setData(Qt.ItemDataRole.UserRole, str(_test_tmp_path("red-checkbox") / "selected.jpg"))
    item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
    item.setCheckState(Qt.CheckState.Unchecked)
    item.setSizeHint(CELL_SIZE)
    queue.addItem(item)
    queue.show()
    qt_app.processEvents()

    item_rect = queue.visualItemRect(item)
    click_point = item_rect.topLeft() + QPoint(17, 16)
    QTest.mouseClick(
        queue.viewport(), Qt.MouseButton.LeftButton,
        Qt.KeyboardModifier.NoModifier, click_point,
    )
    qt_app.processEvents()
    assert item.checkState() == Qt.CheckState.Checked

    rendered = QImage(queue.viewport().size(), QImage.Format.Format_ARGB32)
    rendered.fill(Qt.GlobalColor.transparent)
    painter = QPainter(rendered)
    option = queue.viewOptions()
    option.rect = item_rect
    option.widget = queue
    queue.itemDelegate().paint(
        painter, option, queue.indexFromItem(item)
    )
    painter.end()

    check_left = item_rect.left() + 10
    check_top = item_rect.top() + 9
    red_pixel = rendered.pixelColor(check_left + 3, check_top + 3)
    assert red_pixel.red() > 180
    assert red_pixel.red() > red_pixel.green() * 1.8
    queue.close()

 
def test_checkbox_is_transparent_when_unchecked_and_red_when_checked(qt_app):
    queue = BatchGrid()
    queue.resize(420, 140)
    item = QListWidgetItem()
    item.setData(Qt.ItemDataRole.UserRole, str(_test_tmp_path("transparent-checkbox") / "transparent.jpg"))
    item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
    item.setCheckState(Qt.CheckState.Unchecked)
    item.setSizeHint(CELL_SIZE)
    queue.addItem(item)
    queue.show()
    qt_app.processEvents()

    item_rect = queue.visualItemRect(item)
    check_left = item_rect.left() + 10
    check_top = item_rect.top() + 9

    def render_viewport():
        image = QImage(queue.viewport().size(), QImage.Format.Format_ARGB32)
        image.fill(Qt.GlobalColor.transparent)
        painter = QPainter(image)
        option = queue.viewOptions()
        option.rect = item_rect
        option.widget = queue
        queue.itemDelegate().paint(
            painter, option, queue.indexFromItem(item)
        )
        painter.end()
        return image

    unchecked = render_viewport()
    assert unchecked.pixelColor(check_left + 7, check_top + 7).red() < 100

    from PySide6.QtTest import QTest

    QTest.mouseClick(
        queue.viewport(), Qt.MouseButton.LeftButton,
        Qt.KeyboardModifier.NoModifier,
        item_rect.topLeft() + QPoint(17, 16),
    )
    qt_app.processEvents()
    assert item.checkState() == Qt.CheckState.Checked

    checked = render_viewport()
    red_pixels = [
        checked.pixelColor(x, y)
        for y in range(check_top, check_top + 15)
        for x in range(check_left, check_left + 15)
    ]
    assert any(pixel.red() > 180 and pixel.green() < 80 for pixel in red_pixels)
    queue.close()
