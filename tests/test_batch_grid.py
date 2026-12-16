import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtCore import QSize
from PySide6.QtWidgets import QApplication, QListView, QListWidgetItem

from humanpro.batch_grid import (
    BatchGrid,
    ThumbnailTile,
    collect_image_paths,
    thumbnail_tile_size,
)


@pytest.fixture
def qt_app():
    app = QApplication.instance() or QApplication([])
    yield app


def test_portrait_photo_uses_fixed_filmstrip_tile():
    assert thumbnail_tile_size(1200, 1800) == QSize(166, 124)


def test_landscape_photo_uses_fixed_filmstrip_tile():
    assert thumbnail_tile_size(1800, 1200) == QSize(166, 124)


def test_square_photo_uses_fixed_filmstrip_tile():
    assert thumbnail_tile_size(1200, 1200) == QSize(166, 124)


def test_collect_image_paths_expands_nested_folders_and_filters_files(tmp_path):
    root = tmp_path / "photos"
    nested = root / "nested"
    nested.mkdir(parents=True)
    first = root / "01.jpg"
    second = nested / "02.PNG"
    ignored = nested / "notes.txt"
    first.write_bytes(b"photo")
    second.write_bytes(b"photo")
    ignored.write_text("not an image", encoding="utf-8")

    assert collect_image_paths([root]) == [first, second]


def test_collect_image_paths_deduplicates_files_and_folder_contents(tmp_path):
    folder = tmp_path / "photos"
    folder.mkdir()
    photo = folder / "one.webp"
    photo.write_bytes(b"photo")

    assert collect_image_paths([photo, folder, photo]) == [photo]



def test_filmstrip_thumbnail_item_is_inside_horizontal_viewport(qt_app):
    queue = BatchGrid()
    queue.resize(700, 166)
    tile = ThumbnailTile("portrait.jpg", 1200, 1800)
    item = QListWidgetItem()
    queue.addItem(item)
    queue.setItemWidget(item, tile)
    item.setSizeHint(tile.sizeHint())
    queue.show()
    qt_app.processEvents()

    assert queue.viewMode() == QListView.ViewMode.ListMode
    assert queue.flow() == QListView.Flow.LeftToRight
    assert queue.isWrapping() is False
    assert queue.viewport().rect().intersects(queue.visualRect(item))
    assert queue.visualRect(item).height() >= tile.height()
    queue.close()
