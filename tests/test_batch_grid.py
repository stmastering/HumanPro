import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtCore import QSize, Qt
from PySide6.QtGui import QImage, QPixmap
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

    assert queue.viewMode() == QListView.ViewMode.IconMode
    assert queue.flow() == QListView.Flow.LeftToRight
    assert queue.isWrapping() is False
    item_rect = queue.visualRect(queue.indexFromItem(item))
    assert queue.viewport().rect().intersects(item_rect)
    assert item_rect.height() == 140
    assert item_rect.width() == 182
    queue.close()


def test_thumbnail_worker_reads_and_emits_real_image(qt_app, tmp_path):
    from humanpro.batch_grid import ThumbnailWorker

    image_path = tmp_path / "миниатюра.jpg"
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
