from PySide6.QtCore import QSize

from humanpro.batch_grid import thumbnail_tile_size


def test_portrait_photo_uses_fixed_filmstrip_tile():
    assert thumbnail_tile_size(1200, 1800) == QSize(124, 128)


def test_landscape_photo_uses_fixed_filmstrip_tile():
    assert thumbnail_tile_size(1800, 1200) == QSize(124, 128)


def test_square_photo_uses_fixed_filmstrip_tile():
    assert thumbnail_tile_size(1200, 1200) == QSize(124, 128)


def test_filmstrip_hides_scrollbars_but_keeps_horizontal_navigation():
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QApplication

    from humanpro.batch_grid import BatchGrid

    app = QApplication.instance() or QApplication([])
    grid = BatchGrid()
    assert grid.horizontalScrollBarPolicy() == Qt.ScrollBarPolicy.ScrollBarAlwaysOff
    assert grid.verticalScrollBarPolicy() == Qt.ScrollBarPolicy.ScrollBarAlwaysOff
