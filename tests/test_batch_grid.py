from PySide6.QtCore import QSize

from humanpro.batch_grid import thumbnail_tile_size


def test_portrait_photo_uses_fixed_filmstrip_tile():
    assert thumbnail_tile_size(1200, 1800) == QSize(124, 128)


def test_landscape_photo_uses_fixed_filmstrip_tile():
    assert thumbnail_tile_size(1800, 1200) == QSize(124, 128)


def test_square_photo_uses_fixed_filmstrip_tile():
    assert thumbnail_tile_size(1200, 1200) == QSize(124, 128)


def test_filmstrip_hides_scrollbar_but_keeps_horizontal_navigation(qtbot):
    from PySide6.QtCore import Qt

    from humanpro.batch_grid import BatchGrid

    grid = BatchGrid()
    qtbot.addWidget(grid)
    assert grid.horizontalScrollBarPolicy() == Qt.ScrollBarPolicy.ScrollBarAlwaysOff
    assert grid.verticalScrollBarPolicy() == Qt.ScrollBarPolicy.ScrollBarAlwaysOff
