from PySide6.QtCore import QSize

from humanpro.batch_grid import thumbnail_tile_size


def test_portrait_photo_gets_tall_thumbnail_tile():
    assert thumbnail_tile_size(1200, 1800) == QSize(132, 204)


def test_landscape_photo_gets_wide_thumbnail_tile():
    assert thumbnail_tile_size(1800, 1200) == QSize(204, 132)


def test_square_photo_gets_square_thumbnail_tile():
    assert thumbnail_tile_size(1200, 1200) == QSize(164, 164)
