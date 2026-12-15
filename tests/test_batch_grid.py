from PySide6.QtCore import QSize

from humanpro.batch_grid import thumbnail_tile_size


def test_portrait_photo_uses_fixed_filmstrip_tile():
    assert thumbnail_tile_size(1200, 1800) == QSize(166, 124)


def test_landscape_photo_uses_fixed_filmstrip_tile():
    assert thumbnail_tile_size(1800, 1200) == QSize(166, 124)


def test_square_photo_uses_fixed_filmstrip_tile():
    assert thumbnail_tile_size(1200, 1200) == QSize(166, 124)
