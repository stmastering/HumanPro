from PySide6.QtCore import QSize

from humanpro.batch_grid import collect_image_paths, thumbnail_tile_size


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
