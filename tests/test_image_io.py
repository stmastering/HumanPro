from __future__ import annotations

import sys
from types import SimpleNamespace

import numpy as np

from humanpro.image_io import RAW_SUFFIXES, decode_image


def test_canon_and_nikon_raw_suffixes_are_supported():
    assert RAW_SUFFIXES == {".cr2", ".cr3", ".nef", ".nrw"}


def test_raw_decode_uses_camera_white_balance_and_returns_bgr(tmp_path, monkeypatch):
    path = tmp_path / "portrait.NEF"
    path.write_bytes(b"raw")
    rgb = np.array([[[255, 0, 0], [0, 0, 255]]], dtype=np.uint8)

    class FakeRaw:
        def __enter__(self):
            return self

        def __exit__(self, *_):
            return None

        def postprocess(self, **kwargs):
            assert kwargs["output_bps"] == 8
            assert kwargs["output_color"] == "srgb"
            assert kwargs["use_camera_wb"] is True
            assert kwargs["no_auto_bright"] is True
            return rgb

    fake_rawpy = SimpleNamespace(
        ColorSpace=SimpleNamespace(sRGB="srgb"),
        imread=lambda filename: FakeRaw(),
    )
    monkeypatch.setitem(sys.modules, "rawpy", fake_rawpy)

    image = decode_image(path)

    np.testing.assert_array_equal(image, rgb[..., ::-1])
