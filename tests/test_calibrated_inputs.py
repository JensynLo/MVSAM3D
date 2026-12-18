"""CPU-only regression tests for the calibrated-image CLI."""

import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.test import load_views


def make_fixture(d, *, image_shape, mask_shape):
    view = {
        "image": "view.png",
        "K": [[8, 0, 1.5], [0, 8, 1.5], [0, 0, 1]],
        "w2c": np.eye(4).tolist(),
    }
    if image_shape is not None:
        image = np.zeros(image_shape, dtype=np.uint8)
        if image.ndim == 3:
            image[..., :3] = (20, 40, 80)  # Stored as BGR by OpenCV.
            if image.shape[2] == 4:
                image[0, :2, 3] = (127, 128)
        assert cv2.imwrite(str(d / "view.png"), image)
    if mask_shape is not None:
        view["mask"] = "mask.png"
        if mask_shape:
            mask = np.zeros(mask_shape, dtype=np.uint8)
            mask[0, :2] = (127, 128)
            assert cv2.imwrite(str(d / "mask.png"), mask)
    (d / "views.json").write_text(json.dumps({"views": [view]}))
    return view


@pytest.mark.parametrize(("channels", "mask_shape"), [(3, (4, 4)), (4, None)])
def test_load_square_view(tmp_path, channels, mask_shape):
    spec = make_fixture(tmp_path, image_shape=(4, 4, channels), mask_shape=mask_shape)
    (view,) = load_views(tmp_path)
    assert view.image.shape == (4, 4, 3)
    assert view.image[0, 0].tolist() == [80, 40, 20]
    assert view.mask.dtype == np.bool_
    assert view.mask[0, :2].tolist() == [False, True]
    assert view.mask.sum() == 1
    np.testing.assert_array_equal(view.K, spec["K"])
    np.testing.assert_array_equal(view.w2c, spec["w2c"])


@pytest.mark.parametrize(
    ("image_shape", "mask_shape", "message"),
    [
        ((4, 6, 3), (4, 6), "image must be square, got 6x4"),
        ((4, 4, 3), (4, 6), "is 6x4; expected 4x4"),
        ((4, 4, 3), (6, 6), "is 6x6; expected 4x4"),
        (None, (4, 4), "could not read image"),
        ((4, 4, 3), (), "could not read mask"),
        ((4, 4, 3), None, 'specify a "mask"'),
        ((4, 4), (4, 4), "expected a color image"),
    ],
)
def test_cli_rejects_invalid_view(tmp_path, image_shape, mask_shape, message):
    spec = make_fixture(tmp_path, image_shape=image_shape, mask_shape=mask_shape)
    # The bad input need not be the first view: validate the entire manifest.
    assert cv2.imwrite(str(tmp_path / "valid.png"), np.zeros((4, 4, 4), np.uint8))
    valid = {k: v for k, v in spec.items() if k != "mask"}
    valid["image"] = "valid.png"
    (tmp_path / "views.json").write_text(json.dumps({"views": [valid, spec]}))

    out = tmp_path / "out"
    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/test.py"),
            "--input",
            str(tmp_path),
            "--out",
            str(out),
        ],
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert result.returncode == 2, result.stderr
    assert f"View 2 ({tmp_path / 'view.png'})" in result.stderr
    assert message in result.stderr
    if mask_shape is not None and message.startswith(("is ", "could not read mask")):
        assert str(tmp_path / "mask.png") in result.stderr
    assert "Traceback" not in result.stderr
    assert not out.exists()
