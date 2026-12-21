import pytest, numpy as np
from satenhance.sr import NoSR, Upscaler

# sr.py
# NoSR()
def test_NoSR():
    rng = np.random.default_rng(0)
    # Square Tile
    img = rng.integers(0,256, size=(256, 256, 3), dtype=np.uint8)
    u_img = NoSR(2).upscale(img)
    assert u_img.shape == (512, 512, 3)
    assert u_img.dtype == np.uint8
    # Non-square Tile
    img = rng.integers(0,256, size=(100, 160, 3), dtype=np.uint8)
    u_img = NoSR(2).upscale(img)
    assert u_img.shape == (200, 320, 3)
    assert u_img.dtype == np.uint8
    # Square Tile, scale=4
    img = rng.integers(0,256, size=(256, 256, 3), dtype=np.uint8)
    u_img = NoSR(4).upscale(img)
    assert u_img.shape == (1024, 1024, 3)
    assert u_img.dtype == np.uint8

# Upscaler
def test_Upscaler():
    rng = np.random.default_rng(0)
    img = rng.integers(0,256, size=(256, 256, 3), dtype=np.uint8)
    with pytest.raises(NotImplementedError):
        Upscaler().upscale(img)
