from pathlib import Path
import pytest, numpy as np
from satenhance.config import Config
from satenhance.tiling import split, calc_padd, stitch

# config.py
def test_max_overlap():
    with pytest.raises(ValueError):
        a = Config(overlap=999)

def test_random_scale():
    with pytest.raises(ValueError):
        a = Config(scale=3)

def test_fp16_response():
    a = Config()
    assert a.device == "cuda"
    assert a.fp16 == True
    b = Config(device="cpu")
    assert b.fp16 == False

def test_input_dir():
    a = Config(input_dir="Z:/not_found")
    assert isinstance(a.input_dir, Path)

# tiling.py
def test_split():
    rng = np.random.default_rng(0)
    img = rng.integers(0,256, size=(700,500,3), dtype=np.uint8)
    tiles, positions, size = split(img, 256, 32)
    assert len(tiles) == 9
    assert tiles[0].shape == (256, 256, 3)
    assert positions[:2] == [(0, 0), (224, 0)]
    assert size == (700, 500)
    img = rng.integers(0,256, size=(256, 256, 3), dtype=np.uint8)
    tiles, positions, size = split(img, 256, 32)
    assert len(tiles) == 1
    assert tiles[0].shape == (256, 256, 3)
    img = rng.integers(0,256, size=(100, 100, 3), dtype=np.uint8)
    tiles, positions, size = split(img, 256, 32)
    assert len(tiles) == 1
    assert tiles[0].shape == (256, 256, 3)
    
def test_stitch():
    rng = np.random.default_rng(0)
    # 700x500
    img = rng.integers(0,256, size=(700,500,3), dtype=np.uint8)
    tiles, positions, size = split(img, 256, 32)
    out = stitch(tiles, positions, size, 1)
    assert out.shape == img.shape
    assert np.abs(out.astype(int) - img.astype(int)).max() == 0
    # 256x256
    img = rng.integers(0,256, size=(256,256,3), dtype=np.uint8)
    tiles, positions, size = split(img, 256, 32)
    out = stitch(tiles, positions, size, 1)
    assert out.shape == img.shape
    assert np.abs(out.astype(int) - img.astype(int)).max() == 0
    # 100x100
    img = rng.integers(0,256, size=(100,100,3), dtype=np.uint8)
    tiles, positions, size = split(img, 256, 32)
    out = stitch(tiles, positions, size, 1)
    assert out.shape == img.shape
    assert np.abs(out.astype(int) - img.astype(int)).max() == 0
    # 700x500, scale = 2
    img = rng.integers(0,256, size=(700,500,3), dtype=np.uint8)
    tiles, positions, size = split(img, 256, 32)
    out = stitch(tiles, positions, size, 2)
    assert out.shape == (1400, 1000, 3)
