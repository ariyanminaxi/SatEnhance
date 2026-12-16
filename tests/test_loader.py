import pytest, cv2, numpy as np
from pathlib import Path
from satenhance.loader import save_image, load_image

# loader.py
def test_round_trip(tmp_path):
    rng = np.random.default_rng(0)
    img = rng.integers(0, 256, size=(60, 40, 3), dtype=np.uint8)
    path = Path(tmp_path) / "img.png"
    save_image(path, img)
    assert (Path(tmp_path) / "img.png").exists()
    img_ = load_image(path)
    assert img_.dtype == img.dtype

def test_greyscale(tmp_path):
    rng = np.random.default_rng(0)
    img =  rng.integers(0, 256, size=(120,120), dtype=np.uint8)
    save_image(tmp_path / "img.png", img)
    path = Path(tmp_path) / "img.png"
    assert (Path(tmp_path) / "img.png").exists()
    img_ = load_image(path)
    assert img_.shape == (120, 120, 3)

def test_alpha(tmp_path):
    rng = np.random.default_rng(0)
    img =  rng.integers(0, 256, size=(120, 120, 4), dtype=np.uint8)
    save_image(tmp_path / "img.png", img)
    path = Path(tmp_path) / "img.png"
    assert (Path(tmp_path) / "img.png").exists()
    img_ = load_image(path)
    assert img_.shape == (120, 120, 3)

def test_16bit(tmp_path):
    rng = np.random.default_rng(0)
    # Grayscale
    img =  rng.integers(0, 256, size=(120, 120), dtype=np.uint16)
    save_image(tmp_path / "img.png", img)
    path = Path(tmp_path) / "img.png"
    assert (Path(tmp_path) / "img.png").exists()
    img_ = load_image(path)
    assert img_.dtype == np.uint8
    assert img_.shape == (120, 120, 3)
    # Alpha
    img =  rng.integers(0, 256, size=(120, 120, 4), dtype=np.uint16)
    save_image(tmp_path / "img.png", img)
    path = Path(tmp_path) / "img.png"
    assert (Path(tmp_path) / "img.png").exists()
    img_ = load_image(path)
    assert img_.dtype == np.uint8
    assert img_.shape == (120, 120, 3)
    # BGR
    img =  rng.integers(0, 256, size=(120, 120, 3), dtype=np.uint16)
    save_image(tmp_path / "img.png", img)
    path = Path(tmp_path) / "img.png"
    assert (Path(tmp_path) / "img.png").exists()
    img_ = load_image(path)
    assert img_.dtype == np.uint8
    assert img_.shape == (120, 120, 3)

def test_wrong_path():
    with pytest.raises(FileNotFoundError):
        rng = np.random.default_rng(0)
        img =  rng.integers(0, 256, size=(120, 120, 4), dtype=np.uint8)
        load_image("Z:/Imagine")

def test_fake_image(tmp_path):
    with pytest.raises(ValueError):
        (Path(tmp_path) / "fake.png").mkdir(parents=True, exist_ok=True)
        load_image(tmp_path / "fake.png")

def test_wrong_extension(tmp_path):
    with pytest.raises(OSError):
        rng = np.random.default_rng(0)
        img =  rng.integers(0, 256, size=(120, 120, 4), dtype=np.uint8)
        save_image(tmp_path / "x.abc", img)