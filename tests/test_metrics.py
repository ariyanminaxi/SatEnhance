import numpy as np, pytest
from satenhance.metrics import metric

rng = np.random.default_rng(0)
img = rng.integers(0, 256, (64, 64, 3), dtype=np.uint8)

def test_identical(tmp_path):
    result = metric.score(img, img.copy())
    assert np.isinf(result[0])
    assert result[1] == pytest.approx(1.0)

def test_weak_noise(tmp_path):
    noise = rng.integers(-10,11,img.shape)
    noisy = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    result = metric.score(img, noisy)
    print(f"\n[{result[0]:.2f}, {result[1]:.5f}]")
    assert result[0] > 30 and result[0] < 40
    assert result[1] < 1

def test_more_noise(tmp_path):
    noise = rng.integers(-165,166,img.shape)
    noisy = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    result = metric.score(img, noisy)
    print(f"\n[{result[0]:.2f}, {result[1]:.5f}]")
    assert result[0] < 20
    assert result[1] < 0.7

def test_size_mismatch(tmp_path):
    small = img[:32,:32]
    with pytest.raises(ValueError):
        metric.score(img, small)