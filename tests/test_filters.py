import numpy as np, cv2, pytest
from satenhance.filters import apply,FILTERS

# filters.py
#filters()
def test_filters():
    rng = np.random.default_rng(0)
    img = rng.integers(0,256, size=(120, 90,3), dtype=np.uint8)
    for _ , filt in FILTERS.items():
        f_img = filt(img)
        assert f_img.shape == (120, 90, 3)
        assert f_img.dtype == np.uint8

# apply()
def test_apply_filter():
    rng = np.random.default_rng(0)
    img = rng.integers(0,256, size=(120, 90,3), dtype=np.uint8)
    with pytest.raises(ValueError):
        apply("nonsense", img)

# bonus
def test_BGR2GRAY():
    rng = np.random.default_rng(0)
    img = rng.integers(0,256, size=(120, 90,3), dtype=np.uint8)
    f_img = apply('gray', img)
    b, g, r = cv2.split(f_img)
    assert np.array_equal(b,g)
    assert np.array_equal(r,g)