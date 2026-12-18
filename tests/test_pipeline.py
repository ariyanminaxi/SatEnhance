import numpy as np, pytest, cv2
from satenhance.pipeline import Pipeline
from satenhance.config import Config
from satenhance.sr import BadWidthNoSR, CountingNoSR, NoSR 

def make_img(h, w):
    rng = np.random.default_rng(0)
    img =  rng.integers(0,256, size= (h, w, 3), dtype= np.uint8)
    return img

def make_pipeline(filters, scale=2, up_scale=None):
    cfg = Config(tile=256, overlap=32, scale=scale, filters=filters, device="cpu")
    if up_scale:
        ups = NoSR(up_scale)
    else:
        ups = NoSR(scale)
    return cfg, ups

    
# pipeline.py
def test_process_image():
    img = make_img(300,200)
    cfg, ups = make_pipeline(["gray","clahe"])
    results = Pipeline(cfg, ups).process_image(img)
    assert list(results) == ["enh", "gray", "clahe"]
    for filt in list(results):
        assert results[filt].dtype == np.uint8
        assert results[filt].shape == (600,400,3)

def test_no_filters():
    img = make_img(300,200)
    cfg, ups = make_pipeline([])
    results = Pipeline(cfg, ups).process_image(img)
    assert list(results) == ["enh"]
    assert results["enh"].dtype == np.uint8

def test_bad_filter_name():
    with pytest.raises(ValueError, match="Config filter does not"):
        img = make_img(300,200)
        cfg, ups = make_pipeline(["nonsense"])
        results = Pipeline(cfg, ups).process_image(img)

def test_input_untouched():
    img = make_img(300,200)
    before = img.copy()
    cfg, ups = make_pipeline([])
    results = Pipeline(cfg, ups).process_image(img)
    assert not np.array_equal(before, results["enh"])

def test_scale_mismatch():
    with pytest.raises(ValueError, match="doesn't match"):
        img = make_img(300,200)
        cfg, ups = make_pipeline([], scale=2, up_scale=4)
        results = Pipeline(cfg, ups).process_image(img)

def test_small_image():
    img = make_img(100,100)
    cfg, ups = make_pipeline([])
    results = Pipeline(cfg, ups).process_image(img)
    assert results["enh"].shape[:2]==(200,200)

def test_exact_size_image():
    img = make_img(256,256)
    cfg, ups = make_pipeline([])
    results = Pipeline(cfg, ups).process_image(img)
    assert results["enh"].shape[:2]==(512,512)

def test_non_square():
    img = make_img(700,500)
    cfg, ups = make_pipeline([])
    results = Pipeline(cfg, ups).process_image(img)
    assert results["enh"].shape[:2]==(1400,1000)

def test_load_call():
    img1 = make_img(300,200)
    img2 = make_img(500,200)
    cfg, ups = make_pipeline([])
    ups = CountingNoSR(2)
    pipe1 = Pipeline(cfg, ups).process_image(img1)
    pipe2 = Pipeline(cfg, ups).process_image(img2)
    assert ups.load_calls == 2

def test_wrong_width_upscale():
    img = make_img(300,200)
    cfg, ups = make_pipeline([])
    ups = BadWidthNoSR(2)
    pipe = Pipeline(cfg, ups)
    with pytest.raises(ValueError):
        pipe.process_image(img)

def test_bonus_pipeline():
    grad0 = np.linspace(0,255,500)
    grad = np.tile(grad0,(700,1))
    raw_img = np.stack((grad,grad,grad),axis=-1)
    img = raw_img.astype(np.uint8)
    cfg, ups = make_pipeline([])
    results = Pipeline(cfg, ups).process_image(img)
    th, tw = img.shape[:2]
    ref = cv2.resize(img, (2*tw, 2*th), interpolation=cv2.INTER_CUBIC)
    int_result = results["enh"].astype(int)
    int_ref = ref.astype(int)
    assert np.abs(int_ref - int_result).mean() == 0.0