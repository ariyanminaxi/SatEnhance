from pathlib import Path
import pytest
from satenhance.config import Config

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
