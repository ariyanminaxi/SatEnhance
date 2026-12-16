import cv2, numpy as np
from pathlib import Path


def load_image(path):
    path_ = Path(path)
    if not path_.exists():
        raise FileNotFoundError(f"{path_} doesn't exists.")
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError("File couldn't be read as an image.")
    if img.dtype != np.uint8:
        if img.dtype == np.uint16:
            img = (img / 257).astype(np.uint8)
        else:
            cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
    result = img
    if img.ndim == 2:
        result = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    else:
        if img.shape[2] == 4:
            result = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
        elif img.shape[2] > 4:
            raise ValueError("Channel size note recognized")
    return result

def save_image(path, img):
    path_ = Path(path)
    path_.parent.mkdir(parents=True, exist_ok=True)
    try:
        ok = cv2.imwrite(str(path_), img)
    except cv2.error as e:
        raise OSError(f"Could not save image: {path_}") from e
    if not ok:
        raise OSError(f"Could not save image: {path_}")