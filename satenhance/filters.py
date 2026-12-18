import cv2, time
from functools import wraps




def call_filters(func):
    @wraps(func)
    def wrapper(img):
        s_time = time.perf_counter()
        result = func(img)
        e_time = time.perf_counter()
        print(f"Time take for {func.__name__} filter:  {e_time-s_time:.4f} sec")
        return result
    return wrapper


@call_filters
def f_gray(img):
    gray = cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
    filtered_img = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    return filtered_img

@call_filters
def f_clahe(img):   
    lab= cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    c_l = clahe.apply(l)
    mlab = cv2.merge([c_l,a,b])
    filtered_img = cv2.cvtColor(mlab,cv2.COLOR_LAB2BGR)
    return filtered_img

@call_filters
def f_sharpen(img):
    blur = cv2.GaussianBlur(img, (0, 0), 3)
    filtered_img = cv2.addWeighted(img, 1.5, blur, -0.5, 0)
    return filtered_img

@call_filters
def f_sobel(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    sobel_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    magnitude = cv2.magnitude(sobel_x, sobel_y)
    edges = cv2.convertScaleAbs(magnitude)
    filtered_image = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
    return filtered_image

@call_filters
def f_hist_eq(img):
    ycrcb = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
    y ,cr , cb = cv2.split(ycrcb)
    e_y = cv2.equalizeHist(y)
    hist_eq = cv2.merge([e_y, cr, cb])
    filtered_image = cv2.cvtColor(hist_eq, cv2.COLOR_YCrCb2BGR)
    return filtered_image

FILTERS = {
    "gray" : f_gray,
    "clahe" : f_clahe,
    "sharpen" : f_sharpen,
    "sobel" : f_sobel,
    "hist_eq" : f_hist_eq
}

def apply(name, img):
    if name not in FILTERS:
        raise ValueError("Wrong filter selected!!!")
    else:
        return FILTERS[name](img)