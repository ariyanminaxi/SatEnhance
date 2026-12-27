import math as m, requests, numpy as np, cv2, hashlib, logging
from pathlib import Path

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
URL = "https://api.openaerialmap.org/meta"
hasher = hashlib.sha256()
def tile_index(lat, lon, zoom):
    n = 2 ** zoom
    x = m.floor((lon + 180) / 360 * n)
    y = m.floor((1 - m.asinh(m.tan(m.radians(lat))) / m.pi) / 2 * n)
    return (x, y)

def find_image(lat:float, lon:float) -> dict:
    d = 0.002
    min_lon = lon - d
    max_lon = lon + d
    min_lat = lat - d
    max_lat = lat + d
    bbox = f"{min_lon},{min_lat},{max_lon},{max_lat}"
    param = {
        "bbox": bbox,
        "limit": 20
    }
    head = {
        "User-Agent": "SatEnhance/1.0 (Python; contact: https://github.com/ariyanminaxi/SatEnhance)"
    }
    response = requests.get(URL,params=param, headers=head, timeout=30)
    response.raise_for_status()
    data = response.json()
    result = data["results"]
    valid_tms = []
    for item in result:
        tms = item.get("properties", {}).get("tms")
        logger.info(f"License: {template.get("properties", {}).get("license")}")
        if tms:
            valid_tms.append(item)
    if not valid_tms:
        raise ValueError("No Imagery at this location")
    best = min(valid_tms, key=lambda item : item.get("gsd") or float("inf"))
    template = best
    return template 

def fetch(template, lat: float, lon: float, zoom, grid=4):
    cx, cy = tile_index(lat, lon, zoom)
    canvas = np.zeros(shape=(grid*256, grid*256, 3), dtype=np.uint8)
    found = 0
    for row in range(grid):
        for col in range(grid):
            x = cx - grid//2 + col
            y = cy - grid//2 + row
            url = template["properties"]["tms"].replace("{z}", str(zoom)).replace("{x}", str(x)).replace("{y}", str(y))
            try:
                response = requests.get(url, timeout=30)
                response.raise_for_status()
                tile = cv2.imdecode(np.frombuffer(response.content, np.uint8), cv2.IMREAD_COLOR)
                if tile is None:
                    continue
                tile = cv2.resize(tile, (256, 256))
                canvas[row*256:(row+1)*256, col*256:(col+1)*256] = tile
                found+=1
            except requests.RequestException as e:
                print(e)
    if found == 0:
        raise ValueError("No tiles could be downloaded.")
    return canvas
            
if __name__ == "__main__":
    lat = -0.977484; lon = -80.421768
    canvas = fetch(find_image(lat, lon), lat, lon, 19)
    path = Path("input/")
    name = "test_tile.png"
    if (path / name).exists():
        hasher.update(canvas.tobytes())
        file_hash = hasher.hexdigest()
        fpath = path / f"{Path(name).stem}_{file_hash[:4]}.png"
    fpath = path / name
    print(cv2.imwrite(fpath, canvas))