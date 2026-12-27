import argparse, hashlib, cv2, logging, time
from tools.geocode import geocode
from tools.imagery import find_image, fetch
from    pathlib import Path

hasher = hashlib.sha256()
logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s: %(message)s"
)

def main(out_path: str, location: str= "", lat: float=0.0, lon: float=0.0):
    logger.info("Process Started...")
    time.sleep(3)
    if location.strip():
        logger.info("Location name received.")
        lat, lon = geocode(location)
        logger.info("Location coordinates found")
    logger.info(f"The coordinates are: ({lat}, {lon})")
    template = find_image(lat, lon)
    if template:
        logger.info("Location discovered successfully in OAM!!!")
        
    try:
        canvas = fetch(template, lat, lon, 19)
    except Exception as e:
        print(e)
    else:
        logger.info("Tile generated successfully!!!")
    path = Path(out_path)
    name = "test_tile.png"
    if (path / name).exists():
        hasher.update(canvas.tobytes())
        file_hash = hasher.hexdigest()
        fpath = path / f"{Path(name).stem}_{file_hash[:4]}.png"
    else:
        fpath = path / name
    signal = cv2.imwrite(fpath, canvas)
    if signal:
        logger.info("Tile saved successfully!!!")
    else:
        raise ValueError("Tile could not be saved :( ")
    logger.info(" ")
    logger.info("-"*74)
    logger.info(f"Provider: {template.get('provider')}")
    logger.info(f"License: {template.get('license')}")
    logger.info(f"Saved path: {fpath}")
    logger.info(" ")

if __name__ == "__main__":
    parse = argparse.ArgumentParser(description="Fetch tiles")
    parse.add_argument("location", type=str, nargs="?", help="Location of the tile")
    parse.add_argument("--lat", type=float, nargs="?", help="Lattitude of the location")
    parse.add_argument("--lon", type=float, nargs="?", help="Longitude of the location")
    parse.add_argument("--out", type=str, default="input", help="Output directories' path")
    args = parse.parse_args()
    try:
        if args.lat is not None and args.lon is not None:
            main(args.out, lat=args.lat, lon=args.lon)
        else:
            main(args.out, args.location)
        
    except Exception as e:
        print(e)