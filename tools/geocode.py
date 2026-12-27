import requests, argparse

URL = "https://nominatim.openstreetmap.org/search"
def geocode(name: str) -> tuple:
    if not name.strip():
        raise ValueError(f"{name} is not proper location.")
    param = {
        "q": name,
        "format": "json",
        "limit": 1
        }
    head = {
        "User-Agent": "SatEnhance/1.0 (Python; contact: https://github.com/ariyanminaxi/SatEnhance)"
    }
    response = requests.get(URL, param, headers=head, timeout=30)
    response.raise_for_status()
    if response.json():
        data = response.json()[0]
    else:
        raise ValueError(f"Tile not found for {name}")
    lat, lon = float(data["lat"]), float(data["lon"])
    return (lat,lon)

if __name__ == "__main__":
    parse = argparse.ArgumentParser(description="GeoCode")
    parse.add_argument("location", type=str, help="Location of the tile")
    args = parse.parse_args()
    try:
        print(geocode(args.location))
    except ValueError as e:
        print(e)