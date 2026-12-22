import argparse
from pathlib import Path
from satenhance.config import Config
from satenhance.pipeline import Pipeline
from satenhance.sr import NoSR

def main():
    parse = argparse.ArgumentParser(description="SatEnhance")
    parse.add_argument("path", help="Path to main project directory.")
    parse.add_argument("--filter", nargs="+", default=[], help="Filters to apply.")
    parse.add_argument("--scale", type=int, default=2, help="Upscaling factor")
    parse.add_argument("--device", type=str, default="cpu", help="Device to use for processing")
    args = parse.parse_args()
    cfg = Config(input_dir=Path(args.path) / "input", output_dir=Path(args.path) / "output", filters=args.filter, scale=args.scale, device=args.device)
    ups = NoSR(scale=args.scale)
    pipe = Pipeline(cfg, ups)
    result = pipe.run_folder()
    print("Images filtered: ", result["Images filtered"])
    print("Images skipped: ", result["Images skipped"])
    print("Images failed: ", result["Images failed"])

if __name__ == "__main__":
    main()