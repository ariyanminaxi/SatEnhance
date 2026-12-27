import argparse, logging
from pathlib import Path
from satenhance.config import Config
from satenhance.pipeline import Pipeline
from satenhance.sr import NoSR, RealESRGAN

logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s: %(message)s"
)
def main():
    parse = argparse.ArgumentParser(description="SatEnhance")
    parse.add_argument("path", type=str, help="Path to main project directory.")
    parse.add_argument("--filter", nargs="+", default=[], help="Filters to apply.")
    parse.add_argument("--scale", type=int, default=2, help="Upscaling factor")
    parse.add_argument("--device", type=str, default="cpu", help="Device to use for processing")
    parse.add_argument("--model", type=str, default="RealESRGAN", help="Pick a model to enhance image.")
    args = parse.parse_args()
    logger.info("Inputs received!!!")
    cfg = Config(input_dir=Path(args.path), output_dir=Path(args.path) / "output", filters=args.filter, scale=args.scale, device=args.device)
    logger.info("Config file created.")
    if args.model == "NoSR":
        logger.info("Using NoSR to upscale")
        ups = NoSR(scale=args.scale)
    elif args.model == "RealESRGAN":
        logger.info("Using RealESRGAN to upscale")
        ups = RealESRGAN(scale=args.scale, device=args.device, weights_path="weights/RealESRGAN_x2plus.pth")
    else:
        raise ValueError("Wrong model chosen. Try again!!!")
    logger.info("Processing started!!!")
    pipe = Pipeline(cfg, ups)
    result = pipe.run_folder()
    print("Images filtered: ", result["Images filtered"])
    print("Images skipped: ", result["Images skipped"])
    print("Images failed: ", result["Images failed"])

if __name__ == "__main__":
    try:
        main()
    except ValueError as e:
        print(e)