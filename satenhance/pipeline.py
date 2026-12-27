import logging
from satenhance.loader import load_image, save_image
from satenhance.filters import FILTERS, apply
from satenhance.tiling import split, stitch
from pathlib import Path


logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
class Pipeline:
    def __init__(self, config, upscaler):
        self.config = config
        self.upscaler = upscaler
        for filt in self.config.filters:
            if filt not in FILTERS:
                raise ValueError(f"Config filter does not matches with filters in filters.py \nAvailable filters are: {list(FILTERS)}")
        self.upscaler.load()

    def process_image(self, img) -> dict:
        tiles, positions, size = split(img, self.config.tile, self.config.overlap)
        up_tiles = []
        for tile in tiles:
            up_tile = self.upscaler.upscale(tile)
            th, tw = tile.shape[:2]
            if list(up_tile.shape[:2]) == list((self.config.scale * th, self.config.scale * tw)):
                up_tiles.append(up_tile)
            else:
                
                raise ValueError(f"{list(up_tile.shape[:2])} doesn't match the upscaled dimensions {list((self.config.scale * th, self.config.scale * tw))}")
        enh = stitch(up_tiles, positions, size, self.config.scale)
        results = {"enh": enh}
        for name in self.config.filters:
            results[name] = apply(name, enh)
        return results
    
    def run_folder(self) -> dict:
        path = Path(self.config.input_dir)
        logger.info(f"Input directory: {path}")
        logger.info(f"Absolute path: {path.resolve()}")
        logger.info(f"Exists: {path.exists()}")
        logger.info(f"Is directory: {path.is_dir()}")
        done = 0
        skipped = 0
        failed = []
        if not path.exists():
            raise FileNotFoundError("File not found.")
        valid_ext = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}
        if path.is_dir():
            files = sorted(([x for x in path.iterdir() if x.suffix.lower() in valid_ext]))
        else:
            raise FileNotFoundError(f"{path} is not a folder")
            
        keys = ["enh"] + self.config.filters
        for file in files:
            expected = {key :self.config.output_dir/ key / file.name for key in keys}
            if all(k.exists() for k in expected.values()):
                skipped+=1
                continue
            try:
                img = load_image(file)
                results = self.process_image(img)
                for key, image in results.items():
                    save_image(expected[key], image)
                done+=1
            except Exception as e:
                failed.append((file.name, str(e)))
                logger.exception(f"Failed to load and save {file}.")
        summary = {
            "Images filtered": done,
            "Images skipped":skipped,
            "Images failed":failed
            }
        #logger.info(summary)
        return summary