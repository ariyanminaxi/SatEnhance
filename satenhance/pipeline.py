from satenhance.filters import FILTERS, apply
from satenhance.tiling import split, stitch


class Pipeline:
    def __init__(self, config, upscaler):
        self.config = config
        self.upscaler = upscaler
        for filt in self.config.filters:
            if filt not in FILTERS:
                raise ValueError(f"Config filter does not matches with filters in filters.py \nAvailable filters are: {list(FILTERS)}")
        self.upscaler.load()

    def process_image(self, img):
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