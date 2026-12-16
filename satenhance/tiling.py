from math import ceil
import numpy as np




def calc_padd(length, tile, step): # helper function for split
    if length>tile: 
        n = ceil((length - tile ) / step) + 1
        padd = (n - 1) * step + tile
        tile_count = n
        return padd, tile_count
    return tile, 1


def split(image, tile, overlap): 
    """
    Overlap is the length of pixels overlapping between two tiles in an image.
    Image is the input image.
    Tile is the smaller tiles we need to extract from image.
    """
    h, w = image.shape[:2]
    tiles = []
    positions = []
    step = tile - overlap
    h_padd, htc = calc_padd(h, tile, step)
    w_padd, wtc= calc_padd(w, tile, step)
    padd = ((0,h_padd-h),(0, w_padd-w), (0,0))
    if h_padd - h>=h or w_padd - w >=w:
        padded = np.pad(image, padd, 'edge')
    else:
        padded = np.pad(image, padd, 'reflect')
    for y in range(htc):
        for x in range(wtc):
            y0 = y * step
            x0 = x * step
            tiles.append(padded[y0:y0+tile, x0:x0+tile])
            positions.append((x0, y0))
    return tiles, positions, (h,w)

def stitch(tiles, positions, size, scale):
    h, w  = size
    th, tw = tiles[0].shape[:2]
    ys = [p[1] for p in positions]
    xs = [p[0] for p in positions]
    canvas = np.zeros(
                    (
                        (th+max(ys)) * scale, (tw+max(xs)) * scale, tiles[0].shape[2]
                    ),
                    dtype=np.uint8)

    for tile, (x,y) in zip(tiles, positions):
        y0 = y * scale
        x0 = x * scale
        canvas[y0:y0+th,x0:x0+tw] = tile
    return canvas[:h*scale, :w*scale]
    

# if __name__ == "__main__":