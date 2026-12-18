import cv2


class Upscaler:
    def __init__(self) -> None:
        pass
    def load(self):
        raise NotImplementedError("Subclasses must implement this method")
    def upscale(self, tile):
        raise NotImplementedError("Subclasses must implement this method")


class NoSR(Upscaler):
    def __init__(self, scale):
        super().__init__()
        self.scale = scale
        
    def load(self):
        pass
    
    def upscale(self, tile):
        h, w = tile.shape[:2]
        dsize = (w * self.scale, h * self.scale)
        r_tile = cv2.resize(tile,dsize, interpolation=cv2.INTER_CUBIC)
        return r_tile

class CountingNoSR(NoSR):
    def __init__(self, scale):
        super().__init__(scale)
        self.load_calls = 0
    
    def load(self):
        self.load_calls+=1
        return super().load()

class BadWidthNoSR(NoSR):
    def __init__(self, scale):
        super().__init__(scale)
    
    def upscale(self, tile):
        result = super().upscale(tile)
        return result[:, :-1]