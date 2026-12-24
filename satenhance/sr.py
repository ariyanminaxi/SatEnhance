import cv2
from pathlib import Path

from cv2.typing import MatLike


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
    
    def upscale(self, tile:MatLike):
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

class RealESRGAN(Upscaler):
    
    def __init__(self, scale, device, weights_path) -> None:
        import torch
        from basicsr.archs.rrdbnet_arch import RRDBNet
        from realesrgan import RealESRGANer
        self.RRDBNet = RRDBNet
        self.torch = torch
        self.RealESRGAN = RealESRGANer
        self.scale = scale
        self.device = device
        self.weights_path = str(weights_path)
        super().__init__()
        self.load()
    
    def load(self):
        device = self.torch.device("cuda" if self.torch.cuda.is_available() else "cpu")
        model = self.RRDBNet(
            num_in_ch = 3,
            num_out_ch = 3,
            num_feat = 64,
            num_block = 23,
            num_grow_ch = 32,
            scale = 2
        )
        self.upsampler = self.RealESRGAN(
            scale = 2,
            model_path = self.weights_path,
            model = model,
            tile = 512,
            device = self.torch.device(self.device),
            half = (device.type == "cuda")
        )
    
    def upscale(self, tile:MatLike):
        img = cv2.cvtColor(tile, cv2.COLOR_RGB2BGR)
        output, _ = self.upsampler.enhance(img, outscale=self.scale)
        result = cv2.cvtColor(output, cv2.COLOR_BGR2RGB)
        return result