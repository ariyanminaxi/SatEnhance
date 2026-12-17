from dataclasses import dataclass, field
from pathlib import Path

@dataclass
class Config:
    input_dir: Path =Path(__file__).parent.parent / "samples"
    output_dir: Path = Path(__file__).parent.parent / "outputs"
    tile: int = 256
    overlap: int = 32
    scale: int = 2
    device: str = ""
    fp16: bool = True
    filters: list = field(default_factory=list)
    
    def __post_init__(self):
        try:
            import torch
            torch.cuda.is_available()
        except ImportError:
            print("torch module not found")
        
        self.device = "cuda" if not self.device else self.device
        self.fp16 = False if self.device == "cpu" else self.fp16
        self.input_dir = Path(self.input_dir)
        if self.overlap >=self.tile or self.scale not in (2,4):
            raise ValueError("Overlap or scale is not normal")
        


