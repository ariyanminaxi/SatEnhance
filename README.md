# SatEnhance

A small pipeline that upscales aerial and satellite images 2x with Real-ESRGAN (or bicubic), applies filter variants and scores the results.

## Features

- 2x super-resolution: Real-ESRGAN (`RealESRGAN_x2plus`) or bicubic (`NoSR`)
- Tiled processing for large images
- Filters: `gray`, `clahe`, `sharpen`, `sobel`, `hist_eq`
- Resumable folder runs: images with all outputs present are skipped
- PSNR and SSIM evaluation
- Place-name geocoding and OpenAerialMap tile fetching

## Requirements

- Docker with NVIDIA GPU support
- An NVIDIA GPU

## Setup

```bash
git clone https://github.com/ariyanminaxi/SatEnhance.git
cd SatEnhance
docker build -t satenhance .
```

Download the model weights into `weights/`:

```bash
mkdir weights
curl -L -o weights/RealESRGAN_x2plus.pth https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.1/RealESRGAN_x2plus.pth
```

In Windows PowerShell, use `curl.exe` instead of `curl`.

Start the container from the project folder.

Linux / macOS shell:

```bash
docker run --gpus all -it --rm -v "$(pwd):/app" satenhance bash
```

Windows PowerShell:

```powershell
docker run --gpus all -it --rm -v "${PWD}:/app" satenhance bash
```

All commands below run inside the container, from `/app`.

## Usage

Put your images (`.png`, `.jpg`, `.jpeg`, `.tif`, `.tiff`) in `input/`, then run:

```bash
python satenhance/cli.py /app --model RealESRGAN --device cuda --filter gray clahe sharpen sobel hist_eq
```

| Argument | Description | Default |
|---|---|---|
| `path` | Project folder that contains `input/` | required |
| `--model` | `RealESRGAN` or `NoSR` | `RealESRGAN` |
| `--device` | `cuda` or `cpu` | `cpu` |
| `--filter` | One or more filters | none |
| `--scale` | Upscaling factor (use `2` with these weights) | `2` |

Results are written to `output/enh/` and to one folder per filter, such as `output/clahe/`.

## Fetching imagery

Look up a place:

```bash
python tools/fetch.py "Name of the place" --out input
```
- Fetch imagery for a place by name:
    `tools/imagery.py` provides `find_image` and `fetch`, which download a 1024 x 1024 tile mosaic from OpenAerialMap. Coverage is patchy, so many locations have no imagery.

## Evaluation

```bash
python satenhance/metrics.py --path input
```

Each image is shrunk to half size, upscaled again with both methods and compared with the original.

Average over 6 OpenAerialMap tiles (urban, farmland, desert, quarry/mine and others):

| Method | PSNR (dB) | SSIM |
|---|---|---|
| Bicubic | **29.03** | **0.8473** |
| Real-ESRGAN | 26.60 | 0.7585 |

Scores depend heavily on the scene: dense scenes scored far lower than smooth, barren ground.

## Tests

```bash
pytest -v
```

## Limitations

- Real-ESRGAN scored lower than bicubic on both PSNR and SSIM under clean 2x downscaling. It uses pretrained general-purpose weights, with no fine-tuning on aerial imagery.
- It can look sharper while inventing detail that is not in the source. Do not rely on upscaled pixels for measurement.
- Only the x2 model is set up.

## Imagery credit

Imagery: [OpenAerialMap](https://openaerialmap.org) (contributors of Open Imagery Network), CC-BY 4.0 per OAM's [terms](https://openaerialmap.org/legal).

## Acknowledgements

[Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN) by Xintao Wang et al.

## License

Apache 2.0. See [LICENSE](LICENSE).
