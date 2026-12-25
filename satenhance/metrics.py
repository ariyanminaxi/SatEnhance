import cv2, argparse
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
from pathlib import Path
from satenhance.sr import NoSR, RealESRGAN


class metric:
    def __init__(self, path:(str,Path)) -> None:
        self.path = Path(path)
        self.sr = RealESRGAN(scale=2, device="cuda", weights_path=Path("weights/RealESRGAN_x2plus.pth"))
    
    def path_check(self, path:Path) -> list:
        if path.is_dir():
            valid_ext = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}
            files = sorted(f for f in path.iterdir() if f.suffix.lower() in valid_ext)
        else:
            files = [path]
        return files

    def filter_score(self, files) ->  list:
        result = []
        for file in files:
            org_img_0 = cv2.imread(file)
            if org_img_0 is  None:
                print(f"Skipped unreadable file: {file.name}")
                continue
            org_img = cv2.cvtColor(org_img_0, cv2.COLOR_BGR2RGB)
            th, tw = org_img.shape[:2]
            org_img = org_img[:th-th % 2, :tw-tw%2]
            shrinked_img = cv2.resize(org_img, (tw // 2, th // 2), interpolation=cv2.INTER_AREA)
            bi_img = NoSR(scale=2).upscale(shrinked_img)
            ESRGAN_img = self.sr.upscale(shrinked_img)
            # For Original Image -> BI-CUBIC Image
            bi_score = self.score(org_img, bi_img)
            # # For Original Image -> RealESRGAN Image
            sr_score = self.score(org_img, ESRGAN_img)
            result.append({
                "image" : file.name,
                "bi_psnr" : bi_score[0],
                "bi_ssim" : bi_score[1],
                "sr_psnr" : sr_score[0],
                "sr_ssim" : sr_score[1]
                })
        return result
    @staticmethod
    def score(original, result) -> tuple:
        psnr = peak_signal_noise_ratio(original, result, data_range=255)
        ssim = structural_similarity(original, result, data_range=255, channel_axis=2)
        # print(f"PSNR: {psnr:.2f} dB, SSIM: {ssim:.4f}")
        return (psnr, ssim)
    
    def display(self):
        files = self.path_check(self.path)
        result = self.filter_score(files)
        print(f"{'S.No':<6}{'Image':<20}{'BI PSNR':>12}{'BI SSIM':>12}{'SR PSNR':>12}{'SR SSIM':>12}")
        print("-"*74)
        count = 1
        for log in result:
            print(f"{count:<6}{log['image']:<20}{log['bi_psnr']:>12.2f}{log['bi_ssim']:>12.4f}{log['sr_psnr']:>12.2f}{log['sr_ssim']:>12.4f}")
            count+=1
        if result:
            avg = {k: sum(r[k] for r in result) / len(result) for k in ("bi_psnr", "bi_ssim", "sr_psnr", "sr_ssim")}
            print("-" * 74)
            print(f"{'Avg':<26}{avg['bi_psnr']:>12.2f}{avg['bi_ssim']:>12.4f}{avg['sr_psnr']:>12.2f}{avg['sr_ssim']:>12.4f}")

            
if __name__ == "__main__":
    parse = argparse.ArgumentParser("metrics")
    parse.add_argument("--path", type= str, help="Path for the image")
    args = parse.parse_args()
    mtr = metric(args.path)
    mtr.display()