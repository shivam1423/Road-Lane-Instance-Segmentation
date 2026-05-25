import argparse
import os
from typing import Callable, Optional

import cv2
import numpy as np
import torch
import torchvision
from PIL import Image

import presets
from class_names import INSTANCE_CATEGORY_NAMES as class_names
from engine import evaluate
from metrics import utils
from metrics.coco_utils import CocoDetection, ConvertCocoPolysToMask
from transforms import Compose, PILToTensor, ConvertImageDtype


# -----------------------------
# Weather effect implementations
# -----------------------------
def _pil_to_cv2(img_pil: Image.Image) -> np.ndarray:
    arr = np.array(img_pil.convert("RGB"))
    return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)


def _cv2_to_pil(img_cv: np.ndarray) -> Image.Image:
    rgb = cv2.cvtColor(img_cv, cv2.COLOR_BGR2RGB)
    return Image.fromarray(rgb)


def apply_rain(img: np.ndarray, intensity: float = 0.5, angle: float = -45) -> np.ndarray:
    h, w = img.shape[:2]
    rain = np.zeros((h, w), dtype=np.uint8)
    num = int(intensity * h * w * 0.01)
    for _ in range(num):
        x, y = np.random.randint(0, w), np.random.randint(0, h)
        L = np.random.randint(10, 30)
        ex = np.clip(int(x + L * np.cos(np.radians(angle))), 0, w - 1)
        ey = np.clip(int(y + L * np.sin(np.radians(angle))), 0, h - 1)
        cv2.line(rain, (x, y), (ex, ey), 255, 1)
    rain = cv2.cvtColor(rain, cv2.COLOR_GRAY2BGR)
    return cv2.addWeighted(img, 1 - intensity, rain, intensity, 0)


def apply_snow(img: np.ndarray, intensity: float = 0.5) -> np.ndarray:
    h, w = img.shape[:2]
    snow = np.zeros((h, w), dtype=np.uint8)
    num = int(intensity * h * w * 0.001)
    for _ in range(num):
        x, y = np.random.randint(0, w), np.random.randint(0, h)
        r = np.random.randint(1, 4)
        cv2.circle(snow, (x, y), r, 255, -1)
    snow = cv2.GaussianBlur(snow, (3, 3), 0)
    snow = cv2.cvtColor(snow, cv2.COLOR_GRAY2BGR)
    return cv2.addWeighted(img, 1 - intensity, snow, intensity, 0)


def apply_cloudy(img: np.ndarray, intensity: float = 0.3) -> np.ndarray:
    out = cv2.convertScaleAbs(img, alpha=1 - intensity, beta=int(-30 * intensity))
    # BGR adjustments
    out[..., 2] = np.clip(out[..., 2] * 1.05, 0, 255)  # R
    out[..., 1] = np.clip(out[..., 1] * 0.95, 0, 255)  # G
    out[..., 0] = np.clip(out[..., 0] * 0.90, 0, 255)  # B
    return out


def apply_fog(img: np.ndarray, intensity: float = 0.4) -> np.ndarray:
    h, w = img.shape[:2]
    fog = np.ones((h, w), dtype=np.uint8) * 200
    fog = cv2.GaussianBlur(fog, (0, 0), 50)
    fog = cv2.cvtColor(fog, cv2.COLOR_GRAY2BGR)
    return cv2.addWeighted(img, 1 - intensity, fog, intensity, 0)


class WeatherEffect:
    def __init__(self, effect: str = "none", intensity: float = 0.5):
        self.effect = effect
        self.intensity = intensity
        self._fx: dict[str, Callable[..., np.ndarray]] = {
            "rain": apply_rain,
            "snow": apply_snow,
            "cloudy": apply_cloudy,
            "fog": apply_fog,
        }

    def __call__(self, img: Image.Image, target):
        if self.effect == "none":
            return img, target
        cv_img = _pil_to_cv2(img)
        fx = self._fx[self.effect]
        aug = fx(cv_img, intensity=self.intensity)
        img_out = _cv2_to_pil(aug)
        return img_out, target


def build_val_dataset(data_root: str, effect: str, intensity: float):
    img_folder = os.path.join(data_root, "val2017")
    ann_file = os.path.join(data_root, "annotations", "instances_val2017.json")
    # Ensure targets are converted to tensors with boxes/masks and tensor image_id
    tfm = Compose([
        WeatherEffect(effect=effect, intensity=intensity),
        ConvertCocoPolysToMask(),
        PILToTensor(),
        ConvertImageDtype(torch.float),
    ])
    return CocoDetection(img_folder, ann_file, transforms=tfm)


def build_model(num_classes: int, device: torch.device) -> torchvision.models.detection.MaskRCNN:
    model = torchvision.models.detection.maskrcnn_resnet50_fpn_v2(pretrained=False, num_classes=91)
    # Match training-time head customization
    model.roi_heads.box_predictor.cls_score = torch.nn.Linear(in_features=1024, out_features=len(class_names), bias=True)
    model.roi_heads.box_predictor.bbox_pred = torch.nn.Linear(in_features=1024, out_features=len(class_names) * 4, bias=True)
    model.roi_heads.mask_predictor.mask_fcn_logits = torch.nn.Conv2d(256, len(class_names), kernel_size=(1, 1), stride=(1, 1))
    model.to(device)
    return model


def load_weights(model: torch.nn.Module, weights_path: str):
    try:
        ckpt = torch.load(weights_path, weights_only=True)
    except Exception:
        ckpt = torch.load(weights_path, weights_only=False)
    state_dict = ckpt['model'] if isinstance(ckpt, dict) and 'model' in ckpt else ckpt
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    if missing:
        print(f"Warning: missing keys: {missing}")
    if unexpected:
        print(f"Warning: unexpected keys: {unexpected}")


def run_eval_once(data_root: str, weights_path: str, effect: str, intensity: float, device_str: str, workers: int, batch_size: int):
    device = torch.device(device_str)
    dataset = build_val_dataset(data_root, effect, intensity)
    sampler = torch.utils.data.SequentialSampler(dataset)
    data_loader = torch.utils.data.DataLoader(
        dataset, batch_size=batch_size, sampler=sampler, num_workers=workers, collate_fn=utils.collate_fn
    )

    model = build_model(num_classes=len(class_names), device=device)
    load_weights(model, weights_path)

    stats = evaluate(model, data_loader, device=device)
    return stats


def format_stats(stats: dict) -> str:
    # stats keys: 'bbox' and 'segm', each is np.array of 12 values (COCOeval.stats)
    lines = []
    for k in ["bbox", "segm"]:
        if k in stats:
            s = stats[k]
            lines.append(f"{k}: AP@[.50:.95]={s[0]:.4f} | AP@.50={s[1]:.4f} | AP@.75={s[2]:.4f}")
    return "\n".join(lines)


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate on COCO val2017 with optional weather effects (annotations intact)")
    parser.add_argument("--data-root", required=True, type=str, help="Root containing val2017 and annotations/")
    parser.add_argument("--weights", required=True, type=str, help="Path to weights (.pth)")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu", type=str)
    parser.add_argument("--workers", default=2, type=int)
    parser.add_argument("--batch-size", default=1, type=int)
    parser.add_argument(
        "--effect",
        default="none",
        type=str,
        choices=["none", "rain", "snow", "cloudy", "fog", "all"],
        help="Weather effect to apply on-the-fly",
    )
    parser.add_argument("--intensity", default=0.5, type=float, help="Effect intensity")
    return parser.parse_args()


def main():
    args = parse_args()

    effects = ["none", "rain", "snow", "cloudy", "fog"] if args.effect == "all" else [args.effect]
    print(f"Evaluating effects: {effects}")
    results = {}
    for eff in effects:
        print(f"\n===== Effect: {eff} (intensity={args.intensity}) =====")
        stats = run_eval_once(
            data_root=args.data_root,
            weights_path=args.weights,
            effect=eff,
            intensity=args.intensity,
            device_str=args.device,
            workers=args.workers,
            batch_size=args.batch_size,
        )
        results[eff] = stats
        print(format_stats(stats))

    # Compact summary
    print("\n===== Summary =====")
    for eff, stats in results.items():
        bbox_ap, segm_ap = stats.get("bbox", [np.nan])[0], stats.get("segm", [np.nan])[0]
        print(f"{eff}: bbox_AP={bbox_ap:.4f} | segm_AP={segm_ap:.4f}")


if __name__ == "__main__":
    main()


