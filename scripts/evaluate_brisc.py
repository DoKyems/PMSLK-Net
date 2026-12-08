"""Evaluate a trusted canonical PMSLK-Net checkpoint on the released BRISC2025 test split."""
import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from models.pmslk_model import get_mslknet


def find_test_images(image_root):
    with (ROOT / "data/splits/split_membership.csv").open(encoding="utf-8", newline="") as f:
        wanted = {r["file_sha256"]: int(r["label_id"]) for r in csv.DictReader(f)
                  if r["dataset"] == "brisc100" and r["split"] == "test"}
    if len(wanted) != 894:
        raise ValueError("Expected 894 unique BRISC2025 test images")
    found = {}
    for path in image_root.rglob("*"):
        if path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"} and path.is_file():
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if digest in wanted:
                found[digest] = path
    if wanted.keys() != found.keys():
        raise ValueError(f"Matched {len(found)} of {len(wanted)} images. Use the prepared image file bytes.")
    return [(found[key], label) for key, label in wanted.items()]


@torch.inference_mode()
def evaluate(args):
    rows = find_test_images(args.images)
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model = get_mslknet()
    model.load_state_dict(state.get("state_dict", state), strict=True)
    model.to(args.device).eval()
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    preprocessing = transforms.Compose([transforms.Resize((224, 224), antialias=True), transforms.ToTensor()])
    matrix = torch.zeros(4, 4, dtype=torch.int64)
    for start in range(0, len(rows), args.batch_size):
        batch = rows[start:start + args.batch_size]
        images = []
        for path, _ in batch:
            with Image.open(path) as image:
                images.append(preprocessing(image.convert("RGB")))
        logits = model(torch.stack(images).to(args.device))
        if not torch.isfinite(logits).all():
            raise ValueError("Nonfinite prediction")
        labels = torch.tensor([label for _, label in batch])
        predictions = logits.argmax(1).cpu()
        matrix += torch.bincount(4 * labels + predictions, minlength=16).reshape(4, 4)
    tp = matrix.diagonal().double()
    f1 = (2 * tp) / (matrix.sum(0) + matrix.sum(1)).clamp_min(1)
    return dict(test_images=len(rows), accuracy=float(tp.sum() / len(rows)),
                macro_f1=float(f1.mean()), confusion_matrix=matrix.tolist())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, required=True, help="Directory containing the prepared image files")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Four-class dense or fixed-mask state dict")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    print(json.dumps(evaluate(args), indent=2))
