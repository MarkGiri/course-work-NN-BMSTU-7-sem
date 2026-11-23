"""Классифицировать один JPEG или каталог снимков по истории сжатия."""
import argparse
import csv
import json
from pathlib import Path

import torch
from PIL import Image
from park import ParkNet, features

ROOT = Path(__file__).resolve().parent
CLASSES = ("однократное сжатие", "двукратное сжатие")


def load_detector(weights=None):
    if weights is None:
        choice = json.loads((ROOT / "weights" / "choice.json").read_text())
        weights = ROOT / "weights" / choice["file"]
    state = torch.load(weights, map_location="cpu", weights_only=True)
    if "variant" not in state:
        from archive.histogram_models import detector as legacy
        return legacy.load_detector(weights)
    model = ParkNet(state["variant"]).to(memory_format=torch.channels_last)
    model.load_state_dict(state["state"])
    return model.eval()


@torch.inference_mode()
def classify(source, detector):
    if isinstance(detector, tuple):
        from archive.histogram_models import detector as legacy
        return legacy.classify(source, detector)
    values = torch.from_numpy(features(source))[None]
    score = detector(values).softmax(dim=1)[0, 1].item()
    return int(score >= 0.5), score


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path, help="JPEG-файл или каталог с фотографиями")
    parser.add_argument("--weights", type=Path, help="путь к обученным весам")
    parser.add_argument("--csv", type=Path, help="сохранить результаты в CSV")
    args = parser.parse_args()
    directory = args.path.is_dir()
    if directory:
        photos = sorted(p for p in args.path.rglob("*") if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg"})
        if not photos:
            parser.exit(1, "В каталоге нет JPEG-файлов.\n")
    else:
        photos = [args.path]
    torch.set_num_threads(1)
    detector = load_detector(args.weights)
    rows = []
    for photo in photos:
        try:
            label, score = classify(photo, detector)
            print(f"{photo}: {CLASSES[label]} (оценка класса «двукратное» {score:.3f})")
            rows.append((photo, label, score, ""))
        except (ValueError, OSError, Image.DecompressionBombError) as exc:
            print(f"{photo}: {exc}")
            rows.append((photo, "", "", str(exc)))
    if args.csv:
        with args.csv.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("path", "class", "score_double", "error"))
            writer.writerows(rows)
    return int(all(row[3] for row in rows))


if __name__ == "__main__":
    raise SystemExit(main())
