"""Run the AtomAI photo pipeline on a directory and export the four scored classes."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from PIL import Image, ImageOps

from detector import FRUIT_CLASSES, PHOTO_CONFIDENCE, PHOTO_IMAGE_SIZE, FruitDetector
from nutrition import FOOD_NAMES


DEFAULT_WEIGHTS = Path(__file__).resolve().parent / "weights" / "best.pt"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def photo_paths(directory):
    return sorted(path for path in directory.rglob("*")
                  if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS)


def predict_folder(directory, detector):
    photos = photo_paths(directory)
    if not photos:
        raise ValueError(f"No JPEG or PNG images in {directory}")

    records = []
    for path in photos:
        filename = path.relative_to(directory).as_posix()
        try:
            with Image.open(path) as source:
                image = ImageOps.exif_transpose(source).convert("RGB")
        except OSError as error:
            raise ValueError(f"Cannot read image {filename}: {error}") from error
        all_detections = detector.detect_photo(image, class_names=FOOD_NAMES)
        detections = [item for item in all_detections if item["class_name"] in FRUIT_CLASSES]
        counts = Counter(item["class_name"] for item in detections)
        records.append({
            "file": filename,
            "width": image.width,
            "height": image.height,
            "detections": detections,
            "counts": {name: counts[name] for name in FRUIT_CLASSES},
        })
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if not args.images.is_dir():
        parser.error(f"Not an image directory: {args.images}")
    if args.output.suffix.lower() != ".json":
        parser.error("--output must end in .json")

    with DEFAULT_WEIGHTS.open("rb") as checkpoint:
        weights_sha256 = hashlib.file_digest(checkpoint, "sha256").hexdigest()
    try:
        records = predict_folder(args.images, FruitDetector(str(DEFAULT_WEIGHTS)))
    except ValueError as error:
        parser.error(str(error))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({
        "weights_sha256": weights_sha256,
        "confidence": PHOTO_CONFIDENCE,
        "imgsz": PHOTO_IMAGE_SIZE,
        "coordinates": "xyxy pixels, EXIF-oriented image",
        "classes": list(FRUIT_CLASSES),
        "images": records,
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Exported {len(records)} images to {args.output}")


if __name__ == "__main__":
    main()
