"""Evaluate the app's fixed operating point on a labelled YOLO photo split."""

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

from PIL import Image, ImageOps
from ultralytics.utils import YAML

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from detector import FRUIT_CLASSES, FruitDetector, bbox_iou  # noqa: E402
from nutrition import FOOD_NAMES  # noqa: E402

CONFIDENCE = 0.25
MATCH_IOU = 0.50
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def read_annotations(path, names, image_size):
    width, height = image_size
    annotations = {name: [] for name in FRUIT_CLASSES}
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        class_id, cx, cy, w, h = line.split()
        name = names[int(class_id)]
        if name in annotations:
            cx, cy, w, h = map(float, (cx, cy, w, h))
            annotations[name].append([
                (cx - w / 2) * width, (cy - h / 2) * height,
                (cx + w / 2) * width, (cy + h / 2) * height,
            ])
    return annotations


def matched_count(predictions, annotations):
    available = list(annotations)
    matches = 0
    for detection in sorted(predictions, key=lambda item: item["confidence"], reverse=True):
        overlaps = [bbox_iou(detection["bbox_xyxy"], target) for target in available]
        if overlaps:
            best = max(range(len(overlaps)), key=overlaps.__getitem__)
            if overlaps[best] >= MATCH_IOU:
                available.pop(best)
                matches += 1
    return matches


def evaluate(dataset, split, weights):
    names = YAML.load(dataset / "data.yaml")["names"]
    image_dir = dataset / "images" / split
    label_dir = dataset / "labels" / split
    images = sorted(path for path in image_dir.iterdir() if path.suffix.lower() in IMAGE_EXTENSIONS)
    if not images:
        raise ValueError(f"No images in {image_dir}")
    detector = FruitDetector(str(weights))
    totals = {name: Counter() for name in FRUIT_CLASSES}
    background_images = 0
    background_images_with_predictions = 0
    background_false_boxes = 0
    exact_counts = 0
    for path in images:
        with Image.open(path) as raw:
            image = ImageOps.exif_transpose(raw).convert("RGB")
        expected = read_annotations(label_dir / f"{path.stem}.txt", names, image.size)
        predictions = detector.detect_photo(image, confidence=CONFIDENCE, class_names=FOOD_NAMES)
        observed = {name: [] for name in FRUIT_CLASSES}
        for detection in predictions:
            if detection["class_name"] in observed:
                observed[detection["class_name"]].append(detection)
        if not any(expected.values()):
            background_images += 1
            background_images_with_predictions += int(any(observed.values()))
            background_false_boxes += sum(map(len, observed.values()))
        comparisons = []
        for name in FRUIT_CLASSES:
            true_count = len(expected[name])
            predicted_count = len(observed[name])
            correct = matched_count(observed[name], expected[name])
            totals[name].update(
                tp=correct, fp=predicted_count - correct, fn=true_count - correct,
                absolute_count_error=abs(predicted_count - true_count),
            )
            comparisons.append(true_count == predicted_count)
        exact_counts += int(all(comparisons))

    per_class = {}
    for name, counts in totals.items():
        tp, fp, fn = (counts[key] for key in ("tp", "fp", "fn"))
        per_class[name] = {
            "instances": tp + fn, **counts,
            "precision": tp / (tp + fp) if tp + fp else 0.0,
            "recall": tp / (tp + fn) if tp + fn else 0.0,
            "f1": 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0,
            "count_mae": counts["absolute_count_error"] / len(images),
        }
    with weights.open("rb") as checkpoint:
        weights_hash = hashlib.file_digest(checkpoint, "sha256").hexdigest()
    return {
        "dataset": dataset.name, "split": split, "images": len(images),
        "weights_sha256": weights_hash,
        "confidence": CONFIDENCE, "matching_iou": MATCH_IOU,
        "pipeline": "FruitDetector.detect_photo, all classes before filtering to the four target classes",
        "background_images": background_images,
        "background_images_with_predictions": background_images_with_predictions,
        "background_false_boxes": background_false_boxes,
        "exact_counts_all_four": exact_counts,
        "macro_f1": sum(row["f1"] for row in per_class.values()) / len(FRUIT_CLASSES),
        "mean_per_class_count_mae": sum(row["count_mae"] for row in per_class.values()) / len(FRUIT_CLASSES),
        "per_class": per_class,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--split", default="test", choices=("val", "test"))
    parser.add_argument("--weights", type=Path, default=REPO / "weights" / "best.pt")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = evaluate(args.dataset, args.split, args.weights)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Evaluated {result['images']} photos. Macro F1: {result['macro_f1']:.4f}.")


if __name__ == "__main__":
    main()
