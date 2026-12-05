"""Проверка собственного набора фотографий для хакатона."""

import argparse
import hashlib
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path


CLASSES = ("apple", "banana", "pear", "orange")
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


@dataclass
class Counts:
    positive: int = 0
    negative: int = 0
    objects: Counter = field(default_factory=Counter)

    @property
    def photos(self):
        return self.positive + self.negative


def read_boxes(path):
    boxes = []
    for number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        fields = line.split()
        if not fields:
            continue
        try:
            class_id, *coordinates = fields
            class_id = int(class_id)
            x, y, width, height = map(float, coordinates)
        except ValueError:
            raise ValueError(f"{path}, строка {number}: ожидается class x y width height") from None
        if not 0 <= class_id < len(CLASSES):
            raise ValueError(f"{path}, строка {number}: неизвестный класс {class_id}")
        tolerance = 1e-6
        if not (
            0 < width <= 1
            and 0 < height <= 1
            and width / 2 - tolerance <= x <= 1 - width / 2 + tolerance
            and height / 2 - tolerance <= y <= 1 - height / 2 + tolerance
        ):
            raise ValueError(f"{path}, строка {number}: некорректная рамка")
        boxes.append((class_id, x, y, width, height))
    if len(boxes) != len(set(boxes)):
        raise ValueError(f"{path}: повторяющиеся строки разметки")
    return Counter(CLASSES[class_id] for class_id, *_ in boxes)


def audit(root):
    counts = {"train": Counts(), "val": Counts()}
    errors = []
    known_hashes = {}
    known_series = {}

    for split, stats in counts.items():
        images_dir = root / "images" / split
        labels_dir = root / "labels" / split
        for folder in (images_dir, labels_dir):
            if not folder.is_dir():
                errors.append(f"Отсутствует папка {folder}")
        image_paths = sorted(
            path for path in images_dir.rglob("*")
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
        )
        image_keys = [path.relative_to(images_dir).with_suffix(".txt") for path in image_paths]
        ambiguous = {key for key, count in Counter(image_keys).items() if count > 1}
        for path, key in zip(image_paths, image_keys):
            if key in ambiguous:
                errors.append(f"{path}: несколько фото с одним файлом разметки")
                continue
            if len(key.parts) < 2:
                errors.append(f"{path}: положите фото в папку с уникальным именем серии")
                continue
            series = key.parts[0].casefold()
            if known_series.setdefault(series, split) != split:
                errors.append(f"{path}: серия уже есть в другой части датасета")
                continue
            try:
                digest = hashlib.sha256(path.read_bytes()).digest()
                if digest in known_hashes:
                    errors.append(f"{path}: точная копия файла {known_hashes[digest]}")
                    continue
                known_hashes[digest] = path
                objects = read_boxes(labels_dir / key)
            except FileNotFoundError:
                errors.append(f"{path}: нет файла разметки {labels_dir / key}")
                continue
            except (OSError, ValueError) as error:
                errors.append(str(error))
                continue
            if objects:
                stats.positive += 1
                stats.objects.update(objects)
            else:
                stats.negative += 1
        for key in sorted({path.relative_to(labels_dir) for path in labels_dir.rglob("*.txt")} - set(image_keys)):
            errors.append(f"{labels_dir / key}: нет фотографии для разметки")
    return counts, errors


def count_checks(counts):
    train, val = counts["train"], counts["val"]
    yield "Всего фото", train.photos + val.photos, 200
    yield "Фото с фруктами", train.positive + val.positive, 160
    yield "Фото без целевых фруктов", train.negative + val.negative, 40
    for name, minimum, minimum_negative, minimum_objects in (
        ("train", 150, 30, 40),
        ("val", 50, 10, 15),
    ):
        stats = counts[name]
        yield f"{name} / фото", stats.photos, minimum
        yield f"{name} / фото без целевых фруктов", stats.negative, minimum_negative
        for fruit in CLASSES:
            yield f"{name} / {fruit}", stats.objects[fruit], minimum_objects
    for fruit in CLASSES:
        yield f"Всего / {fruit}", train.objects[fruit] + val.objects[fruit], 60


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Папка собственного набора с images и labels")
    args = parser.parse_args()
    counts, errors = audit(args.root)
    checks = list(count_checks(counts))
    for name, actual, minimum in checks:
        shortage = f" (не хватает {minimum - actual})" if actual < minimum else ""
        print(f"{name}: {actual} / {minimum}{shortage}")
    for error in errors:
        print(f"Ошибка: {error}")
    return int(bool(errors) or any(actual < minimum for _, actual, minimum in checks))


if __name__ == "__main__":
    raise SystemExit(main())
