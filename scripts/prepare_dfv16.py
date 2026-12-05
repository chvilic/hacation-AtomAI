"""Remap official DFV16 YOLO labels and optionally add the recorded training backgrounds."""

import argparse
import json
from collections import Counter
from pathlib import Path, PurePosixPath
from shutil import copyfile, copyfileobj
from zipfile import ZipFile


EVIDENCE = Path(__file__).resolve().parents[1] / "docs" / "defense" / "evidence"
SOURCE_CLASS_IDS = {0: 0, 1: 0, 3: 1, 11: 2, 10: 3, 2: 4, 4: 5, 5: 6,
                    6: 7, 7: 8, 8: 9, 9: 10, 12: 11, 13: 12, 14: 13, 15: 14}
EXPECTED_IMAGES = {"train": 2112, "val": 453, "test": 452}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def prepare_split(archive, output, split, seen_names):
    prefix = f"01_YOLO_Detection/{split}"
    images_dir = output / "images" / split
    labels_dir = output / "labels" / split
    images_dir.mkdir(parents=True)
    labels_dir.mkdir(parents=True)
    images = 0
    boxes = Counter()
    for entry in archive.namelist():
        path = PurePosixPath(entry)
        if path.parent.as_posix() != f"{prefix}/images" or path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        if path.stem in seen_names:
            raise ValueError(f"Repeated image stem: {path.stem}")
        seen_names.add(path.stem)
        rows = []
        label_path = f"{prefix}/labels/{path.stem}.txt"
        for line in archive.read(label_path).decode("utf-8-sig").splitlines():
            if line.strip():
                source_id, x, y, width, height = line.split()
                target_id = SOURCE_CLASS_IDS[int(source_id)]
                rows.append(f"{target_id} {x} {y} {width} {height}")
                boxes[target_id] += 1
        with archive.open(entry) as source, (images_dir / path.name).open("wb") as destination:
            copyfileobj(source, destination)
        (labels_dir / f"{path.stem}.txt").write_text("\n".join(rows), encoding="utf-8")
        images += 1
    if images != EXPECTED_IMAGES[split]:
        raise ValueError(f"{split}: expected {EXPECTED_IMAGES[split]} images, found {images}")
    return images, sum(boxes.values())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--backgrounds", type=Path, help="Directory of the 22 original Open Images files")
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")

    backgrounds = []
    if args.backgrounds:
        manifest = json.loads((EVIDENCE / "open-images-cup-sources.json").read_text(encoding="utf-8"))
        backgrounds = [args.backgrounds / record["file"] for record in manifest["train"]]
        missing = [str(path) for path in backgrounds if not path.is_file()]
        if missing:
            parser.error("Missing backgrounds: " + ", ".join(missing))

    with ZipFile(args.archive) as archive:
        seen_names = set()
        for split in EXPECTED_IMAGES:
            images, boxes = prepare_split(archive, args.output, split, seen_names)
            print(f"{split}: {images} DFV16 images, {boxes} boxes")
    for path in backgrounds:
        copyfile(path, args.output / "images" / "train" / path.name)
        (args.output / "labels" / "train" / f"{path.stem}.txt").touch()
    config = (EVIDENCE / "dfv16-classes.yaml").read_text(encoding="utf-8")
    dataset_path = json.dumps(args.output.resolve().as_posix(), ensure_ascii=False)
    (args.output / "data.yaml").write_text(f"path: {dataset_path}\n{config}", encoding="utf-8")
    print(f"Training backgrounds from Open Images: {len(backgrounds)}")


if __name__ == "__main__":
    main()
