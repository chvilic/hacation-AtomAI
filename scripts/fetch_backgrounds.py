"""Download the 22 Open Images training backgrounds recorded in the source manifest."""

import argparse
import json
from io import BytesIO
from pathlib import Path
from urllib.request import urlopen

from PIL import Image, ImageOps


MANIFEST = (Path(__file__).resolve().parents[1] / "docs" / "defense" / "evidence"
            / "open-images-cup-sources.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    records = json.loads(MANIFEST.read_text(encoding="utf-8"))["train"]
    args.output.mkdir(parents=True, exist_ok=True)
    for record in records:
        destination = args.output / record["file"]
        if destination.is_file():
            continue
        url = f"https://open-images-dataset.s3.amazonaws.com/validation/{record['image_id']}.jpg"
        with urlopen(url, timeout=30) as response, Image.open(BytesIO(response.read())) as source:
            ImageOps.exif_transpose(source).convert("RGB").save(destination, quality=95)
    print(f"Open Images: {len(records)} training backgrounds in {args.output}")


if __name__ == "__main__":
    main()
