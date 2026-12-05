import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from PIL import Image

from batch_predict import predict_folder
from nutrition import FOOD_NAMES


class BatchPredictTests(unittest.TestCase):
    def test_exports_nested_jpeg_and_png_with_explicit_empty_rows(self):
        detection = {"class_name": "pear", "confidence": 0.9, "bbox_xyxy": [1, 2, 8, 9]}
        extra = {**detection, "class_name": "tomato"}
        detector = Mock()
        detector.detect_photo.side_effect = [[detection, extra], []]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "nested").mkdir()
            Image.new("RGB", (10, 12)).save(root / "nested" / "one.JPG")
            Image.new("RGBA", (11, 13)).save(root / "two.PNG")
            (root / "ignore.txt").write_text("ignored", encoding="utf-8")
            first, second = predict_folder(root, detector)

        self.assertEqual(first["file"], "nested/one.JPG")
        self.assertEqual((first["width"], first["height"]), (10, 12))
        self.assertEqual(first["detections"], [detection])
        self.assertEqual(first["counts"], dict(apple=0, banana=0, pear=1, orange=0))
        self.assertEqual(second["file"], "two.PNG")
        self.assertEqual(second["detections"], [])
        self.assertEqual(second["counts"], dict(apple=0, banana=0, pear=0, orange=0))
        for call in detector.detect_photo.call_args_list:
            self.assertEqual(call.args[0].mode, "RGB")
            self.assertEqual(call.kwargs["class_names"], FOOD_NAMES)

    def test_reports_invalid_image_by_name(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "broken.png").write_bytes(b"not an image")
            with patch("batch_predict.Image.open", side_effect=OSError("invalid image")), \
                    self.assertRaisesRegex(ValueError, r"broken\.png"):
                predict_folder(root, Mock())
