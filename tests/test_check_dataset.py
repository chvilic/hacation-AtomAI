import tempfile
import unittest
from pathlib import Path

from check_dataset import CLASSES, Counts, audit, count_checks


class DatasetAuditTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        for split in ("train", "val"):
            for kind in ("images", "labels"):
                (self.root / kind / split).mkdir(parents=True)

    def add_photo(self, split, series, name, content, label):
        image_path = self.root / "images" / split / series / f"{name}.jpg"
        label_path = self.root / "labels" / split / series / f"{name}.txt"
        image_path.parent.mkdir(parents=True, exist_ok=True)
        image_path.write_bytes(content)
        if label is not None:
            label_path.parent.mkdir(parents=True, exist_ok=True)
            label_path.write_text(label, encoding="utf-8")

    def test_empty_label_counts_as_negative_but_missing_label_does_not(self):
        self.add_photo("train", "kitchen", "fruit", b"1", "0 0.25 0.5 0.5 1\n")
        self.add_photo("val", "table", "empty", b"2", "")
        self.add_photo("val", "table", "unreviewed", b"3", None)

        counts, errors = audit(self.root)

        self.assertEqual(counts["train"].objects["apple"], 1)
        self.assertEqual(counts["val"].negative, 1)
        self.assertEqual(len(errors), 1)
        self.assertIn("нет файла разметки", errors[0])

    def test_rejects_duplicate_images_split_series_and_invalid_boxes(self):
        self.add_photo("train", "kitchen", "first", b"original", "")
        self.add_photo("train", "kitchen", "copy", b"original", "")
        self.add_photo("val", "kitchen", "second", b"new", "")
        self.add_photo("val", "table", "bad", b"broken label", "0 0 0.5 0.5 0.5")

        counts, errors = audit(self.root)

        self.assertEqual(counts["train"].negative, 1)
        self.assertEqual(counts["val"].photos, 0)
        self.assertTrue(any("точная копия" in error for error in errors))
        self.assertTrue(any("другой части" in error for error in errors))
        self.assertTrue(any("некорректная рамка" in error for error in errors))

    def test_split_minimums_can_pass_while_combined_class_minimum_fails(self):
        train = Counts(positive=120, negative=30)
        val = Counts(positive=40, negative=10)
        train.objects.update({fruit: 40 for fruit in CLASSES})
        val.objects.update({fruit: 15 for fruit in CLASSES})

        checks = list(count_checks({"train": train, "val": val}))
        shortages = [(name, minimum - actual) for name, actual, minimum in checks if actual < minimum]

        self.assertEqual(shortages, [(f"Всего / {fruit}", 5) for fruit in CLASSES])
        val.objects.update({fruit: 5 for fruit in CLASSES})
        self.assertTrue(all(actual >= minimum for _, actual, minimum in count_checks({"train": train, "val": val})))


if __name__ == "__main__":
    unittest.main()
