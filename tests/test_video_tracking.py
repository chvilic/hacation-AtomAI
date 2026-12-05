import unittest

import numpy as np

from video_tracking import TrackMemory, count_confirmed_tracks, summarize_tracks


def observation(box, source_id=None, class_name="apple"):
    item = {"class_name": class_name, "confidence": 0.9, "bbox_xyxy": box}
    if source_id is not None:
        item["track_id"] = source_id
    return item


def draw_frame(*objects):
    frame = np.zeros((170, 230, 3), dtype=np.uint8)
    for (x1, y1, x2, y2), color in objects:
        frame[y1:y2, x1:x2] = color
    return frame


RED = (5, 10, 235)
GREEN = (15, 210, 20)


class TrackMemoryTests(unittest.TestCase):
    def test_reappearance_keeps_id_even_when_bytetrack_id_changes(self):
        memory = TrackMemory(25)
        before = (25, 30, 80, 80)
        after = (38, 34, 93, 84)
        self.assertEqual(memory.update(draw_frame((before, RED)), [observation(before, 5)], 0)[0]["track_id"], 1)
        self.assertEqual(memory.update(draw_frame(), [], 50), [])
        matched = memory.update(draw_frame((after, RED)), [observation(after, 42)], 60)
        self.assertEqual(matched[0]["track_id"], 1)
        self.assertEqual(memory.update(draw_frame((after, RED)), [observation(after, 42)], 61)[0]["track_id"], 1)

    def test_two_visible_objects_keep_distinct_ids_and_color_disagreement_creates_new_id(self):
        memory = TrackMemory(25)
        first = (25, 30, 75, 80)
        second = (82, 30, 132, 80)
        frame = draw_frame((first, RED), (second, RED))
        detections = [observation(first, 9), observation(second, 10)]
        self.assertEqual([item["track_id"] for item in memory.update(frame, detections, 0)], [1, 2])
        result = memory.update(draw_frame((first, GREEN), (second, RED)),
                               [observation(second, 10), observation(first, 21)], 40)
        self.assertEqual([item["track_id"] for item in result], [2, 3])

    def test_ambiguous_identical_objects_are_not_merged(self):
        memory = TrackMemory(25)
        left = (20, 25, 70, 75)
        right = (80, 25, 130, 75)
        middle = (50, 25, 100, 75)
        memory.update(draw_frame((left, RED), (right, RED)), [observation(left, 1), observation(right, 2)], 0)
        result = memory.update(draw_frame((middle, RED)), [observation(middle, 3)], 45)
        self.assertEqual(result[0]["track_id"], 3)

    def test_expired_memory_creates_a_new_id_and_untracked_boxes_can_be_linked(self):
        memory = TrackMemory(25)
        box = (55, 25, 105, 75)
        frame = draw_frame((box, RED))
        first = memory.update(frame, [observation(box)], 0)[0]["track_id"]
        self.assertEqual(memory.update(frame, [observation(box, 23)], 3)[0]["track_id"], first)
        self.assertNotEqual(memory.update(frame, [observation(box, 46)], 110)[0]["track_id"], first)


class TrackEvidenceTests(unittest.TestCase):
    def test_counts_only_consistent_and_confident_tracks(self):
        box = (10, 10, 40, 40)
        sustained = observation(box, 1)
        weak = dict(observation(box, 2, "corn"), confidence=.55)
        flash = observation(box, 3, "potato")
        frames = [[sustained, weak, flash]] + [[sustained, weak]] * 29
        evidence = summarize_tracks(frames, fps=30)
        self.assertEqual(count_confirmed_tracks(evidence, 1.0, .70), {"apple": 1})
        self.assertEqual(count_confirmed_tracks(evidence, 0.0, 0.0), {"apple": 1, "corn": 1, "potato": 1})

    def test_missing_frames_and_class_switches_do_not_extend_confirmation(self):
        box = (10, 10, 40, 40)
        apple = observation(box, 1)
        similar = dict(observation(box, 1, "pear"), confidence=.80)
        frames = [[apple]] * 12 + [[]] * 20 + [[apple]] * 12 + [[similar]] * 12
        evidence = summarize_tracks(frames, fps=30)
        self.assertEqual(len(evidence), 1)
        self.assertEqual(evidence[0].class_name, "apple")
        self.assertAlmostEqual(evidence[0].continuous_seconds, .4)
        self.assertEqual(count_confirmed_tracks(evidence, .5, .70), {})
        self.assertEqual(count_confirmed_tracks(evidence, .4, .70), {"apple": 1})
