from collections import Counter, defaultdict
from dataclasses import dataclass, field
from math import hypot

import cv2
import numpy as np


REAPPEARANCE_SECONDS = 4
AMBIGUITY_MARGIN = 0.10


def center(box):
    x1, y1, x2, y2 = box
    return (x1 + x2) / 2, (y1 + y2) / 2


def appearance_histogram(frame, box):
    x1, y1, x2, y2 = box
    height, width = frame.shape[:2]
    margin_x = (x2 - x1) * 0.15
    margin_y = (y2 - y1) * 0.15
    left = max(0, round(x1 + margin_x))
    top = max(0, round(y1 + margin_y))
    right = min(width, round(x2 - margin_x))
    bottom = min(height, round(y2 - margin_y))
    if right <= left or bottom <= top:
        return None
    crop = cv2.resize(frame[top:bottom, left:right], (32, 32), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1, 2], None, [12, 4, 4], [0, 180, 0, 256, 0, 256])
    return cv2.normalize(hist, hist, alpha=1, norm_type=cv2.NORM_L1)


@dataclass
class Observation:
    box: tuple[float, float, float, float]
    histogram: np.ndarray | None
    frame: int
    source_id: int | None
    velocity: tuple[float, float] = (0.0, 0.0)
    class_votes: Counter = field(default_factory=Counter)

    @property
    def class_name(self):
        return self.class_votes.most_common(1)[0][0]


class TrackMemory:
    """Map ByteTrack IDs to stable IDs and reconnect recent, unambiguous disappearances."""

    def __init__(self, fps):
        self.fps = fps
        self.max_gap = max(1, round(REAPPEARANCE_SECONDS * fps))
        self.next_id = 1
        self.tracks = {}
        self.source_ids = {}

    def forget_expired(self, frame_index):
        expired = [track_id for track_id, track in self.tracks.items() if frame_index - track.frame > self.max_gap]
        for track_id in expired:
            previous = self.tracks.pop(track_id)
            self.source_ids.pop(previous.source_id, None)

    def match_score(self, track, item, histogram, frame_index):
        if item["class_name"] != track.class_name or histogram is None or track.histogram is None:
            return None

        x1, y1, x2, y2 = item["bbox_xyxy"]
        previous_width = track.box[2] - track.box[0]
        previous_height = track.box[3] - track.box[1]
        width, height = x2 - x1, y2 - y1
        if min(width, previous_width, height, previous_height) <= 0:
            return None
        width_ratio = min(width, previous_width) / max(width, previous_width)
        height_ratio = min(height, previous_height) / max(height, previous_height)
        if min(width_ratio, height_ratio) < 0.55:
            return None

        cx, cy = center(item["bbox_xyxy"])
        last_x, last_y = center(track.box)
        gap = frame_index - track.frame
        projected_frames = min(gap, max(1, round(self.fps / 4)))
        projected_x = last_x + projected_frames * track.velocity[0]
        projected_y = last_y + projected_frames * track.velocity[1]
        distance = min(hypot(cx - last_x, cy - last_y), hypot(cx - projected_x, cy - projected_y))
        distance /= (hypot(width, height) + hypot(previous_width, previous_height)) / 2
        appearance = cv2.compareHist(track.histogram, histogram, cv2.HISTCMP_BHATTACHARYYA)
        if distance > 0.85 or appearance > 0.48:
            return None

        return 0.60 * distance + 0.30 * appearance + 0.10 * (1 - min(width_ratio, height_ratio))

    def remember(self, track_id, item, histogram, frame_index):
        source_id = item.get("track_id")
        box = tuple(item["bbox_xyxy"])
        previous = self.tracks.get(track_id)
        if previous is None:
            track = Observation(box, histogram, frame_index, source_id)
        else:
            old_x, old_y = center(previous.box)
            x, y = center(box)
            gap = max(1, frame_index - previous.frame)
            velocity = ((x - old_x) / gap, (y - old_y) / gap)
            if histogram is None:
                histogram = previous.histogram
            elif previous.histogram is not None:
                histogram = 0.75 * previous.histogram + 0.25 * histogram
            track = Observation(box, histogram, frame_index, previous.source_id, velocity, previous.class_votes)
        if source_id is not None:
            if track.source_id != source_id:
                self.source_ids.pop(track.source_id, None)
            track.source_id = source_id
            self.source_ids[source_id] = track_id
        track.class_votes[item["class_name"]] += item["confidence"]
        self.tracks[track_id] = track

    def update(self, frame, detections, frame_index):
        self.forget_expired(frame_index)
        histograms = [appearance_histogram(frame, item["bbox_xyxy"]) for item in detections]
        assigned = {}
        occupied = set()
        for index, item in enumerate(detections):
            track_id = self.source_ids.get(item.get("track_id"))
            if track_id is not None and track_id not in occupied:
                assigned[index] = track_id
                occupied.add(track_id)

        by_detection = defaultdict(list)
        by_track = defaultdict(list)
        for index, item in enumerate(detections):
            if index in assigned:
                continue
            for track_id, track in self.tracks.items():
                if track_id in occupied:
                    continue
                score = self.match_score(track, item, histograms[index], frame_index)
                if score is not None:
                    by_detection[index].append((score, track_id))
                    by_track[track_id].append((score, index))

        # Require a clear best match in both directions before reusing an ID.
        for index, candidates in by_detection.items():
            candidates.sort()
            score, track_id = candidates[0]
            competitors = sorted(by_track[track_id])
            if competitors[0][1] != index:
                continue
            if len(candidates) > 1 and candidates[1][0] - score < AMBIGUITY_MARGIN:
                continue
            if len(competitors) > 1 and competitors[1][0] - score < AMBIGUITY_MARGIN:
                continue
            assigned[index] = track_id

        result = []
        for index, item in enumerate(detections):
            track_id = assigned.get(index)
            if track_id is None:
                track_id = self.next_id
                self.next_id += 1
            self.remember(track_id, item, histograms[index], frame_index)
            result.append(dict(item, track_id=track_id))
        return result


@dataclass
class ClassObservations:
    last_frame: int = -2
    streak: int = 0
    longest_streak: int = 0
    sightings: int = 0
    confidence_sum: float = 0.0

    def observe(self, frame, confidence):
        self.streak = self.streak + 1 if frame == self.last_frame + 1 else 1
        self.longest_streak = max(self.longest_streak, self.streak)
        self.last_frame = frame
        self.sightings += 1
        self.confidence_sum += confidence


@dataclass(frozen=True)
class TrackEvidence:
    class_name: str
    continuous_seconds: float
    mean_confidence: float


def summarize_tracks(frame_detections, fps):
    observations = defaultdict(lambda: defaultdict(ClassObservations))
    for frame, detections in enumerate(frame_detections):
        for item in detections:
            track_id = item.get("track_id")
            if track_id is not None:
                observations[track_id][item["class_name"]].observe(frame, item["confidence"])

    evidence = []
    for classes in observations.values():
        name, observed = max(classes.items(), key=lambda pair: pair[1].confidence_sum)
        evidence.append(TrackEvidence(
            class_name=name,
            continuous_seconds=observed.longest_streak / fps,
            mean_confidence=observed.confidence_sum / observed.sightings,
        ))
    return evidence


def count_confirmed_tracks(evidence, min_seconds, min_confidence):
    return Counter(
        track.class_name
        for track in evidence
        if track.continuous_seconds >= min_seconds and track.mean_confidence >= min_confidence
    )
