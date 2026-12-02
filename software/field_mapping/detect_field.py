"""Project the pitch outline from marked reference frames into match footage."""

from dataclasses import dataclass

import cv2
import numpy as np


TRACKING_SIZE = (640, 360)
REGISTER_EVERY = 12
MAX_TRACKED_FRAMES = 36
OUTLINE_COLOR = (255, 255, 0)
OFFSCREEN_PREFIX = "offscreen_"
GOAL_LINES = {
    "left_goal_line": np.float32([(0, TRACKING_SIZE[1] - 1), (0, 0)]),
    "right_goal_line": np.float32(
        [(TRACKING_SIZE[0] - 1, 0), (TRACKING_SIZE[0] - 1, TRACKING_SIZE[1] - 1)]
    ),
}


@dataclass
class PitchReference:
    points: np.ndarray
    descriptors: np.ndarray
    edges: dict


def visible_pitch(edges, width, height):
    """Intersect the image rectangle with the inside of each pitch boundary."""
    polygon = np.float32([(0, 0), (width - 1, 0), (width - 1, height - 1), (0, height - 1)])
    for edge in edges.values():
        clipped = []
        for start, end in zip(np.roll(polygon, 1, axis=0), polygon):
            start_side = edge[:2] @ start + edge[2]
            end_side = edge[:2] @ end + edge[2]
            if (start_side >= 0) != (end_side >= 0):
                clipped.append(start + (end - start) * (start_side / (start_side - end_side)))
            if end_side >= 0:
                clipped.append(end)
        polygon = np.float32(clipped).reshape(-1, 2)
        if len(polygon) < 3:
            return None
    if cv2.contourArea(polygon) < 0.15 * width * height:
        return None
    return polygon


def draw_pitch(frame, polygon, hidden_edges=()):
    height, width = frame.shape[:2]
    scale = (np.float32(TRACKING_SIZE) - 1) / (np.float32([width, height]) - 1)
    for start, end in zip(polygon, np.roll(polygon, -1, axis=0)):
        scaled_endpoints = np.stack((start, end)) * scale
        if any(
            np.max(np.abs(scaled_endpoints @ edge[:2] + edge[2])) < 0.1
            for edge in hidden_edges
        ):
            continue
        start, end = np.rint((start, end)).astype(int)
        # Clipping to the image adds edges that are outside the camera view.
        if (start[0] == end[0] and start[0] in (0, width - 1)) or (
            start[1] == end[1] and start[1] in (0, height - 1)
        ):
            continue
        cv2.line(frame, tuple(start), tuple(end), OUTLINE_COLOR, 2, cv2.LINE_AA)


def grayscale(frame):
    return cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), TRACKING_SIZE)


def project_edge(endpoints, transform):
    projected = cv2.perspectiveTransform(endpoints[None].astype(np.float32), transform)[0]
    start, end = np.column_stack((projected, [1, 1]))
    line = np.cross(start, end)
    normal = np.linalg.norm(line[:2])
    if np.isfinite(line).all() and normal > 1:
        return line / normal
    return None


class PitchTracker:
    def __init__(self, calibration, video_path):
        self.features = cv2.SIFT_create(nfeatures=1200)
        self.matcher = cv2.BFMatcher(cv2.NORM_L2)
        reference_scale = (np.float32(TRACKING_SIZE) - 1) / (np.float32(calibration["frame_size"]) - 1)
        self.references = []
        capture = cv2.VideoCapture(str(video_path))
        try:
            for reference in calibration["references"]:
                capture.set(cv2.CAP_PROP_POS_MSEC, 1000 * reference["seconds"])
                ok, frame = capture.read()
                if not ok:
                    raise ValueError(f"Can't read pitch reference at {reference['seconds']}s from {video_path}")
                points, descriptors = self.extract_features(grayscale(frame))
                if descriptors is None:
                    raise ValueError(f"No features in pitch reference at {reference['seconds']}s")
                edges = {
                    name: np.float32(endpoints) * reference_scale
                    for name, endpoints in reference["edges"].items()
                }
                self.references.append(PitchReference(points, descriptors, edges))
        finally:
            capture.release()
        self.reset()

    def reset(self):
        self.frame_number = -1
        self.last_registration = -MAX_TRACKED_FRAMES - 1
        self.previous = None
        self.points = None
        self.edges = {}

    def extract_features(self, frame):
        keypoints, descriptors = self.features.detectAndCompute(frame, None)
        return np.float32([point.pt for point in keypoints]), descriptors

    def register(self, frame):
        points, descriptors = self.extract_features(frame)
        if descriptors is None or len(points) < 2:
            return None
        alignments = []
        for reference in self.references:
            pairs = self.matcher.knnMatch(reference.descriptors, descriptors, k=2)
            matches = [
                pair[0] for pair in pairs
                if len(pair) == 2 and pair[0].distance < 0.72 * pair[1].distance
            ]
            if len(matches) < 14:
                continue
            origin = np.float32([reference.points[m.queryIdx] for m in matches])
            target = np.float32([points[m.trainIdx] for m in matches])
            transform, inliers = cv2.findHomography(origin, target, cv2.RANSAC, 3)
            if transform is None:
                continue
            matched = target[inliers.ravel().astype(bool)]
            if len(matched) < 12 or (np.ptp(matched, axis=0) < (80, 48)).any():
                continue
            alignments.append((len(matched), reference, transform, matched))

        if not alignments:
            return None
        alignments.sort(key=lambda item: item[0], reverse=True)
        edges = {}
        for _, reference, transform, _ in alignments:
            for name, endpoints in reference.edges.items():
                if name in edges:
                    continue
                line = project_edge(endpoints, transform)
                if line is not None:
                    edges[name] = line
            if len(edges) == 4:
                break

        # A reference can end before an opposite goal line enters the shot.
        # In that case, use its image edge as a conservative limit on detections.
        best_transform, best_points = alignments[0][2:]
        for name, endpoints in GOAL_LINES.items():
            if name not in edges:
                line = project_edge(endpoints, best_transform)
                if line is not None:
                    edges[OFFSCREEN_PREFIX + name] = line

        if len(edges) == 4 and visible_pitch(edges, *TRACKING_SIZE) is not None:
            return edges, np.float32(best_points[:200])
        return None

    def track(self, frame):
        if self.points is None:
            return None
        moved, found, _ = cv2.calcOpticalFlowPyrLK(self.previous, frame, self.points, None)
        if moved is None:
            return None
        returned, found_back, _ = cv2.calcOpticalFlowPyrLK(frame, self.previous, moved, None)
        if returned is None:
            return None
        consistent = (
            found.ravel().astype(bool)
            & found_back.ravel().astype(bool)
            & (np.linalg.norm(returned - self.points, axis=1) < 1.5)
        )
        if consistent.sum() < 12:
            return None
        transform, inliers = cv2.estimateAffinePartial2D(
            self.points[consistent], moved[consistent], ransacReprojThreshold=2
        )
        if transform is None or inliers.sum() < 10 or not 0.90 < np.linalg.norm(transform[:, 0]) < 1.10:
            return None
        inverse = cv2.invertAffineTransform(transform)
        inverse = np.vstack((inverse, [0, 0, 1]))
        edges = {name: line @ inverse for name, line in self.edges.items()}
        return edges, moved[consistent][inliers.ravel().astype(bool)]

    def update(self, frame):
        self.frame_number += 1
        gray = grayscale(frame)
        age = self.frame_number - self.last_registration
        alignment = None
        if self.frame_number % REGISTER_EVERY == 0:
            alignment = self.register(gray)
            if alignment is not None:
                self.last_registration = self.frame_number
        if alignment is None and age <= MAX_TRACKED_FRAMES:
            alignment = self.track(gray)
        self.previous = gray

        if alignment is None:
            self.points = None
            self.edges = {}
            return None

        self.edges, self.points = alignment
        polygon = visible_pitch(self.edges, *TRACKING_SIZE)
        if polygon is None:
            self.points = None
            return None
        scale = (np.float32(frame.shape[1::-1]) - 1) / (np.float32(TRACKING_SIZE) - 1)
        return np.float32(polygon * scale)

    def draw(self, frame, polygon):
        hidden_edges = [edge for name, edge in self.edges.items() if name.startswith(OFFSCREEN_PREFIX)]
        draw_pitch(frame, polygon, hidden_edges)
