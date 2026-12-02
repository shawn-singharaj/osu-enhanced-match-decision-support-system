import sys
import unittest
from pathlib import Path
from unittest.mock import patch


class PlayerDetectionVerification(unittest.TestCase):
    def setUp(self):
        try:
            from software.player_tracking import detect_track_players as detector
        except ModuleNotFoundError as exc:
            if exc.name in {"cv2", "ultralytics"}:
                self.skipTest("Install the project dependencies to verify player detection")
            raise
        self.detector = detector

    def test_synthetic_ground_truth(self):
        import numpy as np
        import torch
        from ultralytics.engine.results import Results
        from ultralytics.utils.metrics import box_iou

        # Define 25 labeled boxes for a blank frame so the test is repeatable.
        ground_truth = torch.tensor([
            [x, y, x + 12, y + 24]
            for y in range(20, 120, 20)
            for x in range(20, 120, 20)
        ], dtype=torch.float32)
        pitch = np.float32([(10, 10), (120, 10), (120, 135), (10, 135)])
        frame = np.zeros((144, 160, 3), dtype=np.uint8)

        # Simulate 24 slightly shifted player detections, one missed player,
        # and one off-pitch person that the production filter should remove.
        detections = [
            [left + 1, top, right + 1, bottom, 0.9, 0]
            for left, top, right, bottom in ground_truth[:-1].tolist()
        ]
        detections.append([132, 30, 144, 54, 0.8, 0])
        result = Results(frame, path="synthetic.jpg", names={0: "person"},
                         boxes=torch.tensor(detections))
        filtered = self.detector.keep_on_pitch(result, pitch)

        # IoU is the overlap divided by the total area covered by either box.
        # A match needs at least 50% IoU, and each label can be used once.
        overlaps = box_iou(filtered.boxes.xyxy, ground_truth)
        true_positives = 0
        for prediction in filtered.boxes.conf.argsort(descending=True).tolist():
            overlap, label = overlaps[prediction].max(dim=0)
            if overlap.item() >= 0.50:
                true_positives += 1
                overlaps[:, label] = 0

        false_positives = len(filtered.boxes) - true_positives
        false_negatives = len(ground_truth) - true_positives
        # The fixture has one miss, so its expected score is 24 out of 25 (96%).
        score = true_positives / (true_positives + false_positives + false_negatives)
        summary = (
            f"Synthetic detection score {score:.1%} "
            f"({true_positives} matched, {false_positives} false positives, "
            f"{false_negatives} missed)"
        )
        print(summary)
        self.assertGreaterEqual(score, 0.96, summary)

    def test_first_frame_of_each_chunk(self):
        detector = self.detector

        chunks = sorted(
            path.resolve() for path in detector.INPUT_DIR.rglob("chunk_*.mp4")
            if path.is_file()
        )
        if not chunks:
            self.skipTest(f"No video chunks found in {detector.INPUT_DIR}")
        if not detector.MODEL_WEIGHTS.is_file():
            self.skipTest(f"Missing local model weights: {detector.MODEL_WEIGHTS}")

        # Load the real model once and reuse it across all chunks.
        model = detector.YOLO(str(detector.MODEL_WEIGHTS))
        predict = model.predict
        visited = []
        detection_counts = []

        def predict_first_frame(*, source, **options):
            chunk = Path(source)
            visited.append(chunk)
            with self.subTest(chunk=str(chunk.relative_to(detector.INPUT_DIR))):
                capture = detector.cv2.VideoCapture(source)
                try:
                    ok, frame = capture.read()
                finally:
                    capture.release()
                self.assertTrue(ok, f"Could not read the first frame of {chunk}")

                # Pass YOLO a single decoded frame and skip writing annotated output.
                options["save"] = False
                results = list(predict(source=frame, **options))
                self.assertEqual(len(results), 1)
                result = results[0]
                self.assertEqual(result.orig_shape, frame.shape[:2])
                self.assertIsNotNone(result.boxes)
                self.assertTrue((result.boxes.cls == 0).all(), "Expected person detections")
                detection_counts.append(len(result.boxes))
                yield result

        # Run the normal entry point so chunk discovery and pitch filtering are exercised.
        with patch.object(detector, "YOLO", return_value=model):
            with patch.object(model, "predict", side_effect=predict_first_frame):
                with patch.object(sys, "argv", [str(detector.__file__)]):
                    detector.main()

        self.assertEqual(visited, chunks)
        # Individual frames may be empty. Across the match we expect to find people.
        self.assertGreater(sum(detection_counts), 0, "No people detected across the chunks")
