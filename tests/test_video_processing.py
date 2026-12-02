import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from software.video_processing import chunk_video


class ChunkVideoTests(unittest.TestCase):
    def setUp(self):
        # Give each test its own folder so it can create files safely.
        temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(temp_dir.cleanup)
        self.video_dir = Path(temp_dir.name)
        directories = patch.multiple(
            chunk_video, INPUT_DIR=self.video_dir, OUTPUT_DIR=self.video_dir
        )
        directories.start()
        self.addCleanup(directories.stop)

    def test_reports_missing_ffmpeg(self):
        # Simulate a machine that does not have FFmpeg on PATH.
        with patch.object(chunk_video.shutil, "which", return_value=None):
            with self.assertRaisesRegex(SystemExit, "FFmpeg is required"):
                chunk_video.main()

    def test_ignores_non_mp4_files_and_directories(self):
        # A directory can have an .mp4 extension too. Only files should reach FFmpeg.
        (self.video_dir / "notes.txt").touch()
        (self.video_dir / "folder.mp4").mkdir()

        with patch.object(chunk_video.shutil, "which", return_value="ffmpeg"):
            with patch.object(chunk_video.subprocess, "run") as run:
                with patch("builtins.print") as report:
                    chunk_video.main()

        run.assert_not_called()
        report.assert_called_once_with(f"No videos found in {self.video_dir}")

    def test_skips_existing_output_directory(self):
        # Leave a known chunk in place and check its contents after a rerun.
        video = self.video_dir / "match.mp4"
        video.touch()
        destination = self.video_dir / "match.mp4_chunks"
        destination.mkdir()
        existing_chunk = destination / "chunk_000.mp4"
        existing_chunk.write_bytes(b"existing chunk")

        with patch.object(chunk_video.shutil, "which", return_value="ffmpeg"):
            with patch.object(chunk_video.subprocess, "run") as run:
                with patch("builtins.print") as report:
                    chunk_video.main()

        run.assert_not_called()
        report.assert_called_once_with(
            f"Skipping {video.name}. Output folder already exists."
        )
        self.assertEqual(existing_chunk.read_bytes(), b"existing chunk")

    def test_passes_segment_options_to_ffmpeg_for_uppercase_mp4(self):
        # Check the command with a name that includes spaces and an uppercase extension.
        video = self.video_dir / "sample match.MP4"
        video.touch()
        destination = self.video_dir / "sample match.MP4_chunks"

        with patch.object(chunk_video.shutil, "which", return_value="ffmpeg"):
            with patch.object(chunk_video.subprocess, "run") as run:
                with patch("builtins.print"):
                    chunk_video.main()

        self.assertTrue(destination.is_dir())
        run.assert_called_once_with(
            [
                "ffmpeg",
                "-i", str(video),
                "-c", "copy",
                "-f", "segment",
                "-segment_time", str(chunk_video.CHUNK_SECONDS),
                "-reset_timestamps", "1",
                str(destination / "chunk_%03d.mp4"),
            ],
            check=True,
        )

    def test_splits_video_and_keeps_the_final_partial_chunk(self):
        ffmpeg = shutil.which("ffmpeg")
        ffprobe = shutil.which("ffprobe")
        if not ffmpeg or not ffprobe:
            self.skipTest("FFmpeg and FFprobe must be on PATH")

        video = self.video_dir / "sample match.mp4"
        # One keyframe per second gives stream copying predictable split points.
        subprocess.run(
            [
                ffmpeg, "-v", "error", "-f", "lavfi",
                "-i", "color=size=64x64:rate=10:duration=5",
                "-c:v", "mpeg4", "-g", "10", str(video),
            ],
            check=True,
        )

        # Five seconds at two seconds per chunk leaves a one-second final clip.
        with patch.object(chunk_video, "CHUNK_SECONDS", 2):
            chunk_video.main()

        chunks = sorted((self.video_dir / "sample match.mp4_chunks").iterdir())
        self.assertEqual(
            [chunk.name for chunk in chunks],
            ["chunk_000.mp4", "chunk_001.mp4", "chunk_002.mp4"],
        )

        # Read the output files to check their actual timing and frame counts.
        for chunk, expected_duration in zip(chunks, [2.0, 2.0, 1.0]):
            with self.subTest(chunk=chunk.name):
                result = subprocess.run(
                    [
                        ffprobe, "-v", "error", "-select_streams", "v:0",
                        "-count_frames",
                        "-show_entries", "stream=start_time,duration,nb_read_frames",
                        "-of", "json", str(chunk),
                    ],
                    check=True,
                    capture_output=True,
                    text=True,
                )
                stream, = json.loads(result.stdout)["streams"]
                self.assertAlmostEqual(float(stream["start_time"]), 0.0)
                self.assertAlmostEqual(float(stream["duration"]), expected_duration)
                self.assertEqual(int(stream["nb_read_frames"]), expected_duration * 10)


class MatchChunkVerification(unittest.TestCase):
    def test_first_two_seconds_of_each_match_chunk(self):
        # Use the existing match files here. The test only opens them for reading.
        source = chunk_video.INPUT_DIR / "Oregon State vs Seattle University 9.23.26 - Angle 1.mp4"
        chunk_dir = chunk_video.OUTPUT_DIR / f"{source.name}_chunks"
        if not source.is_file() or not chunk_dir.is_dir():
            self.skipTest(f"Original match video and its chunk folder are required in {source.parent}")
        chunks = sorted(path for path in chunk_dir.glob("chunk_*.mp4") if path.is_file())
        self.assertTrue(chunks, f"No chunk_*.mp4 files found in {chunk_dir}")

        try:
            import cv2
            import numpy as np
        except ModuleNotFoundError as exc:
            if exc.name in {"cv2", "numpy"}:
                self.skipTest("OpenCV and NumPy are required to compare match frames")
            raise

        original = cv2.VideoCapture(str(source))
        self.addCleanup(original.release)
        self.assertTrue(original.isOpened(), f"Could not open {source}")
        original_frame_count = int(original.get(cv2.CAP_PROP_FRAME_COUNT))
        sample_frames = round(2 * original.get(cv2.CAP_PROP_FPS))
        self.assertGreater(original_frame_count, 0)
        self.assertGreater(sample_frames, 0)

        next_source_frame = 0
        for index, chunk in enumerate(chunks):
            with self.subTest(chunk=chunk.name):
                capture = cv2.VideoCapture(str(chunk))
                try:
                    self.assertTrue(capture.isOpened(), f"Could not open {chunk}")
                    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
                    self.assertGreater(frame_count, 0, f"No video frames in {chunk.name}")

                    # Stream-copy cuts can fall after the nominal time boundary.
                    # Use the actual preceding frame counts to locate each cut.
                    start_frame = next_source_frame
                    next_source_frame += frame_count
                    self.assertEqual(chunk.name, f"chunk_{index:03d}.mp4")
                    self.assertTrue(
                        original.set(cv2.CAP_PROP_POS_FRAMES, start_frame),
                        f"Could not seek the original video to frame {start_frame}",
                    )
                    # Compare two seconds of decoded frames, or the whole chunk if it is shorter.
                    for offset in range(min(sample_frames, frame_count)):
                        source_ok, source_frame = original.read()
                        chunk_ok, chunk_frame = capture.read()
                        source_index = start_frame + offset
                        self.assertTrue(source_ok, f"Could not read original frame {source_index}")
                        self.assertTrue(chunk_ok, f"Could not read frame {offset} of {chunk.name}")
                        self.assertTrue(
                            np.array_equal(chunk_frame, source_frame),
                            f"{chunk.name} frame {offset} differs from original frame {source_index}",
                        )
                finally:
                    capture.release()

        # A different total can reveal missing or extra frames outside the samples.
        self.assertEqual(
            next_source_frame, original_frame_count,
            "The combined chunk frame count differs from the original match video",
        )
