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
        temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(temp_dir.cleanup)
        self.video_dir = Path(temp_dir.name)
        directories = patch.multiple(
            chunk_video, INPUT_DIR=self.video_dir, OUTPUT_DIR=self.video_dir
        )
        directories.start()
        self.addCleanup(directories.stop)

    def test_reports_missing_ffmpeg(self):
        with patch.object(chunk_video.shutil, "which", return_value=None):
            with self.assertRaisesRegex(SystemExit, "FFmpeg is required"):
                chunk_video.main()

    def test_ignores_non_mp4_files_and_directories(self):
        (self.video_dir / "notes.txt").touch()
        (self.video_dir / "folder.mp4").mkdir()

        with patch.object(chunk_video.shutil, "which", return_value="ffmpeg"):
            with patch.object(chunk_video.subprocess, "run") as run:
                with patch("builtins.print") as report:
                    chunk_video.main()

        run.assert_not_called()
        report.assert_called_once_with(f"No videos found in {self.video_dir}")

    def test_skips_existing_output_directory(self):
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

        with patch.object(chunk_video, "CHUNK_SECONDS", 2):
            chunk_video.main()

        chunks = sorted((self.video_dir / "sample match.mp4_chunks").iterdir())
        self.assertEqual(
            [chunk.name for chunk in chunks],
            ["chunk_000.mp4", "chunk_001.mp4", "chunk_002.mp4"],
        )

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
