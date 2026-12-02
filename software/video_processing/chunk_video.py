from pathlib import Path
import shutil
import subprocess


#to run do: python software/video_processing/chunk_video.py

#CHANGE THIS VAR TO ADJUST THE LENGTH OF THE CHUNKED VIDEOS
CHUNK_SECONDS = 5 * 60

VIDEO_EXTENSIONS = {".mp4"}

PROJECT_ROOT = Path(__file__).resolve().parents[2]
INPUT_DIR = PROJECT_ROOT / "data" / "sample_videos"
OUTPUT_DIR = PROJECT_ROOT / "data" / "sample_videos"






def main():

    #checks ffmpeg is installed
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise SystemExit("FFmpeg is required. Install it and add it to your PATH.")

    # Get all video files in the input directory
    videos = sorted(
        path for path in INPUT_DIR.iterdir()
        if path.is_file() and path.suffix.lower() in VIDEO_EXTENSIONS
    )
    if not videos:
        print(f"No videos found in {INPUT_DIR}")
        return

    #loop through the video
    for video in videos:
        destination = OUTPUT_DIR / f"{video.name}_chunks"   #create destination folder for the chunks

        try:
            destination.mkdir(parents=True)
        except FileExistsError:
            print(f"Skipping {video.name}. Output folder already exists.")
            continue


        print(f"Splitting {video.name}...", flush=True)



        # WHERE ffmpeg is used to split the video into chunks of CHUNK_SECONDS length. The output files are named chunk_000.mp4, chunk_001.mp4, etc., and are saved in the destination folder.
        # Use ffmpeg to split the video into chunks
        subprocess.run(
            [
                ffmpeg,
                "-i", str(video),
                "-c", "copy",
                "-f", "segment",
                "-segment_time", str(CHUNK_SECONDS),
                "-reset_timestamps", "1",
                str(destination / "chunk_%03d.mp4"),
            ],
            check=True,
        )



if __name__ == "__main__":
    main()
