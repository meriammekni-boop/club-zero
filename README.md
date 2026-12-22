# Club Zero - Player tracking

| File | What it is |
|---|---|
| results.json | Results in the requested format |
| answers.pdf | Method, risky movement, tracking failures |
| spot_the_mistakes.pdf | "Spot the mistakes" answer |
| id_change.jpg | "Try it for real" screenshot |
| tracked.mp4 | Tracked video |
| analyze.py | Analysis of the tracking data |
| track.py | Detection and tracking on video (YOLOv8s + BoT-SORT) |
| id_swap_T07_T09.png, paths.png | Figures |

## Run
    pip install -r requirements.txt
    python analyze.py club_zero_football_tracks.csv
    python track.py clip.mp4 0

Second run: track_v2.py (yolov8m, longer buffer, ReID), result in id_change_v2.jpg.
