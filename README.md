# NBA Movement Tracking

Turning ordinary basketball video into player-tracking data: where every player is on the court, in feet, on every frame.

![Tracker output on an NBA broadcast (left) projected onto a half-court diagram (right)](docs/images/tracking_court_view.jpg)
*Left: detections and track IDs on the broadcast (green = projected inside the half court, orange = outside it). Right: the same frame on a court diagram. Track IDs already in the high 20s by frame 200 show the main open problem: ID switching.*

## Why

Optical player tracking (SportVU, Second Spectrum, Hawk-Eye) only exists where an arena has installed a multi-camera rig. College, high school, international, and older games have video but no tracking data. This project builds that tracking from a single camera feed, first for NBA broadcasts and next for Western Washington University games filmed from a fixed camera.

## Current status (December 2026)

This is an active research codebase, not a finished tool. Results below come from one 425-frame broadcast clip (2023 West first round, Golden State at Sacramento, Game 7).

| Stage | Status | Notes |
|---|---|---|
| Player detection | Working | YOLO26n fine-tuned on labeled broadcast frames after a 30-iteration hyperparameter search. Final model validation: precision 0.970, recall 0.968, mAP50 0.985, mAP50-95 0.763. The tracking results below still use the best checkpoint from the search; switching to the final model is pending |
| Court calibration | Working (one reference frame) | Click court landmarks once, fit a homography, map each player's foot point to court feet |
| Camera motion | In progress | Per-frame ORB feature warp back to the reference frame, so pans and zooms don't move stationary players on the map |
| Multi-object tracking | **Main open problem** | Best tracker produces 34 unique IDs on a clip with roughly 12 people on screen |
| Player identity | Early | Jersey-number OCR with per-track voting, then merging tracks that share a number |
| Team-color gating | Tried, disabled | Blocking cross-team matches by jersey color over-blocked badly (IDs went from 34 to 1,244), so it is off until reworked |

### Tracker bakeoff

Same detector, same clip, swapping only the tracker (all via [boxmot](https://github.com/mikel-brostrom/boxmot)):

| Tracker | Unique IDs | Mean active tracks | Short tracks (<30 frames) | Fragmentation ratio |
|---|---|---|---|---|
| **BoT-SORT** | **34** | 12.2 | **9** | **2.12** |
| DeepOCSORT | 34 | 11.2 | 9 | 2.43 |
| BoostTrack | 52 | 11.6 | 16 | 3.47 |
| StrongSORT | 60 | 12.5 | 25 | 3.53 |

Fragmentation ratio is unique IDs divided by the most players visible at once; 1.0 means every person kept a single ID for the whole clip. These are proxy metrics; there is no hand-labeled ground truth for this clip yet.

Why IDs switch: the broadcast camera pans and zooms, which throws off motion prediction; teammates wear identical uniforms, so appearance features can't tell them apart; and players leave the frame long enough for their tracks to expire.

### Jersey numbers as identity

![Grid of crops from one track with jersey OCR reads of 41](docs/images/jersey_ocr_track.jpg)

Sampled crops from one track: OCR reads "41" on 13 of 20 crops with 100% agreement. Across the clip, 9 of 27 tracks get a confident jersey number and merging by number takes 34 IDs to 32. A trajectory sanity check (flagging physically impossible frame-to-frame jumps) caught one merge that stitched two different players together, so merges need a spatial check before they can be trusted.

### Court calibration check

![Projected court lines drawn over the calibration frame](docs/images/homography_check.jpg)

Court lines projected back onto the broadcast through the fitted homography. Where the colored lines sit on the painted lines, the court-to-pixel mapping is right.

## How it works

```mermaid
flowchart LR
    A[Broadcast clip] --> B[YOLO player detection]
    B --> C[BoT-SORT tracking<br/>+ OSNet ReID]
    C --> D[Foot point to court feet<br/>via homography]
    D --> E[Camera drift correction]
    E --> F[Fragment merge,<br/>gap fill, smoothing]
    F --> G[Jersey OCR identity]
    G --> H[(Parquet: frame, track,<br/>court x/y)]
    H --> I[Court diagram video]
    K[Click-to-calibrate<br/>reference frame] -.-> D
```

## Repository layout

```
src/
  track_transform.py          main pass: detect, track, project to court, write parquet + annotated video
  annotate_keypoints.py       click court landmarks on a frame, fit and save the homography
  verify_homography.py        draw projected court lines over a frame to check calibration
  correct_camera_drift.py     per-frame camera-motion correction before projecting to the court
  smooth_tracks.py            merge track fragments, drop noise, fill gaps, smooth positions
  identify_tracks.py          jersey OCR voting per track, merge tracks by jersey number
  visualize_court.py          side-by-side broadcast + court diagram video
  tracker_bakeoff.py          run several trackers on the same clips and log metrics
  team_gate.py                jersey-color team clustering and a team-gated tracker (disabled)
  fetch_clips.py              download per-play NBA video clips via nba_api
  sportvu_loader.py           load public 2015-16 SportVU tracking data for validation
  ...                         diagnostics (OCR read rates, ID switches, trajectory sanity checks)
```

## Running it

The scripts currently assume Windows, an NVIDIA GPU, and some paths set at the top of each file. Model weights, footage, and outputs are not in the repo.

```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install ultralytics boxmot opencv-contrib-python-headless easyocr pandas pyarrow scikit-learn mplbasketball nba_api
```

Use `opencv-contrib-python-headless` only; having `opencv-python` installed alongside it breaks EasyOCR.

```powershell
# 1. calibrate the court on a reference frame
python src/annotate_keypoints.py --frame data/frames/frame1_test.png --out models/homography_frame1.npy
python src/verify_homography.py --frame data/frames/frame1_test.png

# 2. detect + track + project (edit the clip/weights paths at the top of the file)
python src/track_transform.py

# 3. correct camera drift, clean up tracks, render the court view
python src/correct_camera_drift.py --clip data/clips/test_clip.mp4 --parquet data/parquet/test_clip_trackingNEW1.parquet --out data/parquet/test_clip_corrected.parquet
python src/smooth_tracks.py --parquet data/parquet/test_clip_corrected.parquet --out data/parquet/test_clip_smoothed.parquet
python src/visualize_court.py --annotated data/clips/test_clip_transformedNEW1.mp4 --parquet data/parquet/test_clip_smoothed.parquet --out data/court_viz/test_clip.mp4
```

## What's next

- Restructure the scripts into an installable Python package with a single CLI, per-venue config files (NBA broadcast vs. a fixed-camera college gym), and tests.
- Keep driving down ID switches: better association during camera motion, stronger identity signals, and offline stitching of track fragments.

## Footage

Images in this README are stills from NBA broadcast footage, shown only to illustrate the current state of the research. The footage belongs to its rights holders and is not distributed in this repository.
