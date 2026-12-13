# NBA Movement Tracking

I'm building a pipeline that takes regular basketball video and turns it into player tracking data: where every player is on the court, in feet, for every frame.

![The tracker running on an NBA broadcast next to a court diagram of where it thinks everyone is](docs/images/tracking_court_view.jpg)
*Left is the tracker running on the broadcast (green boxes are players it places inside the half court, orange are outside it). Right is the same frame plotted on a court diagram. The IDs are already in the high 20s by frame 200, which is the biggest problem I'm working on right now.*

## Why I'm doing this

The NBA has had optical tracking for years (SportVU, then Second Spectrum, now Hawk-Eye), but it only works in arenas that have a whole camera system installed. College, high school, international, and older games just have video. I want to see how close I can get to that kind of data using one camera. I'm starting with NBA broadcasts and then moving to Western Washington University games filmed from a fixed camera.

## Where it's at (December 2026)

This is still very much a research project. Everything below comes from testing on one clip that's 425 frames long, from Game 7 of the 2023 West first round (Warriors at Kings).

| Piece | Status | Notes |
|---|---|---|
| Player detection | Working | I fine tuned YOLO26n on broadcast frames I labeled, after running a 30 round hyperparameter search. The final model gets 0.970 precision, 0.968 recall, 0.985 mAP50 and 0.763 mAP50-95 on validation. The tracking results below still use the best checkpoint from the search since I haven't swapped the final model in yet |
| Court calibration | Working off one frame | I click court landmarks on one frame, fit a homography, and use it to map each player's feet to court coordinates |
| Camera movement | In progress | The broadcast camera pans and zooms constantly, so I match features between each frame and the calibration frame to undo that movement. Without it, players standing still look like they're sliding around the court |
| Tracking | Biggest problem | The best tracker gives 34 different IDs on a clip that only has about 12 people on screen at a time |
| Player identity | Early | Reading jersey numbers with OCR, voting on a number for each track, then combining tracks that land on the same number |
| Team color filter | Tried it, turned it off | The idea was to stop the tracker from matching players across teams based on jersey color. It blocked way too much and the ID count went from 34 to 1,244 |

### Comparing trackers

I kept the detector and the clip the same and only swapped out the tracker (all of them come from [boxmot](https://github.com/mikel-brostrom/boxmot)):

| Tracker | Unique IDs | Avg tracks on screen | Short tracks (under 30 frames) | Fragmentation ratio |
|---|---|---|---|---|
| **BoT-SORT** | **34** | 12.2 | **9** | **2.12** |
| DeepOCSORT | 34 | 11.2 | 9 | 2.43 |
| BoostTrack | 52 | 11.6 | 16 | 3.47 |
| StrongSORT | 60 | 12.5 | 25 | 3.53 |

Fragmentation ratio is the number of unique IDs divided by the most players on screen at once, so 1.0 would mean everyone kept the same ID the whole clip. I don't have ground truth labels for this clip yet, so these are rough comparisons and not official tracking metrics like HOTA or IDF1.

From what I've seen, IDs keep switching for three reasons:

- The camera pans and zooms, which throws off the tracker's motion prediction.
- Teammates wear the same uniform, so the appearance model has a hard time telling them apart.
- Players leave the frame long enough for their track to expire, then come back with a new ID.

### Using jersey numbers for identity

![Crops from one track with the OCR reading 41 on most of them](docs/images/jersey_ocr_track.jpg)

These are crops from one track. OCR read "41" on 13 of the 20 crops and every read agreed. Across the whole clip, 9 of the 27 tracks got a confident number, and merging tracks with the same number only brought the count from 34 down to 32. I also wrote a sanity check that flags jumps a real player couldn't make between two frames, and it caught one merge that glued two different players together. So merging by jersey number needs some kind of location check before I can trust it.

### Checking the court calibration

![Court lines projected back onto the broadcast frame](docs/images/homography_check.jpg)

These are the court lines projected back onto the broadcast using the homography. Wherever the colored lines sit on top of the painted lines, the mapping is right.

## How it works

```mermaid
flowchart LR
    A[Broadcast clip] --> B[Player detection<br/>YOLO]
    B --> C[Tracking<br/>BoT-SORT + OSNet ReID]
    C --> D[Map feet to the court<br/>with the homography]
    D --> E[Undo camera movement]
    E --> F[Merge fragments,<br/>fill gaps, smooth]
    F --> G[Jersey number OCR]
    G --> H[(Parquet file:<br/>frame, track, court x/y)]
    H --> I[Court diagram video]
    K[Click to calibrate<br/>one frame] -.-> D
```

## What's in the repo

```
src/
  track_transform.py          main pass: detects, tracks, projects to the court, saves a parquet file and an annotated video
  annotate_keypoints.py       click court landmarks on a frame and save the homography
  verify_homography.py        draws the projected court lines over a frame so I can check the calibration
  correct_camera_drift.py     undoes camera movement frame by frame before projecting to the court
  smooth_tracks.py            merges track fragments, drops noise, fills gaps, smooths positions
  identify_tracks.py          votes on a jersey number for each track and merges tracks with the same number
  visualize_court.py          puts the broadcast and the court diagram side by side
  tracker_bakeoff.py          runs several trackers on the same clips and logs stats
  team_gate.py                groups players into teams by jersey color, plus the team filtered tracker (turned off)
  fetch_clips.py              downloads NBA play by play video clips with nba_api
  sportvu_loader.py           loads the public 2015-16 SportVU tracking data to compare against
  ...                         diagnostics for OCR read rates, ID switches, and trajectory checks
```

## Running it

Right now the scripts assume Windows, an NVIDIA GPU, and some paths that are set at the top of each file. Model weights, footage, and outputs aren't in the repo.

```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install ultralytics boxmot opencv-contrib-python-headless easyocr pandas pyarrow scikit-learn mplbasketball nba_api
```

Only install `opencv-contrib-python-headless`. If `opencv-python` is installed too, it conflicts with EasyOCR.

```powershell
# 1. calibrate the court on one frame
python src/annotate_keypoints.py --frame data/frames/frame1_test.png --out models/homography_frame1.npy
python src/verify_homography.py --frame data/frames/frame1_test.png

# 2. detect, track, and project (set the clip and weights paths at the top of the file first)
python src/track_transform.py

# 3. undo camera movement, clean up the tracks, and render the court view
python src/correct_camera_drift.py --clip data/clips/test_clip.mp4 --parquet data/parquet/test_clip_trackingNEW1.parquet --out data/parquet/test_clip_corrected.parquet
python src/smooth_tracks.py --parquet data/parquet/test_clip_corrected.parquet --out data/parquet/test_clip_smoothed.parquet
python src/visualize_court.py --annotated data/clips/test_clip_transformedNEW1.mp4 --parquet data/parquet/test_clip_smoothed.parquet --out data/court_viz/test_clip.mp4
```

## What's next

- Clean the scripts up into an installable Python package with one CLI, a config file for each venue (NBA broadcast vs a college gym with a fixed camera), and tests.
- Switch the tracking over to the final detector model. It's still running on a checkpoint from the hyperparameter search.
- Keep chipping away at ID switching: better matching while the camera moves, stronger identity signals, and stitching track fragments back together after the fact.
- Stop tracking the refs as players. Right now they get IDs like everyone else, and in traffic they end up stealing IDs from players.
- Add a location check to the jersey number merging so it can't glue two different players together again.
- Label the ground truth for a few clips so I can score the trackers with real metrics like HOTA and IDF1 instead of rough comparisons.
- Check how accurate my court positions actually are. The public SportVU data from 2015-16 has real player positions, and the NBA's play by play video lets me grab broadcast clips of those same games, so I can measure how many feet off I am.
- Run everything on Western Washington games from a fixed camera, which should be a lot easier than a broadcast that's always panning and zooming.
- Start using the data for actual analysis, like heatmaps of where each player spends their time and how well a team keeps its spacing.

## About the footage

The images here are stills from NBA broadcast footage. I'm only using them to show where the project is at. The footage belongs to its rights holders and isn't included in this repo.
