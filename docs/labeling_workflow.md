# Labeling Western game film

How I turn Synergy game downloads into training data for the two models the
college pipeline needs: a player detector that ignores benches and fans, and a
court keypoint model that calibrates every frame while the camera pans.

Everything here writes to `data/labeling/`, which git ignores. Synergy video is
licensed, so frames from it never go in the repo or anywhere public (that
includes free Roboflow projects, which are public).

Run everything from the repo root with the venv active.

## 1. Download games

Download full games with Synergy Video Express. Each game lands in
`Documents\VideoExpress\Download\<date> - <Away> at <Home> (<id>)\` as a set of
`Segment N.mp4` files. Mix of gyms matters more than number of games.

## 2. Sample frames

```
python scripts/sample_frames.py
```

Pulls 75 frames per game spread across every segment and lists them in
`data/labeling/frames.csv`. Rerunning is safe: frames already on disk are
skipped, and a new game never changes the frames picked for old ones. Use
`--games Carver` (any part of the folder name) to sample only new downloads.

## 3. Prelabel players

```
python scripts/prelabel_players.py
```

Runs the current detector so every frame opens with boxes already drawn.
Frames you've reviewed are never overwritten.

## 4. Fix the player boxes

```
python scripts/label_players.py
```

Rules: box everyone playing on the court as `player`, the officials as
`referee`, and nothing else (bench, coaches, cheerleaders, fans, camera crew).
Right click deletes a box, dragging empty space draws one, `2` switches to
referee, `n` saves and moves on. Full key list is at the top of the script.

## 5. Click court landmarks

```
python scripts/prelabel_court.py
python scripts/label_court.py
```

The first command has the current court model place the points, so most frames
only need a few fixes. It skips any frame I've already worked on. Skip it if
there's no court model yet.

The diagram on the right shows the 28 landmarks; the red one is next. Left,
right, near and far are as the camera sees it. After 4 clicks the whole court
gets drawn in cyan on the frame. When it lines up, press `f` to accept the rest
and drag any stragglers. Press `x` on replays, close ups and timeouts.

Good first clicks are spread out: a baseline corner, two lane corners, and a
point on the half court line.

The camera stays in one spot and only pans, tilts and zooms. Once a game has 8
finished frames the tool works out where that spot is and uses it, so the court
stays accurate even when half court isn't in view. To check finished labels for
stray points or swapped left and right names:

```
python scripts/court_camera.py
```

## 6. Build datasets and train

```
python scripts/build_datasets.py
python scripts/train.py players
python scripts/train.py court
```

Splits train and val by whole segments so near duplicate frames don't leak
across, and holds out about a fifth of every game so each gym gets tested.
Don't rebuild the datasets while a model is training, since it's reading those files. `--val-game <id>` holds out an entire game to see how a model does in a
gym it has never seen. If training runs out of GPU memory, add `--batch 2`.

To score the court model in feet, or draw it over game video:

```
python scripts/court_check.py --eval
python scripts/court_check.py --video "<path to Segment 3.mp4>" --start 60 --seconds 45
```

Add `--weights <path to best.pt>` to check a newer model.

The video fits are smoothed over time, so the court stays steady and short
dropouts get filled in from nearby frames. Add `--free` to see it without that.

To save the court fit for every frame of a segment, for player tracking to use:

```
python scripts/court_track.py --video "<path to Segment 3.mp4>"
```

That writes a parquet to `data/calibration/`.

## 7. Next round

Point the prelabel step at the new detector and repeat with new games. Each
round the boxes start closer to right and reviewing goes faster:

```
python scripts/prelabel_players.py --weights runs/detect/wwu/players/weights/best.pt
```

## 8. Make a clip with court positions

Once both models are trained, this runs them together on a stretch of film:

```
python scripts/game_clip.py --video "<path to Segment 3.mp4>" --start 60 --seconds 60
```

It writes a video to `data/game_clips/` with boxes, tracker IDs and a court
diagram next to the film, and a parquet to `data/positions/` with every
person's spot on the floor in feet for every frame.
