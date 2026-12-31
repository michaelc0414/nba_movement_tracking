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

Dead ball frames like timeout huddles, where it's unclear who counts as on the
court, get `s` for skip. Skipped frames stay out of training. Don't just delete
all the boxes on those, because that teaches the model the players aren't there.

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

Instead of random frames, pick the ones the models get wrong. This scans every
downloaded game with both models and keeps the frames with unsure boxes, two
boxes on one player, bench or fans counted on the floor, and court landmarks
that are missing or don't fit. A few random frames go in too. Games in a gym
with no court labels yet get more frames:

```
python scripts/pick_hard_frames.py
```

`data/labeling/hard_frames.csv` says why each frame was picked. Then prelabel
the new frames with the newest models and fix them like before:

```
python scripts/prelabel_players.py
python scripts/prelabel_court.py
python scripts/label_players.py
python scripts/label_court.py
```

Both labelers jump to the first frame you haven't finished. Each round the
starting boxes and points are closer to right, so reviewing goes faster.

## 8. Make a clip with court positions

Once both models are trained, this runs them together on a stretch of film:

```
python scripts/game_clip.py --video "<path to Segment 3.mp4>" --start 60 --seconds 60
```

It writes a video to `data/game_clips/` with boxes colored by team and a court
diagram next to the film. It also writes two parquets to `data/positions/`:
the raw boxes, and `<name>_players.parquet` with each player's smoothed spot on
the floor in feet, speed and team for every frame. That second one is the one
to analyze. Teams come from a small network that tells
white jerseys, other jerseys and refs apart (`scripts/team_model.py`), and Western is assumed to be in
light at home and dark on the road. Add `--western light` or `--western dark`
if that's wrong. Add `--reuse` to redraw from saved data without running the
models again.

To redo teams and smoothing on saved data:

```
python scripts/player_tracks.py data/positions/<name>.parquet --western dark
```

## 9. Mark the ball

```
python scripts/label_ball.py
```

Drag one box around the ball and it saves and jumps to the next frame. Press
`x` if you can't see the ball. Those answers matter too, because they teach the
model not to call every round thing a ball. It only shows frames whose players
you already reviewed, and it mixes the games, so stopping partway is fine.

## 10. Score the tracking

Run `game_clip.py` on a stretch first, then tag who's who in 25 seconds of it:

```
python scripts/label_ids.py g3708160_s03_t60-120 --video "<path to Segment 3.mp4>"
python scripts/label_ids.py g3708160_s03_t60-120 --score
```

The score says how many players were found, how often the team was right, how
many times someone's number switched, and IDF1. IDF1 is 1 when every player
keeps one number the whole way.

## 11. Follow the ball

Make a clip with `game_clip.py` first (section 8), then:

```
python scripts/ball_track.py g3708160_s03_t60-120 --video "<path to Segment 3.mp4>"
```

This finds the ball, picks the path that makes sense across the whole clip, and
works out who has it. It writes `<name>_ball.parquet` (one row per frame) and
`<name>_events.csv` (possessions, passes, turnovers and shots) to
`data/positions`. Run `game_clip.py` again with `--reuse` to see the ball in the
video: a red circle on the film and a red ring around the handler on the court.

If you rerun `game_clip.py` without `--reuse`, player numbers can change, so run
`ball_track.py` again too.

It keeps track of which team had the ball, so a defender standing next to the
handler doesn't count as a steal. If the other team seems to have it for under
three seconds and then it's back, that gets skipped too. That means a real quick
steal and steal back will get missed. A change of team right after a shot is
listed as `after a shot`, not a turnover.

It doesn't know makes from misses, and a ball knocked out of bounds isn't its own
event yet.

## 12. Line the play by play up with the film

```
python scripts/clock_model.py
python scripts/play_by_play.py "<box score pdf>" --game 3708160
python scripts/read_clock.py "<game folder>" --game 3708160 --learn 2
python scripts/match_events.py --game 3708160
```

The first line only needs to run once. It teaches a small network to read the
clock above the basket using panels it draws itself. `play_by_play.py` turns the
PDF into a table and checks its totals against the box score. `read_clock.py`
reads the game clock and shot clock for the whole game, and `--learn 2` lets it
practice on that gym's clock first. `match_events.py` puts every event at its
moment in the film.

The scorer types things in live, so an event can land a few seconds after the
play. I've only tried this at Carver so far.

## 13. Snap events to the exact moment

```
python scripts/track_game.py "<game folder>" --game 3708160
python scripts/snap_events.py --game 3708160 --check
python scripts/snap_events.py --game 3708160
```

`track_game.py` tracks the players and ball around every shot, steal and
turnover. It took about 35 minutes for one game on my laptop, and it picks up
where it left off if you stop it. `snap_events.py` lines the scorer's list up
with what the trackers saw, so each shot gets its real release time and spot on
the floor. With `--check` it only matches on time, then tells you how often the
team and distance agree, which is a fair way to see if it's working.

The `how` column says how each event was matched. `clock only` means nothing
matched and you only have the time off the clock.

## 14. Put names on the players

```
python scripts/number_model.py
python scripts/lineups.py "<box score pdf>" --game 3708160
python scripts/name_players.py "<game folder>" --game 3708160
python scripts/snap_events.py --game 3708160 --names
```

The first line only needs to run once. It teaches a small network to read jersey
numbers off jerseys it draws. `lineups.py` works out which five were on the floor
at every moment from the starters and subs, and checks everyone's minutes against
the box score.

`name_players.py` teaches the number reader what this game's jerseys look like,
which takes about 6 minutes the first time. Then it learns what each player looks
like so it can still name them when the number is hidden. It never sees the names
in the play by play, so how often they agree is a fair test. The last line uses
the names to fix rebounds, assists and steals that got put on the wrong player.

## 15. Split the game into possessions

```
python scripts/possessions.py --game 3708160
```

This makes one row per possession: who had it, how it started and ended, the
points, how long it took, both fives and where it is in the film. It also saves
where the named players were during each one, turned so the offense always goes
the same way.

It prints a few checks. The points should match the final score, the number of
possessions should be close to the box score formula, and the ball tracker should
have the right team holding the ball most of the time. The scorer can type a
steal in a few seconds late, so the start of a possession can be off by that much.

## 16. Run whole games from one command

```
python scripts/run_games.py --match Evergreen
```

`--match` is any part of the Video Express folder name, or the game id. It finds the box score PDF in
your Downloads by date and team names, then runs every step above and shows how far along each one is.
You can stop it with Ctrl+C and run it again, finished clips are kept. A game takes a bit over an hour.

Before tracking anything it checks the film. If the court lines don't fit, it skips the film and makes the
file from the play by play only. `--no-film` does that on purpose.

Each game ends up as one file in `data/export` with the checks it passed, what the columns mean, and the
players, possessions and events tables. If the tracking misses one of the checks, like the tracker's shooter
not matching the scorer's shooter often enough, the film columns are left out and the file says why. The play
by play is still in there.

Most shots won't have a location. Blank means the film didn't show it clearly enough, so use the locations
for examples and tendencies and not for shooting percentages by zone.

## 17. When the game clock can't be read

Some film has no clock on it, or one that's too small or blurry to read. If less than 80% of it can be read,
`run_games.py` works the clock out with `guess_clock.py` and keeps going.

It uses the play by play and looks at which end of the floor the camera is on, how much the picture is moving,
and where the fouls, timeouts and free throws are. Any bits of the clock that could be read help too. Once the
game is tracked it goes again using the shots it saw.

You can see how close it gets on a game where the clock was read:

```
python scripts/guess_clock.py "<game folder>" --game 3708160 --check
```

On the two games I tested it was usually about a second off, and within 5 seconds more than 90% of the time.
It did worse on a TV broadcast with a lot of cuts, about 3.5 seconds off.

It can also be wrong and not know it. So for these games the export checks each video file by itself, and only
keeps the ones where the tracked shooters match the scorer. The rest are left blank. The `film_off_s` column is
how far off it thinks it could be.
