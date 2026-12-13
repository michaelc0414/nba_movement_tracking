"""Test the Roboflow pretrained basketball-court-keypoints model on our clip.

Extracts N evenly-spaced frames from a video, sends each to Roboflow's
inference API, and saves annotated overlays so you can visually verify
whether the model detects the right court features on your broadcast
footage.

If the overlays look right (keypoints land on paint corners, arc marks,
etc.), you can skip training entirely and use the pretrained model
directly. If they're mostly right but jittery, fine-tune with additional
examples. If they're wildly wrong, we need to reconsider.

Usage:
    python src/test_roboflow_keypoints.py \\
        --clip data/clips/test_clip.mp4 \\
        --api-key YOUR_ROBOFLOW_KEY
"""
from __future__ import annotations

import argparse
import base64
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import requests


# The dataset the user identified on Roboflow Universe.
# URL: universe.roboflow.com/teeem/basketball-court-keypoints-l4d5o
# The API path uses "<project-id>/<version>". The public page shows
# version 3 as the trained model.
DEFAULT_MODEL_ID = "basketball-court-keypoints-l4d5o/3"
API_URL = "https://detect.roboflow.com"

# Confidence threshold for "trusted" keypoint (used only for logging).
CONF_HIGH = 0.5


def infer_keypoints(
    image_bgr: np.ndarray, api_key: str, model_id: str,
) -> dict:
    """Send one image to Roboflow, return the parsed JSON response."""
    ok, buf = cv2.imencode(".jpg", image_bgr, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        raise RuntimeError("failed to JPEG-encode frame for upload")
    b64 = base64.b64encode(buf.tobytes()).decode("utf-8")
    resp = requests.post(
        f"{API_URL}/{model_id}",
        params={"api_key": api_key},
        data=b64,
        headers={"Content-Type": "application/x-www-form-urlencoded"},
        timeout=45,
    )
    resp.raise_for_status()
    return resp.json()


def draw_keypoints(img_bgr: np.ndarray, response: dict) -> np.ndarray:
    """Overlay detected keypoints on the frame. Color codes each
    keypoint's confidence (green = high, red = low)."""
    img = img_bgr.copy()
    for pred in response.get("predictions", []):
        for i, kp in enumerate(pred.get("keypoints", [])):
            x = int(kp.get("x", 0))
            y = int(kp.get("y", 0))
            conf = float(kp.get("confidence", 0.0))
            name = str(kp.get("class", kp.get("class_id", i)))
            # BGR: green channel scales with confidence
            color = (0, int(255 * conf), int(255 * (1 - conf)))
            cv2.circle(img, (x, y), 8, color, -1)
            cv2.circle(img, (x, y), 8, (0, 0, 0), 1)
            cv2.putText(
                img, f"{name} {conf:.2f}",
                (x + 10, y - 6),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1,
                cv2.LINE_AA,
            )
    return img


def summarize(response: dict) -> None:
    """Print the keypoint layout to the terminal — useful for
    understanding the schema (which class_id corresponds to which
    court feature) before writing integration code."""
    preds = response.get("predictions", [])
    if not preds:
        print("  no predictions returned")
        return
    for pred in preds:
        kps = pred.get("keypoints", [])
        n_high = sum(
            1 for kp in kps if float(kp.get("confidence", 0)) >= CONF_HIGH
        )
        print(f"  detection: class={pred.get('class', '?')}, "
              f"{len(kps)} keypoints, {n_high} with conf ≥ {CONF_HIGH}")
        for i, kp in enumerate(kps):
            name = kp.get("class", kp.get("class_id", i))
            conf = float(kp.get("confidence", 0))
            print(f"    kp[{i}] name={name!r:<15} "
                  f"conf={conf:.2f} "
                  f"({int(kp.get('x', 0))}, {int(kp.get('y', 0))})")


def parse_args(argv):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--clip", required=True)
    p.add_argument("--api-key", required=True,
                   help="Roboflow private API key (from Settings > API Keys)")
    p.add_argument("--model-id", default=DEFAULT_MODEL_ID,
                   help=f"Roboflow model id (default {DEFAULT_MODEL_ID})")
    p.add_argument("--n-samples", type=int, default=5,
                   help="How many frames to sample (evenly spaced)")
    p.add_argument("--out-dir", default="data/roboflow_test")
    return p.parse_args(argv)


def main(argv):
    args = parse_args(argv)
    clip_path = Path(args.clip)
    if not clip_path.exists():
        print(f"not found: {clip_path}", file=sys.stderr)
        return 2

    cap = cv2.VideoCapture(str(clip_path))
    if not cap.isOpened():
        print(f"could not open clip: {clip_path}", file=sys.stderr)
        return 2
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()

    frame_indices = np.linspace(0, total - 1, args.n_samples).astype(int)
    print(f"[rf] sampling {len(frame_indices)} frames from {total} total: "
          f"{list(frame_indices)}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(clip_path))
    for f in frame_indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(f))
        ret, frame = cap.read()
        if not ret:
            print(f"[rf] could not read frame {f}", file=sys.stderr)
            continue

        print(f"[rf] frame {f}: sending to Roboflow...")
        try:
            resp = infer_keypoints(frame, args.api_key, args.model_id)
        except requests.HTTPError as e:
            print(f"  HTTP error: {e}  response: {e.response.text[:200]}")
            continue
        except Exception as e:  # noqa: BLE001
            print(f"  error: {e}")
            continue

        summarize(resp)

        overlay = draw_keypoints(frame, resp)
        img_path = out_dir / f"frame_{int(f):04d}.png"
        json_path = out_dir / f"frame_{int(f):04d}.json"
        cv2.imwrite(str(img_path), overlay)
        json_path.write_text(json.dumps(resp, indent=2))
        print(f"  wrote {img_path.name} + {json_path.name}")
    cap.release()

    print(f"\n[rf] done. Open the .png files in {out_dir} to visually")
    print(f"[rf] verify the keypoint quality on your broadcast footage.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
