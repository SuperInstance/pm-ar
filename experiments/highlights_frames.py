"""Highlight: game-rendered replay frames for the captioned moments.

Renders each moment's replay with the game's own Movie Maker capture
(the capture step of neon-brass/scripts/make_video.sh, replicated
verbatim because that script's encode step needs libx264, which the
Thor's ffmpeg 8.0.1 does not carry). Each clip is 8 s at speed 1 from
start_tick (160 ticks at 20 ticks/s); the published frame is the
4 s frame, i.e. start_tick + 80. Frame extraction and MP4 encoding
(libx264, crf 20) run wherever a full ffmpeg is available:

  ffmpeg -ss 4 -i <key>-capture.avi -frames:v 1 moment-<key>.png
  ffmpeg -i <key>-capture.avi -vf scale=1600:900,format=yuv420p \
      -c:v libx264 -crf 20 -r 30 -an moment-<key>.mp4

Run on the Thor: python3 experiments/highlights_frames.py
Outputs: ~/pmar-highlights-frames/<key>-capture.avi
"""
from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

HOME = Path.home()
BASE = HOME / "neon-brass-thor/system/results/batches"
OUT = HOME / "pmar-highlights-frames"
GODOT = str(HOME / "neon-brass-thor/tools/godot")
GAME = str(HOME / "neon-brass-thor/neon-brass/game")

# key, batch, match_id, clip start tick (frame tick = start + 80)
MOMENTS = [
    ("qwen-bracket-rusher-win", "pmar-bracket-qwen-e2",
     "pmar-qwen-adaptive_vs_qwen35-rusher__hs__s2", 11160),
    ("qwen-bracket-turtle-win", "pmar-bracket-qwen-e2",
     "pmar-qwen-adaptive_vs_llama32-turtle__hs__s2", 10710),
    ("qwen-e2-gemma-draw", "pmar-ab-20261219",
     "pmar-adaptive_vs_gemma-sft-balanced__hs__s3", 11420),
    ("llama-e2-capacity-failure", "pmar-ab-llama-20261220",
     "pmar-adaptive_vs_scripted-hard__sh__s1", 5370),
]


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    only = sys.argv[1] if len(sys.argv) > 1 else None
    env = dict(os.environ)
    env["DISPLAY"] = ":82"
    xvfb = subprocess.Popen(["Xvfb", ":82", "-screen", "0", "1600x900x24"],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(2)
    try:
        for key, batch, mid, start in MOMENTS:
            if only and key != only:
                continue
            replay = BASE / batch / "replays" / (mid + ".replay.json")
            avi = OUT / (key + "-capture.avi")
            maxf = int(30 * (8 + 8))
            cmd = [GODOT, "--path", GAME, "--write-movie", str(avi),
                   "--fixed-fps", "30", "--quit-after", str(maxf), "--",
                   "--replay=" + str(replay), "--movie",
                   "--movie-cam=overview", "--movie-speed=1",
                   "--movie-duration=8", "--movie-start=" + str(start),
                   "--intro=0", "--outro=0", "--movie-hud=cinematic"]
            r = subprocess.run(cmd, capture_output=True, text=True,
                               timeout=1200, env=env)
            done = [ln for ln in (r.stdout + r.stderr).splitlines()
                    if "movie_done" in ln]
            print(key, "rc", r.returncode, done,
                  avi.stat().st_size if avi.exists() else 0)
    finally:
        xvfb.terminate()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
