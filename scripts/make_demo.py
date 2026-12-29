#!/usr/bin/env python3
"""Render the demo at the top of the README: docs/demo.gif, and frames for docs/demo.mp4.

Nothing in it is staged. It scores the test split with the C++ engine and plots those
scores, and the terminal shows what sentinel_stream printed while rendering. The remaining
figures are copied from docs/benchmarks.md and research/dataset_analysis.md. Uses fonts that
come with macOS.

    PYTHONPATH=src $PY scripts/make_demo.py data/processed/cicids2017_improved \\
        models/cicids2017_e1_xgboost.stm --frames /tmp/demo_frames
    swift scripts/frames_to_mp4.swift /tmp/demo_frames docs/demo.mp4 25
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
import tempfile
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import cache, partial
from pathlib import Path

import numpy as np
from PIL import Image, ImageColor, ImageDraw, ImageFont

from sentinelml.data.table import load_tables
from sentinelml.models.dataset import BENIGN

W, H, FPS = 1920, 1080, 25
GIF_SIZE, GIF_EVERY, GIF_COLORS = (1200, 675), 2, 96
MARGIN = 100
SURFACE, CARD, LINE = "#191919", "#242424", "#3a3a3a"
TEXT, MUTED = "#efefef", "#9c9c9c"
NORMAL, ATTACK, ACCENT = "#338ced", "#e76624", "#00a888"  # told apart by colour-blind readers too
DOT_EVERY = 250  # the replay plots one flow in this many; its counters include all
TOOLS = Path("build/release/cpp")


@dataclass(frozen=True)
class Replay:
    """The test split in a shuffled order, as the engine scored it."""

    score: np.ndarray  # log-odds of attack
    is_attack: np.ndarray
    threshold: float
    terminal: list[str]


def run_engine(data: Path, model: Path) -> Replay:
    features = str(data / "test.f32")
    with tempfile.TemporaryDirectory() as scratch:
        out = Path(scratch) / "margins.f32"
        command = [str(TOOLS / "sentinel_score"), str(model), features, "4", str(out)]
        report = subprocess.run(command, capture_output=True, text=True, check=True).stdout
        margin = np.fromfile(out, dtype="<f4")
    if "attack / benign" in report:  # negative / positive label: margins are for benign
        margin = -margin
    threshold = float(re.search(r"log-odds (-?[\d.]+)", report)[1])
    is_attack = load_tables(data)["test"].y != BENIGN
    alerts = int(re.search(r"alerts \(attack\): (\d+)", report)[1])
    if alerts != int((margin > threshold).sum()):
        raise RuntimeError("the scores do not reproduce the engine's own alert count")
    command = [str(TOOLS / "sentinel_stream"), str(model), features, "1024", "4"]
    printed = subprocess.run(command, capture_output=True, text=True, check=True).stdout
    order = np.random.default_rng(0).permutation(len(margin))
    return Replay(margin[order], is_attack[order], threshold, printed.splitlines()[1:])


# --- drawing helpers ---------------------------------------------------------------------


@cache
def font(size: int, weight: str = "regular") -> ImageFont.FreeTypeFont:
    if weight == "mono":
        return ImageFont.truetype("/System/Library/Fonts/Menlo.ttc", size)
    index = {"regular": 0, "bold": 1, "medium": 10}[weight]
    return ImageFont.truetype("/System/Library/Fonts/HelveticaNeue.ttc", size, index=index)


def mix(color: str, share: float, background: str = SURFACE) -> str:
    """``color`` at an opacity of ``share`` over a flat background."""
    share = min(max(share, 0.0), 1.0)
    front, back = (
        np.array([int(c[i : i + 2], 16) for i in (1, 3, 5)]) for c in (color, background)
    )
    red, green, blue = (int(v) for v in np.rint(back + (front - back) * share))
    return f"#{red:02x}{green:02x}{blue:02x}"


def ease(t: float, start: float, length: float = 0.4) -> float:
    """0 before ``start``, 1 after ``start + length``, smooth in between."""
    x = min(max((t - start) / length, 0.0), 1.0)
    return x * x * (3 - 2 * x)


@cache
def dot(radius: int, color: str, background: str = SURFACE) -> tuple[Image.Image, Image.Image]:
    """An anti-aliased dot with a thin ring in the surface colour, and its mask."""
    ring, zoom = 2, 8
    size = 2 * (radius + ring)
    mask = Image.new("L", (size * zoom, size * zoom))
    ImageDraw.Draw(mask).ellipse((0, 0, size * zoom - 1, size * zoom - 1), fill=255)
    core = Image.new("L", mask.size)
    near, far = ring * zoom, (size - ring) * zoom - 1
    ImageDraw.Draw(core).ellipse((near, near, far, far), fill=255)
    small = (size, size)
    image = Image.new("RGB", small, background)
    image.paste(color, mask=core.resize(small, Image.Resampling.LANCZOS))
    return image, mask.resize(small, Image.Resampling.LANCZOS)


class Frame:
    def __init__(self) -> None:
        self.image = Image.new("RGB", (W, H), SURFACE)
        self.draw = ImageDraw.Draw(self.image)

    def text(
        self,
        x,
        y,
        words,
        size,
        color=TEXT,
        weight="regular",
        show=1.0,
        on=SURFACE,
        anchor="ls",
    ):
        if show > 0:
            self.draw.text(
                (x, y), words, font=font(size, weight), fill=mix(color, show, on), anchor=anchor
            )

    def lines(self, x, y, rows, size, step, **style):
        for i, row in enumerate(rows):
            self.text(x, y + i * step, row, size, **style)

    def dot(self, x, y, radius, color, on=SURFACE):
        image, mask = dot(radius, color, on)
        self.image.paste(image, (round(x) - image.width // 2, round(y) - image.height // 2), mask)

    def box(self, x0, y0, x1, y1, color, radius=0, corners=None):
        self.draw.rounded_rectangle((x0, y0, x1, y1), radius, fill=color, corners=corners)

    def heading(self, title, under=None, show=1.0):
        self.text(MARGIN, 150, title, 62, weight="bold", show=show)
        if under:
            self.text(MARGIN, 212, under, 34, MUTED, show=show)

    def legend(self, x, y, show=1.0):
        for name, color in (("Attack", ATTACK), ("Normal", NORMAL)):
            if show > 0.5:
                self.dot(x + 9, y - 11, 9, color)
            self.text(x + 30, y, name, 32, show=show)
            x += 190


# --- scenes: each draws itself at t seconds after it starts --------------------------------


def title(f: Frame, t: float, replay: Replay) -> None:
    f.text(MARGIN, 330, "SentinelML", 170, weight="bold")
    tagline = ("Spots attacks in network traffic,", "in real time, on one ordinary Mac.")
    f.lines(MARGIN, 440, tagline, 62, 80)
    gate, y = 960, 760
    f.draw.line((gate, y - 95, gate, y + 95), fill=ACCENT, width=5)
    f.text(gate, y + 145, "SentinelML", 32, MUTED, anchor="ms")
    f.text(MARGIN, y + 145, "Unknown traffic", 32, MUTED)
    for i in range(-14, 26):  # an illustration, not data
        x = MARGIN + i * 80 + t * 200
        if MARGIN <= x <= W - MARGIN:
            row = y + (-55, 0, 55)[i % 3]
            f.dot(x, row, 15, "#6e6e6e" if x < gate else ATTACK if i % 5 == 0 else NORMAL)
    f.legend(W - MARGIN - 330, y + 145)


def pipeline(f: Frame, t: float, replay: Replay) -> None:
    f.heading("How it works", "From raw recordings to an alert", ease(t, 0, 0.3))
    steps = (
        ("1  Collect", "2.1 M", ("recorded flows, with", "attacks staged in a", "test lab")),
        ("2  Clean", "1.8 M", ("flows left without", "copies or unclear", "labels")),
        ("3  Learn", "5 models", ("compared. XGBoost", "makes the fewest", "mistakes")),
        ("4  Serve", "C++", ("engine written from", "scratch, with the", "same answers")),
        ("5  Alert", "0.14 ms", ("to check 1,024 flows", "and flag the", "attacks")),
    )
    width, gap, top, bottom = 312, 40, 330, 790
    for i, (name, figure, words) in enumerate(steps):
        show = ease(t, 0.3 + i * 0.95)
        if show == 0:
            continue
        x = MARGIN + i * (width + gap)
        card = mix(CARD, show)
        f.box(x, top, x + width, bottom, card, 14)
        f.box(x, top, x + width, top + 8, mix(ACCENT, show), 4)
        f.text(x + 28, top + 78, name, 34, MUTED, "medium", show, card)
        f.text(x + 28, top + 190, figure, 60, weight="bold", show=show, on=card)
        f.lines(x + 28, top + 270, words, 27, 42, color=MUTED, show=show, on=card)
        if i:
            f.text(x - gap / 2, (top + bottom) / 2 + 12, "›", 52, MUTED, show=show, anchor="ms")


REPLAY_SECONDS = 7.0


def replaying(f: Frame, t: float, replay: Replay) -> None:
    total = len(replay.score)
    f.heading(f"Replaying {total:,} recorded flows it never trained on", show=ease(t, 0, 0.3))
    left, right, top, bottom, low, high = 190, 1330, 250, 900, -25.0, 20.0

    def height(score: float) -> float:
        return bottom - (score - low) / (high - low) * (bottom - top)

    for tick in (-20, -10, 0, 10, 20):
        f.draw.line((left, height(tick), right, height(tick)), fill="#2c2c2c", width=2)
        f.text(left - 20, height(tick) + 10, f"{tick}".replace("-", "−"), 28, MUTED, anchor="rs")
    f.text(MARGIN, 215, "Attack score (log-odds)", 30, MUTED)
    f.legend(right - 330, 215)

    seen = int(total * min(max((t - 0.4) / REPLAY_SECONDS, 0.0), 1.0))
    for i in range(0, seen, DOT_EVERY):
        x = left + 12 + (right - left - 24) * i / total
        f.dot(x, height(replay.score[i]), 6, ATTACK if replay.is_attack[i] else NORMAL)
    line = height(replay.threshold)
    for x in range(left, right, 20):
        f.draw.line((x, line, x + 12, line), fill=TEXT, width=3)
    f.text(left, 955, f"One dot is one flow, 1 in {DOT_EVERY} shown", 28, MUTED)
    limit = f"Alert above {replay.threshold:.1f}".replace("-", "−")
    f.text(right, 955, f"Dashed line: {limit.lower()}", 28, MUTED, anchor="rs")

    attack = replay.is_attack[:seen]
    alert = replay.score[:seen] > replay.threshold
    attacks, caught, false = attack.sum(), (attack & alert).sum(), (alert & ~attack).sum()
    benign = seen - attacks
    x = 1420
    for y, name, value, under in (
        (330, "Flows checked", f"{seen:,}", ""),
        (560, "Attacks caught", f"{caught:,}", f"of {attacks:,}"),
        (790, "False alarms", f"{false:,}", f"of {benign:,} normal flows"),
    ):
        f.text(x, y - 80, name, 34, MUTED)
        f.text(x, y, value, 84, weight="bold")
        f.text(x, y + 48, under, 30, MUTED)


def bars(f: Frame, y: float, name: str, rows, unit: str, grow: float) -> None:
    if grow == 0:
        return
    left, right = 1190, 1660
    f.text(left, y, name, 32, weight="medium", show=grow)
    longest = max(value for _, value in rows)
    for i, (label, value) in enumerate(rows):
        top = y + 62 + i * 92
        f.text(left, top, label, 28, MUTED, show=grow)
        end = left + max((right - left) * value / longest * grow, 5)
        color = ACCENT if i == 0 else "#6e6e6e"
        f.box(left, top + 14, end, top + 38, color, 4, (False, True, True, False))
        f.text(end + 16, top + 36, f"{value:g} {unit}", 30, show=grow)


def engine(f: Frame, t: float, replay: Replay) -> None:
    f.heading("Fast and small, without a GPU", show=ease(t, 0, 0.3))
    left, right, top, bottom = MARGIN, 1110, 250, 850
    f.box(left, top, right, bottom, "#101010", 14)
    for i in range(3):
        f.dot(left + 40 + i * 34, top + 36, 9, "#4a4a4a", "#101010")
    command = "./sentinel_stream xgboost.stm test.f32 1024 4"
    typed = command[: int(max(t - 0.4, 0) * 38)]
    f.text(left + 36, top + 125, "$ " + typed, 27, weight="mono", on="#101010")
    row = 0
    for printed in replay.terminal:
        for part in re.split(r"  (?=p90|\(threshold)|   (?=threads)", printed):
            show = ease(t, 1.9 + row * 0.13, 0.1)
            words = re.sub(r"\s+", " ", part)
            indent = "" if printed.startswith(part[:6]) else "    "
            y = top + 185 + row * 44
            f.text(left + 36, y, indent + words, 25, "#c9c9c9", "mono", show, "#101010")
            row += 1
    # docs/benchmarks.md: "XGBoost tree ensemble" (8 threads) and "Memory" (one tick)
    rows = (("SentinelML engine", 10.8), ("XGBoost's own engine", 4.7))
    bars(f, 290, "Flows checked per second, 8 threads", rows, "M", ease(t, 3.1, 0.8))
    rows = (("SentinelML engine", 2.0), ("XGBoost in Python", 97))
    bars(f, 600, "Memory to check 1,024 flows", rows, "MB", ease(t, 3.8, 0.8))


def limits(f: Frame, t: float, replay: Replay) -> None:
    f.heading("Where it falls short", "Tested on purpose and reported openly", ease(t, 0, 0.3))
    # research/dataset_analysis.md: E5, E3 (findings 1 and 2) and E6 (finding 2)
    rows = (
        (
            "1.00 to 0.70",
            "On another network",
            "Detection quality (ROC-AUC) drops this far. 0.50 would be guessing.",
        ),
        (
            "39 to 100 %",
            "Against a new kind of attack",
            "How much unseen brute force it catches changes from training to training.",
        ),
        (
            "4 of 83",
            "The benchmark itself is easy",
            "Four measurements that describe the lab's setup already catch 99.8 %.",
        ),
    )
    for i, (figure, name, words) in enumerate(rows):
        show, y = ease(t, 0.5 + i * 1.3), 300 + i * 205
        if show == 0:
            continue
        card = mix(CARD, show)
        f.box(MARGIN, y, W - MARGIN, y + 175, card, 14)
        f.text(MARGIN + 45, y + 110, figure, 68, weight="bold", show=show, on=card)
        f.text(620, y + 78, name, 40, weight="medium", show=show, on=card)
        f.text(620, y + 130, words, 32, MUTED, show=show, on=card)


def closing(f: Frame, t: float, replay: Replay) -> None:
    f.text(MARGIN, 330, "SentinelML", 120, weight="bold")
    rows = (
        "Finds known attacks almost without a miss.",
        "Checks millions of flows per second without a GPU.",
        "Says plainly where it fails.",
    )
    for i, row in enumerate(rows):
        show = ease(t, 0.2 + i * 0.5)
        if show > 0.5:
            f.dot(MARGIN + 12, 463 + i * 84, 11, ACCENT)
        f.text(MARGIN + 50, 478 + i * 84, row, 46, show=show)
    last = (
        "Every number here can be reproduced from the code.",
        "github.com/anishtsudo/SentinelML",
    )
    f.lines(MARGIN, 800, last, 38, 60, color=MUTED, show=ease(t, 1.7))


Scene = Callable[[Frame, float, Replay], None]
SCENES: tuple[tuple[Scene, float], ...] = (
    (title, 4.0),
    (pipeline, 7.6),
    (replaying, 9.6),
    (engine, 7.6),
    (limits, 7.6),
    (closing, 4.6),
)


def render(replay: Replay, number: int) -> Image.Image:
    time = number / FPS
    f, start = Frame(), 0.0
    for scene, seconds in SCENES:
        if time < start + seconds:
            scene(f, time - start, replay)
            break
        start += seconds
    total, x = sum(s for _, s in SCENES), float(MARGIN)
    start = 0.0
    for _, seconds in SCENES:  # progress, one segment per scene
        width = (W - 2 * MARGIN - 50) * seconds / total
        done = min(max((time - start) / seconds, 0.0), 1.0)
        f.box(x, 1020, x + width, 1026, LINE, 3)
        if done * width > 6:
            f.box(x, 1020, x + done * width, 1026, "#8a8a8a", 3)
        x, start = x + width + 10, start + seconds
    return f.image


def save_frame(replay: Replay, frames: Path, number: int) -> None:
    render(replay, number).save(frames / f"{number:05d}.png", compress_level=1)


def write_gif(frames: Path, count: int, out: Path) -> None:
    """One palette for all frames and no dithering, so that still areas cost nothing."""
    picked = range(0, count, GIF_EVERY)
    samples = [frames / f"{i:05d}.png" for i in range(0, count, count // 24)]
    sheet = Image.new("RGB", (GIF_SIZE[0], GIF_SIZE[1] * len(samples)))
    for i, path in enumerate(samples):
        small = Image.open(path).resize(GIF_SIZE, Image.Resampling.LANCZOS)
        sheet.paste(small, (0, i * GIF_SIZE[1]))
    exact = (SURFACE, CARD, LINE, TEXT, MUTED, NORMAL, ATTACK, ACCENT)  # keep these unchanged
    common = sheet.quantize(GIF_COLORS - len(exact), method=Image.Quantize.MEDIANCUT).getpalette()
    palette = Image.new("P", (1, 1))
    palette.putpalette([v for color in exact for v in ImageColor.getrgb(color)] + common)

    def shrink(number: int) -> Image.Image:
        image = Image.open(frames / f"{number:05d}.png").resize(GIF_SIZE, Image.Resampling.LANCZOS)
        return image.quantize(palette=palette, dither=Image.Dither.NONE)

    first, *rest = picked
    shrink(first).save(
        out,
        save_all=True,
        append_images=(shrink(i) for i in rest),
        duration=1000 * GIF_EVERY // FPS,
        loop=0,
        optimize=False,
        disposal=1,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("out_dir", type=Path, help="materialised data")
    parser.add_argument("model", type=Path, help="XGBoost .stm")
    parser.add_argument("--frames", type=Path, required=True, help="folder for the PNG frames")
    parser.add_argument("--gif", type=Path, default=Path("docs/demo.gif"))
    parser.add_argument("--only", type=float, nargs="*", help="just these seconds, no GIF")
    parser.add_argument("--jobs", type=int, default=6)
    args = parser.parse_args(argv)

    replay = run_engine(args.out_dir, args.model)
    alert = replay.score > replay.threshold
    print("\n".join(replay.terminal))
    print(
        f"caught {(alert & replay.is_attack).sum():,} of {replay.is_attack.sum():,}, "
        f"false alarms {(alert & ~replay.is_attack).sum():,}"
    )
    args.frames.mkdir(parents=True, exist_ok=True)
    count = round(sum(s for _, s in SCENES) * FPS)
    numbers = range(count) if args.only is None else [round(s * FPS) for s in args.only]
    with ProcessPoolExecutor(args.jobs) as pool:
        list(pool.map(partial(save_frame, replay, args.frames), numbers, chunksize=8))
    if args.only is None:
        write_gif(args.frames, count, args.gif)
        print(f"{args.gif}: {args.gif.stat().st_size / 1e6:.1f} MB, {count / FPS:.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
