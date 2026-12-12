"""Index the archived simulator images and sample the demonstration videos for inspection."""

import json
from pathlib import Path

import av
import numpy as np
from PIL import Image
from matplotlib import pyplot as plt

from .audit import ROOT, EVIDENCE, write_csv


def videos(out):
    for name in ("cup-stacking-replay", "video"):
        file = Path("..") / (name + ".mp4")
        if not file.exists():
            continue
        fig, axes = plt.subplots(3, 2, figsize=(10, 5 if name.startswith("cup") else 8))
        with av.open(str(file)) as stream:
            v = stream.streams.video[0]
            duration = float(v.duration * v.time_base)
            for ax, t in zip(
                axes.flat, np.linspace(0.02, 0.96, 6) * duration, strict=True
            ):
                stream.seek(int(t / v.time_base), stream=v)
                shot = next(f for f in stream.decode(v) if f.time >= t)
                ax.imshow(shot.to_rgb().to_ndarray())
                ax.set_title(f"{shot.time:.2f} s", fontsize=8)
                ax.axis("off")
        fig.tight_layout(pad=0.2)
        fig.savefig(out / (name + ".png"), dpi=100)
        plt.close(fig)


def archive(out):
    rows = []
    for path in sorted(EVIDENCE.glob("*/rollout.jsonl")):
        _, *trials = map(json.loads, path.read_text().splitlines())
        folder = path.parent / "snapshots"
        failures = [r for r in trials if r["status"] == "failed"]
        if not failures:
            continue
        if folder.exists():
            fig, axes = plt.subplots(
                len(failures), 4, figsize=(7, 1.05 * len(failures)), squeeze=False
            )
        for i, trial in enumerate(failures):
            n = trial["episode"]
            row = dict(
                run=path.parent.name,
                trial=n,
                frames=int(folder.exists()),
                classification="other or indeterminate",
            )
            rows.append(row)
            if not folder.exists():
                continue
            for j, (frame, cam) in enumerate(
                [
                    ("step-0360", "front"),
                    ("step-0360", "wrist"),
                    ("step-0480", "front"),
                    ("last-observed", "wrist"),
                ]
            ):
                img = np.array(Image.open(folder / f"trial-{n:03}-{frame}-{cam}.png"))
                if cam == "front":
                    img = img[120:370, 110:530]
                ax = axes[i, j]
                ax.imshow(img)
                ax.set(xticks=[], yticks=[])
                if j == 0:
                    ax.set_ylabel(str(n), rotation=0, labelpad=9, fontsize=8)
                if i == 0:
                    ax.set_title(cam + " " + frame, fontsize=7)
        if folder.exists():
            fig.subplots_adjust(
                left=0.04,
                right=0.995,
                top=1 - 0.2 / len(failures),
                bottom=0.005,
                hspace=0.03,
                wspace=0.01,
            )
            fig.savefig(out / (path.parent.name + ".jpg"), dpi=110)
            plt.close(fig)
    write_csv(out / "missing_telemetry.csv", rows)


if __name__ == "__main__":
    directory = ROOT / "contact"
    directory.mkdir()
    videos(directory)
    archive(directory)
