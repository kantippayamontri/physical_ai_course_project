"""Check that frozen scenes actually rendered the two cups and that old files are intact."""

import json
from pathlib import Path

import numpy as np
import torch

from scripts.cup_trajectory import wrist_features
from .audit import ROOT, digest, write_csv
from .freeze import locked


def check_images(directory, group="primary", names=None):
    rows = []
    for name in names or (
        "baseline",
        "baseline-50",
        "broader",
        "broader-50",
        "mean",
        "joint",
        "centroid",
    ):
        root = ROOT / group / name
        for start in range(0, 100, 20):
            path = root / f"initial-{start}.npz"
            with np.load(path) as initial, np.load(root / f"opening-{start}.npz") as op:
                errors = json.loads(path.with_suffix(".json").read_text())
                for i, scene in enumerate(locked()[start : start + 20]):
                    im = op["wrist"][i]
                    q7 = op["q"][i, 6]
                    features = wrist_features(
                        torch.from_numpy(im).permute(2, 0, 1).float() / 255, q7
                    )
                    rows.append(
                        dict(
                            scenario=scene["id"],
                            model=name,
                            initial_error_front=errors.get("front", [0] * 20)[i],
                            initial_error_wrist=errors.get("wrist", [0] * 20)[i],
                            bu=features[0],
                            bv=features[1],
                            pu=features[2],
                            pv=features[3],
                            q7=features[4],
                            measured_x=initial["blue_cup"][i, 0],
                            measured_y=initial["blue_cup"][i, 1],
                            pink_x=initial["pink_cup"][i, 0],
                            pink_y=initial["pink_cup"][i, 1],
                        )
                    )
    assert len(rows) == 100 * len(set(r["model"] for r in rows))
    write_csv(directory / "sensor_checks.csv", rows)
    import pandas as pd

    for model, g in pd.DataFrame(rows).groupby("model"):
        print(
            model,
            len(g.dropna()),
            "q7 range",
            np.ptp(g.q7),
            "absolute correlations",
            [
                round(abs(g[c].corr(g[p])), 3)
                for c, p in zip(
                    ("bu", "bv", "pu", "pv"),
                    ("measured_x", "measured_y", "pink_x", "pink_y"),
                    strict=True,
                )
            ],
        )


def check_old():
    files = json.loads((ROOT / "audit" / "sha256.json").read_text())
    for name, old in files.items():
        assert digest(Path(name)) == old, name
    print("Rechecked", len(files), "historical file hashes")


def check_launcher(tag, original):
    """Cross-check a full corrected shared-launcher run, independent of the matched harness."""
    import pandas as pd
    from PIL import Image

    from .audit import EVIDENCE
    from .freeze import SHA

    root = ROOT / tag
    head, *rows = map(json.loads, (root / "rollout.jsonl").read_text().splitlines())
    old_head, *old = map(
        json.loads, (EVIDENCE / original / "rollout.jsonl").read_text().splitlines()
    )
    assert head["eval_sha256"] == old_head["eval_sha256"] == SHA
    assert len(rows) == len(old) == 24
    for key in ("seed", "num_envs", "episode_length_s", "task"):
        assert head[key] == old_head[key]
    assert digest(Path(head["checkpoint"]) / "model.safetensors") == digest(
        Path(old_head["checkpoint"]) / "model.safetensors"
    )
    assert [r["factors"] for r in rows[:3]] == [r["factors"] for r in old[:3]]
    results = []
    for i, r in enumerate(rows):
        assert r["episode"] == i and r["status"] in {"succeeded", "failed"}
        im = np.array(
            Image.open(root / "snapshots" / f"trial-{i:03d}-step-0000-wrist.png")
        )
        x = wrist_features(torch.from_numpy(im).permute(2, 0, 1).float() / 255, 0.0)
        cups = r["factors"]["object_position"]
        matches = [
            v["episode"]
            for v in old
            if v["factors"] == r["factors"] and v["instruction"] == r["instruction"]
        ]
        results.append(
            dict(
                episode=i,
                success=int(r["status"] == "succeeded"),
                archive_match=matches[0] if matches else "",
                bx=cups["blue_cup"][0],
                by=cups["blue_cup"][1],
                px=cups["pink_cup"][0],
                py=cups["pink_cup"][1],
                bu=x[0],
                bv=x[1],
                pu=x[2],
                pv=x[3],
            )
        )
    n = sum(row["success"] for row in results)
    last = [
        s
        for s in (root / "run.log").read_text().splitlines()
        if "Final success rate:" in s
    ]
    assert len(last) == 1 and f"[{n}/{len(rows)}]" in last[0]
    write_csv(root / "first_frames.csv", results)
    df = pd.DataFrame(results)
    print(
        "Successes",
        df.success.sum(),
        "shared",
        sum(df.archive_match != ""),
        "visible",
        len(df.dropna()),
    )
    print(
        "Position vs pixel correlations",
        [
            df[k].corr(df[p])
            for k, p in zip(
                ("bx", "by", "px", "py"), ("bu", "bv", "pu", "pv"), strict=True
            )
        ],
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    check_images(ROOT / "diagnostics")
    check_old()
