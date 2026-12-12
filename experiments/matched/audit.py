"""Rebuild the report's numeric evidence from immutable local files."""

import csv
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np

from .freeze import SHA, locked

ROOT = Path("outputs/matched-v1")
EVIDENCE = Path("outputs/evidence")
ORIGINAL = ["baseline", "baseline-50", "broader", "broader-50"]
COLUMNS = [
    "action",
    "observation.state",
    "object_position.blue_cup",
    "object_position.pink_cup",
    "lighting.rect_light",
]


def write_csv(path, rows):
    with path.open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def grid(points):
    xy = np.array(points, dtype=float).reshape(-1, 2, 2)
    low = np.array([[8.80, 6.38], [9.0, 6.38]])
    cell = (xy >= low + 0.1).astype(int) @ [1, 2]
    cell[((xy < low) | (xy > low + 0.2)).any(-1)] = -1
    return cell


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audit(output="audit"):
    import pyarrow.parquet as pq

    root = ROOT / output
    root.mkdir()
    data, coverage, hist, losses, hashes = [], {}, [], [], {}
    ledger = EVIDENCE / "teleop-50"
    sources = list(csv.DictReader((ledger / "sources.csv").open()))
    attempts = Counter(
        (r["dataset"], r["status"])
        for r in csv.DictReader((ledger / "attempts.csv").open())
    )
    print("additional keyboard trials", attempts)
    counts = {}
    for label in ("baseline", "broader-first", "broader-continuation"):
        text = Path(f"outputs/logs/collect-{label}.log").read_text()
        results = re.findall(r"\[Data Usage\](\d+)/(\d+) (success|fail)\.", text)
        assert [int(i) for i, _, _ in results] == list(range(1, len(results) + 1))
        counts[label] = (len(results), sum(item[2] == "success" for item in results))
    print("completed and saved", counts)
    for label in ORIGINAL:
        dataset = Path("datasets/m1461023/cup-" + label)
        tab = pq.read_table(dataset / "data").to_pandas().sort_values("index")
        info = json.loads((dataset / "meta/info.json").read_text())
        assert info["fps"] == 60 and len(tab) == info["total_frames"]
        for f in sorted(dataset.rglob("*")):
            if f.is_file() and f.suffix in (".json", ".parquet", ".mp4"):
                hashes[str(f)] = digest(f)
        records = []
        for i, group in tab.groupby("episode_index"):
            a, q, b, p, light = (np.stack(group[k]) for k in COLUMNS)
            assert np.array_equal(group.frame_index, np.arange(len(a)))
            assert set(a[:, 7]) == {-1.0, 1.0}
            off = b - p
            hits = (
                (np.abs(off[:, :2]) <= 0.02).all(1)
                & (off[:, 2] >= 0.08)
                & (off[:, 2] <= 0.10)
            )
            d = hashlib.sha256(
                b"".join(v.astype("<f4").tobytes() for v in (a, b, p))
            ).hexdigest()
            if label.endswith("50"):
                src = next(
                    s
                    for s in sources
                    if s["dataset"] == dataset.name and int(s["episode"]) == i
                )
                assert d == src["digest"]
            if not label.endswith("50") and i < 5:
                np.savez(
                    root / f"{label}-{i}.npz",
                    action=a,
                    state=q,
                    blue=b,
                    pink=p,
                    light=light,
                )
            records.append(
                dict(
                    dataset=label,
                    episode=i,
                    frames=len(a),
                    hit=int(hits.any()),
                    final=int(hits[-1]),
                    bx=b[0, 0].item(),
                    by=b[0, 1].item(),
                    px=p[0, 0].item(),
                    py=p[0, 1].item(),
                    q7=q[0, 6].item(),
                    sha256=d,
                )
            )
        assert len(records) == info["total_episodes"]
        data.extend(records)
        cells = grid([[r[k] for k in ("bx", "by", "px", "py")] for r in records])
        occ = np.array([np.bincount(c[c >= 0], minlength=4) for c in cells.T])
        coverage[label] = occ
        print(
            label,
            len(tab),
            len(records),
            max(r["frames"] for r in records),
            sum(r["hit"] for r in records),
            sum(r["final"] for r in records),
            occ.tolist(),
        )
        for run in [label + "-trajectory"] + (
            [] if label.endswith("50") else [label, label + "-10k"]
        ):
            cp = Path(f"outputs/train/{run}/checkpoints/last/pretrained_model")
            for f in cp.iterdir():
                hashes[str(f)] = digest(f)
            if not run.endswith("trajectory"):
                loss = re.findall(
                    r"loss:([0-9.]+)", Path(f"outputs/logs/train-{run}.log").read_text()
                )
                start = 2000 if run.endswith("10k") else 0
                assert len(loss) == (320 if start else 80)
                losses.extend(
                    dict(dataset=label, step=start + 25 * (i + 1), loss=float(v))
                    for i, v in enumerate(loss)
                )
    write_csv(root / "episodes.csv", data)
    write_csv(root / "act_loss.csv", losses)
    logs = {d.parent.name: d for d in EVIDENCE.glob("*/rollout.jsonl")}
    logs.update({d.stem: d for d in Path("experiments/rollouts").glob("*.jsonl")})
    logs["broader-trajectory-repeat"] = Path(
        "experiments/broader-trajectory-public-rerun.jsonl"
    )
    keys = {}
    for run, path in sorted(logs.items()):
        hashes[str(path)] = digest(path)
        h, *trials = map(json.loads, path.read_text().splitlines())
        assert [r["episode"] for r in trials] == list(range(24))
        assert h["num_envs"] == 3 and h["episode_length_s"] == 20
        label = run.split("-")[0] + ("-50" if "-50" in run else "")
        if run.startswith("grader"):
            label = "broader-50"
        keys[run] = {}
        for row in trials:
            pos = row["factors"]["object_position"]
            point = pos["blue_cup"][:2] + pos["pink_cup"][:2]
            c = grid(point)[0]
            inside = (c >= 0).all() and (coverage[label][[0, 1], c] >= 2).all()
            ok = int(row["status"] == "succeeded")
            key = json.dumps([row["factors"], row["instruction"]], sort_keys=True)
            keys[run][key] = ok
            hist.append(
                dict(
                    run=run,
                    seed=h["seed"],
                    public=int(h["eval_sha256"] == SHA),
                    trial=row["episode"],
                    success=ok,
                    inside=int(inside),
                    bx=point[0],
                    by=point[1],
                    px=point[2],
                    py=point[3],
                )
            )
        sub = hist[-24:]
        print(
            run,
            h["seed"],
            sum(r["success"] for r in sub),
            sum(r["inside"] for r in sub),
            sum(r["inside"] * r["success"] for r in sub),
            h["eval_sha256"][:7],
        )
    for a, b in [
        ("baseline-trajectory", "baseline-50-trajectory"),
        ("broader-trajectory", "broader-50-trajectory"),
        ("broader-50-trajectory", "grader-broader-50"),
        ("broader-trajectory", "broader-trajectory-repeat"),
    ]:
        common = keys[a].keys() & keys[b].keys()
        print(
            "exact",
            a,
            b,
            len(common),
            *[sum(keys[n][k] for k in common) for n in (a, b)],
        )
    write_csv(root / "historical.csv", hist)
    (root / "sha256.json").write_text(json.dumps(hashes, indent=2))
    frozen = {tuple(s["blue"][:2] + s["pink"][:2]) for s in locked()}
    assert not any(
        tuple(row[k] for k in ("bx", "by", "px", "py")) in frozen for row in data + hist
    )


if __name__ == "__main__":
    audit()
