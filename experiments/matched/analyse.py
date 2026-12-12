"""Create tidy source tables from traces without selecting runs by score."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .audit import ORIGINAL, ROOT, grid
from .freeze import historical, locked
from .metrics import (
    FAILURES,
    REGIONS,
    coverage,
    entropy,
    paired,
    relative,
    stages,
    wilson,
)


def fit_data(name):
    return np.load(
        ROOT / ("fits" if name in ORIGINAL else "controls") / name / "data.npz"
    )


def dataset(name):
    if name in ("mean", "centroid", "joint"):
        return "broader-50"
    if name.startswith("act-"):
        return name[4:].rsplit("-", 1)[0]
    return name.removesuffix("-stale").removesuffix("-10k")


def spatial(label, x):
    m, j = coverage(x)
    row = dict(
        dataset=label,
        n=len(x),
        passed=int((m >= 2).sum()),
        joint_occupied=int((j > 0).sum()),
        joint_singletons=int((j == 1).sum()),
        joint_max=int(j.max()),
    )
    for key, counts in zip(("blue", "pink", "joint"), (*m, j), strict=True):
        row[key + "_entropy"] = entropy(counts)
        row[key + "_outside"] = len(x) - counts.sum()
    rel = relative(x)
    for i, k in enumerate(["dx_m", "dy_m", "distance_m", "direction_deg"]):
        for stat, fun in (
            ("mean", np.mean),
            ("sd", np.std),
            ("min", np.min),
            ("max", np.max),
        ):
            row[k + "_" + stat] = fun(rel[:, i])
    joint = []
    for a, b in np.ndindex(4, 4):
        count = int(j[a, b])
        status = (
            "empty"
            if not count
            else "singleton"
            if count == 1
            else "above twice uniform"
            if count > 2 * j.sum() / 16
            else "other occupied"
        )
        # Opposite y edges and the far x edges allow >11 cm separation in every pair.
        max_gap = np.hypot(
            0.3 + 0.1 * (b % 2 - a % 2), 0.1 * (1 + abs(b // 2 - a // 2))
        )
        assert max_gap > 0.11
        joint.append(
            dict(
                dataset=label,
                blue=REGIONS[a],
                pink=REGIONS[b],
                count=count,
                status=status,
                max_distance_m=max_gap,
                feasible=True,
            )
        )
    return row, joint


def evaluate(path, scenes, label, x):
    m, j = coverage(x)
    points = np.array([s["blue"][:2] + s["pink"][:2] for s in scenes])
    cells = grid(points)
    nearest = np.linalg.norm(points[:, None] - x[None], axis=2).min(axis=1)
    assert nearest.min() > 1e-6
    batch = json.loads((path / "checkpoint.json").read_text())["batch"]
    rows = []
    for start in range(0, len(scenes), batch):
        traces = np.load(path / f"trace-{start}.npy")
        manifest = np.load(path / f"initial-{start}.npz")
        assert len(traces) == batch
        for slot, trace in enumerate(traces):
            i = start + slot
            scene = scenes[i]
            assert manifest["ids"][slot] == scene["id"]
            blue, pink = cells[i]
            assert blue >= 0 and pink >= 0
            inside = m[0, blue] >= 2 and m[1, pink] >= 2
            row = dict(
                model=path.name,
                dataset=label,
                scenario=scene["id"],
                slot=slot,
                bx=points[i, 0],
                by=points[i, 1],
                px=points[i, 2],
                py=points[i, 3],
                blue=REGIONS[blue],
                pink=REGIONS[pink],
                inside=int(inside),
                joint_n=j[blue, pink],
                nearest_m=nearest[i],
                **stages(trace),
            )
            rows.append(row)
    return pd.DataFrame(rows)


def summarize(df):
    n, k = len(df), int(df.success.sum())
    lo, hi = wilson(k, n)
    return dict(
        n=n,
        success=k,
        failures=n - k,
        rate=k / n if n else None,
        lo=lo,
        hi=hi,
        median_s=df.completion_s.median() if k else None,
        mean_s=df.completion_s.mean() if k else None,
    )


def compare(frame, left, right, outcome="success"):
    a, b = [
        frame[frame.model == name].set_index("scenario")[outcome]
        for name in (left, right)
    ]
    assert len(a) == len(b) and a.index.equals(b.index) and a.index.is_unique
    return dict(original=left, comparison=right, outcome=outcome, **paired(a, b))


def collections(names, attempts):
    for name in names:
        path = (
            ROOT / (name + "r")
            if (ROOT / (name + "r") / "accepted.npz").is_file()
            else ROOT / name
        )
        rows = [
            json.loads(line)
            for line in (path / "attempts.jsonl").read_text().splitlines()
        ]
        assert [r["attempt"] for r in rows] == list(range(len(rows)))
        assert all(np.linalg.norm(np.subtract(*r["xyz"])) >= 0.11 for r in rows)
        accepted = [r["attempt"] for r in rows if r["accepted"]]
        valid = sum(all(r["tests"].values()) for r in rows)
        assert len(accepted) == 24 and valid >= 24
        if path.name != name and (ROOT / name / "attempts.jsonl").exists():
            partial = ROOT / name
            prefix = (partial / "attempts.jsonl").read_bytes()
            assert (path / "attempts.jsonl").read_bytes().startswith(prefix)
            for record in partial.glob("*.npy"):
                assert record.read_bytes() == (path / record.name).read_bytes()
        verification = json.loads((path / "verify.json").read_text())
        (check,) = verification["checks"]
        assert check["num_episodes"] == 50 and not check["errors"]
        counts, _ = coverage(fit_data(name)["poses"])
        for grid_info, expected in zip(
            check["axes"][0]["coverage"], counts, strict=True
        ):
            np.testing.assert_array_equal(
                np.asarray(grid_info["counts"]).ravel(), expected
            )
        assert bool((counts >= 2).all()) == verification["passed"]
        for r in rows:
            attempts.append(
                dict(
                    dataset=name,
                    attempt=r["attempt"],
                    slot=r["slot"],
                    bx=r["xyz"][0][0],
                    by=r["xyz"][0][1],
                    px=r["xyz"][1][0],
                    py=r["xyz"][1][1],
                    blue=REGIONS[r["cells"][0]] if r["cells"][0] >= 0 else "outside",
                    pink=REGIONS[r["cells"][1]] if r["cells"][1] >= 0 else "outside",
                    qualified=int(all(r["tests"].values())),
                    accepted=int(r["accepted"]),
                    rejection=r["rejection"],
                    **r["tests"],
                )
            )
        yield dict(
            dataset=name,
            source=path.name,
            strategy=rows[0]["arm"],
            seed=rows[0]["seed"],
            attempted=len(rows),
            rejected=len(rows) - valid,
            surplus=valid - 24,
            accepted=len(accepted),
            attempts_to_quota=accepted[-1] + 1,
            quality_pass_rate=valid / len(rows),
        )


def analyse(groups, out):
    out.mkdir()
    spatial_rows, joint, episodes, folds = [], [], [], []
    all_frames = []
    for directory, names in groups.items():
        scenes = historical() if directory.startswith("camera") else locked()
        for name in names:
            label = dataset(name)
            x = fit_data(label)["poses"].astype(float)
            all_frames.append(evaluate(ROOT / directory / name, scenes, label, x))
    frame = pd.concat(all_frames, ignore_index=True)
    assert not frame.duplicated(["model", "scenario"]).any()
    for label in frame.dataset.unique():
        data = fit_data(label)
        x = data["poses"].astype(float)
        row, matrix = spatial(label, x)
        spatial_rows.append(row)
        joint.extend(matrix)
        for i, (point, r) in enumerate(zip(x, relative(x), strict=True)):
            episodes.append(
                dict(
                    dataset=label,
                    episode=i,
                    bx=point[0],
                    by=point[1],
                    px=point[2],
                    py=point[3],
                    dx_m=r[0],
                    dy_m=r[1],
                    distance_m=r[2],
                    direction_deg=r[3],
                )
            )
        for csv in sorted(Path(data.zip.filename).parent.glob("*.csv")):
            f = pd.read_csv(csv)
            folds.append(
                dict(
                    dataset=label,
                    variant=csv.stem,
                    n=len(f),
                    **f.drop(columns="episode").mean().to_dict(),
                )
            )
    overall, by_cell, by_dist, pairs = [], [], [], []
    for model, df in frame.groupby("model", sort=False):
        row = dict(model=model, **summarize(df))
        for field in (
            "ever_closed",
            "grasp",
            "lift",
            "transport",
            "placement",
            "stable",
            "pre_release_hit",
        ):
            row[field] = int(df[field].sum())
        row["stable_lo"], row["stable_hi"] = wilson(row["stable"], len(df))
        for k in FAILURES:
            row[k] = int((df.category == k).sum())
            row["official_" + k] = int(((df.category == k) & (df.success == 0)).sum())
        row["mean_distance_m"] = df.nearest_m.mean()
        row["max_distance_m"] = df.nearest_m.max()
        row["unseen_joint_trials"] = int((df.joint_n == 0).sum())
        row["unseen_joint_hits"] = int(df.loc[df.joint_n == 0, "success"].sum())
        row["distance_success_m"] = df[df.success == 1].nearest_m.mean()
        row["distance_failure_m"] = df[df.success == 0].nearest_m.mean()
        assert sum(row["official_" + k] for k in FAILURES) == row["failures"]
        assert sum(row[k] for k in FAILURES) + row["stable"] == len(df)
        overall.append(row)
        for var, values in (("blue", REGIONS), ("pink", REGIONS), ("inside", (1, 0))):
            for v in values:
                by_cell.append(
                    dict(model=model, axis=var, region=v, **summarize(df[df[var] == v]))
                )
        for i, subset in enumerate(
            np.array_split(df.nearest_m.argsort().to_numpy(), 4)
        ):
            sub = df.iloc[subset]
            by_dist.append(
                dict(
                    model=model,
                    quartile=i + 1,
                    min_m=sub.nearest_m.min(),
                    max_m=sub.nearest_m.max(),
                    **summarize(sub),
                )
            )
    contrasts = [
        ("baseline", "baseline-50"),
        ("broader", "broader-50"),
        ("baseline-50", "broader-50"),
        ("mean", "joint"),
        ("mean", "centroid"),
        ("centroid", "broader-50"),
        ("joint", "broader-50"),
    ]
    for name in frame.model.unique():
        if name.endswith("-stale"):
            contrasts.append((name, name.removesuffix("-stale")))
        elif name.startswith("random"):
            target = name.replace("random", "targeted")
            contrasts.extend([(name, target), ("broader", name), ("broader", target)])
        elif name.startswith("act-") and name.endswith("-2000"):
            contrasts.append((name, name[:-4] + "10000"))
    for left, right in contrasts:
        a, b = (frame[frame.model == key] for key in (left, right))
        if len(a) and len(a) == len(b) and a.scenario.iloc[0] == b.scenario.iloc[0]:
            pairs.extend(
                compare(frame, left, right, endpoint)
                for endpoint in ("success", "stable")
            )
    for key, values in (
        ("trials", frame),
        ("summary", overall),
        ("regions", by_cell),
        ("pairs", pairs),
        ("distance", by_dist),
        ("spatial", spatial_rows),
        ("occupancy", joint),
        ("training", episodes),
        ("loo", folds),
    ):
        pd.DataFrame(values).to_csv(out / (key + ".csv"), index=False)
    if groups.get("control-eval"):
        attempts = []
        arms = pd.DataFrame(collections(groups["control-eval"], attempts))
        arms.to_csv(out / "collection.csv", index=False)
        runs = arms.merge(
            pd.DataFrame(overall), left_on="dataset", right_on="model", validate="1:1"
        )
        assert len(arms) == len(runs) and (runs.n == 100).all()
        metrics = [
            "attempts_to_quota",
            "quality_pass_rate",
            "success",
            "stable",
            "mean_distance_m",
        ]
        variability = (
            runs.melt(id_vars="strategy", value_vars=metrics)
            .groupby(["strategy", "variable"])["value"]
            .agg(["count", "mean", "std", "min", "max"])
        )
        variability.to_csv(out / "replicates.csv")
        attempts = pd.DataFrame(attempts)
        attempts.to_csv(out / "attempts.csv", index=False)
        counts = []
        for axis in ("blue", "pink"):
            grp = (
                attempts.groupby(["dataset", axis])
                .agg(
                    tried=("attempt", "size"),
                    qualified=("qualified", "sum"),
                    accepted=("accepted", "sum"),
                )
                .reset_index()
                .rename(columns={axis: "cell"})
            )
            grp["axis"] = axis
            counts.append(grp)
        pd.concat(counts).to_csv(out / "acceptance.csv", index=False)
    print(
        pd.DataFrame(overall)[
            ["model", "n", "success", "stable", "pre_release_hit"]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("output")
    parser.add_argument("controls", nargs="*")
    parser.add_argument("--historical", action="store_true")
    args = parser.parse_args()
    if args.historical:
        groups = {
            d: [k + suffix for suffix in ("", "-stale", "-10k", "-10k-stale")]
            for d, k in (("camera02", "baseline"), ("camera03", "broader"))
        }
    else:
        groups = {
            "primary": ORIGINAL + ["mean", "joint", "centroid"],
            "newact": [
                f"act-{k}-50-{step}"
                for k in ("baseline", "broader")
                for step in (2000, 10000)
            ],
        }
        if args.controls:
            assert all(
                name.startswith(("random", "targeted")) for name in args.controls
            )
            groups["control-eval"] = args.controls
    analyse(groups, ROOT / args.output)
