"""Independent checks of the geometry, model inputs and inference statistics. Uses SciPy from .venv-sim."""

import csv
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

from .freeze import locked

ROOT = Path("outputs/matched-v1")


def check(folder):
    def read(file):
        with (folder / f"{file}.csv").open() as stream:
            return list(csv.DictReader(stream))

    pooled = {}
    for row in read("trials"):
        by_scene = pooled.setdefault(row["model"], {})
        assert row["scenario"] not in by_scene
        by_scene[row["scenario"]] = row
    order = [r["id"] for r in locked()]
    checks = []
    for summary in read("summary"):
        name = summary["model"]
        rows = pooled[name]
        assert list(rows) == order
        group = (
            "newact"
            if name.startswith("act-")
            else (
                "control-eval" if name.startswith(("random", "targeted")) else "primary"
            )
        )
        path = ROOT / group / name
        cp = json.loads((path / "checkpoint.json").read_text())
        assert cp["batch"] == 20 and not cp["pilot"]
        assert (
            hashlib.sha256(Path(cp["source"]).read_bytes()).hexdigest() == cp["sha256"]
        )
        rgb_errors = {"front": [], "wrist": []}
        for start in range(0, 100, 20):
            file = f"initial-{start}.npz"
            with (
                np.load(path / file) as actual,
                np.load(ROOT / "primary/baseline" / file) as ref,
            ):
                assert list(actual["ids"]) == order[start : start + 20]
                for key in ref.files:
                    if key not in ("front", "wrist", "front_sha", "wrist_sha"):
                        np.testing.assert_array_equal(actual[key], ref[key])
            errors = json.loads((path / file).with_suffix(".json").read_text())
            for camera in rgb_errors:
                rgb_errors[camera].extend(errors.get(camera, [0.0] * 20))
            trace = np.load(path / f"trace-{start}.npy", mmap_mode="r")
            assert trace.shape == (20, 1200, 34)
            delta = trace[:, :, 20:23] - trace[:, :, 23:26]
            hit = (
                (abs(delta[:, :, :2]) <= 0.02).all(axis=2)
                & (delta[:, :, 2] >= 0.08)
                & (delta[:, :, 2] <= 0.10)
            )
            np.testing.assert_array_equal(hit, trace[:, :, 26])
            released = (trace[:, :, 7] >= 0) & (trace[:, :, 15:17].sum(axis=2) >= 0.07)
            for i, key in enumerate(order[start : start + 20]):
                row = rows[key]
                assert int(row["success"]) == hit[i].any()
                assert int(row["stable"]) == (hit[i] & released[i])[-60:].all()
                if hit[i].any():
                    assert math.isclose(
                        float(row["completion_s"]), (np.argmax(hit[i]) + 1) / 60
                    )
        checks.append(
            dict(
                model=name,
                checkpoint=cp["sha256"],
                **{f"{k}_mae": float(np.mean(v)) for k, v in rgb_errors.items()},
            )
        )
    for row in read("summary") + read("regions") + read("distance"):
        n, k = int(row["n"]), int(row["success"])
        assert k + int(row["failures"]) == n
        if n:
            lower, upper = binomtest(k, n).proportion_ci(method="wilson")
            np.testing.assert_allclose(
                [lower, upper], [float(row["lo"]), float(row["hi"])], atol=1e-12
            )
        else:
            assert row["rate"] == row["lo"] == row["hi"] == ""
    for row in read("pairs"):
        endpoint = row["outcome"]
        a, b = pooled[row["original"]], pooled[row["comparison"]]
        counts = [0] * 4
        for key in order:
            counts[int(a[key][endpoint]) * 2 + int(b[key][endpoint])] += 1
        assert counts == [int(row[k]) for k in ("neither", "gained", "lost", "both")]
        n = counts[1] + counts[2]
        if n:
            assert math.isclose(float(row["exact_p"]), binomtest(counts[1], n).pvalue)
        else:
            assert row["exact_p"] == ""
    result = dict(
        traces=len(checks) * 100,
        steps=len(checks) * 120000,
        contrasts=len(read("pairs")),
        checks=checks,
    )
    with (folder / "checks.json").open("x") as stream:
        json.dump(result, stream, indent=2)
    print(result["traces"], "traces,", result["contrasts"], "paired tests validated")


if __name__ == "__main__":
    check(ROOT / sys.argv[1])
