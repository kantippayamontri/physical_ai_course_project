"""Validate both recordings, then append exactly the accepted additions in attempt order."""

import json
import sys
from pathlib import Path

import numpy as np
from lerobot.datasets.dataset_tools import merge_datasets
from lerobot.datasets.lerobot_dataset import LeRobotDataset

from experiments.collection_parts import check_episode_boundaries, episode_rows
from .audit import ROOT, write_csv
from .ridge import source


def assemble(name, pilot=False):
    out = ROOT / name
    manifest = [
        json.loads(s) for s in (out / "attempts.jsonl").read_text().splitlines()
    ]
    accepted = [r for r in manifest if r["accepted"]]
    assert len(accepted) == (1 if pilot else 24)
    assert [r["episode"] for r in accepted] == list(range(len(accepted)))
    for row in manifest:
        assert row["accepted"] == (row["rejection"] == "")
        if row["accepted"]:
            assert all(row["tests"].values())
    base = Path("datasets/m1461023/cup-broader")
    added = Path("datasets/matched-v1") / name
    extra = episode_rows(added)
    assert len(extra) == len(accepted)
    observed = source(name)
    assert np.isfinite(observed["x"]).all()
    batch = len(np.load(out / "attempts-0.npy", mmap_mode="r"))
    for i, record in enumerate(accepted):
        z = np.load(out / f"attempts-{record['attempt'] // batch}.npy", mmap_mode="r")[
            record["slot"]
        ]
        np.testing.assert_array_equal(z[5:, :8], observed["y"][i])
        np.testing.assert_allclose(
            z[5, [20, 21, 23, 24]], observed["poses"][i], atol=1e-5
        )
        np.testing.assert_allclose(z[4, 8:15], observed["homes"][i], atol=1e-5)
        assert z[-12:, 26].all()
    print(name, len(manifest), len(accepted), "accepted and decoded")
    if pilot:
        return
    target = added.with_name(name + "-50")
    if target.exists() or (out / "accepted.npz").exists():
        raise FileExistsError(target)
    merged_rows = episode_rows(base) + extra
    assert len(set(d for _, d in merged_rows)) == 50
    sources = [
        LeRobotDataset(str(p.relative_to("datasets")), root=p) for p in (base, added)
    ]
    combined = merge_datasets(sources, "matched-v1/" + target.name, target)
    assert episode_rows(target) == merged_rows
    check_episode_boundaries(sources, combined, [[595] * 26, [595] * 24])
    np.savez(out / "accepted.npz", **observed)
    write_csv(
        out / "sources.csv",
        [
            dict(
                episode=i,
                origin=str(base if i < 26 else added),
                source_episode=i if i < 26 else i - 26,
                digest=d,
            )
            for i, (_, d) in enumerate(merged_rows)
        ],
    )
    print(target, len(combined), "frames per camera. First 26 preserved.")


if __name__ == "__main__":
    assemble(sys.argv[1], "--pilot" in sys.argv)
