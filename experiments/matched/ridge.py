"""Refit fold-specific ridge models using only wrist measurements and joint 7."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from safetensors.numpy import load_file, save_file

from experiments.train_trajectory import align_actions, fit
from scripts.cup_trajectory import wrist_features
from .audit import ORIGINAL, ROOT, write_csv

FEATURES = {"mean": [], "joint": [4], "centroid": [0, 1, 2, 3], "full": list(range(5))}


def source(label):
    name = "m1461023/cup-" + label if label in ORIGINAL else "matched-v1/" + label
    path = Path("datasets") / name
    ds = LeRobotDataset(name, root=path)
    table = pq.read_table(path / "data").to_pandas().sort_values("index")
    features, targets, homes, poses = [], [], [], []
    for i, group in table.groupby("episode_index"):
        obs = ds[int(group.iloc[0]["index"])]
        assert int(obs["episode_index"]) == i and int(obs["frame_index"]) == 0
        features.append(
            wrist_features(obs["observation.images.wrist"], obs["observation.state"][6])
        )
        homes.append(obs["observation.state"][:7].numpy())
        targets.append(np.stack(group.action))
        poses.append(
            np.concatenate(
                [
                    group.iloc[0][f"object_position.{c}_cup"][:2]
                    for c in ("blue", "pink")
                ]
            )
        )
    return dict(
        x=np.array(features),
        y=align_actions(targets),
        homes=np.array(homes),
        poses=np.array(poses),
    )


def fit_arm(x, y, homes, columns):
    center, scale, w = fit(x[:, columns], y, 0.15)
    beta = np.zeros((6, 595, 8))
    beta[[0] + [i + 1 for i in columns]] = w
    mu, sigma = np.zeros(5), np.ones(5)
    mu[columns], sigma[columns] = center, scale
    params = dict(
        coefficients=beta,
        center=mu,
        scale=sigma,
        home=np.r_[homes.mean(0), np.sign(y[:, 0, 7].mean())],
        lower=y[..., :7].min((0, 1)),
        upper=y[..., :7].max((0, 1)),
    )
    return {k: v.astype("float32") for k, v in params.items()}


def validate(x, y, columns):
    results = []
    for i, row in enumerate(x):
        keep = np.arange(len(x)) != i
        sub = x[keep][:, columns]
        center, scale, w = fit(sub, y[keep], 0.15)
        z = np.nan_to_num((row[columns] - center) / scale).clip(-3.5, 3.5)
        pred = np.einsum("f,fta->ta", np.r_[1.0, z], w)
        arm = pred[:, :7]
        train = y[keep, :, :7]
        executed = arm.clip(train.min((0, 1)), train.max((0, 1)))
        results.append(
            dict(
                episode=i,
                mae=np.abs(arm - y[i, :, :7]).mean(),
                clamped_mae=np.abs(executed - y[i, :, :7]).mean(),
                grip_accuracy=np.mean((pred[:, 7] < 0) == (y[i, :, 7] < 0)),
            )
        )
    return results


def run(path, label, dataset):
    path.mkdir()
    np.savez(path / "data.npz", **dataset)
    x, y = dataset["x"], dataset["y"]
    assert np.isfinite(y).all() and y.shape == (len(x), 595, 8)
    print(label, len(x), np.isfinite(x).all(1).sum(), "q7 std", x[:, 4].std())
    for variant, columns in FEATURES.items():
        if label != "broader-50" and variant not in ("mean", "full"):
            continue
        folds = validate(x, y, columns)
        write_csv(path / f"{variant}.csv", folds)
        params = fit_arm(x, y, dataset["homes"], columns)
        save_file(params, path / f"{variant}.safetensors")
        mae = np.mean([r["mae"] for r in folds])
        print(label, variant, mae, np.mean([r["grip_accuracy"] for r in folds]))
        if label in ORIGINAL:
            cp = Path(
                f"outputs/train/{label}-trajectory/checkpoints/last/pretrained_model"
            )
            cfg = json.loads((cp / "train_config.json").read_text())
            assert np.isfinite(x).all(1).sum() == cfg["fully_visible_opening_frames"]
            if variant == "full":
                old = load_file(cp / "model.safetensors")
                for key, value in params.items():
                    np.testing.assert_allclose(value, old[key], atol=1e-6, rtol=1e-5)
                assert abs(mae - cfg["leave_one_episode_out_arm_mae_rad"]) < 1e-6
            if variant == "mean":
                assert (
                    abs(mae - cfg["leave_one_episode_out_mean_trajectory_arm_mae_rad"])
                    < 1e-6
                )


def refit_release(root):
    """Decode the ten released datasets, including the six merged video streams."""
    with (ROOT / "tables/collection.csv").open() as stream:
        controls = {
            row["dataset"]: row["source"] + "-50" for row in csv.DictReader(stream)
        }
    for label in [*ORIGINAL, *controls]:
        group = "controls" if label in controls else "fits"
        reference = ROOT / group / label
        data = source(controls.get(label, label))
        with np.load(reference / "data.npz") as measured:
            for key, value in data.items():
                np.testing.assert_array_equal(
                    value, measured[key], err_msg=f"{label}: {key}"
                )
        run(root / label, label, data)
        variants = ["mean", "joint", "centroid"] if label == "broader-50" else []
        if label in controls:
            variants.append("full")
        for variant in variants:
            fitted = load_file(root / label / f"{variant}.safetensors")
            saved = load_file(reference / f"{variant}.safetensors")
            assert fitted.keys() == saved.keys()
            for key, value in fitted.items():
                np.testing.assert_allclose(value, saved[key], atol=1e-6, rtol=1e-5)
    print("Verified ten datasets and all 13 matched trajectory policies")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory")
    parser.add_argument("additions", nargs="*")
    parser.add_argument(
        "--published", action="store_true", help="Refit from released datasets"
    )
    args = parser.parse_args()
    if args.published and args.additions:
        parser.error("--published takes no addition names")
    torch.set_num_threads(2)
    root = ROOT / args.directory
    root.mkdir(exist_ok=bool(args.additions))
    if args.published:
        refit_release(root)
    elif not args.additions:
        for name in ORIGINAL:
            run(root / name, name, source(name))
    else:
        base = np.load(ROOT / "fits" / "broader" / "data.npz")
        for name in args.additions:
            more = np.load(ROOT / name / "accepted.npz")
            merged = {k: np.concatenate([base[k], more[k]]) for k in base.files}
            assert len(merged["x"]) == 50 and np.array_equal(
                merged["y"][:26], base["y"]
            )
            label = name.removesuffix("r")
            run(root / label, label, merged)
