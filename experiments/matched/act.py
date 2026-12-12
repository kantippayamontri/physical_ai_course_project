"""CPU diagnostics on recorded states. Does not touch existing transfer results."""

import json
import sys
from pathlib import Path

import numpy as np
import torch
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from safetensors.torch import load_file
from torch.nn.functional import interpolate

from experiments.check_transfer import load_act, score
from .audit import ROOT, write_csv


def metric(pred, truth):
    return dict(
        mae=float((pred[:, :7] - truth[:, :7]).abs().mean()),
        grip=float(((pred[:, 7] < 0) == (truth[:, 7] < 0)).float().mean()),
        transitions=(
            torch.diff((pred[:, 7] < 0).int()).nonzero().flatten() + 1
        ).tolist(),
    )


@torch.inference_mode()
def run(out):
    torch.set_num_threads(3)
    metrics = []
    for label, n in (("broader", 1), ("baseline", 2)):
        repo = f"m1461023/cup-{label}"
        dataset = LeRobotDataset(repo, root=Path("datasets") / repo)
        for i in range(n):
            samples = [dataset[j + i * 595] for j in range(0, 595, 24)]
            truth = torch.from_numpy(
                np.load(ROOT / "audit" / f"{label}-{i}.npz")["action"]
            )
            obs = {
                "observation.state": torch.stack(
                    [s["observation.state"] for s in samples]
                )
            }
            assert torch.equal(torch.stack([s["action"] for s in samples]), truth[::24])
            fobs = dict(obs)
            for cam in ("front", "wrist"):
                k = "observation.images." + cam
                pix = torch.stack([s[k] for s in samples])
                obs[k] = (
                    interpolate(
                        (pix * 255).round().byte(),
                        (120, 160),
                        mode="bilinear",
                        align_corners=False,
                    ).float()
                    / 255
                )
                fobs[k] = interpolate(
                    pix, (120, 160), mode="bilinear", align_corners=False
                )
            for run in (label, label + "-10k"):
                cp = Path(f"outputs/train/{run}/checkpoints/last/pretrained_model")
                model, pre, post = load_act(cp)
                assert (
                    list(model.config.image_features) == list(obs)[1:]
                    and model.config.chunk_size == 60
                )
                params = load_file(next(cp.glob("policy_pre*.safetensors")))
                batch = pre(dict(obs))
                for k, v in obs.items():
                    expected = (v - params[k + ".mean"]) / (params[k + ".std"] + 1e-8)
                    torch.testing.assert_close(batch[k], expected, atol=5e-5, rtol=1e-5)
                torch.testing.assert_close(
                    post((truth - params["action.mean"]) / params["action.std"]), truth
                )
                chunk = model.predict_action_chunk(dict(batch))
                pred = post(chunk[:, :24]).flatten(0, 1)[:595]
                train_path = post(
                    model.predict_action_chunk(pre(dict(fobs)))[:, :24]
                ).flatten(0, 1)[:595]
                lone = {k: v[:1] for k, v in obs.items()}
                single = model.predict_action_chunk(pre(lone))
                diff = float((chunk[:1] - single).abs().max())
                assert diff < 0.001
                model.reset()
                queue = torch.stack(
                    [post(model.select_action(dict(batch))) for _ in range(24)], 1
                )
                torch.testing.assert_close(queue, post(chunk[:, :24]))
                assert len(model._action_queue) == 0
                model.select_action(dict(batch))
                assert len(model._action_queue) == 23
                model.reset()
                assert not model._action_queue
                np.save(out / f"{run}-{i}.npy", pred.numpy())
                row = dict(
                    model=run,
                    episode=i,
                    batch_max_diff=diff,
                    resize_mae=float((train_path[:, :7] - pred[:, :7]).abs().mean()),
                    **metric(pred, truth),
                )
                metrics.append(row)
                print(row)
    write_csv(out / "teacher.csv", metrics)
    results = {**score("baseline", "broader"), **score("broader", "baseline")}
    (out / "transfer.json").write_text(json.dumps(results, indent=2))
    old = json.loads(Path("outputs/evidence/act-transfer.json").read_text())
    for name, r in results.items():
        assert abs(r["arm_mae_rad"] - old[name]["arm_mae_rad"]) < 1e-6
        assert r["gripper_correct"] == old[name]["gripper_correct"]
        print(name, r["arm_mae_rad"], r["gripper_correct"], r["frames"])


if __name__ == "__main__":
    directory = ROOT / sys.argv[1]
    directory.mkdir()
    run(directory)
