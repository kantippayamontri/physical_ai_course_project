"""Lockstep matched evaluation. Policies see only the course inputs."""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from safetensors.torch import load_file

from .freeze import GRADER, generate, historical, locked
from .audit import ORIGINAL


def ridge(api, name):
    from cup_trajectory import CupTrajectoryPolicy

    label = name if name in ORIGINAL else "broader-50"
    cp = Path(f"outputs/train/{label}-trajectory/checkpoints/last/pretrained_model")
    model = (
        CupTrajectoryPolicy.from_pretrained(cp, local_files_only=True, strict=True)
        .cuda()
        .eval()
    )
    source = cp / "model.safetensors"
    if name not in ORIGINAL:
        if name in ("mean", "joint", "centroid"):
            source = api.ROOT / "fits" / label / f"{name}.safetensors"
        else:
            source = api.ROOT / "controls" / name / "full.safetensors"
        model.load_state_dict(load_file(source), strict=True)
    assert model.config.settle_steps == 30 and model.config.trajectory_length == 595
    return model, source


def initial(api, env, scenes, obs, path, reference):
    robot = env.scene["robot"].data
    origin = env.scene.env_origins
    actual = {
        "joint": robot.joint_pos,
        "vel": robot.joint_vel,
        "base": robot.root_pos_w - origin,
        "rotation": robot.root_quat_w,
        "base_velocity": robot.root_vel_w,
    }
    for k in api.CUPS:
        asset = env.scene[k].data
        actual[k] = asset.root_pos_w - origin
        actual[k + "_quat"] = asset.root_quat_w
        actual[k + "_vel"] = asset.root_vel_w
    data = {k: v.cpu().numpy() for k, v in actual.items()}
    data["light"] = np.array(
        api.light_values(env.scene, "rect_light", range(env.num_envs))
    )
    data["color"] = np.array(
        [
            list(p.GetAttribute("inputs:color").Get())
            for p in api.env_prims(env.scene, "rect_light", range(env.num_envs))
        ]
    )
    np.testing.assert_allclose(
        data["light"], [[s["intensity"], s["kelvin"]] for s in scenes], atol=0.001
    )
    np.testing.assert_allclose(data["color"], [s["rgb"] for s in scenes], atol=1e-6)
    for key, field in (
        ("joint", "joints"),
        ("blue_cup", "blue"),
        ("pink_cup", "pink"),
        ("base", "base_xyz"),
        ("blue_cup_quat", "cup_wxyz"),
        ("pink_cup_quat", "cup_wxyz"),
    ):
        np.testing.assert_allclose(
            data[key], [s[field] for s in scenes], atol=8e-6, rtol=0
        )
    for k in ("vel", "base_velocity", "blue_cup_vel", "pink_cup_vel"):
        np.testing.assert_allclose(data[k], 0.0, atol=1e-5)
    np.testing.assert_allclose(
        data["rotation"], [[2**-0.5, 0.0, 0.0, 2**-0.5]] * len(scenes), atol=0.0002
    )
    assert obs["task_description"] == [s["instruction"] for s in scenes]
    assert torch.equal(obs["joint_pos"], robot.joint_pos)
    data["ids"] = np.array([s["id"] for s in scenes])
    report = {}
    if reference.exists():
        with np.load(reference) as old:
            for k in data:
                np.testing.assert_array_equal(data[k], old[k])
    for k in api.CAMERAS:
        im = obs[k].cpu().numpy()
        assert im.shape == (len(scenes), 480, 640, 3) and im.dtype == np.uint8
        assert np.min(im.std((1, 2, 3))) > 5
        if reference.exists():
            with np.load(reference) as old:
                err = np.abs(old[k].astype(np.int16) - im.astype(np.int16))
                report[k] = err.mean((1, 2, 3)).tolist()
                obs[k] = torch.as_tensor(old[k], device=env.device)
        data[k + "_sha"] = np.array(
            [hashlib.sha256(x.tobytes()).hexdigest() for x in im]
        )
        if not reference.exists():
            data[k] = im
    np.savez(path, **data)
    path.with_suffix(".json").write_text(json.dumps(report))


def save_views(api, obs, directory, scenes, t):
    for key in api.CAMERAS:
        for row, im in zip(scenes, obs[key].cpu().numpy(), strict=True):
            Image.fromarray(im).save(
                directory / f"{row['id']}-{key}-{t}.jpg", quality=91
            )


def run(api):
    args = api.args
    scenes = generate(91657, args.batch, "S")["scenarios"] if args.pilot else locked()
    if args.historical:
        scenes = historical()
    assert len(scenes) % args.batch == 0 and args.models
    env, grade = api.make(str(GRADER), 618203, args.batch, fixed=True)
    assert env.cfg.episode_length_s == 20
    for model_name in args.models:
        directory = api.out / model_name
        directory.mkdir()
        act = model_name.startswith("act-") or args.historical
        if args.historical:
            label = model_name.removesuffix("-stale")
            cp = Path(f"outputs/train/{label}/checkpoints/last/pretrained_model")
            model = api.load_act(cp)
            source = cp / "model.safetensors"
        elif act:
            label, step = model_name[4:].rsplit("-", 1)
            train_name = label + ("-10k" if step == "10000" else "")
            cp = (
                api.ROOT
                / "train"
                / train_name
                / "checkpoints"
                / f"{int(step):06d}"
                / "pretrained_model"
            )
            model = api.load_act(cp)
            source = cp / "model.safetensors"
        else:
            model, source = ridge(api, model_name)
        (directory / "checkpoint.json").write_text(
            json.dumps(
                dict(
                    source=str(source),
                    sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                    batch=args.batch,
                    pilot=args.pilot,
                )
            )
        )
        for start in range(0, len(scenes), args.batch):
            rows = scenes[start : start + args.batch]
            api.restore(env, rows)
            model.reset()
            obs = api.observation(env, True)
            path = directory / f"initial-{start}.npz"
            reference = (
                (api.out if args.pilot else api.ROOT / "primary")
                / args.models[0]
                / path.name
            )
            if args.historical:
                reference = api.ROOT / "camera02" / "baseline" / path.name
            elif not args.pilot:
                reference = api.ROOT / "primary" / "baseline" / path.name
            if path != reference:
                assert reference.exists(), reference
            initial(api, env, rows, obs, path, reference)
            if args.historical and model_name.endswith("-stale"):
                archive = Path("outputs/evidence") / label / "snapshots"
                for key in api.CAMERAS:
                    old = [
                        np.array(
                            Image.open(archive / f"trial-{i:03d}-step-0000-{key}.png")
                        )
                        for i in range(start, start + args.batch)
                    ]
                    obs[key] = torch.as_tensor(np.stack(old), device=env.device)
            trace = []
            photos = (264, 360, 528, 624)
            if args.pilot or args.historical:
                save_views(api, obs, directory, rows, 0)
            for t in range(1200):
                if t in photos:
                    save_views(api, api.observation(env), directory, rows, t)
                if act:
                    if t % 24 == 0:
                        chunk = api.act_step(
                            model, obs if not t else api.observation(env)
                        )
                    a = chunk[t % 24]
                else:
                    if t == 30:
                        sensor = api.observation(env)
                        wrist = sensor["wrist"].permute(0, 3, 1, 2).float() / 255
                        batch = {
                            "observation.images.wrist": wrist,
                            "observation.state": sensor["joint_pos"],
                        }
                        if model_name in ("mean", "joint", "centroid"):
                            shared = (
                                api.ROOT
                                / "primary"
                                / "broader-50"
                                / f"opening-{start}.npz"
                            )
                            if args.pilot:
                                shared = api.out / "broader-50" / shared.name
                            with np.load(shared) as original:
                                np.testing.assert_allclose(
                                    sensor["joint_pos"].cpu().numpy(),
                                    original["q"],
                                    atol=1e-5,
                                )
                                batch["observation.images.wrist"] = (
                                    torch.as_tensor(
                                        original["wrist"], device=env.device
                                    )
                                    .permute(0, 3, 1, 2)
                                    .float()
                                    / 255
                                )
                        np.savez(
                            directory / f"opening-{start}.npz",
                            wrist=sensor["wrist"].cpu().numpy(),
                            q=sensor["joint_pos"].cpu().numpy(),
                        )
                    a = model.select_action(
                        batch if t >= 30 else {"observation.state": obs["joint_pos"]}
                    )
                render = (
                    (act and t % 24 >= 20)
                    or (not act and 24 <= t < 30)
                    or any(p - 4 <= t < p for p in photos)
                )
                api.step(env, a, render)
                trace.append(api.state(env, a, grade.func(env, **grade.params)))
            x = torch.stack(trace, dim=1).cpu().numpy()
            assert np.isfinite(x).all() and x.shape == (len(rows), 1200, 34)
            np.save(directory / f"trace-{start}.npy", x)
            print(
                "SCORED",
                model_name,
                start,
                len(rows),
                x[:, :, 26].max(1).sum(),
                "allocated",
                torch.cuda.max_memory_allocated() // 2**20,
                flush=True,
            )
    return env
