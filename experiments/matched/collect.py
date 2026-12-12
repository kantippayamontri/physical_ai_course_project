"""Prospective paired collection. The only arm-specific branch chooses reset positions."""

import json
import math
import random
from pathlib import Path

import numpy as np
import torch

from .audit import grid


def proposals(rng, counts, n, target):
    projected = counts.copy()
    result = []
    for _ in range(n):
        choices = [rng.choice(np.flatnonzero(c == c.min()).tolist()) for c in projected]
        while True:
            cups = []
            for x, cell in zip((8.8, 9.0), choices, strict=True):
                if target:
                    xyz = [
                        x + (cell % 2 + rng.random()) * 0.1,
                        6.38 + (cell // 2 + rng.random()) * 0.1,
                        1.0,
                    ]
                else:
                    xyz = [x + 0.2 * rng.random(), 6.38 + 0.2 * rng.random(), 1.0]
                cups.append(xyz)
            if math.dist(*cups) >= 0.11:
                break
        result.append(cups)
        projected[[0, 1], choices] += 1
    return np.asarray(result)


def run(api):
    from isaaclab.managers import DatasetExportMode, TerminationTermCfg
    from leisaac.enhance.datasets.lerobot_dataset_handler import LeRobotDatasetCfg
    from simulator.datagen.state_machine.cup_stacking import CupStackingStateMachine
    from simulator.utils.lerobot_recorder import LeRobotRecorderManager

    args, out = api.args, api.out
    (arm,) = args.models
    assert arm in ("random", "targeted") and args.seed is not None
    n = args.batch
    limit = 1 if args.pilot else 24
    repo = "matched-v1/" + args.tag
    assert not (Path("datasets") / repo).exists()
    task = "HCIS-CupStacking-BroaderPoses-SingleArm-v0"
    cfg = api.course.parse_env_cfg(task, device="cuda", num_envs=n)
    cfg.use_joint_position_actions()
    cfg.seed = args.seed
    grade = cfg.terminations.success
    cfg.terminations.time_out = None
    cfg.terminations.success = TerminationTermCfg(
        func=lambda env: torch.zeros(n, device=env.device, dtype=torch.bool)
    )
    cfg.recorders.dataset_export_mode = DatasetExportMode.EXPORT_SUCCEEDED_ONLY
    cfg.recorders.dataset_export_dir_path = str(out)
    cfg.recorders.dataset_filename = "collection"
    cfg.events.domain_randomize_0 = None
    cfg.num_rerenders_on_reset = 4
    env = api.course.gym.make(task, cfg=cfg).unwrapped
    del env.recorder_manager
    env.recorder_manager = LeRobotRecorderManager(
        cfg.recorders, LeRobotDatasetCfg(repo_id=repo, fps=60), env
    )
    dataset = env.recorder_manager._dataset_file_handler._lerobot_dataset
    dataset.start_image_writer(num_threads=6)
    machine = CupStackingStateMachine()
    machine.setup(env)
    rng = random.Random(args.seed)
    base = np.load(api.ROOT / "fits" / "broader" / "data.npz")["poses"]
    counts = np.array([np.bincount(c[c >= 0], minlength=4) for c in grid(base).T])
    assigned = 0
    env.reset()
    for round_id in range(40):
        machine.reset()
        starts = proposals(rng, counts, n, arm == "targeted")
        for j, name in enumerate(api.CUPS):
            asset = env.scene[name]
            root = asset.data.default_root_state.clone()
            root[:, :3] = root.new_tensor(starts[:, j]) + env.scene.env_origins
            asset.write_root_state_to_sim(root)
        env.scene.write_data_to_sim()
        env.sim.forward()
        env.scene.update(dt=0.0)
        history = []
        light = api.light_values(env.scene, "rect_light", range(n))
        while not machine.is_episode_done:
            machine.pre_step(env)
            action = machine.get_action(env)
            env.step(action)
            machine.advance()
            history.append(api.state(env, action, grade.func(env, **grade.params)))
        trace = torch.stack(history, 1).cpu().numpy()
        assert trace.shape == (n, 600, 34) and np.isfinite(trace).all()
        np.save(out / f"attempts-{round_id}.npy", trace)
        np.save(
            out / f"yaw-{round_id}.npy",
            machine._gripper_down_yaw_offset_w.cpu().numpy(),
        )
        export = torch.zeros(n, dtype=torch.bool, device=env.device)
        scripted = machine.success_mask(env).bool().tolist()
        with (out / "attempts.jsonl").open("a") as stream:
            for i, z in enumerate(trace):
                cell = grid(z[5, [20, 21, 23, 24]])[0]
                tests = dict(
                    scripted=scripted[i],
                    settled=bool(z[-12:, 26].all()),
                    open=bool(z[-1, 7] > 0 and z[-1, 15:17].min() >= 0.035),
                    clear=bool(z[-1, 19] - z[-1, 22] > 0.12),
                    slow=bool(np.linalg.norm(z[-1, 31:34]) < 0.02),
                )
                reason = ",".join(k for k, v in tests.items() if not v)
                if not reason and assigned == limit:
                    reason = "quota already reached in batch"
                if not reason:
                    for j, c in enumerate(cell):
                        if c >= 0:
                            counts[j, c] += 1
                    export[i] = True
                    assigned += 1
                print(
                    json.dumps(
                        dict(
                            arm=arm,
                            seed=args.seed,
                            attempt=n * round_id + i,
                            slot=i,
                            xyz=starts[i].tolist(),
                            light=light[i],
                            form=env.object_reference_forms[i],
                            cells=cell.tolist(),
                            tests=tests,
                            accepted=not reason,
                            rejection=reason,
                            episode=assigned - 1 if not reason else None,
                        )
                    ),
                    file=stream,
                )
        env.termination_manager.set_term_cfg(
            "success", TerminationTermCfg(func=lambda env, mask=export: mask)
        )
        env.termination_manager.compute()
        env.reset()
        env.termination_manager.set_term_cfg(
            "success",
            TerminationTermCfg(
                func=lambda env: torch.zeros(n, device=env.device, dtype=torch.bool)
            ),
        )
        print("COLLECTED", args.tag, round_id, assigned, counts.tolist(), flush=True)
        if assigned >= limit or (args.pilot and round_id >= 1):
            break
    dataset.stop_image_writer()
    env.recorder_manager.finalize()
    assert assigned == limit
    return env
