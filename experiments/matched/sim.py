"""Shared Isaac entry point. Never edit the public grader or a source checkpoint."""

import argparse
import os
import sys
import traceback
from pathlib import Path

ROOT = Path("outputs/matched-v1")
parser = argparse.ArgumentParser()
parser.add_argument("mode", choices=["replay", "matched", "collect"])
parser.add_argument("tag")
parser.add_argument("models", nargs="*")
parser.add_argument("--batch", type=int, default=10)
parser.add_argument("--pilot", action="store_true")
parser.add_argument("--historical", action="store_true")
parser.add_argument("--seed", type=int)
args = parser.parse_args()
out = ROOT / args.tag
# Each model gets a new exclusive subdirectory. Replicates can finish separately.
out.mkdir(exist_ok=args.mode == "matched" and args.tag == "control-eval")
sys.argv = [
    "scripts/rollout.py",
    "--policy_type",
    "lerobot-act",
    "--policy_checkpoint_path",
    "unused",
    "--headless",
    "--enable_cameras",
    "--device",
    "cuda",
]
import rollout as course  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from simulator.utils.scene_factors import env_prims, light_values  # noqa: E402

CUPS = ("blue_cup", "pink_cup")
CAMERAS = ("front", "wrist")


def make(task, seed, n, fixed=False):
    task = course.resolve_task(task)
    cfg = course.parse_env_cfg(task, device="cuda", num_envs=n)
    cfg.seed = seed
    cfg.use_joint_position_actions()
    grade = cfg.terminations.success
    cfg.terminations.success = cfg.terminations.time_out = cfg.recorders = None
    if fixed:
        for i in range(3):
            setattr(cfg.events, f"domain_randomize_{i}", None)
    cfg.observations.policy.front = cfg.observations.policy.wrist = None
    env = course.gym.make(task, cfg=cfg).unwrapped
    for _ in range(20):
        course.simulation_app.update()
    assert abs(env.step_dt - 1 / 60) < 1e-9 and cfg.decimation == 1
    assert list(env.scene["robot"].data.joint_names) == list(course.FRANKA_JOINT_NAMES)
    print(
        "SIM_READY",
        task,
        env.num_envs,
        env.scene["robot"].data.joint_names,
        env.scene["robot"].data.joint_damping[0],
        env.scene["robot"].data.joint_stiffness[0],
    )
    return env, grade


def step(env, action, render=False):
    env.cfg.sim.render_interval = 1 if render else 10000000
    env.step(action)


def observation(env, refresh=False):
    if refresh:
        env.sim.forward()
        for _ in range(4):
            env.sim.render()
    result = {"joint_pos": env.scene["robot"].data.joint_pos.clone()}
    for name in CAMERAS:
        camera = env.scene[name]
        if refresh:
            camera.update(0.0, force_recompute=True)
        result[name] = camera.data.output["rgb"][..., :3].clone()
    result["task_description"] = [
        env.cfg.task_text(env, i) for i in range(env.num_envs)
    ]
    return result


def restore(env, scenes):
    env.reset()
    env.object_reference_forms = [row["form"] for row in scenes]
    for cup in CUPS:
        asset = env.scene[cup]
        root = asset.data.default_root_state.clone()
        root[:, :7] = root.new_tensor([s[cup[:-4]] + s["cup_wxyz"] for s in scenes])
        root[:, :3] += env.scene.env_origins
        root[:, 7:] = 0.0
        asset.write_root_state_to_sim(root)
    for prim, s in zip(
        env_prims(env.scene, "rect_light", range(env.num_envs)), scenes, strict=True
    ):
        for k, v in (
            ("intensity", s["intensity"]),
            ("color", tuple(s["rgb"])),
            ("enableColorTemperature", True),
            ("colorTemperature", s["kelvin"]),
        ):
            prim.GetAttribute("inputs:" + k).Set(v)
    env.scene.write_data_to_sim()
    env.sim.forward()
    env.scene.update(dt=0.0)


def state(env, actions, hit):
    robot = env.scene["robot"].data
    origin = env.scene.env_origins
    hand = robot.body_pos_w[:, robot.body_names.index("panda_hand")] - origin
    return torch.cat(
        [
            actions,
            robot.joint_pos,
            hand,
            *[env.scene[k].data.root_pos_w - origin for k in CUPS],
            hit.float().unsqueeze(1),
            env.scene["blue_cup"].data.root_quat_w,
            env.scene["blue_cup"].data.root_lin_vel_w,
        ],
        dim=1,
    )


def load_act(path):
    import shutil
    from tempfile import TemporaryDirectory

    # The course compatibility shim rewrites config.json. Never let it mutate the original.
    with TemporaryDirectory(dir=out) as temp:
        copy = shutil.copytree(path, Path(temp) / "checkpoint")
        return course.LeRobotSyncPolicy(
            "act", str(copy), {key: (480, 640) for key in CAMERAS}, None, "cuda"
        )


def act_step(policy, obs):
    # Slice first to avoid copying the whole camera batch once for each environment.
    host = {k: v.cpu() if isinstance(v, torch.Tensor) else v for k, v in obs.items()}
    items = []
    for i in range(len(host["joint_pos"])):
        one = {k: v[i : i + 1] for k, v in host.items()}
        raw = policy._build_raw_observation(one, 0)
        items.append(policy._prepare_observation(raw))
    batch = policy._collate_observations(items)
    first = policy._predict_lerobot_actions(batch)
    queue = policy.policy._action_queue
    assert len(queue) == 23
    actions = torch.stack(
        [first] + [policy.postprocessor(queue.popleft()) for _ in range(23)]
    )
    if not getattr(policy, "checked", False):
        ref = policy.get_action(obs).cuda()
        actual = torch.stack([ref] + [policy.postprocessor(v) for v in queue])
        print("QUEUE_PARITY", float((actual - actions).abs().max()))
        torch.testing.assert_close(actions, actual, atol=1e-6, rtol=1e-6)
        policy.reset()
        policy.checked = True
    return actions


def replay(label):
    from simulator.datagen.state_machine.cup_stacking import CupStackingStateMachine
    from PIL import Image

    base = label == "baseline"
    seed = 1701 if base else 1702
    task = "HCIS-CupStacking-" + ("" if base else "BroaderPoses-") + "SingleArm-v0"
    env, grade = make(task, seed, 3)
    machine = CupStackingStateMachine()
    machine.setup(env)
    env.reset()
    robot = env.scene["robot"]
    damping = robot.data.joint_damping.clone()
    yaw_state = torch.cuda.get_rng_state()
    scenes = []
    for i, light in enumerate(light_values(env.scene, "rect_light", range(3))):
        pos = [
            (env.scene[cup].data.root_pos_w - env.scene.env_origins)[i].tolist()
            for cup in CUPS
        ]
        scenes.append(
            dict(
                blue=pos[0],
                pink=pos[1],
                cup_wxyz=[1.0, 0.0, 0.0, 0.0],
                form=env.object_reference_forms[i],
                intensity=light[0],
                kelvin=light[1],
                rgb=[0.75] * 3,
            )
        )
    print("RECONSTRUCT", scenes)
    (out / "reset.json").write_text(course._json.dumps(scenes, indent=2))
    slots = [0, 2] if base else [1]
    demos = [np.load(ROOT / "audit" / f"{label}-{i}.npz") for i in range(len(slots))]
    actions = torch.as_tensor(
        np.stack([d["action"] for d in demos], 1), device=env.device
    )
    models = [("recorded", None), ("recorded-default", None)]
    for v in (label, label + "-10k"):
        models.append(
            (v, load_act(Path(f"outputs/train/{v}/checkpoints/last/pretrained_model")))
        )
    models.extend([(name + "-default", p) for name, p in models[2:4]])
    models.extend([(name + "-cold", p) for name, p in models[2:4]])
    for name, policy in models:
        restore(env, scenes)
        machine.reset()
        cold = name.endswith("-cold")
        torch.cuda.set_rng_state(yaw_state)
        robot.write_joint_damping_to_sim(damping)
        for _ in range(0 if cold else 5):
            step(env, machine.get_action(env), True)
            machine.advance()
        start = observation(env, True)
        print(
            "CHECK",
            name,
            "q max difference",
            np.abs(
                start["joint_pos"][slots].cpu().numpy()
                - np.stack([d["state"][0] for d in demos])
            ).max(),
        )
        print(
            "POSE",
            (env.scene["blue_cup"].data.root_pos_w - env.scene.env_origins)[slots],
            "recorded after action",
            [d["blue"][0] for d in demos],
        )
        np.save(out / f"{name}-initial.npy", start["joint_pos"][slots].cpu().numpy())
        if name.endswith("-default"):
            robot.write_joint_damping_to_sim(damping)
        if policy:
            policy.reset()
        print("DAMPING", name, robot.data.joint_damping[0])
        trace = []
        for t in range((1200 if cold else 1195) if policy else 595):
            if t % 24 == 0:
                obs = observation(env) if t else start
                if policy:
                    chunk = act_step(policy, obs)
                if t in (0, 120, 240, 288, 360, 504, 552, 576, 1176):
                    for key in CAMERAS:
                        Image.fromarray(obs[key][slots[0]].cpu().numpy()).save(
                            out / f"{name}-{key}-{t}.png"
                        )
            if policy:
                a = chunk[t % 24]
            else:
                a = actions[t, :1].expand(3, -1).clone()
                a[slots] = actions[t]
            step(env, a, t % 24 >= 20)
            trace.append(state(env, a, grade.func(env, **grade.params)))
        data = torch.stack(trace).cpu().numpy()[:, slots]
        print(
            "REPLAY",
            name,
            data.shape,
            "hits",
            data[:, :, 26].max(0),
            "z max",
            data[40:, :, 22].max(0),
            "gripper min",
            data[:, :, 7].min(0),
        )
        np.save(out / f"{name}.npy", data)
    return env


def main():
    with torch.inference_mode():
        if args.mode == "replay":
            env = replay(args.models[0])
        else:
            from importlib import import_module

            env = import_module("experiments.matched." + args.mode).run(
                sys.modules[__name__]
            )
        env.close()
        print("FINISHED", args.tag)
    course.simulation_app.close()


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        os._exit(1)
