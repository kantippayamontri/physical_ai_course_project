"""Freeze the public-distribution sample before fitting or evaluating any new model."""

import hashlib
import json
import math
import random
from pathlib import Path

SEED = 618203
GRADER = Path("eval/cup_stacking_eval.py")
FROZEN = Path(__file__).with_name("scenarios.json")
SHA = "5e9afa822474f600885af7c8a79fa6d0b5988bf34450e8aca6e582d06f6b83cf"


def generate(seed, count, prefix):
    assert hashlib.sha256(GRADER.read_bytes()).hexdigest() == SHA
    rng = random.Random(seed)
    lights = random.Random(f"{seed}:rect_light")
    forms = random.Random(f"{seed}:object_references")
    scenes = []
    for i in range(count):
        # The supplied reset draws both cups once and retries the pair at most five times.
        for _attempt in range(6):
            blue, pink = [
                [rng.uniform(x - 0.10, x + 0.10), rng.uniform(6.38, 6.58), 1.0]
                for x in (8.90, 9.10)
            ]
            if math.dist(blue, pink) >= 0.11:
                break
        intensity = lights.uniform(2500, 8000)
        for _ in range(3):
            lights.uniform(0.0, 0.0)
        form = forms.choice(["name", "color"])
        obj = "cup" if form == "name" else "object"
        scenes.append(
            dict(
                id=f"{prefix}{i:03}",
                blue=blue,
                pink=pink,
                cup_wxyz=[1.0, 0.0, 0.0, 0.0],
                rgb=[0.75] * 3,
                intensity=intensity,
                kelvin=lights.uniform(3000, 6500),
                joints=[
                    0.0,
                    -math.pi / 4,
                    0.0,
                    -3 * math.pi / 4,
                    0.0,
                    math.pi / 2,
                    math.pi / 4,
                    0.04,
                    0.04,
                ],
                base_xyz=[9.0, 6.0, 0.9],
                base_wxyz=[0.707, 0.0, 0.0, 0.707],
                initial_velocities=0.0,
                form=form,
                instruction=f"pick up the blue {obj} and place it on the pink {obj}.",
            )
        )
    return dict(seed=seed, grader_sha256=SHA, scenarios=scenes)


def historical():
    scenes = generate(42, 24, "H")["scenarios"]
    for name in ("baseline", "baseline-10k", "broader", "broader-10k"):
        path = Path("outputs/evidence") / name / "rollout.jsonl"
        _, *rows = map(json.loads, path.read_text().splitlines())
        for scene, row in zip(scenes, rows, strict=True):
            f = row["factors"]
            xyz = f["object_position"]
            if name != "baseline":
                assert (
                    scene["blue"] == xyz["blue_cup"]
                    and scene["pink"] == xyz["pink_cup"]
                )
            scene.update(
                blue=xyz["blue_cup"],
                pink=xyz["pink_cup"],
                intensity=f["lighting"]["rect_light"][0],
                kelvin=f["lighting"]["rect_light"][1],
                form="color" if "object" in row["instruction"] else "name",
                instruction=row["instruction"],
            )
    return scenes


def locked():
    payload = FROZEN.read_bytes()
    assert (
        hashlib.sha256(payload).hexdigest()
        == FROZEN.with_suffix(".sha256").read_text().strip()
    )
    doc = json.loads(payload)
    assert doc == generate(SEED, 100, "P")
    return doc["scenarios"]


if __name__ == "__main__":
    with FROZEN.open("x") as f:
        json.dump(generate(SEED, 100, "P"), f, indent=2)
    with FROZEN.with_suffix(".sha256").open("x") as f:
        print(hashlib.sha256(FROZEN.read_bytes()).hexdigest(), file=f)
    assert len({s["id"] for s in locked()}) == 100
