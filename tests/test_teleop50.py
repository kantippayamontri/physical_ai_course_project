from types import SimpleNamespace

import pytest


@pytest.mark.parametrize(
    "origin,blue,pink,expected_x,expected_y",
    [
        ((8.95, 6.52), "LL", None, (-0.14, -0.06), (-0.13, -0.05)),
        ((8.90, 6.48), "UR", "LL", (0.01, 0.09), (0.01, 0.09)),
        ((8.90, 6.48), "UL", "LL", (-0.09, -0.01), (0.01, 0.09)),
        ((8.90, 6.48), "LR", "LL", (0.01, 0.09), (-0.09, -0.01)),
    ],
)
def test_targeted_reset_uses_relative_offsets_and_preserves_other_parameters(
    origin, blue, pink, expected_x, expected_y
):
    from experiments.teleop50_record import target_starts

    pink_defaults = {"x": (0.02, 0.05), "y": (0.02, 0.05), "z": (0.0, 0.0)}
    poses = {"blue_cup": {"z": (0.0, 0.0)}, "pink_cup": pink_defaults.copy()}
    params = {"pose_ranges": poses, "min_distance": 0.11}
    scene = SimpleNamespace(
        blue_cup=SimpleNamespace(init_state=SimpleNamespace(pos=(*origin, 1.0))),
        pink_cup=SimpleNamespace(init_state=SimpleNamespace(pos=(9.10, 6.48, 1.0))),
    )
    cfg = SimpleNamespace(scene=scene, events=SimpleNamespace(domain_randomize_0=SimpleNamespace(params=params)))
    target_starts(cfg, blue, pink)
    assert poses["blue_cup"]["x"] == pytest.approx(expected_x)
    assert poses["blue_cup"]["y"] == pytest.approx(expected_y)
    if pink:
        assert poses["pink_cup"]["x"] == pytest.approx((-0.09, -0.01))
        assert poses["pink_cup"]["y"] == pytest.approx((-0.09, -0.01))
    else:
        assert poses["pink_cup"] == pink_defaults
    assert poses["blue_cup"]["z"] == (0.0, 0.0)
    assert params["min_distance"] == 0.11


def make_attempt_rows(tmp_path):
    import json

    rows = []
    for group, count in [("baseline", 13), ("broader", 23)]:
        for number in range(1, count + 1):
            raw = tmp_path / f"teleop50-{group}-{number:04d}"
            (raw / "meta").mkdir(parents=True)
            (raw / "meta/info.json").write_text(json.dumps({"total_episodes": 1}))
            rows.append({
                "dataset": group, "attempt_id": str(number), "status": "accepted", "raw_path": str(raw),
                "digest": f"{group}-{number}", "graded_pose_seen": "1", "graded_final_pose": "1",
            })
    return rows


def test_source_order_is_stable_across_retries_and_keeps_pilot_once(tmp_path):
    from experiments.collection_parts import keyboard_sources

    rows = make_attempt_rows(tmp_path)
    rows.append({"dataset": "baseline", "status": "rejected", "attempt_id": "40"})
    sources = keyboard_sources(rows[::-1], tmp_path)
    assert sources == keyboard_sources(rows, tmp_path)
    assert [p.name for p in sources["baseline"][:2]] == ["cup-baseline", "teleop50-baseline-0001"]
    assert [p.name for p in sources["broader"][:3]] == ["cup-broader", "cup-teleop-targeted-01", "teleop50-broader-0001"]
    assert len(sources["baseline"]) == 14 and len(sources["broader"]) == 25


@pytest.mark.parametrize("problem", ["duplicate path", "duplicate digest", "incomplete", "false save", "short count"])
def test_ineligible_recordings_cannot_enter_a_50_episode_merge(tmp_path, problem):
    from pathlib import Path
    from experiments.collection_parts import keyboard_sources

    rows = make_attempt_rows(tmp_path)
    if problem == "duplicate path":
        rows[-1]["raw_path"] = str(tmp_path / "cup-teleop-targeted-01")
    elif problem == "duplicate digest":
        rows[-1]["digest"] = rows[0]["digest"]
    elif problem == "incomplete":
        (Path(rows[-1]["raw_path"]) / "meta/info.json").unlink()
    elif problem == "false save":
        rows[-1]["graded_final_pose"] = "0"
    else:
        rows.pop()
    with pytest.raises(ValueError):
        keyboard_sources(rows, tmp_path)


def test_neutral_keyboard_holds_one_arm_target_and_allows_release():
    import numpy as np
    from experiments.teleop50_record import IdleJointHold

    class Keyboard:
        def get_device_state(self):
            self.n += 1
            return np.array([self.n] * 7 + [self._delta_action[6]], dtype=float)

        def reset(self):
            pass

    class Terminal(IdleJointHold, Keyboard):
        pass

    device = Terminal()
    device.n = 0
    last_target = object()
    device._target_pos_b = last_target
    device._delta_action = np.array([0.] * 6 + [-1.])
    device._delta_smoothed = np.ones(6)
    device.held = "W"
    device.get_device_state()
    device.held = ""
    pos = device.get_device_state()
    device._delta_action[-1] = 1
    opened = device.get_device_state()
    assert np.array_equal(opened[:7], pos[:7]) and opened[-1] == 1 and pos[-1] == -1
    assert device._target_pos_b is last_target
    device.held = "D"
    assert device.get_device_state()[0] != pos[0]
    device.held = ""
    pos = device.get_device_state()
    device.reset()
    assert device.get_device_state()[0] != pos[0]


def test_merge_checks_missing_video_even_with_python_optimization(tmp_path):
    import json
    import subprocess
    import sys

    import pyarrow as pa
    import pyarrow.parquet as pq

    (tmp_path / "meta").mkdir()
    (tmp_path / "meta/info.json").write_text(json.dumps({"total_episodes": 1, "total_frames": 1, "fps": 60}))
    (tmp_path / "data").mkdir()
    pq.write_table(pa.table({
        "index": [0], "episode_index": [0], "frame_index": [0], "observation.state": [[0.] * 9],
        "action": [[0.] * 8], "object_position.blue_cup": [[0.] * 3], "object_position.pink_cup": [[0.] * 3],
    }), tmp_path / "data/one.parquet")
    script = """\
from pathlib import Path
import sys
from experiments.collection_parts import episode_rows

episode_rows(Path(sys.argv[1]))
"""
    run = subprocess.run([sys.executable, "-O", "-c", script, str(tmp_path)], capture_output=True, text=True)
    assert run.returncode != 0 and "front" in run.stderr
