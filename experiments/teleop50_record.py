"""Drive the course Franka keyboard recorder from a terminal in specified cup-start cells."""

import argparse
import json
import math
import runpy
import signal
import sys
from pathlib import Path
from types import SimpleNamespace


CELLS = ("LL", "LR", "UL", "UR")


class IdleJointHold:
    """Latch one course-generated joint target while the operator releases the motion keys."""

    _idle_action = None

    def get_device_state(self):
        if self.held:
            self._idle_action = None
            return super().get_device_state()
        if self._idle_action is None:
            self._idle_action = super().get_device_state()
            # Finish the stroke without carrying key velocity into the next one.
            # The course controller retains the operator's chosen hand orientation.
            self._delta_smoothed.fill(0)
        action = self._idle_action.copy()
        action[-1] = self._delta_action[6]
        return action

    def reset(self):
        self._idle_action = None
        super().reset()


def target_starts(cfg, blue_cell, pink_cell=None):
    """Convert the verification grid in metres to offsets from each task asset."""
    ranges = cfg.events.domain_randomize_0.params["pose_ranges"]
    for obj, cell, split_x in (("blue_cup", blue_cell, 8.90), ("pink_cup", pink_cell, 9.10)):
        if cell is None:
            continue
        origin = getattr(cfg.scene, obj).init_state.pos
        center_x = split_x + (0.05 if cell[1] == "R" else -0.05) - origin[0]
        center_y = 6.48 + (0.05 if cell[0] == "U" else -0.05) - origin[1]
        ranges[obj].update(x=(center_x - 0.04, center_x + 0.04), y=(center_y - 0.04, center_y + 0.04))


def run():
    parser = argparse.ArgumentParser(description=__doc__, add_help=False, allow_abbrev=False)
    parser.add_argument("--blue-cell", choices=CELLS, required=True)
    parser.add_argument("--pink-cell", choices=CELLS)
    cells, sys.argv[1:] = parser.parse_known_args()
    teleop = runpy.run_path(str(Path.cwd() / "scripts/teleop.py"))
    import carb
    from isaaclab.utils.math import quat_apply
    from leisaac.devices.device_base import Device
    import simulator.devices as devices

    original_parse = teleop["parse_env_cfg"]

    def target_cells(*args, **kwargs):
        cfg = original_parse(*args, **kwargs)
        target_starts(cfg, cells.blue_cell, cells.pink_cell)
        return cfg

    class TerminalKeyboard(IdleJointHold, devices.FrankaKeyboard):
        def __init__(self, env, sensitivity):
            # Attach input to the terminal in the headless app. FrankaKeyboard
            # still interprets each key and computes the robot action.
            original_init = Device.__init__

            def terminal_input(device, environment, device_type):
                device.env = environment
                device.device_type = device_type
                device._started = False
                device._reset_state = False
                device._additional_callbacks = {}

            Device.__init__ = terminal_input
            try:
                self._create_table()
                super().__init__(env, sensitivity=sensitivity, frame="base", max_pos_lead=0.06)
                self._ik.cfg.ik_params["lambda_val"] = 0.18
            finally:
                Device.__init__ = original_init
            self.remaining = 0
            self.held = ""
            self.reset_after_step = False
            self.total_actions = 0

        def _create_table(self):
            from prettytable import PrettyTable
            self._display_controls_table = PrettyTable(["Key", "Description"])

        def display_controls(self):
            print("Type keys and a step count. B starts, . holds, M closes, C opens, R discards, N saves.", flush=True)
            print("Neutral keys hold the arm. Base-frame keyboard uses 0.06 m lead and 0.18 IK damping.", flush=True)

        def event(self, key, pressed=True):
            kind = carb.input.KeyboardEventType.KEY_PRESS if pressed else carb.input.KeyboardEventType.KEY_RELEASE
            self._on_keyboard_event(SimpleNamespace(type=kind, input=SimpleNamespace(name=key)))

        def report(self):
            def row(vector):
                return [round(float(n), 5) for n in vector.tolist()]

            data = self.robot_asset.data
            blue = self.env.scene["blue_cup"].data
            pink = self.env.scene["pink_cup"].data
            offset = blue.root_pos_w[0] - pink.root_pos_w[0]
            target = self._target_pos_b
            return dict(
                steps=self.total_actions,
                hand=row(data.body_pos_w[0, self._body_idx]),
                quat=row(data.body_quat_w[0, self._body_idx]),
                requested_hand=(row((data.root_pos_w + quat_apply(data.root_quat_w, target))[0])
                                if target is not None else None),
                fingers=row(data.joint_pos[0, -2:]),
                blue=row(blue.root_pos_w[0]),
                pink=row(pink.root_pos_w[0]),
                gap=row(offset),
                blue_speed=round(math.dist(row(blue.root_lin_vel_w[0]), (0.0, 0.0, 0.0)), 5),
            )

        def advance(self):
            if self.remaining == 0:
                for key in self.held:
                    self.event(key, False)
                self.held = ""
                if self.reset_after_step:
                    self.reset()
                    self.event("C")
                    self.reset_after_step = False
                while self.remaining == 0:
                    state = self.report()
                    print("TELEOP " + json.dumps(state), flush=True)
                    line = sys.stdin.readline()
                    if not line or line.strip() == "exit":
                        signal.raise_signal(signal.SIGINT)
                        return None
                    values = line.upper().split()
                    if not values:
                        continue
                    print("KEY " + " ".join(values), flush=True)
                    keys = values[0]
                    if keys in ("R", "N"):
                        x, y, z = state["gap"]
                        if keys == "N" and not (
                            abs(x) <= 0.02 and abs(y) <= 0.02 and 0.08 <= z <= 0.10
                            and state["blue_speed"] < 0.02 and self._delta_action[6] > 0
                        ):
                            print("Save skipped: the settled stack criterion is unmet.", flush=True)
                            continue
                        self.event(keys)
                        self.reset_after_step = True
                        return super().advance()
                    try:
                        steps = int(values[1]) if len(values) > 1 else 1
                    except ValueError:
                        continue
                    if not 1 <= steps <= 180 or any(k not in set(self._POSE_KEY_DELTAS) | set(".BCM") for k in keys):
                        print("Enter keys followed by a step count between 1 and 180.", flush=True)
                        continue
                    if not self.started and "B" not in keys:
                        print("Press B to start control.", flush=True)
                        continue
                    for key in keys.replace(".", ""):
                        self.event(key)
                    self.held = "".join(key for key in keys if key in self._POSE_KEY_DELTAS)
                    self.remaining = steps
            self.remaining -= 1
            self.total_actions += 1
            return super().advance()

    devices.FrankaKeyboard = TerminalKeyboard
    teleop["main"].__globals__["parse_env_cfg"] = target_cells
    teleop["main"]()


if __name__ == "__main__":
    run()
