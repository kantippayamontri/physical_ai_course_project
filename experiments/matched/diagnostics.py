"""Reconstruct sensor, controller and replay evidence for the ACT audit."""

import numpy as np
from PIL import Image

from .audit import ROOT, EVIDENCE, write_csv
from .metrics import stages


def run(directory):
    directory.mkdir()
    sensors, replays, segments = [], [], []
    for label, n in (("baseline", 2), ("broader", 1)):
        replay = ROOT / ("replay-" + label)
        for i in range(n):
            demo = np.load(ROOT / "audit" / f"{label}-{i}.npz")
            action = demo["action"]
            recorded = np.load(replay / "recorded.npy")[:, i]
            np.testing.assert_array_equal(recorded[:, :8], action)
            errors = [
                np.abs(recorded[:-1, 8:17] - demo["state"][1:]).max(),
                np.abs(recorded[:, 20:23] - demo["blue"]).max(),
                np.abs(recorded[:, 23:26] - demo["pink"]).max(),
            ]
            print(label, i, "max errors", errors)
            assert max(errors) < 1e-5
            modes = ["recorded", "recorded-default"]
            modes += [
                label + suffix + mode
                for suffix in ("", "-10k")
                for mode in ("", "-default", "-cold")
            ]
            for name in modes:
                trace = np.load(replay / (name + ".npy"))[:, i]
                initial = np.load(replay / (name + "-initial.npy"))[i]
                error = float(abs(initial - demo["state"][0]).max())
                if not name.endswith("-cold"):
                    assert error < 1e-6
                trans = (np.flatnonzero(np.diff(np.sign(trace[:, 7]))) + 1).tolist()
                predicted = trace[:595, :8]
                row = dict(
                    dataset=label,
                    episode=i,
                    run=name,
                    initial_joint_max_error=error,
                    replay_joint_max=errors[0],
                    replay_blue_max=errors[1],
                    replay_pink_max=errors[2],
                    transitions=trans,
                    **stages(trace),
                )
                # The archived replay table predates this matched-trial field.
                del row["ever_closed"]
                row["completion_s"] = (
                    (row["completion_s"] + (0 if name.endswith("-cold") else 5 / 60))
                    if row["completion_s"]
                    else None
                )
                replays.append(row)
                if name in (label, label + "-10k"):
                    teacher = np.load(ROOT / "teacher01" / f"{name}-{i}.npy")
                    for key, a in (("teacher", teacher), ("closed", predicted)):
                        for stage, lo, hi in (
                            ("overall", 0, 595),
                            ("approach", 0, 160),
                            ("descend", 160, 235),
                            ("grasp", 235, 255),
                            ("lift", 255, 355),
                            ("transport", 355, 475),
                            ("place", 475, 515),
                            ("withdraw", 515, 595),
                        ):
                            segments.append(
                                dict(
                                    model=name,
                                    episode=i,
                                    feedback=key,
                                    stage=stage,
                                    mae=float(
                                        np.abs(a[lo:hi, :7] - action[lo:hi, :7]).mean()
                                    ),
                                    grip=float(
                                        (
                                            (a[lo:hi, 7] < 0) == (action[lo:hi, 7] < 0)
                                        ).mean()
                                    ),
                                )
                            )
        for model in (label, label + "-10k"):
            root = EVIDENCE / model / "snapshots"
            for camera in ("wrist", "front"):
                for t in range(3, 24):

                    def pixels(index, frame):
                        return np.asarray(
                            Image.open(root / f"trial-{index:03}-{frame}-{camera}.png"),
                            np.int16,
                        )

                    start = pixels(t, "step-0000")
                    last = abs(start - pixels(t - 3, "last-observed")).mean()
                    midway = abs(start - pixels(t - 3, "step-0240")).mean()
                    sensors.append(
                        dict(
                            model=model,
                            camera=camera,
                            trial=t,
                            prior=t - 3,
                            mae_last=last,
                            mae_phase240=midway,
                        )
                    )
    write_csv(directory / "camera.csv", sensors)
    write_csv(directory / "replay.csv", replays)
    write_csv(directory / "segments.csv", segments)


if __name__ == "__main__":
    run(ROOT / "diagnostics")
