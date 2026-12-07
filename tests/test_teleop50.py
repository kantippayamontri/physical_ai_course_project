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
