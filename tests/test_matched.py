"""Small checks for the local supplementary protocol. No simulator required."""

import math
import random

import numpy as np
import pytest

from experiments.matched.audit import grid
from experiments.matched.collect import proposals
from experiments.matched.freeze import locked
from experiments.matched.metrics import coverage, entropy, paired, stages, wilson


def test_frozen_grid_and_sampler():
    scenes = locked()
    assert len({s["id"] for s in scenes}) == 100
    assert min(math.dist(s["blue"], s["pink"]) for s in scenes) >= 0.11
    counts = np.array([[4, 8, 1, 11], [1, 11, 7, 7]])
    for target in (True, False):
        pos = proposals(random.Random(1), counts, 24, target)
        assert np.linalg.norm(pos[:, 0] - pos[:, 1], axis=1).min() >= 0.11
        cells = grid(pos[:, :, :2])
        assert (cells >= 0).all()
        if target:
            assert tuple(cells[0]) == (2, 0)
    marginal, joint = coverage([[8.81, 6.4, 9.01, 6.4], [9.01, 6.45, 9.1, 6.4]])
    assert marginal.sum() == 3 and joint.sum() == 1


def test_statistics_and_pair_order():
    assert entropy([2, 2, 2, 2]) == pytest.approx(1.0)
    assert entropy([3, 0, 0, 0]) == 0.0
    assert wilson(0, 0) == (None, None)
    assert wilson(0, 100)[1] == pytest.approx(0.03699, abs=0.0001)
    r = paired([0] * 6 + [1, 0], [1] * 7 + [0])
    assert r["both"] == r["neither"] == 1 and r["gained"] == 6 and r["lost"] == 0
    assert r["exact_p"] == 0.03125 and r["difference_pp"] == 75
    assert paired([1], [1])["exact_p"] is None


def test_first_hit_is_independent_of_final_hold():
    trace = np.zeros((1200, 34))
    trace[:, 7] = 1
    trace[:, 15:17] = 0.04
    trace[300, 26] = 1
    result = stages(trace)
    assert (
        result["completion_s"] == 301 / 60
        and result["success"]
        and not result["stable"]
    )
    trace[-60:, 26] = 1
    assert stages(trace)["stable"]


def test_failure_hierarchy_and_supplementary_loss():
    from experiments.matched.metrics import FAILURES

    z = np.zeros((1200, 34))
    z[:, 7] = 1
    z[:, 23] = 0.2
    assert stages(z)["category"] == FAILURES[5]
    z[150:500, 7] = -1
    assert stages(z)["category"] == FAILURES[0]
    z[150:500, 15:17] = 0.022
    z[150:500, 19] = 0.09
    assert stages(z)["category"] == FAILURES[1]
    z[230:310, [19, 22]] += 0.1
    assert stages(z)["category"] == FAILURES[2]
    z[270:, [17, 20]] = 0.18
    assert stages(z)["category"] == FAILURES[3]
    z[480:520, 26] = 1
    result = stages(z)
    assert result["category"] == FAILURES[4]
    assert result["pre_release_hit"] and result["placement"] and result["success"]
    z[:, 26] = 0
    z[-10:, 26] = 1
    assert stages(z)["category"] == FAILURES[5]  # late hit, no observable loss


def test_held_out_outlier_is_excluded_from_preprocessing_and_clamping():
    from experiments.matched.ridge import validate

    x = np.array([[1.0], [2.0], [3.0], [99.0]])
    y = np.broadcast_to(x[:, None, :], (4, 595, 8)).copy()
    held = validate(x, y, [0])[-1]
    scale = np.std(x[:3])
    prediction = 2.0 + 3.5 * (3 * scale) / 3.15
    assert held["mae"] == pytest.approx(99 - prediction)
    assert held["clamped_mae"] == pytest.approx(96)


def test_release_download_checks_hash_and_never_overwrites(monkeypatch, tmp_path):
    import hashlib
    from io import BytesIO
    from zipfile import ZipFile

    from experiments.matched.download import destination, fetch

    monkeypatch.chdir(tmp_path)
    archive = BytesIO()
    with ZipFile(archive, "w") as z:
        z.writestr("outputs/evidence/score.csv", b"score\n1\n")
    content = archive.getvalue()
    monkeypatch.setattr(
        "experiments.matched.download.urlopen", lambda *a, **kw: BytesIO(content)
    )
    zip_path = tmp_path / "outputs/release.zip"
    entry = {"paths": ["outputs/release.zip"], "sha256": "0" * 64}
    with pytest.raises(ValueError, match="SHA-256"):
        fetch("https://example.org/release.zip", entry)
    assert not zip_path.exists()
    entry["sha256"] = hashlib.sha256(content).hexdigest()
    fetch("https://example.org/release.zip", entry)
    result = tmp_path / "outputs/evidence/score.csv"
    assert result.read_bytes() == b"score\n1\n"
    result.write_bytes(b"preserve")
    with pytest.raises(FileExistsError):
        fetch("https://example.org/release.zip", entry)
    assert result.read_bytes() == b"preserve"
    (tmp_path / "outputs/link").symlink_to(tmp_path, target_is_directory=True)
    for unsafe in ("outputs/../escape", "/etc/escape", "outputs/link/escape"):
        with pytest.raises(ValueError, match="Unsafe"):
            destination(unsafe, {"outputs"})
