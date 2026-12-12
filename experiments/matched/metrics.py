"""Descriptive pose measures and fixed paired endpoints. Lengths in metres."""

import math
from statistics import NormalDist

import numpy as np

from .audit import grid

REGIONS = ("LL", "LR", "UL", "UR")
FAILURES = (
    "missed grasp",
    "failed lift",
    "dropped in transit",
    "incorrect placement",
    "unstable after release",
    "other or indeterminate",
)


def wilson(k, n):
    if not n:
        return None, None
    z = NormalDist().inv_cdf(0.975)
    p = k / n
    center = p + z**2 / (2 * n)
    half = z * math.sqrt((p * (1 - p) + z**2 / (4 * n)) / n)
    return max(0.0, (center - half) / (1 + z**2 / n)), min(
        1.0, (center + half) / (1 + z**2 / n)
    )


def paired(a, b):
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    assert a.ndim == 1 and a.shape == b.shape and len(a)
    gained, lost = int((~a & b).sum()), int((a & ~b).sum())
    n = gained + lost
    lower = sum(math.comb(n, i) for i in range(min(gained, lost) + 1))
    return dict(
        trials=len(a),
        both=int((a & b).sum()),
        gained=gained,
        lost=lost,
        neither=int((~a & ~b).sum()),
        difference_pp=100 * (gained - lost) / len(a),
        exact_p=min(1.0, 2 * lower / (2**n)) if n else None,
    )


def entropy(counts):
    x = np.ravel(counts)
    p = x[x > 0] / x.sum()
    return float(-(p * np.log(p)).sum() / np.log(len(x))) if len(p) else None


def coverage(x):
    cells = grid(x)
    marginal = np.array([np.bincount(c[c >= 0], minlength=4) for c in cells.T])
    joint = np.zeros((4, 4), int)
    valid = cells[(cells >= 0).all(1)]
    np.add.at(joint, tuple(valid.T), 1)
    return marginal, joint


def relative(x):
    difference = x[:, 2:] - x[:, :2]
    return np.column_stack(
        (
            difference,
            np.linalg.norm(difference, axis=1),
            np.rad2deg(np.arctan2(difference[:, 1], difference[:, 0])),
        )
    )


def first(mask, length=1):
    if length == 1:
        index = np.flatnonzero(mask)
    else:
        index = np.flatnonzero(np.convolve(mask, np.ones(length), "valid") == length)
    return int(index[0]) if len(index) else None


def stages(trace):
    """Mutually exclusive end states plus non-exclusive trajectory landmarks."""
    blue, pink = trace[:, 20:23], trace[:, 23:26]
    hand = trace[:, 17:20] - blue
    dz = blue[:, 2] - np.median(blue[30:60, 2])
    dist = np.linalg.norm((blue - pink)[:, :2], axis=1)
    close = trace[:, 7] < 0
    width = trace[:, 15:17].sum(1)
    time = np.arange(len(trace))
    hit = trace[:, 26] > 0.5
    t_hit = first(hit)
    near = (
        (np.linalg.norm(hand[:, :2], axis=1) <= 0.035)
        & (hand[:, 2] >= 0.04)
        & (hand[:, 2] <= 0.14)
    )
    held = close & near & (width >= 0.025) & (width <= 0.07)
    grasp = first(held, 6)
    lift = (
        first(held & (time >= grasp) & (dz >= 0.06), 3) if grasp is not None else None
    )
    transport = (
        first((time >= lift) & (dz >= 0.06) & (dist <= 0.05) & held)
        if lift is not None
        else None
    )
    release = first((time > grasp) & ~close) if grasp is not None else None
    place = (
        transport is not None
        and release is not None
        and release >= transport
        and hit[release:].any()
    )
    free = ~close & (width >= 0.07)
    stable = bool(np.all(hit[-60:] & free[-60:]))
    if stable:
        category = "sustained"
    elif t_hit is not None:
        category = (
            FAILURES[4]
            if release is not None and (~hit[max(release, t_hit) :]).any()
            else FAILURES[5]
        )
    elif not close.any():
        category = FAILURES[5]
    elif grasp is None:
        category = FAILURES[0]
    elif lift is None:
        category = FAILURES[1]
    elif transport is None and (dz[lift:release] < 0.04).any():
        category = FAILURES[2]
    elif release is not None:
        category = FAILURES[3]
    else:
        category = FAILURES[5]
    return dict(
        ever_closed=int(close.any()),
        grasp=int(grasp is not None),
        lift=int(lift is not None),
        transport=int(transport is not None),
        placement=int(place),
        success=int(t_hit is not None),
        stable=int(stable),
        category=category,
        grasp_step=grasp,
        lift_step=lift,
        transport_step=transport,
        release_step=release,
        completion_s=None if t_hit is None else (t_hit + 1) / 60,
        pre_release_hit=int(t_hit is not None and close[t_hit]),
        max_lift_m=float(np.max(dz[60:])),
        min_separation_m=float(dist.min()),
    )
