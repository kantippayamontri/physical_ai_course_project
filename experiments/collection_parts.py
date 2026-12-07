"""Validate camera recordings and assemble independent cup-stacking datasets."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import av
import numpy as np
import pyarrow.parquet as pq


def keyboard_sources(rows, root):
    """Select unique accepted shards and keep the original episode ordering."""
    sources = {"baseline": [root / "cup-baseline"], "broader": [root / "cup-broader", root / "cup-teleop-targeted-01"]}
    digests = set()
    seen = set()
    accepted = sorted((r for r in rows if r["status"] == "accepted"), key=lambda r: int(r["attempt_id"]))
    for row in accepted:
        group = row["dataset"]
        path = Path(row["raw_path"])
        expected = root / f"teleop50-{group}-{int(row['attempt_id']):04d}"
        if group not in sources or path.resolve() != expected.resolve() or path.resolve() in seen:
            raise ValueError(f"Unexpected or duplicate recording {path}")
        if not row["digest"] or row["digest"] in digests:
            raise ValueError(f"Duplicate or missing episode digest for {path}")
        info = path / "meta/info.json"
        if not info.is_file() or json.loads(info.read_text())["total_episodes"] != 1:
            raise ValueError(f"Incomplete recording {path}")
        if row["graded_pose_seen"] != "1" or row["graded_final_pose"] != "1":
            raise ValueError(f"Recording did not finish stacked: {path}")
        sources[group].append(path)
        digests.add(row["digest"])
        seen.add(path.resolve())
    if len(sources["baseline"]) != 14 or len(sources["broader"]) != 25:
        raise ValueError("Expected 13 new baseline and 23 new broader recordings")
    return sources


def episode_rows(root):
    """Check the recorded trajectories, hash their contents and count their video frames."""
    info = json.loads((root / "meta/info.json").read_text())
    arrays = ["action", "object_position.blue_cup", "object_position.pink_cup"]
    table = pq.read_table(root / "data", columns=["index", "episode_index", "frame_index", "observation.state", *arrays])
    table = table.to_pandas().sort_values("index")
    if info["fps"] != 60 or not np.array_equal(table["index"], np.arange(info["total_frames"])):
        raise ValueError(f"{root}: expected 60 FPS and contiguous global frame indices")
    result = []
    for index, ep in table.groupby("episode_index"):
        if index != len(result) or not np.array_equal(ep.frame_index, np.arange(len(ep))):
            raise ValueError(f"{root}: noncontiguous frame or episode index at episode {index}")
        digest = hashlib.sha256()
        for name, width in zip([*arrays, "observation.state"], (8, 3, 3, 9), strict=True):
            values = np.asarray(np.stack(ep[name]), dtype="<f4")
            if values.shape != (len(ep), width) or not np.isfinite(values).all():
                raise ValueError(f"{root}: invalid {name} in episode {index}")
            if name in arrays:
                digest.update(values.tobytes())
        result.append((len(ep), digest.hexdigest()))
    if len(result) != info["total_episodes"]:
        raise ValueError(f"{root}: the episode count differs from its metadata")
    for camera in ("front", "wrist"):
        n = 0
        for video in sorted((root / "videos" / f"observation.images.{camera}").glob("chunk-*/*.mp4")):
            with av.open(str(video)) as container:
                stream = container.streams.video[0]
                if (stream.width, stream.height, stream.average_rate) != (640, 480, 60):
                    raise ValueError(f"{video}: expected 640x480 at 60 FPS")
                n += sum(1 for _ in container.decode(stream))
        if n != len(table):
            raise ValueError(f"{root}: {camera} decoded {n} frames for {len(table)} recorded actions")
    return result


def check_episode_boundaries(parts, merged, lengths):
    import torch

    offset = 0
    for part, episodes in zip(parts, lengths, strict=True):
        pos = 0
        for size in episodes:
            for index in (pos, pos + size - 1):
                src, dst = part[index], merged[offset + index]
                if src["task"] != dst["task"]:
                    raise ValueError(f"{part.repo_id}: task text changed at frame {index}")
                for key in ("action", "observation.state", "observation.images.front", "observation.images.wrist"):
                    if not torch.equal(src[key], dst[key]):
                        raise ValueError(f"{part.repo_id}: merged {key} differs at frame {index}")
            pos += size
        if pos != len(part):
            raise ValueError(f"{part.repo_id}: episode lengths do not sum to its frame count")
        offset += pos
    if offset != len(merged):
        raise ValueError("Merged frame count differs from the sum of source frame counts")


def assemble_keyboard_group(group, roots, recorded, all_digests):
    """Stage, verify and install one 50-episode dataset. Return its source map."""
    from lerobot.datasets.dataset_tools import merge_datasets
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    mapping = []
    target = roots[0].with_name(f"cup-{group}-50")
    repo = f"m1461023/{target.name}"
    lengths = [episode_rows(path) for path in roots]
    if len(lengths[0]) != (37 if group == "baseline" else 26) or any(len(e) != 1 for e in lengths[1:]):
        raise ValueError(f"{group}: original or keyboard source episode count differs from the manifest")
    combined = [episode for part in lengths for episode in part]
    if len(combined) != 50:
        raise ValueError(f"{group}: expected 50 episodes, found {len(combined)}")
    dest_index = 0
    for path, episodes in zip(roots, lengths, strict=True):
        for source_index, (size, digest) in enumerate(episodes):
            if digest in all_digests or recorded.get(path.resolve(), digest) != digest:
                raise ValueError(f"Repeated or modified episode {path}/{source_index}")
            all_digests.add(digest)
            mapping.append((target.name, dest_index, str(path), source_index, size, digest))
            dest_index += 1
    parts = [LeRobotDataset(f"m1461023/{p.name}", root=p) for p in roots]
    with TemporaryDirectory(dir=target.parent) as work:
        if target.exists():
            output = target
            merged = LeRobotDataset(repo, root=output)
        else:
            output = Path(work) / "merged"
            merged = merge_datasets(parts, repo, output)
        if merged.num_episodes != 50 or episode_rows(output) != combined:
            raise ValueError(f"{target}: episode count, frame counts or trajectory digests changed in the merge")
        check_episode_boundaries(parts, merged, [[size for size, _ in part] for part in lengths])
        if output != target:
            output.rename(target)
    print(f"{target}: verified 50 unique episodes and {len(merged)} frames in each camera", flush=True)
    return mapping


def merge_keyboard_50(log):
    with log.open(newline="") as f:
        rows = list(csv.DictReader(f))
    sources = keyboard_sources(rows, Path("datasets/m1461023"))
    recorded = {Path(r["raw_path"]).resolve(): r["digest"] for r in rows if r["status"] == "accepted"}
    all_digests = set()
    mapping = []
    for group, roots in sources.items():
        mapping.extend(assemble_keyboard_group(group, roots, recorded, all_digests))
    dest = log.with_name("sources.csv")
    with TemporaryDirectory(dir=dest.parent) as work:
        temp = Path(work) / dest.name
        with temp.open("w", newline="") as out:
            writer = csv.writer(out)
            writer.writerow(["dataset", "episode", "source_path", "source_episode", "frames", "digest"])
            writer.writerows(mapping)
        temp.replace(dest)


def check_recording(root, log, attempts):
    info = json.loads((root / "meta/info.json").read_text())
    outcomes = re.findall(r"\[Data Usage\](\d+)/\d+ (success|fail)\.", log.read_text())
    assert [int(number) for number, _ in outcomes] == list(range(1, attempts + 1)), log
    assert sum(result == "success" for _, result in outcomes) == info["total_episodes"], root
    tab = pq.read_table(root / "data", columns=["index", "episode_index", "frame_index",
                                                 "observation.state", "action"]).to_pandas().sort_values("index")
    assert np.array_equal(tab["index"], np.arange(info["total_frames"]))
    episodes = tab.groupby("episode_index")
    assert list(episodes.groups) == list(range(info["total_episodes"]))
    for _, group in episodes:
        assert np.array_equal(group["frame_index"], np.arange(len(group)))
    for key, width in [("observation.state", 9), ("action", 8)]:
        values = np.stack(tab[key])
        assert values.shape == (len(tab), width) and np.isfinite(values).all(), key
    for camera in ("front", "wrist"):
        frames = 0
        for video in (root / "videos" / f"observation.images.{camera}").rglob("*.mp4"):
            with av.open(str(video)) as container:
                stream = container.streams.video[0]
                assert (stream.width, stream.height) == (640, 480)
                frames += stream.frames
        assert frames == len(tab), (camera, frames)
    print(f"{root.name}: {attempts} completed attempts, {len(episodes)} saved, {len(tab)} frames per camera")
    return len(tab)


def merge_broader():
    from lerobot.datasets.dataset_tools import merge_datasets
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    repo = "m1461023/cup-broader"
    target = Path("datasets") / repo
    if target.exists():
        raise FileExistsError(target)
    parts = []
    for label, attempts in [("first", 33), ("continuation", 9)]:
        name = f"{repo}-{label}"
        root = Path("datasets") / name
        check_recording(root, Path(f"outputs/logs/collect-broader-{label}.log"), attempts)
        parts.append(LeRobotDataset(name, root=root))
    with TemporaryDirectory(dir=target.parent) as tmp:
        output = Path(tmp) / "merged"
        merged = merge_datasets(parts, repo, output)
        assert merged.num_episodes == sum(p.num_episodes for p in parts)
        assert len(merged) == sum(map(len, parts))
        check_episode_boundaries(parts, merged, [[len(part)] for part in parts])
        output.rename(target)
    print(f"Merged {merged.num_episodes} successful demonstrations into {target}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    check = sub.add_parser("check")
    check.add_argument("dataset", type=Path)
    check.add_argument("log", type=Path)
    check.add_argument("completed_attempts", type=int)
    sub.add_parser("merge")
    keyboard = sub.add_parser("merge-keyboard-50")
    keyboard.add_argument("attempts", type=Path)
    args = parser.parse_args()
    if args.command == "check":
        check_recording(args.dataset, args.log, args.completed_attempts)
    elif args.command == "merge-keyboard-50":
        merge_keyboard_50(args.attempts)
    else:
        merge_broader()
