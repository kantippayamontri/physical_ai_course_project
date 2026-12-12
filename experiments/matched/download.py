"""Restore the public release into a clean checkout, without Hub credentials."""

import argparse
import hashlib
import json
import os
import shutil
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPException
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

MANIFEST = Path(__file__).with_name("resources.json")
GROUPS = {
    "report": {"report.zip"},
    "analysis": {"report.zip", "traces.zip", "history.zip", "models"},
    "models": {"models"},
    "datasets": {"datasets"},
    "observations": {"openings.zip", "sensors.zip"},
}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def destination(name, roots):
    path = Path(name)
    if (
        not path.parts
        or path.parts[0] not in roots
        or ".." in path.parts
        or any(p.is_symlink() for p in (path, *path.parents))
    ):
        raise ValueError(f"Unsafe release path {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def install(stream, target, expected=None):
    """Link a complete file in place only if the destination is absent."""
    with NamedTemporaryFile(dir=target.parent) as tmp:
        shutil.copyfileobj(stream, tmp, 1024 * 1024)
        tmp.flush()
        actual = digest(Path(tmp.name))
        if expected is not None and actual != expected:
            raise ValueError(f"SHA-256 mismatch for {target}")
        if target.exists():
            if digest(target) != actual:
                raise FileExistsError(f"Refusing to replace {target}")
        else:
            os.link(tmp.name, target)


def fetch(url, entry):
    paths = [destination(s, {"datasets", "outputs"}) for s in entry["paths"]]
    first = paths[0]
    expected = entry["sha256"]
    if first.exists():
        if digest(first) != expected:
            raise FileExistsError(f"Refusing to replace {first}")
    else:
        for attempt in range(4):
            try:
                with urlopen(url, timeout=120) as stream:
                    install(stream, first, expected)
                break
            except (HTTPException, OSError):
                if attempt == 3:
                    raise
                time.sleep(2**attempt)
    for other in paths[1:]:
        with first.open("rb") as stream:
            install(stream, other, expected)
    if first.suffix == ".zip":
        with zipfile.ZipFile(first) as archive:
            for member in archive.infolist():
                path = destination(member.filename, {"outputs"})
                with archive.open(member) as stream:
                    install(stream, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=[*GROUPS, "all"])
    args = parser.parse_args()
    selected = GROUPS.get(args.group, set().union(*GROUPS.values()))
    if not Path("experiments/matched/resources.json").samefile(MANIFEST):
        parser.error("Run from the repository root")
    with ThreadPoolExecutor(max_workers=4) as pool:
        for repo in json.loads(MANIFEST.read_text())["artifacts"]:
            base = f"{repo['url']}/resolve/{repo['revision']}/"
            jobs = [
                pool.submit(fetch, base + name, entry)
                for name, entry in repo["files"].items()
                if repo["group"] in selected or name in selected
            ]
            if jobs:
                for job in jobs:
                    job.result()
                print(f"Verified {repo['label']} ({len(jobs)} files)", flush=True)


if __name__ == "__main__":
    main()
