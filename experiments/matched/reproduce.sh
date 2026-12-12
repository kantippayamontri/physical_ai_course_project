#!/usr/bin/env bash
# From the checkout root, with requirements-analysis.txt installed.
set -euo pipefail
case "${1:-analysis}" in
    report|analysis) mode=${1:-analysis} ;;
    *) echo "Usage: bash experiments/matched/reproduce.sh [report|analysis]" >&2; exit 2 ;;
esac
test -z "${PYTHONOPTIMIZE:-}" || { echo "Enable Python assertions first" >&2; exit 2; }
python -m experiments.matched.download "$mode"
base=outputs/matched-v1
run=$(mktemp -d "$base/recheck-XXXXXXXX")
if [[ "$mode" == analysis ]]; then
    label=${run##*/}
    python -m experiments.matched.analyse "$label/tables" random1 targeted1 random2 targeted2 random3 targeted3
    python -m experiments.matched.analyse "$label/restored" --historical
    python -m experiments.matched.verify "$label/tables"
    for file in "$run"/{tables,restored}/*.csv "$run"/tables/checks.json; do
        cmp "$file" "$base/${file#"$run"/}"
    done
    python -m experiments.matched.figures "$label/tables" "$label/figures"
    cmp "$run/figures/loss.csv" "$base/figures/loss.csv"
fi
python - "$run" "$(git rev-parse HEAD)" "$(git show -s --format=%ct HEAD)" <<'PY'
import sys
from pathlib import Path
import typst

pdf = typst.compile(
    "experiments/matched/report.typ",
    root=str(Path.cwd()),
    sys_inputs={"source-revision": sys.argv[2]},
    timestamp=int(sys.argv[3]),
)
with (Path(sys.argv[1]) / "report.pdf").open("xb") as file:
    file.write(pdf)
print("Verified release files. Results in", sys.argv[1])
PY
