"""Package the English report for the individual project and its in-person presentation."""
import hashlib
import json
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

import typst


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    destination = root.parent
    with TemporaryDirectory(dir=destination) as temp:
        pdf = Path(temp) / "report.pdf"
        typst.compile(root / "experiments/final_report.typ", root=str(root), output=pdf)
        info = subprocess.check_output(["pdfinfo", pdf], text=True)
        pages = int(re.search(r"^Pages:\s+(\d+)", info, re.MULTILINE)[1])
        assert 1 <= pages <= 15, pages
        content = subprocess.check_output(["pdftotext", "-layout", pdf, "-"], text=True)
        titles = ["Task Description", "Data Collection", "Policy Training", "Experimental Results",
                  "Discussion", "Work Distribution", "Resources"]
        headings = [re.search(rf"^\s*{i}\.\s+{title}\s*$", content, re.MULTILINE).start()
                    for i, title in enumerate(titles, start=1)]
        assert headings == sorted(headings) and "m1461023" in content
        resources = json.loads((root / "experiments/public_resources.json").read_text())
        revisions = json.loads((root / "outputs/evidence/revisions.json").read_text())
        links = subprocess.check_output(["pdfinfo", "-url", pdf], text=True)
        assert resources["source"] + "/tree/" + revisions["experiment-source"]["revision"] in links
        assert all(a["url"] + "/tree/" + a["revision"] in links for a in resources["artifacts"])
        archive = Path(temp) / "m1461023_cp.zip"
        with ZipFile(archive, "w", compression=ZIP_DEFLATED) as out:
            out.write(pdf, "report.pdf")
        with ZipFile(archive) as result:
            assert result.namelist() == ["report.pdf"] and result.testzip() is None
            with result.open("report.pdf") as member, pdf.open("rb") as original:
                expected = hashlib.file_digest(original, "sha256").digest()
                assert hashlib.file_digest(member, "sha256").digest() == expected
        pdf.replace(destination / pdf.name)
        archive.replace(destination / archive.name)
        print(f"Built {archive.name} with a {pages}-page report and verified its contents.")
