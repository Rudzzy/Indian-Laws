import argparse
import csv
import hashlib
import logging
import urllib.request
from datetime import date
from pathlib import Path

import pymupdf

from lexrag.config import DATA_DIR, RAW_DIR

logger = logging.getLogger(__name__)

MANIFEST_PATH = DATA_DIR / "manifest.csv"
MANIFEST_FIELDS = [
    "doc_id",
    "title",
    "short_name",
    "year",
    "source_url",
    "downloaded_on",
    "format",
    "pages",
    "expected_sections",
    "notes",
]


def compute_sha256(path: Path) -> str:
    """Return hex SHA256 digest of a file."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def count_pdf_pages(path: Path) -> int:
    """Return number of pages in a PDF using PyMuPDF."""
    with pymupdf.open(path) as doc:
        return len(doc)


def register_manifest(
    manifest_path: Path = MANIFEST_PATH,
    raw_dir: Path = RAW_DIR,
    local_only: bool = True,
) -> list[dict[str, str]]:
    """Read manifest.csv, optionally download missing files, hash and record metadata."""
    with manifest_path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))

    today = date.today().isoformat()
    updated_rows: list[dict[str, str]] = []

    for row in rows:
        doc_id = row["doc_id"].strip()
        fmt = (row.get("format") or "pdf").strip() or "pdf"
        target = raw_dir / f"{doc_id}.{fmt}"

        if not target.exists():
            url = (row.get("source_url") or "").strip()
            if local_only or not url:
                logger.warning("Missing local file for %s (%s)", doc_id, target)
                row["notes"] = "MISSING"
                updated_rows.append(row)
                continue
            try:
                logger.info("Downloading %s from %s", doc_id, url)
                urllib.request.urlretrieve(url, target)
            except Exception as exc:
                logger.error("Failed to download %s: %s", doc_id, exc)
                row["notes"] = f"MISSING: {exc}"
                updated_rows.append(row)
                continue

        sha = compute_sha256(target)
        pages = count_pdf_pages(target)
        row["format"] = fmt
        row["pages"] = str(pages)
        if not row.get("downloaded_on"):
            row["downloaded_on"] = today
        row["notes"] = f"sha256:{sha}"
        updated_rows.append(row)

    with manifest_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()
        writer.writerows(updated_rows)

    return updated_rows


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    parser = argparse.ArgumentParser(description="Register or download Act PDFs")
    parser.add_argument(
        "--fetch",
        action="store_true",
        help="Attempt network download for files missing in data/raw/",
    )
    args = parser.parse_args()

    rows = register_manifest(local_only=not args.fetch)
    for r in rows:
        print(f"{r['doc_id']:15s} pages={r['pages']:>4s}  {r['notes']}")
