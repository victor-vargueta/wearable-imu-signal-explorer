"""Download the PAMAP2 dataset and extract the nine Protocol subject files.

Usage from the repo root:

    python scripts/download_data.py
    python scripts/download_data.py --archive path/to/pamap2.zip
    python scripts/download_data.py --force

Options: --url sets the archive URL, --output sets the output folder (default
data/pamap2 under the repo root), --archive uses a local zip instead of
downloading, and --force downloads and extracts even when all files exist.

Only files named subject101.dat to subject109.dat whose parent folder is named
Protocol are extracted, into OUTPUT/PAMAP2_Dataset/Protocol/. Member names with
either slash style are accepted. Each file is written under its base name only,
never under the member path, and extractall is never used, so a crafted
archive cannot write outside the output folder. The UCI archive is a zip that
holds PAMAP2_Dataset.zip, so when an archive has no Protocol files at its top
level, its inner zip members are copied to a temporary file and searched.

The download is streamed in 1 MB chunks into a temporary folder outside the
repo, with a timeout and a progress line. When all nine files are already
present and --force is not given, the script returns without any network call.
Only the standard library is used, and nothing touches the network at import.
"""

import argparse
import shutil
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path

DEFAULT_URL = "https://archive.ics.uci.edu/static/public/231/pamap2+physical+activity+monitoring.zip"
REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = REPO_ROOT / "data" / "pamap2"
PROTOCOL_DIR = Path("PAMAP2_Dataset") / "Protocol"
SUBJECT_FILES = tuple(f"subject{subject}.dat" for subject in range(101, 110))
CHUNK_SIZE = 1024 * 1024
TIMEOUT_SECONDS = 60


def _name_parts(name):
    return [part for part in name.replace("\\", "/").split("/") if part]


def protocol_members(names):
    """Return the member names that are a subject file directly inside a Protocol folder."""
    kept = []
    for name in names:
        parts = _name_parts(name)
        if len(parts) >= 2 and parts[-2] == "Protocol" and parts[-1] in SUBJECT_FILES:
            kept.append(name)
    return kept


def extract_protocol(open_zip, output_dir):
    """Write the Protocol subject files of an open ZipFile and return the written paths.

    Each file goes to OUTPUT/PAMAP2_Dataset/Protocol/ under its base name only.
    """
    target_dir = Path(output_dir) / PROTOCOL_DIR
    written = []
    for name in protocol_members(open_zip.namelist()):
        target_dir.mkdir(parents=True, exist_ok=True)
        target = target_dir / _name_parts(name)[-1]
        with open_zip.open(name) as source, open(target, "wb") as sink:
            shutil.copyfileobj(source, sink, CHUNK_SIZE)
        if target not in written:
            written.append(target)
    return written


def extract_from_archive(path, output_dir):
    """Extract the Protocol subject files from a zip, looking into inner zips if needed."""
    with zipfile.ZipFile(path) as outer:
        written = extract_protocol(outer, output_dir)
        if written:
            return written
        for name in outer.namelist():
            if not name.lower().endswith(".zip"):
                continue
            with tempfile.TemporaryDirectory(prefix="pamap2_inner_") as tmp:
                inner_path = Path(tmp) / "inner.zip"
                with outer.open(name) as source, open(inner_path, "wb") as sink:
                    shutil.copyfileobj(source, sink, CHUNK_SIZE)
                with zipfile.ZipFile(inner_path) as inner:
                    for target in extract_protocol(inner, output_dir):
                        if target not in written:
                            written.append(target)
        return written


def missing_subjects(output_dir):
    """Return the names of the nine subject files that are not yet in the output folder."""
    target_dir = Path(output_dir) / PROTOCOL_DIR
    return [name for name in SUBJECT_FILES if not (target_dir / name).is_file()]


def download(url, destination):
    """Stream url into destination in 1 MB chunks with a timeout and a progress line."""
    destination = Path(destination)
    done = 0
    with urllib.request.urlopen(url, timeout=TIMEOUT_SECONDS) as response, open(destination, "wb") as sink:
        length = response.headers.get("Content-Length")
        total = int(length) if length and length.isdigit() else None
        while True:
            chunk = response.read(CHUNK_SIZE)
            if not chunk:
                break
            sink.write(chunk)
            done += len(chunk)
            if total:
                progress = f"downloaded {done / 1e6:.1f} of {total / 1e6:.1f} MB"
            else:
                progress = f"downloaded {done / 1e6:.1f} MB"
            print("\r" + progress, end="", flush=True)
    print()
    return destination


def parse_args(argv):
    parser = argparse.ArgumentParser(description="Download PAMAP2 and extract the Protocol subject files.")
    parser.add_argument("--url", default=DEFAULT_URL, help="archive URL to download")
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT), help="output folder")
    parser.add_argument("--archive", default=None, help="use this local zip instead of downloading")
    parser.add_argument("--force", action="store_true", help="extract even if all files are present")
    return parser.parse_args(argv)


def main(argv=None):
    """Run the download and extraction and return a process exit code."""
    args = parse_args(argv)
    output_dir = Path(args.output)
    if not args.force and not missing_subjects(output_dir):
        print(f"All 9 subject files already present in {output_dir / PROTOCOL_DIR}")
        return 0
    try:
        if args.archive is not None:
            archive = Path(args.archive)
            if not archive.is_file():
                print(f"archive not found: {archive}", file=sys.stderr)
                return 1
            written = extract_from_archive(archive, output_dir)
        else:
            with tempfile.TemporaryDirectory(prefix="pamap2_download_") as tmp:
                archive = Path(tmp) / "pamap2.zip"
                print(f"downloading {args.url}")
                try:
                    download(args.url, archive)
                except OSError as error:
                    print(f"download failed: {error}", file=sys.stderr)
                    return 1
                written = extract_from_archive(archive, output_dir)
    except zipfile.BadZipFile as error:
        print(f"not a valid zip archive: {error}", file=sys.stderr)
        return 1
    missing = missing_subjects(output_dir)
    if missing:
        print("missing after extraction: " + ", ".join(missing), file=sys.stderr)
        return 1
    print(f"wrote {len(written)} files to {output_dir / PROTOCOL_DIR}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
