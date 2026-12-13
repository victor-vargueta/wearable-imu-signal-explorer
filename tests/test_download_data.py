"""Tests for scripts/download_data.py with local zip files only.

The script is loaded by path because scripts is not a package. Every test
replaces download with a function that raises AssertionError, so any attempt
to use the network fails the test.
"""

import importlib.util
import io
import zipfile
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "download_data.py"
SUBJECTS = range(101, 110)


def load_script():
    spec = importlib.util.spec_from_file_location("download_data_under_test", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def dd(monkeypatch):
    module = load_script()

    def no_network(url, destination):
        raise AssertionError("download must not be called in tests")

    monkeypatch.setattr(module, "download", no_network)
    return module


def content(subject):
    return f"rows of subject {subject}\n".encode()


def protocol_members(subjects=SUBJECTS):
    return {f"PAMAP2_Dataset/Protocol/subject{s}.dat": content(s) for s in subjects}


def zip_bytes(members):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name, data in members.items():
            archive.writestr(name, data)
    return buffer.getvalue()


def write_zip(path, members):
    path.write_bytes(zip_bytes(members))
    return path


def protocol_dir(output):
    return output / "PAMAP2_Dataset" / "Protocol"


def test_protocol_members_keeps_only_protocol_subject_files(dd):
    names = [
        "PAMAP2_Dataset/Protocol/subject101.dat",
        "PAMAP2_Dataset/Optional/subject101.dat",
        "PAMAP2_Dataset/Protocol/notes.txt",
        "PAMAP2_Dataset/Protocol/subject110.dat",
        "PAMAP2_Dataset\\Protocol\\subject105.dat",
    ]
    assert dd.protocol_members(names) == [
        "PAMAP2_Dataset/Protocol/subject101.dat",
        "PAMAP2_Dataset\\Protocol\\subject105.dat",
    ]


def test_extract_protocol_writes_nine_files_and_skips_optional(dd, tmp_path):
    members = protocol_members()
    members["PAMAP2_Dataset/Optional/subject101.dat"] = b"optional data"
    members["PAMAP2_Dataset/readme.txt"] = b"readme"
    archive = write_zip(tmp_path / "data.zip", members)
    output = tmp_path / "out"
    with zipfile.ZipFile(archive) as open_zip:
        written = dd.extract_protocol(open_zip, output)
    assert len(written) == 9
    for s in SUBJECTS:
        assert (protocol_dir(output) / f"subject{s}.dat").read_bytes() == content(s)
    assert not (output / "PAMAP2_Dataset" / "Optional").exists()
    assert sorted(p.name for p in protocol_dir(output).iterdir()) == [f"subject{s}.dat" for s in SUBJECTS]


def test_member_with_parent_steps_stays_inside_output(dd, tmp_path):
    archive = write_zip(tmp_path / "evil.zip", {"../../Protocol/subject101.dat": content(101)})
    output = tmp_path / "nested" / "out"
    with zipfile.ZipFile(archive) as open_zip:
        written = dd.extract_protocol(open_zip, output)
    assert written == [protocol_dir(output) / "subject101.dat"]
    assert written[0].read_bytes() == content(101)
    assert written[0].resolve().is_relative_to(output.resolve())
    assert not (tmp_path / "Protocol").exists()
    assert not (tmp_path / "nested" / "Protocol").exists()


def test_extract_from_archive_reads_inner_zip(dd, tmp_path):
    inner = zip_bytes(protocol_members())
    outer = write_zip(tmp_path / "outer.zip", {"readme.pdf": b"pdf", "PAMAP2_Dataset.zip": inner})
    output = tmp_path / "out"
    written = dd.extract_from_archive(outer, output)
    assert len(written) == 9
    assert dd.missing_subjects(output) == []


def test_main_returns_early_when_all_files_present(dd, tmp_path, capsys):
    output = tmp_path / "out"
    protocol_dir(output).mkdir(parents=True)
    for s in SUBJECTS:
        (protocol_dir(output) / f"subject{s}.dat").write_bytes(content(s))
    assert dd.main(["--output", str(output)]) == 0
    assert "already present" in capsys.readouterr().out


def test_main_with_full_local_archive(dd, tmp_path):
    archive = write_zip(tmp_path / "full.zip", protocol_members())
    output = tmp_path / "out"
    assert dd.main(["--archive", str(archive), "--output", str(output)]) == 0
    assert dd.missing_subjects(output) == []


def test_main_with_partial_archive_reports_missing(dd, tmp_path, capsys):
    archive = write_zip(tmp_path / "partial.zip", protocol_members((101, 102)))
    output = tmp_path / "out"
    assert dd.main(["--archive", str(archive), "--output", str(output)]) == 1
    assert "subject103.dat" in capsys.readouterr().err
