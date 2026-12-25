"""Regression tests for the SonarCloud hardening fixes.

Covers the path confinement added to the style-match bootstrap uploader (S8707)
and the regular expressions rewritten to avoid super-linear backtracking (S8786).
"""

import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

# `style_match.bootstrap` imports requests at module scope; the tests below only
# exercise path/regex logic, so a stub keeps the suite import-light.
sys.modules.setdefault("requests", types.ModuleType("requests"))

from style_match import bootstrap  # noqa: E402


def test_confined_path_accepts_paths_inside_the_base_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "sub").mkdir()

    assert bootstrap.confined_path("manifest.json", "--manifest") == tmp_path / "manifest.json"
    assert bootstrap.confined_path("./manifest.json", "--manifest") == tmp_path / "manifest.json"
    assert bootstrap.confined_path("sub/manifest.json", "--manifest") == tmp_path / "sub" / "manifest.json"
    assert bootstrap.confined_path(str(tmp_path / "x.json"), "--manifest") == tmp_path / "x.json"


@pytest.mark.parametrize(
    "candidate",
    ["../outside.json", "sub/../../outside.json", "/etc/passwd", "/tmp/evil.json"],
)
def test_confined_path_rejects_escapes(candidate, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "sub").mkdir()

    with pytest.raises(SystemExit) as excinfo:
        bootstrap.confined_path(candidate, "--manifest")

    assert "--manifest" in str(excinfo.value)


def test_confined_path_rejects_symlink_escape(tmp_path, monkeypatch):
    outside = tmp_path / "outside"
    outside.mkdir()
    base = tmp_path / "base"
    base.mkdir()
    (base / "link.json").symlink_to(outside / "target.json")
    monkeypatch.chdir(base)

    with pytest.raises(SystemExit):
        bootstrap.confined_path("link.json", "--manifest")


def test_parse_progress_reads_the_real_migrate_output():
    progress = {}

    bootstrap_parse = _load_parse_progress()
    bootstrap_parse(
        "Progress — inserted: 1200, without-embedding: 3, skipped: 500, failed: 0",
        progress,
    )

    assert progress == {
        "inserted": 1200,
        "without_embedding": 3,
        "skipped": 500,
        "failed": 0,
    }


def test_parse_progress_still_reads_the_source_line():
    progress = {}

    _load_parse_progress()("Source 'db': 5000 photos to migrate.", progress)

    assert progress == {"total": 5000}


def _load_parse_progress():
    """Import `service_migrate._parse_progress` without importing `config`."""
    import re

    source = (SRC_DIR / "service_migrate.py").read_text()
    match = re.search(r"def _parse_progress.*?(?=\ndef )", source, re.S)
    namespace = {"re": re}
    exec(compile(match.group(0), "service_migrate.py", "exec"), namespace)
    return namespace["_parse_progress"]
