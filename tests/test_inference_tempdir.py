"""Subprocess coverage for the POSIX inference owner and Python IPC paths."""
import os
from pathlib import Path
import sys
import tempfile
import threading

import pytest

from isotome_ai.local_inference_process import run_process


pytestmark = pytest.mark.skipif(os.name != "posix", reason="POSIX inference supervisor")


def test_manager_socket_under_long_multibyte_tempdir(tmp_path):
    # Path limits are measured in filesystem bytes, not Python characters.
    with tempfile.TemporaryDirectory(prefix="isotome-", dir="/tmp") as base:
        root = Path(base) / ("影" * 26)
        root.mkdir()
        assert len(str(root)) < 70 < len(os.fsencode(root))
        original = os.environ.get("TMPDIR")
        marker = tmp_path / "child"
        script = """
import multiprocessing as mp
import os, sys, tempfile
from pathlib import Path
directory = Path(tempfile.gettempdir())
Path(sys.argv[1]).write_text(str(directory))
assert directory.parent.stat().st_mode & 0o077 == 0
assert directory.resolve().parent.samefile(sys.argv[2])
with tempfile.NamedTemporaryFile() as f:
    assert Path(f.name).resolve().parent.samefile(directory)
with mp.Manager() as manager:
    assert manager.list([41])[0] == 41
(directory / 'abandoned-worker-file').touch()
"""
        run_process([sys.executable, "-c", script, str(marker), str(root)],
                    tmp_path / "run.log", threading.Event(), env={"TMPDIR": str(root)}, timeout=30)
        assert os.environ.get("TMPDIR") == original
        assert not list(root.iterdir())
        alias = Path(marker.read_text())
        assert alias != root and not os.path.lexists(alias) and not alias.parent.exists()


def test_short_tempdir_is_unchanged(tmp_path):
    with tempfile.TemporaryDirectory(prefix="isotome-", dir="/tmp") as base:
        script = "import os,sys,tempfile; assert os.environ['TMPDIR']==tempfile.gettempdir()==sys.argv[1]"
        run_process([sys.executable, "-c", script, base], tmp_path / "run.log", threading.Event(),
                    env={"TMPDIR": base}, timeout=30)


def test_worker_failure_only_removes_its_own_alias(tmp_path):
    root = tmp_path / ("long-" * 22)
    root.mkdir()
    existing = root / "existing"
    existing.write_text("keep")
    marker = tmp_path / "child"
    script = """
import sys, tempfile
from pathlib import Path
Path(sys.argv[1]).write_text(tempfile.gettempdir())
(Path(tempfile.gettempdir()) / "worker-leftover").touch()
sys.exit(7)
"""
    with pytest.raises(RuntimeError, match="code 7"):
        run_process([sys.executable, "-c", script, str(marker)], tmp_path / "run.log",
                    threading.Event(), env={"TMPDIR": str(root)}, timeout=30)
    alias = Path(marker.read_text())
    assert alias != root and not os.path.lexists(alias) and not alias.parent.exists()
    assert list(root.iterdir()) == [existing] and existing.read_text() == "keep"
