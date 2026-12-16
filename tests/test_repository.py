"""Nobody's data goes online: what git tracks is code, docs, configs and the two public examples."""
import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
ALLOWED = {"examples/detections.csv", "requirements.txt", "examples/audio/XC465999-bekass0508.mp3",
           "examples/audio/XC792404-bekassine_meckern_stadlau_08042023_3_bearb.mp3"}
CODE = {".py", ".md", ".yaml", ".toml", ""}


def test_only_code_and_examples_are_tracked():
    """Every file git tracks, or would add, is code or one of the named examples, and holds no coordinates."""
    done = subprocess.run(["git", "ls-files", "--cached", "--others", "--exclude-standard"], cwd=ROOT, capture_output=True, text=True)
    if done.returncode:
        pytest.skip("not a git repository")
    names = done.stdout.split("\n")[:-1]
    assert [name for name in names if name not in ALLOWED and Path(name).suffix not in CODE] == []
    assert not [name for name in names if name.endswith("_local.yaml")]
    texts = {name: (ROOT / name).read_text(encoding="utf-8") for name in names if not name.endswith(".mp3")}
    coordinates = re.compile(r"-?\b\d{1,2}\.\d{5,}\b")               # five decimals or more: a position, not a score
    assert {name: coordinates.findall(text)[:2] for name, text in texts.items() if coordinates.search(text)} == {}
