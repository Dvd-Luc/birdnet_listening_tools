"""Synthetic recordings, clips and tables for the tests (nothing real, nothing private)."""
import csv
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
RATE = 8000
HEADER = ["start_time", "end_time", "species_english", "confidence_score", "Begin Path", "site", "file", "wavefile"]
NAME = "S4A00042_20260401_210000"


def tone(seconds, start_s=0.0):
    """Sound whose value tells its time: a ramp, one step per sample, so a cut can be checked exactly.

    Args:
        seconds (float): Length.
        start_s (float): Time of the first sample in the recording.

    Returns:
        numpy.ndarray: int16 samples.
    """
    return (np.arange(round(seconds * RATE)) + round(start_s * RATE)).astype(np.int64).astype(np.int16)


def write_rows(path, rows, delimiter=";", newline="\r\n", header=HEADER):
    """Write a table the way BirdNET users do.

    Args:
        path (Path): The file.
        rows (list[list]): Rows.
        delimiter (str): Separator.
        newline (str): Line ending.
        header (list[str]): Column names.

    Returns:
        Path: The file.
    """
    with open(path, "w", newline="", encoding="utf-8") as out:
        writer = csv.writer(out, delimiter=delimiter, lineterminator=newline)
        writer.writerows([header, *rows])
    return path


def row(start, species="Water Rail", name=NAME, site="siteA", score="0.75"):
    """A detection of 3 s.

    Args:
        start (int): Start in the recording, s.
        species (str): Class.
        name (str): Recording.
        site (str): Site.
        score (str): Score.

    Returns:
        list[str]: Values in HEADER order.
    """
    return [str(start), str(start + 3), species, score, f"/media/ann/Drive/run/{site}/{name}.wav", site, f"{name}.txt", f"{name}.wav"]


@pytest.fixture
def project(tmp_path):
    """Five detections: one normal clip, one at the very start, one at the very end, one only in the recording, one nowhere.

    Args:
        tmp_path (Path): Temporary folder.

    Returns:
        dict: csv, audio_dir, recordings_dir, out_dir (as text).
    """
    audio = tmp_path / "clips" / "batch 1"
    audio.mkdir(parents=True)
    for start, length in ((32, 59), (0, 40), (560, 40)):              # the last one stops with the recording (600 s)
        sf.write(audio / f"__00042_20260401_210000_{start}.wav", tone(length, start), RATE)
    (audio / "__00042_20260401_210000_32_BirdNet.txt").write_text("4\t7\tTawny Owl\r\n28\t31\tWater Rail\r\n", encoding="utf-8")
    original = tmp_path / "drive" / "run" / "siteB"
    original.mkdir(parents=True)
    sf.write(original / "00077_20260402_210000.wav", tone(300), RATE)
    rows = [row(60), row(9, "Common Crane"), row(591), row(120, "Common Crane", "00077_20260402_210000", "siteB"),
            row(30, "Tawny Owl", "00099_20260403_210000", "siteC")]
    return {"csv": str(write_rows(tmp_path / "table.csv", rows)), "audio_dir": str(tmp_path / "clips"),
            "recordings_dir": str(tmp_path / "drive"), "out_dir": str(tmp_path / "results")}
