"""detections.py and the command line: finding audio, keeping the table intact, resuming, cutting sounds."""
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from conftest import HEADER, NAME, RATE, row, tone, write_rows

from detections import ReviewError, Session, Settings, base_name, find_columns, folder_name, load_settings, read_table

ROOT = Path(__file__).resolve().parents[1]


def test_detection_placed_from_the_clip_name(project):
    """The clip start in the file name places the detection, also at the start and the end of a recording."""
    session = Session(Settings(**project))
    spans = {item.row_number: item.start_s - item.source.offset_s - item.source.load_start_s for item in session.detections}
    assert spans == {1: 28.0, 2: 9.0, 3: 31.0, 4: 28.0}
    assert [item.row_number for item in session.missing] == [5]
    assert session.detections[0].source.labels[0] == (4.0, 7.0, "Tawny Owl")
    assert session.detections[0].time == datetime(2026, 4, 1, 21, 1, 0)
    assert session.summary() == "5 detections, 4 with audio, 0 already reviewed"


def test_recording_read_when_there_is_no_clip(project):
    """Without a clip, the minute around the detection is read in the original recording, found under its folder."""
    source = Session(Settings(**project)).detections[3].source
    assert source.path.name == "00077_20260402_210000.wav" and (source.load_start_s, source.load_end_s) == (92.0, 151.0)
    assert len(Session(Settings(**{**project, "recordings_dir": ""})).detections) == 3


def test_several_clips_of_one_recording(tmp_path, project):
    """When two clips hold a detection, the one with it in its usual place is shown."""
    sf.write(Path(project["audio_dir"]) / "__00042_20260401_210000_20.wav", tone(59, 20), RATE)
    assert Session(Settings(**project)).detections[0].source.offset_s == 32


def test_names_without_a_date(tmp_path):
    """Names that hold no date work too: <recording>_<start>.wav, or the recording itself."""
    (tmp_path / "audio").mkdir()
    sf.write(tmp_path / "audio" / "pond night_40.wav", tone(59, 40), RATE)
    sf.write(tmp_path / "audio" / "marsh_2.wav", tone(90), RATE)
    table = write_rows(tmp_path / "t.csv", [row(68, name="pond night"), row(10, name="marsh_2")])
    session = Session(Settings(csv=str(table), audio_dir=str(tmp_path / "audio"), out_dir=str(tmp_path / "out")))
    assert [(item.source.offset_s, item.time) for item in session.detections] == [(40, None), (0.0, None)]


@pytest.mark.parametrize(("delimiter", "newline"), [(";", "\r\n"), (",", "\n"), ("\t", "\n")])
def test_results_keep_the_table_as_it_was(project, delimiter, newline):
    """The input is never modified; the result has the same columns, order, separator and line endings, plus four."""
    csv_path = Path(project["csv"])
    write_rows(csv_path, [row(60, score="0.750"), row(9, "Common Crane")], delimiter, newline)
    before = csv_path.read_bytes()
    session = Session(Settings(**project, reviewer="Ann"))
    session.save(session.detections[0], "yes", "two calls; one faint\nclose", [])
    assert csv_path.read_bytes() == before
    lines = session.reviewed_path.read_bytes().decode().split(newline)
    assert lines[0] == delimiter.join(HEADER + ["review", "comment", "reviewer", "reviewed_at"])
    assert lines[1].startswith(before.decode().split(newline)[1] + delimiter + "yes" + delimiter)
    assert lines[2] == before.decode().split(newline)[2] + delimiter * 4
    kept = read_table(session.reviewed_path).rows[0]
    assert (kept["comment"], kept["reviewer"]) == ("two calls; one faint close", "Ann")


def test_resume_and_change_an_answer(project):
    """A new session finds the answers, the comment and the sounds; an answer can be changed."""
    session = Session(Settings(**project))
    session.save(session.detections[0], "yes", "é", [(28.5, 30.0, "Water Rail")])
    again = Session(Settings(**project))
    assert [item.row_number for item in again.todo()] == [2, 3, 4]
    assert again.answer_of(again.detections[0])["comment"] == "é"
    assert again.sounds_of(again.detections[0]) == [(28.5, 30.0, "Water Rail")]
    again.save(again.detections[0], "no", "é", [(28.5, 30.0, "Water Rail")])
    last = Session(Settings(**project))
    assert last.answer_of(last.detections[0])["review"] == "no" and last.selections.rows[0]["review"] == "no"


def test_another_table_under_the_same_results_is_refused(project):
    """Answers are never mixed with a table that changed since."""
    session = Session(Settings(**project))
    session.save(session.detections[0], "yes", "", [])
    write_rows(Path(project["csv"]), [row(60), row(12)])
    with pytest.raises(ReviewError, match="another version"):
        Session(Settings(**project))


def test_sounds_cut_at_the_right_place(project):
    """A selected sound holds exactly the chosen samples, from a clip or from a recording, with its data in the CSV."""
    session = Session(Settings(**project))
    for item, name in ((session.detections[0], NAME), (session.detections[3], "00077_20260402_210000")):
        session.save(item, "yes", "", [(28.25, 29.5, "Tawny Owl")])
        start = item.start_s + 0.25
        path = session.library_dir / "Tawny Owl" / f"{name}_{start:.2f}-{start + 1.25:.2f}s.wav"
        audio, rate = sf.read(path, dtype="int16")
        assert rate == RATE and np.array_equal(audio, tone(1.25, start))
    first = session.selections.rows[0]
    assert (first["sound_start_s"], first["sound_datetime"], first["species_english"], first["detections_row"], first["site"]) == \
        ("60.250", "2026-04-01 21:01:00", "Water Rail", "1", "siteA")


def test_sound_cut_from_an_mp3(tmp_path):
    """WAV files cannot hold MP3 sound: the cut is written in 16 bits."""
    recording = ROOT / "examples" / "audio" / "XC465999-bekass0508.mp3"
    table = write_rows(tmp_path / "t.csv", [row(3, name=recording.stem)])
    session = Session(Settings(csv=str(table), audio_dir=str(recording.parent), out_dir=str(tmp_path / "out")))
    session.save(session.detections[0], "yes", "", [(3.5, 4.5, "Common Snipe")])
    path = session.library_dir / session.selections.rows[0]["sound_file"]
    rate = sf.info(recording).samplerate
    expected, _ = sf.read(recording, start=round(3.5 * rate), frames=rate)
    audio, cut_rate = sf.read(path)
    assert (sf.info(path).subtype, cut_rate, audio.shape) == ("PCM_16", rate, expected.shape)
    assert np.abs(expected).max() > 0.01 and np.abs(audio - expected).max() <= 1 / 2**15


@pytest.mark.parametrize("subtype", ["FLOAT", "DOUBLE"])
def test_sound_cut_from_a_float_recording(tmp_path, subtype):
    """Recordings in floating point are cut unchanged (read as integers, they would be silent)."""
    (tmp_path / "audio").mkdir()
    sound = np.sin(np.arange(20 * RATE) / 10) / 2
    sf.write(tmp_path / "audio" / "marsh.wav", sound, RATE, subtype=subtype)
    table = write_rows(tmp_path / "t.csv", [row(10, name="marsh")])
    session = Session(Settings(csv=str(table), audio_dir=str(tmp_path / "audio"), out_dir=str(tmp_path / "out")))
    session.save(session.detections[0], "yes", "", [(10.5, 12.0, "Water Rail")])
    path = session.library_dir / session.selections.rows[0]["sound_file"]
    expected, _ = sf.read(tmp_path / "audio" / "marsh.wav", start=round(10.5 * RATE), frames=round(1.5 * RATE))
    assert sf.info(path).subtype == subtype and np.array_equal(sf.read(path)[0], expected)


def test_removed_sound_deletes_its_file_only(project):
    """Removing or moving a sound deletes its file, and no other one."""
    session = Session(Settings(**project))
    item = session.detections[0]
    session.save(item, "yes", "", [(28.0, 29.0, "Water Rail"), (40.0, 41.0, "a/b:c?")])
    mine = session.library_dir / "Water Rail" / "my own file.wav"
    mine.write_bytes(b"x")
    session.save(item, "yes", "", [(28.0, 29.5, "Water Rail")])
    names = sorted(path.name for path in session.library_dir.rglob("*.wav"))
    assert names == [f"{NAME}_60.00-61.50s.wav", "my own file.wav"] and len(session.selections.rows) == 1
    session.save(item, "yes", "", [])
    assert mine.exists() and session.selections.rows == []


def test_locked_results_lose_nothing(project, monkeypatch):
    """If the results cannot be written (open in Excel), the answer is not taken as saved."""
    session = Session(Settings(**project))
    monkeypatch.setattr("detections.os.replace", lambda *_: (_ for _ in ()).throw(PermissionError("locked")))
    with pytest.raises(OSError, match="locked"):
        session.save(session.detections[0], "yes", "", [])
    assert len(session.todo()) == 4


def test_filters_and_errors(project):
    """Species and sites filter the review; what is wrong is said clearly."""
    assert [item.row_number for item in Session(Settings(**project, species=["Common Crane"])).detections] == [2, 4]
    assert [item.row_number for item in Session(Settings(**project, sites=["siteB"])).detections] == [4]
    for change, message in (({"species": ["Dodo"]}, "Dodo"), ({"audio_dir": "nowhere"}, "audio folder not found"),
                            ({"out_dir": ""}, "results folder"), ({"csv": "nothing.csv"}, "cannot read"),
                            ({"columns": {"start": "begin"}}, "does not exist")):
        with pytest.raises(ReviewError, match=message):
            Session(Settings(**{**project, **change}))


def test_columns_recognised():
    """Tables of BirdNET itself and Raven are understood; unknown names can be given."""
    found = find_columns(["Selection", "Begin Time (s)", "End Time (s)", "Common Name", "Confidence", "Begin Path"])
    assert (found["start"], found["end"], found["species"], found["score"], found["recording"], found["path"], found["site"]) == \
        ("Begin Time (s)", "End Time (s)", "Common Name", "Confidence", "Begin Path", "Begin Path", "")
    assert find_columns(["debut", "fin"], {"start": "debut"})["start"] == "debut"


def test_small_helpers():
    """Windows paths, names with dots, folder names."""
    assert base_name(r"D:\data\x y.WAV") == "x y" and base_name("/a/rec.2026.wav") == "rec.2026" and base_name("rec.1") == "rec.1"
    assert folder_name('a/b:c?"') == "a_b_c__" and folder_name(" . ") == "unnamed"


def test_example_configs_load():
    """The example of the review tool is valid and its files are in the repository."""
    settings = load_settings(ROOT / "config" / "review_example.yaml")
    session = Session(Settings(**{**vars(settings), "csv": str(ROOT / settings.csv), "audio_dir": str(ROOT / settings.audio_dir)}))
    assert session.detections and not session.missing


def test_command_line(project):
    """--dry-run and --list write nothing; a missing choice gives one clear line."""
    def run(*options):
        return subprocess.run([sys.executable, str(ROOT / "review_detections.py"), *options], capture_output=True, text=True, cwd=ROOT)
    options = ["--csv", project["csv"], "--audio", project["audio_dir"], "--out", project["out_dir"]]
    done = run(*options, "--dry-run")
    assert done.returncode == 0 and "3 detections would be shown" in done.stdout and "nothing written" in done.stdout
    assert "NO AUDIO" in run(*options, "--list").stdout and "Common Crane" in run(*options, "--status").stdout
    assert not Path(project["out_dir"]).exists()
    failed = run("--csv", project["csv"])
    assert failed.returncode == 1 and failed.stderr.strip() == "error: choose the audio folder"
