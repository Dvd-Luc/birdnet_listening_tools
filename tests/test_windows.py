"""Both windows, driven like a user would (skipped on a computer without a screen)."""
import contextlib
import tkinter as tk
import types
from pathlib import Path

import pytest
import soundfile as sf
from conftest import HEADER, row, write_rows

from detections import ReviewError, Session, Settings, read_table
from windows import COLOUR_SCALES, MARKS_ON_DARK, MARKS_ON_GREEN, MARKS_ON_LIGHT, ReviewWindow, StartWindow, remembered_choices


@pytest.fixture
def root():
    """A window that is never shown on the screen, closed after the test.

    Yields:
        tkinter.Tk: The window.
    """
    try:
        window = tk.Tk()
    except tk.TclError:
        pytest.skip("no screen")
    window.withdraw()                                     # before anything is drawn: nothing flashes, no focus is taken
    yield window
    with contextlib.suppress(tk.TclError):
        window.destroy()


@pytest.fixture
def opened(root, project, tmp_path):
    """The review window on the synthetic project.

    Args:
        root (tkinter.Tk): Empty window.
        project (dict): Paths.
        tmp_path (Path): Temporary folder.

    Returns:
        ReviewWindow: The window.
    """
    window = ReviewWindow(root, Session(Settings(**project, reviewer="Ann", show_score=False)), choices_path=tmp_path / "choices.json")
    root.update()
    return window


def drag(window, start, end):
    """Drag the mouse over the spectrogram.

    Args:
        window (ReviewWindow): The window.
        start (float): Where the button is pressed, s.
        end (float): Where it is released, s.
    """
    def mouse(x_s):
        return types.SimpleNamespace(button=1, inaxes=window.axes, xdata=x_s, x=window.axes.transData.transform((x_s, 0))[0])
    window._on_press(mouse(start))
    window._on_move(mouse(end))
    window._on_release(mouse(end))


def test_view(opened):
    """Opens on 10 s around the detection; zoom, scroll and the end of the clip stay inside the audio."""
    assert opened.view == pytest.approx((24.5, 34.5)) and opened.detection_span() == (28.0, 31.0)
    opened.zoom(0.5)
    assert opened.view == pytest.approx((27.0, 32.0))
    opened._on_scrollbar("moveto", "0.99")
    assert opened.view == pytest.approx((54.0, 59.0))
    opened.set_view(0, 1000)
    assert opened.view == (0.0, 59.0)
    opened.centre()
    assert opened.view == pytest.approx((24.5, 34.5))


def test_fft_settings(opened):
    """A longer FFT window gives finer frequencies, and the resolution shown follows."""
    shapes = {}
    for n_fft in (256, 1024):
        opened.n_fft.set(n_fft)
        opened.compute()
        shapes[n_fft] = opened.spec.shape
    assert opened.resolution.cget("text") == "8 Hz × 128 ms"
    assert shapes[1024][0] > 3 * shapes[256][0] and shapes[1024][1] < shapes[256][1]
    opened.f_max.set("2")
    opened.compute()
    assert opened.f_range[1] == pytest.approx(2, abs=0.02)


def test_colour_scales(opened, tmp_path):
    """Every scale can be chosen; marks change on a light background; the choice is remembered."""
    special = {"grey on white": MARKS_ON_LIGHT, "viridis": MARKS_ON_GREEN, "cividis": MARKS_ON_GREEN}
    for name in COLOUR_SCALES:
        opened.scale.set(name)
        opened.recolour()
        assert opened.image.get_cmap().name == COLOUR_SCALES[name]
        assert opened.marks is special.get(name, MARKS_ON_DARK)
    opened.close()
    assert remembered_choices(tmp_path / "choices.json")["cmap"] == "gray_r"


def test_other_colour_scales_from_a_config(root, project, tmp_path):
    """A matplotlib scale that is not in the list works; a wrong name is said clearly."""
    with pytest.raises(ReviewError, match="no colour scale"):
        ReviewWindow(root, Session(Settings(**project, cmap="rainbowish")))
    window = ReviewWindow(root, Session(Settings(**project, cmap="turbo")), choices_path=tmp_path / "choices.json")
    assert window.scale.get() == "turbo" and window.image.get_cmap().name == "turbo"


def test_answer_comment_and_two_sounds(opened, project):
    """An answer saves the comment and the sounds and opens the next detection; the score shows once answered."""
    assert "hidden" in opened.headline.cget("text")
    drag(opened, 28.2, 30.0)
    drag(opened, 26.0, 25.0)                              # from right to left
    opened.species.set("Tawny Owl")
    opened.comment.set("clear")
    opened.answer("yes")
    assert opened.item().row_number == 2 and opened.comment.get() == "" and opened.sounds == []
    session = Session(Settings(**project))
    assert session.answer_of(session.detections[0])["review"] == "yes"
    assert [(round(a, 1), round(b, 1), name) for a, b, name in session.sounds_of(session.detections[0])] == \
        [(25.0, 26.0, "Tawny Owl"), (28.2, 30.0, "Water Rail")]
    assert len(list(session.library_dir.rglob("*.wav"))) == 2
    opened.move(-1)
    assert "0.75" in opened.headline.cget("text") and opened.comment.get() == "clear" and len(opened.sounds) == 2


def test_no_with_a_sound_still_named_after_the_rejected_species(opened):
    """Answering No asks to rename a sound that still has the rejected name; No again keeps it."""
    drag(opened, 28.2, 30.0)
    opened.answer("no")
    assert opened.k == 0 and opened.active == 0 and "still named Water Rail" in opened.message.cget("text")
    opened.species.set("Tawny Owl")
    opened.answer("no")
    assert opened.k == 1 and opened.session.selections.rows[0]["sound_species"] == "Tawny Owl"
    drag(opened, 10.0, 11.0)
    opened.answer("no")
    opened.answer("no")
    assert opened.k == 2 and opened.session.selections.rows[1]["sound_species"] == "Common Crane"


def test_edit_and_delete_a_sound(opened):
    """A click chooses a sound, its edge can be dragged, Delete removes it."""
    drag(opened, 27.0, 29.0)
    drag(opened, 29.0, 30.0)                              # right edge of the active sound
    assert opened.sounds == [[pytest.approx(27.0), pytest.approx(30.0), "Water Rail"]]
    drag(opened, 33.0, 33.0)
    assert opened.active is None
    drag(opened, 28.0, 28.0)
    assert opened.active == 0
    opened.delete_sound()
    assert opened.sounds == [] and opened.active is None


def test_keys_do_nothing_while_typing(opened):
    """Shortcuts answer, except in the comment box and the lists (called directly: no need to hold the focus)."""
    assert all(opened.root.bind(key) for key in ("y", "n", "u", "Y", "<space>", "<Delete>"))
    for widget in (opened.comment_box, opened.species_box):
        opened._on_key(types.SimpleNamespace(widget=widget), lambda: opened.answer("yes"))
    assert opened.k == 0 and opened.review == ""
    opened._on_key(types.SimpleNamespace(widget=opened.canvas.get_tk_widget()), lambda: opened.answer("no"))
    assert opened.session.answer_of(opened.items[0])["review"] == "no" and opened.k == 1


def test_closing_keeps_what_was_typed(opened, project, tmp_path):
    """A comment without an answer is kept, and the display settings are remembered."""
    opened.comment.set("to hear again")
    opened.n_fft.set(2048)
    opened.close()
    rows = read_table(Path(project["out_dir"]) / "table_reviewed.csv").rows
    assert (rows[0]["comment"], rows[0]["review"]) == ("to hear again", "")
    assert remembered_choices(tmp_path / "choices.json")["n_fft"] == 2048


def test_start_window(root, project, tmp_path):
    """Start works once everything is chosen; the species filter and the choices are passed on."""
    window = StartWindow(root, Settings(), tmp_path / "choices.json")
    assert window.start_button.instate(["disabled"])
    for name in ("csv", "audio_dir"):
        window.values[name].set(project[name])
    window.check()
    assert "results folder" in window.message.cget("text") and window.start_button.instate(["disabled"])
    window.values["out_dir"].set(project["out_dir"])
    window.check()
    assert window.message.cget("text").startswith("5 detections, 3 with audio") and window.start_button.instate(["!disabled"])
    assert window.species_names == ["Common Crane", "Tawny Owl", "Water Rail"]
    window.species_list.selection_set(0)
    window.values["reviewer"].set("Ann")
    window.start()
    assert [item.species for item in window.session.detections] == ["Common Crane"]
    assert window.session.settings.reviewer == "Ann" and remembered_choices(tmp_path / "choices.json")["csv"] == project["csv"]


def test_start_window_wrong_folder_and_unknown_column(root, project, tmp_path):
    """A wrong folder is explained; a column that is not recognised is asked for."""
    header = ["debut" if name == "start_time" else name for name in HEADER]
    write_rows(Path(project["csv"]), [row(60)], header=header)
    window = StartWindow(root, Settings(**{**project, "audio_dir": str(tmp_path / "nowhere")}), tmp_path / "choices.json")
    assert list(window.column_boxes) == ["start"] and window.start_button.instate(["disabled"])
    window.column_boxes["start"].set("debut")
    window.check()
    assert "Audio folder not found" in window.message.cget("text")
    window.values["audio_dir"].set(project["audio_dir"])
    window.check()
    assert window.start_button.instate(["!disabled"])


def test_window_and_command_line_write_the_same(root, project, tmp_path):
    """The same choices in the start window and in the options give identical results."""
    from review_detections import build_parser, settings_from
    window = StartWindow(root, Settings(**project, reviewer="Ann"), tmp_path / "choices.json")
    window.start()
    options = ["--csv", project["csv"], "--audio", project["audio_dir"], "--recordings", project["recordings_dir"],
               "--out", str(tmp_path / "results 2"), "--reviewer", "Ann"]
    results = []
    for session in (window.session, Session(settings_from(build_parser().parse_args(options)))):
        for item in session.detections:
            session.save(item, "uncertain", "same", [(1.0, 2.0, "Water Rail")])
        rows = read_table(session.reviewed_path).rows
        results.append(([{**row_, "reviewed_at": ""} for row_ in rows],
                        {path.name: sf.read(path)[0].tolist() for path in session.library_dir.rglob("*.wav")}))
    assert results[0] == results[1] and len(results[0][1]) == 4
