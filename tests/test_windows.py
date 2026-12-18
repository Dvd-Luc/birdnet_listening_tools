"""Both windows, driven like a user would (skipped on a computer without a screen)."""
import contextlib
import tkinter as tk
import types
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from conftest import HEADER, row, write_rows
from matplotlib.backend_bases import MouseEvent
from matplotlib.image import AxesImage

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
        return types.SimpleNamespace(button=1, inaxes=window.axes, xdata=x_s, ydata=1.0, x=window.axes.transData.transform((x_s, 0))[0])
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


def wheel(window, step, *modifiers, at=(0.5, 0.5)):
    """Turn the wheel over the spectrogram.

    Args:
        window (ReviewWindow): The window.
        step (float): Notches (a fraction for a trackpad).
        *modifiers (str): Keys held down.
        at (tuple[float, float]): Where, in shares of the spectrogram.
    """
    window.canvas.draw()
    x, y = window.axes.transAxes.transform(at)
    MouseEvent("scroll_event", window.canvas, x, y, step=step, modifiers=modifiers)._process()
    window._draw_view()                                   # what the timer does a few milliseconds later


def test_wheel(opened):
    """Wheel: time; Shift: move; Ctrl, or over the kHz: frequency. The point under the mouse stays in place."""
    wheel(opened, 1, at=(0.2, 0.5))
    start, end = opened.view
    assert end - start == pytest.approx(8) and start + 0.2 * 8 == pytest.approx(26.5, abs=0.01) and opened.f_view is None
    wheel(opened, 1, "shift")
    assert opened.view == pytest.approx((start - 0.8, end - 0.8)) and opened.f_view is None
    view, top = opened.view, opened.f_range[1]
    wheel(opened, 1, "ctrl", at=(0.5, 0.25))
    low, high = opened.f_view
    assert opened.view == view
    assert high - low == pytest.approx(0.8 * top) and low + 0.25 * (high - low) == pytest.approx(0.25 * top, abs=0.01)
    assert opened.axes.get_ylim() == pytest.approx((low, high))
    wheel(opened, -1, at=(-0.03, 0.5))
    assert opened.f_view is None and opened.view == view


def test_moves_are_drawn_together_and_like_a_full_drawing(opened):
    """Many moves give one drawing, and it is the same image as when everything is drawn again."""
    drag(opened, 28.2, 30.0)
    opened.canvas.draw()
    drawings = []
    opened._place, place = lambda: (drawings.append(1), place()), opened._place
    for _ in range(20):
        opened.pan(0.01)
    assert drawings == [] and opened._waiting
    opened._draw_view()
    quick = np.asarray(opened.canvas.buffer_rgba()).copy()
    assert drawings == [1]
    opened.canvas.draw()
    assert np.array_equal(quick, np.asarray(opened.canvas.buffer_rgba()))


def test_image_like_matplotlib(opened):
    """The fast image has the colours of matplotlib's own, also beyond the first frame; only edges of cells may differ."""
    opened.view, opened.f_view = (0.0, 4.0), (0.5, 2.5)
    opened._place()
    fast = opened.image.make_image(opened.canvas.get_renderer())[0]
    own, left, _, _ = AxesImage.make_image(opened.image, opened.canvas.get_renderer())
    n_blank = round(left - opened.axes.bbox.x0)
    assert n_blank > 0 and not fast[:, :n_blank - 1].any() and fast[:, n_blank + 1:, 3].all()
    fast = fast[:own.shape[0], n_blank:n_blank + own.shape[1]]
    own = own[:fast.shape[0], :fast.shape[1]]
    assert (np.abs(fast.astype(int) - own).max(axis=2) <= 4).mean() > 0.9


def test_trackpad_is_not_faster_than_a_wheel(opened):
    """Ten tenths of a notch zoom as much as one notch."""
    for _ in range(10):
        wheel(opened, 0.1)
    assert opened.view[1] - opened.view[0] == pytest.approx(8)


def test_frequency_view(opened):
    """The frequency view stays inside the spectrogram, follows its scrollbar, and goes back to everything."""
    top = opened.f_range[1]
    for _ in range(30):
        opened.zoom_frequency(0.7)
    assert opened.f_view[1] - opened.f_view[0] == pytest.approx(0.2)
    opened._on_f_scrollbar("moveto", "0")
    assert opened.f_view == pytest.approx((top - 0.2, top))
    opened._on_f_scrollbar("moveto", "1")
    assert opened.f_view == pytest.approx((0, 0.2))
    opened.move(1)
    assert opened.f_view == pytest.approx((0, 0.2))        # kept from one detection to the next
    opened.centre()
    assert opened.f_view is None and opened.axes.get_ylim() == pytest.approx((0, top))


def test_frequency_scale(opened):
    """A label every 0.5 kHz up to 12 kHz; closer when zoomed in; in a low window, further apart but still ticks at 0.5."""
    def steps(high, height=4.4):
        opened.figure.set_size_inches(12, height)
        opened.axes.set_ylim(0, high)
        axis = opened.axes.yaxis
        return [round(float(np.diff(ticks())[0]), 6) for ticks in (axis.get_major_locator(), axis.get_minor_locator())]
    assert [steps(high)[0] for high in (12, 4, 3)] == [0.5, 0.5, 0.5]
    assert steps(2)[0] == 0.1 and steps(0.2)[0] == 0.02
    assert steps(24) == [1, 0.5] and steps(12, 2.5) == [1, 0.5]
    opened.axes.set_ylim(0, 12)
    assert opened.axes.yaxis.get_majorticklocs()[0] == 0


def test_a_tone_is_drawn_at_its_frequency(opened):
    """The brightest line of a 1 kHz tone is centred on 1 kHz, whatever the FFT window."""
    opened.audio = np.sin(2 * np.pi * 1000 * np.arange(len(opened.audio)) / opened.rate).astype(np.float32)
    for n_fft in (256, 1024, 8192):
        opened.n_fft.set(n_fft)
        opened.compute()
        image, (_, _, low, high) = opened.image.get_array(), opened.image.get_extent()
        line = image.mean(axis=1).argmax()
        assert low + (line + 0.5) * (high - low) / image.shape[0] == pytest.approx(1.0, abs=1e-6)


def test_values_under_the_mouse(opened):
    """The time and the frequency under the mouse are written, and disappear outside."""
    opened._on_move(types.SimpleNamespace(inaxes=opened.axes, xdata=28.254, ydata=1.2344))
    assert opened.pointer.cget("text").split() == ["28.25", "s", "1234", "Hz"]
    opened._on_leave(None)
    assert opened.pointer.cget("text") == ""


def test_bar_delay(opened, tmp_path):
    """The delay of the bar is used at once and remembered; a text that is no number changes nothing."""
    opened.sound_delay.set("150")
    opened.sound_delay.set("15x")
    assert opened.player.delay_s == 0.15
    opened.close()
    assert remembered_choices(tmp_path / "choices.json")["sound_delay_ms"] == 150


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
