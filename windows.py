"""The two windows of review_detections.py: StartWindow (what to review) and ReviewWindow (the review)."""
import contextlib
import json
import sys
import tkinter as tk
from dataclasses import asdict, fields, replace
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import matplotlib
import numpy as np
import soundfile as sf
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
from matplotlib.image import AxesImage
from matplotlib.patches import Rectangle
from matplotlib.ticker import Locator

from common import Player, compute_spectrogram, visible_part
from detections import REQUIRED, ReviewError, Session, Settings, find_columns, read_table

CHOICES_PATH = Path.home() / ".birdnet_listening_tools.json"      # last choices, on this computer only
REMEMBERED = ("csv", "audio_dir", "out_dir", "recordings_dir", "reviewer", "show_score", "columns", "n_fft", "overlap",
              "f_max", "db_range", "cmap", "sound_delay_ms")
COLOUR_SCALES = {"magma": "magma", "inferno": "inferno", "viridis": "viridis", "cividis": "cividis",
                 "grey": "gray", "grey on white": "gray_r"}           # name shown -> matplotlib colour map
# marks drawn on the spectrogram, for dark and for light backgrounds
MARKS_ON_DARK = {"detection": "cyan", "line": "0.75", "text": "0.85", "sound": "#3fd07f", "moving": "white"}
MARKS_ON_GREEN = {**MARKS_ON_DARK, "sound": "#ff9ad0"}              # green marks would vanish on these two
GREEN_SCALES = ("viridis", "cividis")
MARKS_ON_LIGHT = {"detection": "#0057b8", "line": "0.45", "text": "0.2", "sound": "#1d9a55", "moving": "#c4161c"}
FFT_SIZES = (256, 512, 1024, 2048, 4096, 8192)
OVERLAPS = (50, 75, 87.5)
MIN_VIEW_S = 0.25                  # narrowest view
MIN_VIEW_KHZ = 0.2                 # the same, in frequency
MIN_SOUND_S = 0.05                 # shorter drags are taken as clicks
EDGE_PX = 6                        # a drag starting this close to the edge of the active sound moves the edge
COLOURS = {"yes": "#1a7f4b", "no": "#b3382c", "uncertain": "#8a6d00"}
TITLE = "BirdNET detections: review"
HELP = (("Zoom in time", "scroll up / down"), ("Move left / right", "Shift + scroll"),       # what for, how
        ("Zoom in frequency", "Ctrl + scroll"), ("Select a sound", "click and drag"))
HELP_SCROLL = "(scroll: mouse wheel, or two fingers on the trackpad)"


class SpectrogramImage(AxesImage):
    """An image whose pixels are picked directly in the spectrogram: matplotlib's own way is five times slower."""

    def make_image(self, renderer, magnification=1.0, unsampled=False):
        """Colours of the pixels of the axes: each takes the value of the bin and frame it falls in.

        Args:
            renderer (matplotlib.backend_bases.RendererBase): Not used.
            magnification (float): Image pixels per screen pixel.
            unsampled (bool): Not used.

        Returns:
            tuple[numpy.ndarray, float, float, None]: (RGBA rows from the bottom, left, bottom, no transform).
        """
        values, box = np.asarray(self.get_array()), self.axes.bbox
        left, right, bottom, top = self.get_extent()
        picked = []
        for pixels, (first, last), (low, high), n_cells in (
                (box.height, self.axes.get_ylim(), (bottom, top), values.shape[0]),
                (box.width, self.axes.get_xlim(), (left, right), values.shape[1])):
            n = max(1, round(pixels * magnification))
            picked.append(np.floor((first + (np.arange(n) + 0.5) / n * (last - first) - low) / (high - low) * n_cells).astype(int))
        rows, columns = picked
        inside = [(cells >= 0) & (cells < n) for cells, n in zip(picked, values.shape, strict=True)]
        shown = values[np.ix_(rows.clip(0, values.shape[0] - 1), columns.clip(0, values.shape[1] - 1))]
        lowest, highest = self.get_clim()
        colours = (self.get_cmap()(np.arange(256) / 255) * 255).round().astype(np.uint8)
        image = colours[((shown - lowest) * (255 / (highest - lowest))).clip(0, 255).astype(np.uint8)]
        image[~inside[0]] = 0                              # nothing before the first frame and after the last
        image[:, ~inside[1]] = 0
        return image, box.x0, box.y0, None


class KhzTicks(Locator):
    """Ticks of the frequency axis: a label every 0.5 kHz, closer when zoomed in, further apart only when they do not fit.

    Attributes:
        small (bool): True for the small ticks between the labels.
    """

    LABEL_PX = 13                  # height a label needs

    def __init__(self, small=False):
        """Choose which ticks.

        Args:
            small (bool): True for the small ticks.
        """
        self.small = small

    def steps(self):
        """Steps for the range and the height shown.

        Returns:
            tuple[float, float]: kHz between two labels, between two small ticks.
        """
        low, high = sorted(self.axis.get_view_interval())
        n_fit = max(1, self.axis.axes.bbox.height / self.LABEL_PX)
        pairs = [(0.5, 0.1), (1, 0.5), (2, 0.5), (5, 1), (10, 5)]
        if high - low < 2.5:
            pairs = [(0.02, 0.01), (0.05, 0.01), (0.1, 0.05), *pairs]
        label, small = next((pair for pair in pairs if (high - low) / pair[0] <= n_fit), pairs[-1])
        return label, small if (high - low) / small <= 4 * n_fit else label

    def __call__(self):
        """Where the ticks are.

        Returns:
            numpy.ndarray: kHz.
        """
        return self.tick_values(*sorted(self.axis.get_view_interval()))

    def tick_values(self, vmin, vmax):
        """Ticks of a range.

        Args:
            vmin (float): Lowest frequency, kHz.
            vmax (float): Highest frequency, kHz.

        Returns:
            numpy.ndarray: kHz.
        """
        step = self.steps()[self.small]
        return np.arange(np.ceil(vmin / step - 1e-6), np.floor(vmax / step + 1e-6) + 1) * step


def remembered_choices(path=None):
    """Choices of the last session.

    Args:
        path (Path | None): File to read (default: CHOICES_PATH).

    Returns:
        dict: Values of Settings, {} without a readable file.
    """
    try:
        raw = json.loads((path or CHOICES_PATH).read_text(encoding="utf-8"))
        return {key: raw[key] for key in REMEMBERED if key in raw}
    except (OSError, ValueError, TypeError):
        return {}


def remember_choices(settings, path=None):
    """Save the choices for the next session (a failure is not important).

    Args:
        settings (Settings): The settings.
        path (Path | None): File to write (default: CHOICES_PATH).
    """
    with contextlib.suppress(OSError):
        (path or CHOICES_PATH).write_text(json.dumps({key: asdict(settings)[key] for key in REMEMBERED}, indent=1),
                                          encoding="utf-8")


class StartWindow:
    """Choose the table, the audio, the species and the results folder with the mouse.

    Attributes:
        root (tkinter.Tk): The window.
        session (Session | None): The review to open, once Start is pressed.
    """

    def __init__(self, root, settings, choices_path=None):
        """Build the window and fill it with the settings.

        Args:
            root (tkinter.Tk): Empty window.
            settings (Settings): First values (the last choices, or a YAML file's).
            choices_path (Path | None): Where the choices are remembered.
        """
        self.root, self.base, self.choices_path = root, settings, choices_path
        self.session, self._checked, self._waiting = None, None, None
        root.title(f"{TITLE} - start")
        frame = self.frame = ttk.Frame(root, padding=16)
        frame.grid(sticky="nsew")
        root.columnconfigure(0, weight=1)
        root.rowconfigure(0, weight=1)
        frame.columnconfigure(1, weight=1)
        frame.rowconfigure(5, weight=1)
        self.values = {name: tk.StringVar(root, getattr(settings, name))
                       for name in ("csv", "audio_dir", "recordings_dir", "out_dir", "reviewer")}
        self.show_score = tk.BooleanVar(root, settings.show_score)

        self._path_row(0, "Detections (CSV)", "csv", self._browse_csv)
        self.columns_frame = ttk.Frame(frame)            # only shown when a column is not recognised
        self.columns_frame.grid(row=1, column=1, sticky="w", pady=2)
        self.column_boxes = {}
        self._path_row(2, "Audio folder", "audio_dir", lambda: self._browse_folder("audio_dir"))
        self._path_row(3, "Original recordings (optional)", "recordings_dir", lambda: self._browse_folder("recordings_dir"))
        self._path_row(4, "Results folder", "out_dir", lambda: self._browse_folder("out_dir"))

        ttk.Label(frame, text="Species (none selected = all)").grid(row=5, column=0, sticky="nw", pady=4)
        box = ttk.Frame(frame)
        box.grid(row=5, column=1, columnspan=2, sticky="nsew", pady=4)
        box.columnconfigure(0, weight=1)
        box.rowconfigure(0, weight=1)
        self.species_list = tk.Listbox(box, selectmode="extended", height=10, exportselection=False)
        self.species_list.grid(row=0, column=0, sticky="nsew")
        bar = ttk.Scrollbar(box, command=self.species_list.yview)
        bar.grid(row=0, column=1, sticky="ns")
        self.species_list.configure(yscrollcommand=bar.set)
        self.species_list.bind("<<ListboxSelect>>", lambda _event: self.check())
        ttk.Button(box, text="All species", command=self._all_species).grid(row=1, column=0, sticky="w", pady=2)
        self.species_names = []

        ttk.Label(frame, text="Your name").grid(row=6, column=0, sticky="w", pady=4)
        ttk.Entry(frame, textvariable=self.values["reviewer"]).grid(row=6, column=1, sticky="ew")
        ttk.Checkbutton(frame, text="Show BirdNET's score before I answer", variable=self.show_score).grid(row=7, column=1, sticky="w")
        self.message = ttk.Label(frame, text="", wraplength=620)
        self.message.grid(row=8, column=0, columnspan=3, sticky="w", pady=(10, 4))
        self.start_button = ttk.Button(frame, text="Start", command=self.start)
        self.start_button.grid(row=9, column=2, sticky="e")
        for name in ("csv", "audio_dir", "recordings_dir", "out_dir"):
            self.values[name].trace_add("write", lambda *_: self._check_soon())
        self.check()
        for k, name in enumerate(self.species_names):    # species of a YAML file
            if name in settings.species:
                self.species_list.selection_set(k)
        if settings.species:
            self.check()

    def _path_row(self, row, text, name, command):
        """One line: a label, a path and its Browse button.

        Args:
            row (int): Grid row.
            text (str): Label.
            name (str): Setting.
            command (Callable): What Browse does.
        """
        ttk.Label(self.frame, text=text).grid(row=row, column=0, sticky="w", pady=4, padx=(0, 10))
        ttk.Entry(self.frame, textvariable=self.values[name], width=60).grid(row=row, column=1, sticky="ew")
        ttk.Button(self.frame, text="Browse…", command=command).grid(row=row, column=2, padx=(6, 0))

    def _browse_csv(self):
        """Choose the table; the results folder defaults to a folder beside it."""
        folder = str(Path(self.values["csv"].get()).parent) if self.values["csv"].get() else None
        path = filedialog.askopenfilename(parent=self.root, title="Table of detections", initialdir=folder,
                                          filetypes=[("Tables", "*.csv *.txt *.tsv"), ("All files", "*")])
        if path:
            self.values["csv"].set(path)
            if not self.values["out_dir"].get():
                self.values["out_dir"].set(str(Path(path).parent / "review"))

    def _browse_folder(self, name):
        """Choose a folder.

        Args:
            name (str): Setting.
        """
        path = filedialog.askdirectory(parent=self.root, initialdir=self.values[name].get() or None)
        if path:
            self.values[name].set(path)

    def _all_species(self):
        """Clear the selection of species: everything is reviewed."""
        self.species_list.selection_clear(0, "end")
        self.check()

    def _check_soon(self):
        """Check once the typing stops (reading a folder at every key would be slow)."""
        if self._waiting:
            self.root.after_cancel(self._waiting)
        self._waiting = self.root.after(400, self.check)

    def settings(self):
        """The settings as chosen in the window.

        Returns:
            Settings: The start settings, with the window's values.
        """
        chosen = {name: value.get().strip() for name, value in self.values.items()}
        columns = {**self.base.columns, **{what: box.get() for what, box in self.column_boxes.items() if box.get()}}
        species = [self.species_names[k] for k in self.species_list.curselection()]
        return replace(self.base, **chosen, show_score=self.show_score.get(), columns=columns, species=species)

    def _show_columns(self, settings):
        """Ask for the columns that were not recognised, and drop earlier choices that do not fit the table.

        Args:
            settings (Settings): Settings (csv).

        Returns:
            Settings: The same, with columns that exist in this table.
        """
        header = read_table(settings.csv).header
        settings = replace(settings, columns={what: name for what, name in settings.columns.items() if name in header})
        unknown = [what for what in REQUIRED if not find_columns(header)[what]]
        if list(self.column_boxes) != unknown or any(box.header != header for box in self.column_boxes.values()):
            for child in self.columns_frame.winfo_children():
                child.destroy()
            self.column_boxes = {}
            for k, what in enumerate(unknown):
                ttk.Label(self.columns_frame, text=f"Column of the {what}:").grid(row=k, column=0, sticky="w", padx=(0, 6))
                box = ttk.Combobox(self.columns_frame, values=header, state="readonly", width=30)
                box.header = header
                box.set(settings.columns.get(what, ""))
                box.grid(row=k, column=1, pady=1)
                box.bind("<<ComboboxSelected>>", lambda _event: self.check())
                self.column_boxes[what] = box
        return settings

    def _fill_species(self, session):
        """List the species of the table with their counts, keeping the selection.

        Args:
            session (Session): The session being checked.
        """
        selected = {self.species_names[k] for k in self.species_list.curselection()}
        counts = session.species_counts()
        self.species_names = list(counts)
        self.species_list.delete(0, "end")
        for k, (name, (total, done)) in enumerate(counts.items()):
            self.species_list.insert("end", f"{name}   ({total}" + (f", {done} reviewed)" if done else ")"))
            if name in selected:
                self.species_list.selection_set(k)

    def check(self):
        """Say what was found, or what is missing; Start only works when everything is there."""
        self._waiting, self._checked = None, None
        settings = self.settings()
        try:
            if settings.csv:
                settings = self._show_columns(settings)
                if settings.species and not set(settings.species) <= set(self._species_of(settings)):
                    settings = replace(settings, species=[])           # another table was chosen
            session = Session(settings)
            self._fill_species(session)
            text = session.summary()
            others = {answer["reviewer"] for answer in session.answers if answer["review"]} - {settings.reviewer, ""}
            if others:
                text += (f".\nNote: this results folder holds answers by {', '.join(sorted(others))}. To give a second "
                         "opinion without replacing them, choose another results folder.")
            if session.missing:
                text += f".\n{len(session.missing)} detections have no audio here: they are kept, not answered, in the results."
            ready = bool(session.detections)
            if not ready:
                text += "\nNo audio found for these detections: check the audio folder."
            self._checked = session if ready else None
        except ReviewError as err:
            text, ready = str(err)[:1].upper() + str(err)[1:], False
        self.message.configure(text=text)
        self.start_button.state(["!disabled"] if ready else ["disabled"])

    @staticmethod
    def _species_of(settings):
        """Species of a table.

        Args:
            settings (Settings): Settings (csv, columns).

        Returns:
            list[str]: Species, [] when the column is unknown.
        """
        table = read_table(settings.csv)
        column = find_columns(table.header, settings.columns)["species"]
        return [row[column] for row in table.rows] if column else []

    def start(self):
        """Keep the session to review, remember the choices and close the window."""
        if self._waiting:
            self.root.after_cancel(self._waiting)
        self.check()
        if self._checked is None:
            return
        self.session = self._checked
        remember_choices(self.session.settings, self.choices_path)
        self.root.destroy()


class ReviewWindow:
    """The review: spectrogram, answer buttons, comment and selected sounds, one detection at a time.

    Attributes:
        session (Session): Detections, answers and results.
        items (list[Detection]): Detections of this session, in order.
        k (int): Index of the one shown.
        sounds (list[list]): Its selected sounds: [start, end, species], seconds of the stretch shown.
        active (int | None): Index of the sound being edited.
        review (str): Its answer ("" = none yet).
        audio (numpy.ndarray): Mono samples of the stretch.
        view (tuple[float, float]): Visible time range, seconds.
        f_view (tuple[float, float] | None): Visible frequencies, kHz (None: all).
    """

    def __init__(self, root, session, limit=None, choices_path=None):
        """Build the window and open the first detection without an answer.

        Args:
            root (tkinter.Tk): Empty window.
            session (Session): The review.
            limit (int | None): At most this many unanswered detections in this session.
            choices_path (Path | None): Where the choices are remembered.
        """
        self.root, self.session, self.choices_path = root, session, choices_path
        settings = session.settings
        todo = {item.row_number for item in session.todo()[:limit]}
        self.items = [item for item in session.detections if item.row_number in todo or session.answer_of(item)["review"]]
        if not self.items:
            raise ReviewError("nothing to review")
        self.player = Player(settings.sound_delay_ms / 1000)
        self.active, self.sounds, self._drag, self._artists, self.f_view = None, [], None, [], None
        self.species_names = list(session.species_counts())
        self.n_fft, self.overlap = tk.StringVar(root, settings.n_fft), tk.StringVar(root, f"{settings.overlap:g}")
        self.db_range, self.f_max = tk.DoubleVar(root, settings.db_range), tk.StringVar(root)
        self.others = tk.BooleanVar(root, True)
        self.sound_delay = tk.StringVar(root, f"{settings.sound_delay_ms:g}")
        self.sound_delay.trace_add("write", lambda *_: self._set_delay())
        if settings.cmap not in matplotlib.colormaps:
            raise ReviewError(f"cmap: no colour scale '{settings.cmap}'")
        self.scales = dict(COLOUR_SCALES)
        if settings.cmap not in self.scales.values():              # another matplotlib scale, from a YAML file
            self.scales[settings.cmap] = settings.cmap
        self.scale = tk.StringVar(root, next(name for name, cmap in self.scales.items() if cmap == settings.cmap))
        self.marks = MARKS_ON_DARK
        root.title(TITLE)
        self._build_top()
        self._build_spectrogram()
        self._build_settings()
        self._build_sounds()
        self._build_answer()
        self._bind_keys()
        self._apply_colours()
        root.protocol("WM_DELETE_WINDOW", self.close)
        first = next((k for k, item in enumerate(self.items) if item.row_number in todo), 0)
        self.show(first)

    # ---- building
    def _build_top(self):
        """Header: species and score, then file, site, date and progress."""
        frame = ttk.Frame(self.root, padding=(12, 8, 12, 2))
        frame.pack(fill="x")
        self.headline = ttk.Label(frame, font=("TkDefaultFont", 15, "bold"))
        self.headline.pack(side="left")
        self.progress = ttk.Label(frame)
        self.progress.pack(side="right")
        self.details = ttk.Label(self.root, padding=(12, 0, 12, 4))
        self.details.pack(fill="x")

    def _build_spectrogram(self):
        """Spectrogram, its two scrollbars, how to move in it, and the time and frequency under the mouse."""
        self.figure = Figure(figsize=(12, 4.4))
        self.axes = self.figure.add_axes([0.05, 0.11, 0.94, 0.87])     # fixed: recomputing margins made scrolling slow
        self.image = SpectrogramImage(self.axes, origin="lower", interpolation="nearest")
        self.image.set_data(np.zeros((2, 2)))
        self.image.set_clip_path(self.axes.patch)
        self.axes.add_image(self.image)
        self.axes.set_xlabel("time in the audio shown (s)")
        self.axes.set_ylabel("frequency (kHz)")
        self.axes.yaxis.set_major_locator(KhzTicks())
        self.axes.yaxis.set_minor_locator(KhzTicks(small=True))
        self.axes.tick_params(axis="y", labelsize=8)
        # the playhead and the span being dragged move all the time: drawn alone, over a copy of the rest
        self.playhead = self.axes.axvline(0, color="white", lw=1.4, visible=False, animated=True)
        self.drag_span = Rectangle((0, 0), 0, 1, transform=self.axes.get_xaxis_transform(), facecolor="white", alpha=0.3,
                                   visible=False, animated=True)
        self.axes.add_patch(self.drag_span)
        # moving in time changes neither the kHz nor the titles, slow to draw: the rest is drawn alone, over a copy of them
        self._still, self._background, self._waiting = None, None, None
        self._view_artists = [self.image, self.axes.xaxis, *self.axes.spines.values()]
        for artist in self._view_artists:
            artist.set_animated(True)
        frame = ttk.Frame(self.root, padding=(8, 0))
        frame.pack(fill="both", expand=True)
        self.canvas = FigureCanvasTkAgg(self.figure, master=frame)
        self.f_scrollbar = ttk.Scrollbar(frame, orient="vertical", command=self._on_f_scrollbar)
        self.f_scrollbar.pack(side="right", fill="y")
        self.canvas.get_tk_widget().pack(side="left", fill="both", expand=True)
        self.scrollbar = ttk.Scrollbar(self.root, orient="horizontal", command=self._on_scrollbar)
        self.scrollbar.pack(fill="x", padx=12)
        frame = ttk.Frame(self.root, padding=(12, 2))
        frame.pack(fill="x")
        for purpose, gesture in HELP:
            ttk.Label(frame, text=f"{purpose}:", font=("TkDefaultFont", 9, "bold")).pack(side="left")
            ttk.Label(frame, text=gesture, font=("TkDefaultFont", 9)).pack(side="left", padx=(4, 18))
        ttk.Label(frame, text=HELP_SCROLL, font=("TkDefaultFont", 9)).pack(side="left")
        self.pointer = ttk.Label(frame, font=("TkDefaultFont", 10, "bold"))
        self.pointer.pack(side="right")
        for name, action in (("button_press_event", self._on_press), ("motion_notify_event", self._on_move),
                             ("button_release_event", self._on_release), ("scroll_event", self._on_wheel),
                             ("axes_leave_event", self._on_leave), ("draw_event", self._on_draw)):
            self.canvas.mpl_connect(name, action)

    def _build_settings(self):
        """Line of spectrogram settings: FFT window, overlap, highest frequency, contrast, view."""
        frame = ttk.Frame(self.root, padding=(12, 4))
        frame.pack(fill="x")
        ttk.Label(frame, text="FFT window").pack(side="left")
        self._choice(frame, self.n_fft, FFT_SIZES, 6, self.compute)
        ttk.Label(frame, text="overlap %").pack(side="left", padx=(8, 0))
        self._choice(frame, self.overlap, OVERLAPS, 5, self.compute)
        self.resolution = ttk.Label(frame, width=15)
        self.resolution.pack(side="left", padx=6)
        ttk.Label(frame, text="up to (kHz)").pack(side="left")
        self.f_max_box = self._choice(frame, self.f_max, (), 6, self._all_frequencies)
        ttk.Label(frame, text="colours").pack(side="left", padx=(8, 0))
        self._choice(frame, self.scale, self.scales, 13, self.recolour)
        ttk.Label(frame, text="contrast").pack(side="left", padx=(8, 0))
        ttk.Scale(frame, from_=100, to=25, variable=self.db_range, length=90, command=lambda _value: self.draw()).pack(side="left")
        ttk.Label(frame, text="bar delay (ms)").pack(side="left", padx=(8, 0))
        box = ttk.Spinbox(frame, textvariable=self.sound_delay, from_=0, to=1000, increment=20, width=5)
        box.bind("<Return>", lambda _event: self.canvas.get_tk_widget().focus_set())
        box.pack(side="left", padx=2)
        ttk.Button(frame, text="Whole clip", command=lambda: self.set_view(0, self.length_s)).pack(side="right")
        ttk.Button(frame, text="Back to the detection", command=self.centre).pack(side="right", padx=4)

    def _choice(self, parent, variable, values, width, action):
        """A drop-down list.

        Args:
            parent (ttk.Frame): Where it goes.
            variable (tkinter.StringVar): Its value.
            values (Sequence): Choices.
            width (int): Width in characters.
            action (Callable): Called after a choice.

        Returns:
            ttk.Combobox: The list.
        """
        box = ttk.Combobox(parent, textvariable=variable, values=[str(value) for value in values], width=width, state="readonly")
        box.bind("<<ComboboxSelected>>", lambda _event: (action(), self.canvas.get_tk_widget().focus_set()))
        box.pack(side="left", padx=2)
        return box

    def _build_sounds(self):
        """Line about the selected sounds: which one is active, its species, delete, play."""
        frame = ttk.Frame(self.root, padding=(12, 2))
        frame.pack(fill="x")
        ttk.Button(frame, text="▶ Detection", command=self.play_detection).pack(side="left")
        ttk.Button(frame, text="▶ Visible part", command=self.play_view).pack(side="left", padx=4)
        self.play_sound_button = ttk.Button(frame, text="▶ Selected sound", command=self.play_sound)
        self.play_sound_button.pack(side="left")
        ttk.Label(frame, text="   Species of the selected sound").pack(side="left")
        self.species = tk.StringVar(self.root)
        self.species_box = ttk.Combobox(frame, textvariable=self.species, values=self.species_names, width=28)
        self.species_box.pack(side="left", padx=4)
        self.species_box.bind("<<ComboboxSelected>>", lambda _event: (self.name_sound(), self.canvas.get_tk_widget().focus_set()))
        self.species_box.bind("<Return>", lambda _event: (self.name_sound(), self.canvas.get_tk_widget().focus_set()))
        self.species_box.bind("<FocusOut>", lambda _event: self.name_sound())
        self.delete_button = ttk.Button(frame, text="Delete the sound", command=self.delete_sound)
        self.delete_button.pack(side="left")
        ttk.Checkbutton(frame, text="other BirdNET detections (grey)", variable=self.others, command=self.draw).pack(side="right")
        self.sounds_label = ttk.Label(frame)
        self.sounds_label.pack(side="right", padx=12)

    def _build_answer(self):
        """Comment, answer buttons, previous / next, and the message line."""
        frame = ttk.Frame(self.root, padding=(12, 2))
        frame.pack(fill="x")
        ttk.Label(frame, text="Comment").pack(side="left")
        self.comment = tk.StringVar(self.root)
        self.comment_box = ttk.Entry(frame, textvariable=self.comment)
        self.comment_box.pack(side="left", fill="x", expand=True, padx=6)
        for key in ("<Return>", "<Escape>"):
            self.comment_box.bind(key, lambda _event: self.canvas.get_tk_widget().focus_set())
        frame = ttk.Frame(self.root, padding=(12, 6))
        frame.pack(fill="x")
        ttk.Button(frame, text="◀ Previous", command=lambda: self.move(-1)).pack(side="left")
        self.buttons = {}
        for answer, text in (("yes", "Yes (y)"), ("no", "No (n)"), ("uncertain", "Uncertain (u)")):
            button = tk.Button(frame, text=text, width=14, pady=6, command=lambda answer=answer: self.answer(answer))
            button.pack(side="left", padx=6)
            self.buttons[answer] = button
        self.plain_button = (button.cget("background"), button.cget("foreground"))
        ttk.Button(frame, text="Next ▶", command=lambda: self.move(1)).pack(side="left")
        self.message = ttk.Label(frame)
        self.message.pack(side="left", padx=12)

    def _bind_keys(self):
        """Keyboard shortcuts; they do nothing while a text box is being used."""
        actions = {"y": lambda: self.answer("yes"), "n": lambda: self.answer("no"), "u": lambda: self.answer("uncertain"),
                   "<space>": self.play_best, "v": self.play_view, "<Delete>": self.delete_sound,
                   "<BackSpace>": self.delete_sound, "<Left>": lambda: self.pan(-0.25), "<Right>": lambda: self.pan(0.25),
                   "<Up>": lambda: self.zoom(0.7), "<Down>": lambda: self.zoom(1 / 0.7),
                   "<Control-Up>": lambda: self.zoom_frequency(0.7), "<Control-Down>": lambda: self.zoom_frequency(1 / 0.7),
                   "b": lambda: self.move(-1), "<Prior>": lambda: self.move(-1), "<Next>": lambda: self.move(1)}
        actions |= {key.upper(): action for key, action in actions.items() if len(key) == 1}      # Caps Lock
        for key, action in actions.items():
            self.root.bind(key, lambda event, action=action: self._on_key(event, action))

    @staticmethod
    def _on_key(event, action):
        """Run a shortcut, unless the key was typed in a text box.

        Args:
            event (tkinter.Event): The key press.
            action (Callable): What the shortcut does.
        """
        if not isinstance(event.widget, ttk.Entry):              # drop-down lists are entries too
            action()

    # ---- one detection
    def item(self):
        """The detection shown.

        Returns:
            Detection: It.
        """
        return self.items[self.k]

    def detection_span(self):
        """Where the detection lies in the stretch shown.

        Returns:
            tuple[float, float]: (start, end), seconds.
        """
        item = self.item()
        shift = item.source.offset_s + item.source.load_start_s
        return item.start_s - shift, item.end_s - shift

    def show(self, k):
        """Open a detection: read its audio, its earlier answer and its sounds.

        Args:
            k (int): Index in self.items.
        """
        self.player.stop()
        self.k, self.active, self._drag, self._warned = k, None, None, False
        item = self.item()
        answer = self.session.answer_of(item)
        self.review = answer["review"]
        self.comment.set(answer["comment"])
        self.sounds = [list(sound) for sound in self.session.sounds_of(item)]
        source = item.source
        rate = sf.info(str(source.path)).samplerate
        audio, self.rate = sf.read(str(source.path), start=round(source.load_start_s * rate), dtype="float32", always_2d=True,
                                   frames=round((source.load_end_s - source.load_start_s) * rate))
        self.audio = audio.mean(axis=1)
        self.length_s = len(self.audio) / self.rate
        choices = [f"{khz:g}" for khz in (2, 4, 6, 8, 10, 12, 16, 20, 24) if khz * 1000 < self.rate / 2] + [f"{self.rate / 2000:g}"]
        self.f_max_box.configure(values=choices)
        wanted = self.f_max.get() or f"{self.session.settings.f_max / 1000:g}"
        self.f_max.set(wanted if wanted in choices else choices[-1])
        self.view = self._centred()
        self.compute()
        self._say("")
        self._refresh_text()

    def _centred(self):
        """View of view_seconds centred on the detection.

        Returns:
            tuple[float, float]: (start, end), inside the stretch.
        """
        start, end = self.detection_span()
        width = min(self.session.settings.view_seconds, self.length_s)
        left = min(max((start + end - width) / 2, 0), self.length_s - width)
        return left, left + width

    def _refresh_text(self):
        """Header, progress, buttons and sound line for the current state."""
        item, session = self.item(), self.session
        hidden = not session.settings.show_score and not self.review
        score = "score hidden until you answer" if hidden else f"score {item.score}" if item.score else ""
        self.headline.configure(text="   ".join(filter(None, [item.species, score])))
        when = item.time.strftime("%d/%m/%Y   %H:%M:%S") if item.time else "date unknown"
        self.details.configure(text="     ".join(filter(None, [item.recording, f"site: {item.site}" if item.site else "", when,
                                                              f"{item.start_s:g}-{item.end_s:g} s in the recording"])))
        done = sum(bool(session.answer_of(other)["review"]) for other in self.items)
        self.progress.configure(text=f"detection {self.k + 1} / {len(self.items)}     {done} answered")
        for answer, button in self.buttons.items():
            chosen = answer == self.review
            button.configure(background=COLOURS[answer] if chosen else self.plain_button[0],
                             foreground="white" if chosen else self.plain_button[1])
        state = ["disabled"] if self.active is None else ["!disabled"]
        for widget in (self.play_sound_button, self.delete_button, self.species_box):
            widget.state(state)
        self.species.set("" if self.active is None else self.sounds[self.active][2])
        n_sounds = len(self.sounds)
        self.sounds_label.configure(text="no sound selected" if not n_sounds
                                    else f"{n_sounds} sound{'s' if n_sounds > 1 else ''} selected")

    def _say(self, text):
        """Show a message beside the buttons.

        Args:
            text (str): The message.
        """
        self.message.configure(text=text)

    # ---- answering and moving
    def answer(self, review):
        """Answer, save, and open the next detection without an answer.

        Args:
            review (str): "yes", "no" or "uncertain".
        """
        self.name_sound()
        rejected = [k for k, sound in enumerate(self.sounds) if sound[2] == self.item().species]
        if review == "no" and rejected and not self._warned:       # else the library would hold it under the wrong name
            self._warned, self.active = True, rejected[0]
            self.draw()
            self._refresh_text()
            self._say(f"a selected sound is still named {self.item().species}: change its species, or No again to keep it")
            return
        before, self.review = self.review, review
        if not self.save():
            self.review = before
            return
        waiting = [k for k, item in enumerate(self.items) if not self.session.answer_of(item)["review"]]
        if waiting:
            self.show(next((k for k in waiting if k > self.k), waiting[0]))
            self._say(f"saved: {review}")
        else:
            self._refresh_text()
            self._say(f"saved: {review}. All the detections have an answer: you can close the window")

    def move(self, step):
        """Open the previous or the next detection; what was typed or selected is saved.

        Args:
            step (int): -1 or 1.
        """
        self.name_sound()
        if 0 <= self.k + step < len(self.items) and self.save():
            self.show(self.k + step)

    def save(self):
        """Save the detection shown.

        Returns:
            bool: False if it could not be saved (the user was told; nothing is lost).
        """
        try:
            self.session.save(self.item(), self.review, self.comment.get(), [tuple(sound) for sound in self.sounds])
        except (OSError, RuntimeError) as err:
            messagebox.showerror("Not saved", f"The results could not be written:\n{err}\n\n"
                                 "If the results are open in Excel, close them, then try again.", parent=self.root)
            return False
        return True

    def close(self):
        """Save, remember the display settings and close."""
        self.name_sound()
        if not self.save() and not messagebox.askyesno("Close anyway?", "The last detection is not saved. Close anyway?",
                                                       parent=self.root):
            return
        self.player.stop()
        if self._waiting:
            self.root.after_cancel(self._waiting)
        remember_choices(replace(self.session.settings, n_fft=int(self.n_fft.get()), overlap=float(self.overlap.get()),
                                 f_max=float(self.f_max.get()) * 1000, db_range=float(self.db_range.get()),
                                 cmap=self.scales[self.scale.get()], sound_delay_ms=self.player.delay_s * 1000), self.choices_path)
        self.root.destroy()

    # ---- selected sounds
    def name_sound(self):
        """Give the active sound the species written in the box."""
        name = self.species.get().strip()
        if self.active is None or not name or name == self.sounds[self.active][2]:
            return
        self.sounds[self.active][2] = name
        self.draw()
        if name not in self.species_names:
            self._say(f"'{name}' is not a species of the table: check the spelling")

    def delete_sound(self):
        """Delete the active sound."""
        if self.active is not None:
            del self.sounds[self.active]
            self.active = None
            self.draw()
            self._refresh_text()

    def _edge_near(self, event):
        """Edge of the active sound under the mouse.

        Args:
            event (matplotlib.backend_bases.MouseEvent): The mouse.

        Returns:
            int | None: 0 (start), 1 (end) or None.
        """
        if self.active is None:
            return None
        pixels = [self.axes.transData.transform((self.sounds[self.active][side], 0))[0] for side in (0, 1)]
        side = min((0, 1), key=lambda k: abs(pixels[k] - event.x))
        return side if abs(pixels[side] - event.x) <= EDGE_PX else None

    def _on_press(self, event):
        """Start of a drag: a new sound, or an edge of the active one.

        Args:
            event (matplotlib.backend_bases.MouseEvent): The mouse.
        """
        self.canvas.get_tk_widget().focus_set()
        if event.button != 1 or event.inaxes is not self.axes:
            return
        self.name_sound()
        edge = self._edge_near(event)
        if edge is None:
            self._drag = (event.xdata, event.xdata, None)
        else:
            start, end, _ = self.sounds[self.active]
            self._drag = (end if edge == 0 else start, event.xdata, self.active)

    def _on_move(self, event):
        """Say the time and frequency under the mouse; during a drag, show the span being drawn.

        Args:
            event (matplotlib.backend_bases.MouseEvent): The mouse.
        """
        if event.inaxes is self.axes:
            self.pointer.configure(text=f"{event.xdata:.2f} s     {event.ydata * 1000:.0f} Hz")
        if self._drag is None or event.xdata is None or event.inaxes is not self.axes:
            return
        self._drag = (self._drag[0], min(max(event.xdata, 0.0), self.length_s), self._drag[2])
        self.drag_span.set(x=min(self._drag[:2]), width=abs(self._drag[1] - self._drag[0]), visible=True)
        self._draw_moving()

    def _on_leave(self, _event):
        """The mouse left the spectrogram."""
        self.pointer.configure(text="")

    def _on_release(self, event):
        """End of a drag: keep the sound; a simple click chooses the sound under the mouse.

        Args:
            event (matplotlib.backend_bases.MouseEvent): The mouse.
        """
        if self._drag is None or event.button != 1:
            return
        (a, b, edited), self._drag = self._drag, None
        self.drag_span.set_visible(False)
        start, end = max(0.0, min(a, b)), min(self.length_s, max(a, b))
        if end - start < MIN_SOUND_S:
            if edited is None:
                under = [k for k, (left, right, _) in enumerate(self.sounds) if left <= a <= right]
                self.active = min(under, key=lambda k: self.sounds[k][1] - self.sounds[k][0], default=None)
        elif edited is not None:
            self.sounds[edited][:2] = [start, end]
        else:
            self.sounds.append([start, end, self.item().species])
            self.active = len(self.sounds) - 1
        self.draw()
        self._refresh_text()

    # ---- playing
    def _play(self, start, end):
        """Play a stretch, or stop if something is playing.

        Args:
            start (float): Start, seconds.
            end (float): End, seconds.
        """
        if self.player.position() is not None:
            self.player.stop()
            return
        try:
            self.player.play(self.audio, self.rate, max(0.0, start), min(self.length_s, end))
        except Exception as err:                         # no sound device, missing library
            self._say(f"cannot play the sound: {err}")
            return
        self._follow()

    def _follow(self):
        """Move the playhead until the sound ends."""
        position = self.player.position()
        self.playhead.set_visible(position is not None)
        if position is not None:
            self.playhead.set_xdata([position, position])
            self.root.after(30, self._follow)
        self._draw_moving()

    def _set_delay(self):
        """Use the delay typed in the box (kept as it was while the text is no number)."""
        with contextlib.suppress(ValueError):
            self.player.delay_s = min(max(float(self.sound_delay.get()), 0.0), 2000.0) / 1000

    def play_detection(self):
        """Play the detection."""
        self._play(*self.detection_span())

    def play_view(self):
        """Play what is visible."""
        self._play(*self.view)

    def play_sound(self):
        """Play the active sound."""
        if self.active is not None:
            self._play(*self.sounds[self.active][:2])

    def play_best(self):
        """Play the active sound, else the detection."""
        (self.play_detection if self.active is None else self.play_sound)()

    # ---- view
    def set_view(self, start, width):
        """Show a time range, kept inside the stretch.

        Args:
            start (float): Start, seconds.
            width (float): Width, seconds.
        """
        width = min(max(width, MIN_VIEW_S), self.length_s)
        start = min(max(start, 0.0), self.length_s - width)
        self.view = (start, start + width)
        self._draw_soon()

    def centre(self):
        """Back to the detection, at the first zoom, with all the frequencies."""
        self.view, self.f_view = self._centred(), None
        self.draw()

    def zoom(self, factor, pivot=None):
        """Zoom in time.

        Args:
            factor (float): New width / old width.
            pivot (float | None): Time that stays in place (None: the middle).
        """
        start, end = self.view
        pivot = (start + end) / 2 if pivot is None else pivot
        width = min(max((end - start) * factor, MIN_VIEW_S), self.length_s)
        self.set_view(pivot - (pivot - start) / (end - start) * width, width)

    def pan(self, share):
        """Move the view.

        Args:
            share (float): Share of its width (negative: to the left).
        """
        start, end = self.view
        self.set_view(start + share * (end - start), end - start)

    def set_f_view(self, low, width):
        """Show a range of frequencies, kept inside those computed.

        Args:
            low (float): Lowest frequency, kHz.
            width (float): Width, kHz.
        """
        bottom, top = self.f_range
        width = min(max(width, MIN_VIEW_KHZ), top - bottom)
        low = min(max(low, bottom), top - width)
        self.f_view = None if width >= top - bottom else (low, low + width)
        self._draw_soon()

    def zoom_frequency(self, factor, pivot=None):
        """Zoom in frequency.

        Args:
            factor (float): New width / old width.
            pivot (float | None): Frequency that stays in place, kHz (None: the middle).
        """
        low, high = self.f_view or self.f_range
        pivot = (low + high) / 2 if pivot is None else pivot
        width = min(max((high - low) * factor, MIN_VIEW_KHZ), self.f_range[1] - self.f_range[0])
        self.set_f_view(pivot - (pivot - low) / (high - low) * width, width)

    def _all_frequencies(self):
        """Another highest frequency was chosen: compute it and show everything up to it."""
        self.f_view = None
        self.compute()

    @staticmethod
    def _notches(event):
        """How far the wheel turned; a trackpad sends many small moves, each worth a fraction of a notch.

        Args:
            event (matplotlib.backend_bases.MouseEvent): The wheel.

        Returns:
            float: Notches, positive upwards.
        """
        small_units = sys.platform == "darwin" and tk.TkVersion < 8.7       # there 1 per move, elsewhere 120 per notch
        return min(max(event.step * (36 if small_units else 1), -3.0), 3.0)

    def _on_wheel(self, event):
        """Wheel or two fingers: zoom in time around the mouse; with Shift, move; with Ctrl or over the kHz, zoom in frequency.

        Moving two fingers sideways arrives as Shift + wheel on Windows and Mac (Tk does not receive it on Linux).

        Args:
            event (matplotlib.backend_bases.MouseEvent): The wheel.
        """
        box, notches = self.axes.bbox, self._notches(event)
        on_scale = event.x < box.x0 and box.y0 <= event.y <= box.y1
        if not on_scale and event.inaxes is not self.axes:
            return
        (start, end), (low, high) = self.view, self.f_view or self.f_range      # the image may be a little late on them
        time_s = start + (event.x - box.x0) / box.width * (end - start)
        khz = low + (event.y - box.y0) / box.height * (high - low)
        if on_scale or event.modifiers & {"ctrl", "cmd"}:
            self.zoom_frequency(0.8 ** notches, khz)
        elif "shift" in event.modifiers:
            self.pan(-0.1 * notches)
        else:
            self.zoom(0.8 ** notches, time_s)

    def _on_f_scrollbar(self, action, amount, unit=None):
        """Frequency scrollbar moved (its top is the highest frequency).

        Args:
            action (str): "moveto" or "scroll".
            amount (str): Position (0-1) or steps.
            unit (str | None): "units" or "pages".
        """
        low, high = self.f_view or self.f_range
        bottom, top = self.f_range
        if action == "moveto":
            high_wanted = top - float(amount) * (top - bottom)
        else:
            high_wanted = high - int(amount) * (0.1 if unit == "units" else 0.9) * (high - low)
        self.set_f_view(high_wanted - (high - low), high - low)

    def _on_scrollbar(self, action, amount, unit=None):
        """Scrollbar moved.

        Args:
            action (str): "moveto" or "scroll".
            amount (str): Position (0-1) or steps.
            unit (str | None): "units" or "pages".
        """
        start, end = self.view
        if action == "moveto":
            self.set_view(float(amount) * self.length_s, end - start)
        else:
            self.pan(int(amount) * (0.1 if unit == "units" else 0.9))

    # ---- drawing
    def compute(self):
        """Compute the spectrogram with the chosen FFT window and overlap, then draw it."""
        n_fft = int(self.n_fft.get())
        self.hop = max(1, round(n_fft * (1 - float(self.overlap.get()) / 100)))
        self.spec, low, high = compute_spectrogram(self.audio, self.rate, n_fft, self.hop, 0.0, float(self.f_max.get()) * 1000)
        half_bin = self.rate / n_fft / 2000                 # a bin is drawn around its frequency, not above it
        self.f_edges = (low / 1000 - half_bin, high / 1000 - half_bin)
        self.f_range = (low / 1000, high / 1000 - half_bin)
        self.top_db = float(np.percentile(self.spec[:, ::max(1, self.spec.shape[1] // 2000)], 99.5))
        self.resolution.configure(text=f"{self.rate / n_fft:.0f} Hz × {1000 * n_fft / self.rate:.0f} ms")
        self.draw()

    def _apply_colours(self):
        """Use the chosen colour scale, and marks that stand out on its background."""
        colour_map = matplotlib.colormaps[self.scales[self.scale.get()]]
        light = sum(colour_map(0.0)[:3]) > 1.5
        self.marks = MARKS_ON_LIGHT if light else MARKS_ON_GREEN if colour_map.name in GREEN_SCALES else MARKS_ON_DARK
        self.image.set_cmap(colour_map)
        self.playhead.set_color(self.marks["moving"])
        self.drag_span.set_facecolor(self.marks["moving"])

    def recolour(self):
        """Change the colour scale."""
        self._apply_colours()
        self.draw()

    def draw(self):
        """Draw the visible part of the spectrogram and everything around it."""
        self._place()
        self.canvas.draw_idle()

    def _draw_soon(self):
        """The view moved: draw it in a moment, once for all the moves received until then.

        A timer and not draw_idle(), which waits until the fingers stop: nothing moved during the gesture.
        """
        if self._waiting is None:
            self._waiting = self.root.after(5, self._draw_view)

    def _draw_view(self):
        """Draw the view after a move; the frequency axis only if it changed."""
        self._waiting = None
        shown = self.axes.get_ylim()
        self._place()
        if self._still is None or self.axes.get_ylim() != shown:
            self.canvas.draw()
            return
        self._draw_over_still()
        self.canvas.blit(self.figure.bbox)

    def _place(self):
        """Give the image, the axes, the marks and the scrollbars the values of the view."""
        start, end = self.view
        visible, left, right = visible_part(self.spec, self.rate, int(self.n_fft.get()), self.hop, start, end)
        self.image.set_data(visible)
        self.image.set_extent([left, right, *self.f_edges])
        self.image.set_clim(self.top_db - float(self.db_range.get()), self.top_db)
        self.axes.set_xlim(start, end)
        low, high = self.f_view or self.f_range
        self.axes.set_ylim(low, high)
        bottom, top = self.f_range
        self.f_scrollbar.set((top - high) / (top - bottom), (top - low) / (top - bottom))
        self._draw_marks()
        self.scrollbar.set(start / self.length_s, end / self.length_s)

    def _draw_marks(self):
        """Draw the detection, the other BirdNET detections and the selected sounds."""
        for artist in self._artists:
            artist.remove()
        start, end = self.detection_span()
        self._artists = [self.axes.axvline(edge, color=self.marks["detection"], lw=1.4) for edge in (start, end)]
        on_top = self.axes.get_xaxis_transform()
        if self.others.get():
            for left, right, name in self.item().source.labels:
                same = abs(left - start) < 0.5 and abs(right - end) < 0.5
                if same or right < self.view[0] or left > self.view[1]:
                    continue
                self._artists += self.axes.plot([left, right], [0.94, 0.94], transform=on_top, color=self.marks["line"], lw=2)
                self._artists.append(self.axes.text((left + right) / 2, 0.95, name, transform=on_top, color=self.marks["text"], fontsize=8,
                                                    ha="center", va="bottom", clip_on=True))
        for k, (left, right, name) in enumerate(self.sounds):
            active = k == self.active
            self._artists.append(self.axes.axvspan(left, right, facecolor=self.marks["sound"], alpha=0.14 if active else 0.07, lw=0))
            self._artists += [self.axes.axvline(edge, color=self.marks["sound"], lw=2.4 if active else 1.2) for edge in (left, right)]
            if right > self.view[0] and left < self.view[1]:
                self._artists.append(self.axes.text(max(left, self.view[0]), 0.02, f" {name}", transform=on_top, color="black",
                                                    fontsize=9, va="bottom", clip_on=True,
                                                    bbox={"facecolor": self.marks["sound"], "lw": 0, "pad": 1.5, "alpha": 0.9}))
        for artist in self._artists:
            artist.set_animated(True)

    def _on_draw(self, _event):
        """After a full drawing, which leaves out what moves: keep a copy of it, and draw the rest on top."""
        self._still = self.canvas.copy_from_bbox(self.figure.bbox)
        self._draw_over_still()

    def _draw_over_still(self):
        """Draw the view, keep a copy for the playhead, and put the moving parts on top."""
        self.canvas.restore_region(self._still)
        for artist in sorted(self._view_artists + self._artists, key=lambda artist: artist.get_zorder()):
            self.axes.draw_artist(artist)
        self._background = self.canvas.copy_from_bbox(self.figure.bbox)
        for artist in (self.drag_span, self.playhead):
            self.axes.draw_artist(artist)

    def _draw_moving(self):
        """Redraw only the playhead and the span being dragged."""
        if self._background is None:
            self.canvas.draw_idle()
            return
        self.canvas.restore_region(self._background)
        for artist in (self.drag_span, self.playhead):
            self.axes.draw_artist(artist)
        self.canvas.blit(self.figure.bbox)


def new_root():
    """An empty window, or a clear message when the computer cannot open one.

    Returns:
        tkinter.Tk: The window.

    Raises:
        ReviewError: Without a display.
    """
    matplotlib.use("TkAgg")
    try:
        return tk.Tk()
    except tk.TclError as err:
        raise ReviewError(f"cannot open a window: {err}") from err


def choose(settings):
    """Open the start window.

    Args:
        settings (Settings): First values.

    Returns:
        Session | None: The review to open, None if the window was closed.
    """
    root = new_root()
    window = StartWindow(root, settings)
    root.mainloop()
    return window.session


def review(session, limit=None):
    """Open the review window (blocks until it is closed).

    Args:
        session (Session): The review.
        limit (int | None): At most this many unanswered detections.
    """
    root = new_root()
    ReviewWindow(root, session, limit)
    root.mainloop()


def first_settings():
    """Settings of the last session, for the start window.

    Returns:
        Settings: Defaults where nothing is remembered.
    """
    known = {item.name for item in fields(Settings)}
    choices = {key: value for key, value in remembered_choices().items() if key in known}
    return Settings(**choices) if choices else Settings()


