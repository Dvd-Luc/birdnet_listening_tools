"""The detections to review: reading the table, finding the audio, saving answers and selected sounds.

No window here: review_detections.py (command line) and windows.py (the two windows) both go
through Session, so they behave the same.
"""
import csv
import io
import os
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field, fields
from datetime import datetime, timedelta
from pathlib import Path

import soundfile as sf
import yaml

from common import AUDIO_EXT, read_labels

ANSWERS = ("yes", "no", "uncertain")
REVIEW_HEADER = ["review", "comment", "reviewer", "reviewed_at"]       # added to the detection table
SELECTION_HEADER = ["sound_file", "sound_species", "sound_start_s", "sound_end_s", "sound_datetime", "audio_file",
                    "start_in_file_s", "end_in_file_s", "detections_csv", "detections_row"]
COLUMNS = {                                 # what the tool needs -> names it recognises (case and spaces ignored)
    "recording": ("wavefile", "begin file", "begin path", "file", "filename", "recording"),
    "start": ("start_time", "start (s)", "begin time (s)", "start_s", "start"),
    "end": ("end_time", "end (s)", "end time (s)", "end_s", "end"),
    "species": ("species_english", "common name", "species", "label", "scientific name"),
    "score": ("confidence_score", "confidence", "score"),
    "path": ("begin path", "path", "file path"),
    "site": ("site", "station", "location"),
}
REQUIRED = ("recording", "start", "end", "species")
# <recorder number>_<date>_<time>, then "_<second where the clip starts>" for a clip cut from a recording
NAME_PATTERN = r"(?P<recorder>\d+)_(?P<date>\d{8})_(?P<time>\d{6})(?:_(?P<clip>-?\d+))?"
TIME_FORMAT = "%Y-%m-%d %H:%M:%S"
FLOAT_ENCODINGS = ("FLOAT", "DOUBLE")
KEPT_ENCODINGS = ("PCM_U8", "PCM_16", "PCM_24", "PCM_32", *FLOAT_ENCODINGS)     # others (MP3, OGG...) are cut to PCM_16


class ReviewError(Exception):
    """A problem to show to the user as it is (missing column, unreadable file, ...)."""


@dataclass
class Settings:
    """Everything a review needs; the start window, a YAML file and the options all fill this in.

    Attributes:
        csv (str): Table of detections.
        audio_dir (str): Folder of the clips (or of whole recordings), searched with its subfolders.
        out_dir (str): Folder of the results.
        recordings_dir (str): Optional folder of the original recordings, for detections without a clip.
        species (list[str]): Species to review ([] = all).
        sites (list[str]): Sites to review ([] = all).
        reviewer (str): Name written with each answer.
        show_score (bool): False: the score is hidden until the detection is answered.
        columns (dict[str, str]): Column names the tool did not recognise: {recording, start, end,
            species, score, path, site: name in the table}.
        datetime_column (str): Column holding the start of the recording ("" = read in the file name).
        name_pattern (str): Regular expression reading recorder, date, time and clip start in a file name.
        context_s (float): Seconds kept on each side when a whole recording is read.
        view_seconds (float): Width of the view when a detection opens.
        n_fft (int): FFT window at the start, in samples.
        overlap (float): Overlap of the FFT windows at the start, %.
        f_max (float): Highest frequency shown, Hz (0 = all).
        db_range (float): Contrast: dB shown below the loudest sounds.
        cmap (str): Matplotlib colour map.
        sound_delay_ms (float): Extra delay of the moving bar, for headphones that play late (Bluetooth).
    """
    csv: str = ""
    audio_dir: str = ""
    out_dir: str = ""
    recordings_dir: str = ""
    species: list = field(default_factory=list)
    sites: list = field(default_factory=list)
    reviewer: str = ""
    show_score: bool = True
    columns: dict = field(default_factory=dict)
    datetime_column: str = ""
    name_pattern: str = NAME_PATTERN
    context_s: float = 28.0
    view_seconds: float = 10.0
    n_fft: int = 1024
    overlap: float = 75.0
    f_max: float = 0.0
    db_range: float = 70.0
    cmap: str = "magma"
    sound_delay_ms: float = 0.0


def load_settings(path):
    """Read a YAML file of settings.

    Args:
        path (str | Path): The file; its keys are the attributes of Settings.

    Returns:
        Settings: The settings (defaults for the keys left out).

    Raises:
        ReviewError: If the file is missing or has an unknown key.
    """
    if not Path(path).exists():
        raise ReviewError(f"{path} not found")
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    unknown = set(raw) - {item.name for item in fields(Settings)}
    if unknown:
        raise ReviewError(f"unknown settings in {path}: {', '.join(sorted(unknown))}")
    return Settings(**{key: value for key, value in raw.items() if value is not None})


# ---------------------------------------------------------------- tables
@dataclass
class Table:
    """A CSV file with what is needed to write another one the same way.

    Attributes:
        header (list[str]): Column names, in order.
        rows (list[dict[str, str]]): Values, untouched, as text.
        delimiter (str): Separator.
        encoding (str): Encoding.
        newline (str): Line ending.
    """
    header: list
    rows: list
    delimiter: str = ";"
    encoding: str = "utf-8"
    newline: str = "\n"


def read_table(path):
    """Read a CSV or tab-separated table, whatever its separator and encoding.

    Args:
        path (str | Path): The file.

    Returns:
        Table: Its content and format.

    Raises:
        ReviewError: If it cannot be read, is empty or repeats a column name.
    """
    try:
        raw = Path(path).read_bytes()
    except OSError as err:
        raise ReviewError(f"cannot read {path}: {err.strerror}") from err
    encoding = "utf-8-sig" if raw.startswith(b"\xef\xbb\xbf") else "utf-8"
    try:
        text = raw.decode(encoding)
    except UnicodeDecodeError:
        encoding = "cp1252"                              # Excel on Windows, "CSV" without UTF-8
        text = raw.decode(encoding, errors="replace")
    first_line = text.split("\n", 1)[0]
    delimiter = max(";\t,", key=first_line.count)
    reader = csv.DictReader(io.StringIO(text, newline=""), delimiter=delimiter)
    header = list(reader.fieldnames or [])
    rows = [{name: row.get(name) or "" for name in header} for row in reader]
    if not rows:
        raise ReviewError(f"{path} holds no row")
    if len(set(header)) < len(header):
        raise ReviewError(f"{path}: two columns have the same name")
    return Table(header, rows, delimiter, encoding, "\r\n" if "\r\n" in text else "\n")


def write_table(path, table):
    """Write a table in one go: the file is always either the old one or the complete new one.

    Args:
        path (str | Path): The file (its folder is created).
        table (Table): Content and format.

    Raises:
        OSError: If the file is locked (e.g. open in Excel on Windows); the old file is intact.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with open(temporary, "w", encoding=table.encoding, errors="replace", newline="") as out:
        writer = csv.DictWriter(out, table.header, delimiter=table.delimiter, lineterminator=table.newline, restval="")
        writer.writeheader()
        writer.writerows(table.rows)
    os.replace(temporary, path)


def find_columns(header, given=None):
    """Which column of a table holds what.

    Args:
        header (list[str]): Column names.
        given (dict[str, str] | None): Names chosen by the user; they win.

    Returns:
        dict[str, str]: Keys of COLUMNS -> column name ("" when not found).

    Raises:
        ReviewError: If a chosen name is not in the table.
    """
    by_name = {" ".join(name.lower().split()): name for name in reversed(header)}
    found = {what: next((by_name[name] for name in names if name in by_name), "") for what, names in COLUMNS.items()}
    for what, name in (given or {}).items():
        if what not in COLUMNS or (name and name not in header):
            raise ReviewError(f"columns: '{what}: {name}' does not exist (columns: {', '.join(header)})")
        if name:
            found[what] = name
    return found


# ---------------------------------------------------------------- audio
@dataclass
class Source:
    """The stretch of an audio file shown for one detection.

    Attributes:
        path (Path): Audio file (a clip, or a whole recording).
        offset_s (float): Time in the recording of the file's first sample.
        load_start_s (float): Start of the stretch, in the file.
        load_end_s (float): Its end, in the file.
        labels (list[tuple[float, float, str]]): Labels next to a clip, in seconds of the stretch.
    """
    path: Path
    offset_s: float
    load_start_s: float
    load_end_s: float
    labels: list = field(default_factory=list)


def base_name(path):
    """File name without folder or extension, from a Linux or Windows path.

    Args:
        path (str): Path as written in the table.

    Returns:
        str: The stem.
    """
    name = re.split(r"[\\/]", path.strip())[-1]
    return name[:-len(Path(name).suffix)] if Path(name).suffix.lower() in AUDIO_EXT else name


class AudioFinder:
    """Finds the audio of a detection: a clip cut around it, else the recording itself.

    A clip is recognised by its name: the recording's, then "_" and the second where the clip
    starts (..._20260401_210000_1028.wav starts at 1028 s). So the detection is placed exactly,
    also when the clip was cut short by the start or the end of the recording.

    Attributes:
        durations (dict[Path, float]): Length of the files read so far, shared: the start window
            looks for the audio again at each change, and headers are slow to read on a USB drive.
        n_files (int): Audio files in the folder.
    """
    durations = {}

    def __init__(self, settings, recordings):
        """List the audio files.

        Args:
            settings (Settings): Folders, name pattern and context.
            recordings (set[str]): base_name() of every recording of the table.

        Raises:
            ReviewError: If the audio folder does not exist or the pattern is wrong.
        """
        self.settings = settings
        try:
            self.pattern = re.compile(settings.name_pattern)
        except re.error as err:
            raise ReviewError(f"name_pattern is not a valid regular expression: {err}") from err
        if not Path(settings.audio_dir).is_dir():
            raise ReviewError(f"audio folder not found: {settings.audio_dir}")
        self.files, self.n_files = defaultdict(list), 0
        for folder, _, names in os.walk(settings.audio_dir):
            for name in names:
                path = Path(folder) / name
                if path.suffix.lower() in AUDIO_EXT:
                    self.n_files += 1
                    key, clip_start = self._parse(path.stem, recordings)
                    self.files[key].append((path, clip_start))

    def _parse(self, stem, recordings=()):
        """Recording and clip start written in a file name.

        Args:
            stem (str): File name without extension.
            recordings (Collection[str]): Recordings of the table, for names without a date.

        Returns:
            tuple[tuple | str, int | None]: (key of the recording, clip start in s or None for a
                whole recording).
        """
        match = self.pattern.search(stem)
        if match:
            parts = match.groupdict()
            clip = parts.get("clip")
            return (parts.get("recorder"), parts.get("date"), parts.get("time")), None if clip is None else int(clip)
        numbered = re.fullmatch(r"(.+)_(-?\d+)", stem)
        if numbered and stem not in recordings and numbered[1] in recordings:
            return numbered[1], int(numbered[2])
        return stem, None

    def recorded_at(self, recording):
        """Start of a recording, from its name.

        Args:
            recording (str): base_name() of the recording.

        Returns:
            datetime | None: None when the name holds no date.
        """
        match = self.pattern.search(recording)
        if not match or not match.groupdict().get("date"):
            return None
        try:
            return datetime.strptime(match["date"] + (match.groupdict().get("time") or "000000"), "%Y%m%d%H%M%S")
        except ValueError:
            return None

    def _duration(self, path):
        """Length of an audio file, read once from its header.

        Args:
            path (Path): Audio file.

        Returns:
            float: Seconds (0 when the file cannot be read).
        """
        if path not in self.durations:
            try:
                self.durations[path] = sf.info(str(path)).duration
            except (RuntimeError, OSError):
                self.durations[path] = 0.0
        return self.durations[path]

    def _original(self, written_path):
        """The original recording, at the path written in the table or under recordings_dir.

        Args:
            written_path (str): Path column, e.g. /media/me/Drive/run_1/site1/x.wav.

        Returns:
            Path | None: The file, if this computer has it.
        """
        if not written_path:
            return None
        if Path(written_path).is_file():
            return Path(written_path)
        if self.settings.recordings_dir:
            parts = [part for part in re.split(r"[\\/]", written_path) if part and not part.endswith(":")]
            for k in range(len(parts)):                  # the longest end of the path that exists in the folder
                candidate = Path(self.settings.recordings_dir, *parts[k:])
                if candidate.is_file():
                    return candidate
        return None

    def find(self, recording, written_path, start_s, end_s):
        """The audio to show for one detection.

        Args:
            recording (str): base_name() of the recording.
            written_path (str): Its full path in the table ("" if none).
            start_s (float): Start of the detection in the recording.
            end_s (float): Its end.

        Returns:
            Source | None: None when no file holds the detection.
        """
        key, _ = self._parse(recording)
        candidates = self.files.get(key, [])
        same_name = [(path, clip) for path, clip in candidates if recording in path.stem]
        whole, clips = None, []
        for path, clip_start in same_name or candidates:
            if clip_start is None:
                whole = whole or path
            elif clip_start <= start_s and end_s <= clip_start + self._duration(path) + 0.05:
                clips.append((abs(start_s - clip_start - self.settings.context_s), path, clip_start))
        if clips:                                        # the clip with the detection closest to its usual place
            _, path, clip_start = min(clips)
            return Source(path, clip_start, 0.0, self._duration(path), clip_labels(path))
        whole = whole or self._original(written_path)
        if whole and start_s < self._duration(whole):
            context = self.settings.context_s
            return Source(whole, 0.0, max(0.0, start_s - context), min(self._duration(whole), end_s + context))
        return None


def clip_labels(path):
    """Other detections of a clip, from the label file beside it (<clip>_BirdNet.txt or <clip>.txt).

    Args:
        path (Path): The clip.

    Returns:
        list[tuple[float, float, str]]: Labels in seconds of the clip ([] without a readable file).
    """
    for ending in ("_BirdNet.txt", "_BirdNET.txt", ".BirdNET.txt", ".txt"):
        label_path = path.with_name(path.stem + ending)
        if label_path.exists():
            try:
                return read_labels(label_path)
            except ValueError:
                return []
    return []


# ---------------------------------------------------------------- the review
@dataclass
class Detection:
    """One row of the table, ready to review.

    Attributes:
        row_number (int): Row in the table (1 = first detection).
        row (dict[str, str]): Its columns, untouched.
        recording (str): Recording name, without folder or extension.
        site (str): Site ("" if unknown).
        species (str): Class given by BirdNET.
        score (str): Its score, as written ("" if unknown).
        start_s (float): Start in the recording.
        end_s (float): End in the recording.
        time (datetime | None): Date and time of the detection.
        source (Source | None): Audio to show (None: not found).
    """
    row_number: int
    row: dict
    recording: str
    site: str
    species: str
    score: str
    start_s: float
    end_s: float
    time: datetime | None
    source: Source | None


def folder_name(species):
    """A species name usable as a folder on every system.

    Args:
        species (str): Species.

    Returns:
        str: The name without the characters Windows refuses.
    """
    return re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", species).strip(" .") or "unnamed"


def number(text):
    """A number written with a decimal point or comma.

    Args:
        text (str): The text.

    Returns:
        float: Its value.

    Raises:
        ValueError: If it is no number.
    """
    return float(text.strip().replace(",", "."))


class Session:
    """The detections of one table, their audio, and the results folder.

    Attributes:
        settings (Settings): The settings.
        table (Table): The detections as read; never modified, never written back.
        columns (dict[str, str]): find_columns() output.
        detections (list[Detection]): The rows asked for (species, sites) that have audio.
        missing (list[Detection]): The rows asked for without audio.
        answers (list[dict[str, str]]): REVIEW_HEADER values of every row of the table.
    """

    def __init__(self, settings):
        """Read the table, find the audio and load earlier answers.

        Args:
            settings (Settings): The settings.

        Raises:
            ReviewError: If something is missing or does not fit (message for the user).
        """
        self.settings = settings
        for value, what in ((settings.csv, "the table of detections"), (settings.audio_dir, "the audio folder"),
                            (settings.out_dir, "the results folder")):
            if not value:
                raise ReviewError(f"choose {what}")
        self.table = read_table(settings.csv)
        taken = [name for name in REVIEW_HEADER if name in self.table.header]
        if taken:
            raise ReviewError(f"the table already has a column '{taken[0]}': choose the original table "
                              "(a review started earlier goes on by itself)")
        self.columns = find_columns(self.table.header, settings.columns)
        absent = [what for what in REQUIRED if not self.columns[what]]
        if absent:
            raise ReviewError(f"columns not recognised: {', '.join(absent)}")
        if settings.datetime_column and settings.datetime_column not in self.table.header:
            raise ReviewError(f"datetime_column: no column '{settings.datetime_column}'")
        self.csv_path = Path(settings.csv)
        self.reviewed_path = Path(settings.out_dir) / f"{self.csv_path.stem}_reviewed.csv"
        self.library_dir = Path(settings.out_dir) / "library"
        self.selections_path = self.library_dir / "selections.csv"
        if self.reviewed_path.resolve() == self.csv_path.resolve():
            raise ReviewError("the results would replace the table: choose another results folder")
        self.answers = self._earlier_answers()
        self.selections = read_table(self.selections_path) if self.selections_path.exists() else None
        self.detections, self.missing = self._find_detections()

    def _earlier_answers(self):
        """Answers of an earlier session, checked against the table.

        Returns:
            list[dict[str, str]]: REVIEW_HEADER values per row ("" when not answered).

        Raises:
            ReviewError: If the results were made from another version of the table.
        """
        if not self.reviewed_path.exists():
            return [dict.fromkeys(REVIEW_HEADER, "") for _ in self.table.rows]
        old = read_table(self.reviewed_path)
        if [{name: row.get(name) for name in self.table.header} for row in old.rows] != self.table.rows:
            raise ReviewError(f"{self.reviewed_path.name} in the results folder was made from another version of "
                              "this table: choose another results folder")
        return [{name: row.get(name, "") for name in REVIEW_HEADER} for row in old.rows]

    def _find_detections(self):
        """The rows to review, with and without audio.

        Returns:
            tuple[list[Detection], list[Detection]]: (with audio, without).

        Raises:
            ReviewError: If a time is no number, or a species or site asked for is not in the table.
        """
        settings, columns = self.settings, self.columns
        for asked, what in ((settings.species, "species"), (settings.sites, "site")):
            known = {row[columns[what]] for row in self.table.rows} if columns[what] else set()
            unknown = [name for name in asked if name not in known]
            if unknown:
                raise ReviewError(f"no {what} '{unknown[0]}' in the table")
        finder = AudioFinder(settings, {base_name(row[columns["recording"]]) for row in self.table.rows})
        found, missing = [], []
        for k, row in enumerate(self.table.rows, start=1):
            species, site = row[columns["species"]], row[columns["site"]] if columns["site"] else ""
            if (settings.species and species not in settings.species) or (settings.sites and site not in settings.sites):
                continue
            try:
                start_s, end_s = number(row[columns["start"]]), number(row[columns["end"]])
            except ValueError as err:
                raise ReviewError(f"row {k}: start or end is not a number") from err
            recording = base_name(row[columns["recording"]])
            source = finder.find(recording, row[columns["path"]] if columns["path"] else "", start_s, end_s)
            began = self._began(finder, recording, row)
            item = Detection(k, row, recording, site, species, row[columns["score"]] if columns["score"] else "",
                             start_s, end_s, began + timedelta(seconds=start_s) if began else None, source)
            (found if source else missing).append(item)
        self.n_files = finder.n_files
        return found, missing

    def _began(self, finder, recording, row):
        """Start of the recording of a row.

        Args:
            finder (AudioFinder): Reads the date in the file name.
            recording (str): Recording name.
            row (dict): Table row.

        Returns:
            datetime | None: None when unknown.
        """
        if not self.settings.datetime_column:
            return finder.recorded_at(recording)
        try:
            return datetime.fromisoformat(row[self.settings.datetime_column].strip().replace("Z", "")).replace(tzinfo=None)
        except ValueError:
            return None

    # ---- what is known about a detection
    def answer_of(self, item):
        """Earlier answer of a detection.

        Args:
            item (Detection): The detection.

        Returns:
            dict[str, str]: REVIEW_HEADER values.
        """
        return self.answers[item.row_number - 1]

    def todo(self):
        """Detections with audio and no answer yet.

        Returns:
            list[Detection]: In table order.
        """
        return [item for item in self.detections if not self.answer_of(item)["review"]]

    def sounds_of(self, item):
        """Sounds selected earlier around a detection.

        Args:
            item (Detection): The detection.

        Returns:
            list[tuple[float, float, str]]: (start, end) in seconds of the stretch shown, species.
        """
        shift = item.source.offset_s + item.source.load_start_s
        return [(number(row["sound_start_s"]) - shift, number(row["sound_end_s"]) - shift, row["sound_species"])
                for row in (self.selections.rows if self.selections else []) if self._is_of(row, item)]

    def _is_of(self, row, item):
        """True if a row of selections.csv belongs to a detection of this table.

        Args:
            row (dict): Row of selections.csv.
            item (Detection): The detection.

        Returns:
            bool: The answer.
        """
        return row["detections_csv"] == self.csv_path.name and row["detections_row"] == str(item.row_number)

    # ---- saving
    def save(self, item, review, comment, sounds):
        """Save what was said about one detection: the answer, the comment and the selected sounds.

        Args:
            item (Detection): The detection.
            review (str): "yes", "no", "uncertain" or "" (not answered yet).
            comment (str): Free text.
            sounds (list[tuple[float, float, str]]): (start, end) in the stretch shown, species.

        Raises:
            OSError: If a file cannot be written (open in Excel, disk full): what was saved before is intact.
            ValueError: If review is no known answer.
        """
        if review not in (*ANSWERS, ""):
            raise ValueError(f"review must be one of {ANSWERS}")
        before = self.answer_of(item)
        comment = " ".join(comment.split())
        same_sounds = [(round(a, 3), round(b, 3), name) for a, b, name in sounds] == \
            [(round(a, 3), round(b, 3), name) for a, b, name in self.sounds_of(item)]
        if (review, comment) == (before["review"], before["comment"]) and same_sounds:
            return
        new = {"review": review, "comment": comment, "reviewer": self.settings.reviewer,
               "reviewed_at": datetime.now().strftime(TIME_FORMAT) if review else ""}
        self.answers[item.row_number - 1] = new
        try:
            self._write_reviewed()
        except OSError:
            self.answers[item.row_number - 1] = before
            raise
        if sounds or self.sounds_of(item):
            self._save_sounds(item, new, sounds)

    def _write_reviewed(self):
        """Write <table>_reviewed.csv: every row of the table, in order, with the answers so far."""
        rows = [{**row, **answer} for row, answer in zip(self.table.rows, self.answers, strict=True)]
        write_table(self.reviewed_path, Table(self.table.header + REVIEW_HEADER, rows, self.table.delimiter,
                                              self.table.encoding, self.table.newline))

    def _save_sounds(self, item, answer, sounds):
        """Cut the selected sounds and rewrite their rows in selections.csv.

        Args:
            item (Detection): The detection.
            answer (dict[str, str]): Its REVIEW_HEADER values.
            sounds (list[tuple[float, float, str]]): (start, end) in the stretch shown, species.
        """
        old_rows = self.selections.rows if self.selections else []
        kept = [row for row in old_rows if not self._is_of(row, item)]
        new_rows = [self._cut(item, answer, *sound) for sound in sorted(sounds)]
        extra = [name for name in (self.selections.header if self.selections else []) + self.table.header
                 if name not in SELECTION_HEADER + REVIEW_HEADER]
        header = SELECTION_HEADER + REVIEW_HEADER + list(dict.fromkeys(extra))
        table = Table(header, kept + new_rows, self.table.delimiter, self.table.encoding, self.table.newline)
        write_table(self.selections_path, table)
        self.selections = table
        still_used = {row["sound_file"] for row in table.rows}
        for row in old_rows:                             # sounds this review removed or moved, never other files
            if row["sound_file"] not in still_used:
                (self.library_dir / row["sound_file"]).unlink(missing_ok=True)

    def _cut(self, item, answer, start_s, end_s, species):
        """Write one selected sound, as recorded (no resampling, no change of level).

        The encoding of the recording is kept, except for compressed ones such as MP3: 16-bit WAV.

        Args:
            item (Detection): The detection it was selected from.
            answer (dict[str, str]): Its REVIEW_HEADER values.
            start_s (float): Start in the stretch shown.
            end_s (float): End in the stretch shown.
            species (str): Species of the sound.

        Returns:
            dict[str, str]: Its row of selections.csv.
        """
        source = item.source
        in_file = (source.load_start_s + start_s, source.load_start_s + end_s)
        in_recording = (source.offset_s + in_file[0], source.offset_s + in_file[1])
        name = f"{folder_name(species)}/{item.recording}_{in_recording[0]:.2f}-{in_recording[1]:.2f}s.wav"
        info = sf.info(str(source.path))
        first = round(in_file[0] * info.samplerate)
        audio, rate = sf.read(str(source.path), start=first, frames=round((end_s - start_s) * info.samplerate),
                              always_2d=True,
                              dtype="float64" if info.subtype in FLOAT_ENCODINGS else "int32")    # floats read as integers would be 0
        target = self.library_dir / name
        target.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(target), audio, rate, subtype=info.subtype if info.subtype in KEPT_ENCODINGS else "PCM_16")
        time = item.time + timedelta(seconds=in_recording[0] - item.start_s) if item.time else None
        return {**item.row, **answer, "sound_file": name, "sound_species": species,
                "sound_start_s": f"{in_recording[0]:.3f}", "sound_end_s": f"{in_recording[1]:.3f}",
                "sound_datetime": time.strftime(TIME_FORMAT) if time else "", "audio_file": source.path.name,
                "start_in_file_s": f"{in_file[0]:.3f}", "end_in_file_s": f"{in_file[1]:.3f}",
                "detections_csv": self.csv_path.name, "detections_row": str(item.row_number)}

    # ---- summaries
    def species_counts(self):
        """Detections and answers per species, over the whole table.

        Returns:
            dict[str, tuple[int, int]]: Species -> (detections, answered), in alphabetical order.
        """
        species = [row[self.columns["species"]] for row in self.table.rows]
        total = Counter(species)
        done = Counter(name for name, answer in zip(species, self.answers, strict=True) if answer["review"])
        return {name: (total[name], done[name]) for name in sorted(total)}

    def summary(self):
        """What was found, in one line.

        Returns:
            str: e.g. "754 detections, 5 with audio, 0 already reviewed".
        """
        n_all = len(self.detections) + len(self.missing)
        return f"{n_all} detections, {len(self.detections)} with audio, {len(self.detections) - len(self.todo())} already reviewed"
