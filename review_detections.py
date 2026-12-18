"""Review BirdNET detections by ear and eye: yes / no / uncertain, a comment, and a library of selected sounds.

    python review_detections.py                                   # start window: choose everything with the mouse
    python review_detections.py --config config/review_example.yaml --dry-run    # what would be reviewed, no window
    python review_detections.py --config config/review_example.yaml              # straight to the review
    python review_detections.py --csv table.csv --audio clips --out results --reviewer "Ann"
    python review_detections.py --config my.yaml --species "Water Rail" "Common Crane"   # only these species
    python review_detections.py --config my.yaml --n 50           # 50 more detections this time
    python review_detections.py --config my.yaml --list           # every detection: audio, answer
    python review_detections.py --config my.yaml --status         # progress per species

Each row of the table (CSV, any separator) is one detection. The window shows its spectrogram, the
detection between two lines, with the minute around it to zoom and scroll; the class and score given
by BirdNET; the file, site, date and time. You answer Yes, No or Uncertain, can write a comment, and
drag on the spectrogram to select one or several sounds, which are cut out into a library.

The audio folder can hold clips cut around the detections or the whole recordings. A clip is
recognised by its name, <recording>_<second where the clip starts>.wav, so the detection is placed
exactly whatever its position in the clip. Without a clip, the recording itself is read: at the path
written in the table, or under --recordings (e.g. the drive). Detections without audio are counted
and kept, not answered, in the results.

The table is never modified. Everything is saved after each answer: stop when you like, run the same
command again to go on. Columns are recognised by their name; others are given in the start window
or under `columns:` in the YAML file (config/review_example.yaml explains every setting; options of
the command line win). Nothing is ever sent over the internet.

In the spectrogram: wheel (or two fingers on a trackpad) zooms in time, with Shift it moves left and
right, with Ctrl it zooms in frequency; click and drag selects a sound.

Keys: y yes, n no, u uncertain, Space play the selected sound or the detection, v play the visible
part, arrows scroll and zoom (Ctrl + up / down: in frequency), Delete removes the selected sound,
b or Page Up previous, Page Down next.

Writes, in the results folder:
    <table>_reviewed.csv       the table, same columns and separator, + review, comment, reviewer, reviewed_at
    library/<species>/<recording>_<start>-<end>s.wav    the selected sounds (seconds in the recording)
    library/selections.csv     one row per sound: file, species, times, then the columns of its detection
and the last choices in ~/.birdnet_listening_tools.json.

Run from this folder.
"""
import argparse
import sys
from dataclasses import replace

from detections import ReviewError, Session, Settings, load_settings


def build_parser():
    """The command line.

    Returns:
        argparse.ArgumentParser: The parser.
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--config", help="YAML file of settings (see config/review_example.yaml)")
    parser.add_argument("--csv", help="table of detections")
    parser.add_argument("--audio", help="folder of the clips or recordings (subfolders included)")
    parser.add_argument("--recordings", help="folder of the original recordings, for detections without a clip")
    parser.add_argument("--out", help="results folder")
    parser.add_argument("--reviewer", help="your name, written with each answer")
    parser.add_argument("--species", nargs="+", help="only these species")
    parser.add_argument("--site", nargs="+", help="only these sites")
    parser.add_argument("--hide-score", action="store_true", help="BirdNET's score is shown only after the answer")
    parser.add_argument("--n", type=int, help="at most this many unanswered detections this time")
    parser.add_argument("--list", action="store_true", help="list the detections and exit")
    parser.add_argument("--status", action="store_true", help="progress per species and exit")
    parser.add_argument("--dry-run", action="store_true", help="say what would be reviewed and written, and exit")
    return parser


def settings_from(args):
    """Settings of the YAML file, with the options of the command line on top.

    Args:
        args (argparse.Namespace): The options.

    Returns:
        Settings: The settings.
    """
    settings = load_settings(args.config) if args.config else Settings()
    given = {"csv": args.csv, "audio_dir": args.audio, "recordings_dir": args.recordings, "out_dir": args.out,
             "reviewer": args.reviewer, "species": args.species, "sites": args.site,
             "show_score": False if args.hide_score else None}
    return replace(settings, **{name: value for name, value in given.items() if value is not None})


def print_list(session):
    """One line per detection.

    Args:
        session (Session): The review.
    """
    for item in sorted(session.detections + session.missing, key=lambda item: item.row_number):
        when = item.time.strftime("%Y-%m-%d %H:%M:%S") if item.time else "-"
        print(f"{item.row_number:5d}  {item.species:30s} {item.score:>7s}  {item.site:10s} {when:19s}  "
              f"{item.source.path.name if item.source else 'NO AUDIO'}  {session.answer_of(item)['review']}")


def print_status(session):
    """Answers per species.

    Args:
        session (Session): The review.
    """
    column = session.columns["species"]
    print(f"{'species':30s} {'detections':>10s} {'yes':>5s} {'no':>5s} {'unc.':>5s} {'to do':>6s}")
    for name, (total, done) in session.species_counts().items():
        counts = [sum(answer["review"] == review and row[column] == name
                      for row, answer in zip(session.table.rows, session.answers, strict=True)) for review in ("yes", "no", "uncertain")]
        print(f"{name[:30]:30s} {total:10d} {counts[0]:5d} {counts[1]:5d} {counts[2]:5d} {total - done:6d}")


def main():
    """Open the start window, or do what the options ask."""
    args = build_parser().parse_args()
    try:
        if len(sys.argv) == 1:
            from windows import choose, first_settings, review
            session = choose(first_settings())
            if session is None:
                return
            review(session)
        else:
            session = Session(settings_from(args))
            print(session.summary())
            if session.missing:
                print(f"warning: {len(session.missing)} detections without audio (kept, not answered, in the results)")
            if args.list:
                return print_list(session)
            if args.status:
                return print_status(session)
            todo = session.todo()[:args.n]
            if args.dry_run:
                print(f"{len(todo)} detections would be shown; answers would go to {session.reviewed_path}, sounds to "
                      f"{session.library_dir}\nnothing written (--dry-run)")
                return
            if not session.detections:
                raise ReviewError(f"no audio found for these detections ({session.n_files} audio files in {session.settings.audio_dir})")
            from windows import review
            review(session, args.n)
        print(f"{session.summary()}\nresults: {session.reviewed_path}")
    except ReviewError as err:
        raise SystemExit(f"error: {err}") from None


if __name__ == "__main__":
    main()
