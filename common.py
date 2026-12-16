"""Shared by annotator.py and review_detections.py: spectrogram, label files, sound playback."""
import time
from pathlib import Path

import numpy as np

AUDIO_EXT = {".wav", ".flac", ".ogg", ".mp3"}


def compute_spectrogram(audio, sample_rate, n_fft, hop, f_min, f_max):
    """Magnitude spectrogram in dB, only the bins between f_min and f_max.

    Args:
        audio (numpy.ndarray): Mono samples.
        sample_rate (int): Sample rate.
        n_fft (int): FFT size.
        hop (int): Hop between frames, in samples.
        f_min (float): Lowest frequency kept, Hz.
        f_max (float): Highest frequency kept, Hz.

    Returns:
        tuple[numpy.ndarray, float, float]: (dB array of shape (bins, frames),
            lowest and highest frequency of the kept bins in Hz).
    """
    bin_hz = sample_rate / n_fft
    bin_lo = int(f_min // bin_hz)
    bin_hi = min(int(f_max // bin_hz) + 1, n_fft // 2 + 1)
    if len(audio) < n_fft:
        audio = np.pad(audio, (0, n_fft - len(audio)))
    n_frames = 1 + (len(audio) - n_fft) // hop
    window_fn = np.hanning(n_fft).astype(np.float32)
    windows = np.lib.stride_tricks.sliding_window_view(audio, n_fft)
    spec = np.empty((bin_hi - bin_lo, n_frames), dtype=np.float32)
    for chunk_start in range(0, n_frames, 1500):                    # chunks keep memory low
        chunk_end = min(chunk_start + 1500, n_frames)
        frames = windows[chunk_start * hop:(chunk_end - 1) * hop + 1:hop] * window_fn
        mag = np.abs(np.fft.rfft(frames, axis=1))[:, bin_lo:bin_hi]
        spec[:, chunk_start:chunk_end] = 20 * np.log10(mag.T + 1e-10)
    return spec, bin_lo * bin_hz, bin_hi * bin_hz


def visible_part(spec, sample_rate, n_fft, hop, start, end, max_cols=2500):
    """The columns of a spectrogram to draw for a time range, max-pooled so short calls stay visible.

    Args:
        spec (numpy.ndarray): compute_spectrogram() array.
        sample_rate (int): Sample rate.
        n_fft (int): FFT size.
        hop (int): Hop, in samples.
        start (float): Start of the view, seconds.
        end (float): End of the view, seconds.
        max_cols (int): Most columns drawn.

    Returns:
        tuple[numpy.ndarray, float, float]: (array to draw, time of its left and right edges).
    """
    n_frames = spec.shape[1]
    col_start = min(n_frames - 1, max(0, int((start * sample_rate - n_fft / 2) // hop)))
    col_end = max(col_start + 1, min(n_frames, int(np.ceil((end * sample_rate - n_fft / 2) / hop)) + 1))
    visible = spec[:, col_start:col_end]
    step = max(1, visible.shape[1] // max_cols)
    if step > 1:
        n_kept = visible.shape[1] // step * step
        visible = visible[:, :n_kept].reshape(visible.shape[0], -1, step).max(axis=2)
    x_left = (col_start * hop + n_fft / 2) / sample_rate - hop / (2 * sample_rate)
    return visible, x_left, x_left + visible.shape[1] * step * hop / sample_rate


def read_labels(path):
    """Parse an Audacity label file (start TAB end TAB label).

    Lines starting with a backslash (frequency ranges), blank lines and lines with fewer than
    three fields are skipped; decimal commas are accepted.

    Args:
        path (str | Path): Label file.

    Returns:
        list[tuple[float, float, str]]: (start s, end s, label text), in file order.
    """
    labels = []
    for line in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        parts = line.split("\t")
        if line.startswith("\\") or len(parts) < 3:
            continue
        labels.append((float(parts[0].replace(",", ".")), float(parts[1].replace(",", ".")), parts[2].strip()))
    return labels


class Player:
    """Plays one stretch of sound at a time through the computer's default output."""

    def __init__(self):
        """Nothing is playing; the sound library is only loaded on the first play()."""
        self.start_s, self.length_s, self.started = 0.0, 0.0, None

    def play(self, audio, sample_rate, start_s, end_s):
        """Play audio[start_s:end_s], at a comfortable level whatever the recording's.

        Args:
            audio (numpy.ndarray): Mono samples.
            sample_rate (int): Sample rate.
            start_s (float): Start, seconds.
            end_s (float): End, seconds.

        Raises:
            Exception: If there is no sound device (the caller shows the message).
        """
        import sounddevice
        segment = audio[int(start_s * sample_rate):int(end_s * sample_rate)].copy()
        if not len(segment):
            return
        if np.abs(segment).max() > 0:
            segment *= 0.8 / np.abs(segment).max()
        sounddevice.stop()
        try:
            sounddevice.play(segment, sample_rate)
        except sounddevice.PortAudioError:               # device without this sample rate: 48 kHz works everywhere
            times = np.arange(0, len(segment), sample_rate / 48000)
            sounddevice.play(np.interp(times, np.arange(len(segment)), segment).astype(np.float32), 48000)
        self.start_s, self.length_s, self.started = start_s, len(segment) / sample_rate, time.time()

    def position(self):
        """Where the playhead is.

        Returns:
            float | None: Seconds, or None when nothing is playing.
        """
        if self.started is None:
            return None
        elapsed = time.time() - self.started
        if elapsed >= self.length_s:
            self.started = None
            return None
        return self.start_s + elapsed

    def stop(self):
        """Stop the sound."""
        if self.started is not None:
            import sounddevice
            sounddevice.stop()
        self.started = None
