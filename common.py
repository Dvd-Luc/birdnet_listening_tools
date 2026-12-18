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
        pooled = visible[:, :n_kept:step].copy()
        for k in range(1, step):                                    # ten times faster than reshape + max
            np.maximum(pooled, visible[:, k:n_kept:step], out=pooled)
        visible = pooled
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
    """Plays one stretch of sound at a time through the computer's default output.

    The position follows the sound card, not the moment play() was called: between the two, the sound
    waits in buffers, from a few hundredths of a second to several tenths depending on the computer.

    Attributes:
        delay_s (float): Extra delay of the position, for what the sound card does not report (Bluetooth).
    """

    def __init__(self, delay_s=0.0):
        """Nothing is playing; the sound library is only loaded on the first play().

        Args:
            delay_s (float): Extra delay of the position, seconds.
        """
        self.delay_s, self.start_s, self.length_s = delay_s, 0.0, 0.0
        self._stream, self._playing = None, False
        self._heard_from = None                          # clock time at which the first sample is heard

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
        self.stop()
        segment = audio[int(start_s * sample_rate):int(end_s * sample_rate)].astype(np.float32)
        if not len(segment):
            return
        if np.abs(segment).max() > 0:
            segment *= 0.8 / np.abs(segment).max()
        self.start_s, self.length_s = start_s, len(segment) / sample_rate
        try:
            self._start(sounddevice, segment, sample_rate)
        except sounddevice.PortAudioError:               # device without this sample rate: 48 kHz works everywhere
            self.stop()
            times = np.arange(0, len(segment), sample_rate / 48000)
            self._start(sounddevice, np.interp(times, np.arange(len(segment)), segment).astype(np.float32), 48000)
        self._playing = True

    def _start(self, sounddevice, segment, rate):
        """Open the sound device and start.

        Args:
            sounddevice (module): The sound library.
            segment (numpy.ndarray): Mono samples to play.
            rate (int): Their sample rate.
        """
        self._heard_from, sent = None, 0

        def fill(out, frames, times, _status):
            """Give the sound card its next samples, and note when they will be heard."""
            nonlocal sent
            wait = times.outputBufferDacTime - times.currentTime
            if not 0 < wait < 2:                         # some sound systems do not say
                wait = stream.latency
            heard_from = time.perf_counter() + wait - sent / rate
            if self._heard_from is None or abs(heard_from - self._heard_from) > 0.02:    # smaller changes are noise
                self._heard_from = heard_from
            part = segment[sent:sent + frames]
            out[:len(part), 0] = part
            out[len(part):] = 0
            sent += frames
            if sent > len(segment) + rate / 2:           # silence at the end: the last samples are never cut
                raise sounddevice.CallbackStop

        stream = self._stream = sounddevice.OutputStream(samplerate=rate, channels=1, dtype="float32", callback=fill)
        stream.start()

    def position(self):
        """What is being heard now.

        Returns:
            float | None: Seconds, or None when nothing is playing.
        """
        if not self._playing:
            return None
        elapsed = 0.0 if self._heard_from is None else max(0.0, time.perf_counter() - self._heard_from - self.delay_s)
        if elapsed >= self.length_s:
            self._playing = False
            return None
        return self.start_s + elapsed

    def stop(self):
        """Stop the sound."""
        self._playing = False
        if self._stream is not None:
            self._stream.abort()
            self._stream.close()
            self._stream = None
