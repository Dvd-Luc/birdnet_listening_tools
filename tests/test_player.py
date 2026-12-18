"""Player: the position follows what is heard (with a sound card that exists only here, and a clock moved by hand)."""
import sys
import types

import numpy as np
import pytest

import common

RATE = 8000


@pytest.fixture
def card(monkeypatch):
    """A sound card whose sound comes out `wait` seconds after it is asked for.

    Returns:
        types.SimpleNamespace: now (clock, s), wait (s), rates (accepted), stream (the last one opened).
    """
    card = types.SimpleNamespace(now=100.0, wait=0.3, reported=True, rates=(RATE, 48000), stream=None)

    class PortAudioError(Exception):
        """As in sounddevice."""

    class OutputStream:
        """As in sounddevice; ask() does what the sound card would do."""

        latency = 0.25

        def __init__(self, samplerate, callback, **_options):
            if samplerate not in card.rates:
                raise PortAudioError("Invalid sample rate")
            self.rate, self.callback, self.closed, card.stream = samplerate, callback, False, self

        def ask(self, frames):
            """Ask for samples."""
            out = np.ones((frames, 1), np.float32)
            times = types.SimpleNamespace(currentTime=5.0, outputBufferDacTime=5.0 + card.wait if card.reported else 0.0)
            self.callback(out, frames, times, None)
            return out[:, 0]

        def start(self):
            """Nothing to do."""

        def abort(self):
            """Nothing to do."""

        def close(self):
            """Remember it."""
            self.closed = True

    monkeypatch.setitem(sys.modules, "sounddevice", types.SimpleNamespace(
        PortAudioError=PortAudioError, CallbackStop=StopIteration, OutputStream=OutputStream))
    monkeypatch.setattr(common.time, "perf_counter", lambda: card.now)
    return card


def test_position_waits_for_the_sound(card):
    """The bar stays at the start until the sound comes out, then follows it to its end."""
    player = common.Player()
    player.play(np.ones(10 * RATE, np.float32), RATE, 2.0, 4.0)
    card.now += 1                                          # slow to start: nothing was asked for yet
    assert player.position() == 2.0
    card.stream.ask(800)
    card.now += 0.3
    assert player.position() == pytest.approx(2.0)
    card.now += 1.5
    assert player.position() == pytest.approx(3.5)
    card.now += 0.5
    assert player.position() is None


def test_position_after_an_interruption_and_with_a_delay(card):
    """If the sound card falls behind, so does the bar; the delay asked for is added."""
    player = common.Player(0.2)
    player.play(np.ones(10 * RATE, np.float32), RATE, 0.0, 5.0)
    card.stream.ask(RATE)
    card.now += 1.5                                        # 0.5 s late
    card.stream.ask(RATE)
    card.now += 0.5
    assert player.position() == pytest.approx(1.0 + 0.5 - 0.3 - 0.2)


def test_card_that_does_not_report_its_delay(card):
    """The latency of the stream is used instead."""
    card.reported = False
    player = common.Player()
    player.play(np.ones(10 * RATE, np.float32), RATE, 0.0, 5.0)
    card.stream.ask(800)
    card.now += 1.25
    assert player.position() == pytest.approx(1.0)


def test_samples_and_stop(card):
    """Every sample is given once, then silence; a new sound closes the one before."""
    sound = np.linspace(-0.8, 0.8, RATE, dtype=np.float32)
    player = common.Player()
    player.play(sound, RATE, 0.0, 1.0)
    first, given = card.stream, np.concatenate([card.stream.ask(3000) for _ in range(4)])
    assert np.allclose(given[:RATE], sound) and not given[RATE:].any()
    with pytest.raises(StopIteration):
        first.ask(3000)
    player.play(sound, RATE, 0.0, 1.0)
    assert first.closed and card.stream is not first
    player.stop()
    assert card.stream.closed and player.position() is None


def test_rate_the_card_refuses(card):
    """The sound is converted to 48 kHz and lasts as long."""
    card.rates = (48000,)
    player = common.Player()
    player.play(np.ones(RATE, np.float32), RATE, 0.0, 1.0)
    card.stream.ask(4800)
    card.now += 0.3 + 0.75
    assert card.stream.rate == 48000 and player.position() == pytest.approx(0.75)
