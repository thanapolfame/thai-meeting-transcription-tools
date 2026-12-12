"""The speech engine: features, cutting at pauses, decoding, recognition.

Skipped as a whole where the packages from ``requirements-asr.txt`` are absent,
so the suite still passes on a machine that only repairs transcripts.  Within
it, decoding needs ffmpeg and recognition needs the downloaded model, and each
of those tests skips on its own when its piece is missing.
"""

import shutil
import subprocess
import wave
from pathlib import Path

import pytest

pytest.importorskip("numpy")

import numpy as np  # noqa: E402
import numpy.typing as npt  # noqa: E402

from thairepair import asr, speech  # noqa: E402

needs_ffmpeg = pytest.mark.skipif(asr.find_ffmpeg() is None, reason="no ffmpeg")
needs_model = pytest.mark.skipif(not asr.ready(), reason="speech model not installed")

RATE = speech.SAMPLE_RATE


def _tone(seconds: float, rate: int = RATE) -> npt.NDArray[np.float32]:
    t = np.arange(int(seconds * rate)) / rate
    return np.asarray(0.3 * np.sin(2 * np.pi * 220 * t), dtype=np.float32)


def _silence(seconds: float) -> npt.NDArray[np.float32]:
    return np.zeros(int(seconds * RATE), dtype=np.float32)


# --- cutting at pauses ------------------------------------------------------


def test_cuts_fall_in_the_pauses_and_bound_every_piece() -> None:
    """Eight-second bursts with a one-second pause between: speech-like enough."""
    pieces: list[npt.NDArray[np.float32]] = []
    for _ in range(12):
        pieces += [_tone(8.0), _silence(1.0)]
    audio = np.concatenate(pieces)

    cuts = speech.split_at_pauses(audio)
    bounds = [0, *cuts, len(audio)]

    assert cuts, "a 108 s recording must be cut"
    assert all(b - a <= speech.MAX_PIECE_S * RATE for a, b in zip(bounds, bounds[1:]))
    for cut in cuts:
        # Each cut must land on silence, not inside a burst.
        assert float(np.abs(audio[cut - 800 : cut + 800]).max()) == 0.0, cut / RATE


def test_a_recording_with_no_pauses_is_still_cut() -> None:
    audio = _tone(95.0)
    cuts = speech.split_at_pauses(audio)
    bounds = [0, *cuts, len(audio)]
    assert all(b - a <= speech.MAX_PIECE_S * RATE for a, b in zip(bounds, bounds[1:]))


def test_a_short_recording_is_not_cut() -> None:
    assert speech.split_at_pauses(_tone(20.0)) == []


# --- what counts as speech -------------------------------------------------


@pytest.mark.parametrize("noise", ["", "ะ", "อ่", " อ ", "่่่"])
def test_the_models_marks_on_silence_are_not_a_paragraph(noise: str) -> None:
    """What Paxa writes for digital silence and for a faint hiss."""
    assert not speech.is_speech(noise)


@pytest.mark.parametrize("words", ["ค่ะ", "ครับ", "ok", "ที่ประชุมมีมติ"])
def test_a_short_reply_is_still_speech(words: str) -> None:
    assert speech.is_speech(words)


# --- decoding ---------------------------------------------------------------


def _write_wav(path: Path, seconds: float, rate: int, channels: int) -> None:
    samples = (_tone(seconds, rate) * 32767).astype("<i2")
    frames = np.repeat(samples, channels) if channels > 1 else samples
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(channels)
        handle.setsampwidth(2)
        handle.setframerate(rate)
        handle.writeframes(frames.tobytes())


@needs_ffmpeg
def test_any_rate_and_layout_comes_out_16k_mono(tmp_path: Path) -> None:
    source = tmp_path / "stereo.wav"
    _write_wav(source, 3.0, 44100, 2)

    audio = speech.decode_audio(source.read_bytes())

    assert audio.dtype == np.float32
    assert abs(len(audio) - 3 * RATE) < RATE // 50


@needs_ffmpeg
def test_an_m4a_with_its_index_at_the_end_is_read_whole(tmp_path: Path) -> None:
    """A phone recorder's .m4a.  Through a pipe ffmpeg exits 0 on it having
    read nothing (or part), so the decoder must notice and fall back."""
    ffmpeg = asr.find_ffmpeg()
    assert ffmpeg is not None
    source = tmp_path / "tone.wav"
    _write_wav(source, 6.0, 48000, 1)
    target = tmp_path / "phone.m4a"
    subprocess.run(
        [str(ffmpeg), "-loglevel", "error", "-i", str(source), "-c:a", "aac", str(target)],
        check=True,
    )

    audio = speech.decode_audio(target.read_bytes())

    assert abs(len(audio) - 6 * RATE) < RATE // 10


@needs_ffmpeg
def test_junk_is_refused_with_a_reason() -> None:
    with pytest.raises(ValueError, match="ffmpeg could not decode"):
        speech.decode_audio(b"this is not audio at all" * 100)


# --- recognition ------------------------------------------------------------


@needs_model
def test_silence_produces_no_paragraphs() -> None:
    assert speech.transcribe(_silence(5.0)) == []


@needs_model
def test_a_faint_hiss_produces_no_paragraphs() -> None:
    hiss = np.random.default_rng(0).standard_normal(5 * RATE) * 1e-3
    assert speech.transcribe(np.asarray(hiss, dtype=np.float32)) == []


@needs_model
@pytest.mark.skipif(shutil.which("say") is None, reason="needs macOS speech synthesis")
def test_spoken_thai_is_transcribed(tmp_path: Path) -> None:
    """End to end on real speech: macOS's Thai voice, through the whole pipeline."""
    voices = subprocess.run(["say", "-v", "?"], capture_output=True, text=True).stdout
    if "th_TH" not in voices:
        pytest.skip("no Thai voice installed")
    voice = next(line.split()[0] for line in voices.splitlines() if "th_TH" in line)
    recording = tmp_path / "meeting.aiff"
    subprocess.run(
        ["say", "-v", voice, "-o", str(recording), "ที่ประชุมมีมติเห็นชอบงบประมาณประจำปี"],
        check=True,
    )

    minutes = speech.transcribe_recording(recording.read_bytes(), "meeting.aiff")

    assert minutes.segments == 1
    assert "ที่ประชุม" in minutes.markdown
    assert "งบประมาณ" in minutes.markdown


@needs_model
@pytest.mark.skipif(shutil.which("say") is None, reason="needs macOS speech synthesis")
def test_boost_terms_come_back_as_typed_and_unwritable_ones_are_reported(
    tmp_path: Path,
) -> None:
    voices = subprocess.run(["say", "-v", "?"], capture_output=True, text=True).stdout
    if "th_TH" not in voices:
        pytest.skip("no Thai voice installed")
    voice = next(line.split()[0] for line in voices.splitlines() if "th_TH" in line)
    recording = tmp_path / "meeting.aiff"
    subprocess.run(
        ["say", "-v", voice, "-o", str(recording), "เราจะลงโฆษณาบน TikTok เดือนหน้า"],
        check=True,
    )

    minutes = speech.transcribe_recording(
        recording.read_bytes(), "meeting.aiff", boost=["TikTok", "GPT-4"]
    )

    assert minutes.boosted == ["TikTok"]
    assert minutes.ignored == ["GPT-4"]
    assert "TikTok" in minutes.markdown.split("## บทถอดความ")[1]
