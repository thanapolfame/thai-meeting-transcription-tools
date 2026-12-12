"""The speech engine: what counts as speech, decoding, recognition, paragraphs.

Skipped as a whole where the packages from ``requirements-asr.txt`` are absent,
so the suite still passes on a machine that only repairs transcripts.  Within
it, decoding needs ffmpeg and recognition needs the downloaded model, and each
of those tests skips on its own when its piece is missing.
"""

import os
import shutil
import subprocess
import sys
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
def test_the_model_loads_its_thai_characters_whatever_the_locale() -> None:
    """Windows reads a bare ``open()`` as cp1252/cp874, where the package's
    config read raised "'charmap' codec can't decode byte 0x81".  A Latin-1
    locale stands in for it here: there the same read succeeds but garbles."""
    script = (
        "import locale\n"
        "from thairepair import asr, speech\n"
        "print(locale.getencoding())\n"
        "chars = speech.Recognizer(asr.MODEL_DIR, 1).model.model.chars\n"
        "print('ก' in chars and 'ฮ' in chars)\n"
    )
    env = {**os.environ, "LC_ALL": "en_US.ISO8859-1", "PYTHONUTF8": "0"}
    result = subprocess.run(
        [sys.executable, "-c", script],
        env=env,
        capture_output=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    assert result.returncode == 0, result.stderr
    encoding, loaded = result.stdout.split()
    if encoding.lower().replace("-", "") == "utf8":
        pytest.skip("no non-UTF-8 locale on this machine")
    assert loaded == "True"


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


# --- paragraphs -------------------------------------------------------------


def _say(tmp_path: Path, text: str) -> npt.NDArray[np.float32]:
    """``text`` in macOS's Thai voice, decoded the way an upload is.

    ``[[slnc 3000]]`` in the text is three seconds of silence.
    """
    if shutil.which("say") is None:
        pytest.skip("needs macOS speech synthesis")
    voices = subprocess.run(["say", "-v", "?"], capture_output=True, text=True).stdout
    if "th_TH" not in voices:
        pytest.skip("no Thai voice installed")
    voice = next(line.split()[0] for line in voices.splitlines() if "th_TH" in line)
    recording = tmp_path / "said.aiff"
    subprocess.run(["say", "-v", voice, "-o", str(recording), text], check=True)
    return speech.decode_audio(recording.read_bytes())


@needs_model
def test_a_long_pause_starts_a_paragraph_stamped_at_its_first_word(tmp_path: Path) -> None:
    audio = _say(
        tmp_path,
        "วาระแรกเรื่องงบประมาณ [[slnc 3000]] วาระที่สองเรื่องการรับพนักงานใหม่",
    )

    segments = speech.transcribe(audio)

    assert len(segments) == 2
    assert "งบประมาณ" in segments[0].text
    assert "พนักงาน" in segments[1].text
    # Stamped where the second item's speech starts, at the far end of the
    # 3 s silence, not where the silence starts.
    gap_end = segments[0].end + 3.0
    assert segments[0].end < segments[1].start <= gap_end + 0.5


@needs_model
def test_a_breath_between_clauses_does_not_split_a_paragraph(tmp_path: Path) -> None:
    audio = _say(tmp_path, "ฝ่ายการตลาดขอเพิ่มงบ [[slnc 300]] เพื่อทำแคมเปญออนไลน์")
    assert len(speech.transcribe(audio)) == 1


@needs_model
def test_a_paragraph_without_pauses_is_still_bounded(tmp_path: Path) -> None:
    sentence = "ที่ประชุมได้พิจารณารายละเอียดของงบประมาณประจำปีอย่างรอบคอบ "
    audio = _say(tmp_path, sentence * 14)
    assert len(audio) > 45 * RATE, "the test needs more than one paragraph's worth"

    segments = speech.transcribe(audio)

    assert len(segments) >= 2
    assert all(seg.end - seg.start <= speech.MAX_PARAGRAPH_S + 1.0 for seg in segments)
