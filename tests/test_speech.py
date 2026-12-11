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
pytest.importorskip("onnxruntime")

import numpy as np  # noqa: E402
import numpy.typing as npt  # noqa: E402

from thairepair import asr, speech  # noqa: E402
from thairepair.speakers import Turn, plan_regions  # noqa: E402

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


# --- features ---------------------------------------------------------------


def test_features_have_one_frame_per_hop_and_are_normalised(tmp_path: Path) -> None:
    """With a stand-in filterbank, so this runs without the model."""
    rng = np.random.default_rng(0)
    np.savez(
        tmp_path / "frontend.npz",
        fb=rng.random((80, 257)).astype(np.float32),
        window=np.hanning(400).astype(np.float32),
    )
    settings = speech.Settings(
        n_fft=512, hop=160, win=400, preemph=0.97, log_guard=5.96e-08, mag_power=2.0,
        blank_id=2048, durations=(0, 1, 2, 3, 4), max_symbols=10,
        pred_hidden=640, pred_layers=1,
    )
    features = speech.Frontend(tmp_path, settings)(_tone(2.0))

    assert features.shape == (1, 80, 2 * RATE // 160 + 1)
    assert features.dtype == np.float32
    # Zero up to float32 rounding, which a pure tone's wide bands push to ~1e-4.
    assert np.allclose(features[0].mean(axis=1), 0.0, atol=1e-3)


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


# --- speakers -----------------------------------------------------------------


def test_pieces_of_a_long_region_are_offsets_into_the_whole_recording() -> None:
    """``split_at_pauses`` answers relative to the slice it is given."""
    pieces: list[npt.NDArray[np.float32]] = []
    for _ in range(12):
        pieces += [_tone(8.0), _silence(1.0)]
    audio = np.concatenate([_silence(50.0), *pieces])
    start = 50 * RATE

    spans = speech._pieces(audio, start, len(audio))

    assert spans[0][0] == start and spans[-1][1] == len(audio)
    assert all(a[1] == b[0] for a, b in zip(spans, spans[1:]))
    for begin, _ in spans[1:]:
        assert float(np.abs(audio[begin - 800 : begin + 800]).max()) == 0.0


def test_a_misplaced_change_of_speaker_moves_to_the_pause() -> None:
    """The diarizer put the change at 8.0 s; the people swapped at 10.3-10.9 s."""
    audio = np.concatenate(
        [_silence(2.0), _tone(8.3), _silence(0.6), _tone(8.0), _silence(2.0)]
    )
    regions = [Turn(0.0, 8.0, 1), Turn(8.0, len(audio) / RATE, 2)]

    snapped = speech.snap_to_pauses(audio, regions)

    assert [r.speaker for r in snapped] == [1, 2]
    assert 10.3 <= snapped[0].end <= 10.9
    assert snapped[0].end == snapped[1].start


def test_a_change_with_no_pause_nearby_stays_put() -> None:
    audio = np.concatenate([_silence(2.0), _tone(20.0), _silence(2.0)])
    regions = [Turn(0.0, 12.0, 1), Turn(12.0, 24.0, 2)]
    assert speech.snap_to_pauses(audio, regions) == regions


def test_a_window_that_is_all_quiet_is_no_evidence_of_a_pause() -> None:
    """With no silence anywhere, the loudness floor is the speech itself."""
    audio = _tone(20.0)
    regions = [Turn(0.0, 10.0, 1), Turn(10.0, 20.0, 2)]
    assert speech.snap_to_pauses(audio, regions) == regions


needs_speakers = pytest.mark.skipif(
    not asr.diarize_ready(), reason="speaker diarization not installed"
)


@needs_speakers
@pytest.mark.skipif(shutil.which("say") is None, reason="needs macOS speech synthesis")
def test_three_voices_are_told_apart(tmp_path: Path) -> None:
    """A synthetic meeting: macOS's two Thai voices plus one pitched down.

    Each voice needs about ten seconds of speech in all before its voiceprint
    stands apart; with less, the two stock voices merge.

    Runs the recogniser and the diarizer in one process, which is also what
    keeps the two bundled ONNX Runtimes honest about coexisting.  Scored as the
    share of speech time attributed to the right person, after mapping each
    numbered speaker to the voice it overlaps most.
    """
    voices = subprocess.run(["say", "-v", "?"], capture_output=True, text=True).stdout
    thai = [line.split()[0] for line in voices.splitlines() if "th_TH" in line]
    if len(thai) < 2:
        pytest.skip("needs two Thai voices")
    ffmpeg = asr.find_ffmpeg()
    assert ffmpeg is not None

    script = [
        (thai[0], False, "สวัสดีครับทุกท่าน วันนี้เราจะประชุมเรื่องงบประมาณประจำปี ขอเริ่มที่ฝ่ายการเงินก่อนเลยครับ"),
        (thai[1], False, "ขอบคุณค่ะ ไตรมาสที่สามรายได้เพิ่มขึ้นร้อยละสิบห้า แต่ค่าใช้จ่ายด้านบุคลากรก็สูงขึ้นเช่นกันค่ะ"),
        (thai[0], True, "ผมขอเสริมนะครับ ฝ่ายไอทีต้องการงบเพิ่มสำหรับระบบใหม่ ประมาณสองล้านบาทครับ"),
        (thai[0], False, "เข้าใจครับ แล้วระบบใหม่นี้จะเสร็จเมื่อไหร่ครับ"),
        (thai[0], True, "คาดว่าภายในไตรมาสแรกของปีหน้าครับ ถ้าได้รับอนุมัติภายในเดือนนี้"),
        (thai[1], False, "ฝ่ายการเงินเห็นด้วยค่ะ แต่ขอให้แบ่งจ่ายเป็นสองงวดเพื่อลดความเสี่ยงค่ะ"),
        (thai[0], False, "ดีครับ ที่ประชุมมีมติเห็นชอบ และมอบหมายให้ฝ่ายไอทีจัดทำแผนการดำเนินงานครับ"),
        (thai[1], False, "รับทราบค่ะ จะส่งรายละเอียดงบประมาณให้ภายในวันศุกร์นี้ค่ะ"),
    ]
    clips: list[npt.NDArray[np.float32]] = []
    truth: list[tuple[float, float, str]] = []
    clock = 0.0
    for i, (voice, low, line) in enumerate(script):
        spoken = tmp_path / f"{i}.aiff"
        subprocess.run(["say", "-v", voice, "-o", str(spoken), line], check=True)
        raw = spoken.read_bytes()
        if low:
            pitched = tmp_path / f"{i}.wav"
            subprocess.run(
                [str(ffmpeg), "-loglevel", "error", "-i", str(spoken), "-af",
                 "asetrate=22050*0.78,aresample=22050,atempo=1.28", str(pitched)],
                check=True,
            )
            raw = pitched.read_bytes()
        clip = speech.decode_audio(raw)
        truth.append((clock, clock + len(clip) / RATE, f"{voice}{'-low' if low else ''}"))
        clips += [clip, _silence(0.6)]
        clock += len(clip) / RATE + 0.6
    audio = np.concatenate(clips)

    from thairepair.diarize import speaker_turns

    regions = speech.snap_to_pauses(
        audio, plan_regions(speaker_turns(audio, RATE), len(audio) / RATE)
    )
    segments = speech.transcribe(audio, regions)

    assert {r.speaker for r in regions} == {1, 2, 3}
    overlap: dict[tuple[int, str], float] = {}
    for region in regions:
        for start, end, who in truth:
            shared = max(0.0, min(region.end, end) - max(region.start, start))
            overlap[(region.speaker, who)] = overlap.get((region.speaker, who), 0.0) + shared
    best = {
        speaker: max((v, who) for (s, who), v in overlap.items() if s == speaker)[1]
        for speaker in {r.speaker for r in regions}
    }
    right = sum(v for (s, who), v in overlap.items() if best[s] == who)
    spoken_time = sum(end - start for start, end, _ in truth)
    assert right / spoken_time >= 0.9, (right / spoken_time, regions)
    assert any("งบประมาณ" in s.text for s in segments)
    assert all(s.speaker in {1, 2, 3} for s in segments)
