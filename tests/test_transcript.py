"""The meeting tab's parts that need neither NumPy nor the model.

Markdown rendering, the installer's bookkeeping and the server's refusals all
run here on any machine, including one that has never installed the speech
packages.  The engine itself is tested in ``test_speech.py``.
"""

import hashlib
import io
from datetime import datetime
from pathlib import Path
from typing import Any

import pytest

from thairepair import asr, pandoc, webgui
from thairepair.transcript import Segment, clock, escape, render_markdown

WHEN = datetime(2026, 12, 11, 9, 30)

#: Never fetched: every test that downloads replaces ``urlopen``.
URL = "https://example.invalid/meta.json"


# --- rendering --------------------------------------------------------------


@pytest.mark.parametrize(
    ("seconds", "expected"),
    [(0.0, "00:00:00"), (59.9, "00:00:59"), (3725.4, "01:02:05"), (36000.0, "10:00:00")],
)
def test_clock_always_shows_hours(seconds: float, expected: str) -> None:
    assert clock(seconds) == expected


def test_markdown_syntax_in_a_file_name_is_escaped() -> None:
    assert escape("q3|budget_*final*.m4a") == r"q3\|budget\_\*final\*.m4a"


def test_thai_passes_through_escape_untouched() -> None:
    assert escape("ที่ประชุมมีมติเห็นชอบ") == "ที่ประชุมมีมติเห็นชอบ"


def test_each_segment_is_a_timestamped_paragraph() -> None:
    segments = [
        Segment(0.0, 26.0, "สวัสดีครับทุกท่าน"),
        Segment(26.0, 55.5, "วาระแรก"),
        Segment(3600.0, 3610.0, "ปิดประชุม"),
    ]
    text = render_markdown(
        segments, source="meeting.m4a", duration=3610.0, model="m", when=WHEN
    )

    assert text.startswith("# บันทึกการประชุม · meeting\n")
    assert "| ความยาว | 01:00:10 |" in text
    assert "| ถอดความเมื่อ | 2026-12-11 09:30 |" in text
    assert "\n**[00:00:00]** สวัสดีครับทุกท่าน\n\n**[00:00:26]** วาระแรก\n" in text
    assert "**[01:00:00]** ปิดประชุม" in text


def test_a_recording_with_no_speech_says_so() -> None:
    text = render_markdown([], source="silence.wav", duration=5.0, model="m", when=WHEN)
    assert "ไม่พบเสียงพูด" in text


def test_diarized_paragraphs_name_their_speaker() -> None:
    segments = [Segment(0.0, 8.6, "สวัสดีครับ", 1), Segment(8.6, 17.5, "ขอบคุณค่ะ", 2)]
    text = render_markdown(segments, source="m.wav", duration=17.5, model="m", when=WHEN)

    assert "**[00:00:00] ผู้พูด 1:** สวัสดีครับ" in text
    assert "**[00:00:08] ผู้พูด 2:** ขอบคุณค่ะ" in text
    assert "| ผู้พูด | 2 คน (แยกอัตโนมัติ) |" in text
    assert "ไม่แยกผู้พูด" not in text  # the caveat must not contradict the labels


def test_a_name_without_an_extension_is_its_own_title() -> None:
    text = render_markdown([], source="recording", duration=1.0, model="m", when=WHEN)
    assert text.startswith("# บันทึกการประชุม · recording\n")


# --- the installer ----------------------------------------------------------


def test_requirements_file_lists_every_package_the_tab_checks() -> None:
    """``missing_packages`` and pip read two different lists; keep them one."""
    listed = asr.REQUIREMENTS.read_text(encoding="utf-8")
    for dist in asr.PACKAGES.values():
        assert f"\n{dist}>=" in listed, dist


def test_diarize_requirements_list_every_package_it_checks() -> None:
    listed = asr.DIARIZE_REQUIREMENTS.read_text(encoding="utf-8")
    for dist in asr.DIARIZE_PACKAGES.values():
        assert f"\n{dist}>=" in listed, dist


def test_diarization_is_never_part_of_plain_readiness() -> None:
    """Adding it to the ASR lists would mark every finished setup incomplete."""
    assert not set(asr.DIARIZE_PACKAGES) & set(asr.PACKAGES)
    assert "sherpa" not in asr.REQUIREMENTS.read_text(encoding="utf-8")


def test_diarization_install_needs_speech_recognition_first(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(asr, "ready", lambda: False)
    with pytest.raises(ValueError, match="install speech recognition first"):
        asr.install_diarization()


def test_the_download_size_shown_matches_the_pinned_files() -> None:
    assert 130 <= asr.DOWNLOAD_MB <= 150


def test_an_empty_folder_is_not_an_installed_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(asr, "MODEL_DIR", tmp_path)
    assert not asr.model_installed()


def test_a_truncated_file_is_not_an_installed_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(asr, "MODEL_DIR", tmp_path)
    for item in asr.MODEL_FILES:
        (tmp_path / item.name).write_bytes(b"")
    assert not asr.model_installed()


class _FakeResponse(io.BytesIO):
    """Enough of ``urlopen``'s answer for :func:`asr._download`."""

    def __enter__(self) -> "_FakeResponse":
        return self


def _serve(monkeypatch: pytest.MonkeyPatch, body: bytes) -> None:
    def urlopen(url: str, timeout: float) -> _FakeResponse:
        return _FakeResponse(body)

    monkeypatch.setattr("urllib.request.urlopen", urlopen)


def test_a_download_that_hashes_wrong_leaves_nothing_behind(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(asr, "MODEL_DIR", tmp_path)
    item = asr.ModelFile("meta.json", 4, "0" * 64, URL)
    _serve(monkeypatch, b"evil")

    with pytest.raises(ValueError, match="checksum"):
        asr._download(item, tmp_path, lambda message: None)
    assert list(tmp_path.iterdir()) == []


def test_a_download_larger_than_published_is_cut_off(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(asr, "MODEL_DIR", tmp_path)
    item = asr.ModelFile("meta.json", 2, "0" * 64, URL)
    _serve(monkeypatch, b"far too long")

    with pytest.raises(ValueError):
        asr._download(item, tmp_path, lambda message: None)
    assert list(tmp_path.iterdir()) == []


def test_a_verified_download_lands_under_its_own_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(asr, "MODEL_DIR", tmp_path)
    body = b'{"n_fft": 512}'
    item = asr.ModelFile("meta.json", len(body), hashlib.sha256(body).hexdigest(), URL)
    _serve(monkeypatch, body)

    asr._download(item, tmp_path, lambda message: None)
    assert [p.name for p in tmp_path.iterdir()] == ["meta.json"]
    assert (tmp_path / "meta.json").read_bytes() == body


def test_install_does_not_refetch_files_already_in_place(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Pressing the button again after a dropped line resumes, it does not restart."""
    monkeypatch.setattr(asr, "MODEL_DIR", tmp_path)
    monkeypatch.setattr(asr, "missing_packages", lambda: [])
    for item in asr.MODEL_FILES:
        (tmp_path / item.name).write_bytes(b"\0" * item.size)

    fetched: list[str] = []

    def download(item: asr.ModelFile, folder: Path, report: Any) -> None:
        fetched.append(item.name)

    monkeypatch.setattr(asr, "_download", download)
    # install() finishes by checking for ffmpeg and pandoc; neither is what
    # this test is about, and this module must pass on a machine with neither.
    monkeypatch.setattr(asr, "find_ffmpeg", lambda refresh=False: Path("ffmpeg"))
    monkeypatch.setattr(pandoc, "find", lambda refresh=False: Path("pandoc"))
    asr.install()
    assert fetched == []


# --- the server -------------------------------------------------------------


def test_capabilities_name_everything_the_page_reads() -> None:
    caps = webgui.asr_capabilities()
    assert set(caps) == {
        "ready",
        "missing_packages",
        "model",
        "ffmpeg",
        "docx",
        "download_mb",
        "model_name",
        "model_url",
        "license_url",
        "diarize",
    }
    assert isinstance(caps["ready"], bool)
    assert set(caps["diarize"]) == {"ready", "missing_packages", "model", "download_mb"}


def test_an_upload_before_setup_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(asr, "ready", lambda: False)
    with pytest.raises(ValueError, match="not installed"):
        webgui.transcribe_upload(b"RIFF....", "meeting.wav")


@pytest.mark.parametrize(
    ("value", "expected"), [("", None), ("  ", None), ("1", 1), ("3", 3), ("20", 20)]
)
def test_the_speaker_count_box(value: str, expected: int | None) -> None:
    assert webgui.speaker_count({"num_speakers": [value]}) == expected


@pytest.mark.parametrize("value", ["0", "21", "-2", "three", "2.5"])
def test_a_bad_speaker_count_is_refused(value: str) -> None:
    with pytest.raises(ValueError, match="1-20"):
        webgui.speaker_count({"num_speakers": [value]})


def test_a_bad_speaker_count_is_refused_before_any_work(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(asr, "ready", lambda: True)
    params = {"speakers": ["1"], "num_speakers": ["x"]}
    with pytest.raises(ValueError, match="1-20"):
        webgui.transcribe_upload(b"audio", "m.wav", params)


def test_speakers_without_the_extra_is_an_error_not_a_plain_transcript(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("numpy")
    monkeypatch.setattr(asr, "ready", lambda: True)
    monkeypatch.setattr(asr, "diarize_ready", lambda: False)
    with pytest.raises(ValueError, match="diarization is not installed"):
        webgui.transcribe_upload(b"audio", "m.wav", {"speakers": ["1"]})


def test_an_empty_upload_is_refused() -> None:
    with pytest.raises(ValueError, match="empty"):
        webgui.transcribe_upload(b"", "meeting.wav")


def test_audio_has_a_higher_ceiling_than_text() -> None:
    """An hour of .wav is ~600 MB; the 32 MB text limit would refuse it."""
    assert webgui.MAX_AUDIO_BYTES >= 700 * 1024 * 1024 > webgui.MAX_BYTES
