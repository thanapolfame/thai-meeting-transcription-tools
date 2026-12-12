"""The meeting tab's parts that need neither NumPy nor the model.

Markdown rendering, the installer's bookkeeping and the server's refusals all
run here on any machine, including one that has never installed the speech
packages.  The engine itself is tested in ``test_speech.py``.
"""

import hashlib
import io
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Any

import pytest

from thairepair import asr, pandoc, webgui
from thairepair.transcript import (
    MAX_BOOST_TERMS,
    Segment,
    boost_terms,
    clock,
    escape,
    render_markdown,
    restore_spelling,
    spoken_form,
)

WHEN = datetime(2026, 12, 11, 9, 30)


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


def test_boost_terms_are_named_in_the_details() -> None:
    text = render_markdown(
        [], source="m.wav", duration=1.0, model="m", when=WHEN, boost=["สมชาย", "TikTok"]
    )
    assert "| คำเฉพาะที่เน้น | สมชาย, TikTok |" in text


def test_without_boost_terms_there_is_no_such_row() -> None:
    text = render_markdown([], source="m.wav", duration=1.0, model="m", when=WHEN)
    assert "คำเฉพาะ" not in text


# --- word boost -------------------------------------------------------------


def test_boost_terms_split_on_lines_and_commas() -> None:
    raw = "สมชาย, Paxa  Labs\n\n  TikTok ,\npaxa labs\n"
    assert boost_terms(raw) == ["สมชาย", "Paxa Labs", "TikTok"]


def test_no_boost_terms_is_an_empty_list() -> None:
    assert boost_terms("") == []
    assert boost_terms(" ,\n ") == []


def test_too_many_boost_terms_are_refused() -> None:
    with pytest.raises(ValueError, match="at most"):
        boost_terms(",".join(f"term{i}" for i in range(MAX_BOOST_TERMS + 1)))


def test_an_overlong_boost_term_is_refused() -> None:
    with pytest.raises(ValueError, match="characters"):
        boost_terms("ก" * 41)


@pytest.mark.parametrize(
    ("term", "heard"),
    [("TikTok", "tiktok"), ("Wi-Fi", "wi fi"), ("McDonald's", "mcdonald's"), ("สมชาย", "สมชาย")],
)
def test_spoken_form_is_how_the_model_writes_a_term(term: str, heard: str) -> None:
    assert spoken_form(term) == heard


def test_the_users_spelling_is_restored_for_whole_words_only() -> None:
    text = "ลงโฆษณาบนfacebookและtiktok ส่วน tiktoker ไม่เกี่ยว ใช้ wi fi ฟรี"
    assert restore_spelling(text, ["Facebook", "TikTok", "Wi-Fi"]) == (
        "ลงโฆษณาบนFacebookและTikTok ส่วน tiktoker ไม่เกี่ยว ใช้ Wi-Fi ฟรี"
    )


def test_thai_terms_never_change_the_text() -> None:
    text = "สมชายและสมหญิง"
    assert restore_spelling(text, ["สมชาย"]) == text


def test_a_name_without_an_extension_is_its_own_title() -> None:
    text = render_markdown([], source="recording", duration=1.0, model="m", when=WHEN)
    assert text.startswith("# บันทึกการประชุม · recording\n")


# --- the installer ----------------------------------------------------------


def test_requirements_file_lists_every_package_the_tab_checks() -> None:
    """``missing_packages`` and pip read two different lists; keep them one."""
    listed = asr.REQUIREMENTS.read_text(encoding="utf-8")
    for dist in asr.PACKAGES.values():
        assert f"\n{dist}>=" in listed or f"\n{dist}==" in listed, dist


def test_the_download_size_shown_matches_the_pinned_files() -> None:
    assert 55 <= asr.DOWNLOAD_MB <= 60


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


def _serve(monkeypatch: pytest.MonkeyPatch, body: bytes) -> list[urllib.request.Request]:
    """Answer every download with ``body``; the returned list collects the requests."""
    seen: list[urllib.request.Request] = []

    def urlopen(request: urllib.request.Request, timeout: float) -> _FakeResponse:
        seen.append(request)
        return _FakeResponse(body)

    monkeypatch.setattr("urllib.request.urlopen", urlopen)
    return seen


def test_a_download_that_hashes_wrong_leaves_nothing_behind(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(asr, "MODEL_DIR", tmp_path)
    item = asr.ModelFile("meta.json", 4, "0" * 64)
    _serve(monkeypatch, b"evil")

    with pytest.raises(ValueError, match="checksum"):
        asr._download(item, lambda message: None)
    assert list(tmp_path.iterdir()) == []


def test_a_download_larger_than_published_is_cut_off(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(asr, "MODEL_DIR", tmp_path)
    item = asr.ModelFile("meta.json", 2, "0" * 64)
    _serve(monkeypatch, b"far too long")

    with pytest.raises(ValueError):
        asr._download(item, lambda message: None)
    assert list(tmp_path.iterdir()) == []


def test_a_verified_download_lands_under_its_own_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(asr, "MODEL_DIR", tmp_path)
    body = b'{"n_fft": 512}'
    item = asr.ModelFile("meta.json", len(body), hashlib.sha256(body).hexdigest())
    _serve(monkeypatch, body)

    asr._download(item, lambda message: None)
    assert [p.name for p in tmp_path.iterdir()] == ["meta.json"]
    assert (tmp_path / "meta.json").read_bytes() == body


def test_a_download_names_its_client(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Paxa's CDN answers urllib's default User-Agent with a 403."""
    monkeypatch.setattr(asr, "MODEL_DIR", tmp_path)
    body = b"{}"
    item = asr.ModelFile("config.json", len(body), hashlib.sha256(body).hexdigest())
    seen = _serve(monkeypatch, body)

    asr._download(item, lambda message: None)
    assert seen[0].full_url == asr.WEIGHTS_URL + "config.json"
    assert seen[0].get_header("User-agent") == asr.USER_AGENT


def test_install_does_not_refetch_files_already_in_place(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Pressing the button again after a dropped line resumes, it does not restart."""
    monkeypatch.setattr(asr, "MODEL_DIR", tmp_path)
    monkeypatch.setattr(asr, "missing_packages", lambda: [])
    for item in asr.MODEL_FILES:
        (tmp_path / item.name).write_bytes(b"\0" * item.size)

    fetched: list[str] = []

    def download(item: asr.ModelFile, report: Any) -> None:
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
    }
    assert isinstance(caps["ready"], bool)


def test_an_upload_before_setup_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(asr, "ready", lambda: False)
    with pytest.raises(ValueError, match="not installed"):
        webgui.transcribe_upload(b"RIFF....", "meeting.wav")


def test_an_empty_upload_is_refused() -> None:
    with pytest.raises(ValueError, match="empty"):
        webgui.transcribe_upload(b"", "meeting.wav")


def test_audio_has_a_higher_ceiling_than_text() -> None:
    """An hour of .wav is ~600 MB; the 32 MB text limit would refuse it."""
    assert webgui.MAX_AUDIO_BYTES >= 700 * 1024 * 1024 > webgui.MAX_BYTES
