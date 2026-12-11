"""Set up offline Thai speech recognition: the packages, the model, and ffmpeg.

The meeting-transcription tab needs three things that a fresh checkout does not
have, and this module finds or fetches each of them.  It is stdlib only, on
purpose: the GUI asks it what is missing on every visit to the tab, and that
question has to be answerable in a venv that has none of the answers yet.  The
engine that needs NumPy lives in :mod:`thairepair.speech` and is imported only
once :func:`ready` says it can be.

- **The packages** in ``requirements-asr.txt``: NumPy, ONNX Runtime,
  SentencePiece and a bundled ffmpeg.  ``start-gui`` installs
  ``requirements.txt`` only when it first builds ``.venv``, so a machine set up
  before this tab existed can never pick them up that way; :func:`install` runs
  pip in the interpreter that is serving the page instead.
- **The model**: OpenThai2.1 ASR Edge, as the ONNX graphs its authors publish.
  It is pinned to one revision and every file is checked against its sha256, so
  what runs is what was tested, and an upstream push cannot change it.  The
  files land in ``~/.thairepair/asr`` next to the downloaded pandoc.
- **pandoc**, optionally, for the ``.docx``.  The tab's whole point is a
  ``.md`` *and* a ``.docx``, so the setup fetches pandoc too when this machine
  lacks it.  It is not part of :func:`ready`: the ``.md`` stands on its own,
  and transcription never waits on the converter's dependency.
- **ffmpeg**, which decodes whatever the recorder produced (``.m4a``, ``.mp3``,
  ``.wav`` at any rate) to the 16 kHz mono the model reads.  One on ``PATH``
  wins over the bundled copy, the same rule :mod:`thairepair.pandoc` follows.

As with pandoc, **the download is never automatic.**  :func:`install` is reached
only from the tab's button or ``transcribe.py --install``.  It fetches about
140 MB of model and 100 MB of packages, and that is the user's decision.  Once it
is done nothing here touches the network again: transcription is offline and
runs on the CPU.
"""

import hashlib
import importlib
import importlib.util
import os
import shutil
import subprocess
import sys
import urllib.error
import urllib.request
from collections.abc import Callable
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

from . import pandoc

#: The model, pinned.  Edge is the CPU build of OpenThai2.1 ASR: 33 million
#: parameters, whole-utterance (not streaming), no PyTorch needed.
REPO = "iapp/OpenThai2.1-ASR-Edge-20261205"
REVISION = "3791e157165e9f72d1c7010858de5228203be860"
MODEL_NAME = "OpenThai2.1 ASR Edge"
MODEL_URL = f"https://huggingface.co/{REPO}"
LICENSE_URL = f"{MODEL_URL}/blob/{REVISION}/LICENSE"

#: Where the model is kept.  The revision is in the name, so bumping it fetches
#: a fresh copy beside the old one rather than mixing files from two releases.
MODEL_DIR = (
    Path.home() / ".thairepair" / "asr" / f"{REPO.rpartition('/')[2]}-{REVISION[:12]}"
)

REQUIREMENTS = Path(__file__).parent.parent / "requirements-asr.txt"

#: Import name → distribution name, for everything in ``requirements-asr.txt``.
PACKAGES: dict[str, str] = {
    "numpy": "numpy",
    "onnxruntime": "onnxruntime",
    "sentencepiece": "sentencepiece",
    "imageio_ffmpeg": "imageio-ffmpeg",
}

#: Generous: the downloads are large and a slow office line is the usual case.
TIMEOUT = 60

#: pip may build nothing here, but it does fetch ~100 MB.
PIP_TIMEOUT = 30 * 60


class ModelFile(NamedTuple):
    """One pinned file: where it lives, where it comes from, what it hashes to."""

    name: str
    size: int
    sha256: str
    url: str


def _onnx(name: str) -> str:
    """The ASR model's files all sit in the repo's ``onnx/`` folder."""
    return f"{MODEL_URL}/resolve/{REVISION}/onnx/{name}"


#: The TDT head's files: the encoder, the decoder+joint network, the features'
#: filterbank and window, the tokenizer and the settings.  ``ctc.onnx`` (117 MB)
#: is the faster, slightly less accurate head, and is deliberately left out.
MODEL_FILES: tuple[ModelFile, ...] = (
    ModelFile(
        "encoder.onnx",
        115283854,
        "8a0ea0e3d1b840b69cbc2feeabbf00e11a7c15ca9acc5928b88788cdaa7917e1",
        _onnx("encoder.onnx"),
    ),
    ModelFile(
        "decoder_joint.onnx",
        25941828,
        "e6639872668e2707c9af28f59abca759940e5b5d308972df3fa077d25456c9e2",
        _onnx("decoder_joint.onnx"),
    ),
    ModelFile(
        "frontend.npz",
        84342,
        "905b756e42cb3209653588a3f2a35e0f54e7382dfc37c81154526c905742020a",
        _onnx("frontend.npz"),
    ),
    ModelFile(
        "tokenizer.model",
        41929,
        "c822212df292d1f21ed12733a45e5c6dc646e9cb566026f88f47ec7827b6f3a6",
        _onnx("tokenizer.model"),
    ),
    ModelFile(
        "meta.json",
        441,
        "22a041ce7206149c640053c78f77f450bf4eea01fe0b26c244e3e8d884fa143c",
        _onnx("meta.json"),
    ),
)

#: What the button will fetch, for the page to say before it is pressed.
DOWNLOAD_MB = round(sum(item.size for item in MODEL_FILES) / 1_000_000)

# --- speaker diarization: an optional extra ------------------------------------
#
# Telling speakers apart is a second, separate install, and deliberately not
# part of :func:`ready`: a machine that never ticks the box must never be asked
# for it, and adding it to the ASR requirements would mark every finished setup
# as incomplete.  It is sherpa-onnx (Apache-2.0) running two small models:
# pyannote segmentation-3.0 (MIT) to find who-speaks-when, and 3D-Speaker's
# ERes2Net-base voiceprint model (Apache-2.0) to tell the voices apart.  Both are
# language-independent; they judge the sound of a voice, not its words.

DIARIZE_REQUIREMENTS = Path(__file__).parent.parent / "requirements-diarize.txt"

#: Import name → distribution name, for everything in ``requirements-diarize.txt``.
DIARIZE_PACKAGES: dict[str, str] = {"sherpa_onnx": "sherpa-onnx"}

DIARIZE_DIR = Path.home() / ".thairepair" / "diarize" / "pyannote3-eres2net-base"

_SEGMENTATION_REPO = "csukuangfj/sherpa-onnx-pyannote-segmentation-3-0"
_SEGMENTATION_REVISION = "9403a6902bb58e3d5ae8c7e77c3422de279db2e0"

#: Saved under plain names; the URL says where each came from.  The release tag
#: ``speaker-recongition-models`` is misspelled upstream, and that spelling is
#: the address.
DIARIZE_FILES: tuple[ModelFile, ...] = (
    ModelFile(
        "segmentation.onnx",
        5992913,
        "220ad67ca923bef2fa91f2390c786097bf305bceb5e261d4af67b38e938e1079",
        f"https://huggingface.co/{_SEGMENTATION_REPO}/resolve/"
        f"{_SEGMENTATION_REVISION}/model.onnx",
    ),
    ModelFile(
        "embedding.onnx",
        39593762,
        "f1ee61be04000b50392a63442e5dd9feaea7e81dddd494d3647cf1c3d88a1498",
        "https://github.com/k2-fsa/sherpa-onnx/releases/download/"
        "speaker-recongition-models/3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx",
    ),
)

DIARIZE_DOWNLOAD_MB = round(sum(item.size for item in DIARIZE_FILES) / 1_000_000)


class Status(NamedTuple):
    """What the tab is still missing.  Empty/true everywhere means ready."""

    missing_packages: list[str]
    model: bool
    ffmpeg: bool


def _missing(packages: dict[str, str]) -> list[str]:
    """The distributions among ``packages`` that cannot be imported."""
    # A package pip installed into this process since start-up is invisible to
    # the import system until its caches are dropped.
    importlib.invalidate_caches()
    return [
        dist for module, dist in packages.items() if importlib.util.find_spec(module) is None
    ]


def missing_packages() -> list[str]:
    """Distributions from ``requirements-asr.txt`` that cannot be imported."""
    return _missing(PACKAGES)


def _in_place(folder: Path, files: tuple[ModelFile, ...]) -> bool:
    """Whether every file is in ``folder`` at its published size.

    The size is the check here and the hash is checked at download time:
    hashing 140 MB on every visit to the tab would make the page sluggish to
    open, and a file that was written whole and then truncated changes size.
    """
    for item in files:
        path = folder / item.name
        if not path.is_file() or path.stat().st_size != item.size:
            return False
    return True


def model_installed() -> bool:
    """Whether the speech model is in place."""
    return _in_place(MODEL_DIR, MODEL_FILES)


def _runs(path: Path) -> bool:
    """Whether ``path`` is an ffmpeg this machine can execute.

    Like pandoc, existence is not the test.  A bundled binary built for the
    wrong architecture is present and useless.
    """
    try:
        result = subprocess.run(
            [str(path), "-version"], capture_output=True, timeout=30, check=False
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return result.returncode == 0 and result.stdout.startswith(b"ffmpeg")


def find_ffmpeg(refresh: bool = False) -> Path | None:
    """The ffmpeg to decode audio with, or ``None``."""
    if refresh:
        _cached_ffmpeg.cache_clear()
    return _cached_ffmpeg()


@lru_cache(maxsize=1)
def _cached_ffmpeg() -> Path | None:
    """The search itself.  Cached, because it spawns processes."""
    found = shutil.which("ffmpeg")
    if found and _runs(Path(found)):
        return Path(found)
    if importlib.util.find_spec("imageio_ffmpeg") is None:
        return None
    bundled = importlib.import_module("imageio_ffmpeg")
    try:
        # Untyped module; pin the answer at the boundary.
        executable: str = str(bundled.get_ffmpeg_exe())
    except (RuntimeError, OSError):
        return None
    return Path(executable) if _runs(Path(executable)) else None


def status(refresh: bool = False) -> Status:
    """Everything the tab needs to know to show either a drop zone or a button."""
    return Status(
        missing_packages=missing_packages(),
        model=model_installed(),
        ffmpeg=find_ffmpeg(refresh=refresh) is not None,
    )


def ready() -> bool:
    """Whether a recording can be transcribed right now."""
    current = status()
    return not current.missing_packages and current.model and current.ffmpeg


def diarize_missing_packages() -> list[str]:
    """Distributions from ``requirements-diarize.txt`` that cannot be imported."""
    return _missing(DIARIZE_PACKAGES)


def diarize_installed() -> bool:
    """Whether the two speaker models are in place."""
    return _in_place(DIARIZE_DIR, DIARIZE_FILES)


def diarize_ready() -> bool:
    """Whether a recording can be transcribed *with* speakers right now."""
    return ready() and not diarize_missing_packages() and diarize_installed()


def _pip_install(
    requirements: Path, packages: dict[str, str], report: Callable[[str], None]
) -> None:
    """Install ``requirements`` into the interpreter running this code."""
    if importlib.util.find_spec("pip") is None:
        # A venv made by uv, or by ``python -m venv --without-pip``, has no pip.
        # ensurepip ships with CPython and needs no network.
        report("กำลังเตรียม pip (bootstrapping pip)…")
        subprocess.run(
            [sys.executable, "-m", "ensurepip", "--upgrade"],
            capture_output=True,
            timeout=PIP_TIMEOUT,
            check=False,
        )

    report("กำลังติดตั้งแพ็กเกจ (installing packages)…")
    try:
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "--disable-pip-version-check",
                "--quiet",
                "-r",
                str(requirements),
            ],
            capture_output=True,
            timeout=PIP_TIMEOUT,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise ValueError("ติดตั้งแพ็กเกจนานเกินไป (pip timed out)") from exc

    if result.returncode != 0:
        detail = result.stderr.decode("utf-8", "replace").strip().splitlines()[-5:]
        raise ValueError(
            "ติดตั้งแพ็กเกจไม่สำเร็จ (pip install failed): " + " / ".join(detail)
        )
    still = _missing(packages)
    if still:
        raise ValueError(
            f"ติดตั้งแล้วแต่ยังโหลดไม่ได้ (installed but not importable): {', '.join(still)}"
        )


def _download(item: ModelFile, folder: Path, report: Callable[[str], None]) -> None:
    """Fetch one model file, verify it, and move it into place.

    It is written beside its final name and renamed only once the hash
    matches, so an interrupted download never leaves a file that
    :func:`model_installed` would accept.
    """
    target = folder / item.name
    partial = target.with_name(target.name + ".part")
    digest = hashlib.sha256()
    read = 0
    shown = -1

    try:
        with urllib.request.urlopen(item.url, timeout=TIMEOUT) as response:
            with partial.open("wb") as handle:
                while chunk := response.read(1024 * 1024):
                    read += len(chunk)
                    if read > item.size:
                        raise ValueError(
                            f"ไฟล์ {item.name} ใหญ่ผิดปกติ (larger than published)"
                        )
                    digest.update(chunk)
                    handle.write(chunk)
                    percent = read * 100 // item.size
                    if percent // 10 != shown:
                        shown = percent // 10
                        report(f"{item.name} {percent}%")
    except (urllib.error.URLError, OSError) as exc:
        partial.unlink(missing_ok=True)
        raise ValueError(
            "ดาวน์โหลดโมเดลไม่สำเร็จ ตรวจสอบการเชื่อมต่ออินเทอร์เน็ต "
            f"(could not download {item.name}): {exc}"
        ) from exc
    except ValueError:
        partial.unlink(missing_ok=True)
        raise

    if read != item.size or digest.hexdigest() != item.sha256:
        partial.unlink(missing_ok=True)
        raise ValueError(
            f"ไฟล์ {item.name} ที่ดาวน์โหลดมาไม่ตรงกับต้นฉบับ (checksum mismatch)"
        )
    os.replace(partial, target)


def _fetch(folder: Path, files: tuple[ModelFile, ...], report: Callable[[str], None]) -> None:
    """Download whichever of ``files`` are not already in ``folder``.

    Files already in place at the right size are kept, so pressing the button
    again after a dropped connection resumes rather than starting over.
    """
    folder.mkdir(parents=True, exist_ok=True)
    for item in files:
        path = folder / item.name
        if path.is_file() and path.stat().st_size == item.size:
            continue
        report(f"กำลังดาวน์โหลด {item.name} (downloading)…")
        _download(item, folder, report)


def install(progress: Callable[[str], None] | None = None) -> Path:
    """Install whatever is missing, packages first, and return the model folder."""
    report = progress if progress is not None else (lambda message: None)

    if missing_packages():
        _pip_install(REQUIREMENTS, PACKAGES, report)
    _fetch(MODEL_DIR, MODEL_FILES, report)

    if pandoc.find(refresh=True) is None and pandoc.asset_suffix() is not None:
        # Best effort: a failure here costs the .docx, not the transcript, so
        # it is reported and the setup still counts as done.
        try:
            pandoc.install(progress=report)
        except ValueError as exc:
            report(f"ติดตั้ง pandoc ไม่สำเร็จ จะได้เฉพาะ .md (pandoc failed, .md only): {exc}")

    if find_ffmpeg(refresh=True) is None:
        raise ValueError(
            "ไม่พบ ffmpeg ที่ใช้งานได้บนเครื่องนี้ (no working ffmpeg) — "
            "ติดตั้ง ffmpeg จาก https://ffmpeg.org/download.html"
        )
    report(f"ติดตั้ง {MODEL_NAME} เรียบร้อย (installed)")
    return MODEL_DIR


def install_diarization(progress: Callable[[str], None] | None = None) -> Path:
    """Install the speaker-diarization extra and return its model folder.

    The speech recognition itself is a precondition, not part of this: the
    extra labels a transcript, so without one there is nothing to label.
    """
    report = progress if progress is not None else (lambda message: None)
    if not ready():
        raise ValueError(
            "ต้องติดตั้งระบบถอดเสียงก่อน (install speech recognition first)"
        )
    if diarize_missing_packages():
        _pip_install(DIARIZE_REQUIREMENTS, DIARIZE_PACKAGES, report)
    _fetch(DIARIZE_DIR, DIARIZE_FILES, report)
    report("ติดตั้งส่วนแยกผู้พูดเรียบร้อย (speaker diarization installed)")
    return DIARIZE_DIR
