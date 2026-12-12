"""Set up offline Thai speech recognition: the packages, the model, and ffmpeg.

The meeting-transcription tab needs three things that a fresh checkout does not
have, and this module finds or fetches each of them.  It is stdlib only, on
purpose: the GUI asks it what is missing on every visit to the tab, and that
question has to be answerable in a venv that has none of the answers yet.  The
engine that needs NumPy lives in :mod:`thairepair.speech` and is imported only
once :func:`ready` says it can be.

- **The packages** in ``requirements-asr.txt``: NumPy, PyTorch (CPU build),
  the ``paxa-poopeyasr`` recogniser and a bundled ffmpeg.  ``start-gui`` installs
  ``requirements.txt`` only when it first builds ``.venv``, so a machine set up
  before this tab existed can never pick them up that way; :func:`install` runs
  pip in the interpreter that is serving the page instead.
- **The model**: Paxa PoopeyASR-50M's int8 weights, from Paxa Labs' own
  download folder rather than Hugging Face, where the repository is gated
  behind a sign-up and a token.  Every file is checked against its sha256, so
  what runs is what was tested and an upstream change cannot alter it.  The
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
60 MB of model and several hundred MB of packages (PyTorch, mostly), and that
is the user's decision.  Once it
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

#: The model.  Paxa PoopeyASR-50M: 50.5 million parameters, Thai and English,
#: run on the CPU through the authors' own ``paxa-poopeyasr`` package.
MODEL_NAME = "Paxa PoopeyASR-50M"
#: The model card.  CC BY-SA 4.0 asks that users credit "Paxa PoopeyASR by Paxa
#: Labs" with a link to it, so the tab, the README and every transcript do.
MODEL_URL = "https://huggingface.co/paxalabs/paxa-poopeyasr-50m"
LICENSE_URL = "https://creativecommons.org/licenses/by-sa/4.0/"
ATTRIBUTION = "Paxa PoopeyASR by Paxa Labs"

#: Paxa's download folder, the one their browser package reads.  It needs no
#: sign-up, unlike the gated Hugging Face repository.  A new release of the
#: weights goes into a new folder, and the hashes below pin this one regardless.
WEIGHTS_URL = "https://weights.paxalabs.com/paxa-poopeyasr-50m/"

#: Cloudflare in front of :data:`WEIGHTS_URL` refuses urllib's default
#: ``Python-urllib/3.x`` with a 403.  A plain client name is enough.
USER_AGENT = "thairepair"

REQUIREMENTS = Path(__file__).parent.parent / "requirements-asr.txt"

#: Import name → distribution name, for everything in ``requirements-asr.txt``.
PACKAGES: dict[str, str] = {
    "numpy": "numpy",
    "torch": "torch",
    "poopeyasr": "paxa-poopeyasr",
    "imageio_ffmpeg": "imageio-ffmpeg",
}

#: Generous: the downloads are large and a slow office line is the usual case.
TIMEOUT = 60

#: pip may build nothing here, but it fetches a few hundred MB (PyTorch, mostly).
PIP_TIMEOUT = 30 * 60


class ModelFile(NamedTuple):
    """One file of the pinned weights, with what it must hash to."""

    name: str
    size: int
    sha256: str


#: The int8 weights and the network's settings (which also hold the alphabet).
#: The weights' hash is the one Paxa's own browser package checks; the
#: settings carry none upstream, so that hash is our own.  The int8 file reads
#: as accurately as the 202 MB float32 one (18.07 against 18.10% CER on the
#: authors' sample of the benchmark).
MODEL_FILES: tuple[ModelFile, ...] = (
    ModelFile(
        "model.int8.safetensors",
        56904080,
        "7eab7579fcf01491119c088eccef7d009095bb6ff877d77f99d11ffaafef001a",
    ),
    ModelFile(
        "config.json",
        1109,
        "78358f5c3641330c906baa889367943c5d7d145d3c88a234f4112a7b24c4ca4b",
    ),
)

#: Where the model is kept.  The weights' hash is in the name, so new weights
#: land in a fresh folder beside the old one rather than mixing two releases.
MODEL_DIR = (
    Path.home() / ".thairepair" / "asr" / f"paxa-poopeyasr-50m-{MODEL_FILES[0].sha256[:12]}"
)

#: What the button will fetch, for the page to say before it is pressed.
DOWNLOAD_MB = round(sum(item.size for item in MODEL_FILES) / 1_000_000)


class Status(NamedTuple):
    """What the tab is still missing.  Empty/true everywhere means ready."""

    missing_packages: list[str]
    model: bool
    ffmpeg: bool


def missing_packages() -> list[str]:
    """Distributions from ``requirements-asr.txt`` that cannot be imported."""
    # A package pip installed into this process since start-up is invisible to
    # the import system until its caches are dropped.
    importlib.invalidate_caches()
    return [
        dist for module, dist in PACKAGES.items() if importlib.util.find_spec(module) is None
    ]


def model_installed() -> bool:
    """Whether every model file is in place at its published size.

    The size is the check here and the hash is checked at download time:
    hashing 60 MB on every visit to the tab would make the page sluggish to
    open, and a file that was written whole and then truncated changes size.
    """
    for item in MODEL_FILES:
        path = MODEL_DIR / item.name
        if not path.is_file() or path.stat().st_size != item.size:
            return False
    return True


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


def _pip_install(report: Callable[[str], None]) -> None:
    """Install ``requirements-asr.txt`` into the interpreter running this code."""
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

    report("กำลังติดตั้งแพ็กเกจ อาจใช้เวลาหลายนาที (installing packages, several hundred MB)…")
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
                str(REQUIREMENTS),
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
    still = missing_packages()
    if still:
        raise ValueError(
            f"ติดตั้งแล้วแต่ยังโหลดไม่ได้ (installed but not importable): {', '.join(still)}"
        )


def _download(item: ModelFile, report: Callable[[str], None]) -> None:
    """Fetch one model file, verify it, and move it into place.

    It is written beside its final name and renamed only once the hash
    matches, so an interrupted download never leaves a file that
    :func:`model_installed` would accept.
    """
    request = urllib.request.Request(
        WEIGHTS_URL + item.name, headers={"User-Agent": USER_AGENT}
    )
    target = MODEL_DIR / item.name
    partial = target.with_name(target.name + ".part")
    digest = hashlib.sha256()
    read = 0
    shown = -1

    try:
        with urllib.request.urlopen(request, timeout=TIMEOUT) as response:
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


def install(progress: Callable[[str], None] | None = None) -> Path:
    """Install whatever is missing, packages first, and return the model folder.

    Files already in place at the right size are kept, so pressing the button
    again after a dropped connection resumes rather than starting over.
    """
    report = progress if progress is not None else (lambda message: None)

    if missing_packages():
        _pip_install(report)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    for item in MODEL_FILES:
        path = MODEL_DIR / item.name
        if path.is_file() and path.stat().st_size == item.size:
            continue
        report(f"กำลังดาวน์โหลด {item.name} (downloading)…")
        _download(item, report)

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
