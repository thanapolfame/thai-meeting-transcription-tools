"""Set up offline Thai document OCR: the packages and the model.

The document tab needs two things that a fresh checkout does not have, and this
module finds or fetches each of them.  It is stdlib only, on purpose, exactly as
:mod:`thairepair.asr` is: the GUI asks it what is missing on every visit to the
tab.  The engine that needs NumPy and OpenCV lives in
:mod:`thairepair.ocr_engine` and is imported only once :func:`ready` says it
can be.

- **The packages** in ``requirements-ocr.txt``: NumPy, ONNX Runtime, OpenCV
  and pypdfium2, installed by :func:`install` into the interpreter serving the
  page.
- **The model**: OpenThai2.2 OCR Text, the ONNX line detector and recognisers
  its authors publish (Apache-2.0, about 7 MB).  Pinned to one revision and
  checked file by file against sha256, like the speech model.  The files land
  in ``~/.thairepair/ocr``.
- **pandoc**, optionally, for the ``.docx``, on the same terms as the meeting
  tab: best effort, outside :func:`ready`.

Why this model rather than its sibling OpenThai2.2 OCR Markdown, which reads
tables as tables: that one is a 2.5 GB vision-language model that needs either
PyTorch running code downloaded from its repository or a llama.cpp fork built
from source, and a minute a page on a CPU.  This one reads a page in about half
a second on the CPU and its runtime is small enough to port and type-check.
Tables are rebuilt from where the lines sit (:mod:`thairepair.document`).

**The download is never automatic.**  :func:`install` is reached only from the
tab's button or ``ocr.py --install``.
"""

from collections.abc import Callable
from pathlib import Path
from typing import NamedTuple

from . import fetch, pandoc
from .fetch import ModelFile as ModelFile  # re-exported: callers name it ocr.ModelFile

#: The model, pinned.  Version 2.2.1 of the line OCR.
REPO = "iapp/OpenThai2.2-OCR-Text-20261127"
REVISION = "81237a7e44cee9588ca31bea0f0abdf0653adcb1"
MODEL_NAME = "OpenThai2.2 OCR Text"
MODEL_URL = f"https://huggingface.co/{REPO}"
LICENSE_URL = "https://www.apache.org/licenses/LICENSE-2.0"

#: The revision is in the name, so bumping it fetches a fresh copy beside the
#: old one rather than mixing files from two releases.
MODEL_DIR = (
    Path.home() / ".thairepair" / "ocr" / f"{REPO.rpartition('/')[2]}-{REVISION[:12]}"
)

REQUIREMENTS = Path(__file__).parent.parent / "requirements-ocr.txt"

#: Import name → distribution name, for everything in ``requirements-ocr.txt``.
PACKAGES: dict[str, str] = {
    "numpy": "numpy",
    "onnxruntime": "onnxruntime",
    "cv2": "opencv-python-headless",
    "pypdfium2": "pypdfium2",
}

#: The text-line detector (PP-OCRv6 tiny), the recogniser, the second
#: recogniser for loopless fonts, and the recognisers' character list.  The
#: ๙ classifier (``judge9.onnx``) and the photo flattener are left out: the
#: port does not run them.
MODEL_FILES: tuple[ModelFile, ...] = (
    ModelFile(
        "det.onnx",
        1780590,
        "193bab7a04fca699a6c82e6abb5b81bdb28177f0abd4062552b04908dafb19f8",
    ),
    ModelFile(
        "rec.onnx",
        2392837,
        "82ec89533346faadcb30df96703dad2dd7521de65709e60d83fd9745b8968124",
    ),
    ModelFile(
        "rec2.onnx",
        2392837,
        "6ec0f96f5ade665fc7eb33a9800ed055bc220870cbf963cf97c4750e64cd27ce",
    ),
    ModelFile(
        "rec_dict.txt",
        1783,
        "259ef2636cec0eeae225ae9fd9a63fa9305285650c22d7ec34fe8a82b24c2f1a",
    ),
)

#: What the button will fetch, for the page to say before it is pressed.
DOWNLOAD_MB = max(1, round(sum(item.size for item in MODEL_FILES) / 1_000_000))


class Status(NamedTuple):
    """What the tab is still missing.  Empty/true everywhere means ready."""

    missing_packages: list[str]
    model: bool


def missing_packages() -> list[str]:
    """Distributions from ``requirements-ocr.txt`` that cannot be imported."""
    return fetch.missing(PACKAGES)


def model_installed() -> bool:
    """Whether every model file is in place at its published size."""
    return fetch.installed(MODEL_DIR, MODEL_FILES)


def status() -> Status:
    """Everything the tab needs to know to show either a drop zone or a button."""
    return Status(missing_packages=missing_packages(), model=model_installed())


def ready() -> bool:
    """Whether a document can be read right now."""
    current = status()
    return not current.missing_packages and current.model


def _download(item: ModelFile, report: Callable[[str], None]) -> None:
    """Fetch one model file into :data:`MODEL_DIR`, verified (see :mod:`.fetch`)."""
    fetch.download(f"{MODEL_URL}/resolve/{REVISION}/{item.name}", MODEL_DIR, item, report)


def install(progress: Callable[[str], None] | None = None) -> Path:
    """Install whatever is missing, packages first, and return the model folder.

    Files already in place at the right size are kept, so pressing the button
    again after a dropped connection resumes rather than starting over.
    """
    report = progress if progress is not None else (lambda message: None)

    if missing_packages():
        fetch.pip_install(REQUIREMENTS, PACKAGES, "~80 MB", report)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    for item in MODEL_FILES:
        path = MODEL_DIR / item.name
        if path.is_file() and path.stat().st_size == item.size:
            continue
        report(f"กำลังดาวน์โหลด {item.name} (downloading)…")
        _download(item, report)

    if pandoc.find(refresh=True) is None and pandoc.asset_suffix() is not None:
        # Best effort: a failure here costs the .docx, not the text.
        try:
            pandoc.install(progress=report)
        except ValueError as exc:
            report(f"ติดตั้ง pandoc ไม่สำเร็จ จะได้เฉพาะ .md (pandoc failed, .md only): {exc}")

    report(f"ติดตั้ง {MODEL_NAME} เรียบร้อย (installed)")
    return MODEL_DIR
