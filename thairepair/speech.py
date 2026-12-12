"""Thai speech to text, offline and on the CPU, with Paxa PoopeyASR-50M.

This is the engine behind the meeting tab and ``transcribe.py``.  It imports
NumPy at the top, so nothing reaches it until :func:`thairepair.asr.ready` has
said the packages and the model are in place.  The repair path never imports it.

The recogniser is the authors' own ``paxa-poopeyasr`` package (Apache 2.0),
pinned to one version in ``requirements-asr.txt`` and installed from PyPI like
any other dependency; nothing is ever imported from the downloaded model
folder, which is data.  The package and PyTorch are loaded with
:func:`importlib.import_module`: the package ships without type information,
and keeping PyTorch out of the type gate's import graph keeps the gate fast.
Everything they return is pinned into an annotated local.

The paragraphs follow the speakers, not the recogniser.  The package reads a
long recording in pieces of at most 30 s (the longest clip the model was
trained on) and returns every syllable with its time.  From those times a new
paragraph starts wherever the room falls quiet for :data:`PARAGRAPH_PAUSE_S`,
and is stamped with the moment its first word is spoken.  The grouping is the
package's own subtitle cutter (``poopeyasr.subtitles.cues``) with a paragraph's
limits in place of a subtitle's: it breaks only between words, splits a
stretch longer than :data:`MAX_PARAGRAPH_S` at its longest pause, and folds a
fragment too short to read into its neighbour.
"""

import importlib
import os
import subprocess
import sys
import tempfile
import time
import warnings
from collections.abc import Sequence
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from typing import IO, Any, NamedTuple

import numpy as np
import numpy.typing as npt

from . import asr
from .transcript import Segment, render_markdown, restore_spelling

#: Mono float32 samples at :data:`SAMPLE_RATE`.
type Audio = npt.NDArray[np.float32]

SAMPLE_RATE = 16000

#: A silence this long between two words starts a new paragraph.  Longer than
#: the breath between clauses, short enough to catch a change of speaker or of
#: topic.
PARAGRAPH_PAUSE_S = 1.0

#: A paragraph runs no longer than this; a monologue with no such pause is
#: split at its longest one.  Long enough for a thought, short enough to check
#: against the recording.
MAX_PARAGRAPH_S = 30.0

#: How the transcript names the model: the credit its licence asks for, and the
#: weights' hash, so a transcript can be traced back to exactly what produced it.
MODEL_LABEL = (
    f"{asr.ATTRIBUTION}, {asr.MODEL_URL} (int8 {asr.MODEL_FILES[0].sha256[:12]})"
)

#: Long enough to decode a day-long recording; a wedged ffmpeg still gives up.
DECODE_TIMEOUT = 15 * 60


#: A paragraph needs at least this many letters to count as speech.  On a
#: silent or hissing stretch the model writes a stray mark or two ("ะ", "อ่"),
#: and a paragraph of that is worse than none.  Tone marks and above/below
#: vowels do not count (they are not ``isalpha``), so "ค่ะ" still does.
MIN_LETTERS = 2


def is_speech(text: str) -> bool:
    """Whether a piece's text holds words rather than the model's noise."""
    return sum(ch.isalpha() for ch in text) >= MIN_LETTERS


def _open_utf8(file: str, mode: str = "r") -> IO[Any]:
    """``open`` with UTF-8 as the default for text, for ``poopeyasr.infer``.

    ``Model.load`` reads ``config.json``, which holds the model's Thai
    character table, with a bare ``open(path)``: the locale's encoding.  On
    Windows that is cp1252 or cp874, where the read fails on the third byte of
    "ก" ("'charmap' codec can't decode byte 0x81").  Under a Latin-1 locale it
    succeeds and quietly garbles every Thai character instead.
    """
    if "b" in mode:
        return open(file, mode)
    return open(file, mode, encoding="utf-8")


class Recognizer:
    """Paxa PoopeyASR-50M on PyTorch, on the CPU, with the int8 weights."""

    def __init__(self, folder: Path, threads: int) -> None:
        torch = importlib.import_module("torch")
        poopeyasr = importlib.import_module("poopeyasr")
        # A module global shadows the builtin, so this reaches only the
        # package's own ``open`` calls, and its one call is that config read.
        # Re-check ``poopeyasr/infer.py`` when bumping the pinned version.
        infer: Any = importlib.import_module("poopeyasr.infer")
        infer.open = _open_utf8
        torch.set_num_threads(threads)
        # A folder, not the repository's name: given one, ``load`` reads it
        # and never reaches for Hugging Face (and its gate).  CPU explicitly,
        # so a machine with a GPU build of PyTorch behaves like every other.
        self.model: Any = poopeyasr.load(str(folder), weights="int8", device="cpu")
        self.subtitles: Any = importlib.import_module("poopeyasr.subtitles")

    def usable(self, terms: Sequence[str]) -> tuple[list[str], list[str]]:
        """Split boost terms into those the model can write and those it cannot.

        A term with a character outside the model's alphabet (a digit, a
        letter of a third script) can never appear in its output.  The package
        leaves such a term out with only a Python warning, which a person at
        the page would never see, so each is tried here and the verdict kept.
        ``poopeyasr.boost.Boost`` and ``Model.chars`` are internals, which is
        acceptable only because ``requirements-asr.txt`` pins the version.
        """
        boost = importlib.import_module("poopeyasr.boost")
        chars: list[str] = list(self.model.model.chars)
        kept: list[str] = []
        dropped: list[str] = []
        for term in terms:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                boost.Boost([term], chars)
            (dropped if caught else kept).append(term)
        return kept, dropped

    def paragraphs(self, audio: Audio, boost: Sequence[str] = ()) -> list[Segment]:
        """A whole recording → its paragraphs, each timed from its first word.

        ``boost`` must already have been through :meth:`usable`.  A paragraph
        of nothing but the model's noise on silence is dropped.
        """
        result: dict[str, Any] = self.model.transcribe(audio, boost=list(boost) or None)
        # No limit on characters: a paragraph is bounded by time and pauses only.
        spans: list[Any] = self.subtitles.cues(
            result,
            max_chars=sys.maxsize,
            max_s=MAX_PARAGRAPH_S,
            pause_s=PARAGRAPH_PAUSE_S,
        )
        segments: list[Segment] = []
        for begin, finish, words in spans:
            text: str = str(words).strip()
            if is_speech(text):
                segments.append(Segment(float(begin), float(finish), text))
        return segments


@lru_cache(maxsize=1)
def recognizer() -> Recognizer:
    """The one loaded model, shared by every request, like the lexicon is.

    Loading PyTorch takes a few seconds, so it happens once per process.
    """
    if not asr.model_installed():
        raise ValueError(
            "ยังไม่ได้ติดตั้งโมเดลถอดเสียง — กดปุ่มติดตั้งในหน้าเว็บ หรือสั่ง "
            "transcribe.py --install (the speech model is not installed)"
        )
    return Recognizer(asr.MODEL_DIR, threads=min(8, os.cpu_count() or 1))


def _ffmpeg(
    executable: Path, source: str, stdin: bytes | None
) -> subprocess.CompletedProcess[bytes]:
    """Decode ``source`` (``pipe:0`` or a path) to raw 16 kHz mono float32."""
    # With a file as the source, stdin must be closed to ffmpeg, or it reads
    # keystrokes from it; with a pipe, stdin *is* the source.
    interactive = [] if stdin is not None else ["-nostdin"]
    return subprocess.run(
        [
            str(executable),
            *interactive,
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            source,
            "-vn",  # a video of the meeting: take the sound, ignore the picture
            "-f",
            "f32le",
            "-ac",
            "1",
            "-ar",
            str(SAMPLE_RATE),
            "pipe:1",
        ],
        input=stdin,
        capture_output=True,
        timeout=DECODE_TIMEOUT,
        check=False,
    )


def decode_audio(raw: bytes) -> Audio:
    """Any recording ffmpeg can read → mono float32 samples at 16 kHz.

    The bytes are piped in, as the converter does with pandoc.  The exception
    is an ``.m4a``/``.mp4`` written with its index at the end, which is what a
    phone recorder usually produces: ffmpeg must seek to read one, and a pipe
    cannot seek.  Only then is the recording written to a temporary file, which
    is deleted as soon as ffmpeg has read it.
    """
    executable = asr.find_ffmpeg()
    if executable is None:
        raise ValueError("ไม่พบ ffmpeg สำหรับอ่านไฟล์เสียง (ffmpeg is not available)")

    try:
        result = _ffmpeg(executable, "pipe:0", raw)
        # Not just the exit status: fed a trailing-index .m4a through a pipe,
        # ffmpeg reports "partial file" and still exits 0, possibly having
        # decoded some of it.  At ``-loglevel error`` any stderr at all means
        # the pipe was not enough, and a truncated meeting is worse than a
        # temporary file.
        if result.returncode != 0 or not result.stdout or result.stderr.strip():
            with tempfile.TemporaryDirectory(prefix="thairepair-") as folder:
                path = Path(folder) / "recording"
                path.write_bytes(raw)
                result = _ffmpeg(executable, str(path), None)
    except subprocess.TimeoutExpired as exc:
        raise ValueError("อ่านไฟล์เสียงนานเกินไป (decoding timed out)") from exc

    if result.returncode != 0:
        detail = result.stderr.decode("utf-8", "replace").strip().splitlines()[-1:]
        raise ValueError(
            "อ่านไฟล์เสียงไม่ได้ (ffmpeg could not decode this file): " + " ".join(detail)
        )
    samples: Audio = np.frombuffer(result.stdout, dtype="<f4").astype(np.float32)
    if samples.size == 0:
        raise ValueError("ไฟล์นี้ไม่มีเสียง (no audio in this file)")
    return samples


def transcribe(audio: Audio, boost: Sequence[str] = ()) -> list[Segment]:
    """Recognise a whole recording, one paragraph per stretch between pauses.

    ``boost`` must already have been through :meth:`Recognizer.usable`.
    """
    return [
        segment._replace(text=restore_spelling(segment.text, boost))
        for segment in recognizer().paragraphs(audio, boost)
    ]


class Minutes(NamedTuple):
    """A transcribed recording, ready to save."""

    markdown: str
    duration: float
    segments: int
    elapsed: float
    #: The boost terms used, and those left out because the model cannot write
    #: them; the caller tells the user about the second list.
    boosted: list[str]
    ignored: list[str]


def transcribe_recording(
    raw: bytes,
    source: str,
    when: datetime | None = None,
    boost: Sequence[str] = (),
) -> Minutes:
    """The whole pipeline, bytes in, Markdown out.

    Both the GUI and ``transcribe.py`` come through here, so they produce the
    same ``.md`` from the same recording.  ``boost`` is names and terms to
    favour, as :func:`thairepair.transcript.boost_terms` parses them.
    """
    began = time.perf_counter()
    boosted, ignored = recognizer().usable(boost)
    audio = decode_audio(raw)
    segments = transcribe(audio, boosted)
    duration = len(audio) / SAMPLE_RATE
    markdown = render_markdown(
        segments,
        source=source,
        duration=duration,
        model=MODEL_LABEL,
        when=when if when is not None else datetime.now(),
        boost=boosted,
    )
    return Minutes(
        markdown, duration, len(segments), time.perf_counter() - began, boosted, ignored
    )
