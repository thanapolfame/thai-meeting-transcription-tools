"""Turn recognised speech into a meeting transcript in Markdown.

Pure text, no NumPy: the CLI, the GUI and the tests all render through here,
which is what keeps the ``.md`` they produce byte-for-byte the same.  The
``.docx`` is this Markdown sent through pandoc (:mod:`thairepair.convert`), so
both outputs say the same thing.

The model writes Thai with no punctuation and no spaces between words, and it
does not tell speakers apart.  The one real structure in its output is the
pauses the recording was cut at, so those become the paragraphs.  Each one
carries the time it starts at, which is exact (it is a sample offset), and that
is what lets a reader jump to the place in the recording to check a passage.
"""

import re
from collections.abc import Sequence
from datetime import datetime
from typing import NamedTuple


class Segment(NamedTuple):
    """One paragraph of speech, with its offsets in seconds.

    ``speaker`` is the 1-based speaker number when the recording was
    diarized, and ``None`` when it was not.
    """

    start: float
    end: float
    text: str
    speaker: int | None = None


#: Characters Markdown would read as syntax.  The tokenizer produces Thai,
#: Latin letters and digits only, so this matters mostly for the file name.
_MARKDOWN_SPECIAL = re.compile(r"([\\`*_\[\]<>#|~])")


def escape(text: str) -> str:
    """Make ``text`` render literally in Markdown."""
    return _MARKDOWN_SPECIAL.sub(r"\\\1", text)


def clock(seconds: float) -> str:
    """``3725.4`` → ``"01:02:05"``.  Hours are always shown: meetings run long."""
    whole = int(seconds)
    return f"{whole // 3600:02d}:{whole % 3600 // 60:02d}:{whole % 60:02d}"


def render_markdown(
    segments: Sequence[Segment],
    *,
    source: str,
    duration: float,
    model: str,
    when: datetime,
) -> str:
    """The whole transcript: a title, a details table, a caveat, the text."""
    stem = source.rpartition(".")[0] or source
    speakers = sorted({s.speaker for s in segments if s.speaker is not None})
    details: list[str] = []
    if speakers:
        details.append(f"| ผู้พูด | {len(speakers)} คน (แยกอัตโนมัติ) |")
        caveat = (
            "> ถอดความและแยกผู้พูดอัตโนมัติด้วยคอมพิวเตอร์ในเครื่อง ไม่มีเครื่องหมายวรรคตอน "
            "ผู้พูดระบุเป็นหมายเลขตามลักษณะเสียง ไม่ใช่ชื่อจริง "
            "และอาจสลับผิดช่วงที่เปลี่ยนคนพูดหรือพูดพร้อมกัน ควรตรวจทานก่อนนำไปใช้ · "
            "machine transcript; speakers are numbered by voice, not named, and may "
            "be wrong where people overlap; review before use."
        )
    else:
        caveat = (
            "> ถอดความอัตโนมัติด้วยคอมพิวเตอร์ในเครื่อง ไม่มีเครื่องหมายวรรคตอน "
            "และไม่แยกผู้พูด ควรตรวจทานก่อนนำไปใช้ · "
            "machine transcript, no punctuation or speaker labels; review before use."
        )
    lines: list[str] = [
        f"# บันทึกการประชุม · {escape(stem)}",
        "",
        "| | |",
        "| --- | --- |",
        f"| ไฟล์เสียง | {escape(source)} |",
        f"| ความยาว | {clock(duration)} |",
        f"| ถอดความเมื่อ | {when:%Y-%m-%d %H:%M} |",
        *details,
        f"| โมเดล | {escape(model)} |",
        "",
        caveat,
        "",
        "## บทถอดความ",
        "",
    ]
    if not segments:
        lines += ["*ไม่พบเสียงพูดในไฟล์นี้ · no speech was recognised.*", ""]
    for segment in segments:
        who = "" if segment.speaker is None else f" ผู้พูด {segment.speaker}:"
        lines += [f"**[{clock(segment.start)}]{who}** {escape(segment.text)}", ""]
    return "\n".join(lines)
