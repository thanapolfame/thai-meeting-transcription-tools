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
import unicodedata
from collections.abc import Sequence
from datetime import datetime
from typing import NamedTuple


class Segment(NamedTuple):
    """One stretch of speech between two pauses, with its offsets in seconds."""

    start: float
    end: float
    text: str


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


#: Word boost: how many names and terms one recording may carry, and how long
#: each may be.  Generous for a meeting's glossary; the limits exist because the
#: page sends the list in the query string, where Thai costs 9 bytes a letter.
MAX_BOOST_TERMS = 100
MAX_BOOST_LENGTH = 40


def boost_terms(raw: str) -> list[str]:
    """A user's list of names and terms → the terms, in order, each once.

    One term per line or separated by commas, which is how people paste a
    glossary or an attendee list.  Blank entries are dropped; a duplicate that
    differs only in case keeps its first spelling.
    """
    terms: list[str] = []
    seen: set[str] = set()
    for entry in re.split(r"[\n,]", raw):
        term = " ".join(entry.split())
        if term and term.casefold() not in seen:
            seen.add(term.casefold())
            terms.append(term)
    if len(terms) > MAX_BOOST_TERMS:
        raise ValueError(
            f"คำเฉพาะมากเกินไป (at most {MAX_BOOST_TERMS} boost terms, got {len(terms)})"
        )
    long = [term for term in terms if len(term) > MAX_BOOST_LENGTH]
    if long:
        raise ValueError(
            f"คำเฉพาะยาวเกินไป (boost terms are at most {MAX_BOOST_LENGTH} characters): {long[0]}"
        )
    return terms


def spoken_form(term: str) -> str:
    """How the model would write ``term``: lower case, punctuation as a space.

    The model writes English in lower case and no punctuation, so "Wi-Fi" can
    only ever come out as "wi fi".  The same rule as the recogniser's own boost
    (``poopeyasr.boost.Boost``), which matches terms in this form.
    """
    spaced = "".join(
        " " if unicodedata.category(ch)[0] in "PSZ" and ch != "'" else ch
        for ch in term.lower()
    )
    return " ".join(spaced.split())


def restore_spelling(text: str, terms: Sequence[str]) -> str:
    """Write each boost term back the way the user spelled it.

    The model can only write "tiktok"; the user asked for "TikTok".  Only whole
    Latin words are touched ("tiktoker" is left alone), and a Thai term is its
    own spoken form, so Thai text is never changed.
    """
    for term in terms:
        heard = spoken_form(term)
        if not heard or heard == term:
            continue
        pattern = rf"(?<![a-z']){re.escape(heard)}(?![a-z'])"
        text = re.sub(pattern, lambda _: term, text)
    return text


def render_markdown(
    segments: Sequence[Segment],
    *,
    source: str,
    duration: float,
    model: str,
    when: datetime,
    boost: Sequence[str] = (),
) -> str:
    """The whole transcript: a title, a details table, a caveat, the text."""
    stem = source.rpartition(".")[0] or source
    lines: list[str] = [
        f"# บันทึกการประชุม · {escape(stem)}",
        "",
        "| | |",
        "| --- | --- |",
        f"| ไฟล์เสียง | {escape(source)} |",
        f"| ความยาว | {clock(duration)} |",
        f"| ถอดความเมื่อ | {when:%Y-%m-%d %H:%M} |",
        f"| โมเดล | {escape(model)} |",
    ]
    if boost:
        lines.append(f"| คำเฉพาะที่เน้น | {escape(', '.join(boost))} |")
    lines += [
        "",
        "> ถอดความอัตโนมัติด้วยคอมพิวเตอร์ในเครื่อง ไม่มีเครื่องหมายวรรคตอน "
        "และไม่แยกผู้พูด ควรตรวจทานก่อนนำไปใช้ · "
        "machine transcript, no punctuation or speaker labels; review before use.",
        "",
        "## บทถอดความ",
        "",
    ]
    if not segments:
        lines += ["*ไม่พบเสียงพูดในไฟล์นี้ · no speech was recognised.*", ""]
    for segment in segments:
        lines += [f"**[{clock(segment.start)}]** {escape(segment.text)}", ""]
    return "\n".join(lines)
