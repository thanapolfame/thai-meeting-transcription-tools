"""Thai readings for Arabic digits.

The corruption this package repairs is an inverse-text-normalization (ITN) step
that rewrote Thai number words as digits without checking word boundaries, so
number words buried inside ordinary words got eaten too::

    เสี่ยง  ->  เ4ยง        (สี่ = 4)
    อุตสาหกรรม -> อุตสา6รรม  (หก = 6)

To undo it we need every way a digit run could have been spelled out.
"""

from collections.abc import Iterator, Sequence
from itertools import product
from typing import NamedTuple

from pythainlp.util import num_to_thaiword

#: Readings for a single digit, most common first.  1 and 2 are genuinely
#: ambiguous in Thai: เอ็ด/ยี่ are the forms used inside compound numerals
#: (ยี่สิบเอ็ด = 21), หนึ่ง/สอง the standalone forms.
DIGIT_READINGS: dict[str, tuple[str, ...]] = {
    "0": ("ศูนย์",),
    "1": ("หนึ่ง", "เอ็ด"),
    "2": ("สอง", "ยี่"),
    "3": ("สาม",),
    "4": ("สี่",),
    "5": ("ห้า",),
    "6": ("หก",),
    "7": ("เจ็ด",),
    "8": ("แปด",),
    "9": ("เก้า",),
}

#: Above this many digits the per-digit cartesian product stops being worth it.
_MAX_CARTESIAN_DIGITS = 4

#: Thai magnitude words and their values.
MAGNITUDES: dict[str, int] = {
    "ล้าน": 10 ** 6,
    "แสน": 10 ** 5,
    "หมื่น": 10 ** 4,
    "พัน": 10 ** 3,
    "ร้อย": 10 ** 2,
    "สิบ": 10,
}

#: The digit words a numeral is built from, and their values.  ศูนย์ is left
#: out: it is far more often "centre" (ศูนย์การค้า) than a digit inside a
#: spoken numeral, and no Thai numeral needs it.
DIGIT_WORDS: dict[str, int] = {
    word: int(digit)
    for digit, group in DIGIT_READINGS.items()
    if digit != "0"
    for word in group
}

#: ร้อย with its ร dropped, as the speech model writes it after a digit word
#: (สาม้อยหกสิบ).  Read as ร้อย only straight after a digit word.
DROPPED_R_HUNDRED = "\u0e49อย"

_MILLION = 10**6

#: Values a spoken numeral could be a year in: Christian era, then Buddhist
#: era (พ.ศ. = ค.ศ. + 543).  A year is written without a group separator.
YEAR_RANGES: tuple[range, ...] = (range(1900, 2101), range(2400, 2701))

#: Part kinds, as found in the text.
DIGITS = "digits"
WORD = "word"
MAGNITUDE = "magnitude"


class NumeralPart(NamedTuple):
    """One piece of a numeral as written: ``สาม``, ``ร้อย`` or ``60``.

    ``[start, end)`` is where it sits in the text; ``value`` is the digit
    word's value, the magnitude, or the digit run as a number.
    """

    start: int
    end: int
    text: str
    kind: str
    value: int


class Numeral(NamedTuple):
    """What a run of parts reads as.

    ``ambiguous`` means the run is a numeral but Thai leaves its value open
    (หมื่นห้า, พัน 2), so it is reported and left as written.
    """

    value: int
    ambiguous: bool


def joined_value(magnitude: int, digits: int) -> int | None:
    """Combine a magnitude word with the digits that follow it, or refuse.

    ``พัน 200`` is 1,200: the ITN step spelled ``สองร้อย`` out as ``200`` but left
    ``พัน`` as a word, and the two simply add.  That reading only holds when the
    digits occupy the magnitude immediately below — the canonical spoken form,
    พันสองร้อย or ร้อยสี่สิบหก.

    A single digit after a large magnitude is a different, colloquial
    construction: หมื่นห้า is 15,000 rather than 10,005, and ล้านหก is 1,600,000
    rather than 1,000,006.  Since ร้อยห้า is heard as both 105 and 150, there is
    no rule that settles all of them, so those are refused here and left for a
    human.
    """
    if magnitude // 10 <= digits < magnitude:
        return magnitude + digits
    return None


def readings(digits: str) -> Iterator[str]:
    """Yield plausible Thai spellings of ``digits``, best guess first.

    Two families are produced: the numeral reading of the run as a whole
    (``45`` -> ``สี่สิบห้า``) and the digit-by-digit concatenation
    (``45`` -> ``สี่ห้า``).  Which one is right depends on how the ITN step
    tokenized the original text, so both are offered and the caller picks
    whichever yields a real word.
    """
    seen: set[str] = set()

    if len(digits) > 1:
        try:
            whole = num_to_thaiword(int(digits))
        except (ValueError, TypeError):
            whole = ""
        if whole:
            seen.add(whole)
            yield whole

    if len(digits) > _MAX_CARTESIAN_DIGITS:
        return

    for combo in product(*(DIGIT_READINGS[d] for d in digits)):
        candidate = "".join(combo)
        if candidate not in seen:
            seen.add(candidate)
            yield candidate


def _coefficient(part: NumeralPart, magnitude: int) -> int | None:
    """The multiplier ``part`` gives the magnitude after it, or ``None``."""
    if part.kind == DIGITS:
        return part.value if 1 <= part.value <= 9 else None
    if part.kind != WORD or part.text == "เอ็ด":
        return None
    if magnitude == 10:
        # ยี่สิบ, never สองสิบ; สิบ alone, never หนึ่งสิบ.
        return part.value if part.value >= 3 or part.text == "ยี่" else None
    return None if part.text == "ยี่" else part.value


def _remainder(part: NumeralPart, last: int | None) -> Numeral | None:
    """Read the last part of a numeral, after the magnitude ``last``."""
    if part.kind == DIGITS:
        if last is None:
            return Numeral(part.value, False)
        value = joined_value(last, part.value)
        # Too small is colloquial shorthand (หมื่น 5); too big is not a
        # remainder at all.  Either way it is a numeral nobody can settle.
        return Numeral(part.value, True) if value is None else Numeral(value - last, False)
    if part.kind != WORD:
        return None
    if last is None:
        return None if part.text in ("เอ็ด", "ยี่") else Numeral(part.value, False)
    if last == 10:
        return None if part.text == "ยี่" else Numeral(part.value, False)
    # Straight after ร้อย or more, a bare digit is shorthand for the place
    # below (ร้อยห้า is heard as 150 as well as 105), except เอ็ด, which is
    # only ever the units.
    if part.text == "เอ็ด":
        return Numeral(1, False)
    return Numeral(part.value, True) if part.text != "ยี่" else None


def _read_group(parts: Sequence[NumeralPart], last: int | None) -> Numeral | None:
    """Read a numeral below a million whose magnitudes all fall below ``last``."""
    total = 0
    ambiguous = False
    i = 0
    while i < len(parts):
        part = parts[i]
        following = parts[i + 1] if i + 1 < len(parts) else None
        if part.kind == MAGNITUDE:
            coefficient: int | None = 1
            magnitude = part.value
            i += 1
        elif following is not None and following.kind == MAGNITUDE:
            magnitude = following.value
            coefficient = _coefficient(part, magnitude)
            i += 2
        elif i == len(parts) - 1:
            rest = _remainder(part, last)
            if rest is None:
                return None
            return Numeral(total + rest.value, ambiguous or rest.ambiguous)
        else:
            return None
        if coefficient is None or magnitude >= _MILLION:
            return None
        if last is not None and magnitude >= last:
            return None
        total += coefficient * magnitude
        last = magnitude
    return Numeral(total, ambiguous)


def read_numeral(parts: Sequence[NumeralPart]) -> Numeral | None:
    """Read ``parts`` as one Thai numeral, or ``None`` if they are not one.

    The grammar is the spoken one: magnitudes strictly descending, each with
    an optional coefficient (สามร้อย, 3ร้อย, or ร้อย alone for one hundred),
    then optionally a remainder — a digit word, or digits that fill the place
    below the last magnitude (ร้อย60, พัน 200), which is how the ITN step left
    numerals it converted only half of.  One ล้าน may split the numeral, with
    anything below a million in front of it (สามสิบล้าน, 81 ล้าน).
    """
    millions = [i for i, part in enumerate(parts) if part.kind == MAGNITUDE and part.value == _MILLION]
    if len(millions) > 1:
        return None
    if not millions:
        return _read_group(parts, None)

    head, tail = parts[: millions[0]], parts[millions[0] + 1 :]
    if not head:
        count = Numeral(1, False)
    elif len(head) == 1 and head[0].kind == DIGITS:
        count = Numeral(head[0].value, False)
    else:
        read = _read_group(head, None)
        if read is None:
            return None
        count = read
    if count.value == 0:
        return None
    if not tail:
        return Numeral(count.value * _MILLION, count.ambiguous)
    rest = _read_group(tail, _MILLION)
    if rest is None:
        return None
    return Numeral(
        count.value * _MILLION + rest.value, count.ambiguous or rest.ambiguous
    )


def could_be_year(value: int) -> bool:
    """Whether ``value`` reads as a year as plausibly as an amount."""
    return any(value in years for years in YEAR_RANGES)
