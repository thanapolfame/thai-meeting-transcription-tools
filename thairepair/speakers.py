"""Plan a recording's paragraphs around who is speaking.

Diarization (:mod:`thairepair.diarize`) answers "who spoke when" as a list of
turns.  Those turns are what a speaker model saw, not what a reader wants, so
this module turns them into **regions**: one per stretch of a single speaker,
ready to transcribe.  It is pure and stdlib only, which is what lets every rule
below be tested on any machine.

- **The regions tile the whole recording**, from 0 to the end with no gaps.
  Diarization also acts as a speech detector, and a detector misses things.
  Audio it skipped is still transcribed, under the speaker nearest to it,
  rather than dropped from the minutes.
- **Short blips are absorbed.**  A turn under :data:`MIN_TURN_S` is usually
  the model wavering at a change of speaker, not a real interjection.  Kept, it
  would become a paragraph of one mis-heard syllable and a spurious change of
  speaker.
- **Consecutive turns of the same speaker merge**, so a pause for breath does
  not start a new paragraph header.
- **A change of speaker is cut mid-gap**, or at the start of the later turn
  when two people overlap.  A cut never runs backwards.
- **Speakers are numbered by first appearance**, from 1, because "speaker 0"
  means nothing to a reader and the model's own cluster ids are arbitrary.
"""

from collections.abc import Sequence
from typing import NamedTuple

#: A turn shorter than this, in seconds, is merged into its neighbours.
MIN_TURN_S = 1.0

#: The most speakers the page or the CLI will accept as a known count.  Here,
#: not in :mod:`thairepair.diarize`, so the server can validate a request
#: without importing NumPy.
MAX_SPEAKERS = 20


class Turn(NamedTuple):
    """A stretch of one speaker, in seconds.  Also the shape of a region."""

    start: float
    end: float
    speaker: int


def _merge_same_speaker(turns: Sequence[Turn]) -> list[Turn]:
    """Join neighbours that share a speaker into one turn."""
    merged: list[Turn] = []
    for turn in turns:
        if merged and merged[-1].speaker == turn.speaker:
            last = merged[-1]
            merged[-1] = Turn(last.start, max(last.end, turn.end), last.speaker)
        else:
            merged.append(turn)
    return merged


def plan_regions(turns: Sequence[Turn], duration: float) -> list[Turn]:
    """Speaker regions covering ``[0, duration]``, one per change of speaker.

    An empty result means there is nothing to label (no speech was found), and
    the caller transcribes without speakers.
    """
    ordered = sorted((t for t in turns if t.end > t.start), key=lambda t: t.start)
    if not ordered or duration <= 0:
        return []

    # Absorbing blips only makes sense if something is left to absorb them.
    substantial = [t for t in ordered if t.end - t.start >= MIN_TURN_S]
    kept = _merge_same_speaker(substantial or ordered)

    regions: list[Turn] = []
    start = 0.0
    for current, following in zip(kept, kept[1:]):
        if following.start >= current.end:
            cut = (current.end + following.start) / 2
        else:
            cut = following.start  # overlap: the newcomer takes over
        cut = min(max(cut, start), duration)
        if cut > start:
            regions.append(Turn(start, cut, current.speaker))
        start = cut
    if duration > start:
        regions.append(Turn(start, duration, kept[-1].speaker))

    # A region can vanish when cuts coincide, leaving two of the same speaker
    # side by side, so merge once more before numbering.
    regions = _merge_same_speaker(regions)

    numbering: dict[int, int] = {}
    for region in regions:
        numbering.setdefault(region.speaker, len(numbering) + 1)
    return [Turn(r.start, r.end, numbering[r.speaker]) for r in regions]
