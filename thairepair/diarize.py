"""Who spoke when: speaker diarization on the CPU, with sherpa-onnx.

The optional half of the meeting tab.  Imported only once
:func:`thairepair.asr.diarize_ready` says the extra is installed; the plain
transcription path never touches it.  sherpa-onnx has no type information, so it
is loaded with :func:`importlib.import_module` and each result it returns is
pinned into a :class:`~thairepair.speakers.Turn` on the way out.

sherpa-onnx ships its own copy of ONNX Runtime alongside the ``onnxruntime``
package the recogniser uses.  The two were checked to run in one process, in
either order, with identical output; the end-to-end test runs both and keeps
that true.

The pipeline is the one sherpa-onnx documents.  pyannote segmentation-3.0
finds the stretches of speech and the local changes of speaker, ERes2Net turns
each stretch into a voiceprint, and the voiceprints are clustered.  With a
known number of speakers the clustering is told it; otherwise a cosine
threshold decides.  0.5 is sherpa-onnx's default, and on a synthetic Thai
meeting it was the only setting tried that separated three voices: 0.7 merged
two of them and 0.9 merged all three.
"""

import importlib
import os
import threading
from functools import lru_cache
from typing import Any

import numpy as np
import numpy.typing as npt

from . import asr
from .speakers import MAX_SPEAKERS, Turn

#: Cosine distance under which two voiceprints are the same person, when the
#: number of speakers is not given.  See the module docstring.
THRESHOLD = 0.5

#: Measured on a 10-core laptop: 13x real time at 4 threads, 12x at 8.  The
#: embedding model is small, so more threads only add contention.
THREADS = min(4, os.cpu_count() or 1)

#: Speech shorter than this is not a turn; a gap shorter than this is not a
#: change.  sherpa-onnx's documented values.
MIN_DURATION_ON = 0.3
MIN_DURATION_OFF = 0.5

#: sherpa-onnx does not document ``process`` as safe to call from several
#: threads on one diarizer, and the GUI server is threaded.  Two meetings
#: diarized at once is rare enough that taking turns costs nothing worth having.
_LOCK = threading.Lock()


@lru_cache(maxsize=None)
def _diarizer(num_speakers: int | None) -> Any:
    """One configured diarizer per speaker count, built once and kept.

    Building one loads 45 MB of models, and the count is fixed at construction,
    so each distinct count asked for gets its own.  At most
    :data:`MAX_SPEAKERS` + 1 can exist.
    """
    sherpa = importlib.import_module("sherpa_onnx")
    folder = asr.DIARIZE_DIR
    config = sherpa.OfflineSpeakerDiarizationConfig(
        segmentation=sherpa.OfflineSpeakerSegmentationModelConfig(
            pyannote=sherpa.OfflineSpeakerSegmentationPyannoteModelConfig(
                model=str(folder / "segmentation.onnx")
            ),
            num_threads=THREADS,
        ),
        embedding=sherpa.SpeakerEmbeddingExtractorConfig(
            model=str(folder / "embedding.onnx"), num_threads=THREADS
        ),
        clustering=sherpa.FastClusteringConfig(
            num_clusters=-1 if num_speakers is None else num_speakers,
            threshold=THRESHOLD,
        ),
        min_duration_on=MIN_DURATION_ON,
        min_duration_off=MIN_DURATION_OFF,
    )
    if not config.validate():
        raise ValueError("ตั้งค่าส่วนแยกผู้พูดไม่ถูกต้อง (invalid diarization config)")
    return sherpa.OfflineSpeakerDiarization(config)


def speaker_turns(
    audio: npt.NDArray[np.float32], sample_rate: int, num_speakers: int | None = None
) -> list[Turn]:
    """The turns in ``audio``, in order, with the model's own speaker ids.

    ``num_speakers`` of ``None`` lets the clustering decide how many there are.
    """
    if not asr.diarize_installed():
        raise ValueError(
            "ยังไม่ได้ติดตั้งส่วนแยกผู้พูด (speaker diarization is not installed)"
        )
    if num_speakers is not None and not 1 <= num_speakers <= MAX_SPEAKERS:
        raise ValueError(f"จำนวนผู้พูดต้องอยู่ระหว่าง 1 ถึง {MAX_SPEAKERS}")

    diarizer = _diarizer(num_speakers)
    expected: int = int(diarizer.sample_rate)
    if expected != sample_rate:
        # The decoder resamples everything to the recogniser's rate; a model
        # wanting another one would silently mis-time every turn.
        raise ValueError(
            f"diarization expects {expected} Hz audio, got {sample_rate} Hz"
        )

    with _LOCK:
        result: Any = diarizer.process(audio).sort_by_start_time()
    turns: list[Turn] = []
    for segment in result:
        turns.append(Turn(float(segment.start), float(segment.end), int(segment.speaker)))
    return turns
