"""Thai speech to text, offline and on the CPU, with OpenThai2.1 ASR Edge.

This is the engine behind the meeting tab and ``transcribe.py``.  It imports
NumPy at the top, so nothing reaches it until :func:`thairepair.asr.ready` has
said the packages and the model are in place.  The repair path never imports it.

The recogniser is a typed port of ``onnx/edge_onnx.py`` from the model's own
repository (OpenThai Community License 1.1), done here rather than importing the
downloaded file for two reasons: that file is code fetched from the internet and
the model folder is data, and the type gate would never see it.  It is the TDT
head only, decoded greedily the way NeMo does it, so the text matches the
authors' reference decode.  ONNX Runtime and SentencePiece ship without type
information.  They are loaded with :func:`importlib.import_module` and
everything they return is pinned through ``np.asarray`` into an annotated local.

A recording of any length is cut at its pauses into pieces of at most
:data:`MAX_PIECE_S`, and each piece is recognised on its own.  The authors
measure longer pieces as marginally more accurate (9.57% against 9.76% wrong
characters at 300 s against 28 s).  Thirty seconds is chosen because the pieces
become the paragraphs of the transcript, and a five-minute paragraph is not
something anyone can review.
"""

import importlib
import json
import os
import subprocess
import tempfile
import time
from collections.abc import Sequence
from datetime import datetime
from functools import lru_cache
from itertools import pairwise
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt

from . import asr
from .speakers import Turn, plan_regions
from .transcript import Segment, render_markdown

#: Mono float32 samples at :data:`SAMPLE_RATE`.
type Audio = npt.NDArray[np.float32]

SAMPLE_RATE = 16000

#: The longest piece recognised in one go, and so the longest paragraph.
MAX_PIECE_S = 30.0

#: A piece shorter than this is a click at a cut, not speech, and the STFT's
#: reflection padding cannot even be built for one under half a window.
MIN_PIECE_SAMPLES = SAMPLE_RATE // 10

#: How the transcript names the model, revision included, so a transcript can
#: always be traced back to exactly what produced it.
MODEL_LABEL = f"{asr.MODEL_NAME} ({asr.REPO}@{asr.REVISION[:7]})"

#: Long enough to decode a day-long recording; a wedged ffmpeg still gives up.
DECODE_TIMEOUT = 15 * 60


class Settings(NamedTuple):
    """The parts of the model's ``meta.json`` the engine uses."""

    n_fft: int
    hop: int
    win: int
    preemph: float
    log_guard: float
    mag_power: float
    blank_id: int
    durations: tuple[int, ...]
    max_symbols: int
    pred_hidden: int
    pred_layers: int


def load_settings(folder: Path) -> Settings:
    """Read ``meta.json``, pinning each untyped JSON value to its type."""
    raw: dict[str, Any] = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
    return Settings(
        n_fft=int(raw["n_fft"]),
        hop=int(raw["hop"]),
        win=int(raw["win"]),
        preemph=float(raw["preemph"]),
        log_guard=float(raw["log_guard"]),
        mag_power=float(raw["mag_power"]),
        blank_id=int(raw["blank_id"]),
        durations=tuple(int(d) for d in raw["durations"]),
        max_symbols=int(raw["max_symbols"]),
        pred_hidden=int(raw["pred_hidden"]),
        pred_layers=int(raw["pred_layers"]),
    )


class Frontend:
    """NeMo's log-mel features: pre-emphasis, a centred Hann-window STFT, the
    power spectrum through the model's mel filterbank, log, then each band
    normalised over the clip.  The filterbank and window come with the model,
    so the features match the ones it was trained on exactly.
    """

    def __init__(self, folder: Path, settings: Settings) -> None:
        with np.load(folder / "frontend.npz") as arrays:
            filterbank: npt.NDArray[np.float32] = np.asarray(arrays["fb"], dtype=np.float32)
            window: npt.NDArray[np.float32] = np.asarray(arrays["window"], dtype=np.float32)
        self.filterbank = filterbank  # [n_mels, n_fft/2 + 1]
        # The window is ``win`` long, centred in an ``n_fft`` frame.
        padded = np.zeros(settings.n_fft, dtype=np.float32)
        left = (settings.n_fft - settings.win) // 2
        padded[left : left + settings.win] = window
        self.window = padded
        self.settings = settings

    def __call__(self, audio: Audio) -> npt.NDArray[np.float32]:
        """Features for one piece, shaped ``[1, n_mels, frames]``."""
        s = self.settings
        n_frames = len(audio) // s.hop + 1
        x: npt.NDArray[np.float32] = audio
        if s.preemph:
            x = np.concatenate([x[:1], x[1:] - np.float32(s.preemph) * x[:-1]])
        half = s.n_fft // 2
        x = np.pad(x, (half, half), mode="reflect")
        frames = np.lib.stride_tricks.sliding_window_view(x, s.n_fft)[:: s.hop]
        spectrum = np.fft.rfft(frames * self.window, axis=1)
        power: npt.NDArray[np.float32] = np.asarray(
            spectrum.real**2 + spectrum.imag**2, dtype=np.float32
        )
        if s.mag_power != 2.0:
            power = np.asarray(np.sqrt(power) ** s.mag_power, dtype=np.float32)
        mel: npt.NDArray[np.float32] = np.asarray(
            np.log(power @ self.filterbank.T + np.float32(s.log_guard))[:n_frames],
            dtype=np.float32,
        )
        mean = mel.mean(axis=0, keepdims=True)
        spread = np.sqrt(((mel - mean) ** 2).sum(axis=0, keepdims=True) / max(len(mel) - 1, 1))
        normalised = (mel - mean) / (spread + 1e-5)
        return np.asarray(normalised.T[None], dtype=np.float32)


class Recognizer:
    """The encoder and the TDT decoder as ONNX Runtime sessions, on the CPU."""

    def __init__(self, folder: Path, threads: int) -> None:
        ort = importlib.import_module("onnxruntime")
        sentencepiece = importlib.import_module("sentencepiece")

        self.settings = load_settings(folder)
        self.frontend = Frontend(folder, self.settings)
        self.tokenizer: Any = sentencepiece.SentencePieceProcessor(
            model_file=str(folder / "tokenizer.model")
        )

        def options(intra: int) -> Any:
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = intra
            opts.inter_op_num_threads = 1
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            # Idle workers spinning would steal the core the decoding loop needs.
            opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
            return opts

        # CPU explicitly: a machine with a GPU build of ONNX Runtime must still
        # behave the same as every other.
        cpu = ["CPUExecutionProvider"]
        self.encoder: Any = ort.InferenceSession(
            str(folder / "encoder.onnx"), sess_options=options(threads), providers=cpu
        )
        # Tiny graph, called once per token: more threads only add overhead.
        self.decoder: Any = ort.InferenceSession(
            str(folder / "decoder_joint.onnx"), sess_options=options(1), providers=cpu
        )

    def text(self, audio: Audio) -> str:
        """Greedy TDT decoding of one piece, step for step as NeMo does it.

        At each encoder frame the joint network gives a token and a duration.
        A token is emitted and the frame is kept, up to ``max_symbols`` times;
        the duration says how many frames to jump.  A blank that does not move
        on (duration 0) is NeMo's cue to give up on the frame.
        """
        s = self.settings
        features = self.frontend(audio)
        length = np.array([features.shape[2]], dtype=np.int64)
        outputs: list[Any] = self.encoder.run(
            None, {"audio_signal": features, "length": length}
        )
        encoded: npt.NDArray[np.float32] = np.asarray(outputs[0], dtype=np.float32)
        frames = int(np.asarray(outputs[1]).reshape(-1)[0])

        n_durations = len(s.durations)
        hidden = np.zeros((s.pred_layers, 1, s.pred_hidden), dtype=np.float32)
        cell = np.zeros_like(hidden)
        # Blank as the first input is the decoder's zero vector.
        previous = np.array([[s.blank_id]], dtype=np.int32)
        one = np.array([1], dtype=np.int32)

        tokens: list[int] = []
        t = 0
        while t < frames:
            frame = encoded[:, :, t : t + 1]
            emitted = 0
            while emitted < s.max_symbols:
                result: list[Any] = self.decoder.run(
                    None,
                    {
                        "encoder_outputs": frame,
                        "targets": previous,
                        "target_length": one,
                        "input_states_1": hidden,
                        "input_states_2": cell,
                    },
                )
                logits: npt.NDArray[np.float32] = np.asarray(
                    result[0], dtype=np.float32
                )[0, 0, 0]
                token = int(logits[:-n_durations].argmax())
                skip = s.durations[int(logits[-n_durations:].argmax())]
                if token != s.blank_id:
                    tokens.append(token)
                    hidden = np.asarray(result[2], dtype=np.float32)
                    cell = np.asarray(result[3], dtype=np.float32)
                    previous = np.array([[token]], dtype=np.int32)
                elif skip == 0:
                    emitted = s.max_symbols
                    break
                emitted += 1
                t += skip
                if skip != 0:
                    break
            if emitted == s.max_symbols:
                t += 1

        decoded: str = str(self.tokenizer.decode(tokens))
        return decoded


@lru_cache(maxsize=1)
def recognizer() -> Recognizer:
    """The one loaded model, shared by every request, like the lexicon is.

    ONNX Runtime sessions are safe to run from several threads at once, and the
    decoding state lives in :meth:`Recognizer.text`'s locals.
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


#: Loudness is measured in 25 ms windows every 10 ms.
_HOP = SAMPLE_RATE // 100
_WIN = int(0.025 * SAMPLE_RATE)


def _loudness(
    audio: Audio,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.bool_]]:
    """Per-10 ms loudness in dB, and which frames count as quiet.

    "Quiet" is judged against the recording itself (8 dB over its
    10th-percentile loudness, or 35 dB under its 95th), so a noisy room and a
    quiet one both split sensibly.  The energy comes from a running sum of
    squares, so an hour of audio costs one pass rather than 360,000 slices.
    """
    n = max(1 + (len(audio) - _WIN) // _HOP, 1)
    running = np.concatenate(([0.0], np.cumsum(audio.astype(np.float64) ** 2)))
    starts = np.arange(n) * _HOP
    ends = np.minimum(starts + _WIN, len(audio))
    energy = (running[ends] - running[starts]) / np.maximum(ends - starts, 1)
    loudness: npt.NDArray[np.float64] = np.asarray(
        20 * np.log10(np.sqrt(energy + 1e-12) + 1e-9), dtype=np.float64
    )
    threshold = max(
        float(np.percentile(loudness, 10)) + 8.0,
        float(np.percentile(loudness, 95)) - 35.0,
    )
    quiet: npt.NDArray[np.bool_] = loudness < threshold
    return loudness, quiet


def _longest_pause(
    quiet: npt.NDArray[np.bool_], lo: int, hi: int
) -> tuple[int | None, int]:
    """The middle frame of the longest quiet run in ``[lo, hi)``, and its length."""
    best: int | None = None
    best_len = 0
    run = 0
    for i in range(max(lo, 0), min(hi, len(quiet))):
        if quiet[i]:
            run += 1
            if run > best_len:
                best_len, best = run, i - run // 2
        else:
            run = 0
    return best, best_len


#: How far a change of speaker may move to land on a pause, in seconds.  The
#: diarizer was measured misplacing changes by up to 2.5 s on Thai speech.
SNAP_S = 3.0

#: The shortest quiet run that counts as a pause, in seconds.
PAUSE_S = 0.25


def snap_to_pauses(audio: Audio, regions: Sequence[Turn]) -> list[Turn]:
    """Move each change of speaker to the longest pause within :data:`SNAP_S`.

    People take turns at pauses, and the diarizer's own boundaries can land
    mid-sentence.  A cut there does double damage: the words either side go to
    the wrong person, and the recogniser, handed half a word, mis-hears it.
    Where no pause of :data:`PAUSE_S` is near, or the whole window reads as
    quiet (so nothing marks a pause), the cut stays where it was.  A
    cut never moves past the middle of a neighbouring region, so the order of
    speakers cannot change.
    """
    if len(regions) < 2:
        return list(regions)
    _, quiet = _loudness(audio)
    frame = _HOP / SAMPLE_RATE

    cuts: list[float] = []
    for before, after in pairwise(regions):
        cut = after.start
        floor = max((before.start + before.end) / 2, cut - SNAP_S)
        ceiling = min((after.start + after.end) / 2, cut + SNAP_S)
        lo, hi = max(int(floor / frame), 0), min(int(ceiling / frame), len(quiet))
        best, best_len = _longest_pause(quiet, lo, hi)
        # A "pause" that fills the whole window is no evidence: it means the
        # loudness threshold never told speech from silence here.
        if best is not None and best_len * frame >= PAUSE_S and best_len < hi - lo:
            cut = best * frame
        cuts.append(max(cut, cuts[-1] if cuts else 0.0))

    edges = [regions[0].start, *cuts, regions[-1].end]
    return [
        Turn(start, end, region.speaker)
        for (start, end), region in zip(pairwise(edges), regions)
        if end > start
    ]


def split_at_pauses(
    audio: Audio, max_s: float = MAX_PIECE_S, pause_s: float = 0.25
) -> list[int]:
    """Sample offsets to cut at, so that no piece is longer than ``max_s``.

    Each cut falls in the middle of the longest pause in the last 40% of the
    allowed span after the previous cut, or at its quietest 0.2 s when that
    span has no pause.  "Quiet" is judged against the recording itself (8 dB
    over its 10th-percentile loudness, or 35 dB under its 95th), so a noisy
    room and a quiet one both split sensibly.

    The same rule as the model authors' ``split_at_pauses``.  Here the
    per-frame loudness comes from a running sum of squares, so an hour of audio
    costs one pass rather than 360,000 slices.
    """
    hop = _HOP
    loudness, quiet = _loudness(audio)
    n = len(loudness)
    min_s = max_s * 0.6

    cuts: list[int] = []
    t0 = 0
    while (n - t0) * 0.01 > max_s:
        lo, hi = t0 + int(min_s * 100), t0 + int(max_s * 100)
        best, best_len = _longest_pause(quiet, lo, hi)
        if best is None or best_len < int(pause_s * 100):
            smoothed = np.convolve(loudness[lo:hi], np.ones(20) / 20, mode="valid")
            best = lo + int(smoothed.argmin()) + 10
        cuts.append(best * hop)
        t0 = best
    return cuts


def _pieces(audio: Audio, start: int, end: int) -> list[tuple[int, int]]:
    """``[start, end)`` as pieces of at most :data:`MAX_PIECE_S`, cut at pauses.

    The cuts are found in the slice, so they come back relative to it and are
    shifted by ``start`` here: the offsets out are offsets into ``audio``.
    """
    limit = int(MAX_PIECE_S * SAMPLE_RATE)
    cuts = split_at_pauses(audio[start:end]) if end - start > limit else []
    bounds = [start, *(start + cut for cut in cuts), end]
    return list(pairwise(bounds))


def transcribe(audio: Audio, regions: Sequence[Turn] = ()) -> list[Segment]:
    """Recognise a whole recording.

    Without ``regions``, one paragraph per pause-bounded stretch.  With them
    (from :func:`thairepair.speakers.plan_regions`) each speaker region is
    recognised on its own, so a paragraph never spans a change of speaker, and
    a region longer than :data:`MAX_PIECE_S` is cut at its pauses as before.
    """
    model = recognizer()
    spans: list[tuple[int, int, int | None]] = (
        [
            (start, end, region.speaker)
            for region in regions
            for start, end in _pieces(
                audio,
                round(region.start * SAMPLE_RATE),
                min(round(region.end * SAMPLE_RATE), len(audio)),
            )
        ]
        if regions
        else [(start, end, None) for start, end in _pieces(audio, 0, len(audio))]
    )

    segments: list[Segment] = []
    for start, end, speaker in spans:
        if end - start < MIN_PIECE_SAMPLES:
            continue
        text = model.text(audio[start:end]).strip()
        if text:
            segments.append(
                Segment(start / SAMPLE_RATE, end / SAMPLE_RATE, text, speaker)
            )
    return segments


class Minutes(NamedTuple):
    """A transcribed recording, ready to save."""

    markdown: str
    duration: float
    segments: int
    elapsed: float


def transcribe_recording(
    raw: bytes,
    source: str,
    when: datetime | None = None,
    *,
    speakers: bool = False,
    num_speakers: int | None = None,
) -> Minutes:
    """The whole pipeline, bytes in, Markdown out.

    Both the GUI and ``transcribe.py`` come through here, so they produce the
    same ``.md`` from the same recording.  ``speakers`` asks for each paragraph
    to be labelled with who said it; ``num_speakers`` says how many there are,
    and ``None`` leaves that to the clustering.  Asking for speakers without the
    extra installed is an error, never a quietly unlabelled transcript.
    """
    if speakers and not asr.diarize_ready():
        raise ValueError(
            "ยังไม่ได้ติดตั้งส่วนแยกผู้พูด กดปุ่มติดตั้งก่อน "
            "(speaker diarization is not installed)"
        )
    began = time.perf_counter()
    audio = decode_audio(raw)
    duration = len(audio) / SAMPLE_RATE

    regions: list[Turn] = []
    if speakers:
        # Imported here: sherpa-onnx is an optional extra, and a transcript
        # without speakers must never need it.
        from .diarize import speaker_turns

        planned = plan_regions(speaker_turns(audio, SAMPLE_RATE, num_speakers), duration)
        regions = snap_to_pauses(audio, planned)

    segments = transcribe(audio, regions)
    markdown = render_markdown(
        segments,
        source=source,
        duration=duration,
        model=MODEL_LABEL,
        when=when if when is not None else datetime.now(),
    )
    return Minutes(markdown, duration, len(segments), time.perf_counter() - began)
