from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import aiohttp
import numpy as np
import pytest

from eot_harness.gradium_stt_v2_adapter import (
    STEP_S,
    _Driver,
    _lockstep,
    _PassiveScores,
    _plugin,
    _Timeline,
    build_decision_prediction_rows,
    build_score_prediction_rows,
)


@pytest.fixture(scope="module")
def plugin():
    try:
        return _plugin()
    except RuntimeError as exc:
        pytest.skip(str(exc))


class _FakeGradium:
    """A Gradium STT socket: one step per full audio frame, `flushed` for each flush.

    `prob(t)` gives the four inactivity probabilities of the step at audio time `t`;
    `words` maps a step's audio time to the `text` message sent right after it. The
    server reports `model` (by default an unknown one, so the plugin runs its
    `min(p2, p3)` fallback). Step
    times carry the real server's float32 noise: 8.56 s arrives as 8.559999. As on the
    real server, a partial last frame is only stepped after end_of_stream.
    It logs what it receives so tests can check the client's pacing.
    """

    def __init__(
        self, n_samples: int, prob, words: dict[float, tuple[str, float]], model: str = "test-model"
    ) -> None:
        self._n_samples = n_samples
        self._prob = prob
        self._words = {round(t, 6): w for t, w in words.items()}
        self._samples = 0
        self._queue: list[dict] = [
            {"type": "ready", "delay_in_frames": 10, "frame_size": 1920, "sample_rate": 24000,
             "model_ext": model, "request_id": "r"},
            *({"type": "step", "step_idx": 0, "total_duration_s": 0.0, "vad": self._vad(0.0)}
              for _ in range(3)),
        ]
        self.close_code = None
        self.pending_flushes: set[int] = set()
        self.flushes_received = 0
        self.audio_while_flush_pending = 0
        self.frames_received = 0
        self.last_step_delivered = 0.0
        self.eos_received_after_step: float | None = None

    def _vad(self, t: float) -> list[dict]:
        return [{"horizon_s": h, "inactivity_prob": p} for h, p in zip((0.5, 1.0, 2.0, 3.0), self._prob(t))]

    def _step(self, t: float) -> None:
        self._queue.append(
            {"type": "step", "step_idx": 0, "total_duration_s": _server_time(t), "vad": self._vad(t)}
        )
        word = self._words.get(round(t, 6))
        if word is not None:
            self._queue.append({"type": "text", "text": word[0], "start_s": word[1]})

    async def send_str(self, payload: str) -> None:
        msg = json.loads(payload)
        if msg["type"] == "audio":
            self.frames_received += 1
            if self.pending_flushes:
                self.audio_while_flush_pending += 1
            self._samples += 1920
            if self._samples <= self._n_samples:
                self._step(round(self._samples / 24000, 6))
        elif msg["type"] == "flush":
            self.flushes_received += 1
            self.pending_flushes.add(msg["flush_id"])
            self._queue.append({"type": "flushed", "flush_id": msg["flush_id"]})
        elif msg["type"] == "end_of_stream":
            self.eos_received_after_step = self.last_step_delivered
            if self._n_samples % 1920:
                self._step(round(self._n_samples / 24000, 6))
            for k in range(1, 3):  # the server steps past the audio before ending
                self._step(round(self._n_samples / 24000 + k * STEP_S, 6))
            self._queue.append({"type": "end_of_stream"})

    async def receive(self, timeout: float):
        if not self._queue:
            raise AssertionError("client waits for a message the server never sends")
        msg = self._queue.pop(0)
        if msg["type"] == "flushed":
            self.pending_flushes.discard(msg["flush_id"])
        if msg["type"] == "step" and msg["total_duration_s"] > 0:
            self.last_step_delivered = round(msg["total_duration_s"], 3)
        return SimpleNamespace(type=aiohttp.WSMsgType.TEXT, data=json.dumps(msg))


def _server_time(t: float) -> float:
    """`total_duration_s` as Gradium sends it: frames x 0.08 computed in float32."""
    frames = t / STEP_S
    if abs(frames - round(frames)) > 1e-6:  # the partial frame at the end of the audio
        return t
    return float(str(np.float32(round(frames)) * np.float32(STEP_S)))


def _speech_then_silence(silence_from: float):
    return lambda t: (0.0, 0.0, 0.0, 0.0) if t < silence_from - 1e-6 else (0.9, 0.9, 0.9, 0.9)


def _pinned_profile(plugin):
    """A fallback profile fixed here, so the timings below do not move when the plugin's
    presets are re-calibrated: pause at 0.3, commit at 0.54 after 0.2 s of pause."""
    return plugin.profiles.TurnProfile(
        eager_threshold=0.54, commit_threshold=0.54, min_silence=0.2, max_silence=1.68,
        confirm_steps=1, confirm_timeout=1.0, max_eager_per_turn=0, pause_threshold=0.3,
        resume_threshold=0.1, start_threshold=None, warmup_steps=12, delay_in_frames=10,
        preflight=False, weights=None,
    )


def _run(plugin, server: _FakeGradium, n_samples: int) -> _Timeline:
    driver = _Driver(plugin, "balanced", "en")
    # the server's model is unknown: the driver installs the fallback with this profile
    driver._fallback_profile = driver.predictor.profile = _pinned_profile(plugin)
    timeline = _Timeline()
    asyncio.run(_lockstep(server, b"\0" * (2 * n_samples), driver, timeline, lead=0.16))
    return timeline


def test_lockstep_scores_the_turn_end_the_plugin_decides(plugin):
    # Behavior: the adapter scores the plugin's end-of-turn decision, the step at which
    # the predictor ends the turn, not the END_OF_SPEECH the plugin emits once the flush
    # returns the held words: the benchmark measures turn detection, not transcript
    # delivery. A turn still open when the input runs out is not a decision: counting it
    # would turn every unfinished turn into a detection at the end of the eot span.
    # Pinned profile: pause at 1.68 s, commit at 1.92 s with a flush. The second word
    # opens a turn the input ends before it is committed.
    n_samples = 60_000  # 2.5 s: 31 full frames and a partial one
    server = _FakeGradium(
        n_samples,
        _speech_then_silence(1.68),
        words={0.4: ("hello", 0.1), 2.32: ("again", 2.2)},
    )

    timeline = _run(plugin, server, n_samples)

    assert timeline.commit_times == pytest.approx([1.92])
    opens = [e["timestamp"] for e in timeline.events if e["event"] == "TurnStarted"]
    assert len(opens) == 2  # the second turn opened after the first one closed
    flushes = [e["timestamp"] for e in timeline.events if e["event"] == "SendFlush"]
    assert flushes == pytest.approx([1.92])


def test_lockstep_pauses_audio_while_a_flush_is_pending(plugin):
    # Behavior: no audio goes out between a flush and its reply, so the flush lands at
    # the same audio position on every run and the decision time does not depend on the
    # network; and every frame of the turn is still sent.
    n_samples = 60_000
    server = _FakeGradium(n_samples, _speech_then_silence(1.68), words={0.4: ("hello", 0.1)})

    _run(plugin, server, n_samples)

    assert server.audio_while_flush_pending == 0
    assert server.frames_received == -(-n_samples // 1920)


def test_lockstep_ends_input_after_the_last_full_frame_is_stepped(plugin):
    # Behavior: the machine decides on every full frame of the turn. The plugin stops
    # deciding once end_of_stream is sent, so sending it with the last audio frame would
    # drop the decisions on the final `lead` seconds of the eot span. And it is sent: the
    # last full step arrives as 8.559999, and an end-of-stream check that misses 8.56 by
    # that hair waits forever for a step the server only sends after end_of_stream.
    n_samples = 206_400  # 8.6 s, as en__558_23__user_turn_005: 107 full frames and a half
    server = _FakeGradium(n_samples, _speech_then_silence(10.0), words={0.4: ("hello", 0.1)})

    _run(plugin, server, n_samples)

    assert server.eos_received_after_step == pytest.approx((n_samples // 1920) * STEP_S)


def test_decision_rows_fire_only_on_a_turn_end_inside_the_span():
    # Behavior: a silence span is detected (or cut off) only by a turn end decided inside
    # it, from that point to the span's end. A turn ended in speech before the span, or
    # in an earlier span, is not carried into a later span, where it would count as a
    # near-instant detection the plugin never made.
    row = {
        "id": "turn",
        "silence_spans": [
            {"start": 1.7, "end": 2.1},
            {"start": 2.6, "end": 3.0},
        ],
    }

    rows = build_decision_prediction_rows(row, [0.3, 1.92], inference_interval=0.1)

    by_span = {}
    for r in rows:
        by_span.setdefault(r["span_index"], []).append((r["timestamp"], r["p_eot"]))
    assert by_span[0] == pytest.approx([(1.7, 0.0), (1.8, 0.0), (1.9, 0.0), (2.0, 1.0), (2.1, 1.0)])
    assert [p for _, p in by_span[1]] == [0.0] * 5
    assert {r["label"] for r in rows if r["span_index"] == 1} == {"eot"}


def test_scorer_stream_scores_every_step_with_the_weights_for_the_language(plugin):
    # Behavior: the "STTv2 scorer" entry is the score the plugin's weights give on the
    # stream they were trained on: never flushed, every step scored by the weight set for
    # the row's language, words fed at the audio time of the step before them. Any other
    # stream (a flush, a word fed late) would score something the weights never saw.
    weights = plugin.scorer.load_weights(plugin.scorer.DEFAULT_WEIGHTS, "en")
    n_samples = 60_000
    server = _FakeGradium(
        n_samples,
        _speech_then_silence(1.68),
        words={0.4: ("hello", 0.1), 1.2: ("there", 0.9)},
        model=weights.model,
    )
    stream = _PassiveScores(plugin, "en")

    asyncio.run(stream.run(server, b"\0" * (2 * n_samples)))

    assert server.flushes_received == 0
    # with `onnxruntime`, the acoustic scorer of the same weight set; the audio is silent
    # from the start, its trigger never fires, and its scores are those of these trees
    assert stream.scorer.weights.name == weights.name
    # the plugin scores the server's float32 times, as the training recordings hold them
    reference = plugin.scorer.LearnedScorer(weights)
    expected = []
    for t in stream.times:
        sent = _server_time(t)
        expected.append(reference.on_step(plugin.signals.Step(sent, _speech_then_silence(1.68)(t))))
        word = {0.4: ("hello", 0.1), 1.2: ("there", 0.9)}.get(round(t, 6))
        if word is not None:
            reference.on_word(plugin.signals.Word(*word), sent)
    assert stream.scores == pytest.approx(expected)
    # one score per step of the audio and of the tail the server steps past it
    assert stream.times[:3] == pytest.approx([0.08, 0.16, 0.24])
    assert len(stream.times) == -(-n_samples // 1920) + 2


def test_score_rows_use_the_last_step_at_or_before_each_point():
    # Behavior: a grid point is scored with what the client knew at that time, the score
    # of the latest step received, never a later one; before the first step it scores 0.
    # Reading ahead would credit the scorer with latency it does not have.
    row = {"id": "turn", "silence_spans": [{"start": 0.0, "end": 0.2}, {"start": 1.0, "end": 1.2}]}

    rows = build_score_prediction_rows(
        row, [0.08, 0.16, 1.04, 1.12], [0.1, 0.2, 0.7, 0.9], inference_interval=0.1
    )

    assert [(r["timestamp"], r["p_eot"]) for r in rows] == pytest.approx(
        [(0.0, 0.0), (0.1, 0.1), (0.2, 0.2), (1.0, 0.2), (1.1, 0.7), (1.2, 0.9)]
    )

