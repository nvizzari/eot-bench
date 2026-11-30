"""Gradium `STTv2`: the plugin's own turn-taking, scored on the turns it ends.

`STTv2` (livekit-plugins-gradium) decides end of turn on the client: a scorer fuses
Gradium's inactivity probabilities and transcript timing, and `EndOfTurnPredictor`
(`stt_v2/predictor.py`) turns the score into pauses, eager points and end-of-turn
decisions. This adapter drives that predictor, imported from a plugin checkout
(`GRADIUM_STT_V2_SRC`), against production Gradium, without the plugin's transcript
layer (`TurnMachine`):

- the setup message, the scorer installed on `ready` and the profile are those of
  `stt_v2/stt.py`;
- the flushes are those `TurnMachine` sends around the predictor (`_Driver` keeps the
  part of its flush protocol that changes what the predictor reads): a flush raises the
  probabilities of every later step, so leaving them out would score a stream the
  plugin never sees;
- `p_eot` is the plugin's decision: 0 in a silence span until the step at which the
  predictor ends the turn (`EndOfTurn`), 1 from then to the end of the span. The bench's
  threshold sweep therefore has nothing to tune; each eagerness preset is one run and one
  operating point, to be read at the false cut-off budget it was calibrated for
  (responsive 10%, balanced 5%, prudent 2%).

`GradiumSttV2ScorerAdapter` is a second entry: the plugin's score itself as `p_eot`, on
an unflushed stream, swept by the bench (see its docstring).

Acoustic model: when the bundled weights carry acoustic trees (format 3) and
`onnxruntime` is installed, the plugin runs its acoustic model on the audio it sends
(`stt_v2/acoustic.py`), and so do both adapters, on the row's PCM: the energy trigger
follows the audio as it is sent and each score is reported before the next step, as the
plugin does when one inference fits in a step. Without `onnxruntime` the plugin runs
without it, and these adapters refuse to score unless `allow_fallback=True`, so a run
cannot publish the scores of one configuration under the other. The `NoAcoustic`
variants run the plugin as it runs without the extra, whatever is installed, as the
reference for the acoustic model's gain.

Audio is sent in lockstep with the steps, `LOCKSTEP_LEAD` ahead, and stops while a flush
is unanswered, as the plugin's `tools/eot/collect.py --mode machine` does: a flush lands
at the same audio position on every run.

Timing is the predictor's own clock, the audio time of the last step received. The
reported time is the decision, not the delivery of the transcript: the plugin emits
`END_OF_SPEECH` once the reply to its flush arrives, after the steps already in flight
(up to `LOCKSTEP_LEAD` after the decision, or at it when an earlier eager flush was
already answered), plus the flush's wall-clock round trip (about 0.3 s in production,
while steps stall). events.parquet keeps what is needed to re-estimate delivery latency
offline: every decision of the predictor, every flush sent (`SendFlush`) and the
wall-clock round trip of every flush (`FlushReply`).
"""

from __future__ import annotations

import asyncio
import base64
import dataclasses
import importlib
import json
import os
import subprocess
import sys
import time
import types
from collections.abc import Sequence
from functools import lru_cache
from pathlib import Path
from typing import Any

import aiohttp

from .gradium_adapter import GRADIUM_LANGUAGES
from .io import DEFAULT_INFERENCE_INTERVAL, DEFAULT_MIN_SILENCE, _time_grid, span_label
from .languages import row_language, supports_any_benchmark_language
from .streaming_stt import prepare_pcm16_audio, resolve_api_key

PLUGIN_SRC_ENV = "GRADIUM_STT_V2_SRC"
GRADIUM_STT_URL = "wss://api.gradium.ai/api/speech/asr"
# The plugin's `X-API-Source` attribution header (`livekit/plugins/gradium/api.py`).
API_SOURCE = "livekit-plugin"
SAMPLE_RATE = 24000
# One 80 ms model step per audio message, as the plugin sends (`SAMPLES_PER_FRAME`).
SAMPLES_PER_FRAME = 1920
FRAME_BYTES = SAMPLES_PER_FRAME * 2
STEP_S = SAMPLES_PER_FRAME / SAMPLE_RATE
# Audio sent ahead of the last step received: one round trip of a live client
# (`DEFAULT_LEAD` in the plugin's `tools/eot/collect.py`).
LOCKSTEP_LEAD = 0.16
# A key allows 12 concurrent sessions; the 13th is refused (close code 1008).
DEFAULT_CONCURRENCY = 6
# Longest wait for one server message. The server sends a step every 80 ms of audio it
# receives, so silence this long means the session is stuck.
RECV_TIMEOUT_S = 30.0
# Wall-clock budget for one turn. The server's websocket pings keep `receive` from timing
# out on a session that makes no progress, so a stuck turn fails on this instead. A turn
# runs faster than real time; the budget is generous so only a stuck session hits it.
TURN_TIMEOUT_BASE_S = 60.0
TURN_TIMEOUT_PER_AUDIO_S = 2.0
_EPS = 1e-6


def _audio_time(server_time: float) -> float:
    """A server audio time without its float32 noise.

    Gradium computes `total_duration_s` as frames x 0.08 in float32, so 8.56 s arrives as
    8.559999. Left as is, it misses comparisons against the frame grid and span bounds
    by a hair: the end-of-stream check then waits for a step that never comes. Every
    step lies on the 80 ms grid or at the end of the audio, so 1 ms is exact enough.
    """
    return round(server_time, 3)
# Private package name the plugin's modules are loaded under; see `_plugin`.
_PKG = "_eot_gradium_stt_v2_plugin"


@dataclasses.dataclass(frozen=True)
class _Plugin:
    signals: types.ModuleType
    scorer: types.ModuleType
    profiles: types.ModuleType
    predictor: types.ModuleType
    machine: types.ModuleType
    acoustic: types.ModuleType
    revision: str
    """Commit of the checkout, suffixed `-dirty` when `stt_v2/` has local changes."""


@lru_cache(maxsize=1)
def _plugin() -> _Plugin:
    """Import the plugin's turn-taking modules from the checkout at `GRADIUM_STT_V2_SRC`.

    `signals`, `profiles`, `scorer`, `predictor`, `machine` and `acoustic` have no I/O
    and depend only on the standard library, numpy (`acoustic`, plus `onnxruntime` when
    installed) and the package's `log` module. The package `__init__` files would
    also import `stt.py` and `tts.py`, which need livekit-agents 1.9 while the bench pins
    1.8.11 for the LiveKit turn detector adapter. Empty parent packages are registered
    instead, under a private name so an installed `livekit.plugins.gradium` is untouched,
    and the four modules are loaded from the checkout unchanged.
    """
    src = os.environ.get(PLUGIN_SRC_ENV)
    if not src:
        raise RuntimeError(f"set {PLUGIN_SRC_ENV} to a livekit-plugins-gradium checkout")
    root = Path(src).expanduser()
    package_dir = root / "livekit" / "plugins" / "gradium"
    if not (package_dir / "stt_v2" / "predictor.py").is_file():
        raise RuntimeError(
            f"Gradium STTv2 sources not found under {root}: set {PLUGIN_SRC_ENV} to a "
            "livekit-plugins-gradium checkout that has "
            "`livekit/plugins/gradium/stt_v2/predictor.py`."
        )
    for name, path in ((_PKG, package_dir), (f"{_PKG}.stt_v2", package_dir / "stt_v2")):
        if name not in sys.modules:
            module = types.ModuleType(name)
            module.__path__ = [str(path)]
            sys.modules[name] = module
    modules = {
        name: importlib.import_module(f"{_PKG}.stt_v2.{name}")
        for name in ("signals", "profiles", "scorer", "predictor", "machine", "acoustic")
    }
    return _Plugin(**modules, revision=_git_revision(package_dir / "stt_v2"))


def _git_revision(path: Path) -> str:
    def git(*args: str) -> str:
        return subprocess.run(
            ["git", "-C", str(path), *args], capture_output=True, text=True, check=True
        ).stdout.strip()

    try:
        commit = git("rev-parse", "HEAD")
        dirty = bool(git("status", "--porcelain", "--", "."))
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return f"{commit}-dirty" if dirty else commit


def language_hint(language: str) -> str:
    """The plugin's `language` argument for a benchmark row.

    The plugin sends the hint as given and the server rejects one it does not know, so
    a language Gradium has no hint for is passed as `any`, which the plugin documents.
    """
    return language if language in GRADIUM_LANGUAGES else "any"


def _weight_set_for(plugin: _Plugin, language: str) -> Any:
    """The bundled weight set that scores `language`, or None.

    None is either a file with no set for the language, on which the plugin runs its
    fallback by design, or an unreadable file, which the plugin reports.
    """
    try:
        return plugin.scorer.load_weights_file(plugin.scorer.DEFAULT_WEIGHTS).for_language(
            language
        )
    except (OSError, ValueError):
        return None


def _check_scorer(
    plugin: _Plugin,
    scorer: Any,
    ready: Any,
    language: str,
    row_id: Any,
    allow_fallback: bool,
    acoustic: bool = True,
) -> None:
    """Fail a row on which the plugin fell back although its weights cover the language.

    That fallback is silent in the plugin (a server model or delay the weights were not
    trained for, or an acoustic model that cannot run), and a run would publish its
    numbers under the STTv2 name. A language the weights leave out runs the fallback by
    design and is scored as such.
    """
    if allow_fallback:
        return
    if isinstance(scorer, plugin.scorer.LearnedScorer):
        if acoustic and scorer.weights.acoustic is not None and scorer.acoustic is None:
            raise RuntimeError(
                f"STTv2 ran without its acoustic model on row {row_id!r}: install "
                "onnxruntime (the plugin's `acoustic` extra) or pass allow_fallback=True."
            )
        return
    if _weight_set_for(plugin, language) is None:
        return
    raise RuntimeError(
        f"STTv2 fell back to {scorer.name!r} on row {row_id!r}: the bundled weights for "
        f"{language!r} do not fit server model {ready.model!r} with "
        f"delay_in_frames={ready.delay_in_frames}. Re-train them (plugin "
        "tools/eot/README.md) or pass allow_fallback=True."
    )


class _Driver:
    """One connection of `stt_v2.stt.SpeechStream`, without the sockets or the transcript.

    The predictor receives the same calls, with the same scorer and profile, as inside
    the plugin's `TurnMachine`, and the driver sends the flushes the machine would send.
    Of the machine's flush protocol it keeps what changes the predictor's input: the
    flushes themselves (the scorer reads every later step through its post-flush
    weights) and the moment a committed turn closes (the predictor stays COMMITTED, deaf
    to the speaker, until then). There are no manual flushes and a single connection.
    """

    def __init__(
        self, plugin: _Plugin, eagerness: str, language: str, *, acoustic: bool = True
    ) -> None:
        # `_Settings.__post_init__`: the presets of the bundled weight set for the
        # language when there is one, the fallback's presets otherwise.
        self._plugin = plugin
        self._eagerness = eagerness
        self.language = language
        self._acoustic = acoustic
        self._weights = plugin.scorer.DEFAULT_WEIGHTS
        self._fallback_profile = plugin.profiles.FALLBACK_PRESETS.profile(
            eagerness, {}, weights=None
        )
        loaded = _weight_set_for(plugin, language)
        self.profile = (
            loaded.presets.profile(eagerness, {}, weights=self._weights)
            if loaded is not None
            else self._fallback_profile
        )
        # `SpeechStream.__init__`: the fallback scorer until `ready` names the model.
        fallback = plugin.scorer.FallbackScorer()
        self.predictor = plugin.predictor.EndOfTurnPredictor(self._profile_for(fallback), fallback)
        self.closing = False
        self.ready: Any = None
        self.scorer_name = fallback.name
        self.malformed = 0
        # `TurnMachine`'s flush state
        self._next_flush_id = 1
        self._pause_flush: int | None = None
        """The flush sent in the current pause (eager, or at the commit)."""
        self._pause_flush_answered = False
        self._next_turn_heard = False
        """A word of the next turn arrived while COMMITTED."""
        self.acoustic_model: Any = None
        """`SpeechStream._acoustic`: the scorer's acoustic model, when it runs."""
        self.tail = plugin.acoustic.AudioTail() if plugin.acoustic.runtime_available() else None
        """`SpeechStream._tail`: the connection's audio and the acoustic trigger."""

    def _profile_for(self, scorer: Any) -> Any:
        """`_Settings.profile_for`."""
        if isinstance(scorer, self._plugin.scorer.LearnedScorer):
            return scorer.presets.profile(self._eagerness, {}, weights=self._weights)
        return self._fallback_profile

    async def on_audio_sent(self, pcm: bytes) -> None:
        """`SpeechStream._send_audio` after a frame went out: the trigger's events, with
        each score computed before the next frame is sent, so it is in before the steps
        that follow it (audio runs `LOCKSTEP_LEAD` ahead of them)."""
        if self.tail is None:
            return
        events = self.tail.push(pcm)
        model = self.acoustic_model
        if model is None:
            return
        acoustic = self._plugin.acoustic
        for event in events:
            if isinstance(event, acoustic.SilenceEnded):
                self.predictor.on_acoustic(None, event.time)
                continue
            self.predictor.on_acoustic_request(event.time)
            score = await asyncio.to_thread(model.score, event.audio)
            self.predictor.on_acoustic(score, event.time)

    def setup(self) -> dict[str, Any]:
        """`SpeechStream._connect_ws`, with the plugin's defaults for every other option."""
        return _setup_message(self.profile.delay_in_frames, self.language)

    def on_message(self, data: dict[str, Any]) -> tuple[Any, Any, list[int]]:
        """`SpeechStream._recv_loop` for one message.

        Returns:
            The parsed signal, the predictor's decision (or None) and the ids of the
            flushes to send, in order.

        Raises:
            RuntimeError: The server reported an error.
        """
        signals = self._plugin.signals
        try:
            sig = signals.parse(data)
        except ValueError:
            self.malformed += 1
            return None, None, []
        if sig is None or isinstance(sig, signals.ServerLog):
            return sig, None, []
        if isinstance(sig, signals.Ready):
            self._install_scorer(sig)
        if self.closing and isinstance(sig, signals.Step):
            # the plugin makes no turn decision while draining after end_of_stream
            return sig, None, []
        if isinstance(sig, signals.ServerError):
            raise RuntimeError(f"Gradium error: {sig.message} (code {sig.code})")
        if isinstance(sig, signals.EndOfStream):
            return sig, None, []
        return (sig, *self.on_signal(sig))

    def on_signal(self, sig: Any) -> tuple[Any, list[int]]:
        """`TurnMachine.on_signal`, reduced to the predictor and its flushes."""
        signals = self._plugin.signals
        predictor = self._plugin.predictor
        states = predictor.TurnState
        p = self.predictor
        flushes: list[int] = []
        decision = None
        if isinstance(sig, signals.Step):
            if p.state is states.COMMITTED:
                p.on_step(sig)
                if sig.audio_time - p.commit_time + predictor.TIME_EPSILON >= (
                    self._plugin.machine.FLUSH_REPLY_TIMEOUT
                ):
                    self._close_turn()  # the flush reply never came
                return None, flushes
            decision = p.on_step(sig)
            if isinstance(decision, (predictor.Paused, predictor.Resumed)):
                self._pause_flush = None
                self._pause_flush_answered = False
            elif isinstance(decision, predictor.Eager):
                self._pause_flush = self._send_flush(flushes)
                self._pause_flush_answered = False
            elif isinstance(decision, predictor.EndOfTurn):
                if self._pause_flush is None:
                    self._pause_flush = self._send_flush(flushes)
                    self._pause_flush_answered = False
                elif self._pause_flush_answered:
                    self._close_turn()  # the eager flush already returned the words
        elif isinstance(sig, signals.Word):
            if (
                p.state is states.COMMITTED
                and sig.text.strip()
                and sig.start_time >= p.commit_time
            ):
                # speech of the next turn, heard while the committed one awaits its flush
                self._next_turn_heard = True
            decision = p.on_word(sig)
            if isinstance(decision, predictor.Resumed):
                self._pause_flush = None
                self._pause_flush_answered = False
        elif isinstance(sig, signals.Flushed):
            # replies come in order: this one answers every older flush
            pause_flush = self._pause_flush
            if (
                pause_flush is not None
                and pause_flush <= sig.flush_id
                and not self._pause_flush_answered
            ):
                self._pause_flush_answered = True
                if p.state is states.COMMITTED:
                    self._close_turn()
        elif isinstance(sig, signals.Ready):
            # a single connection: only the scorer's window restarts
            p.reset(keep_turn=True)
        return decision, flushes

    def _send_flush(self, flushes: list[int]) -> int:
        flush_id = self._next_flush_id
        self._next_flush_id += 1
        self.predictor.on_flush_sent()
        flushes.append(flush_id)
        return flush_id

    def _close_turn(self) -> None:
        self.predictor.on_turn_closed(next_turn_started=self._next_turn_heard)
        self._next_turn_heard = False
        self._pause_flush = None
        self._pause_flush_answered = False

    def _install_scorer(self, ready: Any) -> None:
        """`SpeechStream._install_scorer`: the scorer for the connection's language and
        the server's model and delay, with its acoustic model when it runs."""
        scorer, self.acoustic_model = _load_scorer(
            self._plugin, self._weights, self.language, ready, self._acoustic
        )
        self.predictor.set_scorer(scorer)
        self.predictor.profile = self._profile_for(scorer)
        self.ready = ready
        self.scorer_name = scorer.name


def _load_scorer(
    plugin: _Plugin, weights: Any, language: str, ready: Any, acoustic: bool
) -> tuple[Any, Any]:
    """`stt_v2.stt._load_scorer`: the scorer, and its acoustic model when it has one that
    runs (otherwise the weights' format 1 trees). Without `acoustic`, the plugin as it
    runs without the `acoustic` extra."""
    scorer = plugin.scorer.load_scorer(
        weights,
        language=language,
        model=ready.model,
        delay_in_frames=ready.delay_in_frames,
        acoustic=acoustic,
    )
    if not acoustic or not isinstance(scorer, plugin.scorer.LearnedScorer) or scorer.acoustic is None:
        return scorer, None
    model = plugin.acoustic.load_model(scorer.acoustic)
    if model is None:
        return plugin.scorer.LearnedScorer(scorer.weights), None
    return scorer, model


def _turn_acoustic(plugin: _Plugin, pcm: bytes, model: Any) -> list[tuple[float, float | None]]:
    """The turn's acoustic events, scored, as the plugin produces them while sending it."""
    tail = plugin.acoustic.AudioTail()
    out: list[tuple[float, float | None]] = []
    for i in range(0, len(pcm), FRAME_BYTES):
        for event in tail.push(pcm[i : i + FRAME_BYTES]):
            is_fire = isinstance(event, plugin.acoustic.Silence)
            out.append((event.time, model.score(event.audio) if is_fire else None))
    return out


def _setup_message(delay_in_frames: int, language: str) -> dict[str, Any]:
    """`SpeechStream._connect_ws`, with the plugin's defaults for every other option."""
    return {
        "type": "setup",
        "model_name": "default",
        "input_format": "pcm",
        "json_config": {"delay_in_frames": delay_in_frames, "language": language},
    }


class GradiumSttV2Adapter:
    """Gradium `STTv2` at one eagerness preset; see the module docstring."""

    eagerness = "balanced"
    acoustic = True

    def __init__(
        self,
        *,
        eagerness: str | None = None,
        concurrency: int = DEFAULT_CONCURRENCY,
        url: str = GRADIUM_STT_URL,
        lead: float = LOCKSTEP_LEAD,
        allow_fallback: bool = False,
    ) -> None:
        """
        Args:
            allow_fallback: Score turns on which the plugin fell back to `min(p2, p3)`
                although its weights cover the language (weights unusable, or trained
                for another server model or delay). Off by default: the plugin falls
                back silently, and a run would publish fallback numbers under the STTv2
                name. A language the weights leave out always runs the fallback, as in
                the plugin.
        """
        if eagerness is not None:
            self.eagerness = eagerness
        if self.eagerness not in ("responsive", "balanced", "prudent"):
            raise ValueError(f"unknown eagerness {self.eagerness!r}")
        if concurrency <= 0:
            raise ValueError("concurrency must be positive")
        if lead < STEP_S:
            raise ValueError(f"lead must be at least one step ({STEP_S} s)")
        self.concurrency = int(concurrency)
        self.url = str(url)
        self.lead = float(lead)
        self.allow_fallback = bool(allow_fallback)
        self.model = "default"
        suffix = "" if self.acoustic else ", no acoustic model"
        self.display_name = f"Gradium STTv2 ({self.eagerness}{suffix})"

    @property
    def adapter_id(self) -> str:
        return f"gradium/stt-v2/{self.eagerness}" + ("" if self.acoustic else "-no-acoustic")

    def supports_language(self, lang_code: str) -> bool:
        return supports_any_benchmark_language(lang_code)

    async def predict_turn(
        self,
        row: dict[str, Any],
        *,
        inference_interval: float = DEFAULT_INFERENCE_INTERVAL,
    ) -> dict[str, Any]:
        plugin = _plugin()
        api_key = resolve_api_key("GRADIUM_API_KEY")
        pcm, audio_sec = prepare_pcm16_audio(row, sample_rate=SAMPLE_RATE)
        language = language_hint(row_language(row))
        driver = _Driver(plugin, self.eagerness, language, acoustic=self.acoustic)
        timeline = _Timeline()
        headers = {"x-api-key": api_key, "x-api-source": API_SOURCE}
        async with aiohttp.ClientSession() as http:
            async with http.ws_connect(self.url, headers=headers, heartbeat=None) as ws:
                await ws.send_str(json.dumps(driver.setup()))
                budget = TURN_TIMEOUT_BASE_S + TURN_TIMEOUT_PER_AUDIO_S * audio_sec
                try:
                    await asyncio.wait_for(
                        _lockstep(ws, pcm, driver, timeline, lead=self.lead), budget
                    )
                except asyncio.TimeoutError as exc:
                    raise RuntimeError(
                        f"Gradium session for row {row['id']!r} made no progress for "
                        f"{budget:.0f} s (last step at {timeline.last_step:.2f} s of "
                        f"{audio_sec:.2f} s)."
                    ) from exc

        if driver.ready is None:
            raise RuntimeError(f"Gradium sent no `ready` for row {row['id']!r}.")
        _check_scorer(
            plugin,
            driver.predictor.scorer,
            driver.ready,
            language,
            row["id"],
            self.allow_fallback,
            self.acoustic,
        )
        session = {
            "event": "Session",
            "timestamp": 0.0,
            "detail": json.dumps(
                {
                    "plugin_revision": plugin.revision,
                    "scorer": driver.scorer_name,
                    "server_model": driver.ready.model,
                    "delay_in_frames": driver.ready.delay_in_frames,
                    "language_hint": language,
                    "eagerness": self.eagerness,
                    "acoustic": driver.acoustic_model is not None,
                    "lead": self.lead,
                    "malformed_messages": driver.malformed,
                },
                sort_keys=True,
            ),
        }
        return {
            "id": row["id"],
            "audio_sec": audio_sec,
            "events": [session, *timeline.events],
            "prediction_rows": build_decision_prediction_rows(
                row, timeline.commit_times, inference_interval=inference_interval
            ),
        }


class GradiumSttV2ResponsiveAdapter(GradiumSttV2Adapter):
    eagerness = "responsive"


class GradiumSttV2PrudentAdapter(GradiumSttV2Adapter):
    eagerness = "prudent"


class GradiumSttV2NoAcousticAdapter(GradiumSttV2Adapter):
    """`GradiumSttV2Adapter` without the acoustic model: the reference for its gain."""

    acoustic = False


class GradiumSttV2ScorerAdapter:
    """The `STTv2` end-of-turn score itself, as `p_eot`, swept by the bench.

    The presets turn the score into one operating point each; this entry shows the whole
    trade-off the score offers, measured like every other score-valued adapter. It is the
    ceiling of the shipped plugin, not what it does: no state machine, no flush.

    The stream is the one the weights were trained on (`tools/eot/collect.py --mode
    passive`): all audio sent at once, never flushed, every step scored by the bundled
    weight set for the row's language (the `passive` trees, as no flush is sent). A grid
    point takes the score of the last step at or before it, as in `tools/eot/train.py`.
    A language the weights leave out is scored by the plugin's `min(p2, p3)` fallback.
    With the acoustic model, each acoustic score reaches the scorer before the first step
    at or after the audio it describes, as in the plugin's training tools
    (`tools/eot/common.AcousticFeed`).
    """

    model = "default"
    display_name = "Gradium STTv2 scorer"
    acoustic = True

    def __init__(
        self,
        *,
        concurrency: int = DEFAULT_CONCURRENCY,
        url: str = GRADIUM_STT_URL,
        allow_fallback: bool = False,
    ) -> None:
        """
        Args:
            allow_fallback: As for `GradiumSttV2Adapter`.
        """
        if concurrency <= 0:
            raise ValueError("concurrency must be positive")
        self.concurrency = int(concurrency)
        self.url = str(url)
        self.allow_fallback = bool(allow_fallback)

    @property
    def adapter_id(self) -> str:
        return "gradium/stt-v2/scorer" + ("" if self.acoustic else "-no-acoustic")

    def supports_language(self, lang_code: str) -> bool:
        return supports_any_benchmark_language(lang_code)

    async def predict_turn(
        self,
        row: dict[str, Any],
        *,
        inference_interval: float = DEFAULT_INFERENCE_INTERVAL,
    ) -> dict[str, Any]:
        plugin = _plugin()
        api_key = resolve_api_key("GRADIUM_API_KEY")
        pcm, audio_sec = prepare_pcm16_audio(row, sample_rate=SAMPLE_RATE)
        language = language_hint(row_language(row))
        stream = _PassiveScores(plugin, language, pcm, acoustic=self.acoustic)
        headers = {"x-api-key": api_key, "x-api-source": API_SOURCE}
        async with aiohttp.ClientSession() as http:
            async with http.ws_connect(self.url, headers=headers, heartbeat=None) as ws:
                await ws.send_str(json.dumps(_setup_message(stream.delay_in_frames, language)))
                budget = TURN_TIMEOUT_BASE_S + TURN_TIMEOUT_PER_AUDIO_S * audio_sec
                try:
                    await asyncio.wait_for(stream.run(ws, pcm), budget)
                except asyncio.TimeoutError as exc:
                    last = stream.times[-1] if stream.times else 0.0
                    raise RuntimeError(
                        f"Gradium session for row {row['id']!r} made no progress for "
                        f"{budget:.0f} s (last step at {last:.2f} s of {audio_sec:.2f} s)."
                    ) from exc

        if stream.ready is None or stream.scorer is None:
            raise RuntimeError(f"Gradium sent no `ready` for row {row['id']!r}.")
        _check_scorer(
            plugin,
            stream.scorer,
            stream.ready,
            language,
            row["id"],
            self.allow_fallback,
            self.acoustic,
        )
        session = {
            "event": "Session",
            "timestamp": 0.0,
            "detail": json.dumps(
                {
                    "plugin_revision": plugin.revision,
                    "scorer": stream.scorer.name,
                    "acoustic": stream.acoustic_model is not None,
                    "server_model": stream.ready.model,
                    "delay_in_frames": stream.ready.delay_in_frames,
                    "language_hint": language,
                    "malformed_messages": stream.malformed,
                },
                sort_keys=True,
            ),
        }
        steps = [
            {"event": "Step", "timestamp": t, "score": score}
            for t, score in zip(stream.times, stream.scores)
        ]
        return {
            "id": row["id"],
            "audio_sec": audio_sec,
            "events": [session, *steps],
            "prediction_rows": build_score_prediction_rows(
                row, stream.times, stream.scores, inference_interval=inference_interval
            ),
        }


class GradiumSttV2ScorerNoAcousticAdapter(GradiumSttV2ScorerAdapter):
    """`GradiumSttV2ScorerAdapter` without the acoustic model: the reference for its gain."""

    display_name = "Gradium STTv2 scorer (no acoustic model)"
    acoustic = False


class _PassiveScores:
    """One unflushed stream, every step scored as `tools/eot/common.Driver` does."""

    def __init__(
        self, plugin: _Plugin, language: str, pcm: bytes = b"", *, acoustic: bool = True
    ) -> None:
        self._plugin = plugin
        self._language = language
        self._pcm = pcm
        self._use_acoustic = acoustic
        self.acoustic_model: Any = None
        self._acoustic: list[tuple[float, float | None]] = []
        loaded = _weight_set_for(plugin, language)
        fallback = plugin.profiles.FALLBACK_PRESETS
        self.delay_in_frames = (loaded.presets if loaded is not None else fallback).delay_in_frames
        self.ready: Any = None
        self.scorer: Any = None
        self.times: list[float] = []
        self.scores: list[float] = []
        self.malformed = 0

    async def run(self, ws: aiohttp.ClientWebSocketResponse, pcm: bytes) -> None:
        for i in range(0, len(pcm), FRAME_BYTES):
            audio = base64.b64encode(pcm[i : i + FRAME_BYTES]).decode("ascii")
            await ws.send_str(json.dumps({"type": "audio", "audio": audio}))
        await ws.send_str(json.dumps({"type": "end_of_stream"}))
        signals = self._plugin.signals
        audio_time = 0.0
        while True:
            msg = await ws.receive(timeout=RECV_TIMEOUT_S)
            if msg.type != aiohttp.WSMsgType.TEXT:
                raise RuntimeError(
                    f"Gradium closed the socket early ({msg.type!r}, code {ws.close_code})."
                )
            try:
                data = json.loads(msg.data)
                if not isinstance(data, dict):
                    raise ValueError("not a JSON object")
                sig = signals.parse(data)
            except ValueError:  # undecodable, or a malformed known message: the plugin skips it
                self.malformed += 1
                continue
            if isinstance(sig, signals.EndOfStream):
                return
            if isinstance(sig, signals.ServerError):
                raise RuntimeError(f"Gradium error: {sig.message} (code {sig.code})")
            if isinstance(sig, signals.Ready):
                self.ready = sig
                self.scorer, self.acoustic_model = _load_scorer(
                    self._plugin,
                    self._plugin.scorer.DEFAULT_WEIGHTS,
                    self._language,
                    sig,
                    self._use_acoustic,
                )
                if self.acoustic_model is not None:
                    self._acoustic = await asyncio.to_thread(
                        _turn_acoustic, self._plugin, self._pcm, self.acoustic_model
                    )
            elif self.scorer is None:
                continue  # nothing is scored before `ready` names the model
            elif isinstance(sig, signals.Step):
                audio_time = sig.audio_time
                tolerance = self._plugin.scorer.ACOUSTIC_TIME_TOLERANCE
                while self._acoustic and self._acoustic[0][0] <= audio_time + tolerance:
                    when, score = self._acoustic.pop(0)
                    self.scorer.on_acoustic(score, when)
                self.times.append(_audio_time(audio_time))
                self.scores.append(float(self.scorer.on_step(sig)))
            elif isinstance(sig, signals.Word):
                self.scorer.on_word(sig, audio_time)


class _Timeline:
    """What the predictor saw and decided, in its audio time, for events.parquet."""

    def __init__(self) -> None:
        self.events: list[dict[str, Any]] = []
        self.commit_times: list[float] = []
        """Audio times of the steps at which the predictor ended a turn."""
        self.last_step = 0.0

    def decision(self, driver: _Driver, decision: Any) -> None:
        t = _audio_time(driver.predictor.audio_time)
        if isinstance(decision, driver._plugin.predictor.EndOfTurn):
            self.commit_times.append(t)
        self.events.append(
            {
                "event": type(decision).__name__,
                "timestamp": t,
                "state": driver.predictor.state.value,
                "detail": json.dumps(
                    {"time": round(decision.time, 6), "score": driver.predictor.last_score}
                ),
            }
        )

    def step(self, driver: _Driver, audio_time: float) -> None:
        self.last_step = audio_time
        self.events.append(
            {
                "event": "Step",
                "timestamp": audio_time,
                "score": driver.predictor.last_score,
                "state": driver.predictor.state.value,
            }
        )

    def send_flush(self, driver: _Driver, flush_id: int) -> None:
        self.events.append(
            {
                "event": "SendFlush",
                "timestamp": _audio_time(driver.predictor.audio_time),
                "state": driver.predictor.state.value,
                "detail": json.dumps({"flush_id": flush_id}),
            }
        )

    def flush_reply(self, driver: _Driver, flush_id: int, round_trip_s: float) -> None:
        self.events.append(
            {
                "event": "FlushReply",
                "timestamp": _audio_time(driver.predictor.audio_time),
                "state": driver.predictor.state.value,
                "detail": json.dumps(
                    {"flush_id": flush_id, "round_trip_s": round(round_trip_s, 6)}
                ),
            }
        )


async def _lockstep(
    ws: aiohttp.ClientWebSocketResponse,
    pcm: bytes,
    driver: _Driver,
    timeline: _Timeline,
    *,
    lead: float,
) -> None:
    """Send audio at most `lead` ahead of the last step; pause while a flush is pending.

    `end_of_stream` goes out once the server has stepped through every full frame and
    no flush is pending, so the predictor decides on all of the turn's audio, as it would
    in a live session where the user stays silent. Only the last partial frame, if any,
    is stepped after it, while the plugin no longer decides.
    """
    frames = [pcm[i : i + FRAME_BYTES] for i in range(0, len(pcm), FRAME_BYTES)]
    last_full_step = (len(pcm) // FRAME_BYTES) * STEP_S
    signals = driver._plugin.signals
    sent = 0
    audio_time = 0.0
    # pending flush id -> wall-clock time it was sent
    waiting: dict[int, float] = {}

    async def top_up() -> None:
        nonlocal sent
        while sent < len(frames) and sent * STEP_S < audio_time + lead - _EPS:
            audio = base64.b64encode(frames[sent]).decode("ascii")
            await ws.send_str(json.dumps({"type": "audio", "audio": audio}))
            await driver.on_audio_sent(frames[sent])
            sent += 1
        if (
            sent == len(frames)
            and not waiting
            and not driver.closing
            and audio_time >= last_full_step - _EPS
        ):
            driver.closing = True
            await ws.send_str(json.dumps({"type": "end_of_stream"}))

    await top_up()
    while True:
        msg = await ws.receive(timeout=RECV_TIMEOUT_S)
        if msg.type != aiohttp.WSMsgType.TEXT:
            raise RuntimeError(
                f"Gradium closed the socket early ({msg.type!r}, code {ws.close_code})."
            )
        try:
            data = json.loads(msg.data)
        except ValueError:
            data = None
        if not isinstance(data, dict):
            # the plugin logs and skips a message it cannot decode
            driver.malformed += 1
            continue
        sig, decision, flushes = driver.on_message(data)
        if isinstance(sig, signals.EndOfStream):
            return
        if isinstance(sig, signals.Step):
            audio_time = _audio_time(sig.audio_time)
            if not driver.closing:
                timeline.step(driver, audio_time)
        if isinstance(sig, signals.Flushed):
            # replies come in order: this one answers every older pending flush
            now = time.monotonic()
            for flush_id in sorted(i for i in waiting if i <= sig.flush_id):
                timeline.flush_reply(driver, flush_id, now - waiting.pop(flush_id))
        if decision is not None:
            timeline.decision(driver, decision)
        for flush_id in flushes:
            timeline.send_flush(driver, flush_id)
            waiting[flush_id] = time.monotonic()
            await ws.send_str(json.dumps({"type": "flush", "flush_id": flush_id}))
        if not waiting:
            await top_up()


def build_decision_prediction_rows(
    row: dict[str, Any],
    commit_times: list[float],
    *,
    inference_interval: float,
) -> list[dict[str, Any]]:
    """Prediction rows that are 1 from the first commit inside each silence span.

    A turn ended outside every silence span (inside annotated speech) leaves no trace
    here: the bench only scores silences. Those decisions stay in events.parquet.
    """
    rows: list[dict[str, Any]] = []
    silence_spans = row["silence_spans"]
    for span_index, span in enumerate(silence_spans):
        start = float(span["start"])
        end = float(span["end"])
        if end - start < DEFAULT_MIN_SILENCE - _EPS:
            continue
        label = span_label(silence_spans, span_index)
        fire = min(
            (t for t in commit_times if start - _EPS <= t <= end + _EPS),
            default=None,
        )
        for timestamp in _time_grid(start, end, inference_interval):
            rows.append(
                {
                    "id": row["id"],
                    "span_index": span_index,
                    "timestamp": float(timestamp),
                    "silence_dur": round(float(timestamp - start), 6),
                    "p_eot": 1.0 if fire is not None and timestamp >= fire - _EPS else 0.0,
                    "label": label,
                }
            )
    if not rows:
        raise RuntimeError(f"No prediction rows generated for row {row.get('id')!r}.")
    return rows


def build_score_prediction_rows(
    row: dict[str, Any],
    times: Sequence[float],
    scores: Sequence[float],
    *,
    inference_interval: float,
) -> list[dict[str, Any]]:
    """Prediction rows whose `p_eot` is the score of the last step at or before each point.

    A point before the first step scores 0, as in the plugin's training tools.
    """
    rows: list[dict[str, Any]] = []
    silence_spans = row["silence_spans"]
    j = -1
    for span_index, span in enumerate(silence_spans):
        start = float(span["start"])
        end = float(span["end"])
        if end - start < DEFAULT_MIN_SILENCE - _EPS:
            continue
        label = span_label(silence_spans, span_index)
        for timestamp in _time_grid(start, end, inference_interval):
            while j + 1 < len(times) and times[j + 1] <= timestamp + _EPS:
                j += 1
            rows.append(
                {
                    "id": row["id"],
                    "span_index": span_index,
                    "timestamp": float(timestamp),
                    "silence_dur": round(float(timestamp - start), 6),
                    "p_eot": float(scores[j]) if j >= 0 else 0.0,
                    "label": label,
                }
            )
    if not rows:
        raise RuntimeError(f"No prediction rows generated for row {row.get('id')!r}.")
    return rows
