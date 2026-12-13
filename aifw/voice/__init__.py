"""A product-owned Pipecat call and its source-located notes."""

from contextlib import AsyncExitStack
from dataclasses import dataclass, field
from typing import Generic, Literal, TypeVar

from pydantic import BaseModel, SecretStr

from aifw.core.contracts import CallMoment, Contract
from aifw.core.models import ModelRouter
from aifw.documents import DocumentType, Draft, SourceRef, extract
from aifw.policy import Denied, Policy, PolicyDenied

F = TypeVar("F", bound=BaseModel)
VoiceMode = Literal["live", "step"]
VoiceLanguage = Literal["kn-IN", "ta-IN", "en-IN"]
Speaker = Literal["caller", "assistant"]


@dataclass(frozen=True)
class CallPlan(Generic[F]):
    language: VoiceLanguage
    goals: DocumentType[F]
    instructions: str


@dataclass(frozen=True)
class PhoneLine:
    websocket: object = field(repr=False)
    session_id: str
    stream_id: str
    peer_endpoint: str
    service: str = "exotel"


@dataclass(frozen=True)
class VoiceSettings:
    mode: VoiceMode = "live"
    live_service: str = "realtime"
    realtime_model: str = "gpt-realtime"
    realtime_key: SecretStr | None = None
    stt_service: str = "sarvam-stt"
    tts_service: str = "sarvam-tts"
    sarvam_key: SecretStr | None = None
    max_call_seconds: float = 900
    sarvam_stt_model: str = field(default="saaras:v4", kw_only=True)
    sarvam_tts_model: str = field(default="bulbul:v3", kw_only=True)


class Turn(Contract):
    speaker: Speaker
    start_ms: int
    end_ms: int
    text: str


class CallRecord(Contract):
    session_id: str
    mode: VoiceMode
    turns: tuple[Turn, ...] = ()
    ended: Literal["goodbye", "caller_hung_up", "failed"]


class VoiceSession(Generic[F]):
    def __init__(
        self,
        line: PhoneLine,
        plan: CallPlan[F],
        policy: Policy,
        models: ModelRouter,
        settings: VoiceSettings = VoiceSettings(),
    ):
        if settings.mode not in {"live", "step"} or settings.max_call_seconds <= 0:
            raise ValueError("Invalid Voice mode or call limit")
        if models.policy is not policy:
            raise ValueError("Voice replies must use the session's installation policy")
        self.line = line
        self.plan = plan
        self.policy = policy
        self.models = models
        self.settings = settings

    def make_authorizer(self, service: str, data_class: str):
        route = self.policy.routes.get(service)
        if route is None:
            raise PolicyDenied(Denied(service, "unknown_service"))

        def authorize(endpoint: str = route.endpoint) -> None:
            self.policy.authorize(service, data_class, endpoint)

        authorize()
        return route.endpoint, authorize

    def check_routes(self) -> None:
        self.policy.authorize(self.line.service, "call_audio", self.line.peer_endpoint)
        if self.settings.mode == "live":
            self.make_authorizer(self.settings.live_service, "call_audio")
        else:
            self.make_authorizer(self.settings.stt_service, "call_audio")
            self.make_authorizer(self.settings.tts_service, "call_text")
            selection = self.models.purposes["voice.reply"]
            model = self.models.models[selection.primary]
            self.make_authorizer(model.service, "call_text")

    async def run(self) -> CallRecord:
        """Check every route and meter each paid voice service before connecting."""
        self.check_routes()
        services = (
            {"voice.live": self.settings.live_service}
            if self.settings.mode == "live"
            else {
                "voice.stt": self.settings.stt_service,
                "voice.tts": self.settings.tts_service,
            }
        )
        async with AsyncExitStack() as metered:
            usage = {}
            if self.models.meter is not None:
                for part, service in services.items():
                    usage[part] = await metered.enter_async_context(
                        self.models.meter.ameasure(part, service)
                    )
            from aifw.voice.pipecat_pipeline import run_call

            # Media reaches the paid services once the call connects.
            for report in usage.values():
                report.reply(None)
            record = await run_call(self, usage)
            if record.ended == "failed":
                for report in usage.values():
                    report.failed = True
            return record


def call_notes(record: CallRecord, plan: CallPlan[F], models: ModelRouter) -> Draft[F]:
    class Transcript:
        def read(self, source: SourceRef) -> tuple[CallMoment, ...]:
            return tuple(
                CallMoment(
                    session_id=source.reference,
                    start_ms=turn.start_ms,
                    end_ms=turn.end_ms,
                    quote=turn.text,
                )
                for turn in record.turns
                if turn.text.strip() and turn.end_ms > turn.start_ms
            )

    source = SourceRef(record.session_id, "text/plain", "call_text", b"")
    return extract(source, plan.goals, Transcript(), models, purpose="voice.notes")
