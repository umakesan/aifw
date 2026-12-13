"""Load one installation's rules, routes, models and prices from a TOML file."""

import tomllib
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Literal

from langchain_core.language_models import BaseChatModel
from pydantic import ConfigDict, SecretStr, model_validator
from pydantic import Field as Constraint

from aifw.core.contracts import Contract, NonEmpty
from aifw.core.models import ModelRoute, ModelRouter, Selection
from aifw.core.usage import Price, UsageMeter, UsageSink
from aifw.documents.extraction import Reader
from aifw.policy import DataRule, Policy, Route
from aifw.voice import VoiceMode, VoiceSettings

Positive = Annotated[float, Constraint(gt=0)]


class ModelRouteSettings(Contract):
    """A model route as written in the file. `key_name` names a secret."""

    provider: NonEmpty
    service: NonEmpty
    model: NonEmpty
    key_name: NonEmpty | None = None
    account_id: NonEmpty | None = None
    timeout_seconds: Positive = 30


class VoiceSection(Contract):
    """Voice settings as written in the file. Each `*_key_name` names a secret."""

    mode: VoiceMode = "live"
    live_service: NonEmpty = "realtime"
    realtime_model: NonEmpty = "gpt-realtime"
    realtime_key_name: NonEmpty | None = None
    stt_service: NonEmpty = "sarvam-stt"
    tts_service: NonEmpty = "sarvam-tts"
    sarvam_stt_model: NonEmpty = "saaras:v4"
    sarvam_tts_model: NonEmpty = "bulbul:v3"
    sarvam_key_name: NonEmpty | None = None
    max_call_seconds: Positive = 900


class InstallationSettings(Contract):
    model_config = ConfigDict(frozen=True, extra="forbid", hide_input_in_errors=True)

    product: NonEmpty
    rules: dict[str, DataRule] = Constraint(default_factory=dict)
    routes: dict[str, Route] = Constraint(default_factory=dict)
    models: dict[str, ModelRouteSettings] = Constraint(default_factory=dict)
    purposes: dict[str, Selection] = Constraint(default_factory=dict)
    reader: Literal["docling", "datalab"] = "docling"
    voice: VoiceSection = VoiceSection()
    prices: dict[str, Price] = Constraint(default_factory=dict)
    month_limit_paise: Annotated[int, Constraint(ge=0)] | None = None

    @model_validator(mode="after")
    def consistent(self) -> "InstallationSettings":
        for key, route in self.routes.items():
            if key != route.service:
                raise ValueError(f"Route {key!r} names service {route.service!r}")
            if not route.countries:
                raise ValueError(f"Route {key!r} has no countries")
            if route.keeps_data_days is None:
                raise ValueError(f"Route {key!r} has no keeps_data_days")
        for data_class, rule in self.rules.items():
            if missing := sorted(rule.services.difference(self.routes)):
                raise ValueError(
                    f"Rule {data_class!r} names services with no route: {missing}"
                )
        for name, model in self.models.items():
            if model.service not in self.routes:
                raise ValueError(
                    f"Model {name!r} names service {model.service!r}, which has no route"
                )
        for purpose, selection in self.purposes.items():
            for name in (selection.primary, *selection.fallbacks):
                if name not in self.models:
                    raise ValueError(
                        f"Purpose {purpose!r} names unknown model {name!r}"
                    )
        if unknown := sorted(set(self.prices).difference(self.routes)):
            raise ValueError(f"Prices name services with no route: {unknown}")
        return self


@dataclass(frozen=True)
class Installation:
    """The one owner of an installation's policy, model routes and meter."""

    settings: InstallationSettings
    policy: Policy
    models: ModelRouter
    voice: VoiceSettings
    meter: UsageMeter | None = None

    def reader(self, readers: Mapping[str, Reader]) -> Reader:
        if self.settings.reader not in readers:
            raise ValueError(
                f"The configured reader is unavailable: {self.settings.reader}"
            )
        return readers[self.settings.reader]


def load_installation(
    path: Path,
    *,
    secrets: Mapping[str, SecretStr],
    sink: UsageSink | None = None,
    replay: Mapping[str, Callable[[], BaseChatModel]] | None = None,
) -> Installation:
    """Load a settings file. Secrets come from `secrets` by name, never the file."""
    with path.open("rb") as file:
        settings = InstallationSettings.model_validate(tomllib.load(file))
    replay = dict(replay or {})
    if unknown := sorted(set(replay).difference(settings.models)):
        raise ValueError(f"Replay names unknown models: {unknown}")

    def secret(
        item: str, name: str | None, *, replayed: bool = False
    ) -> SecretStr | None:
        if name is None:
            return None
        if name not in secrets and not replayed:
            raise ValueError(f"{item} names secret {name!r}, which is not set")
        return secrets.get(name)

    policy = Policy(settings.routes, settings.rules)
    meter = (
        UsageMeter(settings.product, sink, settings.month_limit_paise, settings.prices)
        if sink is not None
        else None
    )
    routes = {
        name: ModelRoute(
            provider=entry.provider,
            service=entry.service,
            model=entry.model,
            api_key=secret(f"Model {name!r}", entry.key_name, replayed=name in replay),
            account_id=entry.account_id,
            timeout_seconds=entry.timeout_seconds,
        )
        for name, entry in settings.models.items()
    }
    voice = settings.voice
    return Installation(
        settings=settings,
        policy=policy,
        models=ModelRouter(policy, routes, settings.purposes, replay, meter),
        voice=VoiceSettings(
            mode=voice.mode,
            live_service=voice.live_service,
            realtime_model=voice.realtime_model,
            realtime_key=secret("Voice", voice.realtime_key_name),
            stt_service=voice.stt_service,
            tts_service=voice.tts_service,
            sarvam_stt_model=voice.sarvam_stt_model,
            sarvam_tts_model=voice.sarvam_tts_model,
            sarvam_key=secret("Voice", voice.sarvam_key_name),
            max_call_seconds=voice.max_call_seconds,
        ),
        meter=meter,
    )
