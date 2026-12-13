"""Load one installation's rules, routes, models and prices from a TOML file."""

import tomllib
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Annotated, Literal

import httpx
from langchain_core.language_models import BaseChatModel
from pydantic import (
    ConfigDict,
    SecretStr,
    field_serializer,
    field_validator,
    model_validator,
)
from pydantic import Field as Constraint

from aifw.core.contracts import Contract, NonEmpty
from aifw.core.models import ModelRoute, ModelRouter, Selection
from aifw.core.usage import Price, UsageMeter, UsageSink
from aifw.documents.extraction import Reader
from aifw.documents.readers import DatalabReader
from aifw.policy import DataRule, Policy, Route, valid_country
from aifw.voice import VoiceMode, VoiceSettings

SecretName = Annotated[str, Constraint(pattern=r"^[A-Za-z_][A-Za-z0-9_]*$")]
Positive = Annotated[float, Constraint(gt=0)]


class ModelRouteSettings(Contract):
    """A model route as written in the file. `key_name` names a secret."""

    provider: NonEmpty
    service: NonEmpty
    model: NonEmpty
    key_name: SecretName | None = None
    account_id: NonEmpty | None = None
    timeout_seconds: Positive = 30


class VoiceSection(Contract):
    """Voice settings as written in the file. Each `*_key_name` names a secret."""

    mode: VoiceMode = "live"
    live_service: NonEmpty = "realtime"
    realtime_model: NonEmpty = "gpt-realtime"
    realtime_key_name: SecretName | None = None
    stt_service: NonEmpty = "sarvam-stt"
    tts_service: NonEmpty = "sarvam-tts"
    sarvam_stt_model: NonEmpty = "saaras:v4"
    sarvam_tts_model: NonEmpty = "bulbul:v3"
    sarvam_key_name: SecretName | None = None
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
    prices: Mapping[str, Price] = Constraint(
        default_factory=dict, validate_default=True
    )
    month_limit_paise: Annotated[int, Constraint(strict=True, ge=0)] | None = None

    @field_validator("prices")
    @classmethod
    def freeze_prices(cls, prices: dict[str, Price]) -> Mapping[str, Price]:
        return MappingProxyType(prices)

    @field_serializer("prices")
    def serialize_prices(self, prices: Mapping[str, Price]) -> dict[str, Price]:
        return dict(prices)

    @model_validator(mode="after")
    def consistent(self) -> "InstallationSettings":
        for key, route in self.routes.items():
            url = httpx.URL(route.endpoint)
            if (
                not url.is_absolute_url
                or url.userinfo
                or "?" in route.endpoint
                or "#" in route.endpoint
            ):
                raise ValueError("Invalid route endpoint")
            if (
                key != route.service
                or not route.countries
                or route.keeps_data_days is None
            ):
                raise ValueError("Invalid route declaration")
            if not all(map(valid_country, route.countries)):
                raise ValueError("Invalid country")
        for rule in self.rules.values():
            if not all(map(valid_country, rule.countries)):
                raise ValueError("Invalid country")
            if rule.services.difference(self.routes):
                raise ValueError("Unknown rule service")
        for model in self.models.values():
            if model.service not in self.routes:
                raise ValueError("Unknown model service")
        for selection in self.purposes.values():
            for name in (selection.primary, *selection.fallbacks):
                if name not in self.models:
                    raise ValueError("Unknown model")
        if set(self.prices).difference(self.routes):
            raise ValueError("Unknown priced service")
        if self.reader == "datalab" and "datalab" not in self.routes:
            raise ValueError("The Datalab reader needs its service route")
        if "voice" in self.model_fields_set:
            voice = self.voice
            required = (
                {"live_service"}
                if voice.mode == "live"
                else {"stt_service", "tts_service"}
            )
            for field in ("live_service", "stt_service", "tts_service"):
                if (field in required or field in voice.model_fields_set) and getattr(
                    voice, field
                ) not in self.routes:
                    raise ValueError("Unknown voice service")
            if voice.mode == "step" and "voice.reply" not in self.purposes:
                raise ValueError("Missing voice reply model")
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
        reader = readers[self.settings.reader]
        if isinstance(reader, DatalabReader) and (
            reader.policy is not self.policy
            or reader.meter is not self.meter
            or reader.service not in self.policy.routes
        ):
            raise ValueError(
                "Datalab must use the installation policy, meter and a declared route"
            )
        return reader


class ConfigurationError(ValueError):
    """A settings error safe to report without disclosing the input."""


def _read_settings(path: Path) -> InstallationSettings:
    try:
        with path.open("rb") as file:
            return InstallationSettings.model_validate(tomllib.load(file))
    except (ValueError, httpx.InvalidURL):
        pass
    raise ConfigurationError("Invalid installation settings")


def load_installation(
    path: Path,
    *,
    secrets: Mapping[str, SecretStr],
    sink: UsageSink | None = None,
    replay: Mapping[str, Callable[[], BaseChatModel]] | None = None,
) -> Installation:
    """Load a settings file. Secrets come from `secrets` by name, never the file."""
    settings = _read_settings(path)
    if settings.month_limit_paise is not None and sink is None:
        raise ConfigurationError("A monthly cap requires a usage sink")
    replay = dict(replay or {})
    if set(replay).difference(settings.models):
        raise ConfigurationError("Replay names unknown models")

    def secret(name: str | None, *, replayed: bool = False) -> SecretStr | None:
        if name is None:
            return None
        if name not in secrets and not replayed:
            raise ConfigurationError("A required secret is missing")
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
            api_key=secret(entry.key_name, replayed=name in replay),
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
            realtime_key=secret(voice.realtime_key_name),
            stt_service=voice.stt_service,
            tts_service=voice.tts_service,
            sarvam_stt_model=voice.sarvam_stt_model,
            sarvam_tts_model=voice.sarvam_tts_model,
            sarvam_key=secret(voice.sarvam_key_name),
            max_call_seconds=voice.max_call_seconds,
        ),
        meter=meter,
    )
