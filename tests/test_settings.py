"""An installation comes from one settings file and refuses unsafe settings."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from pydantic import BaseModel, SecretStr

from examples.replay import recorded
from quest_framework.core.settings import load_installation
from quest_framework.core.usage import Price
from quest_framework.documents.readers import DatalabReader
from quest_framework.policy import DataRule, Denied, Route, admit

DATALAB_ROUTE = """
[routes.datalab]
service = "datalab"
endpoint = "https://synthetic-datalab.invalid/api/v1"
countries = ["IN"]
keeps_data_days = 0
"""
BASE = """
product = "synthetic-bank"

[rules.bank_statement]
services = ["gemini"]
countries = ["IN"]
max_keep_days = 0

[routes.gemini]
service = "gemini"
endpoint = "https://synthetic-gemini.invalid/v1beta"
countries = ["IN"]
keeps_data_days = 0

[models.reader]
provider = "google_genai"
service = "gemini"
model = "gemini-synthetic-flash"
key_name = "GEMINI_API_KEY"

[purposes."documents.extract"]
primary = "reader"

[prices.gemini]
input_paise_per_thousand = 0
output_paise_per_thousand = 0
upper_paise = 7
"""
KEYS = {"GEMINI_API_KEY": SecretStr("made-up-gemini-key")}
LEAKED = "made-up-literal-secret"

LITERAL_SECRETS = {
    "models.leaky.api_key": f"""
[models.leaky]
provider = "openai"
service = "gemini"
model = "made-up"
api_key = "{LEAKED}"
""",
    "routes.leaky.api_key": f"""
[routes.leaky]
service = "leaky"
endpoint = "https://synthetic-leaky.invalid"
countries = ["IN"]
keeps_data_days = 0
api_key = "{LEAKED}"
""",
    "voice.sarvam_key": f"""
[voice]
sarvam_key = "{LEAKED}"
""",
}

REFUSED = {
    "Route 'other' names service 'gemini'": """
[routes.other]
service = "gemini"
endpoint = "https://synthetic-gemini.invalid/v1beta"
countries = ["IN"]
keeps_data_days = 0
""",
    "Route 'datalab' has no countries": """
[routes.datalab]
service = "datalab"
endpoint = "https://synthetic-datalab.invalid/api/v1"
keeps_data_days = 0
""",
    "Route 'datalab' has no keeps_data_days": """
[routes.datalab]
service = "datalab"
endpoint = "https://synthetic-datalab.invalid/api/v1"
countries = ["IN"]
""",
    "Rule 'invoice' names services with no route: ['datalab']": """
[rules.invoice]
services = ["datalab"]
countries = ["IN"]
max_keep_days = 0
""",
    "Model 'backup' names service 'claude', which has no route": """
[models.backup]
provider = "anthropic"
service = "claude"
model = "claude-synthetic"
""",
    "Purpose 'knowledge.answer' names unknown model 'missing'": """
[purposes."knowledge.answer"]
primary = "reader"
fallbacks = ["missing"]
""",
    "Prices name services with no route: ['claude']": """
[prices.claude]
input_paise_per_thousand = 0
output_paise_per_thousand = 0
upper_paise = 0
""",
}


class Total(BaseModel):
    total: str


class RecordingSink:
    def __init__(self):
        self.reserved: list[tuple[str, int, int | None]] = []

    def reserve(self, key, product, month, upper_paise, limit_paise) -> bool:
        self.reserved.append((product, upper_paise, limit_paise))
        return True

    def finish(self, key, month, usage) -> None:
        pass


class InstallationSettingsTest(unittest.TestCase):
    def load(
        self, tables: str = "", *, top: str = "", base=BASE, secrets=KEYS, **options
    ):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "installation.toml"
            path.write_text(top + base + tables, encoding="utf-8")
            return load_installation(path, secrets=secrets, **options)

    def test_prices_and_limit_reach_the_metered_model_call(self):
        sink = RecordingSink()
        replay = {"reader": recorded(Total, {"total": "840"})}
        installation = self.load(
            top="month_limit_paise = 500\n", secrets={}, sink=sink, replay=replay
        )
        answer = installation.models.structured(
            "documents.extract", "bank_statement", Total
        ).invoke("made-up statement")
        self.assertEqual(answer, Total(total="840"))
        self.assertEqual(sink.reserved, [("synthetic-bank", 7, 500)])
        self.assertIsNone(self.load().meter)

    def test_cap_requires_a_sink_even_at_zero(self):
        for limit in (0, 500):
            with self.subTest(limit=limit), self.assertRaises(ValueError):
                self.load(top=f"month_limit_paise = {limit}\n")

    def test_selected_datalab_reader_needs_its_route(self):
        unrouted = self.load(top='reader = "datalab"\n')
        with self.assertRaises(ValueError):
            unrouted.reader({"datalab": DatalabReader(unrouted.policy)})
        alias = DATALAB_ROUTE.replace("datalab", "invoice-ocr")
        owner = self.load(alias, top='reader = "datalab"\n')
        reader = DatalabReader(owner.policy, service="invoice-ocr")
        self.assertIs(owner.reader({"datalab": reader}), reader)

    def test_reader_rejects_foreign_policy_or_meter(self):
        owner = self.load(
            DATALAB_ROUTE, top='reader = "datalab"\n', sink=RecordingSink()
        )
        other = self.load(sink=RecordingSink())
        for policy, meter in (
            (other.policy, owner.meter),
            (owner.policy, None),
            (owner.policy, other.meter),
        ):
            with self.subTest(), self.assertRaises(ValueError):
                owner.reader({"datalab": DatalabReader(policy, meter=meter)})
        reader = DatalabReader(owner.policy, meter=owner.meter)
        self.assertIs(owner.reader({"datalab": reader}), reader)

    def test_price_snapshot_is_shared_and_read_only(self):
        owner = self.load(sink=RecordingSink())
        self.assertIs(owner.meter.prices, owner.settings.prices)
        with self.assertRaises(TypeError):
            owner.settings.prices["gemini"] = Price(0, 0, 0)
        self.assertEqual(owner.meter.prices["gemini"].upper_paise, 7)

    def test_endpoint_cannot_supply_credentials(self):
        for endpoint in (
            "https://user:made-up@host.invalid",
            "https://host.invalid/v1?key=made-up",
            "wss://host.invalid/#made-up",
            "relative",
        ):
            with self.subTest(endpoint=endpoint), self.assertRaises(ValueError):
                self.load(
                    base=BASE.replace(
                        "https://synthetic-gemini.invalid/v1beta", endpoint
                    )
                )

    def test_strict_countries_and_retention(self):
        for old, bad in (
            ('["IN"]', '["I1"]'),
            ('["IN"]', '["ÅB"]'),
            ("keeps_data_days = 0", "keeps_data_days = true"),
            ("max_keep_days = 0", "max_keep_days = false"),
            ("max_keep_days = 0", 'max_keep_days = "1"'),
        ):
            with self.subTest(value=bad), self.assertRaises(ValueError):
                self.load(base=BASE.replace(old, bad))
        self.load(base=BASE.replace('["IN"]', '["local", "global", "US"]'))
        route = Route(
            service="s",
            endpoint="https://host.invalid",
            countries={"I1"},
            keeps_data_days=0,
        )
        rule = DataRule(services={"s"}, countries={"I1"}, max_keep_days=0)
        self.assertEqual(
            admit(route, "test", {"test": rule}), Denied("s", "unknown_country")
        )

    def test_voice_needs_routes_and_step_reply(self):
        for voice in (
            'live_service = "realtiem"',
            'mode = "step"',
            'mode = "step"\nstt_service = "gemini"\ntts_service = "gemini"',
        ):
            with self.subTest(voice=voice), self.assertRaises(ValueError):
                self.load("[voice]\n" + voice)

    def test_secret_names_are_identifiers_and_load_errors_have_no_input(self):
        for name, secrets in (
            (LEAKED, {LEAKED: SecretStr("fake")}),
            ("SYNTHETIC_SECRET", {}),
        ):
            with self.subTest():
                with self.assertRaises(ValueError) as refused:
                    self.load(
                        base=BASE.replace("GEMINI_API_KEY", name), secrets=secrets
                    )
                self.assertNotIn(name, str(refused.exception))
        with self.assertRaises(ValueError):
            self.load(
                '[voice]\nlive_service="gemini"\nrealtime_key_name="bad-name"',
                secrets={**KEYS, "bad-name": SecretStr("fake")},
            )

    def test_voice_settings_resolve_their_named_secret(self):
        voice = self.load(
            """
[voice]
mode = "step"
stt_service = "gemini"
tts_service = "gemini"
sarvam_key_name = "SARVAM_API_KEY"

[purposes."voice.reply"]
primary = "reader"
""",
            secrets={**KEYS, "SARVAM_API_KEY": SecretStr("made-up-sarvam-key")},
        ).voice
        self.assertEqual(voice.mode, "step")
        self.assertEqual(voice.sarvam_key, SecretStr("made-up-sarvam-key"))
        self.assertIsNone(voice.realtime_key)

    def test_reader_comes_from_the_setting(self):
        readers = {"docling": object(), "datalab": object()}
        self.assertIs(self.load().reader(readers), readers["docling"])
        datalab = self.load(DATALAB_ROUTE, top='reader = "datalab"\n')
        self.assertIs(datalab.reader(readers), readers["datalab"])
        with self.assertRaisesRegex(ValueError, "datalab"):
            datalab.reader({"docling": readers["docling"]})

    def test_secrets_never_come_from_the_file(self):
        for item, tables in LITERAL_SECRETS.items():
            with self.subTest(item), self.assertRaises(ValueError) as refused:
                self.load(tables)
            error = refused.exception
            self.assertNotIn(LEAKED, repr(error))
            self.assertFalse(hasattr(error, "errors"))
            self.assertFalse(hasattr(error, "json"))
            self.assertIsNone(error.__context__)
            self.assertIsNone(error.__cause__)

    def test_missing_named_secret_is_refused_unless_replayed(self):
        with self.assertRaises(ValueError):
            self.load(secrets={})
        with self.assertRaises(ValueError):
            self.load(
                '[voice]\nlive_service="gemini"\nrealtime_key_name = "REALTIME_API_KEY"\n'
            )
        replayed = self.load(secrets={}, replay={"reader": recorded(Total, {})})
        self.assertIsNone(replayed.models.models["reader"].api_key)
        with self.assertRaises(ValueError):
            self.load(replay={"missing": recorded(Total, {})})

    def test_unsafe_or_inconsistent_settings_are_refused(self):
        for item, tables in REFUSED.items():
            with (
                self.subTest(item),
                self.assertRaises(ValueError),
            ):
                self.load(tables)
