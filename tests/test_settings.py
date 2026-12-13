"""An installation comes from one settings file and refuses unsafe settings."""

import re
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from pydantic import BaseModel, SecretStr

from aifw.core.settings import load_installation
from examples.replay import recorded

BASE = """
product = "synthetic-bank"
month_limit_paise = 500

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
    def load(self, tables: str = "", *, top: str = "", secrets=KEYS, **options):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "installation.toml"
            path.write_text(top + BASE + tables, encoding="utf-8")
            return load_installation(path, secrets=secrets, **options)

    def test_prices_and_limit_reach_the_metered_model_call(self):
        sink = RecordingSink()
        replay = {"reader": recorded(Total, {"total": "840"})}
        installation = self.load(secrets={}, sink=sink, replay=replay)
        answer = installation.models.structured(
            "documents.extract", "bank_statement", Total
        ).invoke("made-up statement")
        self.assertEqual(answer, Total(total="840"))
        self.assertEqual(sink.reserved, [("synthetic-bank", 7, 500)])
        self.assertIsNone(self.load().meter)

    def test_voice_settings_resolve_their_named_secret(self):
        voice = self.load(
            '[voice]\nmode = "step"\nsarvam_key_name = "SARVAM_API_KEY"\n',
            secrets={**KEYS, "SARVAM_API_KEY": SecretStr("made-up-sarvam-key")},
        ).voice
        self.assertEqual(voice.mode, "step")
        self.assertEqual(voice.sarvam_key, SecretStr("made-up-sarvam-key"))
        self.assertIsNone(voice.realtime_key)

    def test_reader_comes_from_the_setting(self):
        readers = {"docling": object(), "datalab": object()}
        self.assertIs(self.load().reader(readers), readers["docling"])
        datalab = self.load(top='reader = "datalab"\n')
        self.assertIs(datalab.reader(readers), readers["datalab"])
        with self.assertRaisesRegex(ValueError, "datalab"):
            datalab.reader({"docling": readers["docling"]})

    def test_secrets_never_come_from_the_file(self):
        for item, tables in LITERAL_SECRETS.items():
            with self.subTest(item), self.assertRaises(ValueError) as refused:
                self.load(tables)
            self.assertIn(item, str(refused.exception))
            self.assertNotIn(LEAKED, str(refused.exception))

    def test_missing_named_secret_is_refused_unless_replayed(self):
        with self.assertRaisesRegex(
            ValueError, "Model 'reader' names secret 'GEMINI_API_KEY'"
        ):
            self.load(secrets={})
        with self.assertRaisesRegex(
            ValueError, "Voice names secret 'REALTIME_API_KEY'"
        ):
            self.load('[voice]\nrealtime_key_name = "REALTIME_API_KEY"\n')
        replayed = self.load(secrets={}, replay={"reader": recorded(Total, {})})
        self.assertIsNone(replayed.models.models["reader"].api_key)
        with self.assertRaisesRegex(ValueError, "Replay names unknown models"):
            self.load(replay={"missing": recorded(Total, {})})

    def test_unsafe_or_inconsistent_settings_are_refused(self):
        for item, tables in REFUSED.items():
            with (
                self.subTest(item),
                self.assertRaisesRegex(ValueError, re.escape(item)),
            ):
                self.load(tables)
