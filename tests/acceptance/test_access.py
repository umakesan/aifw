"""Settings, quick-only installation and cross-language access."""

import json
import os
import shutil
import socket
import subprocess
import sys
import threading
import time
import tomllib
import unittest
from importlib.metadata import distribution
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

import httpx
from packaging.requirements import Requirement
from pydantic import SecretStr

from examples.replay import SETTINGS
from examples.shop_invoice import (
    invoice_models,
    invoice_pdf,
    invoice_reader,
    invoice_type,
)
from quest_framework.core.settings import load_installation
from quest_framework.core.usage import UsageSink
from quest_framework.documents import extract
from quest_framework.policy import (
    DataRule,
    GuardedTransport,
    Policy,
    PolicyDenied,
    Route,
)

from .support import ROOT, STATE, framework_files


class Access(unittest.TestCase):
    def test_uat_9_1(self):
        """UAT-9.1 Given an installation whose rules allow only services in India, when Banking tries a service that is outside India or of unknown country, then no data leaves and Banking sees "not allowed"."""
        name = "synthetic-reader"
        rule = DataRule(services={name}, countries={"IN"}, max_keep_days=0)
        for countries, reason in (
            ({"US"}, "country_denied"),
            (set(), "unknown_country"),
        ):
            with self.subTest(reason=reason):
                received = []

                def service(request, received=received):
                    received.append(request.content)
                    return httpx.Response(200)

                route = Route(
                    service=name,
                    endpoint="https://reader.invalid",
                    countries=countries,
                    keeps_data_days=0,
                )
                gate = GuardedTransport(
                    Policy({name: route}, {"bank_statement": rule}),
                    name,
                    "bank_statement",
                    httpx.MockTransport(service),
                )

                with (
                    httpx.Client(transport=gate) as bank,
                    self.assertRaises(PolicyDenied) as denied,
                ):
                    bank.post(route.endpoint, content=b"made-up banking statement")

                self.assertEqual(received, [])
                self.assertIn("not allowed", str(denied.exception))
                self.assertEqual(denied.exception.denial.reason, reason)

    def test_uat_10_1(self):
        """UAT-10.1 Given the India installation, when a person changes the settings to US, then the US rules apply and no code changed."""
        before = framework_files()
        secrets = {
            k: SecretStr("made-up") for k in ("GEMINI_API_KEY", "ANTHROPIC_API_KEY")
        }
        endpoint = "https://synthetic-claude.invalid/v1"

        def installation(country):
            return load_installation(
                SETTINGS / f"{country}.toml", secrets=secrets, sink=Mock(spec=UsageSink)
            )

        india = installation("india")
        with self.assertRaises(PolicyDenied) as denied:
            india.policy.authorize("claude", "bank_statement", endpoint)
        self.assertEqual(denied.exception.denial.reason, "country_denied")

        us = installation("us")
        decision = us.policy.authorize("claude", "bank_statement", endpoint)

        self.assertEqual(decision.countries, {"US"})
        self.assertEqual(us.policy.rules["bank_statement"].countries, {"US", "local"})
        self.assertEqual(framework_files(), before)

    @unittest.skipUnless(find_spec("PIL"), "Requires the Documents extra")
    def test_uat_12_2(self):
        """UAT-12.2 Given the photo invoice prototype uses only a quick call, when the shared kit is absent, then the prototype still works."""
        # A fresh interpreter sees only staged quick-path dependencies. No .pth
        # processing, user site, kit checkout or ambient site-packages are used.
        with TemporaryDirectory() as directory:
            site = Path(directory)
            requirements = tomllib.loads((ROOT / "pyproject.toml").read_text())[
                "project"
            ]
            pending = [Requirement(r).name for r in requirements["dependencies"]] + [
                "pillow"
            ]
            # Resolve the checked-in documents extra offline as well. This
            # catches a packaging change that would drag the kit into an install.
            resolved = subprocess.run(
                [
                    "uv",
                    "export",
                    "--frozen",
                    "--offline",
                    "--no-cache",
                    "--no-dev",
                    "--extra",
                    "documents",
                    "--no-hashes",
                    "--no-header",
                    "--format",
                    "requirements-txt",
                ],
                cwd=ROOT,
                check=False,
                capture_output=True,
                text=True,
            )
            self.assertEqual(resolved.returncode, 0, resolved.stderr)
            self.assertIn("docling==", resolved.stdout)
            self.assertNotRegex(
                resolved.stdout,
                r"(?m)^(?:langgraph|quest-framework-langgraph|aifw-langgraph)==",
            )
            seen = set()
            while pending:
                dist = distribution(pending.pop())
                name = dist.metadata["Name"]
                if name in seen:
                    continue
                seen.add(name)
                for raw in dist.requires or ():
                    req = Requirement(raw)
                    if req.marker is None or req.marker.evaluate({"extra": ""}):
                        pending.append(req.name)
                for item in dist.files or ():
                    top = item.parts[0]
                    if (
                        top.startswith(".")
                        or top.endswith(".pth")
                        or top == "__pycache__"
                    ):
                        continue
                    target = site / top
                    if not target.exists():
                        target.symlink_to(dist.locate_file(top))
            for package in ("quest_framework", "examples"):
                (site / package).symlink_to(ROOT / package)
            # Expose only the connection guard from the repository's tests.
            (site / "zero_egress.py").symlink_to(ROOT / "tests/zero_egress.py")

            result = subprocess.run(
                [sys.executable, "-I", "-B", "-S", "-c", QUICK_CALL, directory],
                check=False,
                capture_output=True,
                text=True,
                timeout=60,
            )

        self.assertEqual(result.returncode, 0, result.stderr)
        obs = json.loads(result.stdout)
        self.assertEqual(obs["unavailable"], [True, True, True])
        self.assertEqual(obs["data"], {"invoice_number": "RS001", "total": 840})
        self.assertEqual(obs["attempts"], [])

    @unittest.skipUnless(
        find_spec("fastapi"), "Requires the quest_framework service extra"
    )
    def test_uat_18_1(self):
        """UAT-18.1 Given a small prototype written in another programming language, when it asks the framework to read the made-up invoice, then it gets the same result with proof, using the shared description."""
        import uvicorn

        from examples.shop_invoice.http_service import app

        client = ROOT / "clients/typescript"
        modules = client / "node_modules"
        if not modules.exists():
            modules = Path(
                os.environ.get(
                    "QUEST_TS_MODULES", STATE.parent / "typescript-proof/node_modules"
                )
            )
        if not modules.exists() or not shutil.which("node"):
            self.skipTest(
                "Requires Node 24 and the staged TypeScript client dependencies"
            )
        self.assertEqual(
            app.openapi(), json.loads((client / "openapi.json").read_text())
        )
        with socket.socket() as listener, TemporaryDirectory() as directory:
            local = Path(directory)
            for filename in (
                "client.test.ts",
                "schema.d.ts",
                "package.json",
                "openapi.json",
            ):
                shutil.copyfile(client / filename, local / filename)
            shutil.copyfile(
                ROOT / "tests/acceptance/read_invoice.ts", local / "read_invoice.ts"
            )
            (local / "node_modules").symlink_to(modules)
            generation = subprocess.run(
                [
                    str(modules / ".bin/openapi-typescript"),
                    "openapi.json",
                    "--output",
                    "generated.d.ts",
                ],
                cwd=local,
                check=False,
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(generation.returncode, 0, generation.stderr)
            self.assertEqual(
                (local / "generated.d.ts").read_bytes(),
                (client / "schema.d.ts").read_bytes(),
            )

            try:
                listener.bind(("127.0.0.1", 0))
            except PermissionError:
                self.skipTest("Sandbox denies binding the loopback invoice service")
            listener.listen()
            port = listener.getsockname()[1]
            base = f"http://127.0.0.1:{port}"
            config = uvicorn.Config(app, log_level="warning", access_log=False)
            server = uvicorn.Server(config)
            worker = threading.Thread(
                target=server.run, kwargs={"sockets": [listener]}, daemon=True
            )
            worker.start()
            try:
                deadline = time.monotonic() + 10
                while (
                    not server.started
                    and worker.is_alive()
                    and time.monotonic() < deadline
                ):
                    time.sleep(0.01)
                self.assertTrue(server.started)
                with httpx.Client(trust_env=False) as http:
                    schema = http.get(base + "/openapi.json").json()
                    self.assertEqual(schema["info"]["title"], "Quest Framework")
                    self.assertEqual(
                        schema, json.loads((client / "openapi.json").read_text())
                    )
                result = subprocess.run(
                    ["node", "read_invoice.ts"],
                    cwd=local,
                    timeout=30,
                    check=False,
                    capture_output=True,
                    text=True,
                    env={**os.environ, "QUEST_TEST_HTTP_URL": base},
                )
            finally:
                server.should_exit = True
                worker.join(10)
            self.assertFalse(worker.is_alive())
        with socket.socket() as probe:
            self.assertNotEqual(probe.connect_ex(("127.0.0.1", port)), 0)
        self.assertEqual(result.returncode, 0, result.stderr)
        journey, returned = map(json.loads, result.stdout.splitlines())
        reader, _ = invoice_reader()
        expected = extract(
            invoice_pdf(), invoice_type(), reader, invoice_models()
        ).model_dump(mode="json")
        self.assertEqual(returned["data"], expected["data"])
        self.assertEqual(returned["fields"], expected["fields"])
        self.assertEqual(returned["proof"], expected["proof"])
        self.assertEqual(journey["blockedStatus"], 404)
        print(result.stdout.strip())


QUICK_CALL = """
import importlib.util, json, sys
sys.path.insert(0, sys.argv[1])
from zero_egress import zero_egress
with zero_egress() as attempts:
    unavailable = [importlib.util.find_spec(n) is None for n in ("quest_framework_langgraph", "aifw_langgraph", "langgraph")]
    from quest_framework.core.contracts import Scope
    from quest_framework.vision import inspect, ScopedAssets
    from examples.shop_invoice import invoice_models, invoice_photo, invoice_reader, invoice_type
    photo = invoice_photo("en")
    scope = Scope(product_id="shop_invoice", case_id="demo")
    assets = ScopedAssets({("shop_invoice", "demo", photo.reference): photo})
    reader, _ = invoice_reader()
    result = inspect(photo.reference, scope, assets, invoice_type(), reader, invoice_models())
print(json.dumps(dict(unavailable=unavailable, data=result.data.model_dump(), attempts=attempts)))
"""
