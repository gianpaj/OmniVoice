import csv
import io
import json
import os
from pathlib import Path
import re
import shutil
import tempfile
import unittest
from unittest.mock import patch
from uuid import uuid4

from sqlalchemy.engine import make_url

from app import ROOT, create_app
from vote_store import make_engine


class ListeningTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.site_manifest = ROOT / "studies" / "manifest.json"
        self.test_manifest = self.practice_manifest()
        self.config = {
            **self.database_config("votes"),
            "MANIFEST": self.test_manifest,
            "SECRET_KEY": "s" * 32,
            "TESTING": True,
        }
        self.app = create_app(self.config)

    def practice_manifest(self):
        manifest = Path(self.temp.name) / "practice" / "manifest.json"
        published = json.loads(self.site_manifest.read_text())
        demo_ids = {"demo-roar-v1", "demo-growl-v1"}
        pairs = [pair for pair in published["pairs"] if pair["id"] in demo_ids]
        self.assertEqual({pair["id"] for pair in pairs}, demo_ids)
        for pair in pairs:
            pair["status"] = "active"
            for clip in pair["clips"]:
                target = manifest.parent / clip["file"]
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(self.site_manifest.parent / clip["file"], target)
        manifest.write_text(json.dumps({"pairs": pairs}))
        return manifest

    def database_config(self, name):
        postgres_url = os.environ.get("BALLOT_TEST_POSTGRES_URL")
        if not postgres_url:
            return {
                "DATABASE": Path(self.temp.name) / f"{name}.sqlite3",
                "DATABASE_URL": None,
            }
        schema = f"ballot_test_{uuid4().hex}"
        engine = make_engine(None, postgres_url)
        with engine.begin() as connection:
            connection.exec_driver_sql(f"CREATE SCHEMA {schema}")

        def drop_schema():
            with engine.begin() as connection:
                connection.exec_driver_sql(f"DROP SCHEMA {schema} CASCADE")

        self.addCleanup(drop_schema)
        url = make_url(postgres_url).update_query_dict(
            {"options": f"-csearch_path={schema}"}
        )
        return {"DATABASE_URL": url}

    def form(self, browser):
        page = browser.get("/").get_data(as_text=True)
        action = re.search(r'action="(/ballot/[^"]+)"', page)[1]
        token = re.search(r'name="token" value="([a-f0-9]+)"', page)[1]
        return page, action, token

    def export(self, app=None, include_demo=True):
        arguments = ["export-results"]
        if include_demo:
            arguments.append("--include-demo")
        result = (app or self.app).test_cli_runner().invoke(args=arguments)
        self.assertEqual(result.exit_code, 0, result.output)
        return {
            row["pair_id"]: row for row in csv.DictReader(io.StringIO(result.output))
        }

    def test_blind_audio_vote_and_restart(self):
        browser = self.app.test_client()
        page, action, token = self.form(browser)
        self.assertNotIn("Demo 01", page)
        self.assertNotIn("demo-01.wav", page)
        pair_id = action.rsplit("/", 1)[-1]
        clip_url = f"/clip/{pair_id}/A"
        self.assertEqual(self.app.test_client().get(clip_url).status_code, 404)

        with browser.get(clip_url) as audio:
            self.assertEqual(audio.mimetype, "audio/wav")
            self.assertEqual(audio.get_data()[:4], b"RIFF")
            path = ROOT / "studies" / "audio" / "demo-01.wav"
            expected_field = (
                "prefer_1" if audio.get_data() == path.read_bytes() else "prefer_2"
            )
        with browser.get(clip_url, headers={"Range": "bytes=0-43"}) as audio:
            self.assertEqual(audio.status_code, 206)
            self.assertEqual(len(audio.get_data()), 44)
        self.assertEqual(
            browser.post(action, data={"token": "é", "choice": "a"}).status_code, 403
        )
        self.assertEqual(
            browser.post(action, data={"token": token, "choice": "c"}).status_code, 400
        )
        self.assertEqual(
            browser.post(
                action,
                data={
                    "token": token,
                    "choice": "a",
                    "reason": "call",
                },
            ).status_code,
            303,
        )
        self.assertEqual(
            browser.post(
                action,
                data={
                    "token": token,
                    "choice": "both_bad",
                },
            ).status_code,
            303,
        )
        self.assertIn("1 of 2", browser.get("/").get_data(as_text=True))

        restarted = create_app(self.config)
        rows = self.export(restarted)
        self.assertEqual(rows[pair_id][expected_field], "1")
        self.assertEqual(rows[pair_id]["both_bad"], "0")
        self.assertEqual(rows[pair_id]["call"], "1")
        self.assertEqual(rows[pair_id]["total"], "1")
        self.assertEqual(self.export(restarted, include_demo=False), {})

    def test_all_choices_across_visitors(self):
        for choice in ("a", "b", "both_good", "both_bad"):
            browser = self.app.test_client()
            _, action, token = self.form(browser)
            browser.post(action, data={"token": token, "choice": choice})
        rows = self.export()
        row = rows["demo-roar-v1"]
        self.assertEqual(row["total"], "4")
        self.assertEqual(row["both_good"], "1")
        self.assertEqual(row["both_bad"], "1")
        self.assertEqual(int(row["prefer_1"]) + int(row["prefer_2"]), 2)

    def test_skip_and_revisit(self):
        browser = self.app.test_client()
        _, first, first_token = self.form(browser)
        browser.post(first, data={"token": first_token, "choice": "skip"})
        _, second, second_token = self.form(browser)
        self.assertNotEqual(first, second)
        browser.post(second, data={"token": second_token, "choice": "skip"})
        page = browser.get("/").get_data(as_text=True)
        self.assertIn("Revisit skipped pairs", page)
        reset = re.search(r'name="token" value="([a-f0-9]+)"', page)[1]
        self.assertEqual(
            browser.post("/revisit", data={"token": reset}).status_code, 303
        )
        self.assertEqual(self.form(browser)[1], first)
        self.assertEqual(self.export()["demo-roar-v1"]["total"], "0")

    def test_archived_comparison_uses_same_id_but_changes_require_new_id(self):
        manifest = Path(self.temp.name) / "manifest.json"
        data = json.loads(self.test_manifest.read_text())
        pair = data["pairs"][0]
        pair["demo"] = False
        audio = manifest.parent / "audio"
        audio.mkdir()
        for clip in pair["clips"]:
            source = ROOT / "studies" / clip["file"]
            (manifest.parent / clip["file"]).write_bytes(source.read_bytes())
        data["pairs"] = [pair]
        config = {
            **self.config,
            "MANIFEST": manifest,
            **self.database_config("study"),
        }
        manifest.write_text(json.dumps(data))
        app = create_app(config)
        browser = app.test_client()
        page, action, token = self.form(browser)
        self.assertNotIn("Demo 01", page)
        browser.post(action, data={"token": token, "choice": "both_bad"})
        pair["status"] = "closed"
        manifest.write_text(json.dumps(data))
        app = create_app(config)
        page = app.test_client().get("/").get_data(as_text=True)
        self.assertIn("Demo 01", page)
        self.assertEqual(
            self.export(app, include_demo=False)[pair["id"]]["both_bad"], "1"
        )
        pair["prompt"] += " Revised."
        manifest.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, "new ID"):
            create_app(config)

    def test_public_metadata_and_private_default(self):
        browser = self.app.test_client()
        self.assertIn(b"Disallow: /\n", browser.get("/robots.txt").data)
        public = create_app(
            {**self.config, "SITE_URL": "https://lab.example"}
        ).test_client()
        self.assertIn(
            b"https://lab.example/sitemap.xml", public.get("/robots.txt").data
        )
        self.assertIn(
            b"<loc>https://lab.example/</loc>", public.get("/sitemap.xml").data
        )
        self.assertIn(
            b'rel="canonical" href="https://lab.example/"', public.get("/").data
        )

    def test_published_catalog_loads(self):
        app = create_app(
            {
                **self.config,
                **self.database_config("published"),
                "MANIFEST": self.site_manifest,
            }
        )
        self.assertEqual(app.test_client().get("/").status_code, 200)

    def test_vercel_requires_postgres_and_a_stable_cookie_secret(self):
        with patch.dict(
            os.environ,
            {
                "VERCEL": "1",
                "VERCEL_ENV": "preview",
                "SITE_URL": "",
                "POSTGRES_URL": "",
            },
        ):
            with self.assertRaisesRegex(ValueError, "DATABASE_URL"):
                create_app({**self.config, "DATABASE_URL": None})
            with self.assertRaisesRegex(ValueError, "BALLOT_SECRET"):
                create_app(
                    {
                        **self.config,
                        "DATABASE_URL": "postgresql://localhost/db",
                        "SECRET_KEY": None,
                    }
                )


if __name__ == "__main__":
    unittest.main()
