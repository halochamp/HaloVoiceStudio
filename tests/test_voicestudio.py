#!/usr/bin/env python3
"""VoiceStudio tests: server + CLI against tests/fake_runner.py (no models) and the engine code against stubs.
Real-model jobs are checked by hand (docs/NOTES.md).

    python3 -m unittest discover -s tests -v
"""
from __future__ import annotations

import ast
import json
import os
import re
import shlex
from pathlib import Path
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import importlib.util
import tempfile
import time
import unittest
from unittest import mock
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parent.parent
FAKE = ROOT / "tests" / "fake_runner.py"
FAKE_MUSIC = ROOT / "tests" / "fake_music.py"
FAKE_SFX = ROOT / "tests" / "fake_sfx.py"
FAKE_ACESTEP = ROOT / "tests" / "fake_acestep"   # a stand-in `acestep` package for engine/music_job.py
CLI = ROOT / "voicestudio.py"
ACE_PYTHON = Path.home() / "Models/AudioStudio/envs/acestep/bin/python"   # the uv env with torch and MLX that engine/music_job.py runs in
JOB_PYTHON = Path.home() / "Models/AudioStudio/envs/speech/bin/python"   # the env engine/ runs in (pythainlp, numpy, soundfile); made by install.sh


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def make_voice(root: Path, voice_id: str, label: str = "", license_note: str = "") -> None:
    folder = root / voice_id
    folder.mkdir(parents=True)
    (folder / "ref_voice.wav").write_bytes(b"RIFF")
    (folder / "ref_voice.txt").write_text("ข้อความอ้างอิง", encoding="utf-8")
    if label:
        (folder / "voice.json").write_text(json.dumps({"label": label, "gender": "female", "license": license_note}, ensure_ascii=False), encoding="utf-8")


# The server ends when this test run is gone, however it ended: 59 servers of one day's stopped runs stayed until 2026-12-25.
WITH_PARENT = """
import os, runpy, sys, threading, time
def watch(parent=os.getppid()):
    while os.getppid() == parent: time.sleep(1)
    os._exit(0)
threading.Thread(target=watch, daemon=True).start()
sys.argv = sys.argv[1:]
sys.path.insert(0, os.path.dirname(sys.argv[0]))
runpy.run_path(sys.argv[0], run_name="__main__")
"""


class Harness:
    """One server process per test class, fake runner, temp outputs / voices / watchdog."""

    def __init__(self, mode: str = "ok", extra_env: dict | None = None):
        self.tmp = Path(tempfile.mkdtemp(prefix="voicestudio-test-"))
        self.port = free_port()
        self.voices = self.tmp / "voices"
        self.watchdog = self.tmp / "watchdog"
        self.watchdog.mkdir()
        make_voice(self.voices, "mali-el", "Mali · ผู้หญิงชัดเจน", "personal use only")
        (self.voices / "BAD ID").mkdir()  # not a valid id: must not be listed
        (self.voices / "nowav").mkdir()    # no clip: must not be listed
        self.env = {**os.environ, "VOICESTUDIO_PORT": str(self.port), "VOICESTUDIO_OUT": str(self.tmp / "outputs"),
                    "VOICESTUDIO_VOICES": str(self.voices),
                    "VOICESTUDIO_WATCHDOG": str(self.watchdog), "VOICESTUDIO_RUNNER": shlex.join([sys.executable, str(FAKE)]),
                    "VOICESTUDIO_SKIP_READY": "1", "VOICESTUDIO_BIG_PORTS": "1", "FAKE_MODE": mode, **(extra_env or {})}
        self.proc: subprocess.Popen | None = None

    @property
    def base(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def start(self) -> None:
        self.proc = subprocess.Popen([sys.executable, "-c", WITH_PARENT, str(ROOT / "server.py")], env=self.env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        for _ in range(60):
            try:
                socket.create_connection(("127.0.0.1", self.port), timeout=0.2).close()
                return
            except OSError:
                time.sleep(0.1)
        self.stop()  # setUp fails now, and then nobody else stops it
        raise RuntimeError("server did not start")

    def stop(self) -> None:
        if self.proc and self.proc.poll() is None:
            self.proc.send_signal(signal.SIGTERM)
            self.proc.wait(timeout=10)

    def close(self) -> None:
        self.stop()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def call(self, path: str, body: dict | None = None, headers: dict | None = None, raw: bool = False):
        req = urllib.request.Request(self.base + path, None if body is None else json.dumps(body).encode(), {"Content-Type": "application/json", **(headers or {})})
        try:
            with urllib.request.urlopen(req, timeout=15) as resp:
                data = resp.read()
                return (resp.status, data, dict(resp.headers)) if raw else (resp.status, json.loads(data))
        except urllib.error.HTTPError as exc:
            data = exc.read()
            return (exc.code, data, dict(exc.headers)) if raw else (exc.code, json.loads(data))

    def submit(self, **body) -> dict:
        status, resp = self.call("/api/jobs", body)
        assert status == 200, resp
        return resp["job"]

    def wait(self, job_id: str, until=("done", "error", "cancelled"), timeout: float = 20) -> dict:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            job = self.call(f"/api/jobs/{job_id}")[1]["job"]
            if job["status"] in until:
                return job
            time.sleep(0.1)
        raise AssertionError(f"job {job_id} still {job['status']}")

    def args_of(self, job: dict) -> dict:
        return json.loads((Path(job["dir"]) / "args.json").read_text(encoding="utf-8"))


class IdleExit(unittest.TestCase):
    """No server stays for more than 24 hours without use."""

    def gone(self, server, seconds: float) -> bool:
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            if server.proc.poll() is not None:
                return True
            time.sleep(0.1)
        return False

    def test_ends_by_itself_although_its_status_is_asked(self):
        server = Harness(extra_env={"HALO_SERVER_IDLE_HOURS": str(2 / 3600)})
        self.addCleanup(server.close)
        server.start()
        for _ in range(5):
            server.call("/api/status")
            time.sleep(0.2)
        self.assertTrue(self.gone(server, 6))
        self.assertEqual(server.proc.returncode, 0)

    def test_a_running_job_keeps_it(self):
        server = Harness("slow", extra_env={"HALO_SERVER_IDLE_HOURS": str(1 / 3600)})
        self.addCleanup(server.close)
        server.start()
        job = server.submit(text="ทดสอบ")
        time.sleep(3)  # three times the limit, with nobody asking for anything
        self.assertIsNone(server.proc.poll())
        self.assertIn(server.call(f"/api/jobs/{job['id']}")[1]["job"]["status"], ("queued", "running"))
        server.call(f"/api/jobs/{job['id']}/cancel", {})
        self.assertTrue(self.gone(server, 8))

    def test_orders_keep_it(self):
        server = Harness(extra_env={"HALO_SERVER_IDLE_HOURS": str(2 / 3600)})
        self.addCleanup(server.close)
        server.start()
        for _ in range(6):  # 4.8 s of use, more than twice the limit
            server.call("/api/nothing", {})
            time.sleep(0.8)
            self.assertIsNone(server.proc.poll())
        self.assertTrue(self.gone(server, 6))


class ServerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.h = Harness()
        cls.h.start()

    @classmethod
    def tearDownClass(cls):
        cls.h.close()

    def test_status_engines(self):
        status = self.h.call("/api/status")[1]
        self.assertTrue(status["ready"])
        for eid in ("drama3", "omnivoice"):
            self.assertTrue(status["engines"][eid]["ready"], eid)
        self.assertIn("CC-BY-NC", status["engines"]["omnivoice"]["license"])
        for eid in ("acestep", "sao"):
            self.assertFalse(status["engines"][eid]["ready"])
            self.assertEqual(status["engines"][eid]["reason"], "model_not_installed")
        self.assertEqual(status["defaults"]["engine"], "drama3")

    def test_voices_list_only_valid(self):
        voices = self.h.call("/api/voices")[1]["voices"]
        self.assertEqual([v["id"] for v in voices], ["default", "mali-el"])
        self.assertIn("personal use", voices[1]["note"])

    def test_default_speed_is_per_engine_and_an_explicit_speed_wins(self):
        # OmniVoice reads at 1.15 unless told otherwise; Drama-3 reads at 1.0
        drama3 = self.h.wait(self.h.submit(text="สวัสดี")["id"])
        self.assertEqual(self.h.args_of(drama3)["speed"], "1.0")
        omni = self.h.wait(self.h.submit(text="สวัสดี", engine="omnivoice")["id"])
        self.assertEqual(self.h.args_of(omni)["speed"], "1.15")
        chosen = self.h.wait(self.h.submit(text="สวัสดี", engine="omnivoice", speed=1.0)["id"])
        self.assertEqual(self.h.args_of(chosen)["speed"], "1.0")
        empty = self.h.wait(self.h.submit(text="สวัสดี", engine="omnivoice", speed="")["id"])
        self.assertEqual(self.h.args_of(empty)["speed"], "1.15")

    def test_say_omnivoice_done_and_args(self):
        job = self.h.wait(self.h.submit(text="สวัสดี 123", engine="omnivoice", voice="mali-el", speed=1.1, name="a b")["id"])
        self.assertEqual(job["status"], "done", job)
        self.assertEqual(job["files"]["audio"], "audio.m4a")
        self.assertEqual(job["duration_sec"], 1.5)
        self.assertIn("fake warning", job["warnings"])
        a = self.h.args_of(job)
        self.assertEqual((a["engine"], a["voice"], a["speed"], a["name"], a["design"]), ("omnivoice", "mali-el", "1.1", "a b.txt", None))
        self.assertEqual(Path(job["dir"], "script.txt").read_text(encoding="utf-8"), "สวัสดี 123")

    def test_f5_is_gone(self):
        self.assertNotIn("f5", self.h.call("/api/status")[1]["engines"])
        code, resp = self.h.call("/api/jobs", {"text": "ไทย", "engine": "f5"})
        self.assertEqual(code, 400)
        self.assertIn("Unknown engine", json.dumps(resp))

    def test_design_job_args_and_validation(self):
        job = self.h.wait(self.h.submit(text="เสียงใหม่", engine="omnivoice", design="Female, Young Adult, low pitch", seed=7)["id"])
        a = self.h.args_of(job)
        self.assertEqual((a["design"], a["seed"]), ("female, young adult, low pitch", "7"))
        self.assertEqual((job["params"]["design"], job["params"]["seed"]), ("female, young adult, low pitch", 7))
        random_seed = self.h.wait(self.h.submit(text="x", engine="omnivoice", design="male")["id"])
        self.assertTrue(random_seed["params"]["seed"] >= 0)
        for body, expect in [({"engine": "omnivoice", "design": "female, male"}, "Two gender traits"), ({"engine": "omnivoice", "design": "robot"}, "Unknown voice trait"),
                             ({"design": "female", "engine": "drama3"}, "needs the OmniVoice engine"), ({"engine": "omnivoice", "design": "male", "seed": -1}, "must not be negative"),
                             ({"engine": "omnivoice", "design": "male", "seed": "abc"}, "whole number")]:
            status, resp = self.h.call("/api/jobs", {"text": "x", **body})
            self.assertEqual(status, 400, body)
            self.assertIn(expect, resp["error"], body)
            self.assertTrue(resp["hint"], body)
        no_design = self.h.wait(self.h.submit(text="x")["id"])
        self.assertIsNone(no_design["params"]["design"])
        self.assertNotIn("--design", Path(no_design["dir"], "args.json").read_text())

    def test_keep_pieces_reaches_the_job_only_when_asked(self):
        kept = self.h.wait(self.h.submit(text="x", keep_pieces=True)["id"])
        self.assertTrue(kept["params"]["keep_pieces"] and self.h.args_of(kept)["keep_pieces"])
        plain = self.h.wait(self.h.submit(text="x")["id"])
        self.assertFalse(plain["params"]["keep_pieces"] or self.h.args_of(plain)["keep_pieces"])

    def test_drama3_is_the_default_and_a_removed_engine_is_refused(self):
        status = self.h.call("/api/status")[1]
        self.assertEqual(status["defaults"]["engine"], "drama3", "Drama-3 Thai Max is the default")
        self.assertNotIn("confucius4", status["engines"])
        code, _ = self.h.call("/api/jobs", {"text": "x", "engine": "confucius4"})
        self.assertEqual(code, 400, "a removed engine is refused, not run")

    def test_status_exposes_design_traits_and_estimates(self):
        done = self.h.wait(self.h.submit(text="ข้อความยาวพอสมควรสำหรับประมาณเวลา")["id"])
        self.assertEqual(done["status"], "done")
        status = self.h.call("/api/status")[1]
        self.assertIn("female", status["design_traits"]["gender"])
        self.assertIn("drama3", status["estimates"])
        self.assertGreater(status["estimates"]["omnivoice"]["seconds_per_char"], 0)

    def test_validation(self):
        bad = [({"text": ""}, "required"), ({"text": "   "}, "required"), ({"text": "x", "voice": "nobody"}, "Unknown voice"),
               ({"text": "x", "speed": 2}, "speed must be between"), ({"text": "x", "speed": "fast"}, "speed must be a number"),
               ({"text": "x", "engine": "zzz"}, "Unknown engine"),
               ({"text": "ก" * 30001}, "longer than")]
        for body, expect in bad:
            status, resp = self.h.call("/api/jobs", body)
            self.assertEqual(status, 400, body)
            self.assertIn(expect, resp["error"], body)
            self.assertTrue(resp["hint"] or "required" in resp["error"], body)
        self.assertEqual(self.h.call("/api/jobs", [1])[0], 400)

    def test_slots_refuse_with_reason(self):
        for engine in ("acestep", "sao"):
            status, resp = self.h.call("/api/jobs", {"engine": engine, "text": "rain"})
            self.assertEqual(status, 503)
            self.assertIn("not ready", resp["error"])
            self.assertIn("models download ", resp["hint"])

    def test_files_and_range_and_traversal(self):
        job = self.h.wait(self.h.submit(text="range test")["id"])
        status, data, headers = self.h.call(f"/files/{job['id']}/audio.m4a", raw=True)
        self.assertEqual((status, headers["Content-Type"]), (200, "audio/mp4"))
        status, part, headers = self.h.call(f"/files/{job['id']}/audio.m4a", headers={"Range": "bytes=0-3"}, raw=True)
        self.assertEqual((status, part, headers["Content-Range"].split("/")[0]), (206, data[:4], "bytes 0-3"))
        self.assertEqual(self.h.call(f"/files/{job['id']}/audio.m4a", headers={"Range": "bytes=99999-"}, raw=True)[0], 416)
        for bad in ("/files/../server.py", f"/files/{job['id']}/job.json", f"/files/{job['id']}/../../x", "/files/s-1/audio.m4a"):
            self.assertEqual(self.h.call(bad, raw=True)[0], 404, bad)
        self.assertEqual(self.h.call(f"/files/{job['id']}/script.txt", raw=True)[0], 200)

    def test_gallery_lists_done_with_dir(self):
        job = self.h.wait(self.h.submit(text="gallery")["id"])
        items = self.h.call("/api/gallery")[1]["items"]
        self.assertIn(job["id"], [i["id"] for i in items])
        self.assertEqual(self.h.call("/api/jobs/s-nope")[0], 404)

    def test_page_pins(self):
        page = self.h.call("/", raw=True)[1].decode("utf-8")
        for needle in ("VoiceStudio", "โมเดลเสียง", "CC-BY-NC", "/api/jobs", "audio.m4a", 'data-k="speech"', 'data-k="music"', 'data-k="sfx"', "Built with Fish Audio", "Powered by Stability AI"):
            self.assertIn(needle, page)

    def test_the_files_of_the_page(self):
        page = self.h.call("/", raw=True)[1].decode("utf-8")
        for name in set(re.findall(r"/static/[\w.-]+\.\w+", page)) | {"/static/en_talk.webp", "/static/en_work.webp"}:
            self.assertEqual(self.h.call(name, raw=True)[0], 200, name)
        for bad in ("/static/../server.py", "/static/", "/static/no.css", "/static/x/studio.css"):
            self.assertEqual(self.h.call(bad, raw=True)[0], 404, bad)

    def test_many_requests_at_once_are_all_answered(self):
        """With the usual queue of 5 connections a browser lost files: the Models button was not there."""
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(60) as pool:
            answers = list(pool.map(lambda _: self.h.call("/models.js", raw=True)[0], range(240)))
        self.assertEqual(set(answers), {200})


class RemovedEngine(unittest.TestCase):
    def test_old_jobs_of_a_removed_engine_do_not_break_the_status(self):
        """Confucius4 and F5 are gone, their jobs are still on disk: the status answered KeyError and the app knew nothing."""
        h = Harness()
        try:
            h.start()
            job = h.wait(h.submit(text="ทดสอบ")["id"])
            h.stop()
            for record in (h.tmp / "outputs").rglob("job.json"):
                old = json.loads(record.read_text(encoding="utf-8"))
                old["params"]["engine"], old["elapsed_sec"] = "confucius4", 12.0
                record.write_text(json.dumps(old), encoding="utf-8")
            h.start()
            code, status = h.call("/api/status")
            self.assertEqual((code, status["ok"]), (200, True))
            self.assertNotIn("confucius4", status["estimates"])
            self.assertEqual([j["id"] for j in h.call("/api/jobs")[1]["jobs"]], [job["id"]])     # still listed
        finally:
            h.close()


class FailureModes(unittest.TestCase):
    def run_mode(self, mode: str, **body):
        h = Harness(mode)
        h.start()
        try:
            return h.wait(h.submit(text=body.pop("text", "ทดสอบ"), **body)["id"])
        finally:
            h.close()

    def test_refused_reason_surfaces(self):
        job = self.run_mode("refuse", engine="omnivoice")
        self.assertEqual(job["status"], "error")
        self.assertIn("cannot read the text", job["error"])
        self.assertEqual(job["returncode"], 2)

    def test_crash_keeps_exit_code_and_log(self):
        job = self.run_mode("fail")
        self.assertEqual(job["status"], "error")
        self.assertIn("exit 1", job["error"])
        self.assertIn("boom", job["error"])

    def test_cancel_running_then_queued(self):
        h = Harness("slow")
        h.start()
        try:
            first = h.submit(text="one")
            second = h.submit(text="two")
            h.wait(first["id"], until=("running",))
            self.assertEqual(h.call(f"/api/jobs/{second['id']}/cancel", {})[1]["job"]["status"], "cancelled")
            h.call(f"/api/jobs/{first['id']}/cancel", {})
            done = h.wait(first["id"])
            self.assertEqual(done["status"], "cancelled")
            self.assertTrue(h.wait(second["id"])["status"] == "cancelled")
            self.assertFalse(h.call("/api/status")[1]["busy"])
        finally:
            h.close()

    def test_restart_marks_running_job_failed_and_keeps_gallery(self):
        h = Harness("slow")
        h.start()
        try:
            running = h.submit(text="never finishes")
            h.wait(running["id"], until=("running",))
            h.stop()  # SIGTERM kills the server, not the runner group: clean it up below
            os.system(f"pkill -f 'fake_runner.py.*{h.tmp.name}' >/dev/null 2>&1")
            h.env["FAKE_MODE"] = "ok"
            h.start()
            after = h.call(f"/api/jobs/{running['id']}")[1]["job"]
            self.assertEqual(after["status"], "error")
            self.assertIn("server stopped", after["error"])
        finally:
            h.close()


class EngineReadiness(unittest.TestCase):
    def test_slot_ready_needs_weights_and_runner(self):
        h = Harness(extra_env={"VOICESTUDIO_SAO_PYTHON": "/nonexistent/sao-python"})
        weights = h.tmp / "weights"
        weights.mkdir()
        (weights / "a.bin").write_bytes(b"1234")
        (h.watchdog / "manifest_sao.txt").write_text(f"repo|a.bin|4|-|{weights / 'a.bin'}\n", encoding="utf-8")
        h.start()
        try:
            sao = h.call("/api/status")[1]["engines"]["sao"]
            self.assertEqual(sao["reason"], "engine_files_missing")  # weights complete but the sao env python is not there: refused with the path, never faked
            self.assertIn("/nonexistent/sao-python", sao["hint"])
            self.assertFalse(sao["ready"])
            (weights / "a.bin").write_bytes(b"12")  # a truncated file must not count
            self.assertEqual(h.call("/api/status")[1]["engines"]["sao"]["reason"], "model_not_installed")
        finally:
            h.close()

    def test_speech_engine_not_ready_when_files_missing(self):
        nope = Path(tempfile.gettempdir()) / "nope-voicestudio"
        h = Harness(extra_env={"VOICESTUDIO_SKIP_READY": "0", "VOICESTUDIO_RUNNER": "", "VOICESTUDIO_OMNI_DIR": str(nope / "omni"),
                                    "VOICESTUDIO_PYTHON": sys.executable, "VOICESTUDIO_OMNI_PYTHON": sys.executable,   # only the weights are missing
                                    "VOICESTUDIO_DRAMA3_DIR": str(nope / "drama3")})
        h.start()
        try:
            status = h.call("/api/status")[1]
            self.assertFalse(status["ready"])
            self.assertEqual(status["engines"]["omnivoice"]["reason"], "engine_files_missing")
            self.assertIn("OmniVoice weights", status["engines"]["omnivoice"]["hint"])
            self.assertEqual(status["engines"]["drama3"]["reason"], "engine_files_missing")
            code, resp = h.call("/api/jobs", {"text": "x"})
            self.assertEqual(code, 503)
            self.assertIn("is missing", resp["hint"])
        finally:
            h.close()


class CliTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.h = Harness()
        cls.h.start()

    @classmethod
    def tearDownClass(cls):
        cls.h.close()

    def cli(self, *args: str, ok: bool = True) -> dict:
        proc = subprocess.run([sys.executable, str(CLI), *args], env=self.h.env, capture_output=True, text=True, timeout=60)
        self.assertEqual(proc.returncode == 0, ok, proc.stdout + proc.stderr)
        return json.loads(proc.stdout)

    def test_say_wait_out_and_job(self):
        out = self.h.tmp / "copy" / "a.m4a"
        result = self.cli("say", "สวัสดี", "--voice", "mali-el", "--out", str(out))
        self.assertEqual(result["status"], "done")
        self.assertTrue(Path(result["audio"]).is_file())
        self.assertEqual(out.read_bytes(), Path(result["audio"]).read_bytes())
        self.assertEqual(self.cli("job", result["id"])["status"], "done")
        self.assertIn(result["id"], [j["id"] for j in self.cli("jobs")["jobs"]])
        self.assertEqual(self.cli("gallery", "--limit", "1")["items"][0]["id"], result["id"])

    def test_say_design_and_engines_lists_traits(self):
        result = self.cli("say", "ลองเสียงใหม่", "--engine", "omnivoice", "--design", "male, low pitch", "--seed", "3")
        self.assertEqual(result["status"], "done")
        self.assertEqual((result["params"]["design"], result["params"]["seed"]), ("male, low pitch", 3))
        engines = self.cli("engines")
        self.assertIn("young adult", engines["design_traits"]["age"])
        self.assertIn("estimates", engines)
        bad = self.cli("say", "x", "--engine", "omnivoice", "--design", "purple", ok=False)
        self.assertIn("trait", bad["hint"])

    def test_say_file_names_job_after_file(self):
        script = self.h.tmp / "narration_01.txt"
        script.write_text("ข้อความจากไฟล์", encoding="utf-8")
        result = self.cli("say", "--file", str(script), "--no-wait")
        self.assertEqual(result["params"]["name"], "narration_01")
        self.assertIn(result["status"], ("queued", "running", "done"))
        self.assertEqual(self.cli("wait", result["id"])["status"], "done")

    def test_errors_carry_hint(self):
        empty = self.cli("say", "", ok=False)
        self.assertEqual(empty["status"], "error")
        self.assertIn("Usage", empty["hint"])
        voice = self.cli("say", "x", "--voice", "nobody", ok=False)
        self.assertIn("voices", voice["hint"])
        music = self.cli("music", "calm piano", ok=False)
        self.assertIn("not ready", music["error"])
        self.assertIn("models download ace-step", music["hint"])
        self.assertEqual(self.cli("job", "s-20200101-000000-0000", ok=False)["status"], "error")

    def test_voices_engines_status(self):
        self.assertEqual([v["id"] for v in self.cli("voices")["voices"]], ["default", "mali-el"])
        engines = self.cli("engines")
        self.assertTrue(engines["engines"]["omnivoice"]["ready"])
        self.assertEqual(engines["engines"]["sao"]["reason"], "model_not_installed")
        self.assertIn("busy", self.cli("status"))

    def test_stop_closes_server(self):
        h = Harness()
        h.start()
        proc = subprocess.run([sys.executable, str(CLI), "stop"], env=h.env, capture_output=True, text=True, timeout=30)
        self.assertEqual(json.loads(proc.stdout)["status"], "stopped")
        time.sleep(0.5)
        self.assertIsNotNone(h.proc.poll())
        h.close()


class MusicSlot(unittest.TestCase):
    """ACE-Step is a working slot once weights + marker exist: parameters are validated, the command carries them, progress is shown."""

    def make(self, mode: str = "ok") -> Harness:
        h = Harness(mode, {"VOICESTUDIO_MUSIC_RUNNER": shlex.join([sys.executable, str(FAKE_MUSIC)]), "VOICESTUDIO_SKIP_READY": "0"})
        weights = h.tmp / "weights"
        weights.mkdir()
        (weights / "a.bin").write_bytes(b"1234")
        (h.watchdog / "manifest_audio.txt").write_text(f"repo|a.bin|4|-|{weights / 'a.bin'}\n", encoding="utf-8")
        (h.watchdog / "status_audio.json").write_text(json.dumps({"state": "complete", "done_bytes": 4, "total_bytes": 4}), encoding="utf-8")
        (h.watchdog / "DONE_audio").write_text("x")
        h.start()
        return h

    def test_ready_and_job_runs_with_all_arguments(self):
        h = self.make()
        try:
            self.assertTrue(h.call("/api/status")[1]["engines"]["acestep"]["ready"])
            job = h.submit(engine="acestep", text="calm piano, 70 bpm", seconds=20, seed=7, lyrics="la la la", language="EN")
            done = h.wait(job["id"])
            self.assertEqual(done["status"], "done", done)
            self.assertEqual(done["kind"], "music")
            self.assertEqual(done["duration_sec"], 20.0)
            args = h.args_of(done)
            self.assertEqual((args["seconds"], args["seed"], args["language"], args["engine"]), ("20.0", "7", "en", "acestep"))
            self.assertTrue(args["weights_dir"].endswith("Models/AudioStudio/ACE-Step-1.5"))
            self.assertTrue(args["lyrics_file"].endswith("lyrics.txt"))
            self.assertEqual((Path(done["dir"]) / "lyrics.txt").read_text(encoding="utf-8"), "la la la")
            self.assertFalse(args["no_lm"])
            self.assertIn("lyrics", done["files"])
        finally:
            h.close()

    def test_fast_flag_skips_the_language_model_and_no_lyrics_file(self):
        h = self.make()
        try:
            done = h.wait(h.submit(engine="acestep", text="rain ambience", lm=False)["id"])
            args = h.args_of(done)
            self.assertTrue(args["no_lm"])
            self.assertIsNone(args["lyrics_file"])
            self.assertEqual(args["seconds"], "30.0")  # the default length
        finally:
            h.close()

    def test_bits_choice_reaches_the_runner_and_only_32_16_8_are_accepted(self):
        h = self.make()
        try:
            self.assertEqual(h.args_of(h.wait(h.submit(engine="acestep", text="a")["id"]))["bits"], 32)  # default: as shipped
            for bits in (16, 8):
                self.assertEqual(h.args_of(h.wait(h.submit(engine="acestep", text="a", bits=bits)["id"]))["bits"], bits)
            for bits in (4, 12, "abc"):
                status, resp = h.call("/api/jobs", {"engine": "acestep", "text": "x", "bits": bits})
                self.assertEqual(status, 400, bits)
                self.assertIn("bits must be one of 32, 16, 8", resp["error"])
                self.assertIn("4 bit was tested", resp["hint"])
        finally:
            h.close()

    def test_validation(self):
        h = self.make()
        try:
            for body, fragment in (({"text": ""}, "prompt is required"), ({"text": "x" * 501}, "longer than 500"),
                                   ({"text": "x", "seconds": 5}, "between 10 and 180"), ({"text": "x", "seconds": 500}, "between 10 and 180"),
                                   ({"text": "x", "seconds": "abc"}, "must be a number"), ({"text": "x", "language": "english"}, "Unknown language"),
                                   ({"text": "x", "seed": -3}, "must not be negative"), ({"text": "x", "lyrics": "y" * 4001}, "longer than 4000")):
                status, resp = h.call("/api/jobs", {"engine": "acestep", **body})
                self.assertEqual(status, 400, body)
                self.assertIn(fragment, resp["error"])
                self.assertTrue(resp["hint"])
        finally:
            h.close()

    def test_progress_is_a_percentage_and_estimate_is_per_output_second(self):
        h = self.make()
        try:
            done = h.wait(h.submit(engine="acestep", text="x", seconds=30)["id"])
            self.assertEqual(done["stage"], "done")
            est = h.call("/api/status")[1]["estimates"]["acestep"]
            self.assertEqual(est["samples"], 1)
            self.assertAlmostEqual(est["seconds_per_second"], 0.1, places=2)  # 3 s for a 30 s piece
            self.assertNotIn("seconds_per_char", est)
        finally:
            h.close()

    def test_refused_and_failed_runs_surface_their_reason(self):
        for mode, fragment in (("refuse", "incomplete"), ("fail", "boom")):
            h = self.make(mode)
            try:
                job = h.wait(h.submit(engine="acestep", text="x")["id"])
                self.assertEqual(job["status"], "error")
                self.assertIn(fragment, job["error"])
            finally:
                h.close()

    def test_the_mlx_cache_cap_reaches_the_runner(self):
        h = self.make()
        try:
            done = h.wait(h.submit(engine="acestep", text="x")["id"])
            self.assertEqual(h.args_of(done)["cache_mib"], "128")
        finally:
            h.close()

    def test_music_is_refused_while_the_big_model_is_up_but_speech_is_not(self):
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            listener.listen(4)
            h = Harness("ok", {"VOICESTUDIO_MUSIC_RUNNER": shlex.join([sys.executable, str(FAKE_MUSIC)]), "VOICESTUDIO_BIG_PORTS": str(listener.getsockname()[1])})
            weights = h.tmp / "weights"
            weights.mkdir()
            (weights / "a.bin").write_bytes(b"1234")
            (h.watchdog / "manifest_audio.txt").write_text(f"repo|a.bin|4|-|{weights / 'a.bin'}\n", encoding="utf-8")
            (h.watchdog / "DONE_audio").write_text("x")
            h.start()
            try:
                status, resp = h.call("/api/jobs", {"engine": "acestep", "text": "calm piano"})
                self.assertEqual(status, 409)
                self.assertIn("Close that server", resp["hint"])
                self.assertEqual(h.call("/api/jobs", {"engine": "omnivoice", "text": "hello there"})[0], 200)  # speech runs next to a big model server
            finally:
                h.close()

    def test_missing_python_means_not_ready_with_a_hint(self):
        h = Harness("ok", {"VOICESTUDIO_SKIP_READY": "0", "VOICESTUDIO_ACE_PYTHON": "/nonexistent/python"})
        weights = h.tmp / "weights"
        weights.mkdir()
        (weights / "a.bin").write_bytes(b"1234")
        (h.watchdog / "manifest_audio.txt").write_text(f"repo|a.bin|4|-|{weights / 'a.bin'}\n", encoding="utf-8")
        (h.watchdog / "DONE_audio").write_text("x")
        h.start()
        try:
            state = h.call("/api/status")[1]["engines"]["acestep"]
            self.assertEqual(state["reason"], "engine_files_missing")
            self.assertIn("/nonexistent/python", state["hint"])
            self.assertEqual(h.call("/api/jobs", {"engine": "acestep", "text": "x"})[0], 503)
        finally:
            h.close()


class MusicJobScript(unittest.TestCase):
    """engine/music_job.py: the checkpoint folder it builds and a whole run against a fake `acestep` package."""

    def load_module(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location("music_job_under_test", ROOT / "engine" / "music_job.py")
        module = importlib.util.module_from_spec(spec)
        sys.path.insert(0, str(ROOT / "engine"))
        try:
            spec.loader.exec_module(module)
        finally:
            sys.path.remove(str(ROOT / "engine"))
        return module

    def make_weights(self, tmp: Path) -> Path:
        w = tmp / "weights"
        for folder in ("vae", "Qwen3-Embedding-0.6B", "acestep-5Hz-lm-1.7B", "acestep-v15-xl-turbo"):
            (w / folder).mkdir(parents=True)
        (w / "vae" / "diffusion_pytorch_model.safetensors").write_bytes(b"v")
        (w / "Qwen3-Embedding-0.6B" / "model.safetensors").write_bytes(b"q")
        (w / "acestep-5Hz-lm-1.7B" / "model.safetensors").write_bytes(b"l")
        turbo = w / "acestep-v15-xl-turbo"
        (turbo / "model.safetensors").write_bytes(b"MODEL")
        (turbo / "silence_latent.pt").write_bytes(b"S")
        (turbo / "config.json").write_text("{}", encoding="utf-8")
        (turbo / "modeling_acestep_v15_xl_turbo.py").write_text("# original from the download\n", encoding="utf-8")
        (w / "config.json").write_text("{}", encoding="utf-8")
        return w

    def test_the_language_model_stage_shows_its_own_percent_on_the_server(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location("server_under_test", ROOT / "server.py")
        server = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(server)
        job = {"kind": "music", "stage": "load", "percent": 5, "pieces": 0, "synth_t0": None, "warnings": []}
        for done, percent in ((0, 5.0), (40, 7.0), (100, 10.0)):
            server.handle_line(job, '[voicestudio] progress {"stage": "compose", "done": %d, "total": 100}' % done)
            self.assertEqual((job["stage"], job["percent"]), ("compose", percent))
        self.assertEqual(job["message"], "Planning the song (language model): 100%")
        # the order a staged run really prints (2026-11-28 log): the bar must never go backwards
        job = {"kind": "music", "stage": "queued", "percent": 0, "pieces": 0, "synth_t0": None, "warnings": []}
        seen = []
        for stage, done in (("read", 0), ("load", 0), ("read", 0), ("compose", 0), ("compose", 86), ("compose", 100), ("load", 0),
                            ("synth", 0), ("synth", 55), ("master", 0)):
            server.handle_line(job, '[voicestudio] progress {"stage": "%s", "done": %d, "total": %d}' % (stage, done, 100 if stage in ("compose", "synth") else 0))
            seen.append(job["percent"])
        self.assertEqual(seen, sorted(seen), seen)

    def test_there_is_one_music_model_and_another_name_is_refused(self):
        mod = self.load_module()
        for name in ("", "xl", "4B", "acestep-v15-xl-turbo"):
            self.assertEqual(mod.resolve_dit(name), "acestep-v15-xl-turbo")
        for name in ("turbo", "acestep-v15-turbo", "another-model"):
            with self.assertRaises(mod.Refused):
                mod.resolve_dit(name)

    def test_run_dir_links_weights_and_copies_code_so_the_download_is_never_written(self):
        mod = self.load_module()
        with tempfile.TemporaryDirectory() as tmp:
            w, run = self.make_weights(Path(tmp)), Path(tmp) / "run"
            mod.prepare_run_dir(w, run)
            mod.prepare_run_dir(w, run)  # idempotent
            self.assertTrue((run / "vae").is_symlink() and (run / "acestep-5Hz-lm-1.7B").is_symlink())
            turbo = run / "acestep-v15-xl-turbo"
            self.assertFalse(turbo.is_symlink())
            self.assertTrue((turbo / "model.safetensors").is_symlink() and (turbo / "silence_latent.pt").is_symlink())
            self.assertFalse((turbo / "modeling_acestep_v15_xl_turbo.py").is_symlink())
            self.assertFalse((turbo / "config.json").is_symlink())
            (turbo / "modeling_acestep_v15_xl_turbo.py").write_text("# rewritten\n", encoding="utf-8")  # what ACE-Step does at start-up
            self.assertEqual((w / "acestep-v15-xl-turbo" / "modeling_acestep_v15_xl_turbo.py").read_text(encoding="utf-8"), "# original from the download\n")
            mod.prepare_run_dir(w, run)  # a second prepare keeps the rewritten code, the weights stay linked
            self.assertEqual((turbo / "modeling_acestep_v15_xl_turbo.py").read_text(encoding="utf-8"), "# rewritten\n")
            (w / "vae").rename(w / "vae_gone")
            with self.assertRaises(mod.Refused):
                mod.prepare_run_dir(w, Path(tmp) / "run2")

    @unittest.skipUnless(ACE_PYTHON.is_file(), "the acestep env (torch, numpy) is not on this machine")
    def test_whole_run_with_a_fake_acestep(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            w, out, log = self.make_weights(tmp), tmp / "out", tmp / "ace.log"
            (tmp / "p.txt").write_text("calm piano", encoding="utf-8")
            (tmp / "l.txt").write_text("[verse]\nla", encoding="utf-8")
            env = {**os.environ, "PYTHONPATH": str(FAKE_ACESTEP), "FAKE_ACE_LOG": str(log)}
            cmd = [str(ACE_PYTHON), str(ROOT / "engine" / "music_job.py"), "--text-file", str(tmp / "p.txt"), "--out-dir", str(out), "--weights-dir", str(w),
                   "--run-dir", str(tmp / "run"), "--seconds", "12", "--seed", "5", "--lyrics-file", str(tmp / "l.txt"), "--language", "en"]
            proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=120)
            self.assertEqual(proc.returncode, 0, proc.stdout[-600:] + proc.stderr[-600:])
            self.assertIn("[voicestudio] result", proc.stdout)
            self.assertIn('"stage": "synth", "done": 50, "total": 100', proc.stdout)
            self.assertTrue((out / "audio.m4a").stat().st_size > 1000)
            report = json.loads((out / "report.json").read_text(encoding="utf-8"))
            self.assertEqual((report["lyrics"], report["stats"]["steps"], report["stats"]["lm"]), ("[verse]\nla", 8, True))
            self.assertTrue(report["stats"]["lm_released"])
            self.assertEqual((report["stats"]["bits"], report["stats"]["quant"]), (32, None))
            self.assertEqual(json.loads(log.read_text(encoding="utf-8"))["dtype"], "torch.bfloat16")   # the checkpoint's own precision
            seen = json.loads(log.read_text(encoding="utf-8"))
            self.assertEqual((seen["offline"], seen["lm_backend"], seen["lm"], seen["backend"], seen["llm_given"]), ("1", "mlx", "acestep-5Hz-lm-1.7B", "mlx", True))
            self.assertEqual((seen["params"]["duration"], seen["params"]["seed"], seen["params"]["instrumental"], seen["params"]["thinking"]), (12.0, 5, False, True))
            # low-RAM default: the language model planned in ITS OWN process (stage 1), the DiT got the plan replayed
            self.assertFalse(seen["lm_loaded_at_dit"])
            self.assertNotEqual(seen["lm_pid"], seen["dit_pid"])
            self.assertEqual(seen["llm_type"], "ReplayLM")
            self.assertIn("stage 1: language model plans the song in its own process", proc.stdout)
            # Stage 1 shows its own progress (the LM's tokens) instead of sitting at "load" (~90 s for a 600 s song)
            compose = [json.loads(line.split(" ", 2)[2])["done"] for line in proc.stdout.splitlines() if '"stage": "compose"' in line]
            self.assertEqual((compose[0], compose[-1]), (0, 100), compose)
            self.assertEqual(compose, sorted(compose))
            self.assertTrue(report["stats"]["staged"])
            self.assertFalse((out / ".plan.json").exists())
            # VOICESTUDIO_ACE_ONE_PROCESS=1: the old way, one process, the model released right after it plans
            one = subprocess.run(cmd, env={**env, "VOICESTUDIO_ACE_ONE_PROCESS": "1"}, capture_output=True, text=True, timeout=120)
            self.assertEqual(one.returncode, 0, one.stdout[-600:] + one.stderr[-600:])
            seen = json.loads(log.read_text(encoding="utf-8"))
            self.assertEqual((seen["llm_type"], seen["lm_loaded_at_dit"], seen["lm_pid"]), ("LLMHandler", False, seen["dit_pid"]))
            self.assertIn("language model released after planning", one.stdout)
            # ... and VOICESTUDIO_ACE_KEEP_LM=1 keeps it loaded (the plan itself still ran: a gone model would have raised)
            keep = subprocess.run(cmd, env={**env, "VOICESTUDIO_ACE_ONE_PROCESS": "1", "VOICESTUDIO_ACE_KEEP_LM": "1"}, capture_output=True, text=True, timeout=120)
            self.assertEqual(keep.returncode, 0, keep.stdout[-600:] + keep.stderr[-600:])
            self.assertTrue(json.loads(log.read_text(encoding="utf-8"))["lm_loaded_at_dit"])
            self.assertFalse(json.loads((out / "report.json").read_text(encoding="utf-8"))["stats"]["lm_released"])
            self.assertEqual((w / "acestep-v15-xl-turbo" / "modeling_acestep_v15_xl_turbo.py").read_text(encoding="utf-8"), "# original from the download\n")
            self.assertFalse((out / "raw").exists())  # the raw take is removed after mastering
            # no lyrics + --no-lm: instrumental, no language model loaded
            cmd2 = [str(ACE_PYTHON), str(ROOT / "engine" / "music_job.py"), "--text-file", str(tmp / "p.txt"), "--out-dir", str(tmp / "out2"), "--weights-dir", str(w),
                    "--run-dir", str(tmp / "run"), "--no-lm"]
            proc = subprocess.run(cmd2, env=env, capture_output=True, text=True, timeout=120)
            self.assertEqual(proc.returncode, 0, proc.stdout[-600:] + proc.stderr[-600:])
            seen = json.loads(log.read_text(encoding="utf-8"))
            self.assertEqual((seen["llm_given"], seen["params"]["instrumental"], seen["params"]["lyrics"], seen["params"]["thinking"]), (False, True, "[Instrumental]", False))
            self.assertFalse(seen["lm_loaded_at_dit"])
            self.assertFalse(json.loads((tmp / "out2" / "report.json").read_text(encoding="utf-8"))["stats"]["lm_released"])

    @unittest.skipUnless(ACE_PYTHON.is_file(), "the acestep env (torch, numpy) is not on this machine")
    def test_bits_16_and_8_load_bfloat16_and_8_warns_when_there_is_no_mlx_decoder(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            w, log = self.make_weights(tmp), tmp / "ace.log"
            (tmp / "p.txt").write_text("calm piano", encoding="utf-8")
            env = {**os.environ, "PYTHONPATH": str(FAKE_ACESTEP), "FAKE_ACE_LOG": str(log)}

            def run(bits: str, out: str):
                cmd = [str(ACE_PYTHON), str(ROOT / "engine" / "music_job.py"), "--text-file", str(tmp / "p.txt"), "--out-dir", str(tmp / out),
                       "--weights-dir", str(w), "--run-dir", str(tmp / "run"), "--bits", bits, "--no-lm"]
                return subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=120)

            for bits in (16, 8):
                proc = run(str(bits), f"o{bits}")
                self.assertEqual(proc.returncode, 0, proc.stdout[-600:] + proc.stderr[-600:])
                self.assertEqual(json.loads(log.read_text(encoding="utf-8"))["dtype"], "torch.bfloat16")   # float16 gave all-NaN latents with lyrics
                stats = json.loads((tmp / f"o{bits}" / "report.json").read_text(encoding="utf-8"))["stats"]
                self.assertEqual(stats["bits"], bits)
                if bits == 16:
                    self.assertEqual(stats["quant"], {"applied": True, "mlx_dit_dtype": "bfloat16"})
                    self.assertNotIn("8-bit step skipped", proc.stdout)
                else:  # the fake has no MLX decoder: the job still finishes in bfloat16 and says so
                    self.assertFalse(stats["quant"]["applied"])
                    self.assertIn("8-bit step skipped, running in bfloat16 only", proc.stdout)
            self.assertEqual(run("4", "o4").returncode, 2)  # argparse refuses a precision that was measured and turned down

    @unittest.skipUnless(ACE_PYTHON.is_file(), "the acestep uv env (with MLX) is not on this machine")
    def test_quantize_mlx_dit_swaps_linear_layers_and_keeps_the_output_close(self):
        script = (
            "import sys; sys.path.insert(0, %r)\n"
            "import mlx.core as mx, mlx.nn as nn, music_job\n"
            "class Dec(nn.Module):\n"
            "    def __init__(self):\n"
            "        super().__init__(); self.a = nn.Linear(256, 256); self.odd = nn.Linear(100, 64)\n"
            "    def __call__(self, x, y): return self.odd(y) + self.a(x)[:, :64]\n"
            "class Dit: pass\n"
            "dit = Dit(); dit.mlx_decoder = Dec(); mx.eval(dit.mlx_decoder.parameters())\n"
            "x, y = mx.random.normal((4, 256)), mx.random.normal((4, 100)); ref = dit.mlx_decoder(x, y)\n"
            "info = music_job.quantize_mlx_dit(dit, 8)\n"
            "out = dit.mlx_decoder(x, y)\n"
            "print(info['applied'], type(dit.mlx_decoder.a).__name__, type(dit.mlx_decoder.odd).__name__, info['decoder_gib_after'] <= info['decoder_gib_before'],\n"
            "      float(mx.abs(out - ref).max()) < 0.15 * float(mx.abs(ref).max()))\n"
            "print(music_job.quantize_mlx_dit(object())['applied'])\n" % str(ROOT / "engine"))
        proc = subprocess.run([str(ACE_PYTHON), "-c", script], capture_output=True, text=True, timeout=120)
        self.assertEqual(proc.returncode, 0, proc.stderr[-800:])
        # the 256-wide layer becomes QuantizedLinear; the one whose input (100) is not a multiple of 64 stays; no decoder -> not applied
        self.assertEqual(proc.stdout.strip().splitlines()[-2:], ["True QuantizedLinear Linear True True", "False"])

    @unittest.skipUnless(ACE_PYTHON.is_file(), "the acestep uv env (with MLX) is not on this machine")
    def test_layers_read_from_the_ssd_equal_the_file_and_a_strange_file_is_refused(self):
        script = (
            "import sys, tempfile, pathlib; sys.path.insert(0, %r)\n"
            "import mlx.core as mx, music_stream\n"
            "tmp = pathlib.Path(tempfile.mkdtemp()); mx.random.seed(1)\n"
            "names = ('mlp.up_proj.weight', 'norm.weight', 'scale_shift_table')\n"
            "w = {f'decoder.layers.{i}.{n}': mx.random.normal((3 + i, 8)).astype(mx.bfloat16) for i in range(3) for n in names}\n"
            "mx.save_safetensors(str(tmp / 'a.safetensors'), {**w, 'encoder.x': mx.zeros((4,))})\n"
            "f = music_stream.LayerFile(str(tmp / 'a.safetensors')); same = []\n"
            "for i in (0, 1, 2, 0, 2, 1, 1):\n"      # in order, round again, out of order, the same one twice
            "    got = dict(f.weights(i)); same.append(sorted(got) == sorted(names) and all(v.dtype == mx.float32 and\n"
            "        mx.array_equal(v, w[f'decoder.layers.{i}.{n}'].astype(mx.float32)).item() for n, v in got.items()))\n"
            "print(all(same), len(same))\n"
            "w['decoder.layers.1.norm.weight'] = mx.zeros((4, 8)); mx.save_safetensors(str(tmp / 'b.safetensors'), w)\n"
            "try: music_stream.LayerFile(str(tmp / 'b.safetensors')); print('taken')\n"
            "except ValueError as exc: print('refused', 'not bfloat16' in str(exc))\n" % str(ROOT / "engine"))
        proc = subprocess.run([str(ACE_PYTHON), "-c", script], capture_output=True, text=True, timeout=120)
        self.assertEqual(proc.returncode, 0, proc.stderr[-800:])
        self.assertEqual(proc.stdout.strip().splitlines(), ["True 7", "refused True"])

    @unittest.skipUnless(ACE_PYTHON.is_file(), "the acestep uv env (with MLX) is not on this machine")
    def test_sound_decoded_in_pieces_is_the_sound_decoded_whole(self):
        script = (
            "import sys; sys.path.insert(0, %r)\n"
            "import mlx.core as mx, music_stream\n"
            "class Dit: pass\n"
            "seen = []\n"
            "def decode(z):\n"            # looks 10 frames to each side and gives 4 samples for a frame, like the real one in small
            "    seen.append(z.shape[1]); p = mx.pad(z, ((0, 0), (10, 10), (0, 0)))\n"
            "    y = sum(p[:, i:i + z.shape[1]] * (i + 1) for i in range(21)); return mx.repeat(y, 4, axis=1)\n"
            "dit = Dit(); dit._resolve_mlx_decode_fn = lambda: decode; music_stream.decode_in_pieces(dit)\n"
            "for n in (1, 20, 160, 192, 193, 777):\n"
            "    z = mx.random.normal((1, n, 2)); whole = decode(z); seen.clear()\n"
            "    print(mx.array_equal(dit._mlx_decode_single(z), whole).item(), max(seen) <= 192)\n" % str(ROOT / "engine"))
        proc = subprocess.run([str(ACE_PYTHON), "-c", script], capture_output=True, text=True, timeout=120)
        self.assertEqual(proc.returncode, 0, proc.stderr[-800:])
        self.assertEqual(proc.stdout.strip().splitlines(), ["True True"] * 6)

    def test_replayed_plan_refuses_a_different_language_model_request(self):
        mod = self.load_module()
        asked = {"caption": "calm piano", "lyrics": "[Instrumental]", "cfg_scale": 2.0, "top_p": 0.9, "seeds": [5], "target_duration": 12.0}
        replay = mod.ReplayLM({"kwargs": mod._canon(asked), "result": {"success": True, "metadata": {}, "audio_codes": "<|audio_code_1|>"}})
        self.assertEqual(replay.generate_with_stop_condition(**asked, progress=print)["audio_codes"], "<|audio_code_1|>")  # progress is not part of it
        with self.assertRaisesRegex(RuntimeError, "cfg_scale"):
            replay.generate_with_stop_condition(**{**asked, "cfg_scale": 1.0})
        self.assertEqual(replay.used, 1)

    @unittest.skipUnless(ACE_PYTHON.is_file(), "the acestep env (torch, numpy) is not on this machine")
    def test_refusals_exit_2_and_generation_failure_exit_1(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            w = self.make_weights(tmp)
            (tmp / "p.txt").write_text("calm piano", encoding="utf-8")
            env = {**os.environ, "PYTHONPATH": str(FAKE_ACESTEP), "FAKE_ACE_LOG": str(tmp / "ace.log")}
            base = [str(ACE_PYTHON), str(ROOT / "engine" / "music_job.py"), "--text-file", str(tmp / "p.txt"), "--out-dir", str(tmp / "out"),
                    "--weights-dir", str(w), "--run-dir", str(tmp / "run")]
            short = subprocess.run([*base, "--seconds", "3"], env=env, capture_output=True, text=True, timeout=60)
            self.assertEqual(short.returncode, 2)
            self.assertIn("seconds must be between", short.stdout)
            (w / "acestep-v15-xl-turbo" / "model.safetensors").unlink()
            missing = subprocess.run(base, env=env, capture_output=True, text=True, timeout=60)
            self.assertEqual(missing.returncode, 2)
            self.assertIn("incomplete", missing.stdout)
            (w / "acestep-v15-xl-turbo" / "model.safetensors").write_bytes(b"MODEL")
            failed = subprocess.run(base, env={**env, "FAKE_ACE_FAIL": "1"}, capture_output=True, text=True, timeout=60)
            self.assertEqual(failed.returncode, 1)
            # stage 1 (the language-model process) fails: its own reason is the LAST error line (the server keeps the last one)
            planner = subprocess.run(base, env={**env, "FAKE_LM_FAIL": "1"}, capture_output=True, text=True, timeout=60)
            self.assertEqual(planner.returncode, 1)
            errors = [line for line in planner.stdout.splitlines() if line.startswith("[voicestudio] ERROR")]
            self.assertTrue(errors and "fake language-model failure" in errors[-1], planner.stdout[-600:])
            self.assertIn("fake generation failure", failed.stdout)


class SfxSlot(unittest.TestCase):
    """Stable Audio Open is a working slot once weights + marker exist."""

    def make(self, extra: dict | None = None) -> Harness:
        h = Harness("ok", {"VOICESTUDIO_SFX_RUNNER": shlex.join([sys.executable, str(FAKE_SFX)]), "VOICESTUDIO_SKIP_READY": "0", **(extra or {})})
        weights = h.tmp / "weights"
        weights.mkdir()
        (weights / "a.bin").write_bytes(b"1234")
        (h.watchdog / "manifest_sao.txt").write_text(f"repo|a.bin|4|-|{weights / 'a.bin'}\n", encoding="utf-8")
        (h.watchdog / "status_sao.json").write_text(json.dumps({"state": "complete", "done_bytes": 4, "total_bytes": 4}), encoding="utf-8")
        (h.watchdog / "DONE_sao").write_text("x")
        h.start()
        return h

    def test_ready_notice_and_job_arguments(self):
        h = self.make()
        try:
            sao = h.call("/api/status")[1]["engines"]["sao"]
            self.assertTrue(sao["ready"])
            self.assertEqual(sao["notice"], "Powered by Stability AI")
            self.assertIn("Stability AI Community License", sao["license"])
            job = h.wait(h.submit(engine="sao", text="rain on a tin roof", seconds=12, steps=40, seed=9, negative="music")["id"])
            self.assertEqual((job["status"], job["kind"], job["duration_sec"]), ("done", "sfx", 12.0))
            args = h.args_of(job)
            self.assertEqual((args["seconds"], args["steps"], args["seed"], args["engine"]), ("12.0", "40", "9", "sao"))
            self.assertTrue(args["weights_dir"].endswith("Models/AudioStudio/stable-audio-open-1.0"))
            self.assertEqual((Path(job["dir"]) / "negative.txt").read_text(encoding="utf-8"), "music")
            self.assertTrue(args["negative_file"].endswith("negative.txt"))
            self.assertEqual(h.wait(h.submit(engine="sao", text="wind")["id"])["status"], "done")
            self.assertEqual(h.args_of(h.wait(h.submit(engine="sao", text="wind")["id"]))["steps"], "100")  # defaults
            est = h.call("/api/status")[1]["estimates"]["sao"]
            self.assertIn("seconds_per_step", est)  # the cost follows the steps, not the length (a fixed 47 s window is denoised)
            self.assertNotIn("seconds_per_second", est)
        finally:
            h.close()

    def test_validation(self):
        h = self.make()
        try:
            for body, fragment in (({"text": ""}, "prompt is required"), ({"text": "x" * 501}, "longer than 500"), ({"text": "x", "seconds": 0.5}, "between 1 and 47"),
                                   ({"text": "x", "seconds": 60}, "between 1 and 47"), ({"text": "x", "steps": 5}, "between 10 and 200"),
                                   ({"text": "x", "steps": "many"}, "whole number"), ({"text": "x", "seed": -1}, "must not be negative"),
                                   ({"text": "x", "negative": "n" * 501}, "negative prompt is longer")):
                status, resp = h.call("/api/jobs", {"engine": "sao", **body})
                self.assertEqual(status, 400, body)
                self.assertIn(fragment, resp["error"])
                self.assertTrue(resp["hint"])
        finally:
            h.close()

    def test_sfx_is_not_refused_while_the_big_model_is_up(self):  # it peaks at ~8.5 GiB, unlike music
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            listener.listen(4)
            h = self.make({"VOICESTUDIO_BIG_PORTS": str(listener.getsockname()[1])})
            try:
                self.assertEqual(h.call("/api/jobs", {"engine": "sao", "text": "wind"})[0], 200)
            finally:
                h.close()


class SfxJobScript(unittest.TestCase):
    """engine/sfx_job.py: refusals that happen before any heavy import, and the final-step noise guard (stub scheduler module)."""

    def run_script(self, tmp: Path, *extra: str, weights: Path | None = None) -> subprocess.CompletedProcess:
        (tmp / "p.txt").write_text("rain", encoding="utf-8")
        cmd = [sys.executable, str(ROOT / "engine" / "sfx_job.py"), "--text-file", str(tmp / "p.txt"), "--out-dir", str(tmp / "out"),
               "--weights-dir", str(weights or tmp / "nope"), *extra]
        return subprocess.run(cmd, capture_output=True, text=True, timeout=60)

    def test_refusals_exit_2_with_a_readable_reason(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            for extra, fragment in ((("--seconds", "99"), "seconds must be between 1 and 47"), (("--steps", "3"), "steps must be between 10 and 200"),
                                    ((), "weights are incomplete")):
                proc = self.run_script(tmp, *extra)
                self.assertEqual(proc.returncode, 2, proc.stdout + proc.stderr)
                self.assertIn(fragment, proc.stdout)
            (tmp / "empty.txt").write_text("  ", encoding="utf-8")
            proc = subprocess.run([sys.executable, str(ROOT / "engine" / "sfx_job.py"), "--text-file", str(tmp / "empty.txt"), "--out-dir", str(tmp / "o2"),
                                   "--weights-dir", str(tmp)], capture_output=True, text=True, timeout=60)
            self.assertEqual((proc.returncode, "prompt is empty" in proc.stdout), (2, True))

    def test_protocol_lines_start_a_line_even_after_a_tqdm_bar(self):
        """Real bug 2026-11-16: tqdm's "\\r" bar without a newline was glued in front of the progress line, so the server never parsed it."""
        proc = subprocess.run([sys.executable, "-c", "import sys; sys.path.insert(0, %r); import music_job as m\n"
                               "sys.stderr.write('  3%%|#   | 3/100 [00:01<00:30]\\r'); sys.stderr.flush(); sys.stdout.write('  4%%|#   | 4/100'); sys.stdout.flush()\n"
                               "m.say('progress', {'stage': 'synth', 'done': 4, 'total': 100}); m.say('ERROR', 'x')" % str(ROOT / "engine")],
                              capture_output=True, text=True, timeout=30)
        lines = [l for l in proc.stdout.replace("\r", "\n").split("\n") if "[voicestudio]" in l]
        self.assertEqual(len(lines), 2, proc.stdout)
        self.assertTrue(all(l.startswith("[voicestudio] ") for l in lines), lines)

    def test_final_step_gets_zero_noise_and_earlier_steps_use_the_tree(self):
        import types
        sys.path.insert(0, str(ROOT / "engine"))
        try:
            import sfx_job
        finally:
            sys.path.remove(str(ROOT / "engine"))

        class Tensor:
            shape = (1, 2, 3)

            def new_zeros(self, shape):
                return ("zeros", shape)

        class Tree:  # the real BrownianTreeNoiseSampler raises RecursionError for sigma_next == 0
            def __init__(self, like, **kw):
                self.kw = kw

            def __call__(self, sigma, sigma_next):
                if sigma_next == 0:
                    raise RecursionError("outside the tree")
                return ("noise", sigma, sigma_next)

        module = types.SimpleNamespace(BrownianTreeNoiseSampler=Tree)
        original = sfx_job.guard_final_step_noise(module)
        self.assertIs(original, Tree)
        sampler = module.BrownianTreeNoiseSampler(Tensor(), sigma_min=0.3, sigma_max=500, seed=1)
        self.assertEqual(sampler(5.0, 2.0), ("noise", 5.0, 2.0))
        self.assertEqual(sampler(0.3, 0.0), ("zeros", (1, 2, 3)))


class Separation(unittest.TestCase):
    """The engine code is self-contained: no import of other projects' module names, no sys.path into them."""

    FORBIDDEN = {"config", "pdf_to_text", "tts", "chunker", "tts_script", "text_to_speech", "tts_slots", "f5_th_v2_config",
                 "download_f5_th_v2", "tts_f5_th_v2_server", "graph", "react", "agent"}

    def test_no_imports_from_other_projects(self):
        offenders = []
        for path in [*ROOT.glob("*.py"), *(ROOT / "engine").glob("*.py"), *(ROOT / "tests").glob("*.py")]:
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                names = [a.name.split(".")[0] for a in node.names] if isinstance(node, ast.Import) else \
                        [(node.module or "").split(".")[0]] if isinstance(node, ast.ImportFrom) else []
                offenders += [f"{path.name}: {n}" for n in names if n in self.FORBIDDEN]
            if path.name == "test_voicestudio.py":
                continue  # this file describes the rule in its own docstring
            for line in path.read_text(encoding="utf-8").splitlines():  # the code may mention a project in comments, but never put it on a path
                if ("sys.path" in line or "chdir" in line) and "ENDEAVOR" in line:
                    offenders.append(f"{path.name}: {line.strip()}")
        self.assertEqual(offenders, [])

    def test_server_defaults_point_only_at_the_models_folder(self):
        source = (ROOT / "server.py").read_text(encoding="utf-8")
        self.assertNotIn("MAXVLM", source)
        defaults = [l for l in source.splitlines() if "os.environ.get(" in l and "Path.home()" in l]
        allowed = ("Models/AudioStudio",)  # the weights and envs live under ~/Models/AudioStudio
        for line in defaults:
            self.assertTrue(any(a in line for a in allowed), line)
        self.assertFalse((ROOT / "voice_runner.py").exists())


@unittest.skipUnless(JOB_PYTHON.is_file(), "the speech env is not on this machine")
class EngineLayer(unittest.TestCase):
    """engine/textprep.py and engine/audio.py run in the env they are built for (pythainlp + numpy)."""

    def run_py(self, code: str) -> str:
        proc = subprocess.run([str(JOB_PYTHON), "-I", "-c", "import sys; sys.path.insert(0, %r)\n%s" % (str(ROOT / "engine"), code)],
                              capture_output=True, text=True, timeout=120)
        self.assertEqual(proc.returncode, 0, proc.stderr[-800:])
        return proc.stdout.strip()

    def test_numbers_become_thai_words_only_in_thai_pieces(self):
        out = json.loads(self.run_py("""
import json, textprep as t
paras = ["ปิดที่ 1,420.55 จุด เพิ่ม 0.8%", "The index closed at 1,420.55 points."]
omni, _ = t.plan_pieces(paras)
print(json.dumps({"omni": omni}, ensure_ascii=False))"""))
        thai, english = out["omni"]
        self.assertIn("หนึ่งพันสี่ร้อยยี่สิบจุดห้าห้า", thai["text"])
        self.assertIsNone(thai["language"])
        self.assertEqual((english["text"], english["language"]), ("The index closed at 1,420.55 points.", "English"))  # digits stay, flagged English

    def test_mai_yamok_becomes_the_repeated_word_for_omnivoice(self):
        # OmniVoice misreads "ๆ" (user heard it 2026-11-16); newmm gives "ค่อยๆ" as one token but "เล็ก","ๆ" as two: both shapes
        out = json.loads(self.run_py("""
import json, textprep as t
cases = ["ค่อยๆ กลายเป็นสีเทา", "ช่องว่างเล็กๆ ที่", "และอื่น ๆ", "เด็กๆเล่น", "ไม่มีไม้ยมก", "ๆ ต้นประโยค"]
paras, _ = t.clean_document("ซื้อผัก ฯลฯ ทุกๆ 3 วัน", markdown=False)
omni, stats = t.plan_pieces(paras)
eng, _ = t.plan_pieces(["Repeat ๆ stays in English text"])
print(json.dumps({"cases": [t.expand_mai_yamok(c) for c in cases], "omni": omni[0]["text"], "stats": stats,
                  "eng": eng[0]["text"]}, ensure_ascii=False))"""))
        self.assertEqual(out["cases"], [["ค่อยค่อย กลายเป็นสีเทา", 1], ["ช่องว่างเล็กเล็ก ที่", 1], ["และอื่นอื่น", 1],
                                        ["เด็กเด็กเล่น", 1], ["ไม่มีไม้ยมก", 0], [" ต้นประโยค", 0]])
        self.assertEqual(out["omni"], "ซื้อผัก และอื่นอื่น ทุกทุก สาม วัน")   # ฯลฯ -> และอื่น ๆ -> และอื่นอื่น; digits -> words
        self.assertEqual((out["stats"]["mai_yamok"], out["stats"]["numbers"]), (2, 1))
        self.assertNotIn("ๆ", out["omni"])
        self.assertEqual(out["eng"], "Repeat ๆ stays in English text")  # English pieces are left as written

    def test_drama3_voice_tags_survive_cleaning_and_are_stripped_for_other_engines(self):
        # 2026-12-10: the cleaner dropped <whisper>..</whisper> in .md files as HTML and merged a line that opens with a
        # tag ("<|speaker:1|>", "[calm, clear, steady]") into its neighbour (the tag's English letters looked like a wrapped line).
        out = json.loads(self.run_py("""
import json, textprep as t
raw = "[sad] ฉันคิดถึงเธอ [sighs] มาก\\n<whisper>อย่าบอกใคร</whisper> นะ\\n<|speaker:1|> ได้เลย [laughs]\\n[calm, clear, steady] สวัสดีครับ\\nดู <b>ตัวหนา</b> [หมายเหตุ] ครับ\\nThis is a wrapped\\nEnglish line."
md, _ = t.clean_document(raw, markdown=True)
print(json.dumps({"md": md, "stripped": [t.strip_voice_tags(p) for p in md]}, ensure_ascii=False))"""))
        self.assertEqual(out["md"], ["[sad] ฉันคิดถึงเธอ [sighs] มาก", "<whisper>อย่าบอกใคร</whisper> นะ", "<|speaker:1|> ได้เลย [laughs]",
                                     "[calm, clear, steady] สวัสดีครับ", "ดู ตัวหนา [หมายเหตุ] ครับ", "This is a wrapped English line."])
        self.assertEqual(out["stripped"][:4], ["ฉันคิดถึงเธอ มาก", "อย่าบอกใคร นะ", "ได้เลย", "สวัสดีครับ"])
        self.assertEqual(out["stripped"][4], "ดู ตัวหนา [หมายเหตุ] ครับ")   # Thai in brackets is text, not a tag
        self.assertIn("textprep.strip_voice_tags(p)", (ROOT / "engine" / "speech_job.py").read_text(encoding="utf-8"))

    def test_mai_yamok_after_a_compound_repeats_only_its_last_word(self):
        # newmm keeps "บ้านเล็ก" / "เด็กเล็ก" as one dictionary word, so "หมู่บ้านเล็ก ๆ" was read "หมู่บ้านเล็กบ้านเล็ก" (2026-11-20, wormhole
        # film). The mark repeats the last word of such a compound; one word stays whole, and so does "<noun>หนึ่ง" (วันหนึ่ง ๆ).
        out = json.loads(self.run_py("""
import json, textprep as t
cases = ["หมู่บ้านเล็ก ๆ บนภูเขา", "เด็กเล็ก ๆ", "วันหนึ่ง ๆ เขาเดิน", "หลาย ๆ คน", "ช้า ๆ", "บ้านเล็กๆ"]
print(json.dumps([t.expand_mai_yamok(c) for c in cases], ensure_ascii=False))"""))
        self.assertEqual(out, [["หมู่บ้านเล็กเล็ก บนภูเขา", 1], ["เด็กเล็กเล็ก", 1], ["วันหนึ่งวันหนึ่ง เขาเดิน", 1], ["หลายหลาย คน", 1],
                               ["ช้าช้า", 1], ["บ้านเล็กเล็ก", 1]])

    def test_cli_prep_shows_the_text_the_model_reads(self):
        proc = subprocess.run([sys.executable, str(ROOT / "voicestudio.py"), "prep", "ค่อยๆ เดิน 2 ก้าว"],
                              capture_output=True, text=True, timeout=120)
        self.assertEqual(proc.returncode, 0, proc.stderr[-400:])
        result = json.loads(proc.stdout)
        self.assertEqual((result["status"], result["engine"]), ("ok", "drama3"))
        self.assertEqual(result["text"], "ค่อยค่อย เดิน สอง ก้าว")
        self.assertEqual(result["stats"]["mai_yamok"], 1)

    def test_pieces_are_long_for_omnivoice_and_the_last_one_ends_the_paragraph(self):
        out = json.loads(self.run_py("""
import json, textprep as t
para = "ประโยคแรกของเรื่องนี้ค่อนข้างยาวและมีรายละเอียดมากพอสมควร " * 8
pieces, _ = t.plan_pieces([para, para[:60]])
print(json.dumps([(len(p["text"]), p["boundary"]) for p in pieces]))"""))
        self.assertGreaterEqual(len(out), 2)
        self.assertEqual(out[-1][1], "paragraph")
        self.assertTrue(all(n <= 450 for n, _ in out), out)

    def test_concat_inserts_designed_pauses_and_master_makes_m4a(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = json.loads(self.run_py(f"""
import json, wave, numpy as np, audio
tmp = {tmp!r}
def tone(name, seconds):
    t = np.arange(int(24000 * seconds)) / 24000
    pcm = (0.5 * 32767 * np.sin(2 * np.pi * 220 * t)).astype(np.int16)
    with wave.open(f"{{tmp}}/{{name}}.wav", "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(24000); w.writeframes(pcm.tobytes())
tone("a", 1.0); tone("b", 1.0)
from pathlib import Path
audio._concat_wavs([Path(f"{{tmp}}/a.wav").read_bytes(), Path(f"{{tmp}}/b.wav").read_bytes()], Path(f"{{tmp}}/ab.wav"), pause_ms=[420])
info = audio.master_to_m4a(Path(f"{{tmp}}/ab.wav"), Path(f"{{tmp}}/ab.m4a"))
print(json.dumps({{"dur": audio.wav_duration(f"{{tmp}}/ab.wav"), "peak": audio.peak_amplitude(f"{{tmp}}/a.wav"), "info": info,
                  "m4a": Path(f"{{tmp}}/ab.m4a").stat().st_size}}))"""))
        self.assertAlmostEqual(out["dur"], 2.0 + 0.42 - 0.0, delta=0.2)  # 2 s of tone + 420 ms pause, less the trimmed edge silence budget
        self.assertGreater(out["peak"], 2000)
        self.assertTrue(out["info"]["normalised"])
        self.assertGreater(out["m4a"], 1000)


@unittest.skipUnless(os.environ.get("VOICESTUDIO_REAL") == "1", "real-model run: set VOICESTUDIO_REAL=1 (loads OmniVoice, ~1 minute)")
class RealModels(unittest.TestCase):
    """The same server and CLI with NO fake runner: real OmniVoice (clone and design), real mastering."""

    @classmethod
    def setUpClass(cls):
        tmp = Path(tempfile.mkdtemp(prefix="voicestudio-real-"))
        cls.h = Harness()
        cls.h.env.pop("VOICESTUDIO_RUNNER")
        cls.h.env.pop("VOICESTUDIO_SKIP_READY")
        cls.h.env["VOICESTUDIO_VOICES"] = str(ROOT / "voices")
        cls.h.start()

    @classmethod
    def tearDownClass(cls):
        cls.h.close()

    def test_engines_ready(self):
        engines = self.h.call("/api/status")[1]["engines"]
        self.assertTrue(engines["omnivoice"]["ready"], engines["omnivoice"])

    def run_job(self, **body) -> dict:
        job = self.h.wait(self.h.submit(**body)["id"], timeout=400)
        self.assertEqual(job["status"], "done", job.get("error"))
        audio_path = Path(job["dir"]) / "audio.m4a"
        self.assertGreater(audio_path.stat().st_size, 20000)
        self.assertGreater(job["duration_sec"], 3)
        self.assertNotIn("Traceback", Path(job["dir"], "run.log").read_text(encoding="utf-8"))
        return job

    def test_omnivoice_mixed_thai_english_and_template_voice(self):
        text = "สวัสดีครับ วันนี้ SET50 ปิดที่ 1,420.55 จุด\n\nThe index closed at 1,420.55 points, up 0.8 percent."
        self.run_job(engine="omnivoice", text=text)
        self.run_job(engine="omnivoice", text=text, voice="mali-el")

    def test_omnivoice_design(self):
        self.run_job(engine="omnivoice", text="ทดสอบเสียงที่ออกแบบจากลักษณะ ผู้หญิงวัยหนุ่มสาว ระดับเสียงปานกลาง อ่านข่าวเศรษฐกิจประจำวันให้ฟังอย่างชัดเจน", design="female, young adult", seed=7)



class Drama3EditionTests(unittest.TestCase):
    """The edition chosen in the Models window reaches the studio without a restart."""

    def edition(self, here=(), choice="{}", **env: str) -> str:
        with tempfile.TemporaryDirectory() as state:
            (Path(state) / "choice.json").write_text(choice)
            code = f"import drama3_edition as d, model_manager as m; m.installed = lambda model: model['id'] in {list(here)!r}; print(d.filename())"
            done = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env={**os.environ, "HALO_MODEL_STATE": state, **env}, capture_output=True, text=True, timeout=30)
        self.assertEqual(done.returncode, 0, done.stderr)
        return done.stdout.strip()

    def test_the_choice_counts_while_it_is_installed_else_the_first_one_that_is(self) -> None:
        both = ["drama3-max", "drama3-turbo"]
        self.assertEqual(self.edition(), "drama3-thai-max-12gb.gguf")
        self.assertEqual(self.edition(["drama3-turbo"]), "drama3-thai-turbo-8gb.gguf")
        self.assertEqual(self.edition(both), "drama3-thai-max-12gb.gguf")
        self.assertEqual(self.edition(both, '{"drama3": "drama3-turbo"}'), "drama3-thai-turbo-8gb.gguf")
        self.assertEqual(self.edition(["drama3-max"], '{"drama3": "drama3-turbo"}'), "drama3-thai-max-12gb.gguf")
        self.assertEqual(self.edition(both, "not json"), "drama3-thai-max-12gb.gguf")
        self.assertEqual(self.edition(both, VOICESTUDIO_DRAMA3="turbo"), "drama3-thai-turbo-8gb.gguf")


class ModelsPage(unittest.TestCase):
    def test_the_page_sees_the_models_and_other_sites_are_refused(self) -> None:
        tmp = Path(tempfile.mkdtemp(prefix="voicestudio-models-"))
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        h = Harness(extra_env={"VOICESTUDIO_AUDIO_MODELS": str(tmp / "audio"), "HALO_MODEL_STATE": str(tmp / "state"), "HALO_TRASH": str(tmp / "trash")})
        h.start()
        self.addCleanup(h.close)
        ids = [m["id"] for m in h.call("/api/models")[1]["models"]]
        self.assertEqual([i for i in ids if i.startswith("drama3")], ["drama3-max", "drama3-turbo"])   # what audio.cpp reads on a Mac
        self.assertFalse([i for i in ids if "f5" in i or "confucius" in i])
        self.assertIn(b"/api/models", h.call("/models.js", raw=True)[1])
        self.assertIn(b"/models.js", h.call("/", raw=True)[1])
        code, answer = h.call("/api/models", {"action": "delete", "id": "nothing"})
        self.assertEqual((code, answer["ok"]), (409, False))
        self.assertEqual(h.call("/api/models", {"action": "delete", "id": "omnivoice"}, headers={"Origin": "https://example.org"})[0], 403)
        self.assertEqual(h.call("/api/models", {"action": "delete", "id": "omnivoice"})[0], 200)


if __name__ == "__main__":
    unittest.main()


@unittest.skipUnless(os.environ.get("VOICESTUDIO_REAL") == "1", "real-model run: set VOICESTUDIO_REAL=1 (loads ACE-Step, ~1 minute, close other big models first)")
class RealMusic(unittest.TestCase):
    """The server with the real ACE-Step 1.5: readiness from the real file list, one short instrumental clip."""

    def test_short_instrumental_clip(self):
        h = Harness(extra_env={"VOICESTUDIO_WATCHDOG": str(ROOT / "weights")})
        for key in ("VOICESTUDIO_RUNNER", "VOICESTUDIO_SKIP_READY"):
            h.env.pop(key)
        h.env["VOICESTUDIO_BIG_PORTS"] = "8085,8080"
        h.start()
        try:
            state = h.call("/api/status")[1]["engines"]["acestep"]
            self.assertTrue(state["ready"], state)
            # 8 and 32 bit (32 bit reads its layers from the SSD)
            for bits, limit in ((8, 17.0), (32, 11.0)):
                model = "acestep-v15-xl-turbo"
                job = h.wait(h.submit(engine="acestep", text="calm piano, slow, 70 bpm", seconds=10, seed=1, lm=True, bits=bits)["id"], timeout=400)
                self.assertEqual(job["status"], "done", job.get("error"))
                self.assertAlmostEqual(job["duration_sec"], 10.0, delta=0.5)
                self.assertGreater((Path(job["dir"]) / "audio.m4a").stat().st_size, 20000)
                report = json.loads((Path(job["dir"]) / "report.json").read_text(encoding="utf-8"))
                self.assertTrue(report["stats"]["lm"] and report["stats"]["lm_released"] and report["stats"]["staged"])
                self.assertEqual(report["stats"]["bits"], bits)
                self.assertEqual(report["stats"]["dit"], model)
                if bits == 8:
                    self.assertTrue(report["stats"]["quant"]["applied"])
                self.assertLess(report["stats"]["footprint_peak_gib"], limit, (model, report["stats"]["parts_peak_gib"]))
                self.assertIn('"stage": "compose", "done": 100', Path(job["dir"], "run.log").read_text(encoding="utf-8"))   # Stage 1 shows progress
        finally:
            h.close()


@unittest.skipUnless(os.environ.get("VOICESTUDIO_REAL") == "1", "real-model run: set VOICESTUDIO_REAL=1 (loads Stable Audio Open, ~30 s)")
class RealSfx(unittest.TestCase):
    """The server with the real Stable Audio Open: readiness from the real file list, one short clip with few steps."""

    def test_short_clip(self):
        h = Harness(extra_env={"VOICESTUDIO_WATCHDOG": str(ROOT / "weights")})
        for key in ("VOICESTUDIO_RUNNER", "VOICESTUDIO_SKIP_READY"):
            h.env.pop(key)
        h.start()
        try:
            state = h.call("/api/status")[1]["engines"]["sao"]
            self.assertTrue(state["ready"], state)
            job = h.wait(h.submit(engine="sao", text="water dripping in a cave", seconds=5, steps=30, seed=1)["id"], timeout=300)
            self.assertEqual(job["status"], "done", job.get("error"))
            self.assertAlmostEqual(job["duration_sec"], 5.0, delta=0.3)
            self.assertGreater((Path(job["dir"]) / "audio.m4a").stat().st_size, 10000)
            report = json.loads((Path(job["dir"]) / "report.json").read_text(encoding="utf-8"))
            self.assertLess(report["stats"]["footprint_peak_gib"], 14)
            self.assertIn("Powered by Stability AI", report["license"])
        finally:
            h.close()
