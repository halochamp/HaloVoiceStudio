#!/usr/bin/env python3
"""VoiceStudio tests: server + CLI against tests/fake_runner.py (no models) and the engine code against stubs.
Real-model jobs are checked by hand (docs/NOTES.md).

    python3 -m unittest discover -s tests -v
"""
from __future__ import annotations

import ast
import json
import os
from pathlib import Path
import shlex
import shutil
import signal
import socket
import subprocess
import sys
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
ACE_PYTHON = Path.home() / "Models/AudioStudio/envs/acestep/bin/python"   # the uv env with MLX, only for the real-MLX quantize test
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
                    "VOICESTUDIO_VOICES": str(self.voices), "VOICESTUDIO_GLOSSARY": str(self.tmp / "glossary.json"),
                    "VOICESTUDIO_WATCHDOG": str(self.watchdog), "VOICESTUDIO_RUNNER": shlex.join([sys.executable, str(FAKE)]),
                    "VOICESTUDIO_SKIP_READY": "1", "VOICESTUDIO_BIG_PORTS": "1", "FAKE_MODE": mode, **(extra_env or {})}
        self.proc: subprocess.Popen | None = None

    @property
    def base(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def start(self) -> None:
        self.proc = subprocess.Popen([sys.executable, str(ROOT / "server.py")], env=self.env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        for _ in range(60):
            try:
                socket.create_connection(("127.0.0.1", self.port), timeout=0.2).close()
                return
            except OSError:
                time.sleep(0.1)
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
        for eid in ("omnivoice", "f5"):
            self.assertTrue(status["engines"][eid]["ready"], eid)
        self.assertIn("CC-BY-NC", status["engines"]["omnivoice"]["license"])
        for eid in ("acestep", "sao"):
            self.assertFalse(status["engines"][eid]["ready"])
            self.assertEqual(status["engines"][eid]["reason"], "weights_downloading")
        self.assertEqual(status["defaults"]["engine"], "omnivoice")

    def test_voices_list_only_valid(self):
        voices = self.h.call("/api/voices")[1]["voices"]
        self.assertEqual([v["id"] for v in voices], ["default", "mali-el"])
        self.assertIn("personal use", voices[1]["note"])

    def test_default_speed_is_per_engine_and_an_explicit_speed_wins(self):
        # owner 2026-11-21: OmniVoice reads at 1.15 unless told otherwise; F5 was never judged at another speed
        omni = self.h.wait(self.h.submit(text="สวัสดี")["id"])
        self.assertEqual(self.h.args_of(omni)["speed"], "1.15")
        f5 = self.h.wait(self.h.submit(text="ไทย", engine="f5")["id"])
        self.assertEqual(self.h.args_of(f5)["speed"], "1.0")
        chosen = self.h.wait(self.h.submit(text="สวัสดี", speed=1.0)["id"])
        self.assertEqual(self.h.args_of(chosen)["speed"], "1.0")
        empty = self.h.wait(self.h.submit(text="สวัสดี", speed="")["id"])
        self.assertEqual(self.h.args_of(empty)["speed"], "1.15")

    def test_say_omnivoice_done_and_args(self):
        job = self.h.wait(self.h.submit(text="สวัสดี 123", voice="mali-el", speed=1.1, name="a b")["id"])
        self.assertEqual(job["status"], "done", job)
        self.assertEqual(job["files"]["audio"], "audio.m4a")
        self.assertEqual(job["duration_sec"], 1.5)
        self.assertIn("fake warning", job["warnings"])
        a = self.h.args_of(job)
        self.assertEqual((a["engine"], a["voice"], a["speed"], a["name"], a["design"], a["quality"]), ("omnivoice", "mali-el", "1.1", "a b.txt", None, None))
        self.assertEqual(Path(job["dir"], "script.txt").read_text(encoding="utf-8"), "สวัสดี 123")
        self.assertEqual(job["params"]["quality"], None)

    def test_f5_quality(self):
        fast = self.h.wait(self.h.submit(text="ไทย", engine="f5", quality="fast")["id"])
        self.assertEqual((self.h.args_of(fast)["engine"], self.h.args_of(fast)["quality"]), ("f5", "fast"))
        default = self.h.wait(self.h.submit(text="ไทย", engine="f5")["id"])
        self.assertEqual(self.h.args_of(default)["quality"], "balanced")
        omni = self.h.wait(self.h.submit(text="hello", quality="fast")["id"])
        self.assertIsNone(self.h.args_of(omni)["quality"])  # OmniVoice has one setting

    def test_design_job_args_and_validation(self):
        job = self.h.wait(self.h.submit(text="เสียงใหม่", design="Female, Young Adult, low pitch", seed=7)["id"])
        a = self.h.args_of(job)
        self.assertEqual((a["design"], a["seed"]), ("female, young adult, low pitch", "7"))
        self.assertEqual((job["params"]["design"], job["params"]["seed"]), ("female, young adult, low pitch", 7))
        random_seed = self.h.wait(self.h.submit(text="x", design="male")["id"])
        self.assertTrue(random_seed["params"]["seed"] >= 0)
        for body, expect in [({"design": "female, male"}, "Two gender traits"), ({"design": "robot"}, "Unknown voice trait"),
                             ({"design": "female", "engine": "f5"}, "needs the OmniVoice engine"), ({"design": "male", "seed": -1}, "must not be negative"),
                             ({"design": "male", "seed": "abc"}, "whole number")]:
            status, resp = self.h.call("/api/jobs", {"text": "x", **body})
            self.assertEqual(status, 400, body)
            self.assertIn(expect, resp["error"], body)
            self.assertTrue(resp["hint"], body)
        no_design = self.h.wait(self.h.submit(text="x")["id"])
        self.assertIsNone(no_design["params"]["design"])
        self.assertNotIn("--design", Path(no_design["dir"], "args.json").read_text())

    def test_confucius4_engine_args_speed_and_refusals(self):
        status = self.h.call("/api/status")[1]
        self.assertTrue(status["engines"]["confucius4"]["ready"])
        self.assertIn("Apache-2.0", status["engines"]["confucius4"]["license"])
        self.assertEqual(status["defaults"]["engine"], "omnivoice", "OmniVoice stays the default")
        job = self.h.wait(self.h.submit(text="สวัสดี", engine="confucius4", speed=0.9, quality="fast")["id"])
        self.assertEqual(job["status"], "done", job)
        a = self.h.args_of(job)
        self.assertEqual((a["engine"], a["speed"], a["quality"], a["design"]), ("confucius4", "1.0", None, None), "no speed control, no F5 quality")
        self.assertTrue(a["c4_python"].endswith("confucius4/bin/python"))
        self.assertEqual(a["c4_model"], "mlx-community/Confucius4-TTS-mlx-int8")
        self.assertEqual((job["params"]["speed"], job["params"]["quality"]), (1.0, None))
        code, resp = self.h.call("/api/jobs", {"text": "x", "engine": "confucius4", "design": "female"})
        self.assertEqual(code, 400)
        self.assertIn("needs the OmniVoice engine", resp["error"])
        self.assertEqual(self.h.call("/api/jobs", {"text": "x", "engine": "confucius4", "speed": 5})[0], 400, "an out-of-range speed is still refused")
        english = self.h.wait(self.h.submit(text="Hello there, this is English.", engine="confucius4")["id"])
        self.assertEqual(english["status"], "done", "unlike F5, Confucius4 reads English")

    def test_status_exposes_design_traits_and_estimates(self):
        done = self.h.wait(self.h.submit(text="ข้อความยาวพอสมควรสำหรับประมาณเวลา")["id"])
        self.assertEqual(done["status"], "done")
        status = self.h.call("/api/status")[1]
        self.assertIn("female", status["design_traits"]["gender"])
        self.assertIn("omnivoice", status["estimates"])
        self.assertGreater(status["estimates"]["omnivoice"]["seconds_per_char"], 0)

    def test_validation(self):
        bad = [({"text": ""}, "required"), ({"text": "   "}, "required"), ({"text": "x", "voice": "nobody"}, "Unknown voice"),
               ({"text": "x", "speed": 2}, "speed must be between"), ({"text": "x", "speed": "fast"}, "speed must be a number"),
               ({"text": "x", "engine": "zzz"}, "Unknown engine"), ({"text": "x", "quality": "ultra"}, "quality must be"),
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
            self.assertIn("downloading", resp["hint"])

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
        for needle in ("VoiceStudio", "โมเดลเสียง", "CC-BY-NC", "/api/jobs", "audio.m4a", "เพลงและเสียงประกอบ"):
            self.assertIn(needle, page)


class FailureModes(unittest.TestCase):
    def run_mode(self, mode: str, **body):
        h = Harness(mode)
        h.start()
        try:
            return h.wait(h.submit(text=body.pop("text", "ทดสอบ"), **body)["id"])
        finally:
            h.close()

    def test_refused_reason_surfaces(self):
        job = self.run_mode("refuse", engine="f5")
        self.assertEqual(job["status"], "error")
        self.assertIn("mostly English", job["error"])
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
        (h.watchdog / "status_sao.json").write_text(json.dumps({"state": "downloading", "done_bytes": 2, "total_bytes": 4}), encoding="utf-8")
        h.start()
        try:
            sao = h.call("/api/status")[1]["engines"]["sao"]
            self.assertEqual(sao["reason"], "weights_downloading")  # files complete but no DONE marker yet
            self.assertEqual(sao["download"]["percent"], 50.0)
            (h.watchdog / "DONE_sao").write_text("x")
            sao = h.call("/api/status")[1]["engines"]["sao"]
            self.assertEqual(sao["reason"], "engine_files_missing")  # weights complete but the sao env python is not there: refused with the path, never faked
            self.assertIn("/nonexistent/sao-python", sao["hint"])
            self.assertFalse(sao["ready"])
            (weights / "a.bin").write_bytes(b"12")  # a truncated file must not count even with the marker
            self.assertEqual(h.call("/api/status")[1]["engines"]["sao"]["reason"], "weights_downloading")
        finally:
            h.close()

    def test_speech_engine_not_ready_when_files_missing(self):
        nope = Path(tempfile.gettempdir()) / "nope-voicestudio"
        h = Harness(extra_env={"VOICESTUDIO_SKIP_READY": "0", "VOICESTUDIO_RUNNER": "", "VOICESTUDIO_F5_DIR": str(nope / "f5"), "VOICESTUDIO_OMNI_DIR": str(nope / "omni"),
                                 "VOICESTUDIO_PYTHON": sys.executable, "VOICESTUDIO_OMNI_PYTHON": sys.executable,
                                 "VOICESTUDIO_C4_PYTHON": str(nope / "c4/bin/python")})   # interpreters exist: only the weights are missing (the Confucius4 env is made missing too)
        h.start()
        try:
            status = h.call("/api/status")[1]
            self.assertFalse(status["ready"])
            self.assertEqual(status["engines"]["omnivoice"]["reason"], "engine_files_missing")
            self.assertIn("OmniVoice weights", status["engines"]["omnivoice"]["hint"])
            self.assertIn("F5-TTS-TH-V2 checkpoint", status["engines"]["f5"]["hint"])
            self.assertEqual(status["engines"]["confucius4"]["reason"], "engine_files_missing")
            self.assertIn("confucius4 env python", status["engines"]["confucius4"]["hint"])
            code, resp = h.call("/api/jobs", {"text": "x"})
            self.assertEqual(code, 503)
            self.assertIn("is missing", resp["hint"])
        finally:
            h.close()

    def test_confucius4_weights_missing_says_how_to_download_them(self):
        nope = Path(tempfile.gettempdir()) / "nope-voicestudio-c4"
        h = Harness(extra_env={"VOICESTUDIO_SKIP_READY": "0", "VOICESTUDIO_RUNNER": "", "VOICESTUDIO_C4_PYTHON": sys.executable,
                               "VOICESTUDIO_PYTHON": sys.executable, "VOICESTUDIO_C4_MODEL": str(nope / "weights")})
        h.start()
        try:
            state = h.call("/api/status")[1]["engines"]["confucius4"]
            self.assertFalse(state["ready"])
            self.assertIn("hf download", state["hint"])
            self.assertIn(str(nope / "weights"), state["hint"])
            code, resp = h.call("/api/jobs", {"text": "x", "engine": "confucius4"})
            self.assertEqual(code, 503)
        finally:
            h.close()

    def test_confucius4_weights_are_found_in_a_local_folder_or_the_hf_cache(self):
        tmp = Path(tempfile.mkdtemp(prefix="vs-c4-"))
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        folder = tmp / "weights"
        folder.mkdir()
        (folder / "t2s_model.safetensors").write_bytes(b"x")
        snap = tmp / "hub" / "models--mlx-community--Confucius4-TTS-mlx-int8" / "snapshots" / "abc"
        snap.mkdir(parents=True)
        (snap / "t2s_model.safetensors").write_bytes(b"x")
        for model, cache in ((str(folder), {}), ("mlx-community/Confucius4-TTS-mlx-int8", {"HF_HUB_CACHE": str(tmp / "hub")})):
            h = Harness(extra_env={"VOICESTUDIO_SKIP_READY": "0", "VOICESTUDIO_RUNNER": "", "VOICESTUDIO_C4_PYTHON": sys.executable,
                                   "VOICESTUDIO_PYTHON": sys.executable, "VOICESTUDIO_C4_MODEL": model, **cache})
            h.start()
            try:
                self.assertTrue(h.call("/api/status")[1]["engines"]["confucius4"]["ready"], model)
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
        result = self.cli("say", "ลองเสียงใหม่", "--design", "male, low pitch", "--seed", "3")
        self.assertEqual(result["status"], "done")
        self.assertEqual((result["params"]["design"], result["params"]["seed"]), ("male, low pitch", 3))
        engines = self.cli("engines")
        self.assertIn("young adult", engines["design_traits"]["age"])
        self.assertIn("estimates", engines)
        bad = self.cli("say", "x", "--design", "purple", ok=False)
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
        self.assertIn("downloading", music["hint"])
        self.assertEqual(self.cli("job", "s-20200101-000000-0000", ok=False)["status"], "error")

    def test_voices_engines_status(self):
        self.assertEqual([v["id"] for v in self.cli("voices")["voices"]], ["default", "mali-el"])
        engines = self.cli("engines")
        self.assertTrue(engines["engines"]["omnivoice"]["ready"])
        self.assertEqual(engines["engines"]["sao"]["reason"], "weights_downloading")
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
            self.assertEqual(h.args_of(done)["cache_mib"], "512")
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
        for folder in ("vae", "Qwen3-Embedding-0.6B", "acestep-5Hz-lm-1.7B", "acestep-v15-turbo"):
            (w / folder).mkdir(parents=True)
        (w / "vae" / "diffusion_pytorch_model.safetensors").write_bytes(b"v")
        (w / "Qwen3-Embedding-0.6B" / "model.safetensors").write_bytes(b"q")
        (w / "acestep-5Hz-lm-1.7B" / "model.safetensors").write_bytes(b"l")
        turbo = w / "acestep-v15-turbo"
        (turbo / "model.safetensors").write_bytes(b"MODEL")
        (turbo / "silence_latent.pt").write_bytes(b"S")
        (turbo / "config.json").write_text("{}", encoding="utf-8")
        (turbo / "modeling_acestep_v15_turbo.py").write_text("# original from the download\n", encoding="utf-8")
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

    def test_the_2b_is_the_only_model_and_another_name_is_refused(self):
        mod = self.load_module()
        with tempfile.TemporaryDirectory() as tmp:
            w = self.make_weights(Path(tmp))
            self.assertEqual(mod.resolve_dit(w), "acestep-v15-turbo")
            self.assertEqual(mod.resolve_dit(w, "acestep-v15-turbo"), "acestep-v15-turbo")
            with self.assertRaises(mod.Refused):
                mod.resolve_dit(w, "another-model")

    def test_run_dir_links_weights_and_copies_code_so_the_download_is_never_written(self):
        mod = self.load_module()
        with tempfile.TemporaryDirectory() as tmp:
            w, run = self.make_weights(Path(tmp)), Path(tmp) / "run"
            mod.prepare_run_dir(w, run)
            mod.prepare_run_dir(w, run)  # idempotent
            self.assertTrue((run / "vae").is_symlink() and (run / "acestep-5Hz-lm-1.7B").is_symlink())
            turbo = run / "acestep-v15-turbo"
            self.assertFalse(turbo.is_symlink())
            self.assertTrue((turbo / "model.safetensors").is_symlink() and (turbo / "silence_latent.pt").is_symlink())
            self.assertFalse((turbo / "modeling_acestep_v15_turbo.py").is_symlink())
            self.assertFalse((turbo / "config.json").is_symlink())
            (turbo / "modeling_acestep_v15_turbo.py").write_text("# rewritten\n", encoding="utf-8")  # what ACE-Step does at start-up
            self.assertEqual((w / "acestep-v15-turbo" / "modeling_acestep_v15_turbo.py").read_text(encoding="utf-8"), "# original from the download\n")
            mod.prepare_run_dir(w, run)  # a second prepare keeps the rewritten code, the weights stay linked
            self.assertEqual((turbo / "modeling_acestep_v15_turbo.py").read_text(encoding="utf-8"), "# rewritten\n")
            (w / "vae").rename(w / "vae_gone")
            with self.assertRaises(mod.Refused):
                mod.prepare_run_dir(w, Path(tmp) / "run2")

    @unittest.skipUnless(JOB_PYTHON.is_file(), "the speech env (numpy) is not on this machine")
    def test_whole_run_with_a_fake_acestep(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            w, out, log = self.make_weights(tmp), tmp / "out", tmp / "ace.log"
            (tmp / "p.txt").write_text("calm piano", encoding="utf-8")
            (tmp / "l.txt").write_text("[verse]\nla", encoding="utf-8")
            env = {**os.environ, "PYTHONPATH": str(FAKE_ACESTEP), "FAKE_ACE_LOG": str(log)}
            cmd = [str(JOB_PYTHON), str(ROOT / "engine" / "music_job.py"), "--text-file", str(tmp / "p.txt"), "--out-dir", str(out), "--weights-dir", str(w),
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
            self.assertEqual(json.loads(log.read_text(encoding="utf-8"))["dtype"], "torch.float32")  # untouched by default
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
            self.assertEqual((w / "acestep-v15-turbo" / "modeling_acestep_v15_turbo.py").read_text(encoding="utf-8"), "# original from the download\n")
            self.assertFalse((out / "raw").exists())  # the raw take is removed after mastering
            # no lyrics + --no-lm: instrumental, no language model loaded
            cmd2 = [str(JOB_PYTHON), str(ROOT / "engine" / "music_job.py"), "--text-file", str(tmp / "p.txt"), "--out-dir", str(tmp / "out2"), "--weights-dir", str(w),
                    "--run-dir", str(tmp / "run"), "--no-lm"]
            proc = subprocess.run(cmd2, env=env, capture_output=True, text=True, timeout=120)
            self.assertEqual(proc.returncode, 0, proc.stdout[-600:] + proc.stderr[-600:])
            seen = json.loads(log.read_text(encoding="utf-8"))
            self.assertEqual((seen["llm_given"], seen["params"]["instrumental"], seen["params"]["lyrics"], seen["params"]["thinking"]), (False, True, "[Instrumental]", False))
            self.assertFalse(seen["lm_loaded_at_dit"])
            self.assertFalse(json.loads((tmp / "out2" / "report.json").read_text(encoding="utf-8"))["stats"]["lm_released"])

    @unittest.skipUnless(JOB_PYTHON.is_file(), "the speech env (numpy) is not on this machine")
    def test_bits_16_and_8_load_bfloat16_and_8_warns_when_there_is_no_mlx_decoder(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            w, log = self.make_weights(tmp), tmp / "ace.log"
            (tmp / "p.txt").write_text("calm piano", encoding="utf-8")
            env = {**os.environ, "PYTHONPATH": str(FAKE_ACESTEP), "FAKE_ACE_LOG": str(log)}

            def run(bits: str, out: str):
                cmd = [str(JOB_PYTHON), str(ROOT / "engine" / "music_job.py"), "--text-file", str(tmp / "p.txt"), "--out-dir", str(tmp / out),
                       "--weights-dir", str(w), "--run-dir", str(tmp / "run"), "--bits", bits, "--no-lm"]
                return subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=120)

            for bits in (16, 8):
                proc = run(str(bits), f"o{bits}")
                self.assertEqual(proc.returncode, 0, proc.stdout[-600:] + proc.stderr[-600:])
                self.assertEqual(json.loads(log.read_text(encoding="utf-8"))["dtype"], "torch.bfloat16")   # float16 gave all-NaN latents with lyrics
                stats = json.loads((tmp / f"o{bits}" / "report.json").read_text(encoding="utf-8"))["stats"]
                self.assertEqual(stats["bits"], bits)
                if bits == 16:
                    self.assertIsNone(stats["quant"])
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

    def test_replayed_plan_refuses_a_different_language_model_request(self):
        mod = self.load_module()
        asked = {"caption": "calm piano", "lyrics": "[Instrumental]", "cfg_scale": 2.0, "top_p": 0.9, "seeds": [5], "target_duration": 12.0}
        replay = mod.ReplayLM({"kwargs": mod._canon(asked), "result": {"success": True, "metadata": {}, "audio_codes": "<|audio_code_1|>"}})
        self.assertEqual(replay.generate_with_stop_condition(**asked, progress=print)["audio_codes"], "<|audio_code_1|>")  # progress is not part of it
        with self.assertRaisesRegex(RuntimeError, "cfg_scale"):
            replay.generate_with_stop_condition(**{**asked, "cfg_scale": 1.0})
        self.assertEqual(replay.used, 1)

    @unittest.skipUnless(JOB_PYTHON.is_file(), "the speech env (numpy) is not on this machine")
    def test_refusals_exit_2_and_generation_failure_exit_1(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            w = self.make_weights(tmp)
            (tmp / "p.txt").write_text("calm piano", encoding="utf-8")
            env = {**os.environ, "PYTHONPATH": str(FAKE_ACESTEP), "FAKE_ACE_LOG": str(tmp / "ace.log")}
            base = [str(JOB_PYTHON), str(ROOT / "engine" / "music_job.py"), "--text-file", str(tmp / "p.txt"), "--out-dir", str(tmp / "out"),
                    "--weights-dir", str(w), "--run-dir", str(tmp / "run")]
            short = subprocess.run([*base, "--seconds", "3"], env=env, capture_output=True, text=True, timeout=60)
            self.assertEqual(short.returncode, 2)
            self.assertIn("seconds must be between", short.stdout)
            (w / "acestep-v15-turbo" / "model.safetensors").unlink()
            missing = subprocess.run(base, env=env, capture_output=True, text=True, timeout=60)
            self.assertEqual(missing.returncode, 2)
            self.assertIn("incomplete", missing.stdout)
            (w / "acestep-v15-turbo" / "model.safetensors").write_bytes(b"MODEL")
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


class Confucius4Worker(unittest.TestCase):
    """engine/worker_confucius4.py: the text guard and the JSON-lines contract that need no model (the real model is in RealModels)."""
    WORKER = ROOT / "engine" / "worker_confucius4.py"

    @classmethod
    def setUpClass(cls):
        import importlib.util
        spec = importlib.util.spec_from_file_location("worker_confucius4", cls.WORKER)
        cls.mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.mod)

    def test_a_sentence_mark_is_added_and_marked_or_short_text_is_left_alone(self):
        self.assertEqual(self.mod.prepare_text("สวัสดีครับ"), "สวัสดีครับ.")
        self.assertEqual(self.mod.prepare_text("  สวัสดี   ครับ. วันนี้  "), "สวัสดี ครับ. วันนี้.")
        self.assertEqual(self.mod.prepare_text("ข้อความ. อีกข้อความ?"), "ข้อความ. อีกข้อความ?")
        self.assertEqual(self.mod.prepare_text(""), "")

    def test_one_long_unmarked_thai_sentence_is_split_at_spaces_never_mid_word(self):
        long_text = " ".join(["พรทิพย์ผู้บัญชาการเห็นหุ่นยนต์หลายสิบตัว"] * 5)
        prepared = self.mod.prepare_text(long_text)
        parts = prepared.rstrip(".").split("; ")
        self.assertGreaterEqual(len(parts), 3)
        self.assertTrue(all(len(p) <= 80 for p in parts), [len(p) for p in parts])
        self.assertEqual(" ".join(parts), long_text, "only the separators changed: no word was cut")
        self.assertTrue(prepared.endswith("."))

    def test_english_is_not_split_by_the_thai_80_character_rule(self):
        english = "This is a fairly long English sentence that has plenty of words in it and one more clause without any mark at all"
        self.assertNotIn(";", self.mod.prepare_text(english, "en"))

    def _talk(self, *requests):
        proc = subprocess.run([sys.executable, str(self.WORKER)], input="".join(json.dumps(r) + "\n" for r in requests),
                              capture_output=True, text=True, timeout=60)
        return proc, [json.loads(line) for line in proc.stdout.splitlines()]

    def test_protocol_errors_are_replies_not_crashes_and_quit_ends_it(self):
        proc, replies = self._talk({"cmd": "synth", "text": "x", "out": "/tmp/x.wav"}, {"cmd": "load", "ref_wav": "/nonexistent.wav"},
                                   {"cmd": "dance"}, {"cmd": "quit"})
        self.assertEqual(proc.returncode, 0)
        self.assertEqual([r["ok"] for r in replies], [False, False, False, True])
        self.assertIn("send a load command first", replies[0]["error"])
        self.assertIn("reference clip not found", replies[1]["error"])
        self.assertIn("unknown command", replies[2]["error"])

    def test_stdout_carries_only_protocol_lines(self):
        proc, replies = self._talk({"cmd": "dance"}, {"cmd": "quit"})
        self.assertEqual(len(proc.stdout.splitlines()), len(replies))


    def _tmp_dirs(self) -> set:
        return set(Path(tempfile.gettempdir()).glob("confucius4_ref_*"))

    def test_its_temp_folder_is_removed_on_quit_and_on_sigterm(self):
        """Real bug 2026-11-28: each job left a confucius4_ref_* folder in $TMPDIR (72 found)."""
        before = self._tmp_dirs()
        self._talk({"cmd": "quit"})
        self.assertEqual(self._tmp_dirs() - before, set())
        proc = subprocess.Popen([sys.executable, str(self.WORKER)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        proc.stdin.write(json.dumps({"cmd": "dance"}) + "\n")
        proc.stdin.flush()
        self.assertFalse(json.loads(proc.stdout.readline())["ok"])
        made = self._tmp_dirs() - before
        self.assertEqual(len(made), 1)
        proc.send_signal(signal.SIGTERM)
        self.assertEqual(proc.wait(timeout=10), 143)
        self.assertFalse(next(iter(made)).exists())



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
omni, _ = t.plan_pieces(paras, "omnivoice")
f5, _ = t.plan_pieces(paras[:1], "f5")
print(json.dumps({"omni": omni, "f5": [p["text"] for p in f5]}, ensure_ascii=False))"""))
        thai, english = out["omni"]
        self.assertIn("หนึ่งพันสี่ร้อยยี่สิบจุดห้าห้า", thai["text"])
        self.assertIsNone(thai["language"])
        self.assertEqual((english["text"], english["language"]), ("The index closed at 1,420.55 points.", "English"))  # digits stay, flagged English
        self.assertIn("1,420.55", out["f5"][0])  # F5 keeps raw digits (A/B)

    def test_mai_yamok_becomes_the_repeated_word_for_omnivoice(self):
        # OmniVoice misreads "ๆ" (user heard it 2026-11-16); newmm gives "ค่อยๆ" as one token but "เล็ก","ๆ" as two: both shapes
        out = json.loads(self.run_py("""
import json, textprep as t
cases = ["ค่อยๆ กลายเป็นสีเทา", "ช่องว่างเล็กๆ ที่", "และอื่น ๆ", "เด็กๆเล่น", "ไม่มีไม้ยมก", "ๆ ต้นประโยค"]
paras, _ = t.clean_document("ซื้อผัก ฯลฯ ทุกๆ 3 วัน", markdown=False)
omni, stats = t.plan_pieces(paras, "omnivoice")
f5, _ = t.plan_pieces(paras, "f5")
eng, _ = t.plan_pieces(["Repeat ๆ stays in English text"], "omnivoice")
print(json.dumps({"cases": [t.expand_mai_yamok(c) for c in cases], "omni": omni[0]["text"], "stats": stats,
                  "f5": f5[0]["text"], "eng": eng[0]["text"]}, ensure_ascii=False))"""))
        self.assertEqual(out["cases"], [["ค่อยค่อย กลายเป็นสีเทา", 1], ["ช่องว่างเล็กเล็ก ที่", 1], ["และอื่นอื่น", 1],
                                        ["เด็กเด็กเล่น", 1], ["ไม่มีไม้ยมก", 0], [" ต้นประโยค", 0]])
        self.assertEqual(out["omni"], "ซื้อผัก และอื่นอื่น ทุกทุก สาม วัน")   # ฯลฯ -> และอื่น ๆ -> และอื่นอื่น; digits -> words
        self.assertEqual((out["stats"]["mai_yamok"], out["stats"]["numbers"]), (2, 1))
        self.assertNotIn("ๆ", out["omni"])
        self.assertIn("ๆ", out["f5"])                      # F5 untouched until it is shown to misread the mark
        self.assertEqual(out["eng"], "Repeat ๆ stays in English text")  # English pieces are left as written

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
        self.assertEqual((result["status"], result["engine"]), ("ok", "omnivoice"))
        self.assertEqual(result["text"], "ค่อยค่อย เดิน สอง ก้าว")
        self.assertEqual(result["stats"]["mai_yamok"], 1)

    def test_glossary_and_acronyms_for_f5(self):
        out = self.run_py("""
import textprep as t
print(t.prepare_f5(["ChatGPT และ SCB ดี", "ซื้อ XYZ"], {"XYZ": "เอ็กซ์วายแซด"})[0])""")
        self.assertIn("แชตจีพีที", out)
        self.assertIn("เอสซีบี", out)
        self.assertIn("เอ็กซ์วายแซด", out)

    def test_pieces_sizes_and_boundaries(self):
        out = json.loads(self.run_py("""
import json, textprep as t
para = "ประโยคแรกของเรื่องนี้ค่อนข้างยาวและมีรายละเอียดมากพอสมควร " * 8
pieces, _ = t.plan_pieces([para, para[:60]], "f5")
omni, _ = t.plan_pieces([para], "omnivoice")
print(json.dumps({"f5": [(len(p["text"]), p["boundary"]) for p in pieces], "omni": len(omni)}))"""))
        self.assertGreater(len(out["f5"]), 3)
        self.assertTrue(all(n <= 150 + 1 for n, _ in out["f5"]), out)
        self.assertEqual(out["f5"][-1][1], "paragraph")
        self.assertLess(out["omni"], len(out["f5"]))  # OmniVoice takes much longer pieces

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


@unittest.skipUnless(os.environ.get("VOICESTUDIO_REAL") == "1", "real-model run: set VOICESTUDIO_REAL=1 (loads F5 and OmniVoice, ~1 minute)")
class RealModels(unittest.TestCase):
    """The same server and CLI with NO fake runner: real F5, real OmniVoice (clone and design), real mastering."""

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
        self.assertTrue(engines["f5"]["ready"], engines["f5"])
        self.assertTrue(engines["omnivoice"]["ready"], engines["omnivoice"])
        self.assertTrue(engines["confucius4"]["ready"], engines["confucius4"])

    def run_job(self, **body) -> dict:
        job = self.h.wait(self.h.submit(**body)["id"], timeout=400)
        self.assertEqual(job["status"], "done", job.get("error"))
        audio_path = Path(job["dir"]) / "audio.m4a"
        self.assertGreater(audio_path.stat().st_size, 20000)
        self.assertGreater(job["duration_sec"], 3)
        self.assertNotIn("Traceback", Path(job["dir"], "run.log").read_text(encoding="utf-8"))
        return job

    def test_f5_thai_with_digits(self):
        job = self.run_job(engine="f5", quality="fast", text="สวัสดีครับ วันนี้ SET50 ปิดที่ 1,420.55 จุด เพิ่มขึ้น 0.8% ตามหุ้นกลุ่มเทคโนโลยี")
        self.assertEqual(job["params"]["engine"], "f5")

    def test_omnivoice_mixed_thai_english_and_template_voice(self):
        text = "สวัสดีครับ วันนี้ SET50 ปิดที่ 1,420.55 จุด\n\nThe index closed at 1,420.55 points, up 0.8 percent."
        self.run_job(engine="omnivoice", text=text)
        self.run_job(engine="omnivoice", text=text, voice="mali-el")

    def test_omnivoice_design(self):
        self.run_job(engine="omnivoice", text="ทดสอบเสียงที่ออกแบบจากลักษณะ ผู้หญิงวัยหนุ่มสาว ระดับเสียงปานกลาง อ่านข่าวเศรษฐกิจประจำวันให้ฟังอย่างชัดเจน", design="female, young adult", seed=7)

    def test_confucius4_thai_english_and_a_template_voice(self):
        text = "สวัสดีครับ วันนี้ SET50 ปิดที่ 1,420.55 จุด\n\nThe index closed at 1,420.55 points, up 0.8 percent."
        before = set(Path(tempfile.gettempdir()).glob("confucius4_ref_*"))
        job = self.run_job(engine="confucius4", text=text)
        self.assertEqual((job["params"]["engine"], job["params"]["speed"]), ("confucius4", 1.0))
        self.run_job(engine="confucius4", text=text, voice="mali-el")
        self.assertEqual(set(Path(tempfile.gettempdir()).glob("confucius4_ref_*")) - before, set(), "the worker left its temp folder")



if __name__ == "__main__":
    unittest.main()


@unittest.skipUnless(os.environ.get("VOICESTUDIO_REAL") == "1", "real-model run: set VOICESTUDIO_REAL=1 (loads ACE-Step, ~1 minute, needs the 35B stopped)")
class RealMusic(unittest.TestCase):
    """The server with the real ACE-Step 1.5: readiness from the real watchdog files, one short instrumental clip."""

    def test_short_instrumental_clip(self):
        h = Harness(extra_env={"VOICESTUDIO_WATCHDOG": str(ROOT / "weights")})
        for key in ("VOICESTUDIO_RUNNER", "VOICESTUDIO_SKIP_READY"):
            h.env.pop(key)
        h.env["VOICESTUDIO_BIG_PORTS"] = "8085,8080"
        h.start()
        try:
            state = h.call("/api/status")[1]["engines"]["acestep"]
            self.assertTrue(state["ready"], state)
            # the 2B at 8 and 32 bit, low-RAM parts (2026-11-27, 30 s: 13.8 / 16.7 GiB)
            for bits, limit in ((8, 16.0), (32, 19.0)):
                model = "acestep-v15-turbo"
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
    """The server with the real Stable Audio Open: readiness from the real watchdog files, one short clip with few steps."""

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
