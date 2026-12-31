"""Downloading, stopping, deleting and choosing models (model_manager.py), against a small fake Hugging Face on this Mac.
Nothing here touches a real model: the manager is copied into a temporary folder together with a model list made for the test.

    python3 -m unittest tests/test_model_manager.py          (the same file is in the three Halo*Studio projects)
"""
import hashlib
import importlib.util
import io
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BIG = os.urandom(3_000_000)
SMALL = b"small file"
TOKEN = "hf_test_token_123"


def packed() -> bytes:
    out = io.BytesIO()
    with tarfile.open(fileobj=out, mode="w:gz") as tar:
        info = tarfile.TarInfo("tool_cli")
        info.size, info.mode = 4, 0o755
        tar.addfile(info, io.BytesIO(b"tool"))
    return out.getvalue()


PACKED = packed()
FILES = {"big.bin": BIG, "small.txt": SMALL, "other.bin": b"other" * 100, "tool.tar.gz": PACKED, "bad.bin": b"damaged!!!"}


class FakeHub(BaseHTTPRequestHandler):
    drops = 0           # how many answers for big.bin break off in the middle
    slow = 0.0          # seconds between the pieces of big.bin
    log: list = []

    def log_message(self, *args) -> None:
        pass

    def do_GET(self) -> None:
        name = self.path.rsplit("/", 1)[1]
        FakeHub.log.append((name, self.headers.get("Range"), self.headers.get("Authorization"), self.path))
        if "/gated/" in self.path and "cdn" not in self.path:
            if self.headers.get("Authorization") != f"Bearer {TOKEN}":
                self.send_error(403)
                return
            self.send_response(302)             # big files come from another host, as on the real one
            self.send_header("Location", f"http://localhost:{self.server.server_port}/cdn/gated/{name}")
            self.end_headers()
            return
        if name not in FILES:
            self.send_error(404)
            return
        body, start = FILES[name], 0
        if self.headers.get("Range"):
            start = int(self.headers["Range"].split("=")[1].rstrip("-"))
        self.send_response(206 if start else 200)
        self.send_header("Content-Length", str(len(body) - start))
        self.end_headers()
        data = body[start:]
        if name == "big.bin" and FakeHub.drops > 0:
            FakeHub.drops -= 1
            self.wfile.write(data[: len(data) // 2])
            self.close_connection = True
            return
        try:
            step = 200_000
            for i in range(0, len(data), step):
                self.wfile.write(data[i:i + step])
                if name == "big.bin" and FakeHub.slow:
                    self.wfile.flush()
                    time.sleep(FakeHub.slow)
        except OSError:
            pass


def line(name: str, repo: str = "org/model@abc123", folder: str = "one", sha: bool = True) -> str:
    return f"{repo}|{name}|{len(FILES[name])}|{hashlib.sha256(FILES[name]).hexdigest() if sha else '-'}|~/Models/{folder}/{name}\n"


class ModelManagerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.hub = ThreadingHTTPServer(("127.0.0.1", 0), FakeHub)
        threading.Thread(target=cls.hub.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.hub.shutdown()
        cls.hub.server_close()

    def setUp(self) -> None:
        self.dir = Path(tempfile.mkdtemp(prefix="halo-models-")).resolve()
        self.addCleanup(shutil.rmtree, self.dir, ignore_errors=True)
        self.studio, self.home, self.trash = self.dir / "studio", self.dir / "home", self.dir / "trash"
        self.studio.mkdir()
        self.home.mkdir()
        shutil.copy(ROOT / "model_manager.py", self.studio)
        (self.studio / "a.txt").write_text(line("big.bin") + line("small.txt", sha=False))
        (self.studio / "b.txt").write_text(line("other.bin", folder="two"))
        (self.studio / "shared.txt").write_text(line("small.txt", folder="shared"))
        (self.studio / "gated.txt").write_text(line("other.bin", repo="gated", folder="gated"))
        (self.studio / "bad.txt").write_text(f"org/model@abc123|bad.bin|{len(FILES['bad.bin'])}|{'0' * 64}|~/Models/bad/bad.bin\n")
        (self.studio / "raw.txt").write_text(line("big.bin", folder="raw"))
        (self.studio / "gone.txt").write_text("org/model@abc123|gone.bin|5|-|~/Models/gone/gone.bin\n")
        (self.studio / "huge.txt").write_text(f"org/model@abc123|huge.bin|{10**18}|-|~/Models/huge/huge.bin\n")
        self.models = self.home / "Models"
        (self.studio / "model_list.py").write_text(f'''
import sys
STUDIO, TOOLS = "TestStudio", [{{"name": "no-such-program-here", "why": "", "how": ""}}]
HOME = {str(self.models)!r}
def place(where):
    return where.replace("~/Models", HOME)
def files(manifest, **more):
    return {{"kind": "files", "title": manifest, "manifest": manifest, **more}}
PARTS = {{
    "a": files("a.txt"), "b": files("b.txt"), "shared": files("shared.txt"), "gated": files("gated.txt", gated=True), "bad": files("bad.txt"),
    "gone": files("gone.txt"), "huge": files("huge.txt"),
    "tool": {{"kind": "archive", "title": "tool", "url": "{self.url}/x/tool.tar.gz", "size": {len(PACKED)}, "sha256": "{hashlib.sha256(PACKED).hexdigest()}",
             "dest": HOME + "/tool.tar.gz", "unpack": HOME + "/two/bin", "check": [HOME + "/two/bin/tool_cli"], "remove": [HOME + "/two/bin"]}},
    "made": {{"kind": "made", "title": "made", "size_gb": 0.001, "check": [HOME + "/made/ok"], "remove": [HOME + "/made"],
             "run": [sys.executable, "-c", "import os,sys; os.makedirs(sys.argv[1]); open(sys.argv[1] + '/ok', 'w').write('x')", HOME + "/made"]}},
    "conv": {{"kind": "made", "title": "conv", "size_gb": 0.001, "source": "raw.txt", "check": [HOME + "/conv/ok"], "remove": [HOME + "/conv"], "run": [
        [sys.executable, "-c", "import os,sys; os.makedirs(sys.argv[1], exist_ok=True); assert os.path.getsize(sys.argv[2])", HOME + "/conv", HOME + "/raw/big.bin"],
        [sys.executable, "-c", "import os,sys; os.path.exists(sys.argv[2]) and sys.exit(3); open(sys.argv[1] + '/ok', 'w').write('x')", HOME + "/conv", HOME + "/fail"]]}},
}}
def m(mid, parts, **more):
    return {{"id": mid, "title": mid, "about": "", "license": "", "license_url": "https://example.org", "parts": parts, **more}}
MODELS = [m("one", ["shared", "a"], choice="job", ram_gib=1), m("two", ["shared", "tool", "b"], choice="job", ram_gib=2), m("gated", ["gated"], gated=True),
          m("bad", ["bad"]), m("gone", ["gone"]), m("huge", ["huge"]), m("made", ["b", "made"]), m("conv", ["conv"])]
''')
        self.env = {**{k: v for k, v in os.environ.items() if not k.startswith(("HF_", "HALO_"))}, "HALO_HF_URL": self.url, "HALO_TRASH": str(self.trash),
                    "HALO_DOWNLOAD_RETRIES": "2", "HALO_DOWNLOAD_PAUSE": "0.05", "HF_HOME": str(self.dir / "no-token")}
        FakeHub.drops, FakeHub.slow, FakeHub.log = 0, 0.0, []

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.hub.server_port}"

    def run_cli(self, *args: str, **env: str) -> subprocess.CompletedProcess:
        return subprocess.run([sys.executable, str(self.studio / "model_manager.py"), *args], env={**self.env, **env}, capture_output=True, text=True, timeout=60)

    def ask(self, action: str, mid: str = "", busy: bool = False, **more) -> dict:
        """What the server does with an order of the page, in a process of its own."""
        code = "import json,sys; sys.path.insert(0, sys.argv[1]); import model_manager as m; print(json.dumps(m.request(json.loads(sys.argv[2]), busy=sys.argv[3] == '1')))"
        done = subprocess.run([sys.executable, "-c", code, str(self.studio), json.dumps({"action": action, "id": mid, **more}), "1" if busy else "0"],
                              env=self.env, capture_output=True, text=True, timeout=60)
        self.assertEqual(done.returncode, 0, done.stderr)
        return json.loads(done.stdout)

    def row(self, mid: str) -> dict:
        return next(m for m in self.ask("list")["models"] if m["id"] == mid)

    def wait(self, mid: str, *states: str) -> dict:
        for _ in range(200):
            row = self.row(mid)
            if row["state"] in states:
                return row
            time.sleep(0.05)
        self.fail(f"{mid} is {row['state']}, not {states}: {row}")

    def test_a_download_in_the_background_goes_on_after_a_broken_line_and_is_checked(self) -> None:
        before = self.ask("list")
        self.assertTrue(before["nothing_installed"])
        self.assertEqual([t["name"] for t in before["missing_tools"]], ["no-such-program-here"])
        FakeHub.drops = 2
        self.assertEqual(self.ask("download", "one")["state"], "queued")
        row = self.wait("one", "installed", "error")
        self.assertEqual((row["state"], row["percent"], row["in_use"]), ("installed", 100.0, True))
        self.assertEqual((self.models / "one/big.bin").read_bytes(), BIG)
        starts = [int(r[1].split("=")[1][:-1]) if r[1] else 0 for r in FakeHub.log if r[0] == "big.bin"]
        self.assertEqual(len(starts), 3)
        self.assertEqual(starts, sorted(set(starts)), "each new try goes on where the last one ended")
        self.assertTrue(all("/resolve/abc123/" in r[3] for r in FakeHub.log), "the revision of the list is what is fetched")
        self.assertFalse(list(self.models.rglob("*.part")))

    def test_stop_keeps_what_is_here_and_download_goes_on(self) -> None:
        FakeHub.slow = 0.1
        self.ask("download", "one")
        for _ in range(100):
            if (self.models / "one/big.bin.part").is_file() and (self.models / "one/big.bin.part").stat().st_size > 500_000:
                break
            time.sleep(0.05)
        self.assertEqual(self.ask("delete", "one")["error"], "The model is downloading")
        self.assertEqual(self.ask("cancel", "one")["state"], "cancelled")
        row = self.row("one")
        self.assertEqual(row["state"], "cancelled")
        self.assertGreater(row["percent"], 5)
        kept = (self.models / "one/big.bin.part").stat().st_size
        time.sleep(0.4)
        self.assertEqual((self.models / "one/big.bin.part").stat().st_size, kept, "the download really stopped")
        FakeHub.slow = 0.0
        self.ask("download", "one")
        self.wait("one", "installed")
        self.assertEqual((self.models / "one/big.bin").read_bytes(), BIG)

    def test_delete_goes_to_the_trash_and_leaves_what_another_model_needs(self) -> None:
        self.assertEqual(self.run_cli("install", "one", "two").returncode, 0)
        self.assertTrue(os.access(self.models / "two/bin/tool_cli", os.X_OK))
        self.assertFalse((self.models / "tool.tar.gz").exists())
        self.assertIn("working", self.ask("delete", "one", busy=True)["error"])
        self.assertTrue((self.models / "one/big.bin").is_file())
        out = self.ask("delete", "one")
        self.assertTrue(out["ok"], out)
        self.assertFalse((self.models / "one").exists())
        self.assertTrue((self.models / "shared/small.txt").is_file(), "the other model needs it")
        self.assertEqual(self.row("two")["state"], "installed")
        self.assertEqual((self.row("one")["can_delete"], self.row("two")["can_delete"]), (False, True), "only a shared part is left of it")
        in_trash = list(self.trash.iterdir())
        self.assertEqual(len(in_trash), 1)
        self.assertTrue(in_trash[0].name.startswith("TestStudio one "))
        self.assertEqual(next(in_trash[0].rglob("big.bin")).read_bytes(), BIG)
        self.ask("delete", "two")
        self.assertEqual([p for p in self.models.rglob("*") if p.is_file()], [], "the last one takes the shared part with it")
        self.assertIsNone(self.ask("delete", "two")["trash"])
        self.assertTrue(self.models.is_dir())

    def test_choose_between_models_of_the_same_job(self) -> None:
        self.assertIn("not downloaded", self.ask("use", "two")["error"])
        self.run_cli("install", "one", "two")
        self.assertTrue(self.row("one")["in_use"])
        self.assertTrue(self.ask("use", "two")["ok"])
        self.assertEqual((self.row("one")["in_use"], self.row("two")["in_use"]), (False, True))
        self.ask("delete", "two")
        self.assertTrue(self.row("one")["in_use"], "the choice falls back to what is here")
        self.assertIn("nothing to choose", self.ask("use", "made")["error"])

    def test_a_gated_model_needs_a_token_and_the_token_stays_with_hugging_face(self) -> None:
        self.assertIn("needs a Hugging Face token", self.ask("download", "gated")["error"])
        self.assertIn("not a Hugging Face token", self.ask("download", "gated", token="a b; rm")["error"])
        self.ask("download", "gated", token="hf_wrong_token")
        self.assertIn("refused", self.wait("gated", "error")["error"])
        self.ask("download", "gated", token=TOKEN)
        self.wait("gated", "installed")
        self.assertEqual([r[2] for r in FakeHub.log if "/cdn/" in r[3]], [None], "the other host must not see the token")
        kept = "".join(p.read_text(errors="replace") for p in (self.studio / "model_state").iterdir() if p.is_file())
        self.assertNotIn(TOKEN, kept)

    def test_a_damaged_or_lost_file_and_a_full_disk_are_said_plainly(self) -> None:
        for mid, words in (("bad", "damaged"), ("gone", "no longer"), ("huge", "Not enough disk space")):
            out = self.run_cli("install", mid)
            self.assertEqual(out.returncode, 1)
            self.assertIn(words, out.stderr)
            self.assertFalse(self.row(mid)["state"] == "installed")
        self.assertFalse((self.models / "bad/bad.bin").exists(), "a damaged file never gets the real name")

    def test_a_made_part_is_made_once_and_counts_as_disk_space_not_as_download(self) -> None:
        self.assertEqual(self.row("made")["to_download_exact"], len(FILES["other.bin"]))
        self.assertEqual(self.run_cli("install", "made").returncode, 0)
        self.assertTrue((self.models / "made/ok").is_file())
        FakeHub.log.clear()
        self.assertEqual(self.run_cli("install", "made").returncode, 0)
        self.assertEqual(FakeHub.log, [], "nothing is fetched twice")

    def test_a_source_is_fetched_for_the_conversion_and_goes_after_it(self) -> None:
        before = self.row("conv")
        self.assertEqual((before["to_download_exact"], before["state"], before["percent"]), (len(BIG), "missing", 0))
        self.models.mkdir()
        (self.models / "fail").touch()
        self.assertEqual(self.run_cli("install", "conv").returncode, 1)
        self.assertTrue((self.models / "raw/big.bin").is_file(), "a failed conversion keeps what was downloaded")
        self.assertEqual(self.row("conv")["to_download_exact"], 0)
        (self.models / "fail").unlink()
        FakeHub.log.clear()
        self.assertEqual(self.run_cli("install", "conv").returncode, 0)
        self.assertEqual(FakeHub.log, [], "the source is not fetched again")
        self.assertFalse((self.models / "raw/big.bin").exists())
        after = self.row("conv")
        self.assertEqual((after["state"], after["percent"], after["to_download_exact"], after["size_gb"]), ("installed", 100, 0, before["size_gb"]))
        self.assertTrue(self.ask("delete", "conv")["ok"])
        self.assertEqual(self.row("conv")["state"], "missing")

    def test_a_file_of_the_wrong_size_does_not_count(self) -> None:
        self.run_cli("install", "one")
        (self.models / "one/big.bin").write_bytes(BIG[:-1])
        self.assertNotEqual(self.row("one")["state"], "installed")
        self.run_cli("install", "one")
        self.assertEqual((self.models / "one/big.bin").read_bytes(), BIG)

    def test_a_download_that_died_is_shown_as_stopped(self) -> None:
        state = self.studio / "model_state"
        state.mkdir()
        (state / "one.json").write_text(json.dumps({"state": "downloading", "pid": 2**22 + 12345, "started": time.time() - 60}))
        self.assertEqual(self.row("one")["state"], "stopped")

    def test_only_this_page_and_the_command_line_may_order(self) -> None:
        spec = importlib.util.spec_from_file_location("model_manager_t", self.studio / "model_manager.py")
        mod = importlib.util.module_from_spec(spec)
        kept, path = sys.modules.pop("model_list", None), list(sys.path)
        try:
            spec.loader.exec_module(mod)
        finally:
            sys.modules.pop("model_list", None)
            sys.path[:] = path
            if kept:
                sys.modules["model_list"] = kept
        self.assertTrue(mod.own_page({"Host": "127.0.0.1:8097"}))
        self.assertTrue(mod.own_page({"Host": "localhost:8097", "Origin": "http://localhost:8097"}))
        self.assertFalse(mod.own_page({"Host": "127.0.0.1:8097", "Origin": "https://example.org"}))
        self.assertFalse(mod.own_page({"Host": "example.org:8097"}))


class RealList(unittest.TestCase):
    """The list of this studio, read only."""

    def test_every_model_can_be_described(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            done = subprocess.run([sys.executable, "-c", "import json, model_manager as m; print(json.dumps([m.overview(), "
                                   "[[r['repo'], r['revision'], r['sha256'], r['size']] for p in m.model_list.PARTS.values() if p['kind'] == 'files' for r in m.rows(p)]]))"],
                                  cwd=ROOT, env={**os.environ, "HOME": tmp, "HALO_MODELS_DIR": tmp, "HALO_MODEL_STATE": tmp + "/state"}, capture_output=True, text=True, timeout=60)
        self.assertEqual(done.returncode, 0, done.stderr)
        view, files = json.loads(done.stdout)
        self.assertTrue(view["models"])
        for m in view["models"]:
            self.assertGreater(m["size_gb"], 0, m["id"])
            self.assertGreater(m["ram_gib"], 0, m["id"])
            self.assertTrue(m["license"] and m["license_url"].startswith("https://") and m["about"], m["id"])
        for repo, revision, sha, size in files:
            self.assertRegex(revision, r"^[0-9a-f]{40}$", repo)
            if size > 100_000_000:
                self.assertRegex(sha or "", r"^[0-9a-f]{64}$", repo)


if __name__ == "__main__":
    unittest.main()
