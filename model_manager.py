#!/usr/bin/env python3
"""Download and delete the models of this studio: the "Models" window of the page, the `models` command and install.sh use this file.

    python3 model_manager.py list                 every model with its size and state
    python3 model_manager.py install ID [ID ...]  download here and now (what install.sh runs)
    python3 model_manager.py download ID          the same in the background; `list` shows the progress
    python3 model_manager.py cancel ID            stop a download; the part that is here is kept
    python3 model_manager.py delete ID            move the model's files to the Trash
    python3 model_manager.py use ID               choose between models that do the same job

The same file is in HaloImageStudio, HaloVideoStudio and HaloVoiceStudio; what a studio offers is in its model_list.py:

  MODELS  what the user sees. Each one is made of parts; a part that two models share is downloaded once and deleted with the last.
  PARTS   {"kind": "files", "manifest": file}   weights: one line per file, repo@revision|path|size|sha256 or -|place
          {"kind": "archive", ...}              one packed file from the web that is checked, then unpacked
          {"kind": "made", ...}                 files that a command makes from other parts (a conversion);
                                                 "source": file = a list like a manifest: downloaded for the command, deleted after it
          {"kind": "env", ...}                  a Python environment; it stays when a model is deleted (small, and shared)

A model is "installed" only when every file is there with its exact size. Downloads go on where they stopped, big files are
checked with sha256, and one model is downloaded at a time. Standard library only.
"""
from __future__ import annotations

import fcntl
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tarfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import model_list  # noqa: E402

STATE = Path(os.environ.get("HALO_MODEL_STATE", ROOT / "model_state"))      # progress, logs, the choice of `use`
TRASH = os.environ.get("HALO_TRASH")                             # for the tests: a folder in place of the real Trash
HF = os.environ.get("HALO_HF_URL", "https://huggingface.co")
TOKEN_FILE = Path(os.environ.get("HF_TOKEN_PATH") or Path(os.environ.get("HF_HOME") or "~/.cache/huggingface").expanduser() / "token")
RETRIES = int(os.environ.get("HALO_DOWNLOAD_RETRIES", "40"))     # in a row without one new byte
PAUSE = float(os.environ.get("HALO_DOWNLOAD_PAUSE", "5"))
SPARE_GB = 2.0                                                   # disk space that must stay free
ACTIVE = ("queued", "downloading")
GB = 1e9


class Problem(Exception):
    """Something the user can act on: `error` says what, `hint` what to do."""

    def __init__(self, error: str, hint: str = "") -> None:
        super().__init__(error)
        self.error, self.hint = error, hint


# ── what is on this Mac ───────────────────────────────────────────────────────────────────────────────────

def models() -> list[dict]:
    return model_list.MODELS


def model(mid: str) -> dict:
    found = next((m for m in models() if m["id"] == mid), None)
    if found is None:
        raise Problem(f"unknown model '{mid}'", "models: " + ", ".join(m["id"] for m in models()))
    return found


def parts_of(m: dict) -> list[tuple[str, dict]]:
    return [(pid, model_list.PARTS[pid]) for pid in m["parts"]]


def rows(part: dict) -> list[dict]:
    """The files of a `files` part. Places are written as ~/Models/...; model_list.place() moves them when the user chose another folder."""
    out = []
    for line in (ROOT / part["manifest"]).read_text(encoding="utf-8").splitlines():
        cells = line.strip().split("|")
        if len(cells) == 5 and not line.startswith("#"):
            repo, _, revision = cells[0].partition("@")
            out.append({"repo": repo, "revision": revision or "main", "path": cells[1], "size": int(cells[2]), "sha256": None if cells[3] == "-" else cells[3],
                        "dest": Path(model_list.place(cells[4])).expanduser()})
    return out


def source_rows(part: dict) -> list[dict]:
    """What a `made` part is made from, when that is downloaded for it alone."""
    return rows({"manifest": part["source"]}) if part.get("source") else []


def part_file(dest: Path) -> Path:
    return dest.with_name(dest.name + ".part")


def size_of(path: Path) -> int:
    try:
        return path.stat().st_size
    except OSError:
        return 0


def ready(part: dict) -> bool:
    kind = part["kind"]
    if kind == "files":
        return all(size_of(r["dest"]) == r["size"] and r["dest"].is_file() for r in rows(part))
    if kind == "env":
        python = Path(part["path"]) / "bin/python"
        return python.exists() and all(any(Path(part["path"]).glob(f"lib/python3*/site-packages/{name}")) for name in part.get("needs", []))
    return all(Path(p).exists() for p in part["check"])     # made, archive


def here(all_rows: list[dict]) -> tuple[int, int]:
    have = sum(min(r["size"], size_of(r["dest"]) or size_of(part_file(r["dest"]))) for r in all_rows)
    return have, sum(r["size"] for r in all_rows)


def sizes(part: dict) -> tuple[int, int]:
    """(bytes that are here, bytes when complete); the source of a `made` part counts until it is made."""
    if part["kind"] == "files":
        return here(rows(part))
    total = int(part["size_gb"] * GB) if "size_gb" in part else int(part.get("size", 0))
    if ready(part):
        return total, total
    have, source = here(source_rows(part))
    return have, total + source


def read_state(mid: str) -> dict:
    try:
        d = json.loads((STATE / f"{mid}.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"state": "none"}
    d.setdefault("state", "none")
    if d["state"] in ACTIVE and not alive(d.get("pid")) and time.time() - d.get("started", 0) > 10:
        d["state"] = "stopped"          # the Mac was restarted or the download was killed: `download` goes on from there
    return d


def write_state(mid: str, **fields) -> None:
    STATE.mkdir(parents=True, exist_ok=True)
    path = STATE / f"{mid}.json"
    try:
        d = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        d = {}
    d.update(fields)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def alive(pid) -> bool:
    try:
        os.kill(int(pid), 0)
        return True
    except PermissionError:
        return True
    except (OSError, TypeError, ValueError):
        return False


def installed(m: dict) -> bool:
    return all(ready(p) for _, p in parts_of(m))


def chosen(group: str) -> str | None:
    """The model of a group (`choice` in model_list.py) that jobs use: the user's choice while it is installed, else the first installed one."""
    members = [m for m in models() if m.get("choice") == group]
    try:
        pick = json.loads((STATE / "choice.json").read_text(encoding="utf-8")).get(group)
    except (OSError, ValueError, AttributeError):
        pick = None
    have = [m["id"] for m in members if installed(m)]
    return pick if pick in have else have[0] if have else None


def ram_gib() -> float:
    try:
        return int(subprocess.run(["/usr/sbin/sysctl", "-n", "hw.memsize"], capture_output=True, text=True, timeout=5).stdout) / 2**30
    except (OSError, ValueError, subprocess.SubprocessError):
        return 0.0


def free_bytes(m: dict) -> int:
    """Free space where the model goes (its folder may not exist yet)."""
    where = next((r["dest"] for _, p in parts_of(m) if p["kind"] == "files" for r in rows(p)), Path.home())
    while not where.exists():
        where = where.parent
    return shutil.disk_usage(where).free


def describe(m: dict, ram: float) -> dict:
    have = total = fetched = passing = 0
    missing = []
    for pid, p in parts_of(m):
        h, t = sizes(p)
        have, total = have + h, total + t
        if p["kind"] != "made":
            fetched += t - h
        elif not ready(p):
            got, source = here(source_rows(p))
            fetched, passing = fetched + source - got, passing + source
        if not ready(p):
            missing.append(pid)
    dl = read_state(m["id"])
    if not missing:
        state = "installed"
    elif dl["state"] in ("queued", "downloading", "error", "stopped", "cancelled"):
        state = dl["state"]
    else:
        state = "missing"
    own = [p for pid, p in parts_of(m) if p["kind"] != "env" and pid not in needed_by_others(m["id"])]
    row = {k: m.get(k) for k in ("id", "title", "about", "license", "license_url", "notice", "warning", "gated", "ram_gib", "choice")}
    row.update(state=state, size_gb=round((total - passing) / GB, 1), to_download_gb=round(max(fetched, 0) / GB, 1), to_download_exact=max(fetched, 0),
               percent=round(100 * have / total, 1) if total else 100.0, step=dl.get("step") if state in ACTIVE else None,
               error=dl.get("error") if state == "error" else None, hint=dl.get("hint") if state == "error" else None,
               can_delete=state not in ACTIVE and any(paths_of(p) for p in own),
               in_use=bool(m.get("choice")) and chosen(m["choice"]) == m["id"],
               too_big=bool(ram and m.get("ram_gib") and m["ram_gib"] > ram * 0.8),
               where=m.get("where") and str(Path(model_list.place(m["where"])).expanduser()))
    return row


def overview() -> dict:
    ram = ram_gib()
    data = [describe(m, ram) for m in models()]
    fits = [d for d in data if d["choice"] and d["ram_gib"] and ram and d["ram_gib"] <= ram * 0.5]
    for d in data:
        same = [f for f in fits if f["choice"] == d["choice"]]
        d["recommended"] = bool(d["choice"] and same and max(same, key=lambda f: f["ram_gib"]) is d)
    return {"ok": True, "studio": model_list.STUDIO, "ram_gib": round(ram, 1),
            "disk_free_gb": round(shutil.disk_usage(Path.home()).free / GB, 1), "models": data,
            "nothing_installed": not any(d["state"] == "installed" for d in data),
            "missing_tools": [t for t in model_list.TOOLS if not find_tool(t["name"])],
            "has_token": bool(os.environ.get("HF_TOKEN")) or TOKEN_FILE.is_file()}


# ── download ──────────────────────────────────────────────────────────────────────────────────────────────

def find_tool(name: str) -> str | None:
    """An app opened from the Finder gets a short PATH, so the usual places are looked at too."""
    extra = [str(Path.home() / ".local/bin"), "/opt/homebrew/bin", "/usr/local/bin", str(ROOT / ".tools/bin")]
    return shutil.which(name, path=os.pathsep.join([os.environ.get("PATH", ""), *extra]))


class SameHostToken(urllib.request.HTTPRedirectHandler):
    """Hugging Face sends big files from another host: the user's token must not go there."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        new = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new is not None and urllib.parse.urlsplit(newurl).hostname != urllib.parse.urlsplit(req.full_url).hostname:
            new.remove_header("Authorization")
        return new


OPENER = urllib.request.build_opener(SameHostToken)


def token() -> str:
    try:
        return os.environ.get("HF_TOKEN") or TOKEN_FILE.read_text(encoding="utf-8").strip()
    except OSError:
        return ""


def fetch(url: str, dest: Path, size: int, sha256: str | None, name: str, private: bool = False) -> None:
    """One file: goes on where the .part ends, tries again when the line drops, checks size and sha256, then gives it its real name."""
    if dest.is_file() and size_of(dest) == size:
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = part_file(dest)
    idle = damaged = 0
    while True:
        start = size_of(part)
        if start > size:
            part.unlink()
            continue
        if start == size:
            if sha256 is None or sha256_of(part) == sha256:
                part.touch()
                part.replace(dest)
                return
            part.unlink()
            damaged += 1
            if damaged > 2:
                raise Problem(f"{name}: the downloaded file is damaged", "Try again later; the source may have changed the file.")
            continue
        headers = {"User-Agent": "halo-studio-models"}
        if start:
            headers["Range"] = f"bytes={start}-"
        if private and token():
            headers["Authorization"] = f"Bearer {token()}"
        try:
            with OPENER.open(urllib.request.Request(url, headers=headers), timeout=60) as resp:
                mode = "ab" if start and resp.status == 206 else "wb"       # a server without Range starts again
                with open(part, mode) as out:
                    while block := resp.read(1 << 20):
                        out.write(block)
        except urllib.error.HTTPError as exc:
            if exc.code in (401, 403):
                raise Problem(f"{name}: Hugging Face refused the download ({exc.code})",
                              "Open the model's page, accept its licence, then give a token of the same account.") from None
            if exc.code == 404:
                raise Problem(f"{name}: the file is no longer at its source", "Get a newer version of this studio.") from None
            if exc.code == 416:
                part.unlink(missing_ok=True)
        except OSError as exc:
            if getattr(exc, "errno", None) == 28:
                raise Problem("The disk is full", "Free some space, then press download again: it goes on where it stopped.") from None
        except Exception as exc:            # http.client.IncompleteRead and friends: the line dropped
            print(f"{name}: {type(exc).__name__}", flush=True)
        if size_of(part) > start:
            idle = 0
            continue
        idle += 1
        if idle >= RETRIES:
            raise Problem(f"{name}: no connection to {urllib.parse.urlsplit(url).hostname}", "Check the network, then press download again: it goes on where it stopped.")
        time.sleep(PAUSE)


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(8 << 20):
            digest.update(block)
    return digest.hexdigest()


def run(command: list, env: dict | None = None) -> None:
    print("$", " ".join(str(c) for c in command), flush=True)
    path = os.pathsep.join([str(Path.home() / ".local/bin"), "/opt/homebrew/bin", "/usr/local/bin", str(ROOT / ".tools/bin"), os.environ.get("PATH", "")])
    done = subprocess.run([str(c) for c in command], cwd=ROOT, env={**os.environ, "PATH": path, **(env or {})}, stdin=subprocess.DEVNULL)
    if done.returncode:
        raise Problem(f"a setup step failed: {Path(str(command[0])).name}", f"The reason is at the end of the log in {STATE}. Press download again after fixing it.")


def need_uv() -> None:
    """uv makes the Python environments. When it is not on this Mac a copy is put inside the studio's folder (.tools)."""
    if find_tool("uv"):
        return
    run([sys.executable, "-m", "venv", ROOT / ".tools"])
    run([ROOT / ".tools/bin/python", "-m", "pip", "install", "--quiet", "uv"])


def fetch_part(part: dict) -> None:
    kind = part["kind"]
    if kind == "files":
        for r in rows(part):
            fetch(f"{HF}/{r['repo']}/resolve/{r['revision']}/{urllib.parse.quote(r['path'])}", r["dest"], r["size"], r["sha256"], r["path"], private=bool(part.get("gated")))
    elif kind == "archive":
        packed = Path(part["dest"])
        fetch(part["url"], packed, part["size"], part["sha256"], packed.name)
        folder = Path(part["unpack"])
        folder.mkdir(parents=True, exist_ok=True)
        with tarfile.open(packed) as tar:
            tar.extractall(folder, filter="data") if hasattr(tarfile, "data_filter") else tar.extractall(folder)
        packed.unlink()
    elif kind == "made":
        for r in source_rows(part):
            fetch(f"{HF}/{r['repo']}/resolve/{r['revision']}/{urllib.parse.quote(r['path'])}", r["dest"], r["size"], r["sha256"], r["path"])
        for command in part["run"] if isinstance(part["run"][0], list) else [part["run"]]:
            run(command)
    else:
        need_uv()
        for command in part["run"]:
            run(command, part.get("vars"))
    if not ready(part):
        raise Problem("a setup step ended but its files are not there", f"The log in {STATE} says why.")
    if kind == "made":
        for r in source_rows(part):
            r["dest"].unlink(missing_ok=True)


def install(mid: str) -> None:
    """Everything of one model that is missing, here and now. The order in model_list.py is the order of the work."""
    m = model(mid)
    lack = sum(t - h for h, t in (sizes(p) for _, p in parts_of(m)))
    if lack and lack + SPARE_GB * GB > free_bytes(m):
        raise Problem(f"Not enough disk space: {lack / GB:.1f} GB to download", f"Free is {free_bytes(m) / GB:.1f} GB. Delete a model that you do not use.")
    for pid, part in parts_of(m):
        if not ready(part):
            write_state(mid, step=part.get("title", pid))
            print(f"▶ {part.get('title', pid)}", flush=True)
            fetch_part(part)


def worker(mid: str) -> int:
    """Waits for its turn (one download at a time), then installs. The background process of `download`, and `install` in a Terminal."""
    write_state(mid, state="queued", pid=os.getpid())
    with open(STATE / ".lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        write_state(mid, state="downloading")
        try:
            install(mid)
            write_state(mid, state="done", error=None, hint=None, step=None, finished=time.time())
            return 0
        except Problem as exc:
            write_state(mid, state="error", error=exc.error, hint=exc.hint, finished=time.time())
            return 1
        except Exception as exc:
            write_state(mid, state="error", error=f"{type(exc).__name__}: {exc}", hint=f"See the log in {STATE}", finished=time.time())
            raise


def start(mid: str, hf_token: str = "") -> dict:
    m = model(mid)
    if read_state(mid)["state"] in ACTIVE:
        return {"ok": True, "id": mid, "state": "downloading", "note": "already on its way"}
    if installed(m):
        return {"ok": True, "id": mid, "state": "installed"}
    if m.get("gated") and not hf_token and not token():
        raise Problem("This model needs a Hugging Face token", f"Accept the licence at {m['license_url']}, then give a token of the same account (it is used once and not saved).")
    if hf_token and not re.fullmatch(r"[\w-]{8,200}", hf_token):
        raise Problem("That is not a Hugging Face token", "It begins with hf_ and has no spaces.")
    STATE.mkdir(parents=True, exist_ok=True)
    write_state(mid, state="queued", pid=None, started=time.time(), finished=None, error=None, hint=None, step=None)
    env = {**os.environ, **({"HF_TOKEN": hf_token} if hf_token else {})}
    awake = ["/usr/bin/caffeinate", "-i"] if Path("/usr/bin/caffeinate").exists() else []
    with open(STATE / f"{mid}.log", "ab") as log:
        child = subprocess.Popen([*awake, sys.executable, str(Path(__file__).resolve()), "_worker", mid], stdin=subprocess.DEVNULL, stdout=log,
                                 stderr=subprocess.STDOUT, start_new_session=True, env=env)     # it outlives the page and the server
    threading.Thread(target=child.wait, daemon=True).start()     # no zombie while the server lives
    write_state(mid, group=child.pid, pid=child.pid)
    return {"ok": True, "id": mid, "state": "queued"}


def cancel(mid: str) -> dict:
    model(mid)
    d = read_state(mid)
    if d["state"] not in ACTIVE:
        return {"ok": True, "id": mid, "state": d["state"], "note": "nothing to stop"}
    try:
        if d.get("group"):
            os.killpg(int(d["group"]), signal.SIGTERM)
        else:                               # install.sh in a Terminal window
            os.kill(int(d["pid"]), signal.SIGTERM)
    except (OSError, KeyError, TypeError, ValueError):
        pass
    write_state(mid, state="cancelled", finished=time.time(), step=None)
    return {"ok": True, "id": mid, "state": "cancelled", "note": "what is here is kept; download again goes on from there"}


# ── delete and choose ─────────────────────────────────────────────────────────────────────────────────────

def paths_of(part: dict) -> list[Path]:
    if part["kind"] == "files":
        return [q for r in rows(part) for q in (r["dest"], part_file(r["dest"])) if q.is_file()]
    if part["kind"] == "env":
        return []
    extra = [q for r in source_rows(part) for q in (r["dest"], part_file(r["dest"]))] if part["kind"] == "made" else []
    whole = [Path(p) for p in part["remove"]]
    return [q for q in whole + [e for e in extra if not any(e.is_relative_to(w) for w in whole)] if q.exists()]


def needed_by_others(mid: str) -> set[str]:
    """Parts that another model, installed or downloading, still needs."""
    others = [o for o in models() if o["id"] != mid and (installed(o) or read_state(o["id"])["state"] in ACTIVE)]
    return {pid for o in others for pid in o["parts"]}


def to_trash(folder: Path) -> None:
    """macOS itself moves it: a program may not write into ~/.Trash, and an outside disk has a Trash of its own."""
    if TRASH:
        Path(TRASH).mkdir(parents=True, exist_ok=True)
        shutil.move(str(folder), TRASH)
        return
    script = ("function run(a){ObjC.import('Foundation');const e=Ref();"
              "if(!$.NSFileManager.defaultManager.trashItemAtURLResultingItemURLError($.NSURL.fileURLWithPath(a[0]),null,e))"
              "throw new Error(ObjC.unwrap(e[0].localizedDescription))}")
    done = subprocess.run(["/usr/bin/osascript", "-l", "JavaScript", "-e", script, str(folder)], capture_output=True, text=True)
    if done.returncode or folder.exists():
        raise Problem("The Trash did not take the files", f"They are in {folder}. Delete that folder in the Finder. ({done.stderr.strip()[-160:]})")


def delete(mid: str) -> dict:
    """The model's own files go to the Trash (put them back from there to undo). Parts that another installed model needs stay."""
    m = model(mid)
    if read_state(mid)["state"] in ACTIVE:
        raise Problem("The model is downloading", "Stop the download first.")
    needed = needed_by_others(mid)
    targets = [q for pid, p in parts_of(m) if pid not in needed for q in paths_of(p)]
    if not targets:
        return {"ok": True, "id": mid, "state": "missing", "freed_gb": 0, "trash": None, "note": "nothing on this Mac belongs to this model alone"}
    # first into one folder on the same disk, so that the Trash shows one thing with a clear name
    home = Path(os.path.commonpath([q.parent for q in targets]))
    name = f"{model_list.STUDIO} {mid} {time.strftime('%Y-%m-%d %H.%M.%S')}"
    pack, freed = home / name, 0
    for q in targets:
        freed += size_of(q) if q.is_file() else sum(size_of(f) for f in q.rglob("*") if f.is_file())
        goal = pack / q.relative_to(home)
        goal.parent.mkdir(parents=True, exist_ok=True)
        os.replace(q, goal)
    to_trash(pack)
    for folder in {f for q in targets for f in q.parents}:          # empty folders left behind, never the models folder itself
        if folder.is_dir() and folder.is_relative_to(home):
            left = [f for f in folder.rglob("*") if not f.is_dir()]
            if not left and folder.name not in ("Models", "AudioStudio", "ImageStudio", "hub", ".cache"):
                shutil.rmtree(folder, ignore_errors=True)
    write_state(mid, state="none", step=None, error=None, hint=None)
    return {"ok": True, "id": mid, "state": "missing", "freed_gb": round(freed / GB, 1), "trash": name,
            "note": "In the Trash. Empty the Trash to get the disk space back; put the files back from there to undo."}


def use(mid: str) -> dict:
    m = model(mid)
    if not m.get("choice"):
        raise Problem(f"{m['title']} has nothing to choose from", "Only models that do the same job can be chosen between.")
    if not installed(m):
        raise Problem(f"{m['title']} is not downloaded", "Download it first.")
    STATE.mkdir(parents=True, exist_ok=True)
    path = STATE / "choice.json"
    try:
        picks = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        picks = {}
    picks[m["choice"]] = mid
    path.write_text(json.dumps(picks), encoding="utf-8")
    return {"ok": True, "id": mid, "in_use": True, "note": "used from the next job on"}


def request(body: dict, busy: bool = False) -> dict:
    """What the server hands over from the page and the command line. Never raises for a user's mistake."""
    action, mid = str(body.get("action") or "list"), str(body.get("id") or "")
    try:
        if action == "list":
            return overview()
        if action == "download":
            return start(mid, str(body.get("token") or "").strip())
        if action == "cancel":
            return cancel(mid)
        if action == "delete":
            if busy:
                raise Problem("The studio is working", "Wait until the job has ended, then delete the model.")
            return delete(mid)
        if action == "use":
            return use(mid)
        raise Problem(f"unknown action '{action}'", "list, download, cancel, delete, use")
    except Problem as exc:
        return {"ok": False, "error": exc.error, "hint": exc.hint}


def own_page(headers) -> bool:
    """True for this studio's page and for the command line. Another web site that is open in the browser may not download or delete."""
    host, origin = headers.get("Host") or "", headers.get("Origin")
    return host.rsplit(":", 1)[0] in ("127.0.0.1", "localhost") and (not origin or urllib.parse.urlsplit(origin).netloc == host)


def text(data: dict) -> str:
    words = {"installed": "installed", "missing": "-", "queued": "waiting", "downloading": "downloading", "error": "failed", "stopped": "stopped", "cancelled": "stopped"}
    lines = [f"{'ID':18} {'STATE':12} {'SIZE':>8}  MODEL"]
    for m in data["models"]:
        state = f"{words[m['state']]} {m['percent']:.0f}%" if m["state"] in ACTIVE else words[m["state"]]
        lines.append(f"{m['id']:18} {state:12} {m['size_gb']:>5.1f} GB  {m['title']}{'  (in use)' if m['in_use'] else ''}")
    return "\n".join(lines + [f"free disk space: {data['disk_free_gb']:.0f} GB"])


def main(argv: list[str]) -> int:
    action = argv[0] if argv else "list"
    if action == "_worker":
        return worker(argv[1])
    if action == "install" and argv[1:]:
        for mid in argv[1:]:
            if mid not in [m["id"] for m in models()]:
                print(f"[error] unknown model '{mid}': " + ", ".join(m["id"] for m in models()), file=sys.stderr)
                return 1
            write_state(mid, group=None, started=time.time())
            if worker(mid):
                d = read_state(mid)
                print(f"[error] {d['error']}\n{d['hint']}", file=sys.stderr)
                return 1
        return 0
    if action not in ("list", "download", "cancel", "delete", "use"):
        print(__doc__)
        return 2
    out = request({"action": action, "id": argv[1] if argv[1:] else ""})
    print(text(out) if action == "list" else json.dumps(out, ensure_ascii=False))
    return 0 if out["ok"] else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
