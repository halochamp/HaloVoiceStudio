#!/usr/bin/env python3
"""Command-line channel to HaloVoiceStudio, so Claude Code (or any script) can order voices and sound by query.

Standard library only; run it with any python3. It starts the local server if it is not running.
Every command prints ONE JSON object on stdout (errors carry a `hint`); progress goes to stderr.

    voicestudio.py say "สวัสดีครับ วันนี้ SET50 ปิดที่ 1,420.55 จุด" [--engine drama3|omnivoice] [--voice default] [--speed 1.15] [--out a.m4a]
    voicestudio.py say "..." --design "female, young adult, low pitch" [--seed 7]    # OmniVoice designs a voice from traits (no clip needed)
    voicestudio.py say --file script.txt --engine omnivoice
    voicestudio.py wait <id>            # blocks at most 100 s per call: safe inside a 2-minute tool timeout; run it again
    voicestudio.py job <id> | jobs | gallery [--limit N] | cancel <id> | voices | engines | status
    voicestudio.py music "calm piano, 70 bpm" [--seconds 10-180] [--lyrics "..."|--lyrics-file f.txt] [--seed N] [--fast] [--bits 32|16|8]   # ACE-Step 1.5
    voicestudio.py sfx "rain on a tin roof, distant thunder" [--seconds 1-47] [--steps 10-200] [--negative "..."] [--seed N]   # Stable Audio Open 1.0
    voicestudio.py stop                 # closes the program (the server exits)

Speech takes about real time or longer; `say` gives the job id back after --timeout seconds (default 60) with status "running";
keep calling `wait <id>` until status is done, error or cancelled. --no-wait returns at once.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parent
PORT = int(os.environ.get("VOICESTUDIO_PORT", "8097"))
BASE = f"http://127.0.0.1:{PORT}"
WAIT_SLICE = 100

USAGE = """Usage (python3 voicestudio.py):
  say "text" | say --file script.txt   [--engine drama3|omnivoice] [--voice ID] [--speed 0.8-1.2, default 1.15 omnivoice; ignored by drama3]
                                       [--design "gender, age, pitch, whisper, accent" --seed N (OmniVoice)] [--name LABEL] [--no-wait] [--timeout S] [--out FILE.m4a]
                                       [--keep-pieces: also piece_NNNN.m4a per piece next to the job's audio.m4a (each paragraph is at least one piece)]
  wait <id> [--timeout S] [--out FILE.m4a]     blocks at most 100 s per call; repeat until status is done / error / cancelled
  job <id> | jobs | gallery [--limit N] | cancel <id> | voices | engines | status | stop
  models [list]                                every model with size, state and progress; `models download|cancel|delete|use ID` (delete = to the Trash)
  prep "text" | prep --file script.txt [--engine drama3|omnivoice] [--markdown]   show the exact pieces the voice model will read (no server, no GPU):
                                               check this before `say`, e.g. "ๆ" -> repeated word and digits -> Thai words for OmniVoice
  music "prompt" [--seconds 10-180] [--lyrics TEXT | --lyrics-file F] [--language en|th|..] [--seed N] [--fast] [--bits 32|16|8] [--name L] [--no-wait] [--out F.m4a]
                                               ACE-Step 1.5 (prompt in English works best; --fast skips the language model: less RAM/time, plainer plan;
                                               --bits 32 = highest quality, the default; and the least RAM (about 10 GiB);
                                               16 = bfloat16, 8 = bfloat16 + 8-bit DiT: no faster on long songs, about 15.5 GiB, 8 sounds a little different)
  sfx "prompt" [--seconds 1-47] [--steps 10-200] [--negative TEXT] [--seed N] [--name L] [--no-wait] [--out F.m4a]
                                               sound effects / ambience (Stable Audio Open 1.0, English prompts, 100 steps take ~27 s whatever the length, 47 s max).
                                               Licence: Stability AI Community License; when you show or share the result, display "Powered by Stability AI"
Engines: drama3 = Drama-3 Thai (default when it is installed): Thai + English, tone tags in brackets like [whispering], several speakers with <|speaker:1|>;
         omnivoice = Thai + English, voice design, speed (non-commercial licence). Voices: `voices`. Download or delete models: `models`.
Numbers: Thai text gets Thai number words automatically; English text keeps its digits (OmniVoice reads them in English).
Repetition mark: OmniVoice gets "ๆ" written out ("ค่อยๆ" -> "ค่อยค่อย") because it misreads the mark; on-screen text can keep "ๆ".
Design traits (one per group): gender male|female; age child|teenager|young adult|middle-aged|elderly; pitch very low|low|moderate|high|very high pitch;
style whisper; accent american|british|australian|chinese|canadian|indian|korean|portuguese|russian|japanese accent. `engines` lists them."""

HINTS = [
    ("not ready", "`models` lists what is on this Mac. Ask the user before `models download ID`: the files are big and each model has its own licence."),
    ("voice trait", "Use OmniVoice's own trait words, one per group, comma separated: see the design traits in `engines`."),
    ("Unknown voice", "List the voices with `voices` and pass one id with --voice."),
    ("text is required", "Give the words as an argument or with --file script.txt."),
    ("Unknown job", "List ids with `jobs` or `gallery`."),
    ("เชื่อมต่อเซิร์ฟเวอร์ไม่ได้", "The server did not answer; see server.log in the program folder."),
]


def hint_for(error: str, server_hint: str = "") -> str:
    local = next((h for key, h in HINTS if key in (error or "")), "")
    return "\n\n".join(part for part in (server_hint, local, USAGE) if part)


def fail(message: str, server_hint: str = "") -> None:
    print(json.dumps({"status": "error", "error": message, "hint": hint_for(message, server_hint)}, ensure_ascii=False, indent=1))
    sys.exit(1)


class Parser(argparse.ArgumentParser):
    def error(self, message: str):
        self.print_usage(sys.stderr)
        sys.stderr.write(f"error: {message}\n\n{USAGE}\n")
        sys.exit(2)


def call(path: str, body: dict | None = None, timeout: int = 60) -> dict:
    req = urllib.request.Request(BASE + path, None if body is None else json.dumps(body).encode(), {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.load(resp)
    except urllib.error.HTTPError as exc:
        try:
            return json.load(exc)
        except ValueError:
            return {"ok": False, "error": f"HTTP {exc.code}"}
    except (urllib.error.URLError, OSError) as exc:
        return {"ok": False, "error": f"เชื่อมต่อเซิร์ฟเวอร์ไม่ได้ ({type(exc).__name__}: {str(getattr(exc, 'reason', exc))[:80]})"}


def server_up() -> bool:
    with socket.socket() as sock:
        sock.settimeout(0.3)
        return sock.connect_ex(("127.0.0.1", PORT)) == 0


def ensure_server() -> None:
    if server_up():
        return
    log = open(ROOT / "server.log", "ab")
    subprocess.Popen([str(ROOT / "start.sh"), "--no-browser"], stdout=log, stderr=log, start_new_session=True)
    for _ in range(60):
        if server_up():
            return
        time.sleep(0.5)
    fail("เชื่อมต่อเซิร์ฟเวอร์ไม่ได้ (the server did not start)")


def check(resp: dict) -> dict:
    if resp.get("ok") is False or resp.get("error") and "job" not in resp and "items" not in resp:
        fail(resp.get("error", "request failed"), resp.get("hint", ""))
    return resp


def summary(job: dict, extra: dict | None = None) -> dict:
    out = {"status": job["status"], "id": job["id"], "stage": job.get("stage"), "message": job.get("message"),
           "percent": job.get("percent"), "pieces_done": job.get("pieces_done"), "pieces": job.get("pieces"),
           "eta_s": job.get("eta_s"), "params": job.get("params"), "warnings": job.get("warnings") or []}
    if job["status"] == "done":
        folder, files = Path(job["dir"]), job.get("files") or {}
        out.update({"audio": str(folder / files["audio"]) if "audio" in files else None,
                    "report": str(folder / files["report"]) if "report" in files else None,
                    "duration_sec": job.get("duration_sec"), "elapsed_sec": job.get("elapsed_sec")})
    elif job["status"] == "running":
        out["next"] = f"python3 {Path(__file__).resolve()} wait {job['id']}"
    elif job["status"] == "error":
        out["error"] = job.get("error")
        out["hint"] = hint_for(job.get("error") or "")
    if extra:
        out.update(extra)
    return out


def copy_out(result: dict, out: str | None) -> dict:
    if out and result.get("status") == "done" and result.get("audio"):
        target = Path(out).expanduser()
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(result["audio"], target)
        result["copied_to"] = str(target)
    return result


def wait_for(job_id: str, timeout: int, out: str | None, extra: dict | None = None) -> dict:
    deadline = time.monotonic() + min(max(timeout, 1), WAIT_SLICE)
    last = ""
    while True:
        job = check(call(f"/api/jobs/{job_id}"))["job"]
        line = f"{job['status']} {job.get('stage')} {job.get('pieces_done') or 0}/{job.get('pieces') or 0}"
        if line != last:
            sys.stderr.write(line + "\n")
            last = line
        if job["status"] in ("done", "error", "cancelled") or time.monotonic() >= deadline:
            return copy_out(summary(job, extra), out)
        time.sleep(2)


def submit(body: dict, args) -> dict:
    ensure_server()
    resp = check(call("/api/jobs", body, timeout=120))
    extra = {"warnings": resp.get("warnings") or []}
    if args.no_wait:
        return summary(resp["job"], extra)
    return wait_for(resp["job"]["id"], args.timeout, args.out, extra)


def prep_text(args) -> dict:
    """Run the job's own text preparation (engine/textprep.py in the speech env) without a server or a model."""
    text = args.text
    markdown = args.markdown
    if args.file:
        file = Path(args.file).expanduser()
        if not file.is_file():
            fail(f"--file not found: {args.file}")
        text = file.read_text(encoding="utf-8-sig")
        markdown = markdown or file.suffix.casefold() in {".md", ".markdown"}
    if not (text or "").strip():
        fail("prep needs text or --file")
    if args.engine not in ("drama3", "omnivoice"):
        fail("--engine must be drama3 or omnivoice")
    envs = Path(os.environ.get("VOICESTUDIO_ENVS", Path(os.environ.get("VOICESTUDIO_AUDIO_MODELS", Path.home() / "Models/AudioStudio")) / "envs"))
    python = Path(os.environ.get("VOICESTUDIO_PYTHON", envs / "speech/bin/python"))
    if not python.exists():
        fail(f"the speech env python is missing: {python} (run ./install.sh)")
    code = ("import json, sys; sys.path.insert(0, sys.argv[1]); import textprep as t\n"
            "paras, counts = t.clean_document(sys.stdin.read(), markdown=sys.argv[3] == '1')\n"
            "pieces, stats = t.plan_pieces(paras)\n"
            "print(json.dumps({'status': 'ok', 'engine': sys.argv[2], 'stats': stats, 'cleaned': counts,"
            " 'text': ' '.join(p['text'] for p in pieces), 'pieces': pieces}, ensure_ascii=False))")
    proc = subprocess.run([str(python), "-I", "-c", code, str(ROOT / "engine"), args.engine, "1" if markdown else "0"],
                          input=text, capture_output=True, text=True, timeout=120)
    if proc.returncode != 0:
        fail("text preparation failed: " + proc.stderr.strip()[-400:])
    return json.loads(proc.stdout)


def main() -> None:
    parser = Parser(prog="voicestudio.py", description="VoiceStudio command channel", add_help=False)
    sub = parser.add_subparsers(dest="cmd")
    say = sub.add_parser("say", add_help=False)
    say.add_argument("text", nargs="?")
    say.add_argument("--file")
    say.add_argument("--engine")
    say.add_argument("--voice")
    say.add_argument("--speed", type=float)
    say.add_argument("--design")
    say.add_argument("--seed", type=int)
    say.add_argument("--name")
    say.add_argument("--keep-pieces", action="store_true")
    for name in ("music", "sfx"):
        slot = sub.add_parser(name, add_help=False)
        slot.add_argument("prompt")
        slot.add_argument("--seconds", type=float)
        slot.add_argument("--steps", type=int)
        slot.add_argument("--negative")
        slot.add_argument("--lyrics")
        slot.add_argument("--lyrics-file")
        slot.add_argument("--language")
        slot.add_argument("--seed", type=int)
        slot.add_argument("--fast", action="store_true")
        slot.add_argument("--bits", type=int)
        slot.add_argument("--name")
    for sp in (say, *[sub.choices[n] for n in ("music", "sfx")]):
        sp.add_argument("--no-wait", action="store_true")
        sp.add_argument("--timeout", type=int, default=60)
        sp.add_argument("--out")
    wait = sub.add_parser("wait", add_help=False)
    wait.add_argument("id")
    wait.add_argument("--timeout", type=int, default=WAIT_SLICE)
    wait.add_argument("--out")
    for name in ("job", "cancel"):
        sub.add_parser(name, add_help=False).add_argument("id")
    for name in ("jobs", "status", "voices", "engines", "stop"):
        sub.add_parser(name, add_help=False)
    prep = sub.add_parser("prep", add_help=False)
    prep.add_argument("text", nargs="?")
    prep.add_argument("--file")
    prep.add_argument("--engine", default="drama3")
    prep.add_argument("--markdown", action="store_true")
    mod = sub.add_parser("models", add_help=False)
    mod.add_argument("action", nargs="?", default="list", choices=("list", "download", "cancel", "delete", "use"))
    mod.add_argument("id", nargs="?")
    gal = sub.add_parser("gallery", add_help=False)
    gal.add_argument("--limit", type=int, default=20)
    args = parser.parse_args()

    if args.cmd == "models":
        ensure_server()
        result = {"status": "ok", **check(call("/api/models") if args.action == "list" else call("/api/models", {"action": args.action, "id": args.id or ""}))}
    elif args.cmd == "say":
        text = args.text
        if args.file:
            file = Path(args.file).expanduser()
            if not file.is_file():
                fail(f"--file not found: {args.file}")
            text = file.read_text(encoding="utf-8-sig")
            args.name = args.name or file.stem
        body = {"text": text or ""}
        for key in ("engine", "voice", "speed", "name", "design", "seed"):
            if getattr(args, key) is not None:
                body[key] = getattr(args, key)
        if args.keep_pieces:
            body["keep_pieces"] = True
        result = submit(body, args)
    elif args.cmd in ("music", "sfx"):
        body = {"engine": "acestep" if args.cmd == "music" else "sao", "text": args.prompt}
        lyrics = args.lyrics
        if args.lyrics_file:
            file = Path(args.lyrics_file).expanduser()
            if not file.is_file():
                fail(f"--lyrics-file not found: {args.lyrics_file}")
            lyrics = file.read_text(encoding="utf-8-sig")
        if args.cmd == "sfx" and (args.lyrics or args.lyrics_file or args.language or args.fast or args.bits):
            fail("sfx takes --seconds, --steps, --negative, --seed, --name only")
        if args.bits is not None and args.bits not in (32, 16, 8):
            fail("--bits must be 32, 16 or 8 (32 = as shipped, 16 = bfloat16, 8 = bfloat16 + 8-bit DiT; 4 bit sounds too different)")
        if args.cmd == "music" and (args.steps or args.negative):
            fail("music does not take --steps / --negative (ACE-Step turbo always uses 8 steps)")
        for key, value in (("seconds", args.seconds), ("lyrics", lyrics), ("language", args.language), ("seed", args.seed), ("name", args.name),
                           ("steps", args.steps), ("negative", args.negative)):
            if value is not None:
                body[key] = value
        if args.fast:
            body["lm"] = False   # skip the language model: less RAM and time
        if args.bits is not None:
            body["bits"] = args.bits
        result = submit(body, args)
    elif args.cmd == "prep":
        result = prep_text(args)
    elif args.cmd == "wait":
        ensure_server()
        result = wait_for(args.id, args.timeout, args.out)
    elif args.cmd == "job":
        ensure_server()
        result = summary(check(call(f"/api/jobs/{args.id}"))["job"])
    elif args.cmd == "cancel":
        ensure_server()
        result = summary(check(call(f"/api/jobs/{args.id}/cancel", {}))["job"])
    elif args.cmd == "jobs":
        ensure_server()
        result = {"status": "ok", "jobs": [{k: j.get(k) for k in ("id", "status", "stage", "percent", "eta_s")} | {
            "engine": j["params"]["engine"], "text": j["params"]["text"][:60]} for j in check(call("/api/jobs"))["jobs"]]}
    elif args.cmd == "gallery":
        ensure_server()
        items = check(call("/api/gallery"))["items"][:max(1, args.limit)]
        result = {"status": "ok", "items": [{"id": j["id"], "engine": j["params"]["engine"], "voice": j["params"]["voice"],
                                             "text": j["params"]["text"][:60], "duration_sec": j.get("duration_sec"),
                                             "audio": str(Path(j["dir"]) / "audio.m4a")} for j in items]}
    elif args.cmd == "voices":
        ensure_server()
        result = {"status": "ok", "voices": check(call("/api/voices"))["voices"]}
    elif args.cmd in ("engines", "status"):
        ensure_server()
        resp = check(call("/api/status"))
        engines = {k: {f: v.get(f) for f in ("kind", "label", "ready", "reason", "hint", "download", "license") if v.get(f) not in (None, "")}
                   for k, v in resp["engines"].items()}
        result = {"status": "ok", "ready": resp["ready"], "engines": engines, "design_traits": resp["design_traits"], "estimates": resp["estimates"]}
        if args.cmd == "status":
            result.update(busy=resp["busy"], running_job=resp["running_job"], queued=resp["queued"], big_models_up=resp["big_models_up"])
    elif args.cmd == "stop":
        if not server_up():
            result = {"status": "stopped", "note": "VoiceStudio was not running (no memory held)"}
        else:
            resp = call("/api/quit", {})
            if resp.get("ok"):
                for _ in range(20):
                    if not server_up():
                        break
                    time.sleep(0.3)
                result = {"status": "stopped", "note": "VoiceStudio closed"}
            else:
                fail(resp.get("error", "could not stop"), resp.get("hint", ""))
    else:
        parser.error("choose a command")
    print(json.dumps(result, ensure_ascii=False, indent=1))
    if result.get("status") == "error":
        sys.exit(1)


if __name__ == "__main__":
    main()
