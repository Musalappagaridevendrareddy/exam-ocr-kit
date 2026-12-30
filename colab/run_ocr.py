"""
Colab driver: read the scanned exam papers on a GPU and keep every result on Google Drive.

Colab wipes its own disk when a session ends, so each finished paper's text is
copied to Drive at once. A new session skips every paper already on Drive and
carries on. PDFs come from the repo (bundled ones) or their official sites
(the rest), one at a time, just before they are read.

    python colab/run_ocr.py --out /content/drive/MyDrive/exam-ocr --mode sample
    python colab/run_ocr.py --out /content/drive/MyDrive/exam-ocr --mode full
"""

from __future__ import annotations

import argparse
import csv
import fnmatch
import json
import os
import shutil
import socket
import subprocess
import sys
import tarfile
import time
import zipfile
from pathlib import Path
from types import SimpleNamespace

import requests
import urllib3

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "backend" / "data" / "raw_papers"
sys.path.insert(0, str(ROOT / "backend" / "scripts"))
sys.path.insert(0, str(ROOT))
import ocr_vlm  # noqa: E402
import download_papers  # noqa: E402

# Same model files the Halo used, so the text matches.
MODELS = {
    "dots": ("SandLogicTechnologies/dots.mocr-GGUF", "dots.mocr-IQ4_NL.gguf", "mmproj-dotsmocr-bf16.gguf"),
    "tiny": ("Qwen/Qwen3-VL-2B-Instruct-GGUF", "Qwen3VL-2B-Instruct-Q4_K_M.gguf",
             "mmproj-Qwen3VL-2B-Instruct-Q8_0.gguf"),
}
# Ready-made Linux builds of the model server; "cudart" carries the CUDA runtime libraries.
SERVER_ASSETS = {
    "cuda": ["llama-*-bin-ubuntu-cuda-12*-x64.tar.gz", "cudart-llama-*-bin-ubuntu-cuda-12*-x64.tar.gz"],
    "cpu": ["llama-*-bin-ubuntu-x64.tar.gz"],
}
# Scratch space: Colab's own disk (wiped with the session); on Windows (the Halo) a folder in the kit.
WORK = Path(os.environ.get("OCR_WORK") or (ROOT / "work" if os.name == "nt" else "/content/ocr_work"))
lp = ocr_vlm.long_path  # Windows refuses paths over 260 characters without it; a no-op elsewhere
UA = {"User-Agent": "exam-ocr-kit"}


def say(msg: str) -> None:
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def download(url: str, dest: Path) -> Path:
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    with requests.get(url, stream=True, timeout=120, headers=UA) as r:
        r.raise_for_status()
        with part.open("wb") as fh:
            shutil.copyfileobj(r.raw, fh, 1 << 20)
    part.replace(dest)
    return dest


def server_binary(backend: str) -> tuple[Path, str]:
    """Download (once per session) the newest model-server build that has every asset we need."""
    target = WORK / f"llama-{backend}"
    found = [p for p in target.rglob("llama-server") if p.is_file()]
    if not found:
        releases = requests.get("https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=10",
                                headers=UA, timeout=60).json()
        for rel in releases:
            names = {a["name"]: a["browser_download_url"] for a in rel.get("assets", [])}
            picks = [next((u for n, u in names.items() if fnmatch.fnmatch(n, pat)), None)
                     for pat in SERVER_ASSETS[backend]]
            if all(picks):
                break
        else:
            raise RuntimeError(f"no llama.cpp release has a Linux {backend} build")
        for url in picks:
            say(f"downloading {url.rsplit('/', 1)[-1]}")
            tgz = download(url, WORK / "dl" / url.rsplit("/", 1)[-1])
            with tarfile.open(tgz) as tf:
                tf.extractall(target)
        found = [p for p in target.rglob("llama-server") if p.is_file()]
    exe = found[0]
    exe.chmod(0o755)
    libdirs = sorted({str(p.parent) for p in target.rglob("*.so*")} | {str(exe.parent)})
    return exe, ":".join(libdirs + [os.environ.get("LD_LIBRARY_PATH", "")])


def model_files(name: str) -> tuple[Path, Path]:
    repo, model, vision = MODELS[name]
    out = []
    for f in (model, vision):
        say(f"model file {f}")
        out.append(download(f"https://huggingface.co/{repo}/resolve/main/{f}", WORK / "models" / name / f))
    return out[0], out[1]


class Server:
    def __init__(self, args, log_dir: Path):
        self.args, self.log_dir, self.proc = args, log_dir, None
        self.url = f"http://127.0.0.1:{args.port}"

    def start(self, vision_on_gpu: bool = True) -> None:
        exe, libpath = server_binary(self.args.backend)
        model, vision = model_files(self.args.model)
        cmd = [str(exe), "-m", str(model), "--mmproj", str(vision), "--host", "127.0.0.1",
               "--port", str(self.args.port), "-ngl", str(self.args.gpu_layers), "-c", "32768",
               "-np", "1", "--alias", self.args.model]
        if not vision_on_gpu:
            cmd.append("--no-mmproj-offload")
        self.log_dir.mkdir(parents=True, exist_ok=True)
        log = (self.log_dir / "server.log").open("a", encoding="utf-8")
        log.write(f"\n===== {time.ctime()} {' '.join(cmd)}\n")
        log.flush()
        env = dict(os.environ, LD_LIBRARY_PATH=libpath)
        self.proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)
        for _ in range(300):
            if self.proc.poll() is not None:
                raise RuntimeError(f"model server stopped at start; see {self.log_dir / 'server.log'}")
            try:
                if requests.get(self.url + "/health", timeout=3).status_code == 200:
                    say("model server is up")
                    return
            except requests.RequestException:
                pass
            time.sleep(2)
        raise RuntimeError("model server did not start within 10 minutes")

    def stop(self) -> None:
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(30)
            except subprocess.TimeoutExpired:
                self.proc.kill()

    def gpu_in_use(self) -> bool:
        """Ask the GPU itself whether the model server holds memory on it (the log wording varies)."""
        try:
            r = subprocess.run(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
                               capture_output=True, text=True, timeout=30)
        except (OSError, subprocess.TimeoutExpired):
            return False
        return str(self.proc.pid) in r.stdout.split()


def ocr_args(args) -> SimpleNamespace:
    return SimpleNamespace(model=args.model, tag=args.tag, pages=args.pages,
                           api_url=f"http://127.0.0.1:{args.port}/v1", dpi=150, max_tokens=14000,
                           timeout=1800, prompt=ocr_vlm.PROMPT, force=False, parallel=1, max_split=2)


def self_test(args) -> None:
    """Read one clean English page (GATE); raises if the server cannot read images."""
    import fitz
    doc = fitz.open(RAW / "gate/2021/Question_Papers/MA.pdf")
    png = doc[3].get_pixmap(dpi=100).tobytes("png")
    doc.close()
    quick = ocr_args(args)
    quick.max_tokens, quick.timeout = 600, 600
    try:
        text = ocr_vlm.ocr_page(png, quick)
    except ocr_vlm.PageCutOff:
        text = "x" * 600  # it was still writing text when cut off: the server reads images
    if len(text) < 20:
        raise RuntimeError(f"self-test page came back almost empty: {text!r}")
    say(f"self-test page read OK ({len(text)} characters)")


def seed(out: Path) -> int:
    """Copy the texts already produced (Halo + Colab runs), so those papers are not read twice."""
    n = 0
    for z in sorted((ROOT / "seed").glob("*.zip")):
        with zipfile.ZipFile(z) as zf:
            for name in zf.namelist():
                if not name.lower().endswith(".pdf.ocr.txt"):
                    continue
                dest = out / "text" / name
                if not os.path.exists(lp(dest)):
                    os.makedirs(lp(dest.parent), exist_ok=True)
                    with open(lp(dest), "wb") as fh:
                        fh.write(zf.read(name))
                    n += 1
    return n


class DriveGone(RuntimeError):
    """Google Drive stopped accepting files; stop instead of reading papers that cannot be saved."""


class Store:
    """
    Results live in a local mirror first and are then copied to Drive, with
    retries. A Drive hiccup costs nothing; Drive gone for good stops the run
    (every later save would fail too), and the next start sends what is left.
    """

    def __init__(self, drive_dir: Path):
        self.drive, self.local = drive_dir, WORK / "out"
        self.local.mkdir(parents=True, exist_ok=True)
        self.strikes = 0
        for name in ("failed.csv", "report_text.csv", "report_sample.csv"):
            if (self.drive / name).exists() and not (self.local / name).exists():
                shutil.copyfile(self.drive / name, self.local / name)

    def _copy(self, rel: str) -> bool:
        for attempt in range(3):
            try:
                dest = self.drive / rel
                os.makedirs(lp(dest.parent), exist_ok=True)
                shutil.copyfile(lp(self.local / rel), lp(dest))
                return True
            except OSError as e:
                say(f"Google Drive did not accept {rel} ({e}); retrying")
                time.sleep(10 * (attempt + 1))
        return False

    def put(self, rel: str) -> None:
        """Send one local file to Drive; three files in a row refused = Drive is gone."""
        if self._copy(rel):
            self.strikes = 0
            return
        self.strikes += 1
        if self.strikes >= 3:
            raise DriveGone("Google Drive stopped accepting files. Nothing is lost: run the notebook again "
                            "(cell 2 reconnects Drive) and it sends the waiting files first.")

    def save_text(self, src: Path, rel: str) -> None:
        dest = self.local / rel
        os.makedirs(lp(dest.parent), exist_ok=True)
        shutil.copyfile(lp(src), lp(dest))
        self.put(rel)

    def append_row(self, name: str, row: dict) -> None:
        path = self.local / name
        new = not path.exists()
        with path.open("a", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(row))
            if new:
                w.writeheader()
            w.writerow(row)
        self.put(name)

    def rows(self, name: str) -> list[dict]:
        path = self.local / name
        if not path.exists():
            return []
        with path.open(encoding="utf-8") as fh:
            return list(csv.DictReader(fh))

    def flush_waiting(self, sub: str) -> int:
        """Texts left on this runtime's disk by a session that lost Drive."""
        n, prefix = 0, lp(self.local)
        for dirpath, _, files in os.walk(lp(self.local / sub)):
            for fn in files:
                if not fn.endswith(".txt"):
                    continue
                rel = os.path.join(dirpath, fn)[len(prefix) + 1:].replace(os.sep, "/")
                if not os.path.exists(lp(self.drive / rel)):
                    self.put(rel)
                    n += 1
        return n


# Exams belonging to each state; a state mode reads only these from the full list.
STATES = {
    "telangana": ["telangana-forest-beat-officer", "telangana-judicial-service"],
    "andhra": ["andhra-pradesh-revenue-recruitment", "ap-dsc", "ap-judicial-service", "ap-police-constable"],
    "karnataka": ["kar-pgcet-engg", "karnataka-anm-gnm", "karnataka-dcet", "karnataka-kea-cet",
                  "karnataka-revenue-recruitment", "kartet", "kcet", "kptcl-recruitment"],
    "tamilnadu": ["tn-anm-gnm", "tn-judicial-service", "tn-police-constable", "tn-police-si", "tn-vao",
                  "tnpsc-group1", "tnpsc-group2-4"],
}

# Each state's PDFs that are not in the repo itself, one zip per state on the
# repo's release page: the state sites often refuse Colab's foreign machines.
PAPER_ZIPS = "https://github.com/Musalappagaridevendrareddy/exam-ocr-kit/releases/download/papers-v1/papers-{}.zip"


def fetch_state_papers(todo: list[str]) -> None:
    """Unpack the zip of every state that has a paper still missing here."""
    for state, exams in STATES.items():
        if not any(p.split("/")[0] in exams and not os.path.exists(lp(RAW / p)) for p in todo):
            continue
        try:
            say(f"fetching the {state} papers")
            z = download(PAPER_ZIPS.format(state), WORK / "zips" / f"papers-{state}.zip")
            with zipfile.ZipFile(z) as zf:
                zf.extractall(lp(RAW))
        except (requests.RequestException, zipfile.BadZipFile, OSError) as e:
            say(f"could not fetch the {state} papers ({e}); trying their official sites instead")


# The papers collected in December 2026: colab/new_papers.json says which release zip holds which PDF.
NEW_ZIPS = "https://github.com/Musalappagaridevendrareddy/exam-ocr-kit/releases/download/papers-v2/{}"
LAST_ZIPS = "new-6-dsssb-online"  # huge (62,000 pages), so everything else comes first


def fetch_new_zip(name: str, wanted: list[str]) -> str | None:
    """Unpack the listed PDFs of one release zip. Returns None on success, else the reason."""
    z = WORK / "zips" / name
    why = ""
    for attempt in range(3):
        try:
            say(f"fetching {name}")
            download(NEW_ZIPS.format(name), z)
            with zipfile.ZipFile(z) as zf:
                for rel in wanted:  # only paths our own list names
                    dest = RAW / rel
                    os.makedirs(lp(dest.parent), exist_ok=True)
                    with zf.open(rel) as src, open(lp(dest) + ".part", "wb") as fh:
                        shutil.copyfileobj(src, fh, 1 << 20)
                    os.replace(lp(dest) + ".part", lp(dest))
            return None
        except (requests.RequestException, urllib3.exceptions.HTTPError, zipfile.BadZipFile, KeyError, OSError) as e:
            why = f"{type(e).__name__}: {str(e)[:150]}"
            say(f"could not fetch {name} ({why})")
        finally:
            z.unlink(missing_ok=True)  # unpacked, or broken: not needed either way
    return why


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--out", required=True, help="folder on Google Drive for the results")
    ap.add_argument("--mode", choices=["sample", *STATES, "full"], default="sample",
                    help="a state = only that state's papers; their texts count for the full run too")
    ap.add_argument("--model", choices=sorted(MODELS), default="dots")
    ap.add_argument("--backend", choices=sorted(SERVER_ASSETS), default="cuda")
    ap.add_argument("--gpu-layers", type=int, default=99)
    ap.add_argument("--port", type=int, default=0, help="0 = pick a free port (Colab itself uses 8080)")
    ap.add_argument("--max-hours", type=float, default=11.0,
                    help="stop starting new papers after this long (free Colab sessions end at about 12 h)")
    ap.add_argument("--limit-files", type=int, default=0)
    ap.add_argument("--retry-failed", action="store_true",
                    help="read again the papers that failed before (after a fix to the reader)")
    ap.add_argument("--pages", help="override the pages read per paper, e.g. 3-3 (testing)")
    ap.add_argument("--no-server", action="store_true",
                    help="use a server already running on --port (the Halo's run.ps1 starts its own)")
    args = ap.parse_args()

    if not args.port:
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            args.port = s.getsockname()[1]
    out = Path(args.out)
    if str(out).startswith("/content/drive") and not os.path.ismount("/content/drive"):
        raise SystemExit("Google Drive is not connected. Run cell 2 (Connect Google Drive) first.")
    page_override = args.pages
    if args.mode == "sample":
        args.pages, args.tag, sub = page_override or "1-5", f"{args.model}-colab", "sample"
        queue_file = RAW / "ocr_sample.txt"
    else:
        args.pages, args.tag, sub = None, None, "text"
        queue_file = RAW / "ocr_queue.txt"
    (out / sub).mkdir(parents=True, exist_ok=True)
    store = Store(out)
    waiting = store.flush_waiting(sub)
    if waiting:
        say(f"{waiting} texts from the last session sent to Drive")
    if args.mode != "sample":
        say(f"{seed(out)} texts copied in from earlier runs (seed/)")

    queue = [p.strip() for p in queue_file.read_text(encoding="utf-8").splitlines() if p.strip()]
    if args.mode in STATES:
        queue = [p for p in queue if p.split("/")[0] in STATES[args.mode]]
    excluded_file = ROOT / "colab" / "excluded.txt"
    excluded = {ln.split("\t")[0] for ln in excluded_file.read_text(encoding="utf-8").splitlines()
                if ln.strip() and not ln.startswith("#")} if excluded_file.exists() else set()
    if excluded & set(queue):
        say(f"{len(excluded & set(queue))} broken files left out (list in colab/excluded.txt)")
    queue = [p for p in queue if p not in excluded]
    pages_of = json.loads((ROOT / "colab" / "queue_pages.json").read_text(encoding="utf-8"))
    papers = {e["path"]: e for e in json.loads((ROOT / "papers.json").read_text(encoding="utf-8"))}
    suffix = f".ocr.{args.tag}.txt" if args.tag else ".ocr.txt"

    def done(rel: str) -> bool:
        f = lp(out / sub / (rel + suffix))
        return os.path.exists(f) and os.path.getsize(f) > 0

    failed = store.rows("failed.csv")
    failed_before = {r["file"] for r in failed if r.get("stage") == "download"}
    ocr_fails: dict[str, int] = {}
    for r in failed:
        if r.get("stage") == "ocr":
            ocr_fails[r["file"]] = ocr_fails.get(r["file"], 0) + 1
    if args.retry_failed:
        ocr_fails = {}
    todo = [p for p in queue if not done(p)]
    # A paper that failed twice is left alone; one that failed once goes to the back of the line,
    # so a stubborn file is not retried at the top of every session.
    given_up = [p for p in todo if ocr_fails.get(p, 0) >= 2]
    todo = [p for p in todo if ocr_fails.get(p, 0) == 0] + [p for p in todo if ocr_fails.get(p, 0) == 1]
    say(f"{len(queue)} papers in the list, {len(queue) - len(todo) - len(given_up)} already done, "
        f"{len(todo)} to read ({sum(pages_of.get(p, 0) for p in todo):,} pages)"
        + (f", {len(given_up)} skipped after failing twice (see failed.csv)" if given_up else ""))
    if args.limit_files:
        todo = todo[: args.limit_files]

    new_zips = json.loads((ROOT / "colab" / "new_papers.json").read_text(encoding="utf-8"))
    zip_of = {p: z for z, ps in new_zips.items() for p in ps}
    zips_failed: set[str] = set()

    server = Server(args, store.local / "logs")
    started, read_pages, read_secs, finished = time.time(), 0, 0.0, 0
    oargs = ocr_args(args)
    try:
        if args.no_server:
            self_test(args)
        else:
            server.start()
            try:
                self_test(args)
            except Exception as e:
                say(f"self-test failed with the vision part on the GPU ({e}); retrying with it on the CPU")
                server.stop()
                server.start(vision_on_gpu=False)
                self_test(args)
            if args.backend == "cuda" and not server.gpu_in_use():
                say("WARNING: the model server is NOT using the GPU; check Runtime > Change runtime type > T4 GPU")
        fetch_state_papers([p for p in todo if p not in zip_of])
        for i, rel in enumerate(todo, 1):
            if time.time() - started > args.max_hours * 3600:
                say(f"session time limit ({args.max_hours} h) reached; run the notebook again to continue")
                break
            pdf = RAW / rel
            fetched = False
            zname = zip_of.get(rel, "")
            main_zip = out.parent / "results_main.zip"
            if args.no_server and zname.startswith(LAST_ZIPS) and not main_zip.exists():
                subprocess.run([sys.executable, str(ROOT / "colab" / "zip_results.py"), str(out), str(main_zip)])
                say(f"MAIN PAPERS FINISHED. Send back {main_zip} now; the huge DSSSB papers go on from here.")
            if zname and zname not in zips_failed and not os.path.exists(lp(pdf)):
                missing = [p for p in todo if zip_of.get(p) == zname and not os.path.exists(lp(RAW / p))]
                if fetch_new_zip(zname, missing):
                    zips_failed.add(zname)  # its papers fall back to their official links below
            if not os.path.exists(lp(pdf)):
                entry = papers.get(rel)
                if not entry:
                    if rel not in failed_before:
                        store.append_row("failed.csv", {"file": rel, "stage": "download", "reason": "no link known"})
                    continue
                try:
                    why = download_papers.fetch(entry["url"], pdf)
                except Exception as e:
                    why = f"{type(e).__name__}: {str(e)[:150]}"
                if why:
                    if rel not in failed_before:
                        store.append_row("failed.csv", {"file": rel, "stage": "download", "reason": why[:200]})
                    say(f"[{i}/{len(todo)}] could not download {rel}: {why[:120]}")
                    continue
                fetched = True
            say(f"[{i}/{len(todo)}] reading {rel} ({pages_of.get(rel, '?')} pages)")
            try:
                row = ocr_vlm.ocr_file(rel, oargs)
            except requests.ConnectionError:
                # The server's fault, not the paper's: no strike against the paper.
                if args.no_server:
                    say("model server stopped answering; stopping. Run again to carry on from here.")
                    return 3
                say("model server not answering; restarting it")
                server.stop()
                server.start()
                continue
            except Exception as e:
                store.append_row("failed.csv", {"file": rel, "stage": "ocr",
                                                "reason": f"{type(e).__name__}: {str(e)[:180]}"})
                say(f"[{i}/{len(todo)}] FAILED {rel}: {str(e)[:150]}")
                continue
            store.save_text(RAW / (rel + suffix), f"{sub}/{rel}{suffix}")
            if row:
                store.append_row(f"report_{sub}.csv", row)
                read_pages += row["pages"]
                read_secs += row["sec_per_page"] * row["pages"]
            finished += 1
            if fetched:
                os.remove(lp(pdf))  # keep the session's disk small
            left = sum(pages_of.get(p, 0) for p in todo[i:])
            rate = read_secs / read_pages if read_pages else 0
            say(f"[{i}/{len(todo)}] saved {rel} | {read_pages:,} pages this session, "
                f"{rate:.1f} s/page | about {left * rate / 3600:,.0f} h of reading left in the list")
    except DriveGone as e:
        say(str(e))
        return 2
    finally:
        server.stop()
        if (store.local / "logs" / "server.log").exists():
            try:
                store.put("logs/server.log")
            except DriveGone:
                pass
    say(f"session finished: {finished} papers saved to {out / sub}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
