"""
TermAI - terminal-style local chat client for Qwen2.5-7B-Instruct (Windows 11).

Backend : llama.cpp `llama-server` (CUDA build), auto-downloaded on first run.
Model   : Qwen2.5-7B-Instruct GGUF (Q4_K_M by default, ~4.7 GB), auto-downloaded.
Network : only used during first-run setup. After that everything is localhost.
"""
import atexit
import ctypes
import hashlib
import html
import json
import os
import re
import subprocess
import sys
import time
import zipfile
from ctypes import wintypes
from datetime import datetime
from pathlib import Path

import requests
from PySide6.QtCore import QAbstractNativeEventFilter, Qt, QThread, QTimer, Signal
from PySide6.QtGui import (QColor, QFont, QIcon, QKeySequence, QPainter,
                           QPixmap, QShortcut, QTextCursor)
from PySide6.QtWidgets import (QApplication, QFileDialog, QHBoxLayout, QLabel,
                               QMenu, QPlainTextEdit, QProgressBar,
                               QPushButton, QSizeGrip, QSystemTrayIcon,
                               QTextBrowser, QVBoxLayout, QWidget)

APP = "TermAI"
IS_WIN = os.name == "nt"
NOWIN = 0x08000000 if IS_WIN else 0  # CREATE_NO_WINDOW

BASE = Path(sys.executable).parent if getattr(sys, "frozen", False) else Path(__file__).resolve().parent
DATA = BASE / "data"
BIN, MODELS, CHATS = DATA / "bin", DATA / "models", DATA / "chats"
CFG_FILE = DATA / "config.json"
for _p in (BIN, MODELS, CHATS):
    _p.mkdir(parents=True, exist_ok=True)

MODEL_BASE_URL = "https://huggingface.co/bartowski/Qwen2.5-7B-Instruct-GGUF/resolve/main/"
DEFAULT_MODEL = "Qwen2.5-7B-Instruct-Q4_K_M.gguf"
LLAMA_API = "https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=15"

DEFAULTS = dict(
    ctx=4096, ngl=99, temp=0.7, max_tokens=1024, port=8187,
    hotkey="ctrl+alt+j", pinned=False, model=DEFAULT_MODEL,
    system=("You are a helpful, concise assistant running locally inside a terminal-style app. "
            "Use Markdown and fenced code blocks (with a language tag) for code."),
)

C = dict(bg="#0c0c0c", fg="#d0d0d0", dim="#6b7280", green="#3ddc84", cyan="#5fd7ff",
         red="#ff6b6b", amber="#ffb454", code="#151a21", line="#232a33")

TEXT_EXT = {".txt", ".md", ".markdown", ".csv", ".tsv", ".json", ".jsonl", ".xml", ".yaml", ".yml",
            ".toml", ".ini", ".cfg", ".log", ".html", ".htm", ".css", ".js", ".ts", ".jsx", ".tsx",
            ".py", ".java", ".c", ".h", ".cpp", ".hpp", ".cs", ".go", ".rs", ".rb", ".php", ".sh",
            ".bat", ".ps1", ".sql", ".r", ".swift", ".kt", ".lua", ".tex", ".rst", ".env", ".gitignore"}

BANNER = r"""
 ▀█▀ █▀▀ █▀█ █▀▄▀█   ▄▀█ █
  █  ██▄ █▀▄ █ ▀ █   █▀█ █
"""

HELP = """\
CHAT      /new            start a new chat (also /clear)
          /retry          regenerate the last answer
          /stop           stop generation (or press Esc)
          /copy           copy last answer to clipboard
FILES     /upload [path]  attach a file (or drag & drop onto the window)
          /files          list pending attachments
          /detach [n]     remove one / all pending attachments
          txt md csv json xml yaml code... pdf docx
HISTORY   /history        list saved chats
          /load <n>       open chat n from /history
          /delete <n>     delete chat n from /history
WINDOW    /pin            always-on-top toggle      (Ctrl+Shift+P)
          /mini           compact mode toggle       (Ctrl+Shift+M)
          /hotkey [keys]  global show/hide hotkey, e.g. ctrl+alt+t
          /cls            clear the screen          (Ctrl+L)
MODEL     /system [text|reset]   view/set system prompt
          /temp <0-2>     temperature
          /max <n>        max new tokens per answer
          /ctx <n>        context size (restarts model; 4096-8192 for 6 GB VRAM)
          /ngl <n>        GPU layers (99 = all; lower if VRAM runs out)
          /quant <Q4_K_M|Q3_K_M|Q4_K_S|Q5_K_M>   switch quantisation
          /status         show settings          /restart   restart model server
          /setup          re-run first-run download/verify
          /quit           exit
KEYS      Enter send · Shift+Enter newline · Up/Down history · Tab complete command"""


# ───────────────────────────── helpers ─────────────────────────────
def load_cfg():
    cfg = dict(DEFAULTS)
    try:
        cfg.update(json.loads(CFG_FILE.read_text("utf-8")))
    except Exception:
        pass
    return cfg


def save_cfg(cfg):
    try:
        CFG_FILE.write_text(json.dumps(cfg, indent=2), "utf-8")
    except OSError:
        pass


def find_server():
    return next(BIN.rglob("llama-server.exe"), None)


def est_tokens(text):
    return len(text) // 3 + 1  # deliberately conservative


def fmt_bytes(n):
    return f"{n / 1024 ** 3:.2f} GB" if n >= 1024 ** 3 else f"{n / 1024 ** 2:.0f} MB"


def full_content(m):
    parts = [f'<file name="{f["name"]}">\n{f["text"]}\n</file>' for f in m.get("files", [])]
    return "\n\n".join(parts + [m["content"]])


def new_chat():
    now = datetime.now()
    return dict(id=now.strftime("%Y%m%d-%H%M%S"), title="", created=now.isoformat(timespec="seconds"),
                updated=now.isoformat(timespec="seconds"), messages=[])


def read_file(path: Path) -> str:
    if path.stat().st_size > 25 * 1024 * 1024:
        raise ValueError("file is larger than 25 MB")
    ext = path.suffix.lower()
    if ext == ".pdf":
        from pypdf import PdfReader
        return "\n\n".join((p.extract_text() or "") for p in PdfReader(str(path)).pages)
    if ext == ".docx":
        import docx
        d = docx.Document(str(path))
        parts = [p.text for p in d.paragraphs]
        for t in d.tables:
            for row in t.rows:
                parts.append(" | ".join(c.text.strip() for c in row.cells))
        return "\n".join(parts)
    raw = path.read_bytes()
    if ext not in TEXT_EXT and b"\x00" in raw[:4096]:
        raise ValueError(f"unsupported binary file type '{ext}'")
    return raw.decode("utf-8", errors="replace")


# ───────────────────────── markdown → HTML ─────────────────────────
def inline(s):
    s = html.escape(s, quote=False)
    s = re.sub(r"`([^`]+)`", lambda m: f'<span style="background:{C["code"]};color:{C["amber"]}">&nbsp;{m.group(1)}&nbsp;</span>', s)
    return re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", s)


def render_text(lines):
    out = []
    for ln in lines:
        h = re.match(r"^#{1,6}\s+(.*)", ln)
        b = re.match(r"^(\s*)[-*]\s+(.*)", ln)
        if h:
            out.append(f'<span style="color:{C["green"]};font-weight:bold">{inline(h.group(1))}</span>')
        elif b:
            out.append("&nbsp;" * (len(b.group(1)) + 1) + "• " + inline(b.group(2)))
        else:
            lead = len(ln) - len(ln.lstrip(" "))
            out.append("&nbsp;" * lead + inline(ln.lstrip(" ")))
    return "<div>" + "<br>".join(out) + "</div>"


def code_block(lang, body, idx):
    return (f'<table width="100%" cellspacing="0" cellpadding="6" style="margin:4px 0"><tr>'
            f'<td style="background:{C["line"]};color:{C["dim"]}">{html.escape(lang or "code")}</td>'
            f'<td align="right" style="background:{C["line"]}"><a href="copy:{idx}" '
            f'style="color:{C["green"]};text-decoration:none">[copy]</a></td></tr>'
            f'<tr><td colspan="2" style="background:{C["code"]}"><pre style="margin:0;color:#e6edf3">'
            f'{html.escape(body)}</pre></td></tr></table>')


def md_to_html(text, base):
    """Returns (html, [code block texts]); copy links are numbered from `base`."""
    out, codes, buf, code, lang, in_code = [], [], [], [], "", False
    for ln in text.split("\n"):
        s = ln.strip()
        if s.startswith("```"):
            if in_code:
                out.append(code_block(lang, "\n".join(code), base + len(codes)))
                codes.append("\n".join(code))
                in_code, code = False, []
            else:
                if buf:
                    out.append(render_text(buf))
                    buf = []
                in_code, lang = True, s[3:].strip()
            continue
        (code if in_code else buf).append(ln)
    if in_code:
        out.append(code_block(lang, "\n".join(code), base + len(codes)))
        codes.append("\n".join(code))
    elif buf:
        out.append(render_text(buf))
    return "".join(out), codes


def user_html(m):
    files = "".join(f'<div style="color:{C["dim"]}">&nbsp;&nbsp;[+] {html.escape(f["name"])} '
                    f'(~{f.get("tokens", 0):,} tok)</div>' for f in m.get("files", []))
    return (f'<div style="margin-top:10px"><span style="color:{C["cyan"]}">❯</span> '
            f'{render_text(m["content"].split(chr(10)))}</div>{files}')


ASST_HEADER = f'<div style="margin-top:8px;color:{C["green"]}">◆ qwen2.5</div>'


def make_icon():
    pm = QPixmap(64, 64)
    pm.fill(Qt.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.Antialiasing)
    p.setBrush(QColor(C["bg"]))
    p.setPen(QColor(C["green"]))
    p.drawRoundedRect(2, 2, 60, 60, 10, 10)
    p.setFont(QFont("Consolas", 24, QFont.Bold))
    p.drawText(pm.rect(), Qt.AlignCenter, ">_")
    p.end()
    return QIcon(pm)


QSS = f"""
Main {{ background:{C['bg']}; border:1px solid {C['line']}; }}
QWidget {{ color:{C['fg']}; font-family:'Cascadia Mono','Cascadia Code',Consolas,'Courier New'; font-size:10pt; }}
QTextBrowser, QPlainTextEdit {{ background:{C['bg']}; border:none; selection-background-color:#264f78; }}
#title {{ background:#111418; }}
#inrow {{ background:#12161c; border-top:2px solid #2e7d56; }}
#inrow QPlainTextEdit {{ background:transparent; }}
QPushButton {{ background:transparent; border:1px solid transparent; padding:2px 8px; color:{C['dim']}; }}
QPushButton:hover {{ color:{C['fg']}; border-color:{C['line']}; }}
QPushButton:checked {{ color:{C['green']}; border-color:{C['green']}; }}
#close:hover {{ color:#fff; background:#c42b1c; border-color:#c42b1c; }}
QProgressBar {{ background:{C['line']}; border:none; }}
QProgressBar::chunk {{ background:{C['green']}; }}
#status {{ background:#111418; }}
#status QLabel {{ color:{C['dim']}; font-size:8.5pt; }}
QScrollBar:vertical {{ background:{C['bg']}; width:8px; margin:0; }}
QScrollBar::handle:vertical {{ background:#2a323c; min-height:24px; border-radius:4px; }}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height:0; }}
QToolTip {{ background:#111418; color:{C['fg']}; border:1px solid {C['line']}; }}
"""


# ───────────────────────────── workers ─────────────────────────────
class SetupWorker(QThread):
    """First-run: fetch llama.cpp (CUDA build) and the Qwen GGUF, resumable + hash-checked."""
    progress = Signal(str, int)
    ok = Signal()
    failed = Signal(str)

    def __init__(self, model_name):
        super().__init__()
        self.model = model_name

    def run(self):
        try:
            if not find_server():
                self.get_llama()
            target = MODELS / self.model
            if not target.exists():
                self.get_model(target)
            self.ok.emit()
        except Exception as e:
            self.failed.emit(f"{type(e).__name__}: {e}")

    @staticmethod
    def _rank(name):
        """Lower = better. None = not a usable Windows x64 build."""
        n = name.lower()
        if not (n.endswith(".zip") or n.endswith(".tar.gz")) or n.startswith("cudart") or "win" not in n:
            return None
        if any(x in n for x in ("arm64", "hip", "sycl", "opencl", "adreno", "radeon")):
            return None
        if "x64" not in n and "avx" not in n:
            return None
        if "cuda-12" in n or "cu12" in n:
            return 0
        if "cuda" in n:
            return 1
        if "vulkan" in n:
            return 2
        if "cpu" in n or "avx2" in n:
            return 3
        return None

    def get_llama(self):
        self.progress.emit("Finding a llama.cpp Windows release", 0)
        r = requests.get(LLAMA_API, timeout=30, headers={"Accept": "application/vnd.github+json"})
        r.raise_for_status()
        releases = [x for x in r.json() if not x.get("draft")]
        main = rt = None
        for rel in releases:  # newest first; the newest may still be missing its Windows assets
            assets = {a["name"]: a["browser_download_url"] for a in rel["assets"]}
            ranked = sorted((self._rank(n), n) for n in assets if self._rank(n) is not None)
            if not ranked:
                continue
            main = (ranked[0][1], assets[ranked[0][1]])
            tag = re.search(r"(?:cuda-|cu)(\d+(?:\.\d+)*)", main[1] if False else main[0])
            cands = [n for n in assets if n.lower().startswith("cudart") and n.lower().endswith(".zip")
                     and "x64" in n.lower()]
            if tag:
                cands.sort(key=lambda n: tag.group(1) not in n)  # same CUDA version first
            if "cuda" in main[0].lower() and cands:
                rt = (cands[0], assets[cands[0]])
            self.progress.emit(f"Using llama.cpp {rel['tag_name']}", 0)
            break
        if not main:
            seen = ", ".join(a["name"] for a in releases[0]["assets"][:15]) if releases else "none"
            raise RuntimeError("no Windows x64 build found in the last releases. Newest release assets: "
                               f"{seen}. Workaround: download a win-cuda zip from github.com/ggml-org/llama.cpp/"
                               f"releases manually and extract it into {BIN}")
        for name, url in [x for x in (main, rt) if x]:
            z = BIN / name
            self.download(url, z, f"llama.cpp ({name})")
            self.progress.emit("Extracting " + name, 100)
            if name.lower().endswith(".zip"):
                with zipfile.ZipFile(z) as zf:
                    zf.extractall(BIN)
            else:
                import tarfile
                with tarfile.open(z) as tf:
                    tf.extractall(BIN)
            z.unlink()
        if not find_server():
            raise RuntimeError(f"llama-server.exe not found after extraction; check {BIN}")

    def get_model(self, target: Path):
        url = MODEL_BASE_URL + target.name
        sha = None
        try:  # HF exposes the LFS sha256 on the redirect response
            h = requests.head(url, allow_redirects=False, timeout=30).headers
            tag = h.get("X-Linked-Etag", "").strip('"')
            sha = tag if re.fullmatch(r"[0-9a-f]{64}", tag) else None
        except requests.RequestException:
            pass
        self.download(url, target, "Qwen2.5-7B model", sha)

    def download(self, url, dest: Path, label, sha=None):
        part = dest.with_suffix(dest.suffix + ".part")
        pos = part.stat().st_size if part.exists() else 0
        headers = {"Range": f"bytes={pos}-"} if pos else {}
        with requests.get(url, stream=True, headers=headers, timeout=(15, 60)) as r:
            if r.status_code == 416:  # .part is already complete
                total = pos
            else:
                r.raise_for_status()
                if pos and r.status_code != 206:
                    pos = 0
                total = pos + int(r.headers.get("content-length", 0))
                done, t0, last = pos, time.time(), 0.0
                with open(part, "ab" if pos else "wb") as f:
                    for chunk in r.iter_content(1 << 20):
                        f.write(chunk)
                        done += len(chunk)
                        if time.time() - last > 0.15:
                            last = time.time()
                            speed = (done - pos) / max(last - t0, 1e-3) / 1024 ** 2
                            pct = int(done * 100 / total) if total else 0
                            self.progress.emit(f"Downloading {label}  {fmt_bytes(done)}/{fmt_bytes(total)}  "
                                               f"{speed:.1f} MB/s", pct)
        if sha:
            h, size, done = hashlib.sha256(), part.stat().st_size, 0
            with open(part, "rb") as f:
                while chunk := f.read(8 << 20):
                    h.update(chunk)
                    done += len(chunk)
                    self.progress.emit(f"Verifying {label}", int(done * 100 / size))
            if h.hexdigest() != sha:
                part.unlink()
                raise RuntimeError(f"checksum mismatch for {label}; partial file deleted, run /setup again")
        part.replace(dest)


class HealthWait(QThread):
    result = Signal(int, bool)

    def __init__(self, launch_id, proc, port):
        super().__init__()
        self.launch_id, self.proc, self.port = launch_id, proc, port

    def run(self):
        end = time.time() + 240
        while time.time() < end:
            if self.proc.poll() is not None:
                break
            try:
                if requests.get(f"http://127.0.0.1:{self.port}/health", timeout=2).status_code == 200:
                    self.result.emit(self.launch_id, True)
                    return
            except requests.RequestException:
                pass
            self.msleep(500)
        self.result.emit(self.launch_id, False)


class GenWorker(QThread):
    token = Signal(str)
    done = Signal(bool, int, float, str)  # cancelled, n_tokens, tok/s, finish_reason
    failed = Signal(str)

    def __init__(self, url, payload):
        super().__init__()
        self.url, self.payload, self._cancel = url, payload, False

    def cancel(self):
        self._cancel = True

    def run(self):
        n, t0, fin, tps = 0, None, "", 0.0
        try:
            with requests.post(self.url, json=self.payload, stream=True, timeout=(5, 900)) as r:
                if r.status_code != 200:
                    self.failed.emit(f"server returned HTTP {r.status_code}: {r.text[:300]}")
                    return
                r.encoding = "utf-8"
                for line in r.iter_lines(chunk_size=128, decode_unicode=True):
                    if self._cancel:
                        break
                    if not line or not line.startswith("data:"):
                        continue
                    d = line[5:].strip()
                    if d == "[DONE]":
                        break
                    try:
                        o = json.loads(d)
                    except ValueError:
                        continue
                    ch = (o.get("choices") or [{}])[0]
                    txt = (ch.get("delta") or {}).get("content")
                    if txt:
                        t0 = t0 or time.time()
                        n += 1
                        self.token.emit(txt)
                    fin = ch.get("finish_reason") or fin
                    tm = o.get("timings")
                    if tm:
                        tps = tm.get("predicted_per_second") or tps
        except Exception as e:
            if not self._cancel:
                self.failed.emit(f"{type(e).__name__}: {e}")
                return
        if not tps and t0 and n > 1:
            tps = (n - 1) / max(time.time() - t0, 1e-3)
        self.done.emit(self._cancel, n, float(tps), fin)


class GpuMon(QThread):
    update = Signal(str)

    def run(self):
        self._on = True
        while self._on:
            try:
                o = subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
                    creationflags=NOWIN, timeout=5, text=True).strip().splitlines()[0]
                u, t = (int(x) for x in o.split(","))
                self.update.emit(f"VRAM {u / 1024:.1f}/{t / 1024:.1f} GB")
            except Exception:
                self.update.emit("VRAM n/a")
                self.msleep(10000)
            self.msleep(2000)

    def stop(self):
        self._on = False


class HotkeyFilter(QAbstractNativeEventFilter):
    def __init__(self, cb):
        super().__init__()
        self.cb = cb

    def nativeEventFilter(self, event_type, message):
        if IS_WIN and bytes(event_type) == b"windows_generic_MSG":
            msg = wintypes.MSG.from_address(int(message))
            if msg.message == 0x0312 and msg.wParam == 1:  # WM_HOTKEY
                self.cb()
        return False, 0


def parse_hotkey(s):
    mods, key = 0x4000, None  # MOD_NOREPEAT
    table = {"ctrl": 0x2, "alt": 0x1, "shift": 0x4, "win": 0x8}
    for p in s.lower().replace(" ", "").split("+"):
        if p in table:
            mods |= table[p]
        elif p == "space":
            key = 0x20
        elif len(p) == 1 and p.isalnum():
            key = ord(p.upper())
        elif re.fullmatch(r"f([1-9]|1[0-2])", p):
            key = 0x6F + int(p[1:])
        else:
            raise ValueError(f"unknown key '{p}'")
    if key is None or mods == 0x4000:
        raise ValueError("need at least one modifier (ctrl/alt/shift/win) plus a key")
    return mods, key


# ───────────────────────────── widgets ─────────────────────────────
class Prompt(QPlainTextEdit):
    submitted = Signal(str)

    def __init__(self, commands):
        super().__init__()
        self.commands, self.hist, self.hi = commands, [], 0
        self.setCursorWidth(9)  # block cursor, native blink
        self.setPlaceholderText("message or /command  (Tab completes, /help lists all)")
        self.setAcceptDrops(False)
        self.document().documentLayout().documentSizeChanged.connect(self._fit)
        self._fit()

    def _fit(self, *_):
        n = max(1, min(8, int(self.document().size().height())))
        self.setFixedHeight(n * self.fontMetrics().lineSpacing() + 12)

    def keyPressEvent(self, e):
        k = e.key()
        if k in (Qt.Key_Return, Qt.Key_Enter) and not bool(e.modifiers() & Qt.ShiftModifier):
            t = self.toPlainText()
            if t.strip():
                self.hist.append(t)
                self.hi = len(self.hist)
            self.clear()
            self.submitted.emit(t)
            return
        if k == Qt.Key_Tab:
            t = self.toPlainText()
            if t.startswith("/") and " " not in t:
                m = [c for c in self.commands() if c.startswith(t[1:].lower())]
                if len(m) == 1:
                    self.setPlainText("/" + m[0] + " ")
                    self.moveCursor(QTextCursor.End)
            return
        if k == Qt.Key_Up and self.textCursor().blockNumber() == 0 and self.hist and self.hi > 0:
            self.hi -= 1
            self.setPlainText(self.hist[self.hi])
            self.moveCursor(QTextCursor.End)
            return
        if (k == Qt.Key_Down and self.textCursor().blockNumber() == self.document().blockCount() - 1
                and self.hi < len(self.hist)):
            self.hi += 1
            self.setPlainText(self.hist[self.hi] if self.hi < len(self.hist) else "")
            self.moveCursor(QTextCursor.End)
            return
        super().keyPressEvent(e)


class TitleBar(QWidget):
    SUB = "qwen2.5-7b-instruct · local"

    def __init__(self, win):
        super().__init__()
        self.win = win
        self.setObjectName("title")
        self.setAttribute(Qt.WA_StyledBackground, True)
        h = QHBoxLayout(self)
        h.setContentsMargins(12, 4, 4, 4)
        h.setSpacing(2)
        name = QLabel("▌TERM-AI")
        name.setStyleSheet(f"color:{C['green']};font-weight:bold")
        self.sub = QLabel(self.SUB)
        self.sub.setStyleSheet(f"color:{C['dim']};font-size:8.5pt")
        h.addWidget(name)
        h.addSpacing(10)
        h.addWidget(self.sub)
        h.addStretch()

        def btn(text, tip, cb, checkable=False, oid=None):
            b = QPushButton(text)
            b.setToolTip(tip)
            b.setCheckable(checkable)
            b.setFocusPolicy(Qt.NoFocus)
            if oid:
                b.setObjectName(oid)
            b.clicked.connect(lambda *_: cb())
            h.addWidget(b)
            return b

        self.btn_pin = btn("PIN", "Always on top (Ctrl+Shift+P)", lambda: win.set_pin(not win.cfg["pinned"]), True)
        self.btn_mini = btn("MINI", "Compact mode (Ctrl+Shift+M)", lambda: win.set_mini(not win.mini), True)
        btn("—", "Minimize", win.showMinimized)
        btn("□", "Maximize", win.toggle_max)
        btn("✕", "Quit", win.close, oid="close")

    def mousePressEvent(self, e):
        if e.button() == Qt.LeftButton and self.win.windowHandle():
            self.win.windowHandle().startSystemMove()

    def mouseDoubleClickEvent(self, e):
        self.win.toggle_max()


# ───────────────────────────── main window ─────────────────────────────
class Main(QWidget):
    def __init__(self):
        super().__init__(None, Qt.Window | Qt.FramelessWindowHint)
        self.setAttribute(Qt.WA_StyledBackground, True)
        self.setAcceptDrops(True)
        self.setWindowTitle(APP)
        self.setMinimumSize(340, 200)
        self.resize(920, 640)

        self.cfg = load_cfg()
        self.chat = new_chat()
        self.pending, self.codes, self.hist = [], [], []
        self.proc = self.logf = self.gen = self.setup = self.hw = None
        self.ready = self.mini = False
        self.tps, self.stream_text, self._dirty = 0.0, "", False
        self._launch_id, self._ngl_try, self._normal_geo = 0, [], None
        self._t_first, self._ntok, self._stream_start, self._code_base = None, 0, 0, 0
        self._last_user = None

        self._build_ui()
        self.setStyleSheet(QSS)
        self._build_tray()

        self.render_timer = QTimer(self, interval=40, timeout=self._tick)
        self.status_timer = QTimer(self, interval=1000, timeout=self.refresh_status)
        self.status_timer.start()
        self.gpu = GpuMon()
        self.gpu.update.connect(self.lbl_gpu.setText)
        self.gpu.start()

        for seq, fn in (("Esc", self.cmd_stop), ("Ctrl+Shift+P", lambda: self.set_pin(not self.cfg["pinned"])),
                        ("Ctrl+Shift+M", lambda: self.set_mini(not self.mini)), ("Ctrl+L", self.cmd_cls)):
            QShortcut(QKeySequence(seq), self, activated=(lambda f=fn: f() if f.__code__.co_argcount == 0 else f("")))

        self.hk_filter = HotkeyFilter(self.toggle_visible)
        QApplication.instance().installNativeEventFilter(self.hk_filter)
        atexit.register(self.stop_server)
        QTimer.singleShot(150, self.bootstrap)

    # ── UI construction ──
    def _build_ui(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(1, 1, 1, 1)
        root.setSpacing(0)
        self.title = TitleBar(self)
        root.addWidget(self.title)

        self.out = QTextBrowser()
        self.out.setOpenLinks(False)
        self.out.setOpenExternalLinks(False)
        self.out.setAcceptDrops(False)
        self.out.document().setDocumentMargin(12)
        self.out.anchorClicked.connect(self.on_link)
        root.addWidget(self.out, 1)

        self.bar = QProgressBar()
        self.bar.setTextVisible(False)
        self.bar.setFixedHeight(3)
        self.bar.hide()
        root.addWidget(self.bar)

        row = QWidget()
        row.setObjectName("inrow")
        row.setAttribute(Qt.WA_StyledBackground, True)
        h = QHBoxLayout(row)
        h.setContentsMargins(12, 6, 4, 6)
        pl = QLabel("❯")
        pl.setStyleSheet(f"color:{C['green']};font-size:12pt")
        self.prompt = Prompt(lambda: [n[4:] for n in dir(self) if n.startswith("cmd_")])
        self.prompt.submitted.connect(self.on_submit)
        self.grip2 = QSizeGrip(row)
        self.grip2.hide()
        h.addWidget(pl, 0, Qt.AlignTop)
        h.addWidget(self.prompt, 1)
        h.addWidget(self.grip2, 0, Qt.AlignBottom)
        root.addWidget(row)

        self.statusw = QWidget()
        self.statusw.setObjectName("status")
        self.statusw.setAttribute(Qt.WA_StyledBackground, True)
        s = QHBoxLayout(self.statusw)
        s.setContentsMargins(12, 3, 2, 3)
        s.setSpacing(16)
        self.lbl_state, self.lbl_ctx, self.lbl_tps, self.lbl_gpu, self.lbl_flags = (QLabel() for _ in range(5))
        for w in (self.lbl_state, self.lbl_ctx, self.lbl_tps, self.lbl_gpu):
            s.addWidget(w)
        s.addStretch()
        s.addWidget(self.lbl_flags)
        s.addWidget(QSizeGrip(self.statusw))
        root.addWidget(self.statusw)
        self.set_state("offline")
        self.prompt.setFocus()

    def _build_tray(self):
        self.icon = make_icon()
        self.setWindowIcon(self.icon)
        self.tray = QSystemTrayIcon(self.icon, self)
        self.tray.setToolTip(APP)
        menu = QMenu()
        menu.addAction("Show / Hide", self.toggle_visible)
        menu.addAction("Quit", self.close)
        self.tray.setContextMenu(menu)
        self.tray.activated.connect(lambda r: self.toggle_visible() if r == QSystemTrayIcon.Trigger else None)
        self.tray.show()

    # ── output helpers ──
    def add(self, html_):
        self.out.append(html_)
        sb = self.out.verticalScrollBar()
        sb.setValue(sb.maximum())

    def info(self, text, color=None):
        self.add(f'<pre style="margin:0;color:{color or C["fg"]}">{html.escape(text)}</pre>')

    def warn(self, t):
        self.info("! " + t, C["amber"])

    def err(self, t):
        self.info("✗ " + t, C["red"])

    def ok(self, t):
        self.info("✓ " + t, C["green"])

    def flash(self, msg):
        self.title.sub.setText(msg)
        QTimer.singleShot(1500, lambda: self.title.sub.setText(TitleBar.SUB))

    def set_state(self, kind, text=None):
        look = dict(ready=(C["green"], "READY"), loading=(C["amber"], "LOADING MODEL"),
                    busy=(C["cyan"], "GENERATING"), offline=(C["red"], "OFFLINE"),
                    setup=(C["amber"], text or "SETUP"))[kind]
        self.lbl_state.setStyleSheet(f"color:{look[0]};font-weight:bold")
        self.lbl_state.setText("● " + look[1])

    def refresh_status(self):
        used = (est_tokens(self.cfg["system"]) + sum(est_tokens(full_content(m)) for m in self.chat["messages"])
                + sum(f["tokens"] for f in self.pending))
        self.lbl_ctx.setText(f"ctx ~{min(used, 999999):,}/{self.cfg['ctx']:,}")
        self.lbl_tps.setText(f"{self.tps:.1f} tok/s" if self.tps else "– tok/s")
        flags = ["PIN"] * self.cfg["pinned"] + ["MINI"] * self.mini
        if self.pending:
            flags.append(f"{len(self.pending)} file(s)")
        self.lbl_flags.setText(" · ".join(flags) + ("   " if flags else "") + self.cfg["hotkey"])

    def on_link(self, url):
        s = url.toString()
        if s.startswith("copy:"):
            try:
                QApplication.clipboard().setText(self.codes[int(s[5:])])
                self.flash("copied to clipboard")
            except (ValueError, IndexError):
                pass

    # ── startup / setup / server ──
    def bootstrap(self):
        self.add(f'<pre style="margin:0;color:{C["green"]}">{html.escape(BANNER)}</pre>')
        self.info("Qwen2.5-7B-Instruct · llama.cpp · runs 100% locally\n"
                  "/help for commands · Esc stops generation · drop files to attach", C["dim"])
        self.register_hotkey(announce=False)
        self.set_pin(self.cfg["pinned"])
        if find_server() and (MODELS / self.cfg["model"]).exists():
            self.start_server()
        else:
            self.begin_setup()

    def begin_setup(self):
        if self.setup and self.setup.isRunning():
            return
        self.stop_server()
        self.info("First run: downloading llama.cpp (CUDA build, ~250 MB) and the model (~4.7 GB).\n"
                  "The network is used for this step only. Safe to close and resume later.", C["amber"])
        self.bar.show()
        self.setup = SetupWorker(self.cfg["model"])
        self.setup.progress.connect(lambda t, p: (self.bar.setValue(p), self.set_state("setup", t)))
        self.setup.ok.connect(self._setup_ok)
        self.setup.failed.connect(self._setup_failed)
        self.setup.start()

    def _setup_ok(self):
        self.bar.hide()
        self.ok("Setup complete.")
        self.start_server()

    def _setup_failed(self, msg):
        self.bar.hide()
        self.set_state("offline")
        self.err(f"Setup failed: {msg}\nType /setup to retry (downloads resume).")

    def base(self):
        return f"http://127.0.0.1:{self.cfg['port']}"

    def start_server(self):
        exe = find_server()
        if not exe or not (MODELS / self.cfg["model"]).exists():
            return self.begin_setup()
        self.stop_server()
        n = self.cfg["ngl"]
        self._ngl_try = [n] + [x for x in (20, 0) if x < n]  # fall back if VRAM is short
        self._launch_next()

    def _launch_next(self):
        if not self._ngl_try:
            self.set_state("offline")
            return self.err(f"Model server failed to start. See {DATA / 'server.log'}\n"
                            "Try /ctx 2048, /quant Q3_K_M, or update your NVIDIA driver.")
        ngl = self._ngl_try.pop(0)
        exe, model = find_server(), MODELS / self.cfg["model"]
        cmd = [str(exe), "-m", str(model), "-c", str(self.cfg["ctx"]), "-ngl", str(ngl),
               "--host", "127.0.0.1", "--port", str(self.cfg["port"]), "-np", "1"]
        self.logf = open(DATA / "server.log", "wb")
        self.proc = subprocess.Popen(cmd, cwd=exe.parent, stdout=self.logf, stderr=subprocess.STDOUT,
                                     creationflags=NOWIN)
        self._launch_id += 1
        self.set_state("loading")
        self.info(f"Loading model · ctx {self.cfg['ctx']} · GPU layers {ngl}", C["dim"])
        self.hw = HealthWait(self._launch_id, self.proc, self.cfg["port"])
        self.hw.result.connect(self._health)
        self.hw.start()

    def _health(self, launch_id, ok):
        if launch_id != self._launch_id:
            return
        if ok:
            self.ready = True
            self.set_state("ready")
            self.ok("Model ready.")
        else:
            self.stop_server()
            if self._ngl_try:
                self.warn(f"Server did not start (likely VRAM); retrying with {self._ngl_try[0]} GPU layers…")
            self._launch_next()

    def stop_server(self):
        self.ready = False
        self._launch_id += 1
        p, self.proc = self.proc, None
        if p and p.poll() is None:
            p.terminate()
            try:
                p.wait(4)
            except subprocess.TimeoutExpired:
                p.kill()
        if self.logf:
            try:
                self.logf.close()
            except OSError:
                pass
            self.logf = None

    # ── tokens / files ──
    def count_tokens(self, text):
        if self.ready:
            try:
                r = requests.post(self.base() + "/tokenize", json={"content": text}, timeout=10)
                return len(r.json()["tokens"])
            except Exception:
                pass
        return int(len(text) / 3.5) + 1

    def attach(self, path):
        p = Path(str(path).strip().strip('"'))
        if not p.is_file():
            return self.err(f"not a file: {p}")
        try:
            text = read_file(p)
        except Exception as e:
            return self.err(f"cannot read {p.name}: {e}")
        if not text.strip():
            return self.err(f"{p.name}: no extractable text (scanned PDF?)")
        budget = (self.cfg["ctx"] - self.cfg["max_tokens"] - est_tokens(self.cfg["system"]) - 200
                  - sum(f["tokens"] for f in self.pending))
        n = self.count_tokens(text)
        note = ""
        if n > budget:
            if budget < 200:
                return self.err("no room left in the context window; /new, /detach, or raise /ctx")
            text = text[:int(len(text) * budget / n * 0.95)]
            n, note = budget, "  (truncated to fit context)"
        self.pending.append(dict(name=p.name, text=text, tokens=n))
        self.ok(f"attached {p.name} (~{n:,} tokens){note}. Ask your question to send it.")

    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dropEvent(self, e):
        for u in e.mimeData().urls():
            if u.isLocalFile():
                self.attach(u.toLocalFile())

    # ── chat flow ──
    def on_submit(self, text):
        text = text.strip()
        if not text:
            return
        if re.match(r"^/[a-zA-Z]+(\s|$)", text):
            self.add(f'<div style="color:{C["cyan"]}">❯ <span style="color:{C["dim"]}">{html.escape(text)}</span></div>')
            name, _, arg = text[1:].partition(" ")
            fn = getattr(self, "cmd_" + name.lower(), None)
            return fn(arg.strip()) if fn else self.err(f"unknown command /{name}  (try /help)")
        if self.gen:
            return self.warn("still generating; press Esc or /stop first")
        if not self.ready:
            return self.warn("model is not ready yet")
        msg = dict(role="user", content=text, files=self.pending)
        self.pending = []
        self.chat["messages"].append(msg)
        if self.mini:
            self.out.clear()
            self.codes = []
        self.add(user_html(msg))
        self.generate()

    def build_messages(self):
        budget = self.cfg["ctx"] - self.cfg["max_tokens"] - est_tokens(self.cfg["system"]) - 64
        kept, used = [], 0
        for m in reversed(self.chat["messages"]):
            t = est_tokens(full_content(m)) + 6
            if kept and used + t > budget:
                break
            kept.append(m)
            used += t
        kept.reverse()
        while kept and kept[0]["role"] != "user":
            kept.pop(0)
        msgs = [{"role": "system", "content": self.cfg["system"]}]
        msgs += [{"role": m["role"], "content": full_content(m)} for m in kept]
        return msgs, len(self.chat["messages"]) - len(kept)

    def generate(self):
        msgs, dropped = self.build_messages()
        if dropped:
            self.info(f"(context full: {dropped} oldest message(s) not sent)", C["dim"])
        payload = dict(messages=msgs, stream=True, temperature=self.cfg["temp"], top_p=0.8, top_k=20,
                       repeat_penalty=1.05, max_tokens=self.cfg["max_tokens"], cache_prompt=True)
        self.stream_text, self._ntok, self._t_first, self._dirty = "", 0, None, False
        self.out.append(ASST_HEADER)
        self.out.append("")
        self._stream_start = self.out.document().characterCount() - 1
        self._code_base = len(self.codes)
        self.render_stream()
        self.gen = GenWorker(self.base() + "/v1/chat/completions", payload)
        self.gen.token.connect(self.on_token)
        self.gen.done.connect(self.on_done)
        self.gen.failed.connect(self.on_fail)
        self.set_state("busy")
        self.render_timer.start()
        self.gen.start()

    def on_token(self, t):
        if self._t_first is None:
            self._t_first = time.time()
        self.stream_text += t
        self._ntok += 1
        self._dirty = True

    def _tick(self):
        if self._t_first and self._ntok > 3:
            self.tps = (self._ntok - 1) / max(time.time() - self._t_first, 1e-3)
        if self._dirty:
            self._dirty = False
            self.render_stream()

    def render_stream(self, final=False):
        sb = self.out.verticalScrollBar()
        stick = sb.value() >= sb.maximum() - 24
        h, codes = md_to_html(self.stream_text + ("" if final else "▌"), self._code_base)
        self.codes = self.codes[:self._code_base] + codes
        c = QTextCursor(self.out.document())
        c.setPosition(self._stream_start)
        c.movePosition(QTextCursor.End, QTextCursor.KeepAnchor)
        c.insertHtml(h)
        if stick:
            sb.setValue(sb.maximum())

    def _finish(self):
        self.render_timer.stop()
        self.gen = None
        self.set_state("ready" if self.ready else "offline")

    def _rollback(self):
        """No answer produced: drop the unanswered user turn and put it back in the prompt box."""
        msgs = self.chat["messages"]
        if msgs and msgs[-1]["role"] == "user":
            m = msgs.pop()
            self.pending = m.get("files", []) + self.pending
            self.prompt.setPlainText(m["content"])
            self.prompt.moveCursor(QTextCursor.End)

    def on_done(self, cancelled, n, tps, fin):
        if tps:
            self.tps = tps
        self.render_stream(final=True)
        self._finish()
        if not self.stream_text.strip():
            self.warn("no output; your message was restored to the prompt")
            return self._rollback()
        self.chat["messages"].append(dict(role="assistant", content=self.stream_text))
        if cancelled:
            self.info("[stopped]", C["dim"])
        elif fin == "length":
            self.warn("answer cut off at max tokens (/max to raise it)")
        self.save_chat()

    def on_fail(self, msg):
        self.render_stream(final=True)
        self._finish()
        self.err(msg)
        if self.proc and self.proc.poll() is not None:
            self.ready = False
            self.set_state("offline")
            self.err("model server has exited (out of VRAM?). /restart, or lower /ctx or /ngl.")
        self._rollback()

    def save_chat(self):
        if not self.chat["messages"]:
            return
        if not self.chat["title"]:
            self.chat["title"] = self.chat["messages"][0]["content"].strip().replace("\n", " ")[:60]
        self.chat["updated"] = datetime.now().isoformat(timespec="seconds")
        try:
            (CHATS / f"{self.chat['id']}.json").write_text(json.dumps(self.chat, ensure_ascii=False, indent=1), "utf-8")
        except OSError as e:
            self.err(f"could not save chat: {e}")

    def render_all(self):
        self.out.clear()
        self.codes = []
        msgs = self.chat["messages"]
        if self.mini and msgs:
            last = max((i for i, m in enumerate(msgs) if m["role"] == "user"), default=0)
            msgs = msgs[last:]
        for m in msgs:
            if m["role"] == "user":
                self.out.append(user_html(m))
            else:
                h, c = md_to_html(m["content"], len(self.codes))
                self.codes += c
                self.out.append(ASST_HEADER)
                self.out.append(h)
        sb = self.out.verticalScrollBar()
        sb.setValue(sb.maximum())

    # ── window behaviour ──
    def set_pin(self, on):
        self.cfg["pinned"] = bool(on)
        self.title.btn_pin.setChecked(bool(on))
        save_cfg(self.cfg)
        done = False
        if IS_WIN and self.isVisible():
            try:
                u = ctypes.windll.user32
                u.SetWindowPos.argtypes = [wintypes.HWND, wintypes.HWND, ctypes.c_int, ctypes.c_int,
                                           ctypes.c_int, ctypes.c_int, ctypes.c_uint]
                done = bool(u.SetWindowPos(wintypes.HWND(int(self.winId())), wintypes.HWND(-1 if on else -2),
                                           0, 0, 0, 0, 0x13))
            except Exception:
                done = False
        if not done:
            self.setWindowFlag(Qt.WindowStaysOnTopHint, bool(on))
            self.show()
        self.refresh_status()

    def set_mini(self, on):
        on = bool(on)
        if on == self.mini:
            return
        if on:
            self._normal_geo = self.geometry()
            self.showNormal()
            self.resize(460, 300)
        elif self._normal_geo:
            self.setGeometry(self._normal_geo)
        self.mini = on
        self.title.btn_mini.setChecked(on)
        self.statusw.setVisible(not on)
        self.grip2.setVisible(on)
        self.setWindowOpacity(0.94 if on else 1.0)
        self.render_all()
        self.refresh_status()

    def toggle_max(self):
        self.showNormal() if self.isMaximized() else self.showMaximized()

    def toggle_visible(self):
        if self.isVisible() and not self.isMinimized() and self.isActiveWindow():
            self.hide()
        else:
            self.showNormal()
            self.raise_()
            self.activateWindow()
            self.prompt.setFocus()

    def register_hotkey(self, announce=True):
        if not IS_WIN:
            return
        try:
            mods, key = parse_hotkey(self.cfg["hotkey"])
        except ValueError as e:
            return self.err(f"bad hotkey: {e}")
        u = ctypes.windll.user32
        u.UnregisterHotKey(None, 1)
        if u.RegisterHotKey(None, 1, mods, key):
            if announce:
                self.ok(f"global hotkey: {self.cfg['hotkey']}")
        else:
            self.warn(f"hotkey {self.cfg['hotkey']} is taken by another app; choose one with /hotkey")

    def closeEvent(self, e):
        if self.gen:
            self.gen.cancel()
        self.gpu.stop()
        if IS_WIN:
            ctypes.windll.user32.UnregisterHotKey(None, 1)
        self.stop_server()
        self.tray.hide()
        e.accept()
        QApplication.quit()

    # ── slash commands ──
    def cmd_help(self, a):
        self.info(HELP, C["fg"])

    def cmd_new(self, a):
        if self.gen:
            return self.warn("stop generation first")
        self.chat, self.pending = new_chat(), []
        self.cmd_cls("")
        self.ok("new chat")

    cmd_clear = cmd_new

    def cmd_cls(self, a=""):
        self.out.clear()
        self.codes = []

    def cmd_stop(self, a=""):
        if self.gen:
            self.gen.cancel()

    def cmd_retry(self, a):
        m = self.chat["messages"]
        if self.gen or not self.ready:
            return self.warn("not available right now")
        if m and m[-1]["role"] == "assistant":
            m.pop()
        if not m or m[-1]["role"] != "user":
            return self.warn("nothing to retry")
        self.generate()

    def cmd_copy(self, a):
        last = next((m for m in reversed(self.chat["messages"]) if m["role"] == "assistant"), None)
        if last:
            QApplication.clipboard().setText(last["content"])
            self.ok("last answer copied")
        else:
            self.warn("no answer yet")

    def cmd_upload(self, a):
        if a:
            return self.attach(a)
        files, _ = QFileDialog.getOpenFileNames(
            self, "Attach files", "", "Supported (*.txt *.md *.csv *.json *.xml *.yaml *.yml *.log *.py *.js "
            "*.ts *.html *.css *.c *.cpp *.cs *.java *.go *.rs *.sql *.pdf *.docx);;All files (*)")
        for f in files:
            self.attach(f)

    def cmd_files(self, a):
        if not self.pending:
            return self.info("no pending attachments", C["dim"])
        self.info("\n".join(f"[{i}] {f['name']}  ~{f['tokens']:,} tok" for i, f in enumerate(self.pending, 1)))

    def cmd_detach(self, a):
        if a.isdigit() and 0 < int(a) <= len(self.pending):
            self.pending.pop(int(a) - 1)
        else:
            self.pending = []
        self.ok("attachment(s) removed")

    def cmd_system(self, a):
        if not a:
            return self.info("system prompt:\n" + self.cfg["system"], C["dim"])
        self.cfg["system"] = DEFAULTS["system"] if a == "reset" else a
        save_cfg(self.cfg)
        self.ok("system prompt updated")

    def _num(self, a, lo, hi, key, cast=float):
        try:
            v = cast(a)
            assert lo <= v <= hi
        except Exception:
            return self.err(f"value must be between {lo} and {hi}")
        self.cfg[key] = v
        save_cfg(self.cfg)
        self.ok(f"{key} = {v}")
        return True

    def cmd_temp(self, a):
        self._num(a, 0, 2, "temp")

    def cmd_max(self, a):
        self._num(a, 64, self.cfg["ctx"] // 2, "max_tokens", int)

    def cmd_ctx(self, a):
        if self._num(a, 1024, 16384, "ctx", int):
            if int(a) > 8192:
                self.warn("above 8192 will likely spill into system RAM on 6 GB VRAM (slower)")
            self.start_server()

    def cmd_ngl(self, a):
        if self._num(a, 0, 99, "ngl", int):
            self.start_server()

    def cmd_quant(self, a):
        q = a.upper()
        if not re.fullmatch(r"Q[2-8]_K_[SML]|Q8_0", q):
            return self.err("usage: /quant Q4_K_M | Q3_K_M | Q4_K_S | Q5_K_M")
        self.cfg["model"] = f"Qwen2.5-7B-Instruct-{q}.gguf"
        save_cfg(self.cfg)
        self.start_server()

    def cmd_pin(self, a):
        self.set_pin(not self.cfg["pinned"])

    def cmd_mini(self, a):
        self.set_mini(not self.mini)

    def cmd_hotkey(self, a):
        if a:
            self.cfg["hotkey"] = a.lower().replace(" ", "")
            save_cfg(self.cfg)
        self.register_hotkey()

    def cmd_history(self, a):
        items = []
        for f in CHATS.glob("*.json"):
            try:
                items.append(json.loads(f.read_text("utf-8")))
            except Exception:
                pass
        items.sort(key=lambda d: d.get("updated", ""), reverse=True)
        self.hist = items[:30]
        if not self.hist:
            return self.info("no saved chats yet", C["dim"])
        self.info("\n".join(f"[{i:>2}] {d['updated'].replace('T', ' ')[:16]}  {d.get('title') or '(untitled)'}  "
                            f"({len(d['messages'])} msgs)" for i, d in enumerate(self.hist, 1))
                  + "\n\n/load <n> to open · /delete <n> to remove")

    def _pick(self, a):
        if not self.hist:
            self.cmd_history("")
        if a.isdigit() and 0 < int(a) <= len(self.hist):
            return self.hist[int(a) - 1]
        self.err("give a number from /history")

    def cmd_load(self, a):
        d = self._pick(a)
        if d and not self.gen:
            self.chat, self.pending = d, []
            self.render_all()
            self.ok(f"loaded: {d.get('title') or d['id']}")

    def cmd_delete(self, a):
        d = self._pick(a)
        if d:
            (CHATS / f"{d['id']}.json").unlink(missing_ok=True)
            self.hist.remove(d)
            if d["id"] == self.chat["id"]:
                self.chat = new_chat()
            self.ok("deleted")

    def cmd_status(self, a):
        c = self.cfg
        self.info(f"model   {c['model']}\nctx     {c['ctx']}   gpu layers {c['ngl']}   temp {c['temp']}   "
                  f"max {c['max_tokens']}\nhotkey  {c['hotkey']}   pinned {c['pinned']}   mini {self.mini}\n"
                  f"ready   {self.ready}\ndata    {DATA}")

    def cmd_restart(self, a):
        if self.gen:
            return self.warn("stop generation first")
        self.start_server()

    def cmd_setup(self, a):
        self.begin_setup()

    def cmd_quit(self, a):
        self.close()


def main():
    os.environ["NO_PROXY"] = "127.0.0.1,localhost," + os.environ.get("NO_PROXY", "")
    if IS_WIN:
        try:
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("TermAI.LocalChat")
        except Exception:
            pass
    app = QApplication(sys.argv)
    app.setApplicationName(APP)
    app.setQuitOnLastWindowClosed(False)
    w = Main()
    w.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
