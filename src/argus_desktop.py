"""A.R.G.U.S. desktop app: the dashboard in its own native window.

Run from the src folder:

    python argus_desktop.py

This starts the same backend as `python allnew.py` (one server on port 8000 that the
Android app also connects to at ws://<this PC>:8000/ws) and shows the dashboard in a
native window instead of a browser tab. On Windows the window uses Edge WebView2, which
ships with Windows 10 and 11. A launch screen (the ARGUS eye drawing itself, then each
loading step with a counter) shows while the models load. Closing the window shuts the backend down.

If an A.R.G.U.S. server is already running on the port, the window simply attaches to it.

The Windows installer (installer/build_installer.ps1) ships this file as the app's entry
point, together with Python, PyTorch and every model, so it runs fully offline.

Options
    --browser   open the dashboard in the default browser instead of a window
    --debug     enable the WebView developer tools (right click > Inspect)
"""

import argparse
import json
import os
import socket
import sys
import threading
import time
import traceback
import webbrowser

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PORT = int(os.getenv("ARGUS_PORT", "8000"))
URL = f"http://127.0.0.1:{PORT}/"
WS_MAX_SIZE = 32 * 1024 * 1024


def configure_installed_app():
    """In the installed app (data folder next to app/), use the bundled models and stay offline.

    Installed layout:  ARGUS/python, ARGUS/app/src (this file), ARGUS/data (models, logs).
    A source checkout has no data/.argus_data marker, so nothing changes there.
    """
    data = os.path.abspath(os.path.join(BASE_DIR, "..", "..", "data"))
    if not os.path.isfile(os.path.join(data, ".argus_data")):
        return False
    os.environ.setdefault("ARGUS_HOME", data)
    try:
        with open(os.path.join(data, ".argus_data"), encoding="utf-8") as f:
            settings = json.load(f).get("settings", {})
    except (OSError, ValueError):
        settings = {}
    for name, rel in settings.items():  # bundled Qwen2-VL, Whisper and mBART folders
        os.environ.setdefault(name, os.path.join(data, rel))
    os.environ.setdefault("HF_HOME", os.path.join(data, "hf_cache"))
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    # Logs go next to the app when that folder is writable, otherwise (e.g. installed under
    # Program Files) to %LOCALAPPDATA%\ARGUS\logs.
    logs = os.path.join(data, "logs")
    try:
        os.makedirs(logs, exist_ok=True)
        probe = os.path.join(logs, ".write_test")
        with open(probe, "w"):
            pass
        os.remove(probe)
    except OSError:
        logs = os.path.join(os.environ.get("LOCALAPPDATA", os.path.expanduser("~")), "ARGUS", "logs")
        os.makedirs(logs, exist_ok=True)
    os.environ.setdefault("ARGUS_LATENCY_LOG", os.path.join(logs, "latency.csv"))
    # pythonw (the Start-menu shortcut) has no console: keep the output in a log file instead.
    if sys.stdout is None or sys.stderr is None:
        log = open(os.path.join(logs, "argus.log"), "w", encoding="utf-8", buffering=1)
        sys.stdout = sys.stdout or log
        sys.stderr = sys.stderr or log
    return True


def icon_path():
    for path in (os.path.join(BASE_DIR, "..", "..", "argus.ico"), os.path.join(BASE_DIR, "..", "installer", "argus.ico")):
        if os.path.isfile(path):
            return os.path.abspath(path)
    return None


def set_window_icon(window):
    """Windows: show the A.R.G.U.S. icon on the window and taskbar instead of Python's."""
    ico = icon_path()
    if not ico or sys.platform != "win32":
        return
    try:
        from System import Action
        from System.Drawing import Icon
        form = window.native
        form.Invoke(Action(lambda: setattr(form, "Icon", Icon(ico))))
    except Exception as exc:
        print(f"[WARNING] Could not set the window icon: {exc}")


def check_gpu():
    """Return None if a CUDA GPU is usable, else a message for the loading screen."""
    try:
        import torch
    except Exception as exc:  # broken install
        return f"PyTorch could not be loaded ({exc}). Try reinstalling A.R.G.U.S."
    if not torch.cuda.is_available():
        return ("A.R.G.U.S. needs an NVIDIA graphics card (8 GB or more) with a recent driver.\n"
                "No usable CUDA GPU was found. If this PC has one, update the NVIDIA driver "
                "(version 570 or newer) from nvidia.com and start A.R.G.U.S. again.")
    vram = torch.cuda.get_device_properties(0).total_memory / 1024 ** 3
    if vram < 7.5:
        print(f"[WARNING] {torch.cuda.get_device_name(0)} has {vram:.1f} GB VRAM; 8 GB or more is recommended.")
    return None


# The launch screen. It shows while the models load, before the server can serve anything,
# so it is one self-contained page: the fonts are put inline from assets/fonts.
SPLASH_TEMPLATE = """<!DOCTYPE html>
<html data-theme="__THEME__"><head><meta charset="UTF-8"><style>
@font-face{font-family:Inter;font-weight:500;src:url(__F500__) format("woff2")}
@font-face{font-family:Inter;font-weight:600;src:url(__F600__) format("woff2")}
@font-face{font-family:"Inter Display";font-weight:800;src:url(__F800__) format("woff2")}
:root{--bg:#F2F0EA;--ink:#121212;--g1:#6E6C67;--g2:#D6D3CB;--sig:#FF5A00;--warn:#C8102E;
  --ease:cubic-bezier(.7,0,.2,1);--pad:max(2.4vw,16px)}
:root[data-theme=dark]{--bg:#121212;--ink:#EDEBE6;--g1:#8C8A85;--g2:#2C2B29;--warn:#FF6B6B}
*{box-sizing:border-box}
html,body{height:100%;margin:0;overflow:hidden;background:var(--bg);color:var(--ink);
  font:500 14px/1.45 Inter,"Segoe UI",system-ui,sans-serif;-webkit-font-smoothing:antialiased;cursor:default;user-select:none}
.grid{position:absolute;inset:0;display:grid;grid-template-columns:repeat(12,1fr);column-gap:24px;padding:0 var(--pad);pointer-events:none}
.grid i{border-left:1px solid var(--g2);transform-origin:top;transform:scaleY(0);animation:grow 1.1s linear forwards}
.grid i:last-child{border-right:1px solid var(--g2)}
@keyframes grow{to{transform:scaleY(1)}}
.lw{position:relative;height:100%;display:grid;grid-template-columns:repeat(12,minmax(0,1fr));column-gap:24px;
  align-content:center;padding:0 var(--pad)}
.eye{grid-column:1/6;width:100%;max-width:520px;height:auto;overflow:visible}
.eye path{fill:none;stroke:var(--ink);stroke-width:7;stroke-linecap:round;stroke-dasharray:640;stroke-dashoffset:640;
  animation:draw 1s var(--ease) forwards .5s}
.eye path+path{animation-delay:.75s}
.eye circle{fill:var(--sig);transform-origin:200px 110px;transform:scale(0);animation:drop .7s var(--ease) forwards 1.5s}
.eye.look circle{animation:drop .7s var(--ease) forwards 1.5s,look 5s ease-in-out 3s infinite}
@keyframes draw{to{stroke-dashoffset:0}}
@keyframes drop{to{transform:scale(1)}}
@keyframes look{0%,100%{transform:translateX(0)}20%{transform:translateX(-34px)}45%{transform:translateX(30px)}60%{transform:translateX(0)}}
.word{grid-column:1/9;display:flex;font:800 clamp(84px,15vw,230px)/.85 "Inter Display",Inter,"Segoe UI",sans-serif;
  letter-spacing:-.05em;margin-top:18px;padding-bottom:.16em;overflow:hidden}
.word span{display:inline-block;transform:translateY(125%);animation:rise .6s var(--ease) forwards}
@keyframes rise{to{transform:none}}
.steps{grid-column:9/13;align-self:end;list-style:none;margin:0;padding:0}
.steps li{border-top:1px solid var(--ink);padding:8px 0 10px;opacity:.35;transition:opacity .25s}
.steps li.on{opacity:1}
.steps b{font-weight:600}
.steps span{display:block;color:var(--g1)}
.steps .bar{height:3px;background:var(--g2);margin-top:6px}
.steps .bar i{display:block;height:100%;width:0;background:var(--ink);transition:width .4s linear}
.pct{position:absolute;left:var(--pad);bottom:24px;display:flex;align-items:flex-end;font:800 clamp(40px,6vw,88px)/1 "Inter Display",Inter,sans-serif;letter-spacing:-.04em;font-variant-numeric:tabular-nums}
.pct .sign{font-size:.36em;line-height:1;margin:0 0 .16em .1em;letter-spacing:0}
.pct small{font:500 14px/1 Inter,"Segoe UI",sans-serif;color:var(--g1);letter-spacing:0;margin:0 0 .5em 14px}
.line{position:absolute;right:var(--pad);bottom:30px;width:min(48vw,640px);text-align:right;color:var(--g1);font-size:12px;
  white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.err{display:none;grid-column:6/13;align-self:end;border-top:3px solid var(--warn);padding-top:12px}
.err h2{margin:0 0 8px;font:800 28px/1.1 "Inter Display",Inter,sans-serif;letter-spacing:-.02em;color:var(--warn)}
.err pre{margin:0;max-height:38vh;overflow:auto;white-space:pre-wrap;font:12px/1.5 Consolas,monospace;user-select:text;cursor:text}
.failed .steps,.failed .line{display:none}
.failed .err{display:block}
.failed .eye circle{fill:var(--g1)}
.wipe{position:fixed;inset:0;background:var(--bg);clip-path:inset(100% 0 0 0);transition:clip-path .7s var(--ease);z-index:5}
.done .wipe{clip-path:inset(0)}
@media (max-width:1100px){.steps{grid-column:8/13}.eye{grid-column:1/6}}
@media (prefers-reduced-motion:reduce){*{animation-duration:.01s!important;animation-delay:0s!important;transition-duration:.01s!important}}
</style></head><body>
<div class="grid" id="grid" aria-hidden="true"></div>
<div class="lw" id="lw">
  <svg class="eye look" viewBox="0 0 400 220" aria-hidden="true"><path d="M12 110 Q200 -60 388 110"/><path d="M12 110 Q200 280 388 110"/><circle cx="200" cy="110" r="52"/></svg>
  <div class="word" id="word" aria-label="argus"></div>
  <ol class="steps" id="steps"></ol>
  <div class="err" id="err"><h2>ARGUS could not start</h2><pre id="errText"></pre></div>
</div>
<div class="pct" id="pct" role="progressbar" aria-valuemin="1" aria-valuemax="100" aria-valuenow="1"><span id="pctNum">1</span><span class="sign">%</span><small id="pctNote">loading</small></div>
<div class="line" id="line"></div>
<div class="wipe"></div>
<script>
// Each step lights up when the server prints the line that starts it (see allnew.py).
var STEPS = [
  ["Vision model", "Qwen2-VL 2B + ARGUS fine-tune", ["Booting", "Qwen2-VL", "adapter", "Adapter"]],
  ["Hearing", "Whisper, Bangla and English", ["Whisper"]],
  ["Screen and sign language", "screen reader, sign models", ["screen capture", "DXCam", "MSS", "Sign language"]],
  ["Voice", "Bangla male voice, offline", ["[TTS]", "[LANGUAGE]"]],
  ["Warm-up", "so the first answer is quick", ["Warming up", "Warm-up done", "ARGUS server", "PC wake word"]]
];
var step = 0, stepAt = performance.now(), finished = false, failed = false, shown = 1;
document.getElementById("grid").innerHTML = Array.from({length: 12}, function (_, i) { return '<i style="animation-delay:' + i * 40 + 'ms"></i>'; }).join("");
document.getElementById("word").innerHTML = "argus".split("").map(function (c, i) { return '<span style="animation-delay:' + (1.2 + i * .08) + 's">' + c + "</span>"; }).join("");
document.getElementById("steps").innerHTML = STEPS.map(function (s) { return "<li><b>" + s[0] + "</b><span>" + s[1] + '</span><div class="bar"><i></i></div></li>'; }).join("");
var lis = Array.prototype.slice.call(document.querySelectorAll(".steps li"));
function setStatus(t) {
  document.getElementById("line").textContent = t;
  for (var i = STEPS.length - 1; i > step; i--) {
    if (STEPS[i][2].some(function (k) { return t.indexOf(k) >= 0; })) { step = i; stepAt = performance.now(); break; }
  }
}
function ready() { finished = true; step = STEPS.length; }
function leave() { document.body.classList.add("done"); }
function showError(t) {
  failed = true;
  document.getElementById("errText").textContent = t;
  document.body.classList.add("failed");
  document.querySelector(".eye").classList.remove("look");
  document.getElementById("pctNote").textContent = "stopped";
}
function tick(now) {
  // Inside a step the bar creeps toward 90% (the models give no progress of their own), then
  // fills when the next step's line arrives.
  var inside = finished ? 0 : 0.9 * (1 - Math.exp(-(now - stepAt) / 9000));
  var p = Math.min(1, (step + inside) / STEPS.length);
  lis.forEach(function (li, i) {
    var f = i < step ? 1 : i === step ? inside : 0;
    li.classList.toggle("on", i <= step);
    li.querySelector("i").style.width = (f * 100) + "%";
  });
  if (!failed) {
    // 1 to 100 %: at 100 the app opens
    var target = Math.max(1, Math.floor(p * 100));
    shown = Math.max(shown, Math.min(target, shown + 2));
    document.getElementById("pctNum").textContent = shown;
    document.getElementById("pct").setAttribute("aria-valuenow", shown);
    document.getElementById("pctNote").textContent = shown >= 100 ? "ready" : "loading";
  }
  requestAnimationFrame(tick);
}
requestAnimationFrame(tick);
</script></body></html>"""


def windows_dark_mode():
    """True when Windows apps use the dark theme, so the launch screen opens in Ink."""
    if sys.platform != "win32":
        return False
    try:
        import winreg
        key = winreg.OpenKey(winreg.HKEY_CURRENT_USER, r"Software\Microsoft\Windows\CurrentVersion\Themes\Personalize")
        light, _ = winreg.QueryValueEx(key, "AppsUseLightTheme")
        return light == 0
    except OSError:
        return False


def splash_html(dark=False):
    import base64

    def font(name):
        try:
            with open(os.path.join(BASE_DIR, "assets", "fonts", name), "rb") as f:
                return "data:font/woff2;base64," + base64.b64encode(f.read()).decode("ascii")
        except OSError:  # no bundled font: Segoe UI is used instead
            return "about:blank"

    return (SPLASH_TEMPLATE.replace("__THEME__", "dark" if dark else "light")
            .replace("__F500__", font("inter-500.woff2"))
            .replace("__F600__", font("inter-600.woff2"))
            .replace("__F800__", font("inter-display-800.woff2")))


def port_in_use(port):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.3)
        return s.connect_ex(("127.0.0.1", port)) == 0


class SplashTee:
    """Copies console output to the real console and shows each line on the loading screen."""

    def __init__(self, stream, on_line):
        self.stream = stream
        self.on_line = on_line
        self.active = True
        self._buf = ""

    def write(self, text):
        try:
            self.stream.write(text)
        except UnicodeEncodeError:  # a console that can't show Bangla: never let a print stop ARGUS
            enc = getattr(self.stream, "encoding", None) or "ascii"
            self.stream.write(text.encode(enc, "backslashreplace").decode(enc, "replace"))
        if self.active:
            self._buf += text
            while "\n" in self._buf:
                line, self._buf = self._buf.split("\n", 1)
                line = line.strip()
                if line:
                    try:
                        self.on_line(line)
                    except Exception:
                        pass
        return len(text)

    def flush(self):
        self.stream.flush()

    def __getattr__(self, name):
        return getattr(self.stream, name)


class Backend:
    """Imports allnew (which loads the models) and runs its FastAPI app with uvicorn in a thread."""

    def __init__(self):
        self.server = None
        self.thread = None

    def start(self, timeout=60):
        os.chdir(BASE_DIR)  # allnew resolves model and log paths from the src folder
        if BASE_DIR not in sys.path:
            sys.path.insert(0, BASE_DIR)
        import uvicorn
        import allnew

        config = uvicorn.Config(allnew.app, host="0.0.0.0", port=PORT, ws_max_size=WS_MAX_SIZE)
        self.server = uvicorn.Server(config)
        self.thread = threading.Thread(target=self.server.run, name="argus-backend", daemon=True)
        self.thread.start()
        deadline = time.time() + timeout
        while not self.server.started:
            if not self.thread.is_alive():
                raise RuntimeError(f"The server stopped during startup. Is port {PORT} free?")
            if time.time() > deadline:
                raise RuntimeError("The server did not start in time.")
            time.sleep(0.1)

    def stop(self):
        if self.server is not None:
            self.server.should_exit = True
            if self.thread is not None:
                self.thread.join(timeout=5)


def run_browser():
    """Fallback: run the backend and open the dashboard in the default browser."""
    backend = Backend()
    if not port_in_use(PORT):
        backend.start()
    print(f"\n[SYSTEM] A.R.G.U.S. running at {URL}")
    webbrowser.open(URL)
    try:
        while backend.thread is None or backend.thread.is_alive():
            time.sleep(0.5)
    except KeyboardInterrupt:
        pass
    finally:
        backend.stop()


def run_window(debug=False):
    # WebView2 would otherwise ask for webcam/mic permission on every launch. The window only
    # ever shows our own local dashboard, so let it use the real devices without the prompt.
    extra = os.environ.get("WEBVIEW2_ADDITIONAL_BROWSER_ARGUMENTS", "")
    if "--use-fake-ui-for-media-stream" not in extra:
        os.environ["WEBVIEW2_ADDITIONAL_BROWSER_ARGUMENTS"] = (extra + " --use-fake-ui-for-media-stream").strip()

    if sys.platform == "win32":
        try:  # group the taskbar button under A.R.G.U.S., not under pythonw.exe
            import ctypes
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("ARGUS.Desktop")
        except Exception:
            pass

    import webview

    backend = Backend()
    attach = port_in_use(PORT)
    dark = windows_dark_mode()
    window = webview.create_window(
        "A.R.G.U.S.",
        url=URL if attach else None,
        html=None if attach else splash_html(dark),
        width=1440,
        height=900,
        min_size=(960, 640),
        background_color="#121212" if dark else "#F2F0EA",
        text_select=True,
    )

    window.events.shown += lambda: set_window_icon(window)

    def boot():
        if attach:
            print(f"[SYSTEM] Attached to the A.R.G.U.S. server already running on port {PORT}.")
            return
        tee = SplashTee(sys.stdout, lambda line: window.evaluate_js(f"setStatus({json.dumps(line)})"))
        sys.stdout = tee
        try:
            problem = check_gpu()
            if problem:
                tee.active = False
                window.evaluate_js(f"showError({json.dumps(problem)})")
                return
            backend.start()
            tee.active = False
            print(f"\n[SYSTEM] A.R.G.U.S. running at {URL} (desktop window)")
            # Let the counter reach 100, wipe the screen, then open the app. The app skips
            # its own short intro because this launch screen already played.
            window.evaluate_js("ready()")
            time.sleep(0.9)
            window.evaluate_js("leave()")
            time.sleep(0.75)
            window.load_url(URL + "?launched=1")
        except Exception as exc:
            tee.active = False
            traceback.print_exc()
            message = f"{type(exc).__name__}: {exc}\n\nThe console window shows the details."
            window.evaluate_js(f"showError({json.dumps(message)})")

    webview.start(boot, debug=debug, private_mode=False)

    # The window was closed: stop the server, then exit even if mic or model threads are still busy.
    backend.stop()
    os._exit(0)


def main():
    parser = argparse.ArgumentParser(description="A.R.G.U.S. desktop app")
    parser.add_argument("--browser", action="store_true", help="open in the default browser instead of a window")
    parser.add_argument("--debug", action="store_true", help="enable WebView developer tools")
    args = parser.parse_args()
    for stream in (sys.stdout, sys.stderr):  # Bangla in the console must never raise (see SplashTee.write)
        try:
            stream.reconfigure(errors="backslashreplace")
        except Exception:
            pass
    if configure_installed_app():
        print(f"[SYSTEM] Installed app, using bundled models in {os.environ['ARGUS_HOME']}")

    if args.browser:
        run_browser()
        return
    try:
        import webview  # noqa: F401
    except ImportError:
        print("[WARNING] pywebview is not installed (pip install pywebview). Opening the browser instead.")
        run_browser()
        return
    run_window(debug=args.debug)


if __name__ == "__main__":
    main()
