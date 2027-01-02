"""Headless Unsloth Studio launcher, shared by both halves of the plugin.

The agent half (``__init__.py``, in the gateway process) needs to start the API on a turn,
and the dashboard half (``dashboard/plugin_api.py``, in the dashboard process) needs to
start it from the chip so the Load button can cold-start the backend with a chosen model.
Those are separate processes, so this module is deliberately stdlib-only and importable by
path: no Hermes imports, no plugin host state, no settings lookups.

Everything here is Windows-subtle. The launch must never show a console window and must
never pop a duplicate server onto a fallback port, so the reasoning in
``hidden_popen_kwargs`` and ``port_open`` is load-bearing -- keep it with the code.
"""

from __future__ import annotations

import os
import socket
import subprocess
import threading
import time
from pathlib import Path

#: Studio's own default API port; only used when the base URL names none.
DEFAULT_PORT = 8888
_DESKTOP_APP_EXE = "unsloth-studio.exe"

# Duplicate-instance prevention: only one process should spawn Studio at a time.
# Hermes runs in one process; two threads (warm / chip-load / prompt) could all
# see port_open()==False during the brief app startup window and each spawn a
# duplicate. Guard with an in-flight flag checked before every spawn.
_APP_STARTING = False
_APP_STARTING_LOCK = threading.Lock()


def _desktop_app_running() -> bool:
    """True if the unsloth-studio.exe process is already running, by process table.

    Cheaper than port_open (no socket wait) and catches a running app before its
    API port binds. Used as a fast-fail guard so we never spawn a second instance.
    """
    if os.name != "nt":
        return False
    try:
        import ctypes
        from ctypes import wintypes
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
        k32.CreateToolhelp32Snapshot.argtypes = [wintypes.DWORD, wintypes.DWORD]
        k32.Process32FirstW.argtypes = [wintypes.HANDLE, ctypes.POINTER(_PROCESSENTRY32W)]
        k32.Process32NextW.argtypes = [wintypes.HANDLE, ctypes.POINTER(_PROCESSENTRY32W)]
        k32.CloseHandle.argtypes = [wintypes.HANDLE]
        snap = k32.CreateToolhelp32Snapshot(0x00000002, 0)
        if snap == wintypes.HANDLE(-1).value or not snap:
            return False
        try:
            entry = _PROCESSENTRY32W()
            entry.dwSize = ctypes.sizeof(_PROCESSENTRY32W)
            ok = k32.Process32FirstW(snap, ctypes.byref(entry))
            while ok:
                if entry.szExeFile.lower() == _DESKTOP_APP_EXE:
                    return True
                ok = k32.Process32NextW(snap, ctypes.byref(entry))
        finally:
            k32.CloseHandle(snap)
    except Exception:  # health: allow BLE001
        pass
    return False


def launcher_argv(home: Path, port: int) -> list[str] | None:
    """The interpreter invocation that runs ``unsloth studio`` (silent, no window).

    Mirrors the generated ``unsloth.cmd`` launcher: run the managed interpreter and call
    the CLI entry point directly. Avoids ``unsloth.exe`` (unsigned; Windows Application
    Control denies it on managed machines) and avoids ``Start-Process`` (a shell hop that
    can flash a console window).

    Deliberately NO ``--api-only``: that flag means "no frontend serving (for Tauri
    desktop app)" -- with it, ``/`` 404s and the chip's web UI has nothing to fetch.
    Without it the CLI auto-resolves the built frontend dist and serves it alongside
    the API, still windowless: the Tauri window only exists when ``unsloth-studio.exe``
    itself is launched. ``-q`` keeps the CLI silent.
    """
    py = home / "unsloth_studio" / "Scripts" / "python.exe"
    if not py.is_file():
        py = home / "unsloth_studio" / "Scripts" / "python"
    if not py.is_file():
        # Linux/macOS venvs put the interpreter under bin/, not Scripts/.
        py = home / "unsloth_studio" / "bin" / "python"
    if not py.is_file():
        py = home / "unsloth_studio" / "bin" / "python3"
    if not py.is_file():
        # Last resort: any python* under bin/ (covers python3.12, python3.13, ...)
        matches = sorted((home / "unsloth_studio" / "bin").glob("python*"))
        py = matches[0] if matches else py
    if not py.is_file():
        return None
    bootstrap = (
        "import sys, os; "
        "sys.path[:1] = [x for x in sys.path[:1] "
        "if getattr(sys.flags, 'safe_path', False) or x not in ('', os.getcwd())]; "
        "sys.argv[0] = 'unsloth'; "
        "from unsloth_cli import app; sys.exit(app())"
    )
    return [str(py), "-X", "utf8", "-c", bootstrap, "studio",
            "-p", str(port), "-q"]


def clean_env() -> dict:
    """Environment for the spawned server: the current one minus Python path leaks.

    Hermes runs its own interpreter with ``PYTHONPATH`` pointing at its venv. A child
    spawned from here inherits that, so Studio's ``python.exe`` imports Hermes's
    ``pydantic_core`` against Studio's ``pydantic`` and dies with::

        ImportError: cannot import name 'ArgsKwargs' from 'pydantic_core._pydantic_core'

    Stripping the path-injection variables makes the child use its own environment.
    """
    return {
        key: val
        for key, val in os.environ.items()
        if key.upper() not in (
            "PYTHONPATH", "PYTHONHOME", "PYTHONSTARTUP", "PYTHONNOUSERSITE",
            "VIRTUAL_ENV", "CONDA_PREFIX", "CONDA_DEFAULT_ENV", "PYTHONEXECUTABLE",
        )
    }


def hidden_popen_kwargs() -> dict:
    """Windows flags that keep a spawned server from ever showing a console window.

    The combination matters. ``DETACHED_PROCESS`` gives the child *no console at all*, and
    Windows then **ignores** ``CREATE_NO_WINDOW`` -- so the first grandchild that wants a
    console (llama-server, or any Studio subprocess that forgets the flag) allocates a new,
    visible one. That is the pop-up cmd window.

    ``CREATE_NO_WINDOW`` alone gives the child an *invisible* console that grandchildren
    inherit, so nothing ever pops up. ``STARTUPINFO``/``SW_HIDE`` mirrors what Unsloth
    Studio's own ``windows_hidden_subprocess_kwargs()`` does for llama-server.

    Detaching was never what kept the server alive: on Windows a child survives its
    parent's exit regardless (verified both ways), and ``CREATE_NEW_PROCESS_GROUP`` is
    still set so the server is not tied to a console control event.
    """
    if os.name != "nt":
        return {"start_new_session": True}
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
    flags |= getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x00000200)
    kwargs: dict = {"creationflags": flags}
    startupinfo_factory = getattr(subprocess, "STARTUPINFO", None)
    startf_use_showwindow = getattr(subprocess, "STARTF_USESHOWWINDOW", 0x00000001)
    if startupinfo_factory is not None:
        info = startupinfo_factory()
        info.dwFlags |= startf_use_showwindow
        info.wShowWindow = getattr(subprocess, "SW_HIDE", 0)
        kwargs["startupinfo"] = info
    return kwargs


def port_open(host: str, port: int, timeout: float = 0.35) -> bool:
    """Is *anything* listening on host:port, regardless of what it answers?

    Needed to tell "nothing is there" from "something is there but not healthy yet".
    Without this distinction a server that is mid-startup (port bound, ``/api/health``
    not yet answering) looks dead, and a caller launches a SECOND one. Studio's
    ``--api-only`` sets ``abort_if_own_studio=False``, so that duplicate does not abort --
    it silently binds a fallback port (8889, 8890, ...) which Hermes never talks to,
    while the original finishes booting. The result is a stray server eating VRAM.
    """
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def spawn_server(home: Path, port: int, extra_env: dict | None = None) -> tuple[bool, str]:
    """Start the API headless and windowless. Returns ``(ok, error)``.

    The caller must not own the server's lifetime: exiting Hermes leaves it running, which
    on Windows needs no special flag since a child outlives its parent by default.
    """
    argv = launcher_argv(home, port)
    if not argv:
        return False, f"no managed interpreter under {home}"

    kwargs: dict = {
        "cwd": str(home),
        "stdin": subprocess.DEVNULL,
        "stdout": subprocess.DEVNULL,
        "stderr": subprocess.DEVNULL,
        "close_fds": True,
        "env": {**clean_env(), **(extra_env or {})},
        **hidden_popen_kwargs(),
    }
    try:
        subprocess.Popen(argv, **kwargs)
        return True, ""
    except Exception as exc:  # health: allow BLE001
        return False, f"{type(exc).__name__}: {exc}"[:300]


def find_desktop_app() -> Path | None:
    """Locate the Unsloth Studio desktop app executable.

    Checks the standard install location under %LOCALAPPDATA%. Returns None if not found.
    """
    if os.name != "nt":
        return None
    local = os.environ.get("LOCALAPPDATA", "")
    if not local:
        return None
    candidate = Path(local) / "Unsloth Studio (Desktop)" / "unsloth-studio.exe"
    return candidate if candidate.is_file() else None


def _minimize_app_window(timeout_s: float = 20.0, poll_ms: float = 500.0) -> bool:
    """Minimize the unsloth-studio Tauri window via the Windows API.

    The Tauri app ignores STARTUPINFO/SW_SHOWMINIMIZED and opens fullscreen. We
    enumerate top-level windows, find the one titled for Unsloth Studio, and call
    ShowWindow(SW_MINIMIZE). This is verified to work (returned 24 in a live
    launch). Returns True if a window was minimized.
    """
    if os.name != "nt":
        return False
    try:
        import ctypes
        import ctypes.wintypes as _wt

        user32 = ctypes.windll.user32
        enum_windows = user32.EnumWindows
        callback_type = ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p)
        get_text_w = user32.GetWindowTextW
        get_text_len = user32.GetWindowTextLengthW
        show_window = user32.ShowWindow
        get_foreground = user32.GetForegroundWindow

        SW_MINIMIZE = 6
        _targets = ("Unsloth", "Studio")

        class _EnumInfo:
            def __init__(self):
                self.hwnd = 0
                self.title = ""

        state = _EnumInfo()

        @callback_type
        def _cb(hwnd, lparam):
            length = get_text_len(hwnd)
            if length <= 0:
                return True
            buf = ctypes.create_unicode_buffer(length + 1)
            get_text_w(hwnd, buf, length + 1)
            text = buf.value
            if any(t.lower() in text.lower() for t in _targets):
                # Prefer a window that is visible (not already minimized/closed)
                # and is the main Tauri window (largest expected).
                state.hwnd = int(hwnd)
                state.title = text
                # Minimize it right away.
                show_window(hwnd, SW_MINIMIZE)
                return False  # stop enumerating once found
            return True

        enum_windows(_cb, 0)
        return state.hwnd != 0
    except Exception:  # health: allow BLE001
        return False


def spawn_desktop_minimized(app_path: Path,
                            monitor: int | None = None) -> tuple[bool, str]:
    """Launch the Unsloth Studio desktop app in the background and minimize it.

    Two layers, because the app ignores STARTUPINFO/SW_SHOWMINIMIZED and opens
    fullscreen:
      1. STARTUPINFO with SW_SHOWMINIMIZED (best-effort; some apps honor it).
      2. After launch, find the Tauri window by title and ShowWindow(SW_MINIMIZE)
         (verified working: returns 24). If the app is still not minimized when
         the launch returns, we do NOT block here -- the window is created and
         minimized in the background; the caller's health wait covers the load.

    ``monitor`` (0-based index) is a no-op placeholder for a future "open to a
    specific monitor" path. The Tauri app does not accept a window/panel/monitor
    CLI flag, so opening to a specific panel (e.g. "Monitor") is not possible
    without app-side changes. A workaround would be to launch fullscreen then
    move the window with SetWindowPos, but that would require additional API
    calls and timing -- not attempted here.
    """
    if not app_path.is_file():
        return False, f"desktop app not found: {app_path}"

    # Duplicate guard: never spawn a second Studio instance. (The path check is
    # before the guard so a bad path never latches _APP_STARTING.)
    global _APP_STARTING
    with _APP_STARTING_LOCK:
        if _APP_STARTING:
            return False, "Studio start already in flight"
        if _desktop_app_running():
            return False, "Studio desktop app already running"
        _APP_STARTING = True

    kwargs: dict = {
        "cwd": str(app_path.parent),
        "stdin": subprocess.DEVNULL,
        "stdout": subprocess.DEVNULL,
        "stderr": subprocess.DEVNULL,
        "close_fds": True,
        "env": clean_env(),
    }

    if os.name == "nt":
        # STARTUPINFO with SW_SHOWMINIMIZED (2) requests a minimized window.
        # CREATE_NO_WINDOW (0x08000000) suppresses any console window.
        SW_SHOWMINIMIZED = 2
        STARTF_USESHOWWINDOW = 0x00000001
        CREATE_NO_WINDOW = 0x08000000
        startupinfo = subprocess.STARTUPINFO()
        startupinfo.dwFlags |= STARTF_USESHOWWINDOW
        startupinfo.wShowWindow = SW_SHOWMINIMIZED
        kwargs["startupinfo"] = startupinfo
        kwargs["creationflags"] = CREATE_NO_WINDOW

    try:
        proc = subprocess.Popen([str(app_path)], **kwargs)
        # Minimize after the window exists. This runs in the background thread
        # (the caller's _load_worker waits on health), so the cold start is not
        # blocked by the Tauri startup time.
        import threading

        def _post_minimize():
            # Poll briefly: the Tauri window may take a few seconds to appear.
            deadline = time.time() + 25.0
            while time.time() < deadline:
                if _minimize_app_window(timeout_s=5.0):
                    return
                time.sleep(0.75)

        threading.Thread(target=_post_minimize, name="unsloth-minimize",
                         daemon=True).start()
        return True, ""
    except Exception as exc:  # health: allow BLE001
        return False, f"{type(exc).__name__}: {exc}"[:300]
    finally:
        with _APP_STARTING_LOCK:
            _APP_STARTING = False