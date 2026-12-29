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
from pathlib import Path

#: Studio's own default API port; only used when the base URL names none.
DEFAULT_PORT = 8888


def launcher_argv(home: Path, port: int) -> list[str] | None:
    """The interpreter invocation that runs ``unsloth studio --api-only``.

    Mirrors the generated ``unsloth.cmd`` launcher: run the managed interpreter and call
    the CLI entry point directly. Avoids ``unsloth.exe`` (unsigned; Windows Application
    Control denies it on managed machines) and avoids ``Start-Process`` (a shell hop that
    can flash a console window).

    ``--api-only`` is what makes this headless: no Tauri window, no GUI, just the API the
    plugin drives. That is the whole point of the chip's Load action.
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
    return [str(py), "-X", "utf8", "-c", bootstrap, "studio", "--api-only",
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


def spawn_desktop_minimized(app_path: Path) -> tuple[bool, str]:
    """Launch the Unsloth Studio desktop app minimized (no focus steal).

    Uses STARTUPINFO with SW_SHOWMINIMIZED to request a minimized window. The app may
    still show normally if it ignores the request, but minimized windows do not steal focus.
    Console window is suppressed with CREATE_NO_WINDOW.
    """
    if not app_path.is_file():
        return False, f"desktop app not found: {app_path}"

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
        # STARTF_USESHOWWINDOW (0x00000001) tells Windows to honor wShowWindow.
        SW_SHOWMINIMIZED = 2
        STARTF_USESHOWWINDOW = 0x00000001
        CREATE_NO_WINDOW = 0x08000000
        startupinfo = subprocess.STARTUPINFO()
        startupinfo.dwFlags |= STARTF_USESHOWWINDOW
        startupinfo.wShowWindow = SW_SHOWMINIMIZED
        kwargs["startupinfo"] = startupinfo
        kwargs["creationflags"] = CREATE_NO_WINDOW

    try:
        subprocess.Popen([str(app_path)], **kwargs)
        return True, ""
    except Exception as exc:  # health: allow BLE001
        return False, f"{type(exc).__name__}: {exc}"[:300]
