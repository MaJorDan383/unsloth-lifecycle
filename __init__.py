"""Keep Unsloth Studio usable from Hermes even when the Studio desktop app is closed.

Two independent problems, two independent fixes:

1. **Models vanish from the picker.** A ``providers.<slug>`` row only live-probes its
   ``/v1/models`` when ``discover_models`` is on AND the row is the current provider (or
   the caller asked for a full refresh), and the probe budget is 1.5-5s. Unsloth's
   catalog takes ~43s cold and ~5s warm, so the probe times out and the picker falls back
   to whatever ``models:`` happens to declare. Fix: keep that declaration in sync with
   the server's real catalog, so the picker is correct whether the server is up, down,
   cold or warm. ``pre_api_request`` is the sync trigger (it fires on every real call to
   Unsloth), plus a one-shot at plugin load.

2. **The API is not running.** Unsloth Studio's server is owned by its Tauri desktop app;
   closing the app shuts the server down, and Hermes then fails with a connection error.
   Fix: when a turn is about to talk to Unsloth and the port is dead, start the server
   headless (``studio --api-only``) and wait for ``/api/health`` before letting the call
   go out.

Design constraints worth keeping:

* ``pre_api_request`` runs bounded by ``plugins.hook_callback_timeout`` (default 30s) and
  is *abandoned*, not blocked, when it overruns. So the start path must be fast and must
  never be the only thing keeping the server alive: the spawn is detached (its own
  process group, no window) and the wait is bounded well under the hook budget.
* The server must never be started with a visible console window. Windows ``CREATE_NO_WINDOW``
  plus a detached group; no ``Start-Process`` shell hop (that reintroduces a window and a
  shell to quote through).
* Model sync writes through ``save_config`` (never a hand-rolled YAML dump) and only when
  the id set actually changed, so it cannot churn config.yaml on every turn.
* Everything is best-effort: a plugin that breaks a turn to keep a picker tidy is worse
  than a stale picker. Every entry point swallows its own exceptions.
"""

from __future__ import annotations

import json
import logging
import os
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

logger = logging.getLogger(__name__)

MODULE_VERSION = 30

# ── defaults (all overridable through plugins.entries.unsloth-lifecycle.settings) ──
DEFAULT_PROVIDER = "unsloth"
DEFAULT_BASE_URL = "http://127.0.0.1:8888"
DEFAULT_KEY_ENV = "HERMES_CUSTOM_UNSLOTH_API_KEY"

# How long to wait for /api/health after spawning. Budget note: pre_api_request is
# abandoned at plugins.hook_callback_timeout (30s by default), so spawn + health must fit
# comfortably; measured cold start here is ~10-13s.
HEALTH_DEADLINE_S = 14.0
# The catalog sync runs on a BACKGROUND thread, off the turn path, so it can afford to
# wait for a cold server. An 8s turn-sized budget made the first sync after every cold
# start time out (cold ``/v1/models`` measured 43s) and left the picker stale.
SYNC_CATALOG_TIMEOUT_S = 60.0
# Studio's own unload route documents a 160s teardown for a 600 GB GGUF, so a
# 90s cap would report failure while the unload was still progressing.
UNLOAD_TIMEOUT_S = 200.0
PROBE_TIMEOUT_S = 2.5

# After a failed start, do not try again for this long (a broken install must not spawn
# a process on every single turn).
START_BACKOFF_S = 120.0

_STATE_LOCK = threading.Lock()
_RUNTIME_LOCK = threading.Lock()
_LAST_FAILED_START = 0.0
_START_IN_FLIGHT = False
_SYNC_IN_FLIGHT = False
_LOAD_SYNC_DONE = threading.Event()
_UNLOAD_IN_FLIGHT = False
# Last autostart outcome, so a failed turn can be explained instead of looking
# like a silently dead endpoint. Written on the spawn path only.
_LAST_START_ERROR = ""
_LAST_START_AT = 0.0
# turn_id -> True once an Unsloth request was seen for that turn. A fallback chain can
# issue several pre_api_request calls per turn with different providers; without this the
# first non-Unsloth fallback would unload a model the same turn is about to use.
_TURN_SAW_UNSLOTH: dict[str, bool] = {}
# dict, not set: trimming must evict OLDEST first. A set iterates arbitrarily, so
# `next(iter(...))` could drop the turn just added and let it unload twice.
_UNLOADED_TURNS: dict[str, bool] = {}
# session_id -> True while that session has Unsloth in use. The automatic unload fires only
# when THIS session then sends a turn on another provider; another chat/session switching
# its provider must not evict the model the Unsloth session is still using.
_SESSIONS_USING_UNSLOTH: dict[str, bool] = {}
_MAX_TURN_TRACK = 128
# One prompt-driven load at a time. The hook itself must return immediately (it is
# abandoned at plugins.hook_callback_timeout), so the load runs on a daemon thread and
# this flag keeps a burst of requests from starting a second load of the same model.
_PROMPT_LOAD_IN_FLIGHT = False

# Toolhelp process walk constants. A module-level struct (not a per-call one) so the
# lookup stays allocation-free; defined only on Windows, where it is used.
_LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1", "::1", "0.0.0.0"})
_TH32CS_SNAPPROCESS = 0x00000002
_DESKTOP_APP_EXE = "unsloth-studio.exe"
if os.name == "nt":  # pragma: no cover - platform specific
    import ctypes as _ct
    from ctypes import wintypes as _wt

    class _PROCESSENTRY32W(_ct.Structure):
        _fields_ = [
            ("dwSize", _wt.DWORD),
            ("cntUsage", _wt.DWORD),
            ("th32ProcessID", _wt.DWORD),
            ("th32DefaultHeapID", _ct.POINTER(_ct.c_ulong)),
            ("th32ModuleID", _wt.DWORD),
            ("cntThreads", _wt.DWORD),
            ("th32ParentProcessID", _wt.DWORD),
            ("pcPriClassBase", _ct.c_long),
            ("dwFlags", _wt.DWORD),
            ("szExeFile", _wt.WCHAR * 260),
        ]
else:
    _PROCESSENTRY32W = None  # type: ignore[assignment]

# Negative cache for "port is bound but nothing healthy answers". Without it a foreign
# process squatting on the port makes EVERY turn pay HEALTH_DEADLINE_S, because nothing
# remembers that the last wait already failed.
_BOUND_UNHEALTHY_UNTIL = 0.0
BOUND_UNHEALTHY_BACKOFF_S = 60.0

# Memoized reads. Each of these is otherwise re-derived on every API request, and the
# config parse alone measured ~2ms plus a second full read from _studio_home().
_SETTINGS_CACHE: tuple[object, dict] | None = None
_API_KEY_CACHE: dict[str, tuple[object, str]] = {}
_STUDIO_HOME_CACHE: tuple[float, Path | None] | None = None
STUDIO_HOME_TTL_S = 60.0


# ─────────────────────────── settings ───────────────────────────


# ── handoff files ──────────────────────────────────────────────────────────
# Hermes' config lock is a process-local RLock, so the agent and the dashboard writing
# config.yaml concurrently could each lose the other's change. The halves therefore own
# ONE file each and never write the other's:
#   _runtime.json          agent -> dashboard   (diagnostics for the chip)
#   _settings_override.json dashboard -> agent  (the chip's toggle)
_PLUGIN_DIR = Path(__file__).resolve().parent
_RUNTIME_NAME = "_runtime.json"
_OVERRIDE_NAME = "_settings_override.json"


def _atomic_write_json(path: Path, data: dict) -> None:
    """Write JSON so a reader never sees a partial file (temp + os.replace).

    The temp name includes the process and thread so two writers cannot overwrite each
    other's staging file between write and replace.
    """
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        tmp.replace(path)
    except Exception:  # health: allow BLE001
        logger.debug("unsloth-lifecycle: could not write %s", path.name, exc_info=True)
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass


def _file_sig(path: Path):
    try:
        st = path.stat()
        return (st.st_mtime_ns, st.st_size)
    except OSError:
        return None


def _read_override() -> dict:
    """The chip's persisted toggles, or {} when absent/unreadable."""
    try:
        raw = (_PLUGIN_DIR / _OVERRIDE_NAME).read_text(encoding="utf-8", errors="replace")
        data = json.loads(raw)
        return data if isinstance(data, dict) else {}
    except Exception:  # health: allow BLE001
        return {}


def _publish_runtime(**fields) -> None:
    """Merge diagnostics into _runtime.json for the chip. Never raises."""
    with _RUNTIME_LOCK:
        try:
            path = _PLUGIN_DIR / _RUNTIME_NAME
            current: dict = {}
            try:
                existing = json.loads(path.read_text(encoding="utf-8", errors="replace"))
                if isinstance(existing, dict):
                    current = existing
            except Exception:  # health: allow BLE001
                current = {}
            current.update(fields)
            current["updated_at"] = time.time()
            _atomic_write_json(path, current)
        except Exception:  # health: allow BLE001
            logger.debug("unsloth-lifecycle: runtime publish failed", exc_info=True)


def _config_sig():
    """Cheap change signature for config.yaml, so a memo can be invalidated on edit."""
    try:
        from hermes_cli.config import get_config_path

        st = Path(get_config_path()).stat()
        return (st.st_mtime_ns, st.st_size)
    except Exception:  # health: allow BLE001
        return None


def _settings() -> dict:
    """Plugin settings via the canonical read, with safe defaults.

    ``plugins.entries.<id>.settings`` is the documented home for plugin tunables, so no
    new config key is invented here.

    Memoized on config.yaml's ``(mtime, size)``: this runs before every API request and
    was a full YAML parse each time (~2 ms, plus a second parse via ``_studio_home``).
    Returns a copy so no caller can mutate the cache.
    """
    global _SETTINGS_CACHE
    cfg_sig = _config_sig()
    ov_sig = _file_sig(_PLUGIN_DIR / _OVERRIDE_NAME)
    sig = (cfg_sig, ov_sig)
    if _SETTINGS_CACHE is not None and _SETTINGS_CACHE[0] == sig:
        return dict(_SETTINGS_CACHE[1])
    out = _read_settings()
    # The chip's toggles live in the override file, so the dashboard never has to write
    # config.yaml while this process might also be writing it.
    override = _read_override()
    if "unload_on_switch" in override:
        out["unload_on_switch"] = _as_bool(override["unload_on_switch"],
                                           default=out["unload_on_switch"])
    if "autostart" in override:
        out["autostart"] = _as_bool(override["autostart"], default=out["autostart"])
    _SETTINGS_CACHE = (sig, out)
    return dict(out)


def _read_settings() -> dict:
    """Parse the config and derive the effective settings (uncached)."""
    out = {
        "provider": DEFAULT_PROVIDER,
        "base_url": DEFAULT_BASE_URL,
        "key_env": DEFAULT_KEY_ENV,
        "autostart": True,
        "sync_models": True,
        "unload_on_switch": True,
        "studio_home": "",
    }
    try:
        from hermes_cli.config import load_config_readonly

        cfg = load_config_readonly() or {}
        entry = ((cfg.get("plugins") or {}).get("entries") or {}).get("unsloth-lifecycle") or {}
        user = entry.get("settings") if isinstance(entry, dict) else None
        explicit_endpoint = False
        explicit_key = False
        if isinstance(user, dict):
            for key in out:
                if key in user and user[key] is not None:
                    out[key] = user[key]
            explicit_endpoint = bool(str(user.get("base_url") or "").strip())
            explicit_key = bool(str(user.get("key_env") or "").strip())
            # Keep string tunables trimmed; blank strings mean "unset", never a URL/key name.
            for key in ("provider", "base_url", "key_env", "studio_home"):
                out[key] = str(out[key] or "").strip()
        if not out["provider"]:
            out["provider"] = DEFAULT_PROVIDER
        if not out["base_url"]:
            out["base_url"] = DEFAULT_BASE_URL
        if not out["key_env"]:
            out["key_env"] = DEFAULT_KEY_ENV
        # A config edited by hand (or by `hermes config set`) can carry booleans as the
        # strings "true"/"false"/"no"/"0" — exactly the shapes core's own `_discover_flag`
        # tolerates. Coerce here: the call sites test `is not False`, so the string
        # "false" would otherwise be truthy and quietly keep autostart on.
        for flag in ("autostart", "sync_models", "unload_on_switch"):
            out[flag] = _as_bool(out[flag], default=True)
        # The provider block supplies the endpoint when the plugin setting did not name
        # one: a user who repointed providers.unsloth should not have to repoint the
        # plugin too. An explicit plugin base_url/key_env stays authoritative.
        prov = (cfg.get("providers") or {}).get(out["provider"]) or {}
        if isinstance(prov, dict):
            if not explicit_endpoint:
                out["base_url"] = str(prov.get("base_url") or out["base_url"]).strip()
            if not explicit_key:
                out["key_env"] = str(prov.get("key_env") or out["key_env"]).strip()
    except Exception:  # health: allow BLE001 -- settings must never break a hook
        logger.debug("unsloth-lifecycle: settings read failed; using defaults", exc_info=True)
    return out


def _as_bool(value: object, *, default: bool) -> bool:
    """Tolerant boolean coercion matching Hermes's own string handling."""
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        text = value.strip().lower()
        if text in {"false", "no", "0", "off", "disabled"}:
            return False
        if text in {"true", "yes", "1", "on", "enabled"}:
            return True
    return default


def _env_value(text: str, key_env: str) -> str:
    """Value of *key_env* in a .env body, accepting an optional ``export`` prefix."""
    for raw in text.splitlines():
        line = raw.strip()
        if line.startswith("export "):
            line = line[7:].lstrip()
        name, sep, value = line.partition("=")
        if sep and name.strip() == key_env:
            return value.strip().strip('"').strip("'")
    return ""


def _api_key(key_env: str) -> str:
    """Resolve the bearer token the server expects (env first, then .env file).

    Memoized on the ``.env`` ``(mtime, size)``; otherwise this re-reads a ~29 KB file on
    every API request. A change to ``.env`` invalidates the entry.
    """
    val = (os.environ.get(key_env) or "").strip()
    if val:
        return val
    try:
        from hermes_constants import get_hermes_home

        env_path = Path(get_hermes_home()) / ".env"
        try:
            st = env_path.stat()
            sig: object = (st.st_mtime_ns, st.st_size)
        except OSError:
            return ""
        cached = _API_KEY_CACHE.get(key_env)
        if cached is not None and cached[0] == sig:
            return cached[1]
        found = ""
        if env_path.is_file():
            found = _env_value(
                env_path.read_text(encoding="utf-8", errors="replace"), key_env)
        _API_KEY_CACHE[key_env] = (sig, found)
        return found
    except Exception:  # health: allow BLE001
        logger.debug("unsloth-lifecycle: .env key read failed", exc_info=True)
    return ""


# ─────────────────────────── http helpers ───────────────────────────


def _get(url: str, key: str, timeout: float) -> tuple[int, bytes]:
    req = urllib.request.Request(url, headers={"Accept": "application/json"})
    if key:
        req.add_header("Authorization", f"Bearer {key}")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, resp.read()
    except urllib.error.HTTPError as exc:
        # HTTPError is itself a response object holding a socket; leaving it to the GC
        # is a slow descriptor leak on a helper this hot. Close it explicitly.
        try:
            exc.close()
        except Exception:  # health: allow BLE001
            pass
        return exc.code, b""
    except Exception:  # health: allow BLE001 -- refused/timeout are both "not up"
        return 0, b""


def _health_ok(base_url: str, key: str, timeout: float) -> bool:
    """``/api/health`` is the Studio API's own liveness route; it needs no auth."""
    status, _ = _get(f"{_api_root(base_url)}/api/health", key, timeout)
    return status == 200


def _live_model_ids(base_url: str, key: str, timeout: float) -> list[str] | None:
    """The served catalog, or ``None`` when the server did not answer.

    ``/v1/models`` is slow on a cold server (~43s measured here the first time it is
    asked, ~5s once warm, <1s after that), so callers must pass a generous timeout and
    then cache the result rather than re-reading per turn.
    """
    status, body = _get(f"{_api_root(base_url)}/v1/models", key, timeout)
    if status != 200 or not body:
        return None
    try:
        data = json.loads(body.decode("utf-8", errors="replace"))
        ids = [
            m["id"].strip()
            for m in data.get("data") or []
            if isinstance(m, dict) and isinstance(m.get("id"), str) and m["id"].strip()
        ]
        return ids or None
    except Exception:  # health: allow BLE001
        logger.debug("unsloth-lifecycle: catalog parse failed", exc_info=True)
        return None


# ─────────────────────────── server start ───────────────────────────


def _studio_home() -> Path | None:
    """Locate the Unsloth Studio install (``$STUDIO_HOME`` or ``~/.unsloth/studio``).

    Also honours the plugin's ``studio_home`` setting, for a non-default install path.
    Result is cached briefly: it is only consulted on the slow start path, but each call
    otherwise costs a full settings parse plus four ``is_dir()`` stats.
    """
    global _STUDIO_HOME_CACHE
    now = time.monotonic()
    if _STUDIO_HOME_CACHE is not None and (now - _STUDIO_HOME_CACHE[0]) < STUDIO_HOME_TTL_S:
        return _STUDIO_HOME_CACHE[1]

    settings_home = ""
    try:
        settings_home = str(_settings().get("studio_home") or "").strip()
    except Exception:  # health: allow BLE001
        settings_home = ""
    found: Path | None = None
    for cand in (
        settings_home,
        os.environ.get("UNSLOTH_STUDIO_HOME"),
        os.environ.get("STUDIO_HOME"),
        str(Path.home() / ".unsloth" / "studio"),
    ):
        if cand and (Path(cand) / "unsloth_studio").is_dir():
            found = Path(cand)
            break
    _STUDIO_HOME_CACHE = (now, found)
    return found


_LAUNCHER = None
_CATALOG = None


def _load_launcher():
    """Import the shared headless launcher by path.

    ``__init__`` is loaded under more than one name (``hermes_plugins.unsloth_lifecycle`` in
    the gateway, and by file path in the test harness), so a relative import is not
    dependable. The module is stdlib-only by design, which is what lets the dashboard half
    import the same code from a different process.
    """
    global _LAUNCHER
    if _LAUNCHER is None:
        import importlib.util

        path = Path(__file__).resolve().parent / "unsloth_launch.py"
        spec = importlib.util.spec_from_file_location("unsloth_lifecycle_launch", path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
        _LAUNCHER = mod
    return _LAUNCHER


def _dashboard_api_module():
    """Return the mounted dashboard API module, without importing a second copy.

    Hermes loads plugin dashboard APIs with ``import_user_code`` under a generated module
    name, not as ``dashboard.plugin_api``. Looking up by canonical source path preserves
    the mounted module's watcher and state; loading by a conventional import would either
    fail or create a disconnected second instance.
    """
    target = (Path(__file__).resolve().parent / "dashboard" / "plugin_api.py").resolve()
    for module in tuple(sys.modules.values()):
        try:
            if Path(getattr(module, "__file__", "")).resolve() == target:
                return module
        except (OSError, RuntimeError, TypeError, ValueError):
            continue
    return None


def _catalog():
    """The shared chat/non-chat filter (``unsloth_catalog.py``), imported by path.

    The dashboard half imports the same file, so the provider list Hermes offers and the
    chip's Load menu cannot disagree about what is a chat model.
    """
    global _CATALOG
    if _CATALOG is None:
        import importlib.util

        path = Path(__file__).resolve().parent / "unsloth_catalog.py"
        spec = importlib.util.spec_from_file_location("unsloth_lifecycle_catalog", path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
        _CATALOG = mod
    return _CATALOG


def _launcher_argv(home: Path, port: int) -> list[str] | None:
    """Interpreter invocation for ``unsloth studio --api-only`` -- see ``unsloth_launch``."""
    return _load_launcher().launcher_argv(home, port)


def _port_of(base_url: str) -> int:
    return _host_port(base_url)[1]


def _api_root(base_url: str) -> str:
    """``base_url`` minus its OpenAI path suffix: the root the control routes live under.

    A provider row's ``base_url`` is the *inference* endpoint (``http://host:8888/v1``), but
    ``/api/health`` and ``/api/shutdown`` hang off the root. Concatenating naively yields
    ``http://host:8888/v1/api/health``, which 404s and reads as "server down" forever.
    """
    return _host_port(base_url, want_root=True)[2]


def _host_port(base_url: str, *, want_root: bool = False):
    """``(host, port)`` for a base URL — plus the root URL when *want_root*.

    One parser for every caller, so the port used for the spawn, the port probed for
    openness and the root used for ``/api/health`` can never disagree.

    The root **preserves any path prefix** (``/proxy/v1`` -> ``/proxy``) and the scheme's
    default port rather than inventing one: a reverse-proxied endpoint like
    ``https://gw.example.com/studio/v1`` must resolve to ``https://gw.example.com/studio``,
    not ``https://gw.example.com:8888``. ``8888`` is applied only where a port is genuinely
    needed and none was given.
    """
    from urllib.parse import urlparse

    raw = (base_url or "").strip()
    if raw and "//" not in raw:
        raw = f"http://{raw}"
    url = raw.rstrip("/")
    for suffix in ("/v1/chat/completions", "/v1", "/api"):
        if url.lower().endswith(suffix):
            url = url[: -len(suffix)]
            break
    try:
        parsed = urlparse(url)
        scheme = (parsed.scheme or "http").lower()
        host = parsed.hostname or "127.0.0.1"
        explicit = parsed.port
        path = (parsed.path or "").rstrip("/")
    except Exception:  # health: allow BLE001
        return ("127.0.0.1", 8888, "http://127.0.0.1:8888") if want_root else ("127.0.0.1", 8888)

    if not want_root:
        # The spawn and the socket probe both need a concrete port. Mirror ``_api_root``:
        # an https URL with no explicit port talks to 443, not the local 8888 default.
        return host, explicit or (443 if scheme == "https" else 8888)

    default_port = {"http": 80, "https": 443}.get(scheme, 8888)
    port = explicit or default_port
    host_for_url = f"[{host}]" if ":" in host else host     # IPv6 literal
    netloc = f"{host_for_url}:{explicit}" if explicit else host_for_url
    return host, port, f"{scheme}://{netloc}{path}"


def _clean_env() -> dict:
    """Spawn environment minus Python path leaks -- see ``unsloth_launch.clean_env``."""
    return _load_launcher().clean_env()


def _hidden_popen_kwargs() -> dict:
    """Console-suppression flags -- see ``unsloth_launch.hidden_popen_kwargs``."""
    return _load_launcher().hidden_popen_kwargs()


def _desktop_app_pid() -> int:
    """PID of ``unsloth-studio.exe``, or 0 when the app is not running.

    A direct Toolhelp snapshot, not a ``tasklist`` subprocess: shelling out measured
    **481 ms** on this host (it enumerates every process), which is far too much for
    something consulted on a turn. The snapshot walk is a few milliseconds and spawns
    nothing, so it opens no console and needs no window flags.

    While the app runs it owns the Studio backend, and that is the signal used to avoid
    unloading a model the app is using.
    """
    if os.name != "nt":
        # No Toolhelp off Windows, but the guard must not silently vanish: the plugin
        # declares macOS/Linux support, and unloading a model the Studio app owns would
        # interrupt it there too. One `ps` pass, and only off the turn path.
        try:
            out = subprocess.run(["ps", "-A", "-o", "pid=,comm="],
                                 capture_output=True, text=True, timeout=10).stdout
            for line in out.splitlines():
                parts = line.split(None, 1)
                if len(parts) != 2 or not parts[0].isdigit():
                    continue
                name = parts[1].strip().rsplit("/", 1)[-1].lower()
                if name in (_DESKTOP_APP_EXE, "unsloth-studio"):
                    return int(parts[0])
        except Exception:  # health: allow BLE001
            logger.debug("unsloth-lifecycle: POSIX app probe failed", exc_info=True)
        return 0
    try:
        import ctypes
        from ctypes import wintypes

        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
        k32.CreateToolhelp32Snapshot.argtypes = [wintypes.DWORD, wintypes.DWORD]
        k32.Process32FirstW.argtypes = [wintypes.HANDLE, ctypes.POINTER(_PROCESSENTRY32W)]
        k32.Process32NextW.argtypes = [wintypes.HANDLE, ctypes.POINTER(_PROCESSENTRY32W)]
        k32.CloseHandle.argtypes = [wintypes.HANDLE]

        snap = k32.CreateToolhelp32Snapshot(_TH32CS_SNAPPROCESS, 0)
        if snap == wintypes.HANDLE(-1).value or not snap:
            return 0
        try:
            entry = _PROCESSENTRY32W()
            entry.dwSize = ctypes.sizeof(_PROCESSENTRY32W)
            found = 0
            ok = k32.Process32FirstW(snap, ctypes.byref(entry))
            while ok:
                if entry.szExeFile.lower() == _DESKTOP_APP_EXE:
                    found = int(entry.th32ProcessID)
                    break
                ok = k32.Process32NextW(snap, ctypes.byref(entry))
            return found
        finally:
            k32.CloseHandle(snap)
    except Exception:  # health: allow BLE001
        logger.debug("unsloth-lifecycle: desktop app probe failed", exc_info=True)
    return 0


def _desktop_owner_env(home: Path) -> dict:
    """Env that makes the spawned server indistinguishable from the desktop app's own.

    Unsloth's Tauri app spawns its backend with ``UNSLOTH_STUDIO_DESKTOP_OWNER_TOKEN`` and
    ``..._KIND=tauri``. That flag is what enables two behaviours a plain headless backend
    does **not** get:

    * ``apply_stdio_mcp_loopback_default()`` — stdio MCP servers allowed on loopback;
    * frontend serving for a live Remote-access tunnel (``_frontend_serving_mode``).

    So a server spawned without it, which the app then adopts, silently lacks both. Since
    the whole point is not to interfere with normal Unsloth use, we pass the app's own
    secret and PID whenever the app is running: the backend then behaves exactly like one
    the app started itself, including the parent watchdog (it shuts down with the app,
    which is the correct lifetime when the app is the owner).

    With the app closed we deliberately pass nothing: a headless backend must survive
    Hermes exiting.
    """
    pid = _desktop_app_pid()
    if not pid:
        return {}
    try:
        secret_file = home / "auth" / ".desktop_secret"
        token = secret_file.read_text(encoding="utf-8", errors="replace").strip()
    except Exception:  # health: allow BLE001
        logger.debug("unsloth-lifecycle: no desktop secret; spawning without desktop parity",
                     exc_info=True)
        return {}
    if not token:
        return {}
    logger.info("unsloth-lifecycle: desktop app is running (pid %s); spawning with desktop parity",
                pid)
    return {
        "UNSLOTH_STUDIO_DESKTOP_OWNER_TOKEN": token,
        "UNSLOTH_STUDIO_DESKTOP_OWNER_KIND": "tauri",
        "UNSLOTH_STUDIO_DESKTOP_OWNER_PID": str(pid),
    }


def _spawn_server(home: Path, base_url: str) -> bool:
    """Start the Unsloth Studio desktop app (minimized) or API headless as fallback.

    The plugin must not own the server's lifetime, so exiting Hermes leaves it running —
    which on Windows needs no special flag, since a child outlives its parent by default.

    Preference: launch the desktop app (unsloth-studio.exe) minimized so the user can see
    it in the taskbar and the app can see the loaded model. Fallback: headless --api-only
    if the desktop app is not installed.
    """
    global _LAST_START_ERROR, _LAST_START_AT

    # Try to launch the desktop app minimized first (Windows only).
    launcher = _load_launcher()
    desktop_app = launcher.find_desktop_app()
    if desktop_app:
        try:
            ok, err = launcher.spawn_desktop_minimized(desktop_app)
            if ok:
                logger.info("unsloth-lifecycle: started Unsloth Studio desktop app (minimized) "
                            "for %s", base_url)
                _publish_runtime(last_spawn_at=time.time(), server_up=True, last_start_error="")
                return True
            else:
                logger.warning("unsloth-lifecycle: desktop app launch failed: %s; "
                               "falling back to headless", err)
        except Exception as exc:  # health: allow BLE001
            logger.warning("unsloth-lifecycle: desktop app launch exception: %s; "
                           "falling back to headless", exc)

    # Fallback: headless --api-only.
    argv = _launcher_argv(home, _port_of(base_url))
    if not argv:
        _LAST_START_ERROR = f"no managed Unsloth Studio install found under {home}"[:300]
        _LAST_START_AT = time.monotonic()
        _publish_runtime(server_up=False, last_start_error=_LAST_START_ERROR,
                         last_start_at=time.time())
        logger.warning("unsloth-lifecycle: no managed interpreter under %s", home)
        return False

    popen_kwargs: dict = {
        "cwd": str(home),
        "stdin": subprocess.DEVNULL,
        "stdout": subprocess.DEVNULL,
        "stderr": subprocess.DEVNULL,
        "close_fds": True,
        "env": {**_clean_env(), **_desktop_owner_env(home)},
        **_hidden_popen_kwargs(),
    }

    try:
        subprocess.Popen(argv, **popen_kwargs)
        logger.info("unsloth-lifecycle: started Unsloth Studio API (headless) on %s", base_url)
        _publish_runtime(last_spawn_at=time.time(), server_up=True, last_start_error="")
        return True
    except Exception as exc:  # health: allow BLE001
        _LAST_START_ERROR = f"{type(exc).__name__}: {exc}"[:300]
        _LAST_START_AT = time.monotonic()
        _publish_runtime(server_up=False, last_start_error=_LAST_START_ERROR,
                         last_start_at=time.time())
        logger.warning("unsloth-lifecycle: failed to start Unsloth Studio", exc_info=True)
        return False


def _port_open(host: str, port: int, timeout: float = 0.35) -> bool:
    """Is anything listening, healthy or not -- see ``unsloth_launch.port_open``."""
    return _load_launcher().port_open(host, port, timeout)


def _ensure_running(base_url: str, key: str) -> bool:
    """Make sure the server answers, starting it once if nothing is listening.

    Cheap when already healthy (a single ``/api/health`` that costs milliseconds) — that
    is the common case, so the expensive path is only entered when something is wrong.
    """
    global _LAST_FAILED_START, _START_IN_FLIGHT, _BOUND_UNHEALTHY_UNTIL
    global _LAST_START_ERROR, _LAST_START_AT

    if _health_ok(base_url, key, PROBE_TIMEOUT_S):
        # Clear the negative cache and any stale start error: the endpoint is healthy now,
        # so a future outage should get a full wait and diagnostics should not blame an
        # earlier attempt that eventually succeeded.
        _BOUND_UNHEALTHY_UNTIL = 0.0
        _LAST_START_ERROR = ""
        with _STATE_LOCK:
            _LAST_FAILED_START = 0.0
        return True

    host, port = _host_port(base_url)

    # Something holds the port but is not healthy yet: wait for it to finish booting
    # instead of spawning a duplicate that would bind a fallback port (see _port_open).
    # A recent failed wait is remembered, so a foreign process squatting on the port does
    # not cost HEALTH_DEADLINE_S on every single turn.
    if _port_open(host, port):
        now = time.monotonic()
        if now < _BOUND_UNHEALTHY_UNTIL:
            logger.debug("unsloth-lifecycle: %s:%s was recently unhealthy; not waiting again",
                         host, port)
            return False
        deadline = now + HEALTH_DEADLINE_S
        while time.monotonic() < deadline:
            if _health_ok(base_url, key, PROBE_TIMEOUT_S):
                _BOUND_UNHEALTHY_UNTIL = 0.0
                _LAST_START_ERROR = ""
                logger.info("unsloth-lifecycle: Unsloth Studio finished starting on %s", base_url)
                return True
            time.sleep(0.5)
        _BOUND_UNHEALTHY_UNTIL = time.monotonic() + BOUND_UNHEALTHY_BACKOFF_S
        logger.warning("unsloth-lifecycle: %s:%s is bound but never became healthy; not spawning "
                       "a duplicate", host, port)
        return False

    # Only needed to spawn, so it is resolved after the cheap paths above.
    home = _studio_home()
    if home is None:
        logger.debug("unsloth-lifecycle: no Studio install found; cannot auto-start")
        return False

    with _STATE_LOCK:
        # Another thread is already starting it: wait for that instead of double-spawning.
        if _START_IN_FLIGHT:
            starting = False
        # Backoff gates FAILED starts only. Gating every start meant a server that came up
        # fine and was then killed externally (the Studio desktop app sends /api/shutdown)
        # could not be restarted for the full window — the next turn just failed.
        elif _LAST_FAILED_START and (time.monotonic() - _LAST_FAILED_START) < START_BACKOFF_S:
            logger.debug("unsloth-lifecycle: previous start failed recently; not retrying yet")
            return False
        else:
            _START_IN_FLIGHT = True
            starting = True

    if starting:
        try:
            spawned = _spawn_server(home, base_url)
        except Exception:  # health: allow BLE001
            logger.warning("unsloth-lifecycle: start failed unexpectedly", exc_info=True)
            spawned = False
        if not spawned:
            with _STATE_LOCK:
                _LAST_FAILED_START = time.monotonic()
                _START_IN_FLIGHT = False
            return False

    # Keep _START_IN_FLIGHT set through the health wait: _spawn_server only launches the
    # process and returns before it binds the port. Clearing the flag there left a window
    # where another turn saw a closed port and spawned a duplicate Studio instance.
    try:
        deadline = time.monotonic() + HEALTH_DEADLINE_S
        while True:
            # Check health before the deadline test, including once after it passes: a
            # server that becomes healthy at the last moment must not be reported failed
            # (or overwrite a successful start another waiter already saw).
            if _health_ok(base_url, key, PROBE_TIMEOUT_S):
                with _STATE_LOCK:
                    _LAST_FAILED_START = 0.0   # a success clears any earlier failure
                _LAST_START_ERROR = ""
                _publish_runtime(server_up=True, last_start_error="")
                logger.info("unsloth-lifecycle: Unsloth Studio is up on %s", base_url)
                return True
            if time.monotonic() >= deadline:
                break
            with _STATE_LOCK:
                recent_failure = bool(
                    _LAST_FAILED_START
                    and (time.monotonic() - _LAST_FAILED_START) < START_BACKOFF_S)
            if recent_failure and not starting:
                return False   # the thread that owns the spawn failed; don't wait it out
            time.sleep(0.5)

        with _STATE_LOCK:
            _LAST_FAILED_START = time.monotonic()
        _LAST_START_ERROR = f"started, but /api/health did not answer within {HEALTH_DEADLINE_S:.0f}s"
        _LAST_START_AT = time.monotonic()
        _publish_runtime(server_up=False, last_start_error=_LAST_START_ERROR,
                         last_start_at=time.time())
        logger.warning("unsloth-lifecycle: Unsloth did not answer on %s within %ss",
                       base_url, HEALTH_DEADLINE_S)
        return False
    finally:
        if starting:
            with _STATE_LOCK:
                _START_IN_FLIGHT = False


# ─────────────────────────── model sync ───────────────────────────


def _declared_ids(cfg: dict, provider: str) -> list[str]:
    """Every model id the provider block declares, in any of the three supported shapes.

    Empty/blank ids are dropped: a ``models:`` list of dicts can carry an entry without a
    usable ``id``, and returning ``""`` would let a blank id be written back into
    ``config.yaml`` as a model.
    """
    prov = (cfg.get("providers") or {}).get(provider)
    models = (prov or {}).get("models") if isinstance(prov, dict) else None
    ids: list[str] = []
    if isinstance(models, dict):
        # Non-string keys (YAML allows them) are not model ids; str() would turn a None
        # key into the literal id "None", which then gets written back as a real model.
        ids = [k for k in models if isinstance(k, str)]
    elif isinstance(models, list):
        for entry in models:
            if isinstance(entry, str):
                ids.append(entry)
            elif isinstance(entry, dict):
                # Only a string ``id`` counts: ``None``/numbers here are not model ids,
                # and str() on them invented ids like "None" and "7".
                mid = entry.get("id")
                if isinstance(mid, str):
                    ids.append(mid)
    elif isinstance(models, str) and models.strip():
        ids = models.split(",")
    return [mid.strip() for mid in ids if mid and mid.strip()]


def _sync_models(base_url: str, key: str, provider: str,
                 timeout: float = SYNC_CATALOG_TIMEOUT_S) -> int:
    """Mirror the served catalog into ``providers.<slug>.models``. Returns count written.

    Why the declaration and not discovery: a ``providers:`` row live-probes only when it
    is current (or on an explicit refresh) and the budget is a few seconds, so a slow or
    stopped server leaves the picker showing a stale subset. Keeping ``models:`` in sync
    makes the picker right in every one of those states, and Hermes still prefers a live
    read whenever it can get one.

    ``models_discovered: true`` is the canonical marker that this mapping is Hermes's own
    discovered catalog rather than a user-curated allowlist, so a later live probe is
    free to refresh it (``_discovered_catalog_stale``).
    """
    live = _live_model_ids(base_url, key, timeout)
    if not live:
        logger.debug("unsloth-lifecycle: no catalog to sync (server down or empty)")
        return 0

    try:
        from hermes_cli.config import load_config, save_config

        cfg = load_config()
        prov = (cfg.get("providers") or {}).get(provider)
        if not isinstance(prov, dict):
            logger.debug("unsloth-lifecycle: providers.%s missing; nothing to sync", provider)
            return 0

        ordered = list(dict.fromkeys(live))
        declared = _declared_ids(cfg, provider)

        existing_models = prov.get("models")
        # ``models:`` may be a dict (id -> metadata), a list, or a comma string. Reading it
        # with ``list()`` is only correct for the dict case — on a string it yields
        # individual CHARACTERS, which would then be reported as model ids. Normalise
        # through ``_declared_ids``, the one reader that understands all three shapes.
        before = declared
        # Per-model metadata the user (or Hermes) attached must survive the rewrite: only
        # the id SET is the plugin's business, never the values under each id.
        metadata = existing_models if isinstance(existing_models, dict) else {}

        # A declared id the server no longer lists is a model whose GGUF is gone, and
        # leaving it makes the picker offer an id that 404s. This used to spare the
        # provider's SELECTED default so a "pinned" model was never yanked -- but that
        # cannot tell "pinned" from "deleted", so a removed model survived forever and the
        # picker (and the chip) kept advertising it. The live catalog is the only evidence
        # of what is servable, and this runs only when that catalog is non-empty.
        selected = str(prov.get("model") or "").strip()
        stale = [mid for mid in declared if mid not in ordered]
        for mid in stale:
            if mid == selected:
                logger.warning(
                    "unsloth-lifecycle: the provider default %r is no longer served by "
                    "Unsloth (deleted?); removing it from models: and clearing "
                    "providers.%s.model", mid, provider)
            else:
                logger.info("unsloth-lifecycle: dropping %r — no longer served by Unsloth", mid)

        # Order: keep the existing order for survivors, then append new arrivals.
        survivors = [mid for mid in declared if mid in set(ordered)]
        ordered = list(dict.fromkeys(
            survivors + [mid for mid in ordered if mid not in set(declared)]
        ))
        # Hermes's picker must not offer a model that cannot answer a chat completion. Same
        # shared filter as the chip's Load menu: Studio mislabels these (embeddinggemma and
        # SenseVoice both report task=text-generation) and omits the audio ones entirely.
        # This runs BEFORE the no-op check below, or a config that only needs non-chat ids
        # removed would compare equal and never be rewritten.
        catalog = _catalog()
        kept = [mid for mid in ordered if catalog.is_chat_model(metadata.get(mid), mid)]
        hidden = [mid for mid in ordered if mid not in set(kept)]
        if hidden:
            logger.info("unsloth-lifecycle: hiding %d non-chat model(s) from providers.%s: %s",
                        len(hidden), provider, ", ".join(hidden[:6]))
            # With discovery on, Hermes enumerates Studio's /v1/models at runtime and the
            # hidden ids come straight back into the picker. The declared map is curated, so
            # discovery has to be off for the filter to mean anything.
            if prov.get("discover_models") is not False:
                prov["discover_models"] = False
                logger.info("unsloth-lifecycle: discover_models=false for providers.%s "
                            "(the declared list is the curated one)", provider)
        ordered = kept
        # The picker unions ``providers.<slug>.model`` into its model list independently of
        # ``models:``, so pruning the map alone still leaves a deleted model advertised
        # (and a stale pin alone keeps the picker out of sync). A pin that is not in the
        # chat-servable list is stale and must be cleared even when ``models:`` is already
        # in sync -- otherwise the no-op check below returns before touching it.
        pin = str(prov.get("model") or "").strip()
        pin_stale = bool(pin) and pin not in set(ordered)

        # A no-op sync must not touch config.yaml. Compare the ordered lists, not sets:
        # duplicate ids in a hand-edited ``models:`` list would otherwise compare equal to
        # the de-duplicated target and never get cleaned up.
        if (before == ordered and prov.get("models_discovered") is True
                and not pin_stale):
            return 0  # already in sync: never churn config.yaml

        prov["models"] = {
            mid: (metadata.get(mid) if isinstance(metadata.get(mid), dict) else {})
            for mid in ordered
        }
        prov["models_discovered"] = True
        if pin_stale:
            prov.pop("model", None)
            logger.warning(
                "unsloth-lifecycle: cleared stale provider default %r from "
                "providers.%s.model", pin, provider)
        cfg.setdefault("providers", {})[provider] = prov
        save_config(cfg)
        logger.info("unsloth-lifecycle: synced %d model(s) into providers.%s",
                    len(ordered), provider)
        _publish_runtime(catalog_count=len(ordered), last_sync_at=time.time())
        return len(ordered)
    except Exception:  # health: allow BLE001 -- a sync failure must never break a turn
        logger.warning("unsloth-lifecycle: model sync failed", exc_info=True)
        return 0


# ─────────────────────────── hook ───────────────────────────


def _provider_matches(provider: str | None, base_url: str | None, target: str, target_url: str) -> bool:
    """Does this request belong to the Unsloth provider?

    Match the slug, and also the endpoint — a ``model.provider: custom`` launch pointed at
    Studio should still get the server started.
    """
    if (provider or "").strip().lower() == target.lower():
        return True
    try:
        from urllib.parse import urlparse

        a = urlparse((base_url or "").strip())
        b = urlparse(target_url.strip())
        if not (a.hostname and b.hostname):
            return False
        # "localhost" and "127.0.0.1" (and "::1") are the same endpoint; a custom
        # provider pointed at Studio one way must still match the other, or autostart
        # silently does nothing for an otherwise correct config.
        host_a, host_b = a.hostname.lower(), b.hostname.lower()
        same_host = (host_a == host_b
                     or (host_a in _LOOPBACK_HOSTS and host_b in _LOOPBACK_HOSTS))
        # An omitted port means the scheme's default; compare the effective ports so
        # https://host/v1 and https://host:443/v1 are recognized as the same endpoint.
        port_a = a.port or (443 if (a.scheme or "").lower() == "https" else 80)
        port_b = b.port or (443 if (b.scheme or "").lower() == "https" else 80)
        return same_host and port_a == port_b
    except Exception:  # health: allow BLE001
        return False


def _unload_loaded_model(base_url: str, key: str) -> int:
    """Unload whatever model the headless Studio is currently serving. Returns count.

    Only ever called when the desktop app is **not** running: when the app owns the
    backend, yanking its model away would interfere with normal Unsloth use, and Studio's
    own 900s idle timer already handles that case. With a headless backend, the only
    reason a model is resident is Hermes, so unloading on provider switch frees VRAM.

    Studio's route is ``POST /api/inference/unload`` with ``{"model_path": id}``; ``id``
    comes from ``GET /api/inference/status`` (``loaded`` / ``active_model``).
    """
    status, body = _get(f"{_api_root(base_url)}/api/inference/status", key, PROBE_TIMEOUT_S)
    if status != 200 or not body:
        return 0
    try:
        data = json.loads(body.decode("utf-8", errors="replace"))
    except Exception:  # health: allow BLE001
        return 0
    if not isinstance(data, dict):
        return 0
    raw_loaded = data.get("loaded")
    if not isinstance(raw_loaded, list):
        raw_loaded = []
    loaded = [m for m in raw_loaded if isinstance(m, str) and m.strip()]
    if not loaded:
        # ``loaded`` is authoritative; ``active_model`` is only a fallback for a build
        # that reports it alone. Using the UNION made an already-gone active id fail an
        # unload that had in fact succeeded for the resident model.
        active = str(data.get("active_model") or "").strip()
        if active:
            loaded = [active]
    if not loaded:
        return 0

    freed = 0
    for mid in dict.fromkeys(loaded):
        payload = json.dumps({"model_path": mid}).encode("utf-8")
        req = urllib.request.Request(
            f"{_api_root(base_url)}/api/inference/unload", data=payload, method="POST",
            headers={"Content-Type": "application/json", "Accept": "application/json"})
        if key:
            req.add_header("Authorization", f"Bearer {key}")
        try:
            with urllib.request.urlopen(req, timeout=UNLOAD_TIMEOUT_S) as resp:
                if 200 <= resp.status < 300:
                    freed += 1
                    logger.info("unsloth-lifecycle: unloaded %r after provider switch", mid)
                    _publish_runtime(model="", last_unload_at=time.time())
        except urllib.error.HTTPError as exc:  # health: allow BLE001 — never let cleanup break anything
            try:
                exc.close()
            except Exception:  # health: allow BLE001
                pass
            logger.debug("unsloth-lifecycle: unload of %r failed", mid, exc_info=True)
        except Exception:  # health: allow BLE001 — never let cleanup break anything
            logger.debug("unsloth-lifecycle: unload of %r failed", mid, exc_info=True)
    return freed


def _disable_studio_auto_switch(base_url: str, key: str) -> bool:
    """Keep Studio's OpenAI API from loading a model just because a request names it.

    Studio's **Model auto-switch** (``openai_api_auto_switch_model``) reloads a model that
    is still selected in a session whenever that session sends a prompt, even after the
    plugin explicitly unloaded it. The plugin already loads on an active pick, so this
    setting has to stay off for the unload to stick — including when the model is still
    selected in another session. Returns whether the setting is off; never raises.

    The setting is written through Studio's own settings route, not its database, so the
    running backend invalidates its cache immediately.
    """
    root = _api_root(base_url)
    url = f"{root}/api/settings/openai-auto-switch"
    try:
        status, body = _get(url, key, PROBE_TIMEOUT_S)
        if status != 200 or not body:
            return False
        try:
            data = json.loads(body.decode("utf-8", errors="replace"))
        except Exception:  # health: allow BLE001
            return False
        if isinstance(data, dict) and data.get("enabled") is False:
            return True
        payload = json.dumps({"enabled": False}).encode("utf-8")
        req = urllib.request.Request(
            url, data=payload, method="PUT",
            headers={"Content-Type": "application/json", "Accept": "application/json"})
        if key:
            req.add_header("Authorization", f"Bearer {key}")
        try:
            with urllib.request.urlopen(req, timeout=PROBE_TIMEOUT_S) as resp:
                ok = 200 <= getattr(resp, "status", 0) < 300
        except urllib.error.HTTPError as exc:
            try:
                exc.close()
            except Exception:  # health: allow BLE001
                pass
            return False
        if ok:
            logger.info("unsloth-lifecycle: turned off Studio model auto-switch "
                        "(a request must not reload an unloaded model)")
        return ok
    except Exception:  # health: allow BLE001
        logger.debug("unsloth-lifecycle: could not turn off Studio auto-switch", exc_info=True)
        return False


def _schedule_prompt_load(base_url: str, key: str, model: str) -> None:
    """Load the model a live Unsloth request just named, off the hook thread.

    A picker choice is session-scoped by default and never writes ``config.yaml``, so the
    config watcher cannot see it. The request itself is the selection: it names the model
    and is about to be sent to Studio. Studio auto-switch is off (so an unloaded model
    does not come back on its own), which means nothing else loads this model — this does.

    The load is the same path the config watcher uses (no download, local weights only).
    A model that is already resident, already loading, or not on disk is left alone, and a
    second request while a load is running does not start another one. The in-flight flag
    is claimed only once a load is actually needed, so a request for a model that is
    already resident returns without blocking the next one.
    """
    global _PROMPT_LOAD_IN_FLIGHT
    model = (model or "").strip()
    if not model:
        return

    def _run() -> None:
        global _PROMPT_LOAD_IN_FLIGHT
        claimed = False
        try:
            with _STATE_LOCK:
                if _PROMPT_LOAD_IN_FLIGHT:
                    return
                _PROMPT_LOAD_IN_FLIGHT = True
                claimed = True
            root = _api_root(base_url)
            # Use the mounted dashboard module itself: Hermes imports it under a generated
            # name, so ``from dashboard.plugin_api`` fails in the gateway and could create
            # a second instance with disconnected watcher state. The module owns the
            # inference-state reader and the warm/queue worker; the agent half has no
            # private copies of either.
            api = _dashboard_api_module()
            if api is None:
                logger.debug("unsloth-lifecycle: dashboard API is not mounted; "
                             "cannot load requested model")
                return
            warm_now = api._warm_now

            studio_up = _health_ok(root, key, PROBE_TIMEOUT_S)
            if not studio_up:
                # Studio is down: call _warm_now directly so it can cold-start the
                # desktop app (minimized) and load the model. Skip the is_local check
                # because it requires Studio to be up.
                logger.info("unsloth-lifecycle: Studio not running; cold-starting to "
                            "load %s", model)
                warm_now(model, {"base_url": base_url, "key_env": "", "autostart": True,
                                 "_api_key": key})
            else:
                is_local = api._is_local
                if not is_local(root, key, model):
                    logger.info("unsloth-lifecycle: %s was requested but is not on disk; "
                                "not downloading", model)
                    return
                loaded, loading = api._inference_state(root, key)
                if model in loaded or model in loading:
                    return
                logger.info("unsloth-lifecycle: Unsloth request for %s -> loading it", model)
                warm_now(model, {"base_url": base_url, "key_env": "", "autostart": True,
                                 "_api_key": key})
            # _warm_now returns as soon as its worker thread starts. Hold the flag until
            # the model is resident (or the load has clearly stopped) so a burst of
            # requests cannot start a second load of the same model.
            deadline = time.monotonic() + 600.0
            while time.monotonic() < deadline:
                loaded, loading = api._inference_state(root, key)
                if model in loaded:
                    return
                if not loading:
                    if not api._BUSY.get("loading"):
                        logger.info("unsloth-lifecycle: prompt load of %s did not start; "
                                    "releasing the in-flight marker", model)
                    return
                time.sleep(1.5)
        except Exception:  # health: allow BLE001 -- a prompt must never fail the turn
            logger.warning("unsloth-lifecycle: prompt load of %s failed", model, exc_info=True)
        finally:
            if claimed:
                with _STATE_LOCK:
                    _PROMPT_LOAD_IN_FLIGHT = False

    try:
        threading.Thread(target=_run, name="unsloth-lifecycle-prompt-load", daemon=True).start()
    except Exception:  # health: allow BLE001
        logger.debug("unsloth-lifecycle: could not schedule prompt load", exc_info=True)


def _schedule_unload(base_url: str, key: str) -> None:
    """Coalesced background unload, off the turn path."""
    global _UNLOAD_IN_FLIGHT
    with _STATE_LOCK:
        if _UNLOAD_IN_FLIGHT:
            return
        _UNLOAD_IN_FLIGHT = True

    def _run() -> None:
        global _UNLOAD_IN_FLIGHT
        try:
            # The desktop-app guard lives here, off the turn path. While the app owns
            # the backend its model is the app's to manage (Studio's own idle timer
            # covers it), so an automatic unload would interrupt normal use.
            if _desktop_app_pid():
                logger.debug("unsloth-lifecycle: desktop app owns the backend; not unloading")
            else:
                _unload_loaded_model(base_url, key)
        finally:
            with _STATE_LOCK:
                _UNLOAD_IN_FLIGHT = False

    try:
        threading.Thread(target=_run, name="unsloth-lifecycle-unload", daemon=True).start()
    except Exception:  # health: allow BLE001
        with _STATE_LOCK:
            _UNLOAD_IN_FLIGHT = False
        logger.debug("unsloth-lifecycle: could not schedule unload", exc_info=True)


def _trim_turn_track_locked() -> None:
    """Bound the turn trackers. Caller holds ``_STATE_LOCK``.

    Both structures are keyed by turn id and would otherwise grow for the life of the
    process — measured 500 entries after 500 cross-provider turns, against a documented
    bound of 128. Insertion order is iteration order, so dropping the first key drops the
    oldest.
    """
    while len(_TURN_SAW_UNSLOTH) > _MAX_TURN_TRACK:
        _TURN_SAW_UNSLOTH.pop(next(iter(_TURN_SAW_UNSLOTH)), None)
    while len(_UNLOADED_TURNS) > _MAX_TURN_TRACK:
        _UNLOADED_TURNS.pop(next(iter(_UNLOADED_TURNS)), None)
    while len(_SESSIONS_USING_UNSLOTH) > _MAX_TURN_TRACK:
        _SESSIONS_USING_UNSLOTH.pop(next(iter(_SESSIONS_USING_UNSLOTH)), None)


def _mentions_endpoint(text: str, root: str) -> bool:
    """Does a transport error message name this endpoint?

    Real client messages spell it ``host='127.0.0.1', port=8888`` (httpx) or as a bare URL,
    so testing only for the contiguous ``host:port`` misses the common case and the hook
    would silently never fire. Accept the root URL, or host and port appearing together.
    """
    if not text or not root:
        return False
    if root in text:
        return True
    try:
        from urllib.parse import urlparse

        parsed = urlparse(root)
        host = (parsed.hostname or "").lower()
        scheme = (parsed.scheme or "http").lower()
        port = str(parsed.port or (443 if scheme == "https" else 80))
    except Exception:  # health: allow BLE001
        return False
    low = text.lower()
    return bool(host) and bool(port) and host in low and port in low


_TRANSPORT_MARKERS = ("ConnectionError", "ConnectionRefused", "ConnectError",
                      "APIConnectionError", "Timeout", "URLError", "OSError",
                      "NewConnectionError", "RemoteDisconnected", "ConnectTimeout")


def on_transform_api_error_classification(**kwargs):
    """Explain a failed local Unsloth call instead of a bare connection error.

    The core classifier maps transport failures to ``timeout`` (``_V_TIMEOUT``, which
    carries no hint overrides), so returning that same reason cannot change recovery
    behaviour — this only adds an actionable message.

    Declines unless the failure is transport-level AND its message names this plugin's
    endpoint. Two guards matter here: this hook REPLACES the built-in verdict rather than
    decorating it, and it is consult-first across all plugins, so a wrong guess for
    someone else's provider would silently change their retry behaviour.
    """
    try:
        if kwargs.get("status_code"):
            return None                      # never override an HTTP-level verdict

        error = kwargs.get("error")
        error_type = str(kwargs.get("error_type") or "")
        message = str(kwargs.get("error_message") or "")
        transport = isinstance(error, (ConnectionError, TimeoutError, OSError)) or any(
            marker in error_type for marker in _TRANSPORT_MARKERS)
        if not transport:
            return None

        settings = _settings()
        root = _api_root(str(settings.get("base_url") or DEFAULT_BASE_URL))
        if not _mentions_endpoint(message, root):
            return None                      # not our endpoint: stay out of the way
        host_port = root.split("://", 1)[-1]

        if settings.get("autostart") is False:
            why = "autostart is disabled (plugins.entries.unsloth-lifecycle.settings.autostart)"
        elif _LAST_START_ERROR and (time.monotonic() - _LAST_START_AT) < 600:
            why = f"the last start attempt failed: {_LAST_START_ERROR}"
        else:
            why = "it is not running and did not start"

        return {
            "reason": "timeout",             # mirrors the built-in transport verdict
            "retryable": True,
            "message": (f"Unsloth backend at {host_port} is unreachable — {why}. "
                        f"Start Unsloth Studio, or use the Unsloth statusbar chip to check it."),
        }
    except Exception:  # health: allow BLE001 -- classification hooks must never raise
        logger.debug("unsloth-lifecycle: error classification declined", exc_info=True)
        return None


def on_pre_api_request(**kwargs) -> None:
    """Start Unsloth (if needed) before the call; unload it once the user moves away."""
    try:
        settings = _settings()
        provider = str(settings.get("provider") or DEFAULT_PROVIDER)
        base_url = str(settings.get("base_url") or DEFAULT_BASE_URL).rstrip("/")
        turn_id = str(kwargs.get("turn_id") or "")
        session_id = str(kwargs.get("session_id") or "")
        key = _api_key(str(settings.get("key_env") or DEFAULT_KEY_ENV))

        if not _provider_matches(kwargs.get("provider"), kwargs.get("base_url"), provider, base_url):
            # A turn on another provider. Unload only when THIS turn never used Unsloth (so
            # a mid-turn fallback cannot yank the model the same turn is about to retry on)
            # AND this session is the one that had Unsloth in use. Changing the provider in
            # another session or chat must not evict the model that session still uses.
            # Never touch a desktop-app-owned backend.
            if settings.get("unload_on_switch") is not False and turn_id and session_id:
                fire = False
                with _STATE_LOCK:
                    if (not _TURN_SAW_UNSLOTH.get(turn_id, False)
                            and session_id in _SESSIONS_USING_UNSLOTH
                            and turn_id not in _UNLOADED_TURNS):
                        _SESSIONS_USING_UNSLOTH.pop(session_id, None)
                        _UNLOADED_TURNS[turn_id] = True
                        fire = True
                    _trim_turn_track_locked()
                if fire:
                    _schedule_unload(base_url, key)
            return

        # This turn is using Unsloth: remember it even on retries, then proceed as before.
        # This request IS the pick event for a session-scoped selection: the picker's
        # composer pick rides in as a per-session model_override and never writes
        # config.yaml, so the dashboard watcher cannot see it. Writing the release
        # signal makes that watcher re-read the config on its next tick and arm the
        # same warm/queue path as a main-slot pick. (The prompt-load below is the
        # same protection for a pick that outlives the watcher -- e.g. the
        # dashboard module not mounted in this process.)
        with _STATE_LOCK:
            if turn_id:
                _TURN_SAW_UNSLOTH[turn_id] = True
                _UNLOADED_TURNS.pop(turn_id, None)
            if session_id:
                _SESSIONS_USING_UNSLOTH[session_id] = True
            _trim_turn_track_locked()
        api = _dashboard_api_module()
        if api is not None:
            try:
                api._write_warm_release()
            except Exception:  # health: allow BLE001 -- signal must never fail the turn
                pass
        if kwargs.get("retry_count") not in (0, None):
            # A retry already has a warm (or known-dead) server; do not pay for the probe.
            return

        if settings.get("autostart") is not False:
            if not _ensure_running(base_url, key):
                return  # the turn will fail with a connection error; nothing more to add
        # Studio's Model auto-switch would otherwise reload a model that is still selected
        # in another session as soon as that session sends a prompt — even after the model
        # was explicitly unloaded. Only an active selection may load it.
        _disable_studio_auto_switch(base_url, key)
        # The request names the model the user just picked. A session-scoped pick never
        # writes config.yaml, so the config watcher cannot see it; this request is the
        # selection. Studio auto-switch is off, so without this the request hits an empty
        # Studio and 404s. The load runs off this thread (the hook is abandoned at the
        # hook timeout) and only when the model is not already resident.
        _schedule_prompt_load(base_url, key, str(kwargs.get("model") or ""))

        if settings.get("sync_models") is not False:
            # OFF the turn path on purpose. A cold ``/v1/models`` measured 43s here (5s warm,
            # <1s cached), and ``pre_api_request`` is abandoned at the hook timeout — so a
            # synchronous sync would either delay the user's call or be killed mid-write.
            # The picker reads config on its own schedule; the catalog can land a moment later.
            _schedule_background_sync(base_url, key, provider)
    except Exception:  # health: allow BLE001 -- hooks must fail open
        logger.warning("unsloth-lifecycle: pre_api_request failed", exc_info=True)


def _schedule_background_sync(base_url: str, key: str, provider: str) -> None:
    """Run one catalog sync on a daemon thread, coalescing repeats.

    A long turn issues several requests; without the guard each would queue its own sync
    and they would race on config.yaml. One in flight per process is enough.
    """
    global _SYNC_IN_FLIGHT
    with _STATE_LOCK:
        if _SYNC_IN_FLIGHT:
            return
        _SYNC_IN_FLIGHT = True

    def _run() -> None:
        global _SYNC_IN_FLIGHT
        try:
            _sync_models(base_url, key, provider, timeout=SYNC_CATALOG_TIMEOUT_S)
        finally:
            with _STATE_LOCK:
                _SYNC_IN_FLIGHT = False

    try:
        threading.Thread(target=_run, name="unsloth-lifecycle-sync", daemon=True).start()
    except Exception:  # health: allow BLE001
        with _STATE_LOCK:
            _SYNC_IN_FLIGHT = False
        logger.debug("unsloth-lifecycle: could not schedule sync", exc_info=True)


def _background_initial_sync() -> None:
    """One-shot sync at plugin load, off the load path.

    Provider discovery runs early in startup; blocking there for a catalog read would
    delay every launch. This runs on a daemon thread and is fully best-effort.
    """
    if _LOAD_SYNC_DONE.is_set():
        return
    _LOAD_SYNC_DONE.set()
    try:
        settings = _settings()
        if settings.get("sync_models") is False:
            return
        base_url = str(settings.get("base_url") or DEFAULT_BASE_URL).rstrip("/")
        key = _api_key(str(settings.get("key_env") or DEFAULT_KEY_ENV))
        # Load-time: do NOT start the server (that is what the hook is for — starting on a
        # plain Hermes boot would grab VRAM for a provider the user may never select).
        if _health_ok(base_url, key, PROBE_TIMEOUT_S):
            # The plugin owns model loading now (warm on active selection only), so turn
            # off Studio's request-driven auto-switch before any prompt can arrive.
            _disable_studio_auto_switch(base_url, key)
            _schedule_background_sync(base_url, key, str(settings.get("provider") or DEFAULT_PROVIDER))
    except Exception:  # health: allow BLE001
        logger.debug("unsloth-lifecycle: initial sync failed", exc_info=True)


def register(ctx) -> None:
    """Register the hook and kick the one-shot catalog sync."""
    ctx.register_hook("pre_api_request", on_pre_api_request)
    ctx.register_hook("transform_api_error_classification",
                        on_transform_api_error_classification)
    try:
        threading.Thread(target=_background_initial_sync, name="unsloth-lifecycle-sync",
                         daemon=True).start()
    except Exception:  # health: allow BLE001
        logger.debug("unsloth-lifecycle: could not start initial sync thread", exc_info=True)
    logger.info("unsloth-lifecycle registered (v%s, py%s)", MODULE_VERSION, sys.version.split()[0])
