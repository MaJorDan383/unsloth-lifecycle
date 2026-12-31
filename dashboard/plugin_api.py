"""Unsloth lifecycle — dashboard backend for the residency chip.

Mounted at ``/api/plugins/unsloth-lifecycle/*`` (manifest.json -> ``"api"``).

This half only drives the *local* Unsloth Studio API. The agent half
(``../../__init__.py``) owns autostart, catalog sync and the automatic
unload-on-provider-switch; the chip is the manual override so a provider switch
takes effect immediately instead of waiting for the first turn on the new
provider.

Routes
------
- ``GET  /status``   backend liveness, resident model(s), app ownership, settings
- ``POST /unload``   free VRAM now (refused while the desktop app owns the backend)
- ``POST /settings`` toggle ``unload_on_switch``
- ``POST /load``     load a chosen model (cold-starts the Studio app first if needed)

Warm on select: a background thread watches ``config.yaml``'s (mtime, size) and, when the
main model assignment changes to an Unsloth model, runs the same load path without
downloading weights. See "warm on select" at the bottom of this file.
"""

from __future__ import annotations

import importlib.util
import json
import logging
import os
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

from fastapi import APIRouter
from fastapi.responses import JSONResponse
from pydantic import BaseModel

router = APIRouter()
# Same logger name the agent half uses, so the gateway's plugin-log settings and log
# filters treat the dashboard events (warm on select, load progress) the same way.
logger = logging.getLogger("hermes_plugins.unsloth_lifecycle")

_PLUGIN_ID = "unsloth-lifecycle"
_DEFAULT_BASE_URL = "http://127.0.0.1:8888"
_DEFAULT_KEY_ENV = "HERMES_CUSTOM_UNSLOTH_API_KEY"
_PROBE_TIMEOUT = 2.5
# A Studio that is booting accepts the TCP connection but does not answer yet, so an HTTP
# probe costs the whole timeout on EVERY poll (measured 2.5-3.6 s) while the chip is polling at
# 1 s during a start -- that is what made a cold start look frozen. Probe the socket first, and
# keep the health probe short.
_HEALTH_TIMEOUT = 0.6
_STATE_TIMEOUT = 1.5
# Studio documents a 160s teardown for a 600 GB GGUF; a shorter cap would report a
# failure while the unload was still progressing.
_UNLOAD_TIMEOUT = 200.0
# Loading is slow by nature (weights to VRAM); the client budget matches.
_LOAD_TIMEOUT = 600.0

# Handoff files, one writer each. Hermes' config lock is a process-local RLock, so this
# half writing config.yaml while the agent might also write it could lose either change.
# The dashboard therefore owns the override file and only READS the agent's runtime file.
_PLUGIN_DIR = Path(__file__).resolve().parent.parent
_OVERRIDE_NAME = "_settings_override.json"
_RUNTIME_NAME = "_runtime.json"


def _read_json_file(path: Path) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8", errors="replace"))
        return data if isinstance(data, dict) else {}
    except Exception:  # health: allow BLE001
        return {}


def _write_json_atomic(path: Path, data: dict) -> None:
    """Temp + os.replace, so the agent never reads a half-written file.

    Per-process/thread temp names keep concurrent toggle writers from replacing each
    other's staging file out from under an os.replace.
    """
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        tmp.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        tmp.replace(path)
    except Exception:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise


# ── config / endpoint resolution ────────────────────────────────────────────


_SETTINGS_CACHE: dict | None = None
_SETTINGS_AT = 0.0
_OVERRIDE_LOCK = threading.Lock()


def _settings() -> dict:
    """Effective plugin settings; falls back to safe defaults on any read failure.

    Memoized for ``_CONFIG_TTL_S``: this reads ``config.yaml`` (plus the override file) and a
    cold read measured ~0.9 s, which a 1 s poll cannot afford.
    """
    global _SETTINGS_CACHE, _SETTINGS_AT
    if _SETTINGS_CACHE is not None and (time.monotonic() - _SETTINGS_AT) < _CONFIG_TTL_S:
        return dict(_SETTINGS_CACHE)
    out = {"provider": "unsloth", "base_url": _DEFAULT_BASE_URL,
           "key_env": _DEFAULT_KEY_ENV, "unload_on_switch": True,
           "autostart": True, "studio_home": ""}
    try:
        from hermes_cli.config import load_config_readonly

        cfg = load_config_readonly() or {}
        entry = ((cfg.get("plugins") or {}).get("entries") or {}).get(_PLUGIN_ID) or {}
        user = entry.get("settings") if isinstance(entry, dict) else None
        explicit_endpoint = False
        explicit_key = False
        if isinstance(user, dict):
            for key in ("provider", "base_url", "key_env"):
                if user.get(key):
                    text = str(user[key]).strip()
                    if text:
                        out[key] = text
                        if key == "base_url":
                            explicit_endpoint = True
                        elif key == "key_env":
                            explicit_key = True
            if "autostart" in user:
                out["autostart"] = _as_bool(user["autostart"], True)
            if user.get("studio_home"):
                out["studio_home"] = str(user["studio_home"])
        override = _read_json_file(_PLUGIN_DIR / _OVERRIDE_NAME)
        if "autostart" in override:
            # unload_on_switch is intentionally NOT read here: it is a constant
            # behavior, so a stale override value cannot disable the unload-on-switch.
            out["autostart"] = _as_bool(override["autostart"], out["autostart"])
        # The provider block supplies the endpoint when the plugin setting did not name
        # one. An explicit plugin base_url/key_env stays authoritative, matching the
        # agent half.
        prov = (cfg.get("providers") or {}).get(out["provider"]) or {}
        if isinstance(prov, dict):
            if not explicit_endpoint:
                text = str(prov.get("base_url") or out["base_url"]).strip()
                out["base_url"] = text or out["base_url"]
            if not explicit_key:
                text = str(prov.get("key_env") or out["key_env"]).strip()
                out["key_env"] = text or out["key_env"]
    except Exception:  # health: allow BLE001
        pass
    _SETTINGS_CACHE, _SETTINGS_AT = dict(out), time.monotonic()
    return out


def _as_bool(value: Any, default: bool) -> bool:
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


def _api_root(base_url: str) -> str:
    """Provider ``base_url`` minus its OpenAI suffix (``/v1``): control routes live on the root.

    A scheme-less base URL (``host:8888/v1``) is normalised to ``http://`` exactly like the
    agent half, so both halves probe the same endpoint instead of the dashboard reading it
    as an unparseable URL and reporting Studio down.
    """
    url = (base_url or "").strip()
    if url and "//" not in url:
        url = "http://" + url
    url = url.rstrip("/")
    for suffix in ("/v1/chat/completions", "/v1", "/api"):
        if url.lower().endswith(suffix):
            return url[: -len(suffix)]
    return url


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
    val = (os.environ.get(key_env) or "").strip()
    if val:
        return val
    try:
        # _hermes_home() resolves an edited config.yaml path when the environment does not
        # carry HERMES_HOME (the dashboard can be started by a hidden launcher).
        home = _hermes_home()
        env_path = home / ".env"
        if env_path.is_file():
            return _env_value(
                env_path.read_text(encoding="utf-8", errors="replace"), key_env)
    except Exception:  # health: allow BLE001
        pass
    return ""


# ── studio probing ──────────────────────────────────────────────────────────


def _root_port(root: str) -> int:
    """Concrete port for a Studio root URL: explicit, else 443 for https or 8888."""
    try:
        parsed = urllib.parse.urlparse((root or "").strip())
        scheme = (parsed.scheme or "http").lower()
        return parsed.port or (443 if scheme == "https" else 8888)
    except Exception:  # health: allow BLE001
        return 8888


def _get(url: str, key: str, timeout: float = _PROBE_TIMEOUT) -> tuple[int, bytes]:
    req = urllib.request.Request(url, headers={"Accept": "application/json"})
    if key:
        req.add_header("Authorization", f"Bearer {key}")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, resp.read()
    except urllib.error.HTTPError as exc:
        # Close the error response; otherwise its socket lingers until GC.
        try:
            exc.close()
        except Exception:  # health: allow BLE001
            pass
        return exc.code, b""
    except Exception:  # health: allow BLE001
        return 0, b""


def _json(url: str, key: str, timeout: float = _PROBE_TIMEOUT) -> Any:
    status, body = _get(url, key, timeout)
    if status != 200 or not body:
        return None
    try:
        return json.loads(body.decode("utf-8", errors="replace"))
    except Exception:  # health: allow BLE001
        return None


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

# The chip polls every 5s; a subprocess probe here measured 481 ms per call, so the
# answer is memoized briefly. Only the read-only display path uses the memo — the
# destructive /unload route always re-checks live.
_APP_PID_CACHE: tuple[float, int] | None = None
_APP_PID_TTL_S = 10.0


def _probe_app_pid() -> int:
    """One live process-table read for ``unsloth-studio``. 0 when it is not running.

    Windows uses a Toolhelp snapshot; a ``tasklist`` subprocess measured 481 ms here,
    which is far too much for something polled every few seconds. Other platforms get a
    single ``ps`` pass so the ownership guard does not silently vanish where the plugin
    also claims support.
    """
    if os.name != "nt":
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
            return 0
        return 0
    try:
        k32 = _ct.WinDLL("kernel32", use_last_error=True)
        k32.CreateToolhelp32Snapshot.restype = _wt.HANDLE
        k32.CreateToolhelp32Snapshot.argtypes = [_wt.DWORD, _wt.DWORD]
        k32.Process32FirstW.argtypes = [_wt.HANDLE, _ct.POINTER(_PROCESSENTRY32W)]
        k32.Process32NextW.argtypes = [_wt.HANDLE, _ct.POINTER(_PROCESSENTRY32W)]
        k32.CloseHandle.argtypes = [_wt.HANDLE]
        snap = k32.CreateToolhelp32Snapshot(_TH32CS_SNAPPROCESS, 0)
        if not snap or snap == _wt.HANDLE(-1).value:
            return 0
        try:
            entry = _PROCESSENTRY32W()
            entry.dwSize = _ct.sizeof(_PROCESSENTRY32W)
            ok = k32.Process32FirstW(snap, _ct.byref(entry))
            while ok:
                if entry.szExeFile.lower() == _DESKTOP_APP_EXE:
                    return int(entry.th32ProcessID)
                ok = k32.Process32NextW(snap, _ct.byref(entry))
        finally:
            k32.CloseHandle(snap)
    except Exception:  # health: allow BLE001
        return 0
    return 0


def _desktop_app_pid(fresh: bool = False) -> int:
    """PID of the Unsloth desktop app, or 0. While it runs, it owns the backend.

    Memoized for ``_APP_PID_TTL_S`` unless *fresh* — the chip polls every few seconds.
    """
    global _APP_PID_CACHE
    now = time.monotonic()
    if not fresh and _APP_PID_CACHE is not None and (now - _APP_PID_CACHE[0]) < _APP_PID_TTL_S:
        return _APP_PID_CACHE[1]
    found = _probe_app_pid()
    _APP_PID_CACHE = (now, found)
    return found


def _inference_state(root: str, key: str, timeout: float = _STATE_TIMEOUT) -> tuple:
    """``(loaded, loading)`` from Studio: what is resident, and what it is pulling in.

    ``loading`` is authoritative progress that only Studio knows. Ignoring it is how a load
    gets reported finished while the weights are still streaming -- observed live: the
    endpoint answered 200 in ~2 s, ``loaded`` was still empty, and Studio had
    ``"loading": ["AtomicChat/Inkling-2-Mini-Uncensored-GGUF"]`` the whole time.
    """
    data = _json(f"{root}/api/inference/status", key, timeout)
    data = data if isinstance(data, dict) else {}
    raw_loaded = data.get("loaded")
    if not isinstance(raw_loaded, list):
        raw_loaded = []
    loaded = [m for m in raw_loaded if isinstance(m, str) and m.strip()]
    if not loaded:
        # ``loaded`` is authoritative; ``active_model`` is only a fallback for a build
        # that reports it alone (see the agent half).
        active = str(data.get("active_model") or "").strip()
        if active:
            loaded = [active]
    raw_loading = data.get("loading")
    if not isinstance(raw_loading, list):
        raw_loading = []
    loading = [m for m in raw_loading if isinstance(m, str) and m.strip()]
    return loaded, loading


def _loaded_models(root: str, key: str) -> list[str]:
    return _inference_state(root, key)[0]


def _launcher():
    """The shared headless launcher (``../../unsloth_launch.py``).

    Imported by path because this module is loaded by the dashboard host as a flat router,
    not as part of the plugin package, so a relative import cannot resolve.
    """
    name = "unsloth_lifecycle_launch"
    mod = sys.modules.get(name)
    if mod is not None and hasattr(mod, "spawn_server"):
        return mod
    # ``_PLUGIN_DIR`` IS the plugin directory, so the launcher sits directly in it. It was
    # built as ``_PLUGIN_DIR.parent / ...``, which looked in ``plugins/`` and raised
    # FileNotFoundError from the worker -- surfacing in the chip as an attribute error.
    path = _PLUGIN_DIR / "unsloth_launch.py"
    if not path.is_file():
        raise FileNotFoundError(f"unsloth_launch.py missing from {_PLUGIN_DIR}")
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _studio_home():
    """Studio's install root (the dir containing ``unsloth_studio``), or None."""
    settings_home = str(_settings().get("studio_home") or "").strip()
    for cand in (settings_home, os.environ.get("UNSLOTH_STUDIO_HOME"),
                 os.environ.get("STUDIO_HOME"), str(Path.home() / ".unsloth" / "studio")):
        if cand and (Path(cand) / "unsloth_studio").is_dir():
            return Path(cand)
    return None


# Studio's local inventory changes only when models are added or removed, so it is cached
# for five minutes (one /api/models/local call measured ~1.4 s: too slow to pay per poll).
# and refreshed lazily. Each entry carries ``task``/``audio_type``/``partial``.
_INVENTORY_TTL_S = 300.0
_INVENTORY_CACHE: list = []
_INVENTORY_AT = 0.0
_INVENTORY_ROOT = ""
def _inventory(root: str, key: str) -> list:
    """Studio's local model inventory (cached per endpoint), or the last good copy."""
    global _INVENTORY_CACHE, _INVENTORY_AT, _INVENTORY_ROOT
    now = time.monotonic()
    if (_INVENTORY_AT and _INVENTORY_ROOT == root
            and (now - _INVENTORY_AT) < _INVENTORY_TTL_S):
        return _INVENTORY_CACHE
    data = _json(f"{root}/api/models/local", key, 2.0)
    if isinstance(data, dict):
        # Any successful answer settles the cache, including one with no "models" list: that
        # means "no models", not "unknown".
        entries = data.get("models")
        _INVENTORY_CACHE = entries if isinstance(entries, list) else []
        _INVENTORY_AT = now
        _INVENTORY_ROOT = root
    return _INVENTORY_CACHE if _INVENTORY_ROOT == root else []


def _catalog_module():
    """The shared chat/non-chat filter (``../../unsloth_catalog.py``).

    One implementation for both halves: the provider list Hermes offers and the chip's Load
    menu must not disagree about which models can serve chat.
    """
    name = "unsloth_lifecycle_catalog"
    mod = sys.modules.get(name)
    if mod is not None and hasattr(mod, "is_chat_model"):
        return mod
    path = _PLUGIN_DIR / "unsloth_catalog.py"
    if not path.is_file():
        raise FileNotFoundError(f"unsloth_catalog.py missing from {_PLUGIN_DIR}")
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _is_chat_model(entry: Any = None, model_id: str = "") -> bool:
    """Can this catalogue entry serve chat completions? See ``unsloth_catalog``."""
    return _catalog_module().is_chat_model(entry, model_id)


_CACHE_DIRNAME = "unsloth-lifecycle"


def _cache_file(name: str) -> Path:
    return _hermes_home() / "cache" / _CACHE_DIRNAME / name


def _read_cache(name: str) -> Any:
    try:
        return json.loads(_cache_file(name).read_text(encoding="utf-8"))
    except Exception:  # health: allow BLE001
        return None


def _write_cache(name: str, payload: Any) -> None:
    """Best-effort snapshot; telemetry must never break a status read."""
    try:
        path = _cache_file(name)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    except Exception:  # health: allow BLE001
        pass


def _breadcrumb(payload: dict) -> None:
    _write_cache("last_empty_status.json", payload)


def _catalogue(root: str, key: str, resident=(), studio_up: bool = True) -> list:
    """Models the chip can load: what Hermes declares plus EVERY chat model Studio holds.

    Two sources, declared first (``providers.unsloth.models`` works with Studio closed and
    is already pruned of deleted ids by the catalog sync), then Studio's local inventory --
    the models Studio can actually serve right now, so the list is everything available and
    not only the ids the provider row was synced to. Inventory metadata is also still the
    classifier: internals Studio never chat-serves (``vae_approx``, ``clip-vit-...``, bare
    ``ref:...`` handles, TTS/STT/embedding families) are filtered by ``_is_chat_model``.

    Strictly chat-only: a resident TTS/STT model is NOT exempt (Studio frequently holds
    one). Residency is reported separately by /status, so nothing is lost by leaving it out.
    """
    resident = [m for m in (resident or ()) if m]
    inv = {}
    live: list = []
    # The inventory is a source AND a classifier. While down we still list the declared
    # models (they need no probe) rather than burn the request timeout on every poll.
    if studio_up:
        live = _inventory(root, key)
        for entry in live:
            if isinstance(entry, dict) and isinstance(entry.get("id"), str):
                inv[entry["id"]] = entry

    declared = [m for m in _declared_model_ids(_unsloth_provider())
                if _is_chat_model(inv.get(m), m)]
    ids = list(declared)
    for entry in live:
        mid = entry.get("id") if isinstance(entry, dict) else None
        if not isinstance(mid, str) or not mid.strip() or mid.lower().startswith("ref:"):
            continue
        if mid in ids or not _is_chat_model(entry, mid):
            continue
        ids.append(mid)
    ids += [m for m in resident if _is_chat_model(inv.get(m), m) and m not in ids]

    seen = set()
    out = []
    for mid in ids:
        if mid in seen:
            continue
        seen.add(mid)
        entry = inv.get(mid) or {}
        out.append({
            "id": mid,
            "label": str(entry.get("display_name") or mid),
            "resident": mid in resident,
            # No per-row "on disk" hint: it cannot be computed honestly without a download
            # status call per model per poll, and a wrong hint is worse than none. The route
            # decides for real -- load if local, download then load if not.
        })
    if out:
        # Remember the last non-empty list: the menu keeps offering what it last saw even if
        # every live source is unavailable for a poll.
        _write_cache("catalog.json", out)
        return out
    cached = _read_cache("catalog.json")
    if isinstance(cached, list):
        return [e for e in cached if isinstance(e, dict) and e.get("id")]
    return out


def _health_ok(root: str, key: str, timeout: float = _HEALTH_TIMEOUT) -> bool:
    data = _json(f"{root}/api/health", key, timeout)
    return isinstance(data, dict) and data.get("status") == "healthy"


def _wait_health(root: str, key: str, deadline_s: float = 180.0) -> bool:
    """Wait for a freshly spawned backend to answer, or give up. Polls fast, then backs off."""
    end = time.monotonic() + deadline_s
    delay = 0.25
    while time.monotonic() < end:
        if _health_ok(root, key):
            return True
        time.sleep(delay)
        delay = min(delay * 1.6, 3.0)
    return False


# One load at a time, tracked so the chip can show progress and never double-spawns.
_BUSY: dict = {"loading": False, "phase": "", "target": "", "since": 0.0, "error": "",
               "download": {}, "warning": "", "load_variant": ""}
_BUSY_LOCK = threading.Lock()


def _set_busy(**fields) -> None:
    with _BUSY_LOCK:
        prev_error = str(_BUSY.get("error") or "")
        prev_phase = str(_BUSY.get("phase") or "")
        _BUSY.update(fields)
        is_error = fields.get("loading") is False and fields.get("phase") == "error"
        failed_target = str(_BUSY.get("target") or "") if is_error else ""
        error_now = str(_BUSY.get("error") or "") if is_error else ""
        is_done = fields.get("loading") is False and fields.get("phase") == "done"
        done_target = str(_BUSY.get("target") or "") if is_done else ""
    if failed_target:
        _clear_warm_stamp(failed_target)
        # The worker runs off the request thread; without this log every refusal/timeout
        # died into in-memory chip state and gateway.log stopped at "picked -> warming".
        if error_now and error_now != prev_error:
            logger.warning("unsloth-lifecycle: load failed for %s: %s", failed_target, error_now)
    elif done_target and prev_phase != "done":
        logger.info("unsloth-lifecycle: %s is resident", done_target)


def _busy_snapshot() -> dict:
    with _BUSY_LOCK:
        snap = dict(_BUSY)
    if snap["loading"] and snap["since"]:
        snap["elapsed_s"] = round(time.time() - snap["since"], 1)
    else:
        snap["elapsed_s"] = 0.0
    return snap


def _busy_merged(studio_loading=()) -> dict:
    """Our own load bookkeeping, or Studio's, whichever says work is in flight."""
    snap = _busy_snapshot()
    if not snap["loading"] and studio_loading:
        snap.update(loading=True, phase="loading", target=str(studio_loading[0]), error="")
    return snap


# ── routes ──────────────────────────────────────────────────────────────────


@router.get("/status")
def status() -> dict:
    settings = _settings()
    base_url = str(settings["base_url"]).rstrip("/")
    root = _api_root(base_url)
    key = _api_key(str(settings["key_env"]))

    # Socket first: a closed port answers in microseconds, which is the common case while
    # Studio is closed. Only then spend a bounded HTTP probe.
    parsed = urllib.parse.urlparse(root)
    host = parsed.hostname or "127.0.0.1"
    port = _root_port(root)
    up = _launcher().port_open(host, port, 0.15) and _health_ok(root, key)
    loaded, studio_loading = _inference_state(root, key) if up else ([], [])
    app_pid = _desktop_app_pid()

    prov = _unsloth_provider()
    configured_model, default_model, default_stale = _resolve_target(prov, loaded)
    models = _catalogue(root, key, loaded, up)
    if not models:
        # Breadcrumb instead of silence: an empty menu must leave evidence of WHY (nothing
        # is logged for a 200 response, and this backend cannot be queried without a
        # session cookie).
        _breadcrumb({
            "at": time.time(),
            "hermes_home": str(_hermes_home()),
            "config_found": (_hermes_home() / "config.yaml").is_file(),
            "provider_keys": sorted(prov) if isinstance(prov, dict) else [],
            "declared": len(_declared_model_ids(prov)) if isinstance(prov, dict) else 0,
            "studio_up": up,
            "resident": loaded,
        })
    runtime = _read_json_file(_PLUGIN_DIR / _RUNTIME_NAME)
    diagnostics = {
        "last_start_error": str(runtime.get("last_start_error") or ""),
        "last_start_at": runtime.get("last_start_at") or 0,
        "last_spawn_at": runtime.get("last_spawn_at") or 0,
        "last_unload_at": runtime.get("last_unload_at") or 0,
        "last_sync_at": runtime.get("last_sync_at") or 0,
        "catalog_count": runtime.get("catalog_count"),
        "agent_updated_at": runtime.get("updated_at") or 0,
    }

    return {
        "ok": True,
        "plugin": _PLUGIN_ID,
        "server_up": up,
        "base_url": base_url,
        "loaded": loaded,
        "model": loaded[0] if loaded else "",
        # The chip's Load menu is built from this, so it can only ever offer models the
        # config still declares (i.e. ones the catalog sync did not prune as deleted).
        "models": models,
        # Studio's own loading list wins over our bookkeeping: a load started in the GUI (or
        # one whose POST returned early) still shows as progress instead of "nothing happening".
        "studio_loading": studio_loading,
        "busy": _busy_merged(studio_loading),
        "can_start": bool(settings["autostart"]),
        # While the app owns the backend the chip must not offer a destructive unload:
        # the model there is the app's, not Hermes's.
        "app_pid": app_pid,
        "app_owned": bool(app_pid),
        # Unload is offered whenever something is RESIDENT, whoever owns the backend. This is a
        # deliberate, user-initiated action: the point is to free VRAM on demand, and the model
        # in there is often the app's (Studio keeps whatever was last picked). Only the automatic
        # unload on a provider switch stays gated -- see _schedule_unload in the agent half, which
        # must not interrupt the app unprompted.
        "can_unload": bool(up and loaded),
        # Fixed behavior: always on. Exposed as a constant so the chip does not
        # render a toggle for it (the menu no longer offers one either).
        "unload_on_switch": True,
        # What Hermes will actually request. The chip uses this to enable "Load" when the
        # resident model is a DIFFERENT one, which is the common case (Studio keeps whatever
        # was last picked) and used to leave the button permanently dead.
        "default_model": default_model,
        # Non-empty configured id that the server cannot serve: it was deleted, and
        # Hermes will keep requesting it until the default is repointed.
        "configured_model": configured_model,
        "default_stale": default_stale,
        "diagnostics": diagnostics,
        "checked_at": time.time(),
    }


class _UnloadBody(BaseModel):
    """Optional ``{"model": "<catalog id>"}``.

    The chip puts Load/Unload on each row of the model list, so a row must be able to free
    THAT model. A body-less POST still unloads everything, which is what the older callers
    and the curl recipe do.
    """

    model: str = ""


@router.post("/unload")
def unload(body: _UnloadBody | None = None) -> Any:
    """Free VRAM for one named model, or for everything resident when no model is given."""
    settings = _settings()
    root = _api_root(str(settings["base_url"]))
    key = _api_key(str(settings["key_env"]))

    # Fresh, never the display cache: this route destroys state, so read ownership now -- but
    # only to REPORT it. Unload is user-initiated and unconditional: the user asked to free VRAM
    # no matter who owns the backend, and refusing merely because the desktop app happens to be
    # running left the chip's main action dead in the normal configuration.
    app_pid = _desktop_app_pid(fresh=True)

    health = _json(f"{root}/api/health", key)
    if not (isinstance(health, dict) and health.get("status") == "healthy"):
        return {"ok": True, "unloaded": [], "note": "backend is not running"}

    models = _loaded_models(root, key)
    wanted = str((body.model if body else "") or "").strip()
    if wanted:
        if wanted not in models:
            # Not a failure: the row's Load/Unload is stateful and can race a poll, so a model
            # that is already gone is exactly the requested end state. The warm stamp is
            # dropped anyway: an explicit unload means the next pick must be able to reload.
            _clear_warm_stamp(wanted)
            return {"ok": True, "unloaded": [], "app_owned": bool(app_pid),
                    "note": f"{wanted} is not resident"}
        models = [wanted]
    if not models:
        _clear_warm_stamp("")
        return {"ok": True, "unloaded": [], "app_owned": bool(app_pid),
                "note": "nothing is loaded"}

    unloaded: list[str] = []
    failed: list[dict] = []
    for mid in models:
        payload = json.dumps({"model_path": mid}).encode("utf-8")
        req = urllib.request.Request(
            f"{root}/api/inference/unload", data=payload, method="POST",
            headers={"Content-Type": "application/json", "Accept": "application/json"})
        if key:
            req.add_header("Authorization", f"Bearer {key}")
        try:
            with urllib.request.urlopen(req, timeout=_UNLOAD_TIMEOUT) as resp:
                if 200 <= resp.status < 300:
                    unloaded.append(mid)
                else:
                    failed.append({"model": mid, "status": resp.status})
        except urllib.error.HTTPError as exc:
            try:
                exc.close()
            except Exception:  # health: allow BLE001
                pass
            failed.append({"model": mid, "status": exc.code})
        except Exception as exc:  # health: allow BLE001
            failed.append({"model": mid, "error": type(exc).__name__})

    # A model listed in ``active_model`` but already gone fails to unload; that must not
    # mark the whole action failed when the resident one did free. Report honestly:
    # success if anything unloaded or nothing needed to.
    return {"ok": bool(unloaded) or not failed, "unloaded": unloaded, "failed": failed,
            "app_owned": bool(app_pid)}


# The chip toggles autostart only. unload_on_switch is a fixed behavior (see
# on_pre_api_request in __init__.py) and is NOT configurable from the chip -- it was
# removed to stop the menu from offering a toggle for something that must stay on.
_TOGGLE_KEYS = ("autostart",)


def _hermes_home() -> Path:
    """This profile's Hermes home, resolved without trusting the environment.

    The dashboard backend is started by ``Hermes_Dashboard.vbs``, not by the CLI, so it may
    not carry ``HERMES_HOME`` at all. The plugin's own path is the reliable anchor:
    ``<home>/plugins/<id>/dashboard/plugin_api.py``.
    """
    env = str(os.environ.get("HERMES_HOME") or "").strip()
    for cand in (Path(env) if env else None,
                 _PLUGIN_DIR.parent.parent,
                 Path.home() / "AppData" / "Local" / "hermes",
                 Path.home() / ".hermes"):
        if cand is not None and (cand / "config.yaml").is_file():
            return cand
    return _PLUGIN_DIR.parent.parent


_PROVIDER_CACHE: dict | None = None
_PROVIDER_AT = 0.0
_PROVIDER_SLUG = ""
_CONFIG_TTL_S = 5.0


def _unsloth_provider() -> dict:
    # A config read costs ~0.9 s on this host (load_config_readonly parses the whole file).
    # /status polled every second cannot pay that, so the answer is memoized briefly.
    global _PROVIDER_CACHE, _PROVIDER_AT, _PROVIDER_SLUG
    now = time.monotonic()
    slug = str(_settings().get("provider") or "unsloth").strip() or "unsloth"
    if (_PROVIDER_CACHE is not None and _PROVIDER_SLUG == slug
            and (now - _PROVIDER_AT) < _CONFIG_TTL_S):
        return dict(_PROVIDER_CACHE)

    try:
        from hermes_cli.config import load_config_readonly

        prov = ((load_config_readonly() or {}).get("providers") or {}).get(slug)
        if isinstance(prov, dict) and prov:
            _PROVIDER_CACHE, _PROVIDER_AT, _PROVIDER_SLUG = dict(prov), now, slug
            return prov
    except Exception:  # health: allow BLE001
        pass
    # Fallback: read the file ourselves. This is what made the menu render empty while the
    # identical call worked in every other process -- the dashboard backend could not import
    # or reach the CLI config helper, so the catalogue resolved to nothing.
    try:
        import yaml

        cfg = yaml.safe_load((_hermes_home() / "config.yaml").read_text(encoding="utf-8")) or {}
        prov = ((cfg.get("providers") or {}).get(slug)) or {}
        if isinstance(prov, dict):
            _PROVIDER_CACHE, _PROVIDER_AT, _PROVIDER_SLUG = dict(prov), now, slug
            return prov
        return {}
    except Exception:  # health: allow BLE001
        return {}


def _resolve_target(prov: dict, resident: list) -> tuple:
    """Resolve ``(configured, chosen, stale)`` -- what to load, and whether config is lying.

    Hermes always requests ``providers.unsloth.model``, but that pin can outlive the model:
    delete the GGUF and the config still names it. ``providers.unsloth.models`` is pruned by
    the agent's catalog sync against the live served catalog, so it is already the vetted set
    -- and unlike a live ``/v1/models`` probe it costs nothing. That endpoint measured 2.5 s+
    here, so polling it from the chip made every status read slow AND made staleness detection
    unreliable (the probe timed out and everything looked fine).
    """
    configured = str(prov.get("model") or "").strip()
    known = _declared_model_ids(prov)
    if not known:
        # Nothing synced yet: no evidence either way, so do not cry stale.
        return configured, configured, False
    if configured and configured in known:
        return configured, configured, False
    # Prefer whatever is already resident, so a stale pin does not force a VRAM swap.
    chosen = resident[0] if resident and resident[0] in known else known[0]
    return configured, chosen, bool(configured)


def _default_model(root: str, key: str) -> str:
    """The model a load would actually target (never an id the config cannot serve)."""
    return _resolve_target(_unsloth_provider(), _loaded_models(root, key))[1]


def _declared_model_ids(prov: dict) -> list:
    models = prov.get("models") if isinstance(prov, dict) else None
    if isinstance(models, dict):
        return [k for k in models if isinstance(k, str) and k.strip()]
    if isinstance(models, list):
        out = []
        for entry in models:
            if isinstance(entry, str) and entry.strip():
                out.append(entry)
            elif isinstance(entry, dict) and isinstance(entry.get("id"), str):
                out.append(entry["id"])
        return out
    if isinstance(models, str) and models.strip():
        return [p.strip() for p in models.split(",") if p.strip()]
    return []


_DOWNLOAD_DEADLINE_S = 3 * 3600
_VARIANTS_TTL_S = 600.0
_VARIANTS_CACHE: dict = {}


def _variants(root: str, key: str, repo_id: str) -> list:
    """Studio's GGUF quant list for a repo (cached; it changes only on a new upload)."""
    now = time.monotonic()
    # Key by server root too: a changed base_url can point at a different Studio cache.
    cache_key = (root, repo_id)
    hit = _VARIANTS_CACHE.get(cache_key)
    if hit and (now - hit[0]) < _VARIANTS_TTL_S:
        return hit[1]
    url = f"{root}/api/hub/gguf-variants?repo_id=" + urllib.parse.quote(repo_id, safe="")
    data = _json(url, key, 30.0)
    out = []
    if isinstance(data, dict) and isinstance(data.get("variants"), list):
        for v in data.get("variants") or []:
            if isinstance(v, dict) and v.get("quant"):
                out.append(v)
        # Cache only a real answer. Caching a timeout/None as [] would make the next
        # 10 minutes look like the repo has no downloadable variants.
        _VARIANTS_CACHE[cache_key] = (now, out)
    return out


def _is_loadable_variant(v: dict) -> bool:
    """Is this variant a full model we can actually serve chat with?

    Observed in this repo's variant list: an ``Inkling-2-Mini-Uncensored-LoRA.gguf`` at 0.68 GB
    is the smallest entry, so "smallest" alone picks an adapter that cannot answer a request.
    Experimental research quants are skipped too -- smallest is a size heuristic, and it should
    not silently choose the least-tested weights.
    """
    text = f"{v.get('quant') or ''} {v.get('filename') or ''}".strip().lower()
    if not text:
        return False
    for marker in ("lora", "mmproj", "projector", "engram", "imatrix", "experimental/"):
        if marker in text:
            return False
    return True


def _studio_setting(key: str):
    """One ``app_settings`` row from Studio's own store, or None. Read-only, best-effort."""
    try:
        import sqlite3

        home = _studio_home()
        if home is None:
            return None
        db = Path(home) / "studio.db"
        if not db.is_file():
            return None
        con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
        try:
            row = con.execute("select value_json from app_settings where key = ?", (key,)).fetchone()
        finally:
            con.close()
        return json.loads(row[0]) if row and row[0] else None
    except Exception:  # health: allow BLE001
        return None


def _last_loaded_variant(repo_id: str) -> str:
    """The variant Studio itself last loaded for this repo, if it recorded one."""
    rec = _studio_setting("last_local_model_load")
    if isinstance(rec, dict) and str(rec.get("id") or "") == repo_id:
        return str(rec.get("gguf_variant") or "")
    return ""


def _saved_variants(repo_id: str) -> dict:
    """Variants this repo has SAVED load settings for, per Studio's own store.

    Studio keys its per-model settings as ``"<repo>:<variant>"`` in
    ``app_settings.openai_api_auto_switch_overrides`` (custom_context_length, llama_extra_args,
    kv_cache_dtype, ...) and applies them on load only when the request NAMES that variant.
    Loading without one fell through to defaults -- measured: 8192 context for a model whose
    saved setting is 512000, which is the "context too short" failure.

    Maps variant -> its saved settings dict. Read-only and best-effort: if the DB cannot be read
    we return an empty dict and the caller behaves as before.
    """
    try:
        import sqlite3

        home = _studio_home()
        if home is None:
            return {}
        db = Path(home) / "studio.db"
        if not db.is_file():
            return {}
        con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
        try:
            row = con.execute(
                "select value_json from app_settings where key = ?",
                ("openai_api_auto_switch_overrides",)).fetchone()
        finally:
            con.close()
        if not row:
            return {}
        overrides = json.loads(row[0]) or {}
        prefix = repo_id + ":"
        return {str(k)[len(prefix):]: (v or {}) for k, v in overrides.items()
                if str(k).startswith(prefix)}
    except Exception:  # health: allow BLE001
        return {}


def _pick_variant(root: str, key: str, repo_id: str) -> tuple:
    """``(quant, bytes, already_complete)``: a finished variant if there is one, else smallest.

    "Finished" means the file exists, verified through ``_cached_path``: Studio's inventory
    ``path``, the variant ``downloaded`` flag, ``complete_on_disk`` and ``/api/hub/cached-gguf``
    all read wrong on this host, but ``/api/models/cached-model-path`` returns the real file.

    Smallest otherwise: these repos include a 27.8 GB Q8_0, and picking the biggest by default
    is how a "load" becomes an overnight download.
    """
    saved = _saved_variants(repo_id)
    last_used = _last_loaded_variant(repo_id)
    on_disk = []
    best = None
    for v in _variants(root, key, repo_id):
        quant = str(v.get("quant") or "")
        if not quant or not _is_loadable_variant(v):
            continue
        size = int(v.get("download_size_bytes") or v.get("size_bytes") or 0)
        if _cached_path(root, key, repo_id, quant):
            on_disk.append((quant, size))
        elif best is None or (size and (not best[1] or size < best[1])):
            best = (quant, size)
    # Studio stores load settings PER VARIANT (key "<repo>:<variant>") and only applies them when
    # the request names that variant. So a configured variant has to win over one that merely
    # happens to be present, or the model loads with defaults (measured: 8192 context instead of
    # the saved 512000 -- the "context was too short" failure -- and 211 s instead of 92 s).
    if last_used:
        for quant, size in on_disk:
            if quant == last_used and quant in saved:
                return quant, size, True
    configured = [(q, s) for q, s in on_disk if q in saved]
    if len(configured) == 1:
        return configured[0][0], configured[0][1], True
    if configured:
        # Several configured variants: DO NOT pick by size of context. That rule would grab
        # whichever variant the user saved the biggest number on -- which is how a stale 512k
        # entry got loaded instead of the intended 256k one. Prefer the variant Hermes itself is
        # configured for, then plain on-disk order (the smallest / first present), so an
        # ambiguous choice costs the least VRAM instead of the most.
        prov = _unsloth_provider() or {}
        want = str(prov.get("model") or "")
        for q, s in configured:
            if want and want.endswith(":" + q):
                return q, s, True
        # Still ambiguous: take the smallest weights (least VRAM), matching how an absent
        # download is chosen. Note on-disk order is NOT smallest -- it listed the 24.5 GB
        # variant first here -- so this has to compare sizes rather than trust the order.
        return min(configured, key=lambda item: item[1] or float("inf"))
    if on_disk:
        return on_disk[0][0], on_disk[0][1], True
    return (best[0], best[1], False) if best else ("", 0, False)


def _disk_free(path) -> int:
    try:
        import shutil

        return shutil.disk_usage(str(path)).free
    except Exception:  # health: allow BLE001
        return 0


def _cached_path(root: str, key: str, repo_id: str, variant: str = "") -> str:
    """Absolute path Studio reports for cached weights, or "" if it is not there.

    This is the only authoritative answer: ``/api/models/cached-model-path`` returns the real
    file. The weights on this host live in Voxta's HF cache
    (``%LOCALAPPDATA%\\Voxta\\Data\\Models\\HuggingFace\\hub``), which is why searching
    Hermes/LM Studio/Unsloth home directories found nothing and led to the wrong conclusion
    that no weights were installed.
    """
    q = urllib.parse.quote(repo_id, safe="")
    url = f"{root}/api/models/cached-model-path?repo_id={q}"
    if variant:
        url += "&variant=" + urllib.parse.quote(variant, safe="")
    data = _json(url, key, 10.0)
    path = str((data or {}).get("path") or "") if isinstance(data, dict) else ""
    if path and Path(path).exists():
        return path
    return ""


def _is_local(root: str, key: str, model: str) -> bool:
    """Are this model's weights on disk?

    Not the inventory ``path``: a fully downloaded model still reports ``path: ''`` there -- it
    was downloaded, loaded and served while that field was empty. The per-variant
    ``downloaded`` flag is the reliable signal, and it is cached with the variant list.
    """
    if _cached_path(root, key, model):
        return True
    # No variant named: Studio answers with the repo's snapshot directory when it has one.
    if _pick_variant(root, key, model)[2]:
        return True
    for entry in _inventory(root, key):
        if isinstance(entry, dict) and entry.get("id") == model:
            return bool(entry.get("path")) and not entry.get("partial")
    return False


def _start_download(root: str, key: str, repo_id: str, quant: str) -> tuple:
    body = json.dumps({"repo_id": repo_id, "gguf_variant": quant}).encode("utf-8")
    req = urllib.request.Request(
        f"{root}/api/hub/download", data=body, method="POST",
        headers={"Content-Type": "application/json", "Accept": "application/json"})
    if key:
        req.add_header("Authorization", f"Bearer {key}")
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            # Studio answers 202 Accepted: the job runs, it is not done. Any 2xx means it was
            # accepted -- requiring exactly 200 turned a started download into a failure with
            # an empty error message.
            return 200 <= resp.status < 300, ""
    except urllib.error.HTTPError as exc:
        try:
            exc.close()
        except Exception:  # health: allow BLE001
            pass
        return False, f"download refused ({exc.code})"
    except Exception as exc:  # health: allow BLE001
        return False, f"{type(exc).__name__}: {exc}"[:150]


def _download_state(root: str, key: str, repo_id: str, quant: str) -> dict:
    """Normalised progress: Studio needs BOTH endpoints to say bytes and liveness."""
    q = urllib.parse.quote(repo_id, safe="")
    v = urllib.parse.quote(quant, safe="")
    prog = _json(f"{root}/api/hub/gguf-download-progress?repo_id={q}&gguf_variant={v}",
                 key, 20.0) or {}
    st = _json(f"{root}/api/hub/download-status?repo_id={q}&gguf_variant={v}", key, 20.0) or {}
    if not isinstance(prog, dict):
        prog = {}
    if not isinstance(st, dict):
        st = {}
    total = int(prog.get("expected_bytes") or 0)
    done = int(prog.get("completed_bytes") or prog.get("downloaded_bytes") or 0)
    state = str(st.get("state") or "")
    return {
        "bytes": done,
        "total": total,
        "percent": round(done * 100.0 / total, 1) if total else 0.0,
        # ``complete_on_disk`` stayed false on this host even after the bytes were all present
        # and the model loaded and served, so the job state is the signal that counts.
        "complete": bool(prog.get("complete_on_disk")) or state == "complete",
        "state": state,
        "error": st.get("error"),
    }


def _wait_resident(root: str, key: str, model: str, deadline_s: float = _LOAD_TIMEOUT) -> bool:
    """Wait until *model* is actually in Studio's ``loaded`` list.

    Idle strikes end it early: if Studio reports neither a load in flight nor anything
    resident for several consecutive checks, the load died rather than being slow. One idle
    reading would race a just-accepted load that has not been recorded yet.
    """
    end = time.monotonic() + deadline_s
    idle = 0
    while time.monotonic() < end:
        loaded, loading = _inference_state(root, key)
        if model in loaded:
            return True
        idle = idle + 1 if (not loading and not loaded) else 0
        if idle >= 6:
            return False
        time.sleep(1.5)
    return False


def _wait_resident_download(root: str, key: str, model: str,
                            deadline_s: float = 120.0) -> bool:
    """Wait for Studio to notice freshly downloaded weights.

    Its model inventory is cached, so a completed download is briefly invisible and loading
    straight away fails. Invalidate the same cache the chip reads and poll.
    """
    global _INVENTORY_AT, _INVENTORY_CACHE, _INVENTORY_ROOT
    end = time.monotonic() + deadline_s
    while time.monotonic() < end:
        _INVENTORY_AT = 0.0
        _INVENTORY_ROOT = ""
        # Replace the list rather than clear() it in place: a /status poll may be iterating
        # the previous list on another thread, and clearing it would drop that poll's rows.
        _INVENTORY_CACHE = []
        if _is_local(root, key, model):
            return True
        time.sleep(3.0)
    return False


def _load_worker(root: str, key: str, model: str, allow_start: bool,
                 allow_download: bool = False, require_local: bool = False) -> None:
    """Start the backend if needed, then load *model*. Runs off the request thread.

    Both halves of this are slow -- booting Studio takes tens of seconds and pulling a large
    GGUF into VRAM takes minutes -- so the route returns immediately and the chip watches
    ``/status`` for ``busy.phase`` instead of holding an HTTP request open.
    """
    try:
        if not _health_ok(root, key):
            if not allow_start:
                _set_busy(loading=False, phase="error",
                          error="backend is not running and autostart is off")
                return
            _set_busy(phase="starting")
            # Prefer the visible desktop app (minimized, no focus steal) so the chip's
            # Load lands where the user can see it -- same rule as warm-on-pick. The
            # headless --api-only backend is only the fallback for installs that do
            # not have the desktop app at all.
            launcher = _launcher()
            parsed = urllib.parse.urlparse(root)
            # The port is the one Hermes will talk to. Reading it off the launcher module
            # added an attribute lookup that could fail; the URL is the actual source of truth.
            port = _root_port(root)
            # Never spawn a duplicate: something may already hold the port and be booting,
            # and Studio's --api-only does not abort on an existing instance -- it silently
            # binds 8889 and Hermes never talks to it.
            if not launcher.port_open(parsed.hostname or "127.0.0.1", port):
                desktop_app = launcher.find_desktop_app()
                if desktop_app:
                    ok, err = launcher.spawn_desktop_minimized(desktop_app)
                else:
                    home = _studio_home()
                    if home is None:
                        _set_busy(loading=False, phase="error",
                                  error="could not find the Unsloth Studio install")
                        return
                    ok, err = launcher.spawn_server(home, port)
                if not ok:
                    _set_busy(loading=False, phase="error", error=f"could not start: {err}")
                    return
            _set_busy(phase="waiting")
            if not _wait_health(root, key):
                _set_busy(loading=False, phase="error",
                          error="the backend did not come up in time")
                return

        # Weights absent is a first-class phase, not a "load" that appears to hang for half an
        # hour. Studio reports per-repo progress, so the chip can show real numbers.
        if allow_download and not _is_local(root, key, model):
            _set_busy(phase="choosing")
            quant, size, have = _pick_variant(root, key, model)
            if not quant:
                _set_busy(loading=False, phase="error",
                          error="no downloadable variant found for this model")
                return
            if not have:
                free = _disk_free(_studio_home() or Path.home())
                if size and free and size > free:
                    _set_busy(loading=False, phase="error",
                              error=f"not enough disk: {size / 1e9:.1f} GB needed, "
                                    f"{free / 1e9:.1f} GB free")
                    return
                _set_busy(phase="downloading",
                          download={"quant": quant, "bytes": 0, "total": size, "percent": 0.0})
                ok, err = _start_download(root, key, model, quant)
                if not ok:
                    _set_busy(loading=False, phase="error", error=err, download={})
                    return
                deadline = time.time() + _DOWNLOAD_DEADLINE_S
                while time.time() < deadline:
                    d = _download_state(root, key, model, quant)
                    d["quant"] = quant
                    _set_busy(download=d)
                    if d["complete"]:
                        break
                    if d["state"] == "error" and d["error"]:
                        _set_busy(loading=False, phase="error",
                                  error=str(d["error"])[:200], download={})
                        return
                    time.sleep(2.0)
                else:
                    _set_busy(loading=False, phase="error",
                              error="the download did not finish in time", download={})
                    return
            else:
                # The chosen variant is already complete on disk; Studio just did not report
                # it in _is_local yet. Wait for Studio to see the weights -- never show a 0%
                # "downloading" progress line for a finished file.
                _set_busy(phase="waiting-resident", download={})
            if not _wait_resident_download(root, key, model):
                _set_busy(loading=False, phase="error",
                          error="the download finished but Studio does not see the weights",
                          download={})
                return
            _set_busy(download={})

        # An automatic warm (main model selected in Hermes) must never turn a load into a
        # multi-GB download. The route refuses non-local models while Studio is up; this is
        # the same refusal for the warm path, where Studio may only have just been started.
        if require_local and not _is_local(root, key, model):
            _set_busy(loading=False, phase="error",
                      error=f"{model} is not on disk — download it in Studio or click Load "
                            f"in the Unsloth chip to fetch it.")
            return

        _set_busy(phase="loading")
        # The Studio settings for a model are stored PER VARIANT (key "<repo>:<quant>"), and are
        # applied only when the request names that variant. Loading with model_path alone fell
        # through to defaults: measured 8192 context for a model saved at 512000 -- the "context
        # was too short" failure -- and 211 s to load instead of 92 s.
        #
        # No plugin-side override of any value: the variant is named so Studio can find the
        # user's own settings, and nothing else is supplied. A context under Hermes's 64k floor
        # is reported afterwards rather than silently replaced.
        load_body: dict = {"model_path": model, "use_saved_settings": True}
        load_variant = _pick_variant(root, key, model)[0]
        if load_variant:
            load_body["gguf_variant"] = load_variant
        _set_busy(target=model, load_variant=load_variant)
        body = json.dumps(load_body).encode("utf-8")
        req = urllib.request.Request(
            f"{root}/api/inference/load", data=body, method="POST",
            headers={"Content-Type": "application/json", "Accept": "application/json"})
        if key:
            req.add_header("Authorization", f"Bearer {key}")
        try:
            with urllib.request.urlopen(req, timeout=_LOAD_TIMEOUT) as resp:
                if not (200 <= resp.status < 300):
                    _set_busy(loading=False, phase="error",
                              error=f"load returned {resp.status}")
                    return
        except urllib.error.HTTPError as exc:
            try:
                exc.close()
            except Exception:  # health: allow BLE001
                pass
            _set_busy(loading=False, phase="error", error=f"load refused ({exc.code})")
            return
        except Exception as exc:  # health: allow BLE001
            _set_busy(loading=False, phase="error", error=f"{type(exc).__name__}")
            return

        # A 200 only means Studio ACCEPTED the load. Reporting done here was wrong: measured
        # live, the endpoint answered in ~2 s while Studio still had
        # ``"loading": ["AtomicChat/Inkling-2-Mini-Uncensored-GGUF"]`` and ``loaded: []``.
        # Done means resident, so wait for the model to actually appear.
        _set_busy(phase="waiting-resident")
        if not _wait_resident(root, key, model):
            _set_busy(loading=False, phase="error",
                      error="the load was accepted but the model never became resident")
            return
        # Hermes refuses a model under 64k context, so a smaller saved setting is worth saying
        # out loud instead of showing a green "loaded" and failing on the first turn.
        loaded, _loading = _inference_state(root, key)
        ctx = 0
        if model in loaded:
            status = _json(f"{root}/api/inference/status", key, 10.0)
            try:
                ctx = int(status.get("context_length") or 0) if isinstance(status, dict) else 0
            except Exception:  # health: allow BLE001
                ctx = 0
        warning = ""
        if ctx and ctx < 64000:
            warning = (f"loaded with {ctx} context from its saved settings — Hermes needs at "
                       f"least 64000, so turns will fail. Raise the context for this model in "
                       f"Studio.")
        _set_busy(loading=False, phase="done", error="", warning=warning)
    except Exception as exc:  # health: allow BLE001
        _set_busy(loading=False, phase="error", error=f"{type(exc).__name__}: {exc}"[:200])


@router.post("/load")
def load_model_route(payload: dict) -> Any:
    """Load a chosen catalogue model, starting the backend first if needed.

    Two things this exists for. Studio answers ``/v1/chat/completions`` with 404 while
    nothing is resident, so a backend this plugin started 404s every turn until a model is
    loaded. And the user should be able to go from "Unsloth is not even running" to "my
    model is resident" with one click. The start prefers the visible desktop app
    (minimized, no focus steal) so the model lands where the user can see it; the
    headless ``--api-only`` backend is only the fallback when the desktop app is not
    installed.

    Loading stays a deliberate action -- grabbing VRAM on a guess is the user's call -- but
    it is additive and safe even when the desktop app owns the backend, so there is no
    ownership guard here. Unload is the destructive one and keeps its guard.
    """
    settings = _settings()
    root = _api_root(str(settings["base_url"]))
    key = _api_key(str(settings["key_env"]))

    model = str(payload.get("model") or "").strip()
    studio_up = _health_ok(root, key)
    resident = _loaded_models(root, key) if studio_up else []
    if not model:
        model = _default_model(root, key)
    if not model:
        return JSONResponse(status_code=400,
                            content={"ok": False, "error": "no model given and none configured"})

    known = [entry["id"] for entry in _catalogue(root, key, resident, studio_up)]
    if known and model not in known:
        return JSONResponse(
            status_code=400,
            content={"ok": False, "error": f"{model} is not in the catalog",
                     "models": known})

    # Residency is authoritative: a loaded model is on disk even if Studio's cached-path
    # endpoint is having a bad day. Check it before the on-disk probe so clicking Load on
    # the resident row never reports "not on disk".
    if model in resident:
        return {"ok": True, "loaded": model, "note": "already loaded"}

    # Studio will happily accept a load for a model whose weights are missing and turn it
    # into a multi-gigabyte download that holds its inference lock for tens of minutes --
    # observed live: a 27-minute "load" with flat VRAM and no local files. Say so instead.
    if not _is_local(root, key, model):
        # Nothing on disk. Say so: the alternative is a "load" that spends tens of minutes
        # downloading and holds Studio's inference lock, which is what was reported as a freeze.
        if not _as_bool(payload.get("download"), False):
            return JSONResponse(
                status_code=409,
                content={"ok": False,
                         "error": f"{model} is not on disk — its weights would have to be "
                                  "downloaded first. Download it in Studio, or send "
                                  "{\"download\": true} to fetch it here."})

    with _BUSY_LOCK:
        if _BUSY["loading"]:
            # Copy the dict rather than calling _busy_snapshot(): that helper takes this
            # same lock, and a plain Lock is not reentrant, so calling it here deadlocked
            # the route thread on the second click.
            busy_now = dict(_BUSY)
        else:
            busy_now = None
            _BUSY.update(loading=True, phase="starting", target=model,
                         since=time.time(), error="", warning="", download={},
                         load_variant="")
    if busy_now is not None:
        return JSONResponse(
            status_code=409,
            content={"ok": False, "error": f"already loading {busy_now['target']}",
                     "busy": busy_now})

    allow_start = _as_bool(payload.get("start"), bool(settings["autostart"]))
    allow_download = _as_bool(payload.get("download"), False)
    try:
        threading.Thread(target=_load_worker,
                         args=(root, key, model, allow_start, allow_download),
                         name="unsloth-load", daemon=True).start()
    except Exception as exc:  # health: allow BLE001
        logger.warning("unsloth-lifecycle: could not start load worker", exc_info=True)
        _set_busy(loading=False, phase="error",
                  error=f"could not start load worker: {type(exc).__name__}")
        return JSONResponse(status_code=500,
                            content={"ok": False, "error": "could not start load worker"})
    return {"ok": True, "accepted": True, "target": model, "download": allow_download,
            # A resident model is not the test: a live backend with the WRONG model loaded
            # needs a swap, not a start. Observed live -- this reported True while the
            # backend was up and healthy.
            "starting_backend": not _health_ok(root, key) and allow_start}


@router.post("/settings")
def settings_write(payload: dict) -> Any:
    """Persist the chip's toggles to the override file the agent reads.

    Deliberately NOT written to config.yaml. ``save_plugin_setting`` would be the canonical
    writer, but Hermes' config lock is a process-local RLock, and the agent half also
    writes config.yaml (the catalog sync) from a different process — two read-modify-write
    cycles that could each drop the other's change. One writer per file removes the race
    entirely, and the agent merges this file over the config defaults.
    """
    global _SETTINGS_CACHE, _SETTINGS_AT
    keys = [k for k in _TOGGLE_KEYS if k in payload]
    if not keys:
        return JSONResponse(status_code=400, content={"ok": False, "error": "nothing to set"})

    path = _PLUGIN_DIR / _OVERRIDE_NAME
    try:
        with _OVERRIDE_LOCK:
            current = _read_json_file(path)
            written = {}
            for key in keys:
                written[key] = _as_bool(payload[key], current.get(key, True))
                current[key] = written[key]
            _write_json_atomic(path, current)
            # A write must be visible to the very next /status, so drop the memo.
            _SETTINGS_CACHE, _SETTINGS_AT = None, 0.0
    except PermissionError as exc:
        return JSONResponse(status_code=403, content={"ok": False, "error": str(exc)})
    except Exception as exc:  # health: allow BLE001
        return JSONResponse(status_code=500, content={"ok": False, "error": type(exc).__name__})
    return {"ok": True, **written}


# ── warm on select ──────────────────────────────────────────────────────────
#
# Hermes exposes no "model selected" plugin hook, so the selection is read from its
# canonical record, config.yaml. One stat per second is the whole cost; the file is only
# parsed when its (mtime, size) changes, and Studio is only touched when the main model
# assignment changes to an Unsloth model. Only the main model slot is a selection: the
# picked ``model.default`` (what Hermes sends the turn to) is the warm target. The provider
# pin and Studio's resident model are never used to pick the target -- a different resident
# model is replaced by the pick for main. The first assignment seen after start is the
# baseline, so a plain Hermes boot still never starts Studio (v1.16.4 contract); only a
# CHANGE warms.

_WARM_WATCH_S = 1.0
_WARM_COOLDOWN_S = 240.0
_WARM_STAMP = "warm_on_select.json"


def _clear_warm_stamp(model: str) -> None:
    """Drop the warm cooldown stamp after a failed attempt for *model*.

    The cooldown exists to absorb one config write seen twice. Leaving it in place after a
    failed warm (bad settings, Studio refusing the load) suppressed a retry on the same
    pick for four minutes even after the user fixed the cause.
    """
    try:
        stamp = _read_cache(_WARM_STAMP)
        if isinstance(stamp, dict) and stamp.get("target") == model:
            _cache_file(_WARM_STAMP).unlink(missing_ok=True)
    except Exception:  # health: allow BLE001
        pass
_WARM_WATCH_LOCK = threading.Lock()
_WARM_WATCH_STARTED = False
_WARM_PENDING: dict = {}
_WARM_SELF = sys.modules.get(__name__)
_WARM_RELEASE_LOCK = threading.Lock()
_WARM_RELEASE = {"at": 0.0, "seq": 0}


def _write_warm_release() -> None:
    """Signal (from the agent half) that a session picked an Unsloth model.

    The picker's model list is rebuilt from the synced provider catalog on every open,
    and a pick only lands in a live session's in-memory ``model_override`` -- Hermes
    persists no pick event a plugin can watch. So the agent half, which does see the
    pick (``pre_api_request`` carries the picked model), writes this one-line stamp;
    the watcher re-reads the config on the next tick and arms the same warm/queue
    path as a main-slot pick. The config is re-read rather than passed across
    because the session's pick and the main slot are separate records: whichever one
    the config actually holds for the Unsloth provider wins, so the warm target is
    always what Hermes serves next, never a stale in-memory pick.
    """
    global _WARM_RELEASE
    with _WARM_RELEASE_LOCK:
        _WARM_RELEASE["at"] = time.time()
        _WARM_RELEASE["seq"] = int(_WARM_RELEASE.get("seq") or 0) + 1


def _warm_release() -> tuple:
    """``(at, seq)`` of the last session-pick signal, for the watcher loop."""
    with _WARM_RELEASE_LOCK:
        return (float(_WARM_RELEASE.get("at") or 0.0),
                int(_WARM_RELEASE.get("seq") or 0))


def _config_path() -> Path:
    try:
        from hermes_cli.config import get_config_path

        return Path(get_config_path())
    except Exception:  # health: allow BLE001
        return _hermes_home() / "config.yaml"


def _parse_config_file(path: Path) -> dict:
    """The small read the watcher pays only when config.yaml actually changed.

    Deliberately not ``load_config_readonly``: that costs ~0.9 s and this thread may run
    while the gateway is busy serving requests. The same yaml fallback ``_unsloth_provider``
    already uses is enough for the keys read here.
    """
    try:
        import yaml

        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:  # health: allow BLE001
        return {}


def _provider_matches_config(provider: str, base_url: str, target: str, target_url: str) -> bool:
    """Slug or endpoint match, same rule as the agent half's ``_provider_matches``."""
    if (provider or "").strip().lower() == target.lower():
        return True
    try:
        a = urllib.parse.urlparse((base_url or "").strip())
        b = urllib.parse.urlparse(target_url.strip())
        if not (a.hostname and b.hostname):
            return False
        loopback = {"127.0.0.1", "0.0.0.0", "localhost", "::1"}
        ha, hb = a.hostname.lower(), b.hostname.lower()
        same_host = ha == hb or (ha in loopback and hb in loopback)
        port_a = a.port or (443 if (a.scheme or "").lower() == "https" else 80)
        port_b = b.port or (443 if (b.scheme or "").lower() == "https" else 80)
        return same_host and port_a == port_b
    except Exception:  # health: allow BLE001
        return False


def _warm_selection(cfg: dict) -> tuple:
    """``(assignment_key, target_model, settings)`` from a parsed config.

    ``target_model`` is the model Hermes will actually send turns to -- the main model
    slot's ``model.default`` -- and is non-empty only when that slot resolves to the
    Unsloth provider (by slug or by endpoint). The provider pin (``providers.<slug>.model``)
    and whatever Studio last loaded are deliberately NOT consulted: selecting a local model
    for the provider while another model is main must not warm anything, and a pick for
    main must never be replaced by the last resident model.
    """
    settings = {"provider": "unsloth", "base_url": _DEFAULT_BASE_URL,
                "key_env": _DEFAULT_KEY_ENV, "autostart": True}
    try:
        entry = ((cfg.get("plugins") or {}).get("entries") or {}).get(_PLUGIN_ID) or {}
        user = entry.get("settings") if isinstance(entry, dict) else None
        explicit_endpoint = False
        explicit_key = False
        if isinstance(user, dict):
            for key in ("provider", "base_url", "key_env"):
                if user.get(key):
                    text = str(user[key]).strip()
                    if text:
                        settings[key] = text
                        if key == "base_url":
                            explicit_endpoint = True
                        elif key == "key_env":
                            explicit_key = True
            if "autostart" in user:
                settings["autostart"] = _as_bool(user["autostart"], True)
        override = _read_json_file(_PLUGIN_DIR / _OVERRIDE_NAME)
        if "autostart" in override:
            settings["autostart"] = _as_bool(override["autostart"], settings["autostart"])
        providers = cfg.get("providers") if isinstance(cfg.get("providers"), dict) else {}
        prov = providers.get(settings["provider"])
        if not isinstance(prov, dict):
            prov = {}
        if prov:
            if not explicit_endpoint:
                text = str(prov.get("base_url") or settings["base_url"]).strip()
                settings["base_url"] = text or settings["base_url"]
            if not explicit_key:
                text = str(prov.get("key_env") or settings["key_env"]).strip()
                settings["key_env"] = text or settings["key_env"]
        model_cfg = cfg.get("model") if isinstance(cfg.get("model"), dict) else {}
        m_provider = str(model_cfg.get("provider") or "").strip()
        m_default = str(model_cfg.get("default") or "").strip()
        m_base = str(model_cfg.get("base_url") or "").strip()
        # Only the main model slot counts as "picked for main". A change to the provider's
        # own pin is not a main selection and must not warm anything.
        assignment = (m_provider.lower(), m_default, m_base)
        target = ""
        if _provider_matches_config(m_provider, m_base or str(prov.get("base_url") or ""),
                                    settings["provider"], settings["base_url"]):
            target = m_default
        return assignment, target, settings
    except Exception:  # health: allow BLE001
        return (None, "", settings)


def _warm_now(model: str, settings: dict) -> None:
    """Load *model* for a selection, asynchronously, and never download its weights.

    *model* is always the main-model pick from ``config.yaml``. Studio's resident/loading
    state is consulted only to avoid redundant work: if a DIFFERENT model is resident or
    loading, the picked model is still loaded (it replaces the last one), and if a load of
    an older pick is running the new pick is queued and warmed as soon as it settles.
    """
    try:
        root = _api_root(str(settings["base_url"]))
        # A caller that already resolved the key (the prompt hook) passes it directly.
        # Looking it up again from an empty key_env would miss the credential.
        key = str(settings.get("_api_key") or "") or _api_key(str(settings["key_env"]))
        now = time.time()
        studio_up = _health_ok(root, key)
        loaded, loading = _inference_state(root, key) if studio_up else ([], [])
        if studio_up and (model in loaded or model in loading):
            _WARM_PENDING.clear()
            return
        # Picker/main-slot selections load into the visible Studio app so it can
        # see the model -- never headless. If Studio is not running, cold-start the
        # desktop app (minimized, no focus steal) and wait for it to become healthy.
        allow_start = True
        if not studio_up:
            logger.info("unsloth-lifecycle: Studio not running; cold-starting desktop app "
                        "minimized to warm %s", model)
            _set_busy(phase="starting")
            # Try to launch the desktop app minimized.
            try:
                launcher = _launcher()
                desktop_app = launcher.find_desktop_app()
                if desktop_app:
                    ok, err = launcher.spawn_desktop_minimized(desktop_app)
                    if not ok:
                        logger.warning("unsloth-lifecycle: could not launch desktop app: %s", err)
                        _set_busy(loading=False, phase="error",
                                  error=f"could not start Studio: {err}")
                        return
                else:
                    logger.warning("unsloth-lifecycle: desktop app not found; "
                                   "cannot cold-start Studio")
                    _set_busy(loading=False, phase="error",
                              error="Unsloth Studio desktop app not found")
                    return
            except Exception as exc:  # health: allow BLE001
                logger.warning("unsloth-lifecycle: desktop app launch failed: %s", exc)
                _set_busy(loading=False, phase="error",
                          error=f"could not start Studio: {type(exc).__name__}")
                return
            # Wait for Studio to become healthy (desktop app takes 10-30s to start).
            if not _wait_health(root, key, deadline_s=60.0):
                logger.warning("unsloth-lifecycle: Studio did not become healthy after "
                               "desktop app launch")
                _set_busy(loading=False, phase="error",
                          error="Studio did not start in time")
                return
            logger.info("unsloth-lifecycle: Studio is now healthy; proceeding with warm")
        if studio_up and loading and model not in loading:
            # Studio is busy loading another model (started from the GUI or a previous
            # request). Sending a second /load now would collide with that load; keep the
            # pick queued and let the watcher warm it once Studio has settled.
            if _WARM_PENDING.get("target") != model:
                logger.info(
                    "unsloth-lifecycle: %s picked for main while Studio is loading %s; "
                    "will warm the pick next", model, ", ".join(loading))
            _WARM_PENDING.update(target=model, settings=dict(settings))
            return
        stamp = _read_cache(_WARM_STAMP)
        stamp_at = stamp.get("at") if isinstance(stamp, dict) else None
        same_recent = (isinstance(stamp_at, (int, float))
                       and stamp.get("target") == model
                       and (now - float(stamp_at)) < _WARM_COOLDOWN_S)
        # Deduplicate only the identical event with an empty Studio (two gateway processes or
        # a module remount seeing one write). A different resident/loading model is a real
        # switch, so the cooldown must never swallow it -- that would leave the last model
        # resident instead of the pick for main.
        if same_recent and not loaded and not loading:
            _WARM_PENDING.clear()
            return
        with _BUSY_LOCK:
            if _BUSY.get("loading"):
                if _BUSY.get("target") == model:
                    return
                _WARM_PENDING.update(target=model, settings=dict(settings))
                logger.info(
                    "unsloth-lifecycle: %s picked for main while %s is loading; will warm the pick next",
                    model, _BUSY.get("target"))
                return
            _WARM_PENDING.clear()
            _BUSY.update(loading=True, phase="starting", target=model, since=now, error="",
                         download={}, warning="", load_variant="")
        _write_cache(_WARM_STAMP, {"target": model, "at": now})
        try:
            threading.Thread(target=_load_worker,
                             args=(root, key, model, allow_start, False, True),
                             name="unsloth-warm", daemon=True).start()
        except Exception as exc:  # health: allow BLE001
            logger.warning("unsloth-lifecycle: could not start warm worker", exc_info=True)
            _WARM_PENDING.clear()
            _set_busy(loading=False, phase="error",
                      error=f"could not start warm worker: {type(exc).__name__}")
            return
        logger.info("unsloth-lifecycle: Unsloth main model %s picked -> warming %s (resident: %s)",
                    model, model, ", ".join(loaded) or "none")
    except Exception:  # health: allow BLE001 -- a selection must never disturb the gateway
        logger.debug("unsloth-lifecycle: warm on select failed", exc_info=True)


def _warm_watch_loop() -> None:
    path = _config_path()
    last_sig = None
    assignment = None
    picked = ""
    release_at = 0.0
    release_seq = 0
    while True:
        try:
            if sys.modules.get(__name__) is not _WARM_SELF:
                return  # module remounted: these globals are stale
            try:
                st = path.stat()
                sig = (st.st_mtime_ns, st.st_size)
            except OSError:
                rel_at, rel_seq = _warm_release()
                # A session picked an Unsloth model: it rides in as a per-session
                # override and never writes config.yaml, so the stat below would
                # see no change. Re-baseline so the next config read arms the
                # same warm/queue path as a main-slot pick.
                if rel_seq > release_seq:
                    release_at, release_seq = rel_at, rel_seq
                    last_sig = None
                    picked = ""
                time.sleep(_WARM_WATCH_S)
                continue
            if sig != last_sig:
                cfg = _parse_config_file(path)
                if not cfg:
                    last_sig = None  # mid-write or unreadable: retry next second
                else:
                    last_sig = sig
                    new_assignment, target, settings = _warm_selection(cfg)
                    if new_assignment is not None:
                        if assignment is None:
                            assignment = new_assignment  # baseline: never warm on boot
                            picked = target
                        elif new_assignment != assignment:
                            assignment = new_assignment
                            picked = target
                            _WARM_PENDING.clear()
                            if target:
                                _warm_now(target, settings)
                        elif target != picked:
                            picked = target
            # A session pick re-reads the config on its own release tick; if the main
            # slot meanwhile moved away from the provider, a pick queued while it was
            # on Unsloth must not outlive that switch.
            rel_at, rel_seq = _warm_release()
            if rel_seq > release_seq:
                release_at, release_seq = rel_at, rel_seq
                queued = str(_WARM_PENDING.get("target") or "")
                if queued and queued != picked:
                    _WARM_PENDING.clear()
            # If a pick arrived while an older model was still loading, warm the pick as soon
            # as that load settles -- the model chosen for main wins over the last load.
            queued = str(_WARM_PENDING.get("target") or "")
            if queued and queued != picked:
                _WARM_PENDING.clear()
            elif queued and not _BUSY.get("loading"):
                queued_settings = dict(_WARM_PENDING.get("settings") or {})
                _warm_now(queued, queued_settings)
                # _warm_now re-queues the pick when Studio is still settling an external
                # load; keep it then. If it consumed or rejected the entry, drop it.
                if _WARM_PENDING.get("target") != queued:
                    _WARM_PENDING.clear()
            time.sleep(_WARM_WATCH_S)
        except Exception:  # health: allow BLE001
            logger.debug("unsloth-lifecycle: warm watcher iteration failed", exc_info=True)
            time.sleep(_WARM_WATCH_S)


def _start_warm_watcher() -> None:
    global _WARM_WATCH_STARTED
    with _WARM_WATCH_LOCK:
        if _WARM_WATCH_STARTED:
            return
        _WARM_WATCH_STARTED = True
    try:
        threading.Thread(target=_warm_watch_loop, name="unsloth-warm-watch",
                         daemon=True).start()
    except Exception:  # health: allow BLE001
        with _WARM_WATCH_LOCK:
            _WARM_WATCH_STARTED = False
        logger.debug("unsloth-lifecycle: could not start warm watcher", exc_info=True)


# ── picker selection watch (state.db) ──────────────────────────────────────
#
# The Hermes picker writes the session's new model to state.db AT SELECTION
# TIME (session.mutate -> update_session_model -> "UPDATE sessions SET
# model = ?"). The config.yaml watcher above only sees the MAIN slot, and
# pre_api_request only fires on the first prompt -- so a per-session picker
# pick was invisible until the user sent a message. state.db is WAL (a
# read-only reader never blocks the gateway), the sessions table is small and
# indexed, and a read costs ~0.1 ms, so a read-only poll closes the gap: the
# instant a session's model changes to an id the Unsloth catalog serves, warm
# it -- no prompt required.
#
# Conservative by design:
#   * only CHANGES are reacted to -- the first poll is a silent baseline, so
#     stale sessions never warm on dashboard boot;
#   * only ids the synced provider catalog actually serves are warmed, so a
#     lookalike id on another provider never grabs VRAM;
#   * _warm_now dedupes against the config watcher and the prompt path
#     (cooldown stamp, already-resident check, busy check), so overlaps are
#     harmless.
# This is an acceleration, not the only path: if the dashboard is not running,
# the first-prompt _schedule_prompt_load still warms the pick.

_PICKER_WATCH_S = 1.5
_PICKER_SELF = sys.modules.get(__name__)
_picker_seen: dict = {}
_picker_seen_lock = threading.Lock()
_PICKER_WATCH_LOCK = threading.Lock()
_PICKER_WATCH_STARTED = False


def _state_db_path() -> Path:
    return _hermes_home() / "state.db"


def _unsloth_served_ids() -> set:
    """Model ids the Unsloth provider currently serves (the synced catalog)."""
    try:
        return set(_declared_model_ids(_unsloth_provider()))
    except Exception:  # health: allow BLE001
        return set()


def _read_session_models():
    """``{session_id: model}`` from state.db, read-only. None when unavailable.

    Read-only WAL connection: never blocks or contends with the gateway's
    writes. Any DB problem (missing file, lock, schema drift) yields None and
    the tick is skipped rather than raising.
    """
    db = _state_db_path()
    if not db.is_file():
        return None
    try:
        import sqlite3

        con = sqlite3.connect(f"file:{db}?mode=ro", uri=True, timeout=1.0)
        try:
            rows = con.execute("SELECT id, model FROM sessions").fetchall()
        finally:
            con.close()
    except Exception:  # health: allow BLE001
        return None
    return {str(r[0]): str(r[1] or "") for r in rows if r and r[0]}


def _picker_tick(seen: dict, current, served: set):
    """One watcher tick, pure (no I/O, no warming). Returns ``(targets, next_seen)``.

    ``current`` is ``{session_id: model}`` from state.db (None when the DB is
    unavailable -- the tick is then a no-op). The FIRST tick with an empty
    ``seen`` is a silent baseline: it records the current models and warms
    nothing, so stale sessions never grab VRAM on dashboard boot. After that,
    only sessions whose model CHANGED to an id in ``served`` are warmed.
    """
    if current is None:
        return [], seen
    if not seen:
        return [], dict(current)  # baseline
    changed = [m for sid, m in current.items() if seen.get(sid) != m]
    targets = [m for m in changed if m and m in served] if served else []
    return targets, dict(current)


def _picker_watch_loop() -> None:
    while True:
        try:
            if sys.modules.get(__name__) is not _PICKER_SELF:
                return  # module remounted: these globals are stale
            current = _read_session_models()
            served = _unsloth_served_ids()
            with _picker_seen_lock:
                targets, next_seen = _picker_tick(_picker_seen, current, served)
                _picker_seen.clear()
                _picker_seen.update(next_seen)
            for model in targets:
                settings = _settings()
                logger.info("unsloth-lifecycle: picker selection -> warming %s", model)
                _warm_now(model, {
                    "base_url": settings.get("base_url"),
                    "key_env": settings.get("key_env"),
                    "autostart": settings.get("autostart", True),
                })
            time.sleep(_PICKER_WATCH_S)
        except Exception:  # health: allow BLE001
            logger.debug("unsloth-lifecycle: picker watch iteration failed", exc_info=True)
            time.sleep(_PICKER_WATCH_S)


def _start_picker_watcher() -> None:
    global _PICKER_WATCH_STARTED
    with _PICKER_WATCH_LOCK:
        if _PICKER_WATCH_STARTED:
            return
        _PICKER_WATCH_STARTED = True
    try:
        threading.Thread(target=_picker_watch_loop, name="unsloth-picker-watch",
                         daemon=True).start()
    except Exception:  # health: allow BLE001
        with _PICKER_WATCH_LOCK:
            _PICKER_WATCH_STARTED = False
        logger.debug("unsloth-lifecycle: could not start picker watcher", exc_info=True)


_start_warm_watcher()
_start_picker_watcher()
