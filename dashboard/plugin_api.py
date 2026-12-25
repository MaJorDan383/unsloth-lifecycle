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

Deliberately no /load here: loading a model is Studio's business and the agent
half already does it on demand.
"""

from __future__ import annotations

import importlib.util
import json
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
    """Temp + os.replace, so the agent never reads a half-written file."""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)


# ── config / endpoint resolution ────────────────────────────────────────────


_SETTINGS_CACHE: dict | None = None
_SETTINGS_AT = 0.0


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
        if isinstance(user, dict):
            for key in ("provider", "base_url", "key_env"):
                if user.get(key):
                    out[key] = str(user[key])
            if "unload_on_switch" in user:
                out["unload_on_switch"] = _as_bool(user["unload_on_switch"], True)
            if "autostart" in user:
                out["autostart"] = _as_bool(user["autostart"], True)
            if user.get("studio_home"):
                out["studio_home"] = str(user["studio_home"])
        override = _read_json_file(_PLUGIN_DIR / _OVERRIDE_NAME)
        for flag in ("unload_on_switch", "autostart"):
            if flag in override:
                out[flag] = _as_bool(override[flag], out[flag])
        # The provider block wins for the endpoint, matching the agent half.
        prov = (cfg.get("providers") or {}).get(out["provider"]) or {}
        if isinstance(prov, dict):
            out["base_url"] = str(prov.get("base_url") or out["base_url"])
            out["key_env"] = str(prov.get("key_env") or out["key_env"])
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
    """Provider ``base_url`` minus its OpenAI suffix (``/v1``): control routes live on the root."""
    url = (base_url or "").strip().rstrip("/")
    for suffix in ("/v1/chat/completions", "/v1", "/api"):
        if url.lower().endswith(suffix):
            return url[: -len(suffix)]
    return url


def _api_key(key_env: str) -> str:
    val = (os.environ.get(key_env) or "").strip()
    if val:
        return val
    try:
        home = Path(os.environ.get("HERMES_HOME") or (Path.home() / ".hermes"))
        env_path = home / ".env"
        if env_path.is_file():
            for line in env_path.read_text(encoding="utf-8", errors="replace").splitlines():
                line = line.strip()
                if line.startswith(f"{key_env}="):
                    return line.split("=", 1)[1].strip().strip('"').strip("'")
    except Exception:  # health: allow BLE001
        pass
    return ""


# ── studio probing ──────────────────────────────────────────────────────────


def _get(url: str, key: str, timeout: float = _PROBE_TIMEOUT) -> tuple[int, bytes]:
    req = urllib.request.Request(url, headers={"Accept": "application/json"})
    if key:
        req.add_header("Authorization", f"Bearer {key}")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, resp.read()
    except urllib.error.HTTPError as exc:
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
    loaded = [m for m in (data.get("loaded") or []) if isinstance(m, str) and m.strip()]
    if not loaded:
        # ``loaded`` is authoritative; ``active_model`` is only a fallback for a build
        # that reports it alone (see the agent half).
        active = str(data.get("active_model") or "").strip()
        if active:
            loaded = [active]
    loading = [m for m in (data.get("loading") or []) if isinstance(m, str) and m.strip()]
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
def _inventory(root: str, key: str) -> list:
    """Studio's local model inventory (cached), or the last good copy on failure."""
    global _INVENTORY_CACHE, _INVENTORY_AT
    now = time.monotonic()
    if _INVENTORY_AT and (now - _INVENTORY_AT) < _INVENTORY_TTL_S:
        return _INVENTORY_CACHE
    data = _json(f"{root}/api/models/local", key, 2.0)
    if isinstance(data, dict):
        # Any successful answer settles the cache, including one with no "models" list: that
        # means "no models", not "unknown".
        entries = data.get("models")
        _INVENTORY_CACHE = entries if isinstance(entries, list) else []
        _INVENTORY_AT = now
    return _INVENTORY_CACHE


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
               "download": {}, "warning": ""}
_BUSY_LOCK = threading.Lock()


def _set_busy(**fields) -> None:
    with _BUSY_LOCK:
        _BUSY.update(fields)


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
    port = parsed.port or 8888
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
        "unload_on_switch": bool(settings["unload_on_switch"]),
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
            # that is already gone is exactly the requested end state.
            return {"ok": True, "unloaded": [], "app_owned": bool(app_pid),
                    "note": f"{wanted} is not resident"}
        models = [wanted]
    if not models:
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
                if resp.status == 200:
                    unloaded.append(mid)
                else:
                    failed.append({"model": mid, "status": resp.status})
        except urllib.error.HTTPError as exc:
            failed.append({"model": mid, "status": exc.code})
        except Exception as exc:  # health: allow BLE001
            failed.append({"model": mid, "error": type(exc).__name__})

    # A model listed in ``active_model`` but already gone fails to unload; that must not
    # mark the whole action failed when the resident one did free. Report honestly:
    # success if anything unloaded or nothing needed to.
    return {"ok": bool(unloaded) or not failed, "unloaded": unloaded, "failed": failed,
            "app_owned": bool(app_pid)}


_TOGGLE_KEYS = ("unload_on_switch", "autostart")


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
_CONFIG_TTL_S = 5.0


def _unsloth_provider() -> dict:
    # A config read costs ~0.9 s on this host (load_config_readonly parses the whole file).
    # /status polled every second cannot pay that, so the answer is memoized briefly.
    global _PROVIDER_CACHE, _PROVIDER_AT
    now = time.monotonic()
    if _PROVIDER_CACHE is not None and (now - _PROVIDER_AT) < _CONFIG_TTL_S:
        return dict(_PROVIDER_CACHE)

    try:
        from hermes_cli.config import load_config_readonly

        prov = ((load_config_readonly() or {}).get("providers") or {}).get("unsloth")
        if isinstance(prov, dict) and prov:
            _PROVIDER_CACHE, _PROVIDER_AT = dict(prov), now
            return prov
    except Exception:  # health: allow BLE001
        pass
    # Fallback: read the file ourselves. This is what made the menu render empty while the
    # identical call worked in every other process -- the dashboard backend could not import
    # or reach the CLI config helper, so the catalogue resolved to nothing.
    try:
        import yaml

        cfg = yaml.safe_load((_hermes_home() / "config.yaml").read_text(encoding="utf-8")) or {}
        prov = ((cfg.get("providers") or {}).get("unsloth")) or {}
        if isinstance(prov, dict):
            _PROVIDER_CACHE, _PROVIDER_AT = dict(prov), now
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
    hit = _VARIANTS_CACHE.get(repo_id)
    if hit and (now - hit[0]) < _VARIANTS_TTL_S:
        return hit[1]
    url = f"{root}/api/hub/gguf-variants?repo_id=" + urllib.parse.quote(repo_id, safe="")
    data = _json(url, key, 30.0)
    out = []
    if isinstance(data, dict):
        for v in data.get("variants") or []:
            if isinstance(v, dict) and v.get("quant"):
                out.append(v)
    _VARIANTS_CACHE[repo_id] = (now, out)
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
            return set()
        db = Path(home) / "studio.db"
        if not db.is_file():
            return set()
        con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
        try:
            row = con.execute(
                "select value_json from app_settings where key = ?",
                ("openai_api_auto_switch_overrides",)).fetchone()
        finally:
            con.close()
        if not row:
            return set()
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
    global _INVENTORY_AT
    end = time.monotonic() + deadline_s
    while time.monotonic() < end:
        _INVENTORY_AT = 0.0
        _INVENTORY_CACHE.clear()
        if _is_local(root, key, model):
            return True
        time.sleep(3.0)
    return False


def _load_worker(root: str, key: str, model: str, allow_start: bool,
                 allow_download: bool = False) -> None:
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
            home = _studio_home()
            if home is None:
                _set_busy(loading=False, phase="error",
                          error="could not find the Unsloth Studio install")
                return
            parsed = urllib.parse.urlparse(root)
            # The port is the one Hermes will talk to. Reading it off the launcher module
            # added an attribute lookup that could fail; the URL is the actual source of truth.
            port = parsed.port or 8888
            # Never spawn a duplicate: something may already hold the port and be booting,
            # and Studio's --api-only does not abort on an existing instance -- it silently
            # binds 8889 and Hermes never talks to it.
            if not _launcher().port_open(parsed.hostname or "127.0.0.1", port):
                ok, err = _launcher().spawn_server(home, port)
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
            else:
                _set_busy(phase="downloading",
                          download={"quant": quant, "bytes": 0, "total": size, "percent": 0.0})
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
            if not _wait_resident_download(root, key, model):
                _set_busy(loading=False, phase="error",
                          error="the download finished but Studio does not see the weights",
                          download={})
                return
            _set_busy(download={})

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
                if resp.status != 200:
                    _set_busy(loading=False, phase="error",
                              error=f"load returned {resp.status}")
                    return
        except urllib.error.HTTPError as exc:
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
            status = _json(f"{root}/api/inference/status", key, 10.0) or {}
            try:
                ctx = int(status.get("context_length") or 0)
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
    """Load a chosen catalogue model, starting the backend headlessly first if needed.

    Two things this exists for. Studio answers ``/v1/chat/completions`` with 404 while
    nothing is resident, so a backend this plugin started 404s every turn until a model is
    loaded. And the user should be able to go from "Unsloth is not even running" to "my
    model is resident" with one click, without the GUI app: the spawn is ``--api-only``.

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

    if resident and resident[0] == model:
        return {"ok": True, "loaded": model, "note": "already loaded"}

    with _BUSY_LOCK:
        if _BUSY["loading"]:
            # Copy the dict rather than calling _busy_snapshot(): that helper takes this
            # same lock, and a plain Lock is not reentrant, so calling it here deadlocked
            # the route thread on the second click.
            busy_now = dict(_BUSY)
        else:
            busy_now = None
            _BUSY.update(loading=True, phase="starting", target=model,
                         since=time.time(), error="")
    if busy_now is not None:
        return JSONResponse(
            status_code=409,
            content={"ok": False, "error": f"already loading {busy_now['target']}",
                     "busy": busy_now})

    allow_start = _as_bool(payload.get("start"), bool(settings["autostart"]))
    allow_download = _as_bool(payload.get("download"), False)
    threading.Thread(target=_load_worker,
                     args=(root, key, model, allow_start, allow_download),
                     name="unsloth-load", daemon=True).start()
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
    keys = [k for k in _TOGGLE_KEYS if k in payload]
    if not keys:
        return JSONResponse(status_code=400, content={"ok": False, "error": "nothing to set"})

    path = _PLUGIN_DIR / _OVERRIDE_NAME
    try:
        current = _read_json_file(path)
        written = {}
        for key in keys:
            written[key] = _as_bool(payload[key], current.get(key, True))
            current[key] = written[key]
        _write_json_atomic(path, current)
        # A write must be visible to the very next /status, so drop the memo.
        global _SETTINGS_CACHE, _SETTINGS_AT
        _SETTINGS_CACHE, _SETTINGS_AT = None, 0.0
    except PermissionError as exc:
        return JSONResponse(status_code=403, content={"ok": False, "error": str(exc)})
    except Exception as exc:  # health: allow BLE001
        return JSONResponse(status_code=500, content={"ok": False, "error": type(exc).__name__})
    return {"ok": True, **written}
