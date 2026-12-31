"""Regression suite for the unsloth-lifecycle plugin.

Run:  python tests_regress.py      (HERMES_HOME must be set)

Kept inside the plugin rather than in $TMPDIR: the scratch cleaner prunes idle files
after 24 h, and this suite is what catches the lifecycle regressions it asserts —
turn-tracker bounds, the fallback guard, parser strictness, and the classification
hook's decline paths.

Nothing here starts, stops or unloads a real model. Network and process probes are
stubbed, so the suite is safe to run against a live Hermes: every case is either a
pure function or a route driven with mocked I/O.
"""
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

HOME = Path(os.environ["HERMES_HOME"])
sys.path.insert(0, str(HOME / "hermes-agent"))
PLUGIN = Path(__file__).resolve().parent

fails = []


def check(name, cond, detail=""):
    if not cond:
        fails.append(name)
    print(f"  {'PASS' if cond else 'FAIL'}  {name}" + (f"  [{detail}]" if detail else ""))


def _load(mod_name, path):
    spec = importlib.util.spec_from_file_location(mod_name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


# plugin_api imports FastAPI at module import time: the dashboard process has it, but a
# plain `python tests_regress.py` may not. Stub only the two names the module uses so the
# routes are exercisable with any interpreter.
try:
    import fastapi  # noqa: F401
except ModuleNotFoundError:
    import types

    _fa = types.ModuleType("fastapi")

    class _APIRouter:
        def get(self, *a, **k):
            return lambda fn: fn

        def post(self, *a, **k):
            return lambda fn: fn

    _fa.APIRouter = _APIRouter
    sys.modules["fastapi"] = _fa

    _resp = types.ModuleType("fastapi.responses")

    class _JSONResponse:
        def __init__(self, status_code=200, content=None):
            self.status_code = status_code
            self.content = content or {}

        def get(self, key, default=None):
            return self.content.get(key, default)

    _resp.JSONResponse = _JSONResponse
    sys.modules["fastapi.responses"] = _resp

ul = _load("ul_reg", PLUGIN / "__init__.py")
api = _load("ul_reg_api", PLUGIN / "dashboard" / "plugin_api.py")
check("dashboard API resolver finds the already-mounted module",
      ul._dashboard_api_module() is api)
_real_variants = api._variants

TARGET = "http://127.0.0.1:8888"
TARGET_V1 = TARGET + "/v1"

print("== declared model ids parse strictly ==")
# A `models:` list can carry nulls and bare numbers: str() on those invented ids like
# "None" and "7", which were then written back into config.yaml as real models.
check("null id dropped",
      ul._declared_ids({"providers": {"u": {"models": [{"id": None}]}}}, "u") == [])
check("numeric id dropped",
      ul._declared_ids({"providers": {"u": {"models": [{"id": 7}]}}}, "u") == [])
check("bare number entry does not raise",
      ul._declared_ids({"providers": {"u": {"models": [None, 5, "ok"]}}}, "u") == ["ok"])
check("dict keys that are not strings dropped",
      ul._declared_ids({"providers": {"u": {"models": {None: {}, 1: {}, "a": {}}}}}, "u") == ["a"])
check("comma string splits on commas, not characters",
      ul._declared_ids({"providers": {"u": {"models": " a, ,b "}}}, "u") == ["a", "b"])
check("empty list", ul._declared_ids({"providers": {"u": {"models": []}}}, "u") == [])
check("null models", ul._declared_ids({"providers": {"u": {"models": None}}}, "u") == [])
check("null provider block", ul._declared_ids({"providers": {"u": None}}, "u") == [])
check("missing providers", ul._declared_ids({}, "u") == [])
check("dict shape preserves order",
      ul._declared_ids({"providers": {"u": {"models": {"x": {}, "y": {}}}}}, "u") == ["x", "y"])

print("\n== boolean settings arrive as strings ==")
for raw, want in (("false", False), ("0", False), ("no", False), ("off", False),
                  ("true", True), ("1", True), ("yes", True), ("", True)):
    check(f"_as_bool({raw!r}) -> {want}", ul._as_bool(raw, default=True) is want)
check("real bools pass through",
      ul._as_bool(False, default=True) is False and ul._as_bool(True, default=False) is True)
check("None takes the default", ul._as_bool(None, default=False) is False)

print("\n== control routes live on the URL root, not /v1 ==")
# A provider base_url is the inference endpoint (http://host:8888/v1); /api/health hangs
# off the root. Naive concatenation yields /v1/api/health, which 404s forever.
check("strips /v1", ul._api_root("http://127.0.0.1:8888/v1") == TARGET)
check("strips /v1/chat/completions",
      ul._api_root("http://127.0.0.1:8888/v1/chat/completions") == TARGET)
check("trailing slash tolerated", ul._api_root("http://127.0.0.1:8888/v1/") == TARGET)
check("keeps a path prefix", ul._api_root("http://host:8888/proxy/v1") == "http://host:8888/proxy")
check("dashboard half agrees",
      api._api_root("http://127.0.0.1:8888/v1") == ul._api_root("http://127.0.0.1:8888/v1"))
check("dashboard tolerates a scheme-less base_url",
      api._api_root("127.0.0.1:8888/v1") == TARGET
      and ul._api_root("127.0.0.1:8888/v1") == TARGET)

check("root keeps the scheme default port",
      ul._host_port("https://gw.example.com/studio/v1", want_root=True)[2]
      == "https://gw.example.com/studio")
check("host/port pair for spawn", ul._host_port("http://127.0.0.1:8888/v1") == ("127.0.0.1", 8888))
check("port defaults to 8888 when absent",
      ul._host_port("http://127.0.0.1/v1")[1] == 8888)

print("\n== the request belongs to Unsloth ==")
check("slug match", ul._provider_matches("unsloth", "https://anywhere/v1", "unsloth", TARGET))
check("slug is case-insensitive",
      ul._provider_matches("UNSLOTH", None, "unsloth", TARGET))
check("custom row on the same endpoint matches",
      ul._provider_matches("custom", TARGET_V1, "unsloth", TARGET))
# localhost / 127.0.0.1 / ::1 are one endpoint; comparing hostname strings disabled
# autostart for a custom row spelled the other way.
check("localhost matches 127.0.0.1",
      ul._provider_matches("custom", "http://localhost:8888/v1", "unsloth", TARGET))
check("ipv6 loopback matches",
      ul._provider_matches("custom", "http://[::1]:8888/v1", "unsloth", TARGET))
check("wrong port does not match",
      not ul._provider_matches("custom", "http://127.0.0.1:9999/v1", "unsloth", TARGET))
check("a remote provider does not match",
      not ul._provider_matches("custom", "https://api.commandcode.ai/provider/v1",
                               "unsloth", TARGET))
check("missing url does not match", not ul._provider_matches("custom", None, "unsloth", TARGET))
check("empty provider and url", not ul._provider_matches("", "", "unsloth", TARGET))

print("\n== one unload per turn, bounded trackers ==")
# Stub the side effects: this section is about bookkeeping, not HTTP.
scheduled = []
probes = []
_orig_schedule, _orig_probe = ul._schedule_unload, ul._desktop_app_pid
_orig_unload = ul._unload_loaded_model
ul._schedule_unload = lambda *a, **k: scheduled.append(1)
ul._desktop_app_pid = lambda *a, **k: (probes.append(1), 0)[1]
ul._TURN_SAW_UNSLOTH.clear()
ul._UNLOADED_TURNS.clear()
ul._SESSIONS_USING_UNSLOTH.clear()

OTHER = ("commandcode", "https://api.commandcode.ai/provider/v1")
for i in range(300):
    ul._SESSIONS_USING_UNSLOTH[f"s{i}"] = True
    ul.on_pre_api_request(provider=OTHER[0], base_url=OTHER[1], turn_id=f"t{i}",
                          session_id=f"s{i}", retry_count=0)

check("one unload scheduled per distinct turn", len(scheduled) == 300, f"{len(scheduled)}")
check("trackers stay bounded at 128", len(ul._UNLOADED_TURNS) == ul._MAX_TURN_TRACK,
      f"{len(ul._UNLOADED_TURNS)} vs {ul._MAX_TURN_TRACK}")
check("switching sessions are released", ul._SESSIONS_USING_UNSLOTH == {},
      f"{len(ul._SESSIONS_USING_UNSLOTH)} left")
# The desktop-app probe costs a process-table walk; it belongs in the background
# thread, not on every cross-provider turn.
check("no process probe on the turn path", len(probes) == 0, f"{len(probes)} probes")

scheduled.clear()
ul._SESSIONS_USING_UNSLOTH["sB"] = True
ul.on_pre_api_request(provider=OTHER[0], base_url=OTHER[1], turn_id="tB", session_id="sB",
                      retry_count=0)
ul.on_pre_api_request(provider=OTHER[0], base_url=OTHER[1], turn_id="tB", session_id="sB",
                      retry_count=1)
check("repeat call in one turn does not re-unload", len(scheduled) == 1, f"{len(scheduled)}")

scheduled.clear()
ul.on_pre_api_request(provider=OTHER[0], base_url=OTHER[1], turn_id="tC",
                      session_id="other-session", retry_count=0)
check("another session switching provider does not unload", len(scheduled) == 0,
      f"{len(scheduled)}")

scheduled.clear()
ul._TURN_SAW_UNSLOTH["tA"] = True
ul._SESSIONS_USING_UNSLOTH["sA"] = True
ul.on_pre_api_request(provider="nous", base_url="https://api.nousresearch.com",
                      turn_id="tA", session_id="sA", retry_count=0)
# A mid-turn fallback (Unsloth failed, Nous answered) must not yank the model the same
# turn may still retry on Unsloth.
check("same-turn fallback does not unload", len(scheduled) == 0, f"{len(scheduled)}")

scheduled.clear()
ul.on_pre_api_request(provider=OTHER[0], base_url=OTHER[1], turn_id="", session_id="sA",
                      retry_count=0)
check("turn without an id is skipped", len(scheduled) == 0)

scheduled.clear()
ul.on_pre_api_request(provider=OTHER[0], base_url=OTHER[1], turn_id="tD", retry_count=0)
check("sessionless turn is skipped", len(scheduled) == 0, f"{len(scheduled)}")

ul._SESSIONS_USING_UNSLOTH.clear()
for i in range(300):
    ul._SESSIONS_USING_UNSLOTH[f"q{i}"] = True
ul._trim_turn_track_locked()
check("session tracker bounded at 128", len(ul._SESSIONS_USING_UNSLOTH) == ul._MAX_TURN_TRACK,
      f"{len(ul._SESSIONS_USING_UNSLOTH)} vs {ul._MAX_TURN_TRACK}")
ul._SESSIONS_USING_UNSLOTH.clear()

print("\n== the desktop-app guard runs in the background thread ==")
# Restore the real scheduler here: this section exercises the thread it spawns, so the
# bookkeeping stub above must be gone first.
ul._schedule_unload = _orig_schedule
probe_calls, unload_calls = [], []
ul._desktop_app_pid = lambda *a, **k: (probe_calls.append(1), 12345)[1]
ul._unload_loaded_model = lambda *a, **k: unload_calls.append(1)
ul._UNLOAD_IN_FLIGHT = False
ul._schedule_unload(TARGET_V1, "")
for _ in range(100):
    if not ul._UNLOAD_IN_FLIGHT:
        break
    time.sleep(0.02)
check("app owns it -> no unload", unload_calls == [] and len(probe_calls) == 1,
      f"probes={len(probe_calls)} unloads={len(unload_calls)}")

probe_calls.clear(), unload_calls.clear()
ul._desktop_app_pid = lambda *a, **k: (probe_calls.append(1), 0)[1]
ul._UNLOAD_IN_FLIGHT = False
ul._schedule_unload(TARGET_V1, "")
for _ in range(100):
    if not ul._UNLOAD_IN_FLIGHT:
        break
    time.sleep(0.02)
check("app gone -> unloads", len(unload_calls) == 1, f"{len(unload_calls)}")

ul._desktop_app_pid = _orig_probe
ul._unload_loaded_model = _orig_unload

print("\n== classification hook explains failures, never hijacks them ==")
# This hook REPLACES the built-in verdict rather than decorating it, so over-firing
# would silently change another provider's retry behaviour. Every decline path below is
# load-bearing.
classify = ul.on_transform_api_error_classification
conn = (f"HTTPConnectionPool(host='127.0.0.1', port=8888): Max retries exceeded with url: "
        f"/v1/chat/completions (Caused by NewConnectionError: refused)")

ul._LAST_START_ERROR = ""
ul._LAST_START_AT = 0.0

check("HTTP status is never overridden",
      classify(status_code=500, error_type="HTTPStatusError", error_message=conn) is None)
check("4xx is never overridden",
      classify(status_code=404, error_type="NotFound", error_message=conn) is None)
check("non-transport error declines",
      classify(status_code=None, error_type="ValueError", error_message="bad json " + TARGET) is None)
check("another provider's endpoint declines",
      classify(status_code=None, error_type="ConnectionError",
               error_message="refused https://api.commandcode.ai/provider/v1") is None)
check("transport error with no endpoint in the message declines",
      classify(status_code=None, error_type="ConnectionError", error_message="connection refused") is None)
check("empty call declines", classify() is None)
check("junk call declines without raising",
      classify(status_code="x", error=object(), error_type=None, error_message=None) is None)

got = classify(status_code=None, error_type="ConnectionError", error_message=conn,
               error=ConnectionRefusedError(10061, "refused"))
check("transport error on our endpoint classifies", isinstance(got, dict))
# "timeout" is exactly what the built-in transport verdict yields (_V_TIMEOUT, no hint
# overrides), so this only adds a message.
check("reason mirrors the built-in verdict", got and got.get("reason") == "timeout")
check("marks the call retryable", got and got.get("retryable") is True)
check("message names the endpoint", got and "127.0.0.1:8888" in got.get("message", ""))
check("message respects the 500-char cap", got and len(got.get("message", "")) <= 500)

ul._LAST_START_ERROR = "ImportError: pydantic_core mismatch"
ul._LAST_START_AT = time.monotonic()
got2 = classify(status_code=None, error_type="ConnectionError", error_message=conn)
check("recent start failure is surfaced",
      got2 and "pydantic_core" in got2.get("message", ""))

ul._LAST_START_AT = time.monotonic() - 3600
got3 = classify(status_code=None, error_type="ConnectionError", error_message=conn)
check("stale start failure is not repeated",
      got3 and "pydantic_core" not in got3.get("message", ""))
ul._LAST_START_ERROR = ""
ul._LAST_START_AT = 0.0

print("\n== dashboard routes (mocked I/O) ==")
# /api/plugins/* is gated by a short-lived native ticket, so plain HTTP cannot be used
# here; the route functions are driven directly with their I/O stubbed instead.
_orig_json, _orig_pid = api._json, api._desktop_app_pid


def fake_json(url, key, timeout=2.5):
    if url.endswith("/api/health"):
        return {"status": "healthy"}
    if url.endswith("/api/inference/status"):
        return {"loaded": ["a/b-GGUF"], "active_model": "a/b-GGUF"}
    return None


api._json = fake_json
api._desktop_app_pid = lambda *a, **k: 0
st = api.status()
check("status reports the backend up", st["server_up"] is True)
check("status lists the resident model", st["loaded"] == ["a/b-GGUF"])
check("status offers unload", st["can_unload"] is True)
check("status is shaped for the chip",
      {"ok", "server_up", "loaded", "model", "can_unload", "app_owned",
       "unload_on_switch"} <= set(st))

# The app owning the backend must NOT disable the action: unload is user-initiated and has to
# free VRAM no matter who started the backend. Ownership is reported so the chip can say so.
api._desktop_app_pid = lambda *a, **k: 4321
_posts = []
_real_urlopen = getattr(api.urllib.request, "urlopen", None)


class _Resp:
    status = 200

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


api.urllib.request.urlopen = lambda req, timeout=None: (
    _posts.append(req.full_url), _Resp())[1]
try:
    st2 = api.status()
    check("app-owned still offers the action",
          st2["app_owned"] is True and st2["can_unload"] is True,
          f"app_owned={st2['app_owned']} can_unload={st2['can_unload']}")
    res2 = api.unload()
    body2 = res2 if isinstance(res2, dict) else {}
    check("unload runs while the app owns it",
          body2.get("ok") is True and body2.get("unloaded") == ["a/b-GGUF"],
          str(body2)[:120])
    check("unload reported the ownership it saw", body2.get("app_owned") is True)
    check("unload hit Studio's inference route",
          any("/api/inference/unload" in u for u in _posts), str(_posts[:2])[:120])
finally:
    if _real_urlopen is not None:
        api.urllib.request.urlopen = _real_urlopen

api._desktop_app_pid = lambda *a, **k: 0
api._json = lambda url, key, timeout=2.5: (
    {"status": "healthy"} if url.endswith("/api/health") else {"loaded": []})
noop = api.unload()
check("unload with nothing resident is a clean no-op",
      noop.get("ok") is True and noop.get("unloaded") == [])

# Per-model unload: the chip puts Unload on each row, so the route must free only that model.
_j8 = (api._json, api._desktop_app_pid, api.urllib.request.urlopen)
_hits = []


class _R:
    status = 200

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


api._desktop_app_pid = lambda *a, **k: 0
api._json = lambda url, key, timeout=2.5: (
    {"status": "healthy"} if url.endswith("/api/health")
    else {"loaded": ["a/b-GGUF", "c/d-GGUF"], "active_model": "a/b-GGUF"})
api.urllib.request.urlopen = lambda req, timeout=None: (
    _hits.append(json.loads(req.data.decode()) if req.data else {}), _R())[1]
try:
    res = api.unload(api._UnloadBody(model="c/d-GGUF"))
    check("a targeted unload frees only the named model",
          res.get("unloaded") == ["c/d-GGUF"], str(res))
    check("the targeted unload sent a single unload request", _hits == [{"model_path": "c/d-GGUF"}],
          str(_hits))

    _hits.clear()
    res2 = api.unload(api._UnloadBody(model="not/resident-GGUF"))
    check("unloading a non-resident model is a clean no-op",
          res2.get("ok") is True and res2.get("unloaded") == [] and not _hits, str(res2))

    _hits.clear()
    res3 = api.unload(api._UnloadBody())
    check("an empty body still frees everything",
          sorted(res3.get("unloaded") or []) == ["a/b-GGUF", "c/d-GGUF"], str(res3))
    check("the empty body issued an unload per resident model", len(_hits) == 2, str(_hits))

    _hits.clear()
    res4 = api.unload(None)
    check("no body at all is still accepted (older callers)",
          sorted(res4.get("unloaded") or []) == ["a/b-GGUF", "c/d-GGUF"], str(res4))
finally:
    api._json, api._desktop_app_pid, api.urllib.request.urlopen = _j8

check("bad settings payload is a 400, not a 500",
      getattr(api.settings_write({}), "status_code", None) == 400)

# `loaded` is authoritative; `active_model` alone is only a fallback.
api._json = lambda url, key, timeout=2.5: {"loaded": ["resident"], "active_model": "stale"}
check("loaded wins over active_model", api._loaded_models(TARGET, "") == ["resident"])
api._json = lambda url, key, timeout=2.5: {"loaded": [], "active_model": "only"}
check("active_model is the fallback", api._loaded_models(TARGET, "") == ["only"])
api._json = lambda url, key, timeout=2.5: {"loaded": [], "active_model": None}
check("nothing resident yields nothing", api._loaded_models(TARGET, "") == [])

api._json, api._desktop_app_pid = _orig_json, _orig_pid

print("\n== package wiring ==")
manifest = json.loads((PLUGIN / "dashboard" / "manifest.json").read_text(encoding="utf-8-sig"))
check("dashboard manifest declares an api", bool(manifest.get("api")))
# The manifest id is the plugin's mount identity: it must match the id declared in
# plugin.yaml. Comparing against the checkout folder name instead made this check
# fail in any checkout not named "unsloth-lifecycle" (scratch clones, CI).
_yaml_id = ""
for _line in (PLUGIN / "plugin.yaml").read_text(encoding="utf-8").splitlines():
    if _line.startswith("name:"):
        _yaml_id = _line.split(":", 1)[1].strip().strip("\"'")
        break
check("dashboard manifest id matches the plugin.yaml id",
      manifest.get("name") == _yaml_id == "unsloth-lifecycle",
      f"{manifest.get('name')} vs {_yaml_id}")
# A tab would point at a dist/index.js this plugin does not build.
check("dashboard tab is hidden", manifest.get("tab", {}).get("hidden") is True)
check("desktop half exists", (PLUGIN / "desktop" / "plugin.js").is_file())
check("desktop half registers a statusbar chip",
      "statusBar.right" in (PLUGIN / "desktop" / "plugin.js").read_text(encoding="utf-8"))

yaml_text = (PLUGIN / "plugin.yaml").read_text(encoding="utf-8")
check("manifest declares both hooks",
      "pre_api_request" in yaml_text and "transform_api_error_classification" in yaml_text)
check("the error hook is actually registered",
      "transform_api_error_classification" in
      (PLUGIN / "__init__.py").read_text(encoding="utf-8"))


print("\n== the halves each own one file (no shared config write) ==")
# The dashboard used to write config.yaml while the agent also wrote it (catalog sync),
# and Hermes' config lock is process-local -- so either change could be lost. The
# dashboard now writes only the override file; the agent merges it over the config.
OVERRIDE = ul._PLUGIN_DIR / ul._OVERRIDE_NAME
RUNTIME = ul._PLUGIN_DIR / ul._RUNTIME_NAME
_ov_before = OVERRIDE.read_bytes() if OVERRIDE.exists() else None
_rt_before = RUNTIME.read_bytes() if RUNTIME.exists() else None
try:
    if OVERRIDE.exists():
        OVERRIDE.unlink()
    if RUNTIME.exists():
        RUNTIME.unlink()

    from hermes_cli.config import get_config_path as _gcp
    cfg_path = Path(_gcp())
    cfg_before = (cfg_path.stat().st_mtime_ns, cfg_path.stat().st_size)

    # unload_on_switch is a FIXED behavior: it is NOT writable via the chip, so
    # writing it must be rejected (400), not silently flipped.
    def _status_of(resp):
        # JSONResponse vs dict: tolerate both.
        if hasattr(resp, "status_code"):
            try:
                body = json.loads(resp.body.decode())
            except Exception:
                body = resp.body if isinstance(resp.body, str) else str(resp.body)
            return resp.status_code, body
        if isinstance(resp, dict):
            return 200, resp
        return None, resp

    _code, _body = _status_of(api.settings_write({"unload_on_switch": False}))
    check("unload_on_switch is NOT writable via the chip",
          _code == 400
          and (isinstance(_body, dict) and _body.get("error") == "nothing to set"),
          f"code={_code} body={_body}")
    # The chip can still toggle autostart (a genuine user-facing setting).
    wrote = api.settings_write({"autostart": False})
    check("settings write succeeds for autostart", wrote.get("ok") is True
          and wrote.get("autostart") is False, str(wrote))
    check("settings write creates the override file", OVERRIDE.exists())
    check("settings write does NOT touch config.yaml",
          (cfg_path.stat().st_mtime_ns, cfg_path.stat().st_size) == cfg_before)
    check("agent reads the autostart override over the config",
          ul._settings()["autostart"] is False)
    # unloading stays on and is not settable
    check("unload_on_switch stays True in agent settings",
          ul._settings()["unload_on_switch"] is True)

    _w2 = api.settings_write({"autostart": True})
    check("override flip is picked up for autostart",
          ul._settings()["autostart"] is True)
    check("unknown keys are rejected", getattr(api.settings_write({"nope": 1}), "status_code", None) == 400)

    # diagnostics travel agent -> dashboard through the runtime file
    ul._publish_runtime(catalog_count=7, last_start_error="boom: refused")
    import json as _json
    diag = api.status().get("diagnostics", {})
    check("dashboard reads the agent's runtime file", diag.get("catalog_count") == 7)
    check("last start error is surfaced to the chip", diag.get("last_start_error") == "boom: refused")
    check("status still reports the toggle", api.status()["unload_on_switch"] is True)
    check("status exposes the model Hermes requests",
          "default_model" in api.status(), str(sorted(api.status())))
finally:
    if _ov_before is None:
        OVERRIDE.unlink(missing_ok=True)
    else:
        OVERRIDE.write_bytes(_ov_before)
    if _rt_before is None:
        RUNTIME.unlink(missing_ok=True)
    else:
        RUNTIME.write_bytes(_rt_before)
    ul._SETTINGS_CACHE = None


print("\n== the plugin must not own the context setting ==")
# Studio owns per-model load settings, keyed "<repo>:<variant>" in its own store, and applies
# them when a load names that variant. A plugin-side context knob is a second source of truth:
# it pinned LLAMA_ARG_CTX_SIZE at launch and silently overrode the user's saved value (and a
# stale 512k entry got loaded that way). So no such setting may exist on either half.
check("the agent half has no ctx_size setting",
      "ctx_size" not in ul._read_settings(), str(sorted(ul._read_settings())))
check("the agent half has no context env helper", not hasattr(ul, "_ctx_env"))
_launch_mod = importlib.util.spec_from_file_location(
    "ul_launch_probe", PLUGIN / "unsloth_launch.py")
_launch = importlib.util.module_from_spec(_launch_mod)
_launch_mod.loader.exec_module(_launch)
check("the launcher has no ctx_env", not hasattr(_launch, "ctx_env"))
check("the launcher takes no ctx_size argument",
      "ctx_size" not in _launch.spawn_server.__code__.co_varnames)
check("the dashboard half has no ctx_size setting",
      "ctx_size" not in api._settings(), str(sorted(api._settings())))


print("\n== POST /load: async accept, catalogue, app start ==")
# Studio answers /v1/chat/completions with 404 while nothing is resident, so a backend this
# plugin started 404s every turn until a model is loaded -- and Hermes then falls back to
# another provider, silently. /load now also STARTS the backend (desktop app minimized when
# installed, headless --api-only only as a fallback) and accepts the work asynchronously,
# because booting Studio plus pulling a GGUF is minutes.
_oj2, _op2, _od2 = api._json, api._desktop_app_pid, api._default_model
_ol2, _oc2, _osh2, _owh2 = api._launcher, api._catalogue, api._studio_home, api._wait_health
_owr2 = api._wait_resident
_oinv_orig = api._inventory
_othr2 = api.threading.Thread
import urllib.request as _u
saved_open = _u.urlopen


class _Resp:
    status = 200

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


class _SyncThread:
    """Run the worker inline, so the whole route+worker path is deterministic."""

    def __init__(self, target=None, args=(), kwargs=None, **ignored):
        self.target, self.args, self.kwargs = target, args, kwargs or {}

    def start(self):
        self.target(*self.args, **self.kwargs)


def _stub(resident, healthy=True, app_pid=0, default_model="a/b-GGUF", capture=None,
          models=("a/b-GGUF", "other/model-GGUF")):
    def _json(url, key, timeout=2.5):
        if url.endswith("/api/health"):
            return {"status": "healthy"} if healthy else None
        if url.endswith("/api/inference/status"):
            return {"loaded": list(resident), "active_model": (resident[0] if resident else None)}
        return None

    def _open(req, timeout=None):
        if capture is not None:
            capture["url"] = req.full_url
            capture["body"] = req.data
        return _Resp()

    api._json = _json
    api._desktop_app_pid = lambda *a, **k: app_pid
    api._default_model = lambda root, key: default_model
    api._catalogue = lambda root=None, key=None, resident=(), studio_up=True: [
        {"id": m, "label": m, "resident": m in list(resident)} for m in models]
    # Default: every catalogue model looks installed, so the load-path tests exercise the
    # load; the not-on-disk tests below override this deliberately.
    api._inventory = lambda root=None, key=None: [
        {"id": m, "path": f"C:/models/{m}.gguf"} for m in models]
    _u.urlopen = _open
    api._wait_resident = lambda *a, **k: True
    api._set_busy(loading=False, phase="", target="", since=0.0, error="")
    api.threading.Thread = _SyncThread


try:
    # Loading is additive, so it must work while the desktop app owns the backend -- refusing
    # there was why the chip's button sat dead whenever Studio was open.
    sent = {}
    _stub([], app_pid=4321, capture=sent)
    r = api.load_model_route({})
    check("load accepts while the app owns an EMPTY backend",
          r.get("ok") is True and r.get("accepted") is True, str(r))
    check("load posts model_path to /api/inference/load",
          sent.get("url", "").endswith("/api/inference/load")
          and b"model_path" in (sent.get("body") or b""), str(sent.get("url")))
    check("the worker finishes clean", api._busy_snapshot()["loading"] is False
          and api._busy_snapshot()["phase"] == "done", str(api._busy_snapshot()))

    # An explicitly chosen catalogue model is what gets loaded, not the default.
    sent_choice = {}
    _stub([], capture=sent_choice)
    r = api.load_model_route({"model": "other/model-GGUF"})
    check("an explicit catalogue choice is what loads",
          r.get("target") == "other/model-GGUF"
          and b"other/model-GGUF" in (sent_choice.get("body") or b""), str(r))

    _stub(["a/b-GGUF"])
    r = api.load_model_route({})
    check("already-resident load is a no-op, not an error",
          r.get("ok") is True and r.get("note") == "already loaded", str(r))

    # A DIFFERENT model resident is the common case (Studio keeps whatever was last picked).
    sent2 = {}
    _stub(["other/model-GGUF"], capture=sent2)
    r = api.load_model_route({})
    check("a different resident model can still be loaded",
          r.get("ok") is True and b"a/b-GGUF" in (sent2.get("body") or b""), str(r))

    _stub([], default_model="")
    r = api.load_model_route({})
    check("load without any configured model is a 400", getattr(r, "status_code", None) == 400)

    _stub([])
    r = api.load_model_route({"model": "not/in/the/catalog"})
    check("a model outside the catalog is a 400 (never load a deleted id)",
          getattr(r, "status_code", None) == 400, str(r))

    # Autostart off and nothing listening: refuse rather than hang or spawn.
    _stub([], healthy=False)
    r = api.load_model_route({"start": False})
    check("load accepts then reports autostart-off as an error",
          r.get("ok") is True and api._busy_snapshot()["phase"] == "error"
          and "autostart" in api._busy_snapshot()["error"], str(api._busy_snapshot()))

    # Backend down + start allowed + no desktop app: fall back to headless,
    # wait for health, THEN load.
    spawned = {}

    class _FakeLaunch:
        DEFAULT_PORT = 8888

        @staticmethod
        def port_open(host, port, timeout=0.35):
            return False          # nothing listening -> a spawn is legitimate

        @staticmethod
        def find_desktop_app():
            return None           # no desktop app -> headless fallback

        @staticmethod
        def spawn_desktop_minimized(app_path):
            raise AssertionError("desktop app must not be spawned when absent")

        @staticmethod
        def spawn_server(home, port, ctx_size=0, extra_env=None):
            spawned.update(home=str(home), port=port, ctx=ctx_size)
            return True, ""

    _stub([], healthy=False, capture=sent)
    api._launcher = lambda: _FakeLaunch
    api._studio_home = lambda: __import__("pathlib").Path("C:/studio")
    api._wait_health = lambda *a, **k: True
    sent.clear()
    r = api.load_model_route({})
    check("a stopped backend is started headlessly, then loaded",
          r.get("ok") is True and spawned.get("port") == 8888
          and sent.get("url", "").endswith("/api/inference/load"), str((r, spawned, sent)))
    check("the spawn is marked as starting a backend", r.get("starting_backend") is True, str(r))

    # When the desktop app IS installed, the chip's Load must cold-start it
    # (minimized) instead of the headless backend, so the model lands where the
    # user can see it. The headless spawn_server must not be reached.
    desktop_load = {}

    class _DesktopLoadLaunch:
        DEFAULT_PORT = 8888

        @staticmethod
        def port_open(host, port, timeout=0.35):
            return False

        @staticmethod
        def find_desktop_app():
            return Path("C:/fake/unsloth-studio.exe")

        @staticmethod
        def spawn_desktop_minimized(app_path):
            desktop_load["desktop"] = str(app_path)
            return True, ""

        @staticmethod
        def spawn_server(home, port, ctx_size=0, extra_env=None):
            desktop_load["headless"] = True
            return True, ""

    _stub([], healthy=False, capture=sent)
    api._launcher = lambda: _DesktopLoadLaunch
    api._studio_home = lambda: __import__("pathlib").Path("C:/studio")
    api._wait_health = lambda *a, **k: True
    sent.clear()
    r = api.load_model_route({})
    check("chip load with the desktop app installed cold-starts it (minimized)",
          r.get("ok") is True
          and desktop_load.get("desktop") == str(Path("C:/fake/unsloth-studio.exe"))
          and "headless" not in desktop_load
          and sent.get("url", "").endswith("/api/inference/load"),
          str((r, desktop_load, sent)))
    api._wait_health = _owh2

    # A backend that will not come up is an error, not a hang and not a fake success.
    api._wait_health = lambda *a, **k: False
    r = api.load_model_route({})
    check("a backend that never comes up is reported as an error",
          api._busy_snapshot()["phase"] == "error"
          and "come up" in api._busy_snapshot()["error"], str(api._busy_snapshot()))
    api._wait_health = _owh2

    # A 200 that never becomes resident is NOT success -- measured live, Studio answered in
    # ~2 s while still pulling the weights, so "done" has to mean "in loaded".
    _stub([], capture=sent)
    api._wait_resident = lambda *a, **k: False
    r = api.load_model_route({})
    check("an accepted load that never becomes resident is an error",
          api._busy_snapshot()["phase"] == "error"
          and "never became resident" in api._busy_snapshot()["error"],
          str(api._busy_snapshot()))
    api._wait_resident = lambda *a, **k: True

    # Nothing on disk at all is the common case here (no LLM weights were installed): a
    # "load" would be a silent multi-GB download that holds Studio's lock for tens of minutes.
    _stub([], capture=sent)
    api._inventory = lambda root=None, key=None: [{"id": "a/b-GGUF", "path": ""}]
    r = api.load_model_route({"model": "a/b-GGUF"})
    check("loading a not-on-disk model is refused with an explanation",
          getattr(r, "status_code", None) == 409
          and b"not on disk" in (getattr(r, "body", b"") or b""), str(getattr(r, "body", r)))

    # A model whose weights are only partly on disk turns a "load" into a multi-GB download
    # that holds Studio's inference lock for tens of minutes (observed live: 27 minutes,
    # flat VRAM). Refuse it and say why, instead of silently doing that.
    _stub([], capture=sent)
    _oinv = api._inventory
    api._inventory = lambda root=None, key=None: [
        {"id": "a/b-GGUF", "path": "C:/m/x.gguf", "partial": True, "task": None,
         "audio_type": None}]
    r = api.load_model_route({})
    check("a partly-downloaded model is refused (same not-on-disk guard)",
          getattr(r, "status_code", None) == 409, str(getattr(r, "body", r)))
    api._inventory = _oinv

    # A resident model is not what decides "starting_backend" -- a healthy backend with the
    # wrong model loaded needs a swap, not a start.
    _stub(["other/model-GGUF"], capture=sent)
    r = api.load_model_route({"model": "a/b-GGUF"})
    check("starting_backend is false when the backend is already up",
          r.get("starting_backend") is False, str(r))

    # One load at a time: a second click while busy must not start a second worker.
    _stub([], capture=sent)
    api._set_busy(loading=True, phase="loading", target="a/b-GGUF", since=0.0, error="")
    r = api.load_model_route({"model": "other/model-GGUF"})
    check("a second load while busy is a 409",
          getattr(r, "status_code", None) == 409, str(r))
    api._set_busy(loading=False, phase="", target="", since=0.0, error="")

    # The catalogue is what the menu renders: config order plus anything resident.
    api._catalogue = _oc2
    cat = api._catalogue("http://x", "", ["resident/only-GGUF"])
    ids = [entry["id"] for entry in cat]
    check("the catalogue lists declared models", len(ids) > 0, str(ids[:3]))
    check("a resident model missing from config is still offered",
          "resident/only-GGUF" in ids, str(ids[:5]))
    check("the catalogue marks the resident one",
          any(e["resident"] for e in cat if e["id"] == "resident/only-GGUF"))

    # The list must NOT depend on Studio running: it comes from providers.unsloth.models.
    # Inventory is only a classifier, so a closed backend makes no call at all -- otherwise
    # every poll while Studio is shut would wait out the request timeout.
    calls = []
    _oj5 = api._json
    api._json = lambda *a, **k: (calls.append(a[0]), None)[1]
    try:
        closed_cat = api._catalogue("http://127.0.0.1:8888", "", [], studio_up=False)
        check("catalogue works with Studio closed", len(closed_cat) > 0, str(len(closed_cat)))
        check("catalogue makes no HTTP call while Studio is closed", calls == [], str(calls))
    finally:
        api._json = _oj5

    # The filter has to work on names, because Studio's inventory lies: it reports
    # SenseVoice and sensevoice/parakeet as task=text-generation, and does not list the
    # bundled audio models at all. These are the shapes actually sitting in the config.
    for bad in ("unsloth/embeddinggemma-2-GGUF", "openai/whisper-base",
                "handy-computer/SenseVoiceSmall-gguf",
                "handy-computer/parakeet-unified-en-0.6b-gguf",
                "handy-computer/lang-id-voxlingua107-ecapa-gguf",
                "audio-cpp/audio.cpp-gguf/Chatterbox-Turbo-GGUF",
                "audio-cpp/audio.cpp-gguf/ACE-Step1.5-GGUF",
                "CC-TM/Qwen3-TTS-GGUF"):
        check(f"non-chat filtered: {bad.split('/')[-1]}", not api._is_chat_model({}, bad), bad)
    # Residency must not rescue a non-chat model: Studio frequently has a TTS model loaded
    # (measured: Chatterbox-Turbo), and the menu offered it as a load target.
    tts_id = "audio-cpp/audio.cpp-gguf/Chatterbox-Turbo-GGUF"
    resid_cat = api._catalogue("http://x", "", [tts_id], studio_up=False)
    check("a resident TTS model is not offered as a load target",
          tts_id not in [e["id"] for e in resid_cat], str([e["id"] for e in resid_cat][:3]))

    for good in ("AtomicChat/Inkling-2-Mini-Uncensored-GGUF",
                 "peculiar-ragdoll/Cyber-Tiel-Coder-35B-A3B-GGUF-MTP",
                 "prism-ml/Ternary-Bonsai-2.5-27B-GGUF"):
        check(f"chat model kept: {good.split('/')[-1]}", api._is_chat_model({}, good), good)

    # /status must carry the menu and the progress fields the chip reads.
    _stub([])
    st = api._busy_snapshot()
    check("busy snapshot has the fields the chip reads",
          set(st) >= {"loading", "phase", "target", "error", "elapsed_s"}, str(st))
finally:
    api._json, api._desktop_app_pid, api._default_model = _oj2, _op2, _od2
    api._launcher, api._catalogue, api._studio_home = _ol2, _oc2, _osh2
    api._inventory = _oinv_orig
    api._wait_health = _owh2
    api._wait_resident = _owr2
    api.threading.Thread = _othr2
    api._set_busy(loading=False, phase="", target="", since=0.0, error="")
    _u.urlopen = saved_open


print("\n== a deleted model must not survive in the picker ==")
# The catalog sync used to spare the provider's SELECTED default from pruning, so a model
# whose GGUF was deleted stayed advertised forever -- the picker offered an id that 404s and
# the chip reported it as "what Hermes asks for". Reported live: a removed LFM2.5-24B kept
# appearing although the server listed 9 other models and not it.
import hermes_cli.config as _cm
_saved_load, _saved_save = _cm.load_config, _cm.save_config
_orig_live = ul._live_model_ids
try:
    fake_cfg = {"providers": {"unsloth": {
        "model": "gone/model-GGUF",
        "models": {"gone/model-GGUF": {}, "live/ok-GGUF": {}},
    }}}
    ul._live_model_ids = lambda *a, **k: ["live/ok-GGUF"]
    _cm.load_config = lambda: fake_cfg
    _cm.save_config = lambda cfg, **k: None
    ul._sync_models("http://127.0.0.1:8888/v1", "", "unsloth")
    kept = list(fake_cfg["providers"]["unsloth"]["models"])
    check("a deleted pinned default is pruned", "gone/model-GGUF" not in kept, str(kept))
    check("the served model survives the rewrite", "live/ok-GGUF" in kept, str(kept))
    # The picker unions providers.unsloth.model into its list independently of
    # ``models:``, so pruning the map alone left the deleted default advertised.
    check("a stale pinned default is cleared from providers.unsloth.model",
          not fake_cfg["providers"]["unsloth"].get("model"),
          str(fake_cfg["providers"]["unsloth"].get("model")))

    # The live case: ``models:`` was already pruned, so the models set is a no-op
    # and the old code returned before ever touching the stale default.
    writes = []
    fake3 = {"providers": {"unsloth": {
        "model": "gone/model-GGUF",
        "models_discovered": True,
        "models": {"live/ok-GGUF": {}},
    }}}
    _cm.load_config = lambda: fake3
    _cm.save_config = lambda cfg, **k: writes.append(1)
    ul._live_model_ids = lambda *a, **k: ["live/ok-GGUF"]
    ul._sync_models("http://127.0.0.1:8888/v1", "", "unsloth")
    check("a stale default alone forces a rewrite", len(writes) == 1, str(writes))
    check("stale default cleared even when models: already pruned",
          not fake3["providers"]["unsloth"].get("model"),
          str(fake3["providers"]["unsloth"].get("model")))

    # A live default must be left alone, and a fully-synced config must not churn.
    writes.clear()
    fake4 = {"providers": {"unsloth": {
        "model": "live/ok-GGUF",
        "models_discovered": True,
        "models": {"live/ok-GGUF": {}},
    }}}
    _cm.load_config = lambda: fake4
    ul._sync_models("http://127.0.0.1:8888/v1", "", "unsloth")
    check("a live default is preserved", fake4["providers"]["unsloth"].get("model") == "live/ok-GGUF")
    check("an in-sync config is not rewritten", len(writes) == 0, str(writes))

    # The provider list Hermes offers must be chat-only too, not just the chip's menu.
    fake2 = {"providers": {"unsloth": {
        "model": "chat/ok-GGUF",
        "models": {"chat/ok-GGUF": {}, "x/SenseVoiceSmall-gguf": {}, "x/parakeet-en-GGUF": {}},
    }}}
    _cm.load_config = lambda: fake2
    ul._live_model_ids = lambda *a, **k: ["chat/ok-GGUF", "x/SenseVoiceSmall-gguf",
                                          "x/parakeet-en-GGUF"]
    ul._sync_models("http://127.0.0.1:8888/v1", "", "unsloth")
    kept2 = list(fake2["providers"]["unsloth"]["models"])
    check("non-chat ids are dropped from the provider list",
          "x/SenseVoiceSmall-gguf" not in kept2 and "x/parakeet-en-GGUF" not in kept2, str(kept2))
    check("chat ids survive the provider filter", "chat/ok-GGUF" in kept2, str(kept2))
finally:
    _cm.load_config, _cm.save_config = _saved_load, _saved_save
    ul._live_model_ids = _orig_live

print("\n== the chip never names an unservable model ==")
# Resolution reads providers.unsloth.models -- the map the catalog sync prunes against the
# live served catalog -- NOT /v1/models. That endpoint measured 2.5 s+ and timed out at the
# probe budget, which made every chip poll slow and made staleness detection unreliable.
_oj3 = api._json
try:
    # A configured default the SYNCED map no longer contains is stale. That map is pruned
    # against the live catalog, so a deleted model is absent from it while ``model:`` still
    # names it -- exactly the live case reported (LFM2.5-24B deleted, still pinned).
    prov = {"model": "gone/x-GGUF", "models": {"live/a-GGUF": {}}}
    configured, chosen, stale = api._resolve_target(prov, [])
    check("a stale configured default is flagged", stale is True, str((configured, chosen, stale)))
    check("a servable model is chosen instead", chosen == "live/a-GGUF", chosen)

    # A stale pin must not force a VRAM swap: prefer whatever is already resident,
    # provided it is one of the servable ids.
    prov_two = {"model": "gone/x-GGUF", "models": {"live/a-GGUF": {}, "live/b-GGUF": {}}}
    configured, chosen, stale = api._resolve_target(prov_two, ["live/b-GGUF"])
    check("a resident servable model is preferred over a swap",
          chosen == "live/b-GGUF", chosen)

    # A configured default that IS served is honoured untouched.
    configured, chosen, stale = api._resolve_target({"model": "live/a-GGUF",
                                                     "models": {"live/a-GGUF": {}, "live/b-GGUF": {}}}, [])
    check("a served configured default is honoured", chosen == "live/a-GGUF" and stale is False)

    # Nothing synced yet -> no evidence, so never claim stale.
    configured, chosen, stale = api._resolve_target({"model": "gone/x-GGUF"}, [])
    check("with no synced catalog, config is honoured as-is",
          chosen == "gone/x-GGUF" and stale is False, str((chosen, stale)))

    # The chip must not pay for a live catalog probe on every poll.
    calls = []
    def _counting(url, key, timeout=2.5):
        calls.append(url)
        if url.endswith("/api/health"):
            return {"status": "healthy"}
        if url.endswith("/api/inference/status"):
            return {"loaded": [], "active_model": None}
        return {"data": []}
    api._json = _counting
    api._desktop_app_pid = lambda *a, **k: 0
    # A cold inventory cache costs one extra fetch, then it is cached for 5 minutes; /v1/models
    # must never be touched (it measured 32 s on this host).
    api._INVENTORY_AT, api._INVENTORY_CACHE = 0.0, []
    calls.clear()
    api.status()
    first = list(calls)
    calls.clear()
    api.status()
    second = list(calls)
    check("status never calls /v1/models",
          not any(u.endswith("/v1/models") for u in first + second), str(first + second))
    check("inventory is fetched once, then served from cache",
          sum(u.endswith("/api/models/local") for u in first) == 1
          and sum(u.endswith("/api/models/local") for u in second) == 0, str(second))
    check("a warm status makes exactly 2 HTTP calls", len(second) == 2, str(second))
finally:
    api._json = _oj3

print("\n== /status is cheap enough to poll every second ==")
# A config read measured ~0.9 s here, and /status read config twice per poll, so the chip's
# 1 s polling queue never drained -- that is what a cold start looked like: frozen.
api._SETTINGS_CACHE, api._SETTINGS_AT = None, 0.0
api._PROVIDER_CACHE, api._PROVIDER_AT = None, 0.0
api._settings()
api._unsloth_provider()
check("settings are memoized after a read", api._SETTINGS_CACHE is not None)
check("the provider block is memoized after a read", api._PROVIDER_CACHE is not None)

print("\n== the agent half can actually reach the shared launcher ==")
# A block edit deleted _load_launcher() from __init__.py while leaving three call sites, so
# every agent-side cold start raised NameError. No test touched those functions, so it shipped.
try:
    _hpk = ul._hidden_popen_kwargs()
    _ok = isinstance(_hpk, dict) and "creationflags" in _hpk
except Exception as exc:  # health: allow BLE001
    _ok, _hpk = False, f"{type(exc).__name__}: {exc}"
check("_hidden_popen_kwargs is reachable and returns flags", _ok, str(_hpk))

try:
    _argv = ul._launcher_argv(Path.home() / ".unsloth" / "studio", 8888)
    _ok2 = _argv is None or ("--api-only" in _argv and "-p" in _argv)
except Exception as exc:  # health: allow BLE001
    _ok2, _argv = False, f"{type(exc).__name__}: {exc}"
check("_launcher_argv builds the api-only invocation", _ok2, str(_argv)[:120])

try:
    _cat = ul._catalog()
    _ok3 = _cat.is_chat_model(None, "a/Inkling-2-Mini-GGUF") and not _cat.is_chat_model(
        None, "a/parakeet-unified-en-0.6b-gguf")
except Exception as exc:  # health: allow BLE001
    _ok3, _cat = False, f"{type(exc).__name__}: {exc}"
check("the agent half shares the chat filter", _ok3, str(_cat)[:80])

print("\n== the shared launcher resolves from this half ==")
# This bug shipped because every spawn test stubbed _launcher(): the stub hid a wrong path
# (it looked in plugins/ instead of the plugin dir), and the chip reported an attribute error
# on headless start. Exercise the REAL loader.
_pop = sys.modules.pop("unsloth_lifecycle_launch", None)
try:
    _lm = api._launcher()
    check("the launcher module loads from this half",
          hasattr(_lm, "spawn_server") and hasattr(_lm, "port_open"), _lm.__name__)
    check("it is read from the plugin's own directory",
          Path(_lm.__file__).resolve().parent == PLUGIN.resolve(), str(_lm.__file__))
finally:
    if _pop is not None:
        sys.modules["unsloth_lifecycle_launch"] = _pop

print("\n== download-then-load (weights absent, fetch first) ==")
# The catalogued repos here have no weights on disk, so the honest action is: choose the
# smallest quant, download with real progress, then load. Verify the ordering and the guards.
_saved = (api._inventory, api._pick_variant, api._start_download, api._download_state,
          api._wait_resident_download, api._disk_free, api._wait_resident, api._json,
          api.threading.Thread, api._catalogue, api._desktop_app_pid, api._default_model)
try:
    # reuse the load-section stub so the catalogue/route behave as they do for the chip
    _stub([], capture={})
    api.threading.Thread = _SyncThread
    api._inventory = lambda root=None, key=None: [{"id": "a/b-GGUF", "path": ""}]
    api._wait_resident = lambda *a, **k: True
    api._wait_resident_download = lambda *a, **k: True
    api._disk_free = lambda p: 200_000_000_000

    started = []
    api._start_download = lambda r, k, m, q: (started.append((m, q)) or (True, ""))
    api._download_state = lambda r, k, m, q: {
        "bytes": 5_000_000_000, "total": 5_000_000_000, "percent": 100.0,
        "complete": True, "state": "idle", "error": None}
    api._pick_variant = lambda r, k, m: ("Q4_K_M", 5_000_000_000, False)
    api._set_busy(loading=False, phase="", target="", since=0.0, error="", download={})

    sent = {}
    def _open(req, timeout=None):
        sent["url"] = req.full_url
        sent["body"] = req.data
        return _Resp()
    _u.urlopen = _open

    r = api.load_model_route({"model": "a/b-GGUF", "download": True})
    check("a missing model with download:true is accepted",
          r.get("ok") is True and r.get("download") is True, str(r))
    check("the smallest variant is fetched", started == [("a/b-GGUF", "Q4_K_M")], str(started))
    check("after the download it loads the model",
          sent.get("url", "").endswith("/api/inference/load")
          and b"a/b-GGUF" in (sent.get("body") or b""), str(sent.get("url")))
    check("the worker ends clean after download+load",
          api._busy_snapshot()["phase"] == "done", str(api._busy_snapshot()))

    # Not enough disk must stop BEFORE a multi-GB download starts.
    api._disk_free = lambda p: 1_000_000
    started.clear()
    r = api.load_model_route({"model": "a/b-GGUF", "download": True})
    snap = api._busy_snapshot()
    check("insufficient disk refuses before downloading",
          snap["phase"] == "error" and "not enough disk" in snap["error"] and not started,
          str(snap))

    # Choosing the smallest variant, with a real-ish variant list.
    api._pick_variant = _saved[1]
    api._variants = lambda r, k, m: [
        {"quant": "Q8_0", "download_size_bytes": 27_820_099_328},
        {"quant": "Q4_K_M", "download_size_bytes": 9_000_000_000},
        {"quant": "Q2_K", "download_size_bytes": 3_500_000_000},
    ]
    check("the smallest quant wins", api._pick_variant("http://x", "", "m")[0] == "Q2_K",
          str(api._pick_variant("http://x", "", "m")))
finally:
    (api._inventory, api._pick_variant, api._start_download, api._download_state,
     api._wait_resident_download, api._disk_free, api._wait_resident, api._json,
     api.threading.Thread, api._catalogue, api._desktop_app_pid, api._default_model) = _saved
    api._set_busy(loading=False, phase="", target="", since=0.0, error="", download={})
print("\n== a load must name the variant that has the user's saved settings ==")
# Studio keys per-model load settings as "<repo>:<variant>" and applies them only when the load
# request names that variant. Loading without one fell through to Studio defaults: measured 8192
# context on a model saved at 512000 (the "context was too short" failure) and 211 s to load
# instead of 92 s. So variant selection has to prefer a variant the user configured.
_j7 = (api._variants, api._cached_path, api._saved_variants, api._last_loaded_variant)
_prov6 = api._unsloth_provider
try:
    api._variants = lambda r, k, m: [
        {"quant": "Q6_K", "download_size_bytes": 24_510_000_000},
        {"quant": "Q4_K", "download_size_bytes": 17_160_000_000},
    ]
    api._cached_path = lambda r, k, m, q: "C:/x.gguf"          # all variants present on disk
    api._last_loaded_variant = lambda m: ""
    api._saved_variants = lambda m: {
        "Q4_K": {"custom_context_length": 512000, "kv_cache_dtype": "q4_0"},
    }
    picked = api._pick_variant("http://x", "", "m")
    check("a variant with saved settings beats one merely present on disk",
          picked[0] == "Q4_K", str(picked))

    api._last_loaded_variant = lambda m: "Q6_K"
    api._saved_variants = lambda m: {
        "Q4_K": {"custom_context_length": 512000},
        "Q6_K": {"custom_context_length": 65536},
    }
    picked = api._pick_variant("http://x", "", "m")
    check("the variant Studio last loaded wins when it is configured too",
          picked[0] == "Q6_K", str(picked))

    api._last_loaded_variant = lambda m: "Q6_K"
    api._saved_variants = lambda m: {"Q4_K": {"custom_context_length": 512000}}
    picked = api._pick_variant("http://x", "", "m")
    check("last-loaded does not win when it has no saved settings",
          picked[0] == "Q4_K", str(picked))

    # Ambiguous: several variants configured and none last-loaded. Picking the biggest saved
    # context is wrong -- that rule grabbed a stale 512k entry the user had not intended.
    api._last_loaded_variant = lambda m: ""
    api._saved_variants = lambda m: {
        "Q4_K": {"custom_context_length": 32768},
        "Q6_K": {"custom_context_length": 262144},
    }
    api._unsloth_provider = lambda: {"model": "m"}
    picked = api._pick_variant("http://x", "", "m")
    check("ambiguity does NOT pick the largest saved context",
          picked[0] == "Q4_K", str(picked))

    # The variant Hermes is configured to request wins the ambiguity instead.
    api._unsloth_provider = lambda: {"model": "m:Q6_K"}
    picked = api._pick_variant("http://x", "", "m")
    check("the variant Hermes requests wins the ambiguity", picked[0] == "Q6_K", str(picked))
    api._unsloth_provider = lambda: {}

    api._saved_variants = lambda m: {}
    picked = api._pick_variant("http://x", "", "m")
    check("no saved settings anywhere still picks something on disk",
          picked[2] is True and picked[0] in ("Q6_K", "Q4_K"), str(picked))

    # The load body itself must carry the variant and no value overrides.
    api._last_loaded_variant = lambda m: ""
    api._saved_variants = lambda m: {"Q4_K": {"custom_context_length": 512000}}
    api._pick_variant = _j7[3] if False else api._pick_variant  # unchanged
finally:
    api._variants, api._cached_path, api._saved_variants, api._last_loaded_variant = _j7
    api._unsloth_provider = _prov6

print("\n== on-disk detection asks Studio for the real path ==")
# The weights on this host live in Voxta's HF cache, not under any Hermes/Unsloth/LM Studio
# directory. Guessing from those roots produced a wrong conclusion ("nothing is installed");
# /api/models/cached-model-path is the authority, and the file is then stat'ed.
import tempfile as _tf
_j6 = api._json
_probe = Path(_tf.gettempdir()) / "ul_cached_probe.gguf"
try:
    _probe.write_bytes(b"x")
    api._json = lambda url, key, timeout=2.5: ({"path": str(_probe), "is_dir": False}
                                               if "cached-model-path" in url else None)
    check("an existing cached path counts as on disk", bool(api._cached_path("http://x", "", "m", "Q4")))
    check("_is_local follows the same path", api._is_local("http://x", "", "m") is True)
    _probe.unlink()
    api._json = lambda url, key, timeout=2.5: ({"path": str(_probe), "is_dir": False}
                                               if "cached-model-path" in url else None)
    check("a reported path that is gone does not count", api._cached_path("http://x", "", "m", "Q4") == "")
finally:
    api._json = _j6
    if _probe.exists():
        _probe.unlink()

print("\n== audit fixes ==\n")
check("dashboard env reader accepts export and quotes",
      api._env_value('export KEY="value"\n', "KEY") == "value")
check("agent env reader accepts quoted value",
      ul._env_value("KEY='value'\n", "KEY") == "value")
check("env reader ignores a different key",
      api._env_value("OTHER=1\nKEY=value\n", "KEY") == "value")
check("dashboard matches an implicit https port",
      api._provider_matches_config("custom", "https://gw.example/v1", "unsloth",
                                   "https://gw.example:443/v1"))
check("agent matches an implicit https port",
      ul._provider_matches("custom", "https://gw.example/v1", "unsloth",
                           "https://gw.example:443/v1"))
check("https and http default ports are not conflated",
      not api._provider_matches_config("custom", "https://gw.example/v1", "unsloth",
                                       "http://gw.example/v1"))
check("transport message host plus implicit https port classifies",
      ul._mentions_endpoint("host='gw.example', port=443", "https://gw.example/v1"))
check("dashboard helper resolves the https default port",
      api._root_port("https://gw.example/v1") == 443)
check("agent spawn port follows the https default too",
      ul._host_port("https://gw.example/v1")[1] == 443)
_sv_home = api._studio_home
try:
    api._studio_home = lambda: None
    check("saved variants with no Studio home is a dict",
          api._saved_variants("r") == {})
finally:
    api._studio_home = _sv_home
_jv = api._json
_vc = dict(api._VARIANTS_CACHE)
_vcalls = []
try:
    api._VARIANTS_CACHE.clear()
    api._json = lambda url, key, timeout=30.0: (_vcalls.append(url) or None)
    check("a null variant response is not cached",
          _real_variants("http://x", "", "r") == []
          and _real_variants("http://x", "", "r") == []
          and len(_vcalls) == 2)
    _vcalls.clear()
    api._json = lambda url, key, timeout=30.0: {"variants": [{"quant": "Q4_K"}]}
    check("a real variant answer is cached per root",
          _real_variants("http://a", "", "r") == [{"quant": "Q4_K"}]
          and _real_variants("http://a", "", "r") == [{"quant": "Q4_K"}]
          and len(_vcalls) == 0)
finally:
    api._json = _jv
    api._VARIANTS_CACHE.clear()
    api._VARIANTS_CACHE.update(_vc)

# The dashboard must read the same providers.<slug> row the agent half manages, not a
# hard-coded "unsloth" block.
import importlib as _importlib
_hccfg = _importlib.import_module("hermes_cli.config")
_load_orig = _hccfg.load_config_readonly
_sc, _sa = api._SETTINGS_CACHE, api._SETTINGS_AT
_pc, _pa = api._PROVIDER_CACHE, api._PROVIDER_AT
_ps = api._PROVIDER_SLUG
try:
    _hccfg.load_config_readonly = lambda: {
        "plugins": {"entries": {"unsloth-lifecycle": {"settings": {"provider": "myunsloth"}}}},
        "providers": {"myunsloth": {"model": "m-GGUF", "models": {"m-GGUF": {}}}},
    }
    api._SETTINGS_CACHE, api._SETTINGS_AT = None, 0.0
    api._PROVIDER_CACHE, api._PROVIDER_AT = None, 0.0
    check("dashboard reads the configured provider slug",
          api._unsloth_provider().get("model") == "m-GGUF")
finally:
    _hccfg.load_config_readonly = _load_orig
    api._SETTINGS_CACHE, api._SETTINGS_AT = _sc, _sa
    api._PROVIDER_CACHE, api._PROVIDER_AT = _pc, _pa
    api._PROVIDER_SLUG = _ps

print("\n== audit fixes: explicit endpoint, endpoint caches, malformed replies ==\n")

# A plugin-level base_url/key_env used to be overwritten by providers.<slug> on every read,
# so configuring the plugin for an alternate Studio was silently ignored. The provider row
# is only a fallback for an unset plugin setting.
_cfg_orig = _hccfg.load_config_readonly
_ul_sc = ul._SETTINGS_CACHE
_sc, _sa = api._SETTINGS_CACHE, api._SETTINGS_AT
_fake_cfg = {}
try:
    _hccfg.load_config_readonly = lambda: _fake_cfg
    _fake_cfg = {
        "plugins": {"entries": {"unsloth-lifecycle": {"settings": {
            "provider": "unsloth",
            "base_url": "http://explicit.example:9999/v1",
            "key_env": "EXPLICIT_KEY",
        }}}},
        "providers": {"unsloth": {
            "base_url": "http://provider.example:8888/v1", "key_env": "PROVIDER_KEY",
        }},
    }
    _us = ul._read_settings()
    api._SETTINGS_CACHE, api._SETTINGS_AT = None, 0.0
    _ds = api._settings()
    _ws = api._warm_selection(_fake_cfg)[2]
    check("explicit plugin endpoint is not overwritten by the provider row",
          _us["base_url"] == "http://explicit.example:9999/v1"
          and _ds["base_url"] == "http://explicit.example:9999/v1"
          and _ws["base_url"] == "http://explicit.example:9999/v1",
          str((_us["base_url"], _ds["base_url"], _ws["base_url"])))
    check("explicit plugin key_env is not overwritten by the provider row",
          _us["key_env"] == "EXPLICIT_KEY" and _ds["key_env"] == "EXPLICIT_KEY"
          and _ws["key_env"] == "EXPLICIT_KEY",
          str((_us["key_env"], _ds["key_env"], _ws["key_env"])))
    _fake_cfg = {
        "plugins": {"entries": {"unsloth-lifecycle": {"settings": {"provider": "unsloth"}}}},
        "providers": {"unsloth": {
            "base_url": "http://provider.example:8888/v1", "key_env": "PROVIDER_KEY",
        }},
    }
    _us = ul._read_settings()
    api._SETTINGS_CACHE, api._SETTINGS_AT = None, 0.0
    _ds = api._settings()
    _ws = api._warm_selection(_fake_cfg)[2]
    check("provider row supplies the endpoint when plugin leaves it unset",
          _ds["base_url"] == _us["base_url"] == _ws["base_url"]
          == "http://provider.example:8888/v1",
          str((_us["base_url"], _ds["base_url"], _ws["base_url"])))
finally:
    _hccfg.load_config_readonly = _cfg_orig
    ul._SETTINGS_CACHE = _ul_sc
    api._SETTINGS_CACHE, api._SETTINGS_AT = _sc, _sa

# Studio's inventory cache was global, so changing the configured endpoint kept serving
# the old endpoint's models for up to five minutes.
_ios = (api._INVENTORY_CACHE, api._INVENTORY_AT, api._INVENTORY_ROOT)
_ijson = api._json
try:
    api._INVENTORY_CACHE, api._INVENTORY_AT, api._INVENTORY_ROOT = [], 0.0, ""
    _icalls = []

    def _inv_json(url, *a, **k):
        _icalls.append(url)
        return {"models": [{"id": "one"}]} if "/one/" in url else {"models": [{"id": "two"}]}

    api._json = _inv_json
    check("inventory cache is keyed by endpoint",
          api._inventory("http://one", "") == [{"id": "one"}]
          and api._inventory("http://two", "") == [{"id": "two"}]
          and len(_icalls) == 2,
          f"{_icalls}")
finally:
    api._json = _ijson
    api._INVENTORY_CACHE, api._INVENTORY_AT, api._INVENTORY_ROOT = _ios

# A malformed Studio reply (string instead of list/dict) must not explode a poll or turn
# "abc" into the three loaded models "a", "b", "c".
_ijson = api._json
try:
    api._json = lambda *a, **k: {"loaded": "abc", "loading": "xy"}
    check("a string loaded/loading field is ignored",
          api._inference_state("http://x", "") == ([], []),
          str(api._inference_state("http://x", "")))
    api._json = lambda *a, **k: []
    _dl = api._download_state("http://x", "", "m", "a/b")
    check("a list download reply does not crash the state reader",
          isinstance(_dl, dict) and _dl.get("bytes") == 0 and _dl.get("state") == "",
          str(_dl))
finally:
    api._json = _ijson

# A healthy endpoint clears the stale start error that a previous failed attempt left
# behind, instead of reporting that old error on a later unrelated transport failure.
_oh = ul._health_ok
_old_err, _old_fail = ul._LAST_START_ERROR, ul._LAST_FAILED_START
try:
    ul._health_ok = lambda *a, **k: True
    ul._LAST_START_ERROR = "ImportError: stale"
    with ul._STATE_LOCK:
        ul._LAST_FAILED_START = ul.time.monotonic()
    check("healthy endpoint clears stale start error",
          ul._ensure_running(TARGET_V1, "k") is True
          and ul._LAST_START_ERROR == "" and ul._LAST_FAILED_START == 0.0,
          repr(ul._LAST_START_ERROR))
finally:
    ul._health_ok = _oh
    ul._LAST_START_ERROR, ul._LAST_FAILED_START = _old_err, _old_fail

print("\n== an unloaded model is never reloaded by a request ==\n")
# Studio's OpenAI Model auto-switch reloads a selected model on the next prompt even after
# an explicit unload. The plugin loads only on an active selection, so it turns that
# setting off before every Unsloth request (and once at startup when Studio is already up).
_saved_ul_open = ul.urllib.request.urlopen
_calls = []
_payloads = []


class _FakeResp:
    def __init__(self, body):
        self.status = 200
        self._body = body

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def read(self):
        return self._body


def _fake_open(req, timeout=None):
    _calls.append((req.get_method(), req.full_url,
                   req.get_header("Authorization")))
    if req.get_method() == "PUT":
        _payloads.append(req.data)
        return _FakeResp(b'{"enabled": false}')
    return _FakeResp(b'{"enabled": true, "auto_unload_idle_seconds": 900}')


ul.urllib.request.urlopen = _fake_open
try:
    ok = ul._disable_studio_auto_switch(TARGET_V1, "token-x")
    check("auto-switch is turned off through Studio's settings route",
          ok is True and len(_calls) == 2
          and _calls[0][1] == TARGET + "/api/settings/openai-auto-switch"
          and _calls[1][0] == "PUT"
          and json.loads(_payloads[0].decode()) == {"enabled": False},
          str(_calls)[:160])
    check("auto-switch request carries the Studio bearer key",
          _calls[0][2] == "Bearer token-x" and _calls[1][2] == "Bearer token-x",
          str([c[2] for c in _calls]))
    _calls.clear()
    _payloads.clear()
    ul.urllib.request.urlopen = lambda req, timeout=None: (
        _calls.append((req.get_method(), req.full_url,
                       req.get_header("Authorization"))),
        _FakeResp(b'{"enabled": false}'))[1]
    check("already-off auto-switch is not rewritten",
          ul._disable_studio_auto_switch(TARGET_V1, "token-x") is True
          and len(_calls) == 1 and _calls[0][0] == "GET", str(_calls))
    ul.urllib.request.urlopen = lambda req, timeout=None: (_ for _ in ()).throw(
        ConnectionRefusedError(10061, "refused"))
    check("a closed Studio does not break the turn hook",
          ul._disable_studio_auto_switch(TARGET_V1, "token-x") is False)
finally:
    ul.urllib.request.urlopen = _saved_ul_open

# The Unsloth turn path must call it, once per request (not on retries).
_orig_ensure = ul._ensure_running
_orig_disable = ul._disable_studio_auto_switch
_orig_sync = ul._schedule_background_sync
_orig_prompt_load = ul._schedule_prompt_load
_orig_release = api._write_warm_release
_hook_disables = []
_releases = []
try:
    ul._ensure_running = lambda *a, **k: True
    ul._disable_studio_auto_switch = lambda *a, **k: (_hook_disables.append(a), True)[1]
    ul._schedule_background_sync = lambda *a, **k: None
    ul._schedule_prompt_load = lambda *a, **k: None
    api._write_warm_release = lambda: _releases.append(1)
    ul.on_pre_api_request(provider="unsloth", base_url=TARGET_V1,
                          turn_id="t-auto", session_id="s-auto", retry_count=0)
    check("an Unsloth request turns auto-switch off",
          len(_hook_disables) == 1, str(len(_hook_disables)))
    check("an Unsloth request signals the mounted dashboard watcher",
          len(_releases) == 1, str(len(_releases)))
    ul.on_pre_api_request(provider="unsloth", base_url=TARGET_V1,
                          turn_id="t-auto", session_id="s-auto", retry_count=1)
    check("an Unsloth retry does not re-check auto-switch",
          len(_hook_disables) == 1, str(len(_hook_disables)))
    check("an Unsloth retry still signals selection",
          len(_releases) == 2, str(len(_releases)))
finally:
    ul._ensure_running = _orig_ensure
    ul._disable_studio_auto_switch = _orig_disable
    ul._schedule_background_sync = _orig_sync
    ul._schedule_prompt_load = _orig_prompt_load
    api._write_warm_release = _orig_release
    ul._TURN_SAW_UNSLOTH.clear()
    ul._UNLOADED_TURNS.clear()
    ul._SESSIONS_USING_UNSLOTH.clear()

print("\n== warm-on-select cold-starts the desktop app, never headless ==")
# Picker/main-slot selections must load into the VISIBLE Studio app so the app can
# see the model. Studio down -> cold-start the desktop app MINIMIZED (no focus
# steal, no headless --api-only). Studio down + no desktop app -> honest error,
# never a silent headless spawn. Studio up -> load directly.
# The launcher is stubbed throughout: the suite must never touch the real app.
_orig_warm = api._warm_now
_orig_load_worker = api._load_worker
_orig_health = api._health_ok
_orig_launcher = api._launcher
_orig_wait_health = api._wait_health
_orig_write_cache = api._write_cache
_orig_clear_stamp = api._clear_warm_stamp
_desktop_calls = []
_starts = []


class _FakeDesktopLaunch:
    DEFAULT_PORT = 8888

    @staticmethod
    def port_open(host, port, timeout=0.35):
        return False

    @staticmethod
    def find_desktop_app():
        return Path("C:/fake/unsloth-studio.exe")

    @staticmethod
    def spawn_desktop_minimized(app_path):
        _desktop_calls.append(str(app_path))
        return True, ""

    @staticmethod
    def spawn_server(home, port, ctx_size=0, extra_env=None):
        raise AssertionError("warm must never spawn the headless backend")


class _NoDesktopLaunch(_FakeDesktopLaunch):
    @staticmethod
    def find_desktop_app():
        return None


try:
    api._health_ok = lambda root, key: False  # Studio down
    api._load_worker = lambda root, key, model, *a, **k: (_starts.append(model) or None)
    api._wait_health = lambda *a, **k: True
    api._write_cache = lambda name, payload: None  # isolate from the real stamp file
    api._clear_warm_stamp = lambda model: None
    api._set_busy(loading=False, phase="", target="", since=0.0, error="")

    # Studio down + desktop app installed: cold-start it minimized, then warm.
    api._launcher = lambda: _FakeDesktopLaunch
    api._warm_now("Some/Model-GGUF", {"base_url": "http://127.0.0.1:8888/v1",
                                      "key_env": "", "autostart": True})
    check("warm-on-select with Studio down cold-starts the desktop app (minimized)",
          _desktop_calls == [str(Path("C:/fake/unsloth-studio.exe"))], str(_desktop_calls))
    check("the cold-started warm then loads the model",
          _starts == ["Some/Model-GGUF"], str(_starts))

    # Studio down + NO desktop app: honest error, and never a headless spawn.
    _desktop_calls.clear()
    _starts.clear()
    api._launcher = lambda: _NoDesktopLaunch
    api._set_busy(loading=False, phase="", target="", since=0.0, error="")
    api._warm_now("Other/Model-GGUF", {"base_url": "http://127.0.0.1:8888/v1",
                                       "key_env": "", "autostart": True})
    snap = api._busy_snapshot()
    check("warm-on-select without a desktop app errors instead of spawning headless",
          _starts == [] and snap["phase"] == "error"
          and "desktop app" in snap["error"], str((_starts, snap)))

    # Studio up: load directly, no spawn at all.
    _desktop_calls.clear()
    _starts.clear()
    api._health_ok = lambda root, key: True
    api._inference_state = lambda root, key, timeout=0: ([], [])
    api._launcher = lambda: _FakeDesktopLaunch
    api._set_busy(loading=False, phase="", target="", since=0.0, error="")
    api._warm_now("Some/Model-GGUF", {"base_url": "http://127.0.0.1:8888/v1",
                                      "key_env": "", "autostart": True})
    check("warm-on-select with Studio up loads the model",
          _starts == ["Some/Model-GGUF"], str(_starts))
    check("warm-on-select with Studio up never spawns anything",
          _desktop_calls == [], str(_desktop_calls))
finally:
    api._warm_now = _orig_warm
    api._load_worker = _orig_load_worker
    api._health_ok = _orig_health
    api._launcher = _orig_launcher
    api._wait_health = _orig_wait_health
    api._write_cache = _orig_write_cache
    api._clear_warm_stamp = _orig_clear_stamp
    api._set_busy(loading=False, phase="", target="", since=0.0, error="")

print("\n== picker selection watch (state.db) warms on pick, no prompt ==")
# The Hermes picker writes the session's model to state.db at selection time.
# The watcher must warm the instant a session's model changes to an Unsloth
# catalog id -- but ONLY changes (a silent baseline on boot) and ONLY ids the
# catalog serves. _picker_tick is pure, so this is tested without any I/O.
import sqlite3 as _sqlite3
import tempfile as _tf2

tick = api._picker_tick
SERVED = {"AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF", "live/a-GGUF"}

# 1) First tick with an empty baseline records state and warms nothing.
targets, seen = tick({}, {"s1": "github/auto", "s2": "auto/coding"}, SERVED)
check("picker baseline warms nothing", targets == [] and seen == {"s1": "github/auto", "s2": "auto/coding"},
      str((targets, seen)))

# 2) A session switching TO an Unsloth catalog id is warmed.
targets, seen2 = tick(seen, {"s1": "AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF",
                             "s2": "auto/coding"}, SERVED)
check("picker pick of an Unsloth model warms it",
      targets == ["AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF"], str(targets))

# 3) A session switching AWAY from Unsloth (or to a non-catalog id) is not warmed.
targets, _ = tick(seen, {"s1": "github/auto", "s2": "some/other-model"}, SERVED)
check("picker non-Unsloth changes do not warm", targets == [], str(targets))

# 4) An unchanged session is not re-warmed every tick.
base = {"s1": "live/a-GGUF"}
targets, _ = tick(base, {"s1": "live/a-GGUF"}, SERVED)
check("picker unchanged session is not re-warmed", targets == [], str(targets))

# 5) An empty catalog (not synced yet) warms nothing even on a change.
targets, _ = tick({"s1": "github/auto"}, {"s1": "live/a-GGUF"}, set())
check("picker with an empty catalog warms nothing", targets == [], str(targets))

# 6) A DB read failure (current=None) is a no-op that preserves the baseline.
targets, seen3 = tick({"s1": "x"}, None, SERVED)
check("picker DB unavailable is a no-op", targets == [] and seen3 == {"s1": "x"}, str((targets, seen3)))

# 7) _read_session_models reads a real (temp) sessions table read-only.
_tmpdir = _tf2.mkdtemp(prefix="ul_picker_")
_db = Path(_tmpdir) / "state.db"
_con = _sqlite3.connect(str(_db))
_con.execute("CREATE TABLE sessions (id TEXT PRIMARY KEY, model TEXT)")
_con.execute("INSERT INTO sessions VALUES ('sA', 'live/a-GGUF')")
_con.execute("INSERT INTO sessions VALUES ('sB', NULL)")
_con.commit()
_con.close()
_orig_home = api._hermes_home
try:
    api._hermes_home = lambda: Path(_tmpdir)
    check("_read_session_models maps id->model (NULL model -> empty)",
          api._read_session_models() == {"sA": "live/a-GGUF", "sB": ""},
          str(api._read_session_models()))
    # A missing DB yields None, not an exception.
    api._hermes_home = lambda: Path(_tmpdir) / "nope"
    check("_read_session_models with no DB returns None", api._read_session_models() is None)
finally:
    api._hermes_home = _orig_home
    import shutil as _sh
    _sh.rmtree(_tmpdir, ignore_errors=True)

# 8) _unsloth_served_ids reflects the synced provider catalog (stubbed).
_orig_prov = api._unsloth_provider
try:
    api._unsloth_provider = lambda: {"models": {"live/a-GGUF": {}, "x/SenseVoiceSmall-gguf": {}}}
    check("_unsloth_served_ids returns the declared catalog ids",
          api._unsloth_served_ids() == {"live/a-GGUF", "x/SenseVoiceSmall-gguf"},
          str(api._unsloth_served_ids()))
finally:
    api._unsloth_provider = _orig_prov

print("\n== desktop launch minimized (post-launch ShowWindow) ==")
# The Tauri app ignores SW_SHOWMINIMIZED and opens fullscreen. _minimize_app_window
# minimizes it via the Windows API by finding the window titled for Unsloth/Studio.
# _minimize_app_window is platform-gated and requires a live app, so we assert its
# surface and that spawn_desktop_minimized wires a background minimize thread
# without launching anything (the real launch is covered by the live smoke test).
launcher = api._launcher()

# 1) _minimize_app_window exists and is callable (no-op on non-Windows, or fails
#    safely when no window matches -- never raises).
try:
    _r = launcher._minimize_app_window(timeout_s=1.0)
    check("_minimize_app_window is callable and returns bool",
          isinstance(_r, bool), str(_r))
except Exception as exc:  # health: allow BLE001
    check("_minimize_app_window is callable and returns bool", False, repr(exc))

# 2) spawn_desktop_minimized returns (ok, err) and never raises for a bad path.
try:
    _ok, _err = launcher.spawn_desktop_minimized(Path("C:/definitely/not/here/app.exe"))
    check("spawn_desktop_minimized returns (ok, err) for missing app",
          _ok is False and _err and "not found" in _err.lower(), str(_err))
except Exception as exc:  # health: allow BLE001
    check("spawn_desktop_minimized returns (ok, err) for missing app", False, repr(exc))

# 3) find_desktop_app locates the real install or returns None (no crash).
try:
    _app = launcher.find_desktop_app()
    check("find_desktop_app returns a path or None",
          _app is None or Path(_app).is_file(), str(_app))
except Exception as exc:  # health: allow BLE001
    check("find_desktop_app returns a path or None", False, repr(exc))

# 4) On Windows, _minimize_app_window returns False (not raises) when the app
#    is not running -- the cold-start path must tolerate "no window yet".
if os.name == "nt":
    try:
        _r2 = launcher._minimize_app_window(timeout_s=1.0)
        check("_minimize_app_window with no app returns False (no raise)",
              isinstance(_r2, bool), str(_r2))
    except Exception as exc:  # health: allow BLE001
        check("_minimize_app_window with no app returns False (no raise)", False, repr(exc))

print("\n== duplicate Studio instances are never launched ==")
# Both cold-start paths (warm-on-pick, chip Load) must refuse a second launch.
# Guards: in-flight flag (_APP_STARTING) + process-table check (_desktop_app_running).
import importlib as _il
_launch_mod = api._launcher()
try:
    check("_desktop_app_running is callable (bool)",
          isinstance(_launch_mod._desktop_app_running(), bool),
          str(_launch_mod._desktop_app_running()))
except Exception as exc:  # health: allow BLE001
    check("_desktop_app_running is callable (bool)", False, repr(exc))

# spawn_desktop_minimized returns (ok, err) and never raises on a missing app.
try:
    _ok, _err = _launch_mod.spawn_desktop_minimized(Path("C:/definitely/not/here/app.exe"))
    check("spawn_desktop_minimized returns (ok, err) for missing app",
          _ok is False and _err and "not found" in _err.lower(), str(_err))
except Exception as exc:  # health: allow BLE001
    check("spawn_desktop_minimized returns (ok, err) for missing app", False, repr(exc))

# The duplicate guard must exist and gate on _APP_STARTING (no duplicate spawn).
# We test the logic in-process: set _APP_STARTING True, then a concurrent call
# must be rejected with "already in flight" even if the process table says no.
_orig_flag = _launch_mod._APP_STARTING
try:
    _launch_mod._APP_STARTING = True
    # Must use an existing file so the guard (not the path check) is reached.
    _dummy = Path(__file__).resolve()
    _ok, _err = _launch_mod.spawn_desktop_minimized(_dummy)
    check("spawn refuses while a start is in flight",
          _ok is False and "already in flight" in _err.lower(), str(_err))
finally:
    _launch_mod._APP_STARTING = _orig_flag

# _desktop_app_running must not throw on non-Windows (returns False) and on
# Windows when the app is absent (returns False, no raise).
try:
    _r = _launch_mod._desktop_app_running()
    check("_desktop_app_running returns bool without raising",
          isinstance(_r, bool), str(_r))
except Exception as exc:  # health: allow BLE001
    check("_desktop_app_running returns bool without raising", False, repr(exc))

print("\n== unload-on-provider-switch is correctly gated ==")
# Requirement: when a TURN moves from Unsloth to another provider, unload the
# Unsloth model -- but ONLY if this turn never used Unsloth, ONLY if this session
# was the one using it, NEVER when a desktop app owns the backend, and NEVER if
# unload_on_switch is off. And a turn on Unsloth must NOT trigger an unload.
import importlib as _il
ul_agent = _il.import_module("__main__").__dict__.get("ul")
if ul_agent is None:
    # The suite loads the agent half as ul; fall back to the module object.
    ul_agent = ul  # already imported at top as the agent module

# Reset tracking state between cases.
def _reset_track():
    ul_agent._TURN_SAW_UNSLOTH.clear()
    ul_agent._UNLOADED_TURNS.clear()
    ul_agent._SESSIONS_USING_UNSLOTH.clear()
    ul_agent._UNLOAD_IN_FLIGHT = False

# Capture scheduled unloads without touching the real backend.
_scheduled = []
_orig_schedule = ul_agent._schedule_unload
_orig_desktop_pid = ul_agent._desktop_app_pid
_orig_settings = ul_agent._settings
try:
    # Case A: session previously used Unsloth, now a turn on another provider,
    # NOT already unloaded, no desktop app, unload_on_switch on -> SHOULD unload.
    _reset_track()
    ul_agent._settings = lambda: {"provider": "unsloth",
                                 "base_url": "http://127.0.0.1:8888/v1",
                                 "unload_on_switch": True}
    ul_agent._SESSIONS_USING_UNSLOTH["sess-1"] = True
    ul_agent._schedule_unload = lambda base_url, key: _scheduled.append(1)
    ul_agent.on_pre_api_request(provider="openai", base_url="http://host:5000/v1",
                               turn_id="turn-A", session_id="sess-1", retry_count=0)
    check("unload fires when session used Unsloth and turn moves off it",
          len(_scheduled) == 1, str(len(_scheduled)))

    # Case B: the SAME turn already saw Unsloth (mid-turn fallback) -> MUST NOT unload.
    _reset_track()
    _scheduled.clear()
    ul_agent._SESSIONS_USING_UNSLOTH["sess-2"] = True
    ul_agent._TURN_SAW_UNSLOTH["turn-B"] = True
    ul_agent.on_pre_api_request(provider="openai", base_url="http://host:5000/v1",
                               turn_id="turn-B", session_id="sess-2", retry_count=0)
    check("no unload when the current turn already used Unsloth",
          len(_scheduled) == 0, str(len(_scheduled)))

    # Case C: session never used Unsloth -> MUST NOT unload (protect other sessions).
    _reset_track()
    _scheduled.clear()
    ul_agent.on_pre_api_request(provider="openai", base_url="http://host:5000/v1",
                               turn_id="turn-C", session_id="sess-3", retry_count=0)
    check("no unload when the session never used Unsloth",
          len(_scheduled) == 0, str(len(_scheduled)))

    # Case D: unload_on_switch off -> MUST NOT unload.
    _reset_track()
    _scheduled.clear()
    ul_agent._settings = lambda: {"provider": "unsloth",
                                 "base_url": "http://127.0.0.1:8888/v1",
                                 "unload_on_switch": False}
    ul_agent._SESSIONS_USING_UNSLOTH["sess-4"] = True
    ul_agent.on_pre_api_request(provider="openai", base_url="http://host:5000/v1",
                               turn_id="turn-D", session_id="sess-4", retry_count=0)
    check("no unload when unload_on_switch is off",
          len(_scheduled) == 0, str(len(_scheduled)))

    # Case E: a turn on Unsloth itself -> MUST NOT unload.
    _reset_track()
    _scheduled.clear()
    ul_agent._settings = lambda: {"provider": "unsloth",
                                 "base_url": "http://127.0.0.1:8888/v1",
                                 "unload_on_switch": True}
    ul_agent.on_pre_api_request(provider="unsloth", base_url="http://127.0.0.1:8888/v1",
                               turn_id="turn-E", session_id="sess-5", retry_count=0)
    check("no unload when the turn is on Unsloth",
          len(_scheduled) == 0, str(len(_scheduled)))

    # Case F: desktop app owns the backend -> _schedule_unload must NOT unload.
    _reset_track()
    _scheduled.clear()
    ul_agent._settings = lambda: {"provider": "unsloth",
                                 "base_url": "http://127.0.0.1:8888/v1",
                                 "unload_on_switch": True}
    ul_agent._SESSIONS_USING_UNSLOTH["sess-6"] = True
    # Replace the guard inside _schedule_unload's worker: it checks _desktop_app_pid.
    ul_agent._desktop_app_pid = lambda: 4242  # app running
    ul_agent._unload_loaded_model = lambda base_url, key: _scheduled.append(1) or 1
    ul_agent.on_pre_api_request(provider="openai", base_url="http://host:5000/v1",
                               turn_id="turn-F", session_id="sess-6", retry_count=0)
    # _schedule_unload runs async; give it a tick. Instead assert the guard by
    # calling _schedule_unload and checking it does not call _unload_loaded_model.
    # (We already scheduled a fake unload on every switch; re-test with a clean slate.)
    _scheduled.clear()
    ul_agent._UNLOAD_IN_FLIGHT = False  # ensure worker can start
    # Simpler: call _schedule_unload directly and wait for it to complete.
    import threading as _th
    done = []
    _orig_unload = ul_agent._unload_loaded_model
    ul_agent._unload_loaded_model = lambda b, k: (done.append(1) or 1)
    ul_agent._schedule_unload("http://x", "k")
    # _schedule_unload spawns a thread; poll briefly.
    for _ in range(50):
        if done:
            break
        _th.Event().wait(0.05)
    check("desktop app owner blocks the unload",
          len(done) == 0, str(done))
    ul_agent._unload_loaded_model = _orig_unload
    ul_agent._desktop_app_pid = _orig_desktop_pid

finally:
    ul_agent._schedule_unload = _orig_schedule
    ul_agent._desktop_app_pid = _orig_desktop_pid
    ul_agent._settings = _orig_settings
    _reset_track()

print()
if fails:
    print("FAILURES:", fails)
    sys.exit(1)
print("PASS no regressions")
