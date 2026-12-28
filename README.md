# unsloth-lifecycle

Keeps Unsloth Studio usable from Hermes when the Studio desktop app is closed.

Two independent problems, two independent fixes:

| Problem | Fix |
|---|---|
| Unsloth's models disappear from / go stale in the model picker | Mirror the server's real catalog into `providers.unsloth.models` |
| A turn fails with `APIConnectionError` because nothing listens on :8888 | Start the Studio API headless when a turn is about to use it |

## Why models vanish from the picker

A `providers.<slug>:` row only live-probes its `/v1/models` when the row is the
*current* provider (or the caller asked for a full `?refresh=1`), and the probe
budget is 1.5–5 s. Unsloth's catalog endpoint is slow — measured on this host:
**~43 s** the first time it is asked on a cold server, **~5 s** once warm, <1 s
after that. The probe times out, so the picker falls back to whatever `models:`
happens to declare. Adding a model in Studio then never shows up in Hermes.

The plugin keeps that declaration in sync with the real catalog, so the picker is
correct whether the server is up, down, cold or warm. It also sets
`models_discovered: true`, which is the canonical marker telling Hermes this
mapping is Hermes's own discovered catalog rather than a user-curated allowlist,
so a later successful live probe is free to refresh it.

## Why the API is not running

Unsloth Studio's server is owned by its Tauri desktop app. Closing the app sends
`POST /api/shutdown` and port 8888 goes dark. Nothing restarts it, so every
Hermes turn fails with a connection error until you relaunch Studio by hand.

The plugin starts it headless instead: `studio --api-only` via Studio's own
managed interpreter, detached, with no console window, then waits for
`/api/health` before letting the request go out.

## How it hooks in

`pre_api_request` fires once per real API call. When the request targets Unsloth
(matched by provider slug **or** endpoint, so a `model.provider: custom` launch
pointed at :8888 works too):

1. **Synchronous:** if the port is dead, spawn the server and wait up to 14 s for
   health. This must block — the call cannot succeed without it.
2. **Background:** refresh the catalog on a daemon thread. Deliberately *not*
   synchronous: `pre_api_request` is abandoned at `plugins.hook_callback_timeout`
   (30 s default), and a cold catalog read can exceed that.

A one-shot sync also runs at plugin load, but only probes — it never starts the
server, so a plain Hermes boot does not grab VRAM for a provider you may never
select.

## Settings

All optional, under `plugins.entries.unsloth-lifecycle.settings`:

| Key | Default | Meaning |
|---|---|---|
| `provider` | `unsloth` | The `providers.<slug>` block to manage |
| `base_url` | unset: from that block | Studio endpoint (control routes are derived from its root); setting it here overrides `providers.<slug>.base_url` |
| `key_env` | unset: from that block | Env var holding the Studio API key; setting it here overrides `providers.<slug>.key_env` |
| `autostart` | `true` | Start the server on demand |
| `sync_models` | `true` | Keep `models:` in sync with the served catalog |
| `unload_on_switch` | `true` | Unload the Studio model when a turn runs on another provider |
| `studio_home` | auto-detected | A non-default Studio install path |

## Statusbar chip (desktop app)

The desktop half adds one chip to `statusBar.right` — `Unsloth <model>`, `Unsloth idle`,
`Unsloth off`, or `Unsloth ?` when its backend is unreachable. Its menu has two parts:

- **Models** — every chat model available: the declared catalogue first
  (`providers.unsloth.models`), then Studio's own local inventory (`/api/models/local`,
  cached 5 min) with the same chat-only filter. Each row carries the action for that model:
  a non-resident row is **Load** (starts Studio headlessly with `--api-only` if needed, loads
  that id; when the route refuses because its weights are not on disk, the row changes to
  `Load (downloads)` and a second click fetches them first); the loaded model's row is
  **Unload** (`POST /unload`, frees VRAM now,
  whoever owns the backend). The working row spins and a phase line reports progress
  (`Starting Unsloth…`, `Downloading x / y GB`, `Loading <model>…`). There is no
  separate Load/Unload control anywhere else in the menu.
- **Unload when a turn uses another provider** — toggles `unload_on_switch`. The automatic
  path stays gated on app ownership; the manual Unload does not.

Failures surface as one short line under the toggle (a refused unload, a load/start error,
or the "window below 64K" warning) and vanish once that state is gone.

This half is opt-in by design — a folder carrying `.hermes-package.json` inventories as
`disabled` regardless of `defaultEnabled`, so enable it once under **Capabilities →
Plugins** after a Rescan (or app restart). The Python half needs no such toggle.

Layout:

```
unsloth-lifecycle/
  plugin.yaml            agent half manifest
  __init__.py            hooks: autostart, catalog sync, unload-on-switch
  desktop/plugin.js      statusbar chip (copied to desktop-plugins/ by the shell)
  dashboard/plugin_api.py  /status, /unload, /settings
  dashboard/manifest.json  api wiring; tab.hidden because the UI is the chip, not a tab
  tests_regress.py       regression suite (safe against a live install)
  _runtime.json          agent -> dashboard diagnostics (gitignored)
  _settings_override.json dashboard -> agent toggles (gitignored)
```

## Failing loudly

A dead backend used to surface as a bare *connection refused*. The plugin registers
`transform_api_error_classification` and, when a transport-level failure names this
endpoint, attaches an actionable message: whether autostart is disabled, the last start
failure (if it happened in the last 10 minutes), and where to look. Two guards make that
safe — the hook **replaces** the built-in verdict rather than decorating it, so it:

- declines unless `status_code` is falsy (never overrides an HTTP verdict) and the error is
  transport-level, and
- declines unless the message actually names this endpoint, matching either the root URL or
  `host` and `port` together (real clients spell it `host='127.0.0.1', port=8888`, not
  `127.0.0.1:8888`).

It returns `reason: "timeout"`, which is exactly what core's transport verdict already is
(`_V_TIMEOUT`, with no hint overrides), so recovery behaviour is unchanged.

## Tests

```bash
cd "$HERMES_HOME/plugins/unsloth-lifecycle"
python tests_regress.py          # 162 checks, exit 1 on any failure
```

`tests_regress.py` covers the parsers, URL/endpoint resolution, provider matching, the
turn-tracker bound, the fallback guard, the app-ownership guard, every decline path of the
classification hook, the dashboard routes (with I/O stubbed), and package wiring. It never
starts, stops or unloads a real model, so it is safe to run against a live Hermes.

It already earned its keep: it caught the unload tracker trimming from a `set` (arbitrary
eviction, so a turn could unload twice) and the endpoint match above, which never fired on
real httpx error strings.


## Two files, one writer each

Hermes' `_CONFIG_LOCK` is a **process-local `RLock`**. The agent and the dashboard are
separate processes, and both used to read-modify-write `config.yaml` — the agent for the
catalog sync, the dashboard for the chip's toggle — so either change could silently
overwrite the other. Rather than add a cross-process lock, each half now owns exactly one
file and never writes the other's:

| File | Writer | Reader | Holds |
|---|---|---|---|
| `_settings_override.json` | dashboard | agent | `unload_on_switch`, `autostart` |
| `_runtime.json` | agent | dashboard | last start error/time, spawn/unload/sync times, catalog count |

The agent merges the override over the config defaults (so `config.yaml` stays the
documented home for the defaults), and the dashboard serves the runtime file to the chip as
`status.diagnostics`. Both live beside the plugin and are gitignored.

## The chip shows what happened

`/status` carries a `diagnostics` block the chip renders under **Last activity**: the last
start failure (the same text the classification hook explains a turn with), catalog size and
how long ago it synced, and when the model was last unloaded. The interval follows what is actually happening: **1 s** while a load or a backend start is
in flight, **3 s** when the backend is up, **2 s** when it is down — a poll is ~78 ms of local
HTTP, so waiting 5 s to notice that Studio finally came up is pure delay, and the whole point
is to make the menu usable the instant the app appears.

`/status` deliberately probes only `/api/health` and `/api/inference/status` (plus a cached
process-table lookup). It does **not** call `/v1/models`: that endpoint measured 2,502 ms and
timed out at the 2.5 s probe budget, which made a poll take 2,347 ms and made staleness
detection unreliable. Staleness now comes from `providers.unsloth.models`, which the agent's
sync prunes against the live catalog, so `/status` is ~78 ms with two HTTP calls.

## A started backend is not a serving one

Studio answers `/v1/chat/completions` with **404 while no model is resident**. Its
**Model auto-switch** setting (`openai_api_auto_switch_model`) reloads a model on any
request — including a model still selected in another session after an explicit unload —
and is coupled to Studio's idle unload. The plugin therefore keeps that setting **off**
through Studio's own settings route (once when it sees a healthy Studio, and before every
Unsloth request): only an active model selection may load a model, and an unloaded model
stays unloaded even when another session sends a prompt. So a backend this plugin starts
on its own will 404 every turn until a model is actively loaded — and because Hermes
falls back down the provider chain, the turn still *succeeds*, just not locally. That is
silent and expensive, so:

- the menu's model list comes from `providers.unsloth.models`, **not** from a running
  Studio: it works with the app closed. Studio's `/api/models/local` is consulted only to
  classify an id (chat vs embedding/TTS/STT), and is skipped entirely while the backend is
  down so a closed app costs no HTTP per poll (cached 5 min otherwise; one call measured
  ~1.4 s).
- **the provider list Hermes offers is chat-only too.** The same shared filter
  (`unsloth_catalog.py`, one implementation for both halves) is applied by the catalog sync
  before it writes `providers.<name>.models`, so the picker and the chip's menu cannot
  disagree. Verified live: 13 declared ids -> 5 offered.
- **Download & load is one click.** If the chosen model's weights are absent the worker fetches
  the smallest *full* quant (`POST /api/hub/download`), reports real progress
  (`/api/hub/gguf-download-progress` + `download-status`) as `busy.download`, checks free disk
  first, then loads and waits for residency. LoRA/adapter, mmproj and `experimental/` variants
  are skipped: the smallest entry in one repo is a 0.68 GB LoRA that cannot answer a request.
- the chip's **Load model** action loads the model Hermes will ask for
  (`providers.unsloth.model`), and it is manual on purpose: grabbing VRAM on a guess is your
  call. Two behaviours matter:
  - **it starts Studio headlessly if nothing is running** (`--api-only`, `CREATE_NO_WINDOW`),
    so one click goes from "Unsloth closed" to "model resident" with no GUI. Measured on
    this host: spawn returns instantly, backend healthy in ~14 s.
  - **it is asynchronous.** Booting Studio plus pulling a GGUF into VRAM is minutes, so
    `/load` accepts and returns; progress is read back from `/status` (`busy.phase`:
    `starting` → `waiting` → `loading` → `waiting-resident` → `done`). `done` means the model
    is in Studio's `loaded` list, not that a 200 came back — the endpoint answers 200
    immediately while the weights are still streaming.
  - the menu only offers **chat-capable** models: embedding/TTS/STT/music entries are
    filtered out (Studio's `task`/`audio_type`, plus name markers, because Studio labels
    `embeddinggemma` as `text-generation` and does not list the bundled audio models at all).
  - a model whose weights are only **partly on disk** is refused with an explanation: Studio
    would turn that "load" into a multi-GB download holding its inference lock (observed: 27
    minutes, flat VRAM, no files).
- a **deleted** model cannot be advertised. The catalog sync used to spare the provider's
  selected default from pruning, which cannot tell "deliberately pinned" from "GGUF deleted":
  a removed model stayed in `models:` forever, the picker offered an id that 404s, and the
  chip faithfully reported it as what Hermes asks for. The live catalog is now the only
  evidence of what is servable, so a pin absent from it is pruned with a warning naming the
  fix (`hermes config set providers.unsloth.model <id>`).
- `/status` reports `configured_model` and `default_stale` alongside `default_model`, so the
  chip names a model that actually exists and says plainly when the configured default is
  gone instead of substituting silently.
- it stays enabled whenever the model **Hermes will request** is not the one resident —
  `/status` reports `default_model` for exactly that comparison. Studio keeps whatever was
  last picked, so "something is resident" is frequently the wrong model, and a load button
  disabled on that basis is dead precisely when it is useful. The item is labelled with the
  model it would load (`Load LFM2.5-24B…`).
- app ownership does **not** disable it: loading is additive and cannot interrupt anything
  the app is doing. Only unload is destructive, and only unload is refused on that basis.
- the menu says so plainly when nothing is resident: *"Unsloth turns 404 and fall back to
  another provider."*

Loading is slow by nature, so the route allows 600 s and the chip passes an explicit
`timeoutMs` rather than the bridge's 30 s default.

## Context comes from Studio, never from this plugin

Studio stores load settings **per model variant**, keyed `"<repo>:<variant>"` in its own store
(`app_settings.openai_api_auto_switch_overrides`: `custom_context_length`, `llama_extra_args`,
`kv_cache_dtype`, …), and applies them only when a load request **names that variant**. That
one fact explains the whole class of failures this plugin used to have:

| Load request | Result on this host |
|---|---|
| `model_path` only, no variant | Studio defaults: **8192** context → "context too short" on a one-word prompt; **211 s** to load |
| `use_saved_settings` + `gguf_variant` | the saved settings: **256000** context, **~113 s** to load |

So the load names the variant and passes **no context of its own**. Variant choice:

1. the variant Studio last loaded for that repo (`last_local_model_load`), if it has saved settings;
2. else the only configured variant on disk;
3. else, if several are configured, the one Hermes itself requests, then the smallest by size.
   *Not* the largest saved context — that pulled in a stale 512k entry that was never intended.

The plugin has **no context setting**. An earlier `ctx_size` knob (defaulted to 65536 and passed
as `LLAMA_ARG_CTX_SIZE` on spawn) was a second source of truth that silently overrode the user's
saved value; it is gone from the settings, the launcher and the dashboard route.

Verify with a prompt past the old default — the failure mode was invisible to a short one:

```bash
# ~10k tokens: passes with the saved 256k context, would fail at the old 8192 default
```
Measured live: `hi` → real reply (16 prompt tokens); ~10,833-token prompt → `BIG_CTX_OK`.

## Verification

```bash
# 1. models stay in the picker with the server STOPPED
curl -s -X POST -H "Authorization: Bearer $KEY" http://127.0.0.1:8888/api/shutdown
# ... wait ~12s, confirm :8888 is closed, then:
curl -s -H "Authorization: Bearer $GATEWAY_KEY" \
  "http://127.0.0.1:8642/api/model/options?refresh=1" | jq '.providers[]|select(.slug=="unsloth").models|length'

# 2. a turn starts the server and still succeeds
hermes chat -q "Reply with exactly: OK" --provider unsloth \
  -m "AtomicChat/LFM2.5-24B-A2B-Uncensored-GGUF" -Q --max-turns 2
```

**Always pass `-m` with `--provider`.** `--provider unsloth` alone does *not*
select the configured `providers.unsloth.model`; the turn silently runs on the
global default provider instead and looks like a pass. Confirm what actually
served it:

```sql
select model, billing_provider, billing_base_url from sessions order by started_at desc limit 1;
```

`billing_base_url = http://127.0.0.1:8888/v1` (usually with `billing_provider =
custom`) is the only proof the local server answered.

## Gotchas this plugin already handles

- **`PYTHONPATH` leak.** Hermes runs with its own venv on `PYTHONPATH`; a spawned
  child inherits it and Studio's interpreter then imports Hermes's `pydantic_core`
  against its own `pydantic`:
  `ImportError: cannot import name 'ArgsKwargs' from 'pydantic_core._pydantic_core'`.
  The spawn strips `PYTHONPATH`/`PYTHONHOME`/`VIRTUAL_ENV`/conda vars.
- **`base_url` has a `/v1` suffix.** Control routes (`/api/health`) hang off the
  root; naive concatenation yields `/v1/api/health`, which 404s and reads as
  "server down" forever. A scheme-less endpoint (`127.0.0.1:8888/v1`) is also
  normalised to `http://` identically by both halves; an explicit plugin `base_url`
  wins over `providers.<slug>.base_url`, which is only the fallback when unset.
- **Studio silently falls back to another port.** `studio --api-only` runs with
  `abort_if_own_studio=False`, so a spawn onto an occupied port does not abort — it
  binds 8889/8890/… that Hermes never talks to, leaving a stray server eating VRAM.
  The plugin probes whether the port is *bound* before spawning: bound-but-unhealthy
  means it is still starting, so wait rather than duplicate.
- **An external shutdown is not a failed start.** The desktop app can send
  `POST /api/shutdown` to a server the plugin started. Backoff therefore tracks
  *failed* starts only; gating every start meant a healthy-then-killed server could
  not be restarted for the full 120 s window.
- **Config shapes vary.** `models:` may be a dict (id → metadata), a list, or a
  comma string; reading it with `list()` yields individual characters on the string
  form, and an id-less dict entry produced a **blank id** that was written back into
  config. All three go through one reader, blank ids are dropped, and per-model
  metadata survives the rewrite.
- **A deleted model lingered forever.** Only *additions* were synced originally, so a
  removed GGUF stayed in the picker as an id that 404s. Ids the server no longer
  serves are now dropped — except the provider's selected default, which is kept so a
  pinned-but-temporarily-unloadable model is never yanked from the saved selection.
- **The first sync after every cold start failed.** Sync runs off the turn path but was
  still using the 8 s turn budget, while a cold `/v1/models` measures ~43 s. It now uses
  a 60 s background budget (`SYNC_CATALOG_TIMEOUT_S`), so the picker is correct right
  away rather than only after something else warmed the catalog.
- **A foreign process on the port cost 14 s per turn.** The bound-but-unhealthy wait is
  now remembered for 60 s and cleared as soon as the endpoint answers health.
- **A visible cmd window popped up on every start.** The spawn used
  `DETACHED_PROCESS | CREATE_NO_WINDOW`, and Windows **ignores `CREATE_NO_WINDOW` when
  `DETACHED_PROCESS` is set** — the child gets *no* console, so the first grandchild that
  wants one (llama-server, or any Studio subprocess) allocates a new **visible** window.
  Reproduced: same launcher, old flags → a window titled with the python.exe path; new
  flags → nothing. Fixed by dropping `DETACHED_PROCESS` and keeping `CREATE_NO_WINDOW`
  (an invisible console that grandchildren inherit) plus `STARTUPINFO`/`SW_HIDE`, matching
  what Studio's own `windows_hidden_subprocess_kwargs()` does. Detaching was never what
  kept the server alive — a Windows child outlives its parent either way (verified both).
- **A backend the app adopts lacked desktop parity.** Unsloth's Tauri app spawns its
  backend with `UNSLOTH_STUDIO_DESKTOP_OWNER_TOKEN`/`_KIND=tauri`, which is what enables
  stdio MCP servers on loopback and frontend serving for a live Remote-access tunnel. A
  plain headless spawn has neither, so when the running app adopts that server it silently
  loses both features. The plugin now passes the app's own secret and PID **when the app is
  running** — the backend then behaves exactly like one the app started, parent watchdog
  included (correct: it should die with its owner). With the app **closed** it passes
  nothing, so a headless backend still outlives Hermes.
- **Non-string model ids are dropped.** A `models:` list can carry `{"id": null}` or a bare
  number; `str()` on those invented ids like `"None"` and `"7"`, which then got written back
  into `config.yaml` as real models. Only string ids count now, and a non-str/non-dict list
  entry no longer raises.
- **Loopback hostnames are equivalent.** `localhost`, `127.0.0.1` and `::1` all match, so a
  `model.provider: custom` launch pointed at Studio one way still gets autostart when the
  plugin's own endpoint is spelled the other way.
- **The ownership guard is not Windows-only.** Windows uses a Toolhelp snapshot (a
  `tasklist` subprocess measured 481 ms); other platforms use one `ps` pass. Without that,
  the guard would silently vanish on the macOS/Linux builds the manifest advertises, and an
  unload could interrupt the Studio app there.
- **Unload waits are sized for real teardowns.** Studio documents 160 s for a 600 GB GGUF,
  so both the agent call and the dashboard route allow 200 s, and the chip passes an explicit
  `timeoutMs` — the bridge's default 30 s budget would have reported failure on a large model
  while its unload was still progressing.
- **Boolean settings arrive as strings.** `hermes config set` can store `"false"`,
  which is truthy; flags are coerced through the same tolerance core uses.
- **Config churn.** The id comparison is set-based and preserves existing order, so a
  turn does not rewrite `config.yaml` when nothing changed.
- **Concurrency.** Only one start, one sync and one unload in flight per process; the turn
  trackers are bounded at 128 ids and trimmed under the lock, oldest first (a `set` would
  evict arbitrarily — measured 500 entries after 500 cross-provider turns before bounding).
- **The halves never share a config write.** See below.

## Unload on provider switch

There is no `on_model_switch` hook in Hermes, but `pre_api_request` carries the active
`provider`, a `turn_id` and a `session_id` on every call. That is enough:

- **Session-scoped.** A session that sent an Unsloth request is remembered, and only when
  *that* session then sends a turn on another provider does the plugin run a background
  `POST /api/inference/unload` for whatever Studio has resident (and clear the mark).
  Changing the provider in a different session or chat — one that never had Unsloth in
  use — does not unload, so a resident model another chat is using stays loaded. A turn
  with no `session_id` never triggers an unload.
- A turn that **did** use Unsloth — including a mid-turn fallback where Unsloth failed and
  another provider answered — never unloads. Without that guard, the first fallback would
  yank the model out from under the same turn.
- At most one unload per turn, coalesced, off the turn path.
- **Never unloads a desktop-app-owned backend.** When the app is running it owns the
  server and its model; yanking the model would interfere with normal Unsloth use. Only a
  headless, Hermes-owned backend is unloaded. Set `unload_on_switch: false` to disable
  entirely. The request-driven **Model auto-switch** setting is still kept off (on either
  backend owner) so a prompt cannot reload a model that was unloaded.

Measured end to end: after switching a turn to `commandcode`, the model was unloaded and
VRAM dropped from **21,708 MiB to 2,389 MiB**, with the plugin logging the unload. A direct
call to `POST /api/inference/unload {"model_path": id}` took the same server from 21,184 to
2,087 MiB, confirming the API itself frees the memory rather than just clearing state.

## Warm on select

Selecting an Unsloth model as the main model in Hermes warms that exact model immediately,
without waiting for the first turn. There is no model-selected plugin hook, so the dashboard
backend watches `config.yaml`'s `(mtime, size)` once a second (one `stat`; the file is parsed
only when it changes) and reacts when the main assignment moves to the Unsloth provider — by
provider slug or by endpoint, read from `model.provider` / `model.default` / `model.base_url`
(what the picker and Settings write). It then runs the same load path as the chip's Load
button for the picked model, but **never downloads**: weights must already be on disk. The
provider's own pin (`providers.unsloth.model`) and whatever Studio last loaded are ignored
when choosing the target — a different resident model is replaced by the pick for main, and a
new pick made while an older load is still running is queued and warmed as soon as that load
settles. The first assignment seen after start is the baseline, so a plain Hermes boot still
never starts Studio; `autostart: false` is honoured; and the 240 s per-target cooldown only
dedupes the identical event while Studio is empty (a real switch is never swallowed).
Because Studio's request-driven model auto-switch is kept **off**, a model that was
unloaded stays unloaded when another session (where it is still selected) sends a prompt;
the next active pick is what warms it again.

## Performance

The hook fires before every API request, so its bookkeeping is memoized rather than
recomputed:

| Read | Before | After |
|---|---|---|
| settings (config parse) | ~2 ms + a second parse from `_studio_home` | ~0.07 ms |
| API key (`~29 KB .env` re-read) | ~0.4 ms | ~0.07 ms |
| Studio install lookup | ~7.6 ms | ~0.00 ms |
| desktop-app probe | **481 ms** (`tasklist` subprocess) | **21 ms** (Toolhelp walk), 0.003 ms cached |
| **whole hook, healthy + cached** | **~18 ms** | **~0.22 ms** |

The desktop-app probe is a direct `CreateToolhelp32Snapshot` walk rather than a
`tasklist` subprocess — spawning `tasklist` measured 481 ms here because it enumerates
every process. The walk runs only off the turn path (inside the unload thread), and the
dashboard's read-only `/status` memoizes it for 10 s because the chip polls every 5 s.
`/unload` always re-checks live: it destroys state, so ownership must not come from a
cache. On an Unsloth turn the hook also reads Studio's `openai-auto-switch` setting before
the API call (one local GET; a PUT only when it is on), so a request can never reload an
unloaded model.

Each memo is keyed on the file's `(mtime, size)`, so an edit to `config.yaml` or `.env`
invalidates it; `_studio_home` uses a 60 s TTL because a moved install is rare.
