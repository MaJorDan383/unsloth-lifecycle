/**
 * Unsloth lifecycle — desktop half.
 *
 * A status-bar chip showing whether the local Unsloth Studio backend is up and which
 * model it holds. The menu has two things:
 *
 *   1. **Models** — every chat model available (declared catalogue + Studio's local
 *      inventory). Each row is a Load button: if Studio is not running it cold-starts the
 *      desktop app (minimized, no focus steal) and loads that model into it, so the app can
 *      see what is resident; if the weights are not on disk the row switches to a
 *      confirmed Load (downloads) action. The row of the model that is loaded is the
 *      Unload button instead (same spot, same
 *      row) and frees VRAM now. Spinner on the working row, plus a phase line while a
 *      start, download or load runs. There is no other Load/Unload control in the menu.
 *   2. the auto-unload toggle ("Unload when a turn uses another provider").
 *
 * Why the chip exists next to the Python half: the agent half starts Studio when a turn
 * needs it and unloads after the user moves away. Those are "after the fact" — this chip
 * frees the VRAM at the moment the user switches, or loads the model ahead of the turn.
 *
 * Data: GET /api/plugins/unsloth-lifecycle/status (dashboard half reads Studio directly).
 * POST /load, POST /unload free/claim VRAM; POST /settings toggles unload_on_switch.
 *
 * Plain ESM, loaded uncompiled — UI is jsx() calls, not JSX syntax.
 *
 * SDK notes (verified against the installed SDK, same as the Strata chip):
 *   - `jsx` comes from 'react/jsx-runtime', not from the SDK.
 *   - Only five DropdownMenu parts ship (Menu/Content/Item/Separator/Trigger).
 *   - `ctx.rest(path, opts)` is the only door to this plugin's backend.
 */

import {
  cn,
  Codicon,
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuSeparator,
  DropdownMenuTrigger,
  useQuery
} from '@hermes/plugin-sdk'
import { useEffect, useRef, useState } from 'react'
import { jsx } from 'react/jsx-runtime'

const ID = 'unsloth-lifecycle'
// A poll is two local HTTP calls (~78 ms), so waiting a whole 5 s to notice that Studio
// finally came up is pure delay. Poll hard only while something is actually changing.
const BUSY_POLL_MS = 1000     // a load or a backend start is in flight
const POLL_MS = 3000          // backend up
const DOWN_POLL_MS = 2000     // backend down: notice a fresh launch within ~2 s
const NOTE = 'px-2 pb-1 text-xs text-muted-foreground'
const MENU_LABEL =
  'px-2 py-1 text-[0.6875rem] font-semibold uppercase tracking-wide text-muted-foreground'

/** "AtomicChat/LFM2.5-24B-A2B-Uncensored-GGUF" -> "LFM2.5-24B-A2B-Uncensored" */
function shortModel(id) {
  if (!id) return ''
  const text = String(id)
  const base = text.split(/[\\/]/).filter(Boolean).pop() || text
  return base.replace(/-GGUF$/i, '')
}

/** {bytes,total,percent} -> "Downloading 12.4 / 27.8 GB (45%)" */
function downloadLabel(d) {
  if (!d) return 'Preparing download…'
  const gb = (n) => `${(Number(n || 0) / 1e9).toFixed(1)} GB`
  if (!d.total) return d.quant ? `Downloading ${d.quant}…` : 'Preparing download…'
  return `Downloading ${gb(d.bytes)} / ${gb(d.total)} (${Math.round(Number(d.percent) || 0)}%)`
}

function label(state) {
  if (!state || state.ok === false) return 'Unsloth ?'
  if (!state.server_up) return 'Unsloth off'
  if (state.loaded && state.loaded.length) {
    // A config that names a model the server does not serve must not look healthy.
    if (state.default_stale) return `${shortModel(state.loaded[0])} · stale`
    return `Unsloth ${shortModel(state.loaded[0])}`
  }
  return 'Unsloth idle'
}

function UnslothChip({ ctx }) {
  const [pollMs, setPollMs] = useState(POLL_MS)
  const status = useQuery({
    queryKey: [ID, 'status'],
    queryFn: () => ctx.rest('/status'),
    refetchInterval: pollMs
  })
  const [busyUnload, setBusy] = useState(false)
  const [busyLoad, setBusyLoad] = useState(false)
  const [notice, setNotice] = useState('')
  // The rows do not carry a reliable on-disk flag: Studio's inventory path data is wrong
  // on this host. A row whose load is refused with "not on disk" switches to the explicit
  // two-step download action instead of guessing beforehand.
  const [downloadFor, setDownloadFor] = useState('')
  // Bounded poll + unmount safety: a plugin reload during an unload otherwise leaves
  // timers writing into a disposed component.
  const timerRef = useRef(null)
  const aliveRef = useRef(true)

  useEffect(() => {
    aliveRef.current = true
    return () => {
      aliveRef.current = false
      if (timerRef.current) clearTimeout(timerRef.current)
    }
  }, [])

  useEffect(() => {
    const d = status.data || {}
    const serverBusy = Boolean(d.busy && d.busy.loading)
    setPollMs(serverBusy || busyLoad ? BUSY_POLL_MS : d.server_up ? POLL_MS : DOWN_POLL_MS)
  }, [status.data, busyLoad])

  // A refusal is only meaningful for the state it was raised in.
  useEffect(() => {
    setNotice('')
    setDownloadFor('')
  }, [status.data && status.data.loaded && status.data.loaded[0], status.data && status.data.app_pid])

  const state = status.data || { ok: false }
  const up = Boolean(state.server_up)
  const loaded = state.loaded || []
  const model = loaded[0] || ''
  const busy = Boolean(busyUnload)
  const serverBusy = state.busy || {}
  const loadInFlight = Boolean(serverBusy.loading) || busyLoad
  const phase = serverBusy.phase || ''
  // Hermes keeps requesting providers.unsloth.model even when Studio holds something
  // else; "resident" therefore means the model Hermes will ask for is the one loaded.
  const wantModel = state.default_model || state.configured_model || ''
  const onSwitch = state.unload_on_switch !== false

  // Default target for a bare load (the progress line names it before the server reports
  // busy.target); each model row passes its own id instead.
  const targetId = wantModel || (state.models && state.models[0] && state.models[0].id) || ''

  const unload = (modelId) => {
    setBusy(true)
    setNotice('')
    ctx
      // Targeted unload: the row names the model it holds. A body-less POST would free
      // every resident model, which is not what clicking a row asked for.
      .rest('/unload', {
        method: 'POST',
        body: modelId ? { model: modelId } : {},
        timeoutMs: 210000
      })
      .then((result) => {
        if (!aliveRef.current) return
        if (result && result.ok === false) {
          setBusy(false)
          setNotice(
            result.error
              || (result.failed && result.failed.length ? 'unload failed' : 'nothing to unload')
          )
          status.refetch()
          return
        }
        // Teardown runs on the server's thread; poll promptly rather than refetching once
        // and showing a stale "loaded". Bounded and cancelled on unmount.
        let tries = 0
        const tick = () => {
          if (!aliveRef.current) return
          tries += 1
          status.refetch()
          if (tries < 10) {
            timerRef.current = setTimeout(tick, 700)
          } else {
            timerRef.current = null
            setBusy(false)
          }
        }
        timerRef.current = setTimeout(tick, 700)
      })
      .catch((err) => {
        if (!aliveRef.current) return
        setBusy(false)
        setNotice(err && err.message ? err.message : 'unload failed')
        status.refetch()
      })
  }

  // Loading a big GGUF takes minutes, so /load accepts the work and returns. Only the
  // accept is waited on here; progress comes from /status (busy.phase).
  const load = (modelId, download) => {
    const target = String(modelId || targetId || '').trim()
    setBusyLoad(true)
    setNotice('')
    if (!download && downloadFor && downloadFor !== target) setDownloadFor('')
    ctx
      .rest('/load', {
        method: 'POST',
        body: download ? { model: target, download: true } : { model: target },
        timeoutMs: 30000
      })
      .then((result) => {
        if (!aliveRef.current) return
        setBusyLoad(false)
        if (result && result.ok === false) {
          const message = result.error || 'load failed'
          setNotice(message)
          setDownloadFor(!download && /not on disk/i.test(message) ? target : '')
        } else {
          setDownloadFor('')
        }
        status.refetch()
      })
      .catch((err) => {
        if (!aliveRef.current) return
        setBusyLoad(false)
        const message = (err && err.message) || 'load failed'
        setNotice(message)
        setDownloadFor(!download && /not on disk/i.test(message) ? target : '')
        status.refetch()
      })
  }

  const save = (value) => {
    ctx
      .rest('/settings', { method: 'POST', body: { unload_on_switch: value } })
      .then(() => status.refetch())
      .catch(() => {})
  }

  // No separate Load/Unload control: each model row carries its own action -- Load, or
  // Unload for the model that is loaded. Only the progress line is global (one load or one
  // unload runs at a time).
  const progressNote = loadInFlight
    ? (phase === 'downloading' || phase === 'choosing')
      ? downloadLabel(serverBusy.download)
      : phase === 'loading' || phase === 'waiting-resident'
        ? `Loading ${shortModel(serverBusy.target || targetId)}…`
        : 'Starting Unsloth…'
    : null

  return jsx(DropdownMenu, {
    children: [
      jsx(DropdownMenuTrigger, {
        asChild: true,
        children: jsx('button', {
          type: 'button',
          // Native tooltip: the chip label is capped at 22ch, so show the full loaded id.
          title: loaded.length ? loaded[0] : label(state),
          className: cn(
            'hermes-unsloth-chip inline-flex h-full items-center gap-1 px-1.5 text-[0.6875rem]',
            'text-(--ui-text-tertiary) hover:bg-(--chrome-action-hover) hover:text-foreground',
            up && loaded.length > 0 && 'hermes-unsloth-chip-hot',
            !up && 'hermes-unsloth-chip-off'
          ),
          children: [
            jsx(Codicon, {
              name: busy || loadInFlight ? 'sync' : up ? 'server-process' : 'server',
              spinning: Boolean(busy || loadInFlight),
              className: 'hermes-unsloth-chip-icon'
            }),
            jsx('span', { className: 'hermes-unsloth-chip-label', children: label(state) })
          ]
        })
      }),
      jsx(DropdownMenuContent, {
        align: 'end',
        className: 'w-64',
        children: [
          jsx('div', { className: MENU_LABEL, children: 'Models' }),
          // Every chat model available, not only the id the provider row was synced to:
          // the declared catalog first, then Studio's own local inventory. Each row is a
          // Load button (fetching missing weights first); the loaded model's row is Unload.
          ...(state.models || []).map((entry) => {
            const rowResident = Boolean(entry.resident)
            const rowDrop = downloadFor === entry.id
            const rowDisabled = loadInFlight || busy || (rowResident && !state.can_unload)
            const rowBusy = rowResident ? busy : loadInFlight
            return jsx(DropdownMenuItem, {
              key: `model-${entry.id}`,
              // Tooltip on the whole row: names are truncated to fit the menu width.
              title: entry.id,
              disabled: rowDisabled,
              onSelect: () => {
                if (rowDisabled) return
                if (rowResident) unload(entry.id)
                else load(entry.id, rowDrop)
              },
              children: [
                jsx(Codicon, {
                  name: rowBusy ? 'sync' : rowResident ? 'debug-stop' : 'play',
                  spinning: Boolean(rowBusy),
                  className: 'mr-2 text-xs'
                }),
                jsx('span', {
                  className: 'font-medium',
                  children: rowResident
                    ? (busy ? 'Freeing VRAM…' : 'Unload')
                    : (loadInFlight ? 'Loading…'
                      : rowDrop ? 'Load (downloads)' : 'Load')
                }),
                jsx('span', {
                  // Single-line, truncated like every row; the tooltip carries the full id.
                  title: entry.id,
                  className: 'ml-2 truncate text-muted-foreground',
                  children: shortModel(entry.id)
                })
              ]
            })
          }),
          !(state.models || []).length
            ? jsx('div', { className: NOTE, children: 'No models found.' })
            : null,
          jsx(DropdownMenuSeparator, {}),
          jsx(DropdownMenuItem, {
            onSelect: () => save(!onSwitch),
            children: [
              jsx(Codicon, { name: onSwitch ? 'check' : 'blank', className: 'mr-2 text-xs' }),
              'Unload when a turn uses another provider'
            ]
          }),
          progressNote ? jsx('div', { className: NOTE, children: progressNote }) : null,
          notice ? jsx('div', { className: NOTE, children: notice }) : null,
          !notice && serverBusy.phase === 'error' && serverBusy.error
            ? jsx('div', { className: NOTE, children: serverBusy.error })
            : null,
          !notice && serverBusy.warning
            ? jsx('div', { className: NOTE, children: serverBusy.warning })
            : null
        ]
      })
    ]
  })
}

const CHIP_CSS = `
.hermes-unsloth-chip { white-space: nowrap; }
.hermes-unsloth-chip-icon { font-size: 12px; opacity: .7; }
.hermes-unsloth-chip-hot .hermes-unsloth-chip-icon { opacity: 1; }
.hermes-unsloth-chip-off .hermes-unsloth-chip-label { opacity: .6; }
/* Cap the label: a model id can be long, and the statusbar is shared. */
.hermes-unsloth-chip-label {
  white-space: nowrap;
  max-width: 22ch;
  overflow: hidden;
  text-overflow: ellipsis;
}
/* The badge marks a pick that config.yaml still holds but the server is not serving. */
.unsloth-stale-badge {
  margin-left: 0.35rem;
  padding: 0 0.3rem;
  border-radius: 999px;
  background: color-mix(in srgb, var(--accent, #4f9dff) 18%, transparent);
  font-size: 0.85em;
  font-weight: 600;
}`

export default {
  id: ID,
  name: 'Unsloth',
  defaultEnabled: true,
  register(ctx) {
    const style = document.createElement('style')
    style.textContent = CHIP_CSS
    document.head.append(style)
    ctx.onDispose(() => style.remove())

    ctx.register({
      id: 'chip',
      area: 'statusBar.right',
      order: 32,
      render: () => jsx(UnslothChip, { ctx })
    })
  }
}
