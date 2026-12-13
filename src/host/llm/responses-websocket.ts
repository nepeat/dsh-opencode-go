import { createHash } from 'node:crypto'
import { WebSocket, type Dispatcher } from 'undici'

/**
 * Responses-over-WebSocket for OpenCode Go, presented to pi-ai's openai-responses
 * adapter as a fetch implementation.
 *
 * pi-ai POSTs `{baseUrl}/responses` with `stream: true`. The shim sends that body
 * as a `response.create` frame on a pooled socket (one per session, credential and
 * proxy) and answers with a synthetic SSE Response built from the server's frames,
 * so pi-ai's own Responses parser handles everything downstream. When the previous
 * turn on the same socket completed and the new input extends it with exactly that
 * turn's output, only the new items go out, chained with `previous_response_id`.
 *
 * Fallback (the plan in Duskriver/dsh-opencode-go#135):
 *  - handshake failure, a socket that dies, a first-frame timeout or an error frame
 *    before the first event: the request goes to the real HTTP fetch. Nothing
 *    reached the caller, so nothing runs twice.
 *  - `websocket_connection_limit_reached`: HTTP for this turn, no second socket.
 *  - `previous_response_not_found` before the first event: resend the full input
 *    once on the same socket.
 *  - a failure after the first event is the caller's error; it is never replayed.
 *  - a rejection from `onSend` (the caller refusing to send) is rethrown as is.
 * Repeated transport failures before the first frame pause WebSocket for the
 * session for a while (auto mode). Any socket that saw a failure, an abort or an
 * unfinished response is closed rather than reused.
 */

export const OPENAI_BETA_RESPONSES_WEBSOCKETS = 'responses_websockets=2026-02-06'
const CONNECTION_LIMIT_CODE = 'websocket_connection_limit_reached'
const PREVIOUS_NOT_FOUND_CODE = 'previous_response_not_found'
const ERROR_FRAME_CODE = 'error_frame'
const TERMINAL_EVENTS = new Set(['response.completed', 'response.failed', 'response.incomplete', 'error'])
/** Items the server already holds after a response; resending them with previous_response_id would duplicate them. */
const OUTPUT_ITEM_TYPES = new Set(['reasoning', 'function_call', 'custom_tool_call', 'web_search_call', 'compaction'])

export type GoTransportMode = 'auto' | 'websocket' | 'http'

export interface GoWebSocketOptions {
  /** Budget for open + first server frame of a turn; past it the turn goes over HTTP. */
  firstFrameTimeoutMs: number
  /** Sockets older than this are replaced before the next turn. */
  maxSocketAgeMs: number
  /** Idle sockets (and their continuation) are closed after this long. */
  idleTimeoutMs: number
  /** Transport failures before the first frame that pause WebSocket for the session. */
  failureThreshold: number
  /** How long a paused session stays on HTTP. */
  pauseMs: number
  /** Opt into server-side storage on WebSocket turns (HTTP rejects store=true on non-native targets). */
  store: boolean
}

export const DEFAULT_WEBSOCKET_OPTIONS: Readonly<GoWebSocketOptions> = {
  firstFrameTimeoutMs: 15_000,
  maxSocketAgeMs: 45 * 60_000,
  idleTimeoutMs: 5 * 60_000,
  failureThreshold: 2,
  pauseMs: 5 * 60_000,
  store: false,
}

export interface GoWebSocketEvent {
  kind: 'open' | 'reuse' | 'delta' | 'full' | 'fallback' | 'retry-full' | 'paused' | 'mid-stream-error' | 'idle-close'
  sessionId: string
  detail?: string
  inputItems?: number
}

/** An error the server reported inside a turn that had already started streaming. */
export interface GoWebSocketStreamError {
  code?: string
  type?: string
  message: string
}

type Json = Record<string, unknown>

export interface Continuation {
  /** The full request body (input included) of the completed turn. */
  body: Json
  responseId: string
  /** Ids of the completed response's output items, as the caller replays them. */
  outputIds: string[]
}

interface SocketEntry {
  socket: WebSocket
  openedAt: number
  url: string
  continuation?: Continuation
  idleTimer?: ReturnType<typeof setTimeout>
}

interface SessionState {
  key: string
  sessionId: string
  lastUsed: number
  entry?: SocketEntry
  /** Set synchronously when a turn claims the session, cleared when it settles. */
  busy: boolean
  failures: number
  pausedUntil: number
}

export type WebSocketFactory = (url: string, init: { headers: Record<string, string>; dispatcher?: Dispatcher }) => WebSocket

class PreFirstFrameError extends Error {
  readonly code: string | undefined
  constructor(message: string, code?: string, options?: { cause?: unknown }) { super(message, options); this.code = code }
}

/** Wraps a rejection from the caller's onSend so it is rethrown untouched. */
class SendRejected {
  readonly error: unknown
  constructor(error: unknown) { this.error = error }
}

function isRecord(value: unknown): value is Json {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
}

function stableJson(value: unknown): string {
  return JSON.stringify(value ?? null)
}

function withoutInput(body: Json): Json {
  const { input: _input, previous_response_id: _previous, ...rest } = body
  return rest
}

function isOutputItem(item: unknown): boolean {
  if (!isRecord(item)) return false
  if (typeof item.type === 'string' && OUTPUT_ITEM_TYPES.has(item.type)) return true
  return item.role === 'assistant' && (item.type === undefined || item.type === 'message')
}

/**
 * New items to send after `continuation`, or undefined when the request does not
 * extend it: other fields changed, the old input is not a prefix, or the replayed
 * output between the old input and the new items is not exactly the completed
 * response's output (matched by item id).
 */
export function continuationDelta(body: Json, continuation: Continuation): unknown[] | undefined {
  if (stableJson(withoutInput(body)) !== stableJson(withoutInput(continuation.body))) return undefined
  const current = Array.isArray(body.input) ? body.input : undefined
  const previous = Array.isArray(continuation.body.input) ? continuation.body.input : undefined
  if (!current || !previous || current.length < previous.length) return undefined
  for (let i = 0; i < previous.length; i++) {
    if (stableJson(current[i]) !== stableJson(previous[i])) return undefined
  }
  let start = previous.length
  const replayed: string[] = []
  while (start < current.length && isOutputItem(current[start])) {
    const item = current[start] as Json
    if (typeof item.id !== 'string') return undefined
    replayed.push(item.id)
    start++
  }
  const expected = [...continuation.outputIds].sort()
  if (stableJson([...replayed].sort()) !== stableJson(expected)) return undefined
  const delta = current.slice(start)
  return delta.length === 0 ? undefined : delta
}

export function websocketURL(httpURL: string): string {
  const url = new URL(httpURL)
  url.protocol = url.protocol === 'http:' ? 'ws:' : 'wss:'
  return url.toString()
}

function requestURL(input: Parameters<typeof globalThis.fetch>[0]): string {
  if (typeof input === 'string') return input
  if (input instanceof URL) return input.toString()
  return input.url
}

function headerRecord(init: RequestInit | undefined): Record<string, string> {
  const headers: Record<string, string> = {}
  new Headers(init?.headers).forEach((value, name) => { headers[name] = value })
  return headers
}

export function eventError(event: Json): GoWebSocketStreamError {
  const nested = isRecord(event.error) ? event.error : isRecord(event.response) && isRecord(event.response.error) ? event.response.error : undefined
  const code = typeof event.code === 'string' ? event.code : typeof nested?.code === 'string' ? nested.code : undefined
  const type = typeof event.error_type === 'string' ? event.error_type : typeof nested?.type === 'string' ? nested.type : undefined
  const message = typeof event.message === 'string' ? event.message : typeof nested?.message === 'string' ? nested.message : 'OpenCode Go WebSocket error'
  return { code, ...type === undefined ? {} : { type }, message }
}

function remaining(deadline: number, now: number): number {
  return Math.max(1, deadline - now)
}

function closeQuietly(socket: WebSocket): void {
  try { socket.close() } catch {}
}

/** One frame queue per turn over a socket, closed by a terminal event, socket close or abort. */
class FrameQueue {
  private readonly frames: Array<{ event: Json }> = []
  private waiter: (() => void) | undefined
  private failure: unknown
  private failed = false
  private done = false
  private readonly detach: () => void

  constructor(socket: WebSocket, signal: AbortSignal | undefined | null) {
    const onMessage = (message: { data: unknown }): void => {
      let event: unknown
      try {
        const raw = typeof message.data === 'string' ? message.data
          : message.data instanceof ArrayBuffer ? Buffer.from(message.data).toString('utf8')
            : ArrayBuffer.isView(message.data) ? Buffer.from(message.data.buffer, message.data.byteOffset, message.data.byteLength).toString('utf8')
              : undefined
        if (raw === undefined) throw new Error('unsupported frame payload')
        event = JSON.parse(raw)
      } catch {
        this.fail(new Error('OpenCode Go WebSocket sent an unreadable frame'))
        return
      }
      if (!isRecord(event) || typeof event.type !== 'string') return
      this.frames.push({ event })
      this.wake()
    }
    const onClose = (): void => this.fail(new Error('OpenCode Go WebSocket closed'))
    const onError = (): void => this.fail(new Error('OpenCode Go WebSocket error'))
    const onAbort = (): void => this.fail(signal?.reason ?? new Error('aborted'))
    socket.addEventListener('message', onMessage as never)
    socket.addEventListener('close', onClose)
    socket.addEventListener('error', onError)
    signal?.addEventListener('abort', onAbort, { once: true })
    this.detach = () => {
      socket.removeEventListener('message', onMessage as never)
      socket.removeEventListener('close', onClose)
      socket.removeEventListener('error', onError)
      signal?.removeEventListener('abort', onAbort)
    }
  }

  private wake(): void { const waiter = this.waiter; this.waiter = undefined; waiter?.() }

  fail(error: unknown): void {
    if (this.done || this.failed) return
    this.failed = true
    this.failure = error
    this.wake()
  }

  finish(): void {
    if (this.done) return
    this.done = true
    this.detach()
    this.wake()
  }

  async next(timeoutMs?: number): Promise<{ event: Json }> {
    while (true) {
      const frame = this.frames.shift()
      if (frame) return frame
      if (this.failed) throw this.failure
      if (this.done) throw new Error('OpenCode Go WebSocket turn already finished')
      await new Promise<void>((resolve, reject) => {
        if (timeoutMs === undefined) { this.waiter = resolve; return }
        const timer = setTimeout(() => {
          this.waiter = undefined
          reject(new PreFirstFrameError('OpenCode Go WebSocket first frame timeout', 'first_frame_timeout'))
        }, timeoutMs)
        this.waiter = () => { clearTimeout(timer); resolve() }
      })
    }
  }
}

function openSocket(factory: WebSocketFactory, url: string, headers: Record<string, string>,
  dispatcher: Dispatcher | undefined, timeoutMs: number, signal: AbortSignal | undefined | null): Promise<WebSocket> {
  return new Promise((resolve, reject) => {
    let socket: WebSocket
    try {
      socket = factory(url, { headers, ...dispatcher ? { dispatcher } : {} })
      socket.binaryType = 'arraybuffer'
    } catch (error) {
      reject(new PreFirstFrameError('OpenCode Go WebSocket could not be created', undefined, { cause: error })); return
    }
    const cleanup = (): void => {
      clearTimeout(timer)
      socket.removeEventListener('open', onOpen)
      socket.removeEventListener('error', onError)
      socket.removeEventListener('close', onError)
      signal?.removeEventListener('abort', onAbort)
    }
    const onOpen = (): void => { cleanup(); resolve(socket) }
    const onError = (): void => { cleanup(); closeQuietly(socket); reject(new PreFirstFrameError('OpenCode Go WebSocket handshake failed')) }
    const onAbort = (): void => { cleanup(); closeQuietly(socket); reject(signal?.reason) }
    const timer = setTimeout(() => {
      cleanup(); closeQuietly(socket)
      reject(new PreFirstFrameError('OpenCode Go WebSocket handshake timeout', 'first_frame_timeout'))
    }, timeoutMs)
    socket.addEventListener('open', onOpen)
    socket.addEventListener('error', onError)
    socket.addEventListener('close', onError)
    signal?.addEventListener('abort', onAbort, { once: true })
  })
}

export interface GoWebSocketPoolOptions {
  factory?: WebSocketFactory
  onEvent?: (event: GoWebSocketEvent) => void
  now?: () => number
}

export class GoResponsesWebSocketPool {
  private readonly sessions = new Map<string, SessionState>()
  private readonly factory: WebSocketFactory
  private readonly now: () => number
  private readonly options: GoWebSocketPoolOptions
  private disposed = false

  constructor(options: GoWebSocketPoolOptions = {}) {
    this.options = options
    this.factory = options.factory ?? ((url, init) => new WebSocket(url, init as never))
    this.now = options.now ?? Date.now
  }

  /**
   * A fetch for pi-ai's openai-responses adapter: streaming POSTs to /responses go over
   * the session's socket, everything else (and every fallback) goes to `http`.
   */
  fetchFor(params: {
    sessionId: string
    http: typeof globalThis.fetch
    dispatcher?: Dispatcher
    /** Identifies the proxy route; a different value uses a different socket. */
    proxyKey?: string
    settings: GoWebSocketOptions
    mode: GoTransportMode
    /** Called once per turn, right before the first frame is sent; a throw cancels the turn. */
    onSend?: () => void
    /** An error event the server sent after the turn started streaming. */
    onStreamError?: (error: GoWebSocketStreamError) => void
  }): typeof globalThis.fetch {
    const { sessionId, http, dispatcher, proxyKey = '', settings, mode } = params
    return async (input, init) => {
      const url = requestURL(input)
      let body: Json | undefined
      if ((init?.method ?? 'GET').toUpperCase() === 'POST' && /\/responses\/?$/.test(new URL(url).pathname) && typeof init?.body === 'string') {
        try { const parsed: unknown = JSON.parse(init.body); if (isRecord(parsed) && parsed.stream === true) body = parsed } catch {}
      }
      if (!body || mode === 'http' || this.disposed) return http(input, init)
      init?.signal?.throwIfAborted()
      const headers = headerRecord(init)
      const state = this.state(sessionId, headers.authorization ?? '', proxyKey, settings)
      if (mode === 'auto' && state.pausedUntil > this.now()) return http(input, init)
      if (state.busy) return http(input, init)
      state.busy = true
      try {
        return await this.send(state, url, body, headers, init?.signal, dispatcher, settings, params)
      } catch (error) {
        state.busy = false
        state.lastUsed = this.now()
        if (error instanceof SendRejected) { this.forgetIfIdle(state); throw error.error }
        if (!(error instanceof PreFirstFrameError) || init?.signal?.aborted) { this.forgetIfIdle(state); throw error }
        this.emit({ kind: 'fallback', sessionId, detail: error.code ?? error.message })
        // API errors and the connection limit say nothing about the transport.
        if (error.code !== ERROR_FRAME_CODE && error.code !== CONNECTION_LIMIT_CODE) {
          state.failures++
          if (mode === 'auto' && state.failures >= settings.failureThreshold) {
            state.pausedUntil = this.now() + settings.pauseMs
            state.failures = 0
            this.emit({ kind: 'paused', sessionId, detail: String(settings.pauseMs) })
          }
        }
        this.forgetIfIdle(state)
        return http(input, init)
      }
    }
  }

  private state(sessionId: string, authorization: string, proxyKey: string, settings: GoWebSocketOptions): SessionState {
    this.sweep(settings)
    const key = createHash('sha256').update(`${sessionId}\0${authorization}\0${proxyKey}`).digest('base64url')
    let state = this.sessions.get(key)
    if (!state) { state = { key, sessionId, lastUsed: this.now(), busy: false, failures: 0, pausedUntil: 0 }; this.sessions.set(key, state) }
    state.lastUsed = this.now()
    return state
  }

  /** Drop socketless sessions whose failure count and pause have gone stale. */
  private sweep(settings: GoWebSocketOptions): void {
    const now = this.now()
    for (const [key, state] of this.sessions) {
      if (!state.entry && !state.busy && state.pausedUntil <= now && now - state.lastUsed > settings.pauseMs) this.sessions.delete(key)
    }
  }

  private emit(event: GoWebSocketEvent): void {
    try { this.options.onEvent?.(event) } catch {}
  }

  private evict(state: SessionState, entry: SocketEntry | undefined = state.entry): void {
    if (!entry) return
    if (entry.idleTimer) clearTimeout(entry.idleTimer)
    entry.continuation = undefined
    if (state.entry === entry) state.entry = undefined
    closeQuietly(entry.socket)
    this.forgetIfIdle(state)
  }

  private forgetIfIdle(state: SessionState): void {
    // Failure counts are kept until sweep() so the pause threshold still works.
    if (state.entry || state.busy || state.pausedUntil > this.now() || state.failures > 0) return
    if (this.sessions.get(state.key) === state) this.sessions.delete(state.key)
  }

  private armIdle(state: SessionState, entry: SocketEntry, settings: GoWebSocketOptions): void {
    if (entry.idleTimer) clearTimeout(entry.idleTimer)
    entry.idleTimer = setTimeout(() => {
      if (state.entry !== entry || state.busy) return
      this.emit({ kind: 'idle-close', sessionId: state.sessionId })
      this.evict(state, entry)
    }, settings.idleTimeoutMs)
    entry.idleTimer.unref?.()
  }

  private async socketFor(state: SessionState, url: string, headers: Record<string, string>,
    dispatcher: Dispatcher | undefined, settings: GoWebSocketOptions, signal: AbortSignal | undefined | null, deadline: number): Promise<SocketEntry> {
    const current = state.entry
    if (current && current.url === url && current.socket.readyState === WebSocket.OPEN && this.now() - current.openedAt < settings.maxSocketAgeMs) {
      if (current.idleTimer) clearTimeout(current.idleTimer)
      this.emit({ kind: 'reuse', sessionId: state.sessionId })
      return current
    }
    if (current) this.evict(state, current)
    const socket = await openSocket(this.factory, websocketURL(url), headers, dispatcher, remaining(deadline, this.now()), signal)
    const entry: SocketEntry = { socket, openedAt: this.now(), url }
    socket.addEventListener('close', () => {
      if (entry.idleTimer) clearTimeout(entry.idleTimer)
      if (state.entry === entry) { state.entry = undefined; this.forgetIfIdle(state) }
    })
    if (this.disposed) { closeQuietly(socket); throw new PreFirstFrameError('OpenCode Go WebSocket pool is disposed') }
    state.entry = entry
    this.emit({ kind: 'open', sessionId: state.sessionId })
    return entry
  }

  private async send(state: SessionState, url: string, fullBody: Json, rawHeaders: Record<string, string>,
    signal: AbortSignal | undefined | null, dispatcher: Dispatcher | undefined, settings: GoWebSocketOptions,
    hooks: { onSend?: () => void; onStreamError?: (error: GoWebSocketStreamError) => void }): Promise<Response> {
    const sessionId = state.sessionId
    const headers = { ...rawHeaders }
    for (const name of ['content-type', 'content-length', 'accept', 'openai-beta']) delete headers[name]
    headers['openai-beta'] = OPENAI_BETA_RESPONSES_WEBSOCKETS
    const deadline = this.now() + settings.firstFrameTimeoutMs
    const base: Json = { ...fullBody }
    delete base.stream
    delete base.background
    if (settings.store) base.store = true

    let entry: SocketEntry | undefined
    try {
      entry = await this.socketFor(state, url, headers, dispatcher, settings, signal, deadline)
    } catch (error) {
      throw error instanceof PreFirstFrameError || signal?.aborted ? error
        : new PreFirstFrameError(error instanceof Error ? error.message : String(error), undefined, { cause: error })
    }
    const socketEntry = entry
    try {
      signal?.throwIfAborted()
      try { hooks.onSend?.() } catch (error) { throw new SendRejected(error) }
    } catch (error) {
      // The socket is healthy; nothing was sent on it.
      this.armIdle(state, socketEntry, settings)
      throw error
    }

    const attempt = async (useContinuation: boolean): Promise<{ queue: FrameQueue; first: { event: Json } }> => {
      let frame: Json = base
      const continuation = useContinuation ? socketEntry.continuation : undefined
      const delta = continuation ? continuationDelta(base, continuation) : undefined
      if (delta && continuation) {
        frame = { ...base, previous_response_id: continuation.responseId, input: delta }
        this.emit({ kind: 'delta', sessionId, inputItems: delta.length })
      } else {
        this.emit({ kind: 'full', sessionId, inputItems: Array.isArray(base.input) ? base.input.length : 0 })
      }
      socketEntry.continuation = undefined
      const queue = new FrameQueue(socketEntry.socket, signal)
      try {
        socketEntry.socket.send(JSON.stringify({ type: 'response.create', ...frame }))
        const first = await queue.next(remaining(deadline, this.now()))
        if (first.event.type === 'error' || first.event.type === 'response.failed') {
          const { code, message } = eventError(first.event)
          queue.finish()
          if (code === PREVIOUS_NOT_FOUND_CODE && frame !== base) throw new PreFirstFrameError(message, code)
          if (code === CONNECTION_LIMIT_CODE) throw new PreFirstFrameError(message, code)
          throw new PreFirstFrameError(message, ERROR_FRAME_CODE)
        }
        return { queue, first }
      } catch (error) {
        queue.finish()
        throw error instanceof PreFirstFrameError || signal?.aborted ? error
          : new PreFirstFrameError(error instanceof Error ? error.message : String(error), undefined, { cause: error })
      }
    }

    let started: { queue: FrameQueue; first: { event: Json } }
    try {
      try {
        started = await attempt(true)
      } catch (error) {
        if (!(error instanceof PreFirstFrameError) || error.code !== PREVIOUS_NOT_FOUND_CODE) throw error
        this.emit({ kind: 'retry-full', sessionId })
        started = await attempt(false)
      }
    } catch (error) {
      const healthy = error instanceof PreFirstFrameError && (error.code === ERROR_FRAME_CODE || error.code === CONNECTION_LIMIT_CODE)
      // A turn the server finished with an error leaves a usable socket; anything
      // else (timeouts, aborts, dead sockets) may leave a response in flight on it.
      if (healthy) this.armIdle(state, socketEntry, settings)
      else this.evict(state, socketEntry)
      throw error
    }
    state.failures = 0

    const { queue, first } = started
    const encoder = new TextEncoder()
    const frameBytes = (frame: { event: Json }): Uint8Array =>
      encoder.encode(`event: ${String(frame.event.type)}\ndata: ${JSON.stringify(frame.event)}\n\n`)
    let pending: { event: Json } | undefined = first
    let settled = false
    // A consumer that aborts without reading or cancelling must still free the session.
    const onAbort = (): void => { settle(false) }
    const settle = (ok: boolean, frame?: { event: Json }): void => {
      if (settled) return
      settled = true
      signal?.removeEventListener('abort', onAbort)
      queue.fail(signal?.reason ?? new Error('OpenCode Go WebSocket turn settled'))
      queue.finish()
      state.busy = false
      state.lastUsed = this.now()
      const response = frame && isRecord(frame.event.response) ? frame.event.response : undefined
      if (ok && frame?.event.type === 'response.completed' && typeof response?.id === 'string') {
        const output = Array.isArray(response.output) ? response.output : []
        socketEntry.continuation = {
          body: base, responseId: response.id,
          outputIds: output.filter(isRecord).map(item => item.id).filter((id): id is string => typeof id === 'string'),
        }
        this.armIdle(state, socketEntry, settings)
      } else if (ok) {
        this.armIdle(state, socketEntry, settings)
      } else {
        this.evict(state, socketEntry)
      }
    }
    const stream = new ReadableStream<Uint8Array>({
      pull: async controller => {
        try {
          const frame = pending ?? await queue.next()
          pending = undefined
          const type = String(frame.event.type)
          if (type === 'error' || type === 'response.failed') {
            try { hooks.onStreamError?.(eventError(frame.event)) } catch {}
          }
          controller.enqueue(frameBytes(frame))
          if (TERMINAL_EVENTS.has(type)) {
            settle(true, frame)
            controller.close()
          }
        } catch (error) {
          settle(false)
          this.emit({ kind: 'mid-stream-error', sessionId, detail: error instanceof Error ? error.message : String(error) })
          controller.error(error)
        }
      },
      cancel: () => { settle(false) },
    })
    signal?.addEventListener('abort', onAbort, { once: true })
    return new Response(stream, { status: 200, headers: { 'content-type': 'text/event-stream', 'x-dsh-go-transport': 'websocket' } })
  }

  /** Number of tracked sessions (for diagnostics and tests). */
  get size(): number { return this.sessions.size }

  dispose(): void {
    this.disposed = true
    for (const state of [...this.sessions.values()]) {
      if (state.entry?.idleTimer) clearTimeout(state.entry.idleTimer)
      if (state.entry) closeQuietly(state.entry.socket)
      state.entry = undefined
    }
    this.sessions.clear()
  }
}
