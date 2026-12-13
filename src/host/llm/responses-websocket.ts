import { WebSocket, type Dispatcher } from 'undici'

/**
 * Responses-over-WebSocket for OpenCode Go, presented to pi-ai's openai-responses
 * adapter as a fetch implementation.
 *
 * pi-ai POSTs `{baseUrl}/responses` with `stream: true`. The shim sends that body
 * as a `response.create` frame on a pooled per-session socket and answers with a
 * synthetic SSE Response built from the server's frames, so pi-ai's own Responses
 * parser handles everything downstream. When the previous turn on the same socket
 * completed and the new input extends it, only the new items go out, chained with
 * `previous_response_id`.
 *
 * Fallback (the plan in Duskriver/dsh-opencode-go#135):
 *  - handshake failure, a socket that dies, or an error frame before the first
 *    event: the request goes to the real HTTP fetch. Nothing reached the caller,
 *    so nothing runs twice.
 *  - `websocket_connection_limit_reached`: HTTP for this turn, no second socket.
 *  - `previous_response_not_found` before the first event: resend the full input
 *    once on the same socket.
 *  - a failure after the first event is the caller's error; it is never replayed.
 * Repeated pre-first-event failures pause WebSocket for the session for a while.
 */

export const OPENAI_BETA_RESPONSES_WEBSOCKETS = 'responses_websockets=2026-02-06'
const CONNECTION_LIMIT_CODE = 'websocket_connection_limit_reached'
const PREVIOUS_NOT_FOUND_CODE = 'previous_response_not_found'
const TERMINAL_EVENTS = new Set(['response.completed', 'response.failed', 'response.incomplete', 'error'])
/** Items the server already holds after a response; resending them with previous_response_id would duplicate them. */
const OUTPUT_ITEM_TYPES = new Set(['reasoning', 'function_call', 'custom_tool_call', 'web_search_call', 'compaction'])

export type GoTransportMode = 'auto' | 'websocket' | 'http'

export interface GoWebSocketOptions {
  /** Open + first server frame budget; past it the turn goes over HTTP. */
  firstFrameTimeoutMs: number
  /** Sockets older than this are replaced before the next turn (OpenCode rotates at about an hour). */
  maxSocketAgeMs: number
  /** Failures before the first frame that pause WebSocket for the session. */
  failureThreshold: number
  /** How long a paused session stays on HTTP. */
  pauseMs: number
  /** Opt into server-side storage on WebSocket turns (HTTP rejects store=true on non-native targets). */
  store: boolean
}

export const DEFAULT_WEBSOCKET_OPTIONS: Readonly<GoWebSocketOptions> = {
  firstFrameTimeoutMs: 15_000,
  maxSocketAgeMs: 45 * 60_000,
  failureThreshold: 2,
  pauseMs: 5 * 60_000,
  store: false,
}

export interface GoWebSocketEvent {
  kind: 'open' | 'reuse' | 'delta' | 'full' | 'fallback' | 'retry-full' | 'paused' | 'mid-stream-error'
  sessionId: string
  detail?: string
  inputItems?: number
}

type Json = Record<string, unknown>

interface Continuation {
  /** The full request body (input included) of the completed turn. */
  body: Json
  responseId: string
}

interface SocketEntry {
  socket: WebSocket
  openedAt: number
  busy: boolean
  continuation?: Continuation
  key: string
}

interface SessionState {
  entry?: SocketEntry
  failures: number
  pausedUntil: number
}

export type WebSocketFactory = (url: string, init: { headers: Record<string, string>; dispatcher?: Dispatcher }) => WebSocket

class PreFirstFrameError extends Error {
  readonly code: string | undefined
  constructor(message: string, code?: string, options?: { cause?: unknown }) { super(message, options); this.code = code }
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

/** New items to send after `continuation`, or undefined when the request does not extend it. */
export function continuationDelta(body: Json, continuation: Continuation): unknown[] | undefined {
  if (stableJson(withoutInput(body)) !== stableJson(withoutInput(continuation.body))) return undefined
  const current = Array.isArray(body.input) ? body.input : undefined
  const previous = Array.isArray(continuation.body.input) ? continuation.body.input : undefined
  if (!current || !previous || current.length < previous.length) return undefined
  for (let i = 0; i < previous.length; i++) {
    if (stableJson(current[i]) !== stableJson(previous[i])) return undefined
  }
  let start = previous.length
  // The caller replays the previous response's output before the new items.
  while (start < current.length && isOutputItem(current[start])) start++
  const delta = current.slice(start)
  return delta.length === 0 ? undefined : delta
}

function isOutputItem(item: unknown): boolean {
  if (!isRecord(item)) return false
  if (typeof item.type === 'string' && OUTPUT_ITEM_TYPES.has(item.type)) return true
  return item.role === 'assistant' && (item.type === undefined || item.type === 'message')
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

function eventError(event: Json): { code?: string; message: string } {
  const nested = isRecord(event.error) ? event.error : isRecord(event.response) && isRecord(event.response.error) ? event.response.error : undefined
  const code = typeof event.code === 'string' ? event.code : typeof nested?.code === 'string' ? nested.code : undefined
  const message = typeof event.message === 'string' ? event.message : typeof nested?.message === 'string' ? nested.message : 'OpenCode Go WebSocket error'
  return { code, message }
}

/** One frame queue per turn over a socket, closed by a terminal event, socket close or abort. */
class FrameQueue {
  private readonly frames: Array<{ raw: string; event: Json }> = []
  private waiter: (() => void) | undefined
  private failure: Error | undefined
  private done = false
  private readonly detach: () => void

  constructor(socket: WebSocket, signal: AbortSignal | undefined | null) {
    const onMessage = (message: { data: unknown }): void => {
      const raw = typeof message.data === 'string' ? message.data : Buffer.from(message.data as ArrayBuffer).toString('utf8')
      let event: unknown
      try { event = JSON.parse(raw) } catch { return this.fail(new Error('OpenCode Go WebSocket sent a non-JSON frame')) }
      if (!isRecord(event) || typeof event.type !== 'string') return
      this.frames.push({ raw, event })
      this.wake()
    }
    const onClose = (): void => this.fail(new Error('OpenCode Go WebSocket closed'))
    const onError = (): void => this.fail(new Error('OpenCode Go WebSocket error'))
    const onAbort = (): void => this.fail(signal?.reason instanceof Error ? signal.reason : new Error('aborted'))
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

  fail(error: Error): void {
    if (this.done) return
    this.failure ??= error
    this.wake()
  }

  finish(): void { this.done = true; this.detach(); this.wake() }

  async next(timeoutMs?: number): Promise<{ raw: string; event: Json }> {
    while (true) {
      const frame = this.frames.shift()
      if (frame) return frame
      if (this.failure) throw this.failure
      if (this.done) throw new Error('OpenCode Go WebSocket turn already finished')
      await new Promise<void>((resolve, reject) => {
        this.waiter = resolve
        if (timeoutMs !== undefined) {
          const timer = setTimeout(() => { this.waiter = undefined; reject(new PreFirstFrameError('OpenCode Go WebSocket first frame timeout', 'first_frame_timeout')) }, timeoutMs)
          const done = this.waiter
          this.waiter = () => { clearTimeout(timer); done() }
        }
      })
    }
  }
}

function openSocket(factory: WebSocketFactory, url: string, headers: Record<string, string>,
  dispatcher: Dispatcher | undefined, timeoutMs: number, signal: AbortSignal | undefined | null): Promise<WebSocket> {
  return new Promise((resolve, reject) => {
    let socket: WebSocket
    try { socket = factory(url, { headers, ...dispatcher ? { dispatcher } : {} }) } catch (error) {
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
    const onError = (): void => { cleanup(); try { socket.close() } catch {} ; reject(new PreFirstFrameError('OpenCode Go WebSocket handshake failed')) }
    const onAbort = (): void => { cleanup(); try { socket.close() } catch {} ; reject(signal?.reason) }
    const timer = setTimeout(() => { cleanup(); try { socket.close() } catch {} ; reject(new PreFirstFrameError('OpenCode Go WebSocket handshake timeout', 'first_frame_timeout')) }, timeoutMs)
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
  private disposed = false
  private readonly options: GoWebSocketPoolOptions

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
    settings: GoWebSocketOptions
    mode: GoTransportMode
    /** Called once, right before the first frame of a turn is sent. */
    onSend?: () => void
  }): typeof globalThis.fetch {
    const { sessionId, http, dispatcher, settings, mode, onSend } = params
    return async (input, init) => {
      const url = requestURL(input)
      let body: Json | undefined
      if ((init?.method ?? 'GET').toUpperCase() === 'POST' && /\/responses\/?$/.test(new URL(url).pathname) && typeof init?.body === 'string') {
        try { const parsed: unknown = JSON.parse(init.body); if (isRecord(parsed) && parsed.stream === true) body = parsed } catch {}
      }
      if (!body || mode === 'http' || this.disposed) return http(input, init)
      const state = this.state(sessionId)
      if (mode === 'auto' && state.pausedUntil > this.now()) return http(input, init)
      if (state.entry?.busy) return http(input, init)
      try {
        return await this.send(sessionId, state, url, body, init, dispatcher, settings, onSend)
      } catch (error) {
        if (!(error instanceof PreFirstFrameError) || init?.signal?.aborted) throw error
        state.failures++
        this.emit({ kind: 'fallback', sessionId, detail: error.code ?? error.message })
        if (mode === 'auto' && state.failures >= settings.failureThreshold) {
          state.pausedUntil = this.now() + settings.pauseMs
          state.failures = 0
          this.emit({ kind: 'paused', sessionId, detail: String(settings.pauseMs) })
        }
        return http(input, init)
      }
    }
  }

  private state(sessionId: string): SessionState {
    let state = this.sessions.get(sessionId)
    if (!state) { state = { failures: 0, pausedUntil: 0 }; this.sessions.set(sessionId, state) }
    return state
  }

  private emit(event: GoWebSocketEvent): void {
    try { this.options.onEvent?.(event) } catch {}
  }

  private async socketFor(sessionId: string, state: SessionState, url: string, headers: Record<string, string>,
    dispatcher: Dispatcher | undefined, settings: GoWebSocketOptions, signal: AbortSignal | undefined | null): Promise<SocketEntry> {
    const key = stableJson([url, headers.authorization ?? '', dispatcher === undefined])
    const current = state.entry
    if (current && current.key === key && current.socket.readyState === WebSocket.OPEN && this.now() - current.openedAt < settings.maxSocketAgeMs) {
      this.emit({ kind: 'reuse', sessionId })
      return current
    }
    if (current) { state.entry = undefined; try { current.socket.close() } catch {} }
    const socket = await openSocket(this.factory, websocketURL(url), headers, dispatcher, settings.firstFrameTimeoutMs, signal)
    const entry: SocketEntry = { socket, openedAt: this.now(), busy: false, key }
    socket.addEventListener('close', () => { if (state.entry === entry) state.entry = undefined })
    state.entry = entry
    this.emit({ kind: 'open', sessionId })
    return entry
  }

  private async send(sessionId: string, state: SessionState, url: string, fullBody: Json, init: RequestInit | undefined,
    dispatcher: Dispatcher | undefined, settings: GoWebSocketOptions, onSend?: () => void): Promise<Response> {
    const signal = init?.signal
    const headers = headerRecord(init)
    for (const name of ['content-type', 'content-length', 'accept', 'openai-beta']) delete headers[name]
    headers['openai-beta'] = OPENAI_BETA_RESPONSES_WEBSOCKETS
    const entry = await this.socketFor(sessionId, state, url, headers, dispatcher, settings, signal)
    entry.busy = true
    const base: Json = { ...fullBody }
    delete base.stream
    delete base.background
    if (settings.store) base.store = true

    const attempt = async (useContinuation: boolean): Promise<{ queue: FrameQueue; first: { raw: string; event: Json } }> => {
      let frame: Json = base
      const delta = useContinuation && entry.continuation ? continuationDelta(base, entry.continuation) : undefined
      if (delta && entry.continuation) {
        frame = { ...base, previous_response_id: entry.continuation.responseId, input: delta }
        this.emit({ kind: 'delta', sessionId, inputItems: delta.length })
      } else {
        this.emit({ kind: 'full', sessionId, inputItems: Array.isArray(base.input) ? base.input.length : 0 })
      }
      entry.continuation = undefined
      const queue = new FrameQueue(entry.socket, signal)
      try {
        onSend?.()
        entry.socket.send(JSON.stringify({ type: 'response.create', ...frame }))
        const first = await queue.next(settings.firstFrameTimeoutMs)
        if (first.event.type === 'error' || first.event.type === 'response.failed') {
          const { code, message } = eventError(first.event)
          queue.finish()
          if (code === PREVIOUS_NOT_FOUND_CODE && frame !== base) throw new PreFirstFrameError(message, code)
          throw new PreFirstFrameError(message, code ?? 'error_frame')
        }
        return { queue, first }
      } catch (error) {
        queue.finish()
        throw error instanceof PreFirstFrameError || signal?.aborted ? error
          : new PreFirstFrameError(error instanceof Error ? error.message : String(error), undefined, { cause: error })
      }
    }

    let started: { queue: FrameQueue; first: { raw: string; event: Json } }
    try {
      try {
        started = await attempt(true)
      } catch (error) {
        if (!(error instanceof PreFirstFrameError) || error.code !== PREVIOUS_NOT_FOUND_CODE) throw error
        this.emit({ kind: 'retry-full', sessionId })
        started = await attempt(false)
      }
    } catch (error) {
      entry.busy = false
      if (error instanceof PreFirstFrameError && error.code !== CONNECTION_LIMIT_CODE && error.code !== 'error_frame') {
        // A dead or confused socket is not reused.
        if (state.entry === entry) state.entry = undefined
        try { entry.socket.close() } catch {}
      }
      throw error
    }
    state.failures = 0

    const { queue, first } = started
    const encoder = new TextEncoder()
    const frameBytes = (frame: { raw: string; event: Json }): Uint8Array =>
      encoder.encode(`event: ${String(frame.event.type)}\ndata: ${frame.raw}\n\n`)
    let pending: { raw: string; event: Json } | undefined = first
    const finish = (frame: { raw: string; event: Json }): void => {
      const response = isRecord(frame.event.response) ? frame.event.response : undefined
      if (frame.event.type === 'response.completed' && typeof response?.id === 'string') {
        entry.continuation = { body: base, responseId: response.id }
      }
      queue.finish()
      entry.busy = false
    }
    const stream = new ReadableStream<Uint8Array>({
      pull: async controller => {
        try {
          const frame = pending ?? await queue.next()
          pending = undefined
          controller.enqueue(frameBytes(frame))
          if (TERMINAL_EVENTS.has(String(frame.event.type))) {
            finish(frame)
            controller.close()
          }
        } catch (error) {
          queue.finish()
          entry.busy = false
          entry.continuation = undefined
          if (state.entry === entry) state.entry = undefined
          try { entry.socket.close() } catch {}
          this.emit({ kind: 'mid-stream-error', sessionId, detail: error instanceof Error ? error.message : String(error) })
          controller.error(error)
        }
      },
      cancel: () => {
        queue.finish()
        entry.busy = false
        entry.continuation = undefined
        if (state.entry === entry) state.entry = undefined
        try { entry.socket.close() } catch {}
      },
    })
    return new Response(stream, { status: 200, headers: { 'content-type': 'text/event-stream', 'x-dsh-go-transport': 'websocket' } })
  }

  /** Drop the session's socket and continuation. */
  closeSession(sessionId: string): void {
    const state = this.sessions.get(sessionId)
    this.sessions.delete(sessionId)
    try { state?.entry?.socket.close() } catch {}
  }

  dispose(): void {
    this.disposed = true
    for (const id of [...this.sessions.keys()]) this.closeSession(id)
  }
}
