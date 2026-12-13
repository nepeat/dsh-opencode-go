import { once } from 'node:events'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { WebSocketServer, type WebSocket as ServerSocket } from 'ws'
import { stream as responsesStream } from 'opencode-go-pi-ai/api/openai-responses'
import {
  continuationDelta,
  DEFAULT_WEBSOCKET_OPTIONS,
  GoResponsesWebSocketPool,
  OPENAI_BETA_RESPONSES_WEBSOCKETS,
  type GoWebSocketEvent,
} from '../../src/host/llm/responses-websocket.ts'

type Frame = Record<string, any>
type Handler = (frame: Frame, socket: ServerSocket, index: number) => void

const cleanups: Array<() => unknown> = []
afterEach(async () => { for (const cleanup of cleanups.splice(0).reverse()) await cleanup() })

function textTurn(id: string, text: string): Frame[] {
  const item = { type: 'message', id: `msg_${id}`, role: 'assistant', status: 'completed', content: [{ type: 'output_text', text, annotations: [] }] }
  return [
    { type: 'response.created', response: { id } },
    { type: 'response.output_item.added', output_index: 0, item: { ...item, content: [] } },
    { type: 'response.output_text.delta', output_index: 0, content_index: 0, delta: text },
    { type: 'response.output_item.done', output_index: 0, item },
    { type: 'response.completed', response: { id, status: 'completed', output: [item], usage: { input_tokens: 5, output_tokens: 2, total_tokens: 7 } } },
  ]
}

async function server(handler: Handler, options: { refuse?: boolean } = {}) {
  const frames: Frame[] = []
  const handshakes: Array<Record<string, string | string[] | undefined>> = []
  let connections = 0
  const wss = new WebSocketServer({
    host: '127.0.0.1', port: 0,
    verifyClient: (info, done) => { handshakes.push(info.req.headers); options.refuse ? done(false, 401) : done(true) },
  })
  await once(wss, 'listening')
  wss.on('connection', socket => {
    connections++
    socket.on('message', data => {
      const frame = JSON.parse(String(data)) as Frame
      frames.push(frame)
      handler(frame, socket, frames.length - 1)
    })
  })
  cleanups.push(() => new Promise<void>(resolve => { for (const client of wss.clients) client.terminate(); wss.close(() => resolve()) }))
  const { port } = wss.address() as { port: number }
  return { baseUrl: `http://127.0.0.1:${port}/v1`, frames, handshakes, connections: () => connections,
    openClients: () => [...wss.clients].filter(client => client.readyState === client.OPEN).length }
}

function send(socket: ServerSocket, events: Frame[]): void {
  for (const event of events) socket.send(JSON.stringify(event))
}

function sseResponse(events: Frame[]): Response {
  const body = events.map(event => `event: ${event.type}\ndata: ${JSON.stringify(event)}\n\n`).join('')
  return new Response(body, { status: 200, headers: { 'content-type': 'text/event-stream' } })
}

function model(baseUrl: string) {
  return {
    id: 'deepseek-v4.1-flash', name: 'flash', api: 'openai-responses', provider: 'opencode-go', baseUrl,
    reasoning: false, input: ['text'], cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
    contextWindow: 100_000, maxTokens: 4096,
  } as any
}

const user = (text: string) => ({ role: 'user' as const, content: text, timestamp: 1 })

async function run(fetchImpl: typeof globalThis.fetch, baseUrl: string, messages: any[]) {
  const events = responsesStream(model(baseUrl), { messages } as any, {
    apiKey: 'fixture-key', fetch: fetchImpl, sessionId: 'session-1', headers: { 'x-opencode-session': 'session-1' }, cacheRetention: 'none',
  } as any)
  let text = ''
  for await (const event of events as AsyncIterable<any>) {
    if (event.type === 'text_delta') text += event.delta
    if (event.type === 'done') return { text, message: event.message, error: undefined as string | undefined }
    if (event.type === 'error') return { text, message: event.error, error: event.error.errorMessage as string }
  }
  throw new Error('stream ended without done/error')
}

function pool(events: GoWebSocketEvent[] = []) {
  const value = new GoResponsesWebSocketPool({ onEvent: event => events.push(event) })
  cleanups.push(() => value.dispose())
  return value
}

const settings = { ...DEFAULT_WEBSOCKET_OPTIONS, firstFrameTimeoutMs: 2_000 }

describe('Responses over WebSocket', () => {
  it('streams a turn over the socket with the beta header and no HTTP', async () => {
    const gateway = await server((_frame, socket) => send(socket, textTurn('resp_1', 'hello')))
    const http = vi.fn<typeof globalThis.fetch>()
    const fetchImpl = pool().fetchFor({ sessionId: 's', http, settings, mode: 'auto' })
    const result = await run(fetchImpl, gateway.baseUrl, [user('hi')])
    expect(result.error).toBeUndefined()
    expect(result.text).toBe('hello')
    expect(result.message.stopReason).toBe('stop')
    expect(http).not.toHaveBeenCalled()
    expect(gateway.frames[0]).toMatchObject({ type: 'response.create', model: 'deepseek-v4.1-flash', store: false })
    expect(gateway.frames[0]).not.toHaveProperty('stream')
    expect(gateway.handshakes[0]?.['openai-beta']).toBe(OPENAI_BETA_RESPONSES_WEBSOCKETS)
    expect(gateway.handshakes[0]?.['x-opencode-session']).toBe('session-1')
    expect(gateway.handshakes[0]?.authorization).toBe('Bearer fixture-key')
  })

  it('chains the next turn with previous_response_id and sends only the new items', async () => {
    const gateway = await server((_frame, socket, index) => send(socket, textTurn(`resp_${index + 1}`, `turn ${index + 1}`)))
    const events: GoWebSocketEvent[] = []
    const fetchImpl = pool(events).fetchFor({ sessionId: 's', http: vi.fn(), settings, mode: 'auto' })
    const first = await run(fetchImpl, gateway.baseUrl, [user('hi')])
    const second = await run(fetchImpl, gateway.baseUrl, [user('hi'), first.message, user('again')])
    expect(second.text).toBe('turn 2')
    expect(gateway.connections()).toBe(1)
    expect(gateway.frames[1]?.previous_response_id).toBe('resp_1')
    expect(gateway.frames[1]?.input).toHaveLength(1)
    expect(JSON.stringify(gateway.frames[1]?.input)).toContain('again')
    expect(events.map(event => event.kind)).toEqual(['open', 'full', 'reuse', 'delta'])
  })

  it('resends the full input once when the server lost the previous response', async () => {
    const gateway = await server((frame, socket, index) => {
      if (frame.previous_response_id) socket.send(JSON.stringify({ type: 'error', error: { code: 'previous_response_not_found', message: 'gone' } }))
      else send(socket, textTurn(`resp_${index + 1}`, 'ok'))
    })
    const fetchImpl = pool().fetchFor({ sessionId: 's', http: vi.fn(), settings, mode: 'auto' })
    const first = await run(fetchImpl, gateway.baseUrl, [user('hi')])
    const second = await run(fetchImpl, gateway.baseUrl, [user('hi'), first.message, user('again')])
    expect(second.error).toBeUndefined()
    expect(gateway.frames).toHaveLength(3)
    expect(gateway.frames[2]).not.toHaveProperty('previous_response_id')
    expect(gateway.frames[2]?.input.length).toBeGreaterThan(1)
  })

  it('falls back to HTTP when the handshake is refused', async () => {
    const gateway = await server(() => {}, { refuse: true })
    const http = vi.fn<typeof globalThis.fetch>(async () => sseResponse(textTurn('resp_http', 'via http')))
    const fetchImpl = pool().fetchFor({ sessionId: 's', http, settings, mode: 'auto' })
    const result = await run(fetchImpl, gateway.baseUrl, [user('hi')])
    expect(result.text).toBe('via http')
    expect(http).toHaveBeenCalledTimes(1)
    expect(JSON.parse(String(http.mock.calls[0]?.[1]?.body))).toMatchObject({ stream: true })
  })

  it('falls back to HTTP for this turn on websocket_connection_limit_reached', async () => {
    const gateway = await server((_frame, socket) => socket.send(JSON.stringify({
      type: 'error', error: { code: 'websocket_connection_limit_reached', message: 'too many', param: 'first_frame_timeout' } })))
    const http = vi.fn<typeof globalThis.fetch>(async () => sseResponse(textTurn('resp_http', 'via http')))
    const result = await run(pool().fetchFor({ sessionId: 's', http, settings, mode: 'auto' }), gateway.baseUrl, [user('hi')])
    expect(result.text).toBe('via http')
    expect(http).toHaveBeenCalledTimes(1)
    expect(gateway.connections()).toBe(1)
  })

  it('falls back to HTTP when no frame arrives in time', async () => {
    const gateway = await server(() => {})
    const http = vi.fn<typeof globalThis.fetch>(async () => sseResponse(textTurn('resp_http', 'late')))
    const fetchImpl = pool().fetchFor({ sessionId: 's', http, settings: { ...settings, firstFrameTimeoutMs: 200 }, mode: 'auto' })
    const result = await run(fetchImpl, gateway.baseUrl, [user('hi')])
    expect(result.text).toBe('late')
    expect(http).toHaveBeenCalledTimes(1)
  })

  it('never replays a turn that failed after its first frame', async () => {
    const gateway = await server((_frame, socket) => {
      send(socket, textTurn('resp_1', 'partial').slice(0, 3))
      setTimeout(() => socket.terminate(), 20)
    })
    const http = vi.fn<typeof globalThis.fetch>()
    const result = await run(pool().fetchFor({ sessionId: 's', http, settings, mode: 'auto' }), gateway.baseUrl, [user('hi')])
    expect(result.error).toBeDefined()
    expect(result.text).toBe('partial')
    expect(http).not.toHaveBeenCalled()
    expect(gateway.frames).toHaveLength(1)
  })

  it('pauses WebSocket for the session after repeated pre-first-frame failures in auto mode', async () => {
    const gateway = await server(() => {}, { refuse: true })
    const http = vi.fn<typeof globalThis.fetch>(async () => sseResponse(textTurn('resp_http', 'http')))
    const events: GoWebSocketEvent[] = []
    const fetchImpl = pool(events).fetchFor({ sessionId: 's', http, settings, mode: 'auto' })
    for (let i = 0; i < 3; i++) await run(fetchImpl, gateway.baseUrl, [user('hi')])
    // undici resends a refused upgrade with the same key; count distinct attempts.
    expect(new Set(gateway.handshakes.map(headers => headers['sec-websocket-key'])).size).toBe(2)
    expect(http).toHaveBeenCalledTimes(3)
    expect(events.some(event => event.kind === 'paused')).toBe(true)
  })

  it('closes a socket whose turn was aborted before the first frame, so the next turn cannot read its answer', async () => {
    const gateway = await server((frame, socket, index) => {
      if (index === 0) setTimeout(() => { if (socket.readyState === socket.OPEN) send(socket, textTurn('resp_A', 'ANSWER-FOR-A')) }, 300)
      else send(socket, textTurn('resp_B', 'answer for b'))
    })
    const http = vi.fn<typeof globalThis.fetch>()
    const events: GoWebSocketEvent[] = []
    const fetchImpl = pool(events).fetchFor({ sessionId: 's', http, settings, mode: 'auto' })
    const controller = new AbortController()
    setTimeout(() => controller.abort(new Error('user stop')), 100)
    const aborted = responsesStream(model(gateway.baseUrl), { messages: [user('a')] } as any,
      { apiKey: 'k', fetch: fetchImpl, signal: controller.signal, cacheRetention: 'none' } as any)
    for await (const event of aborted as AsyncIterable<any>) if (event.type === 'error' || event.type === 'done') break
    await new Promise(resolve => setTimeout(resolve, 400))
    const next = await run(fetchImpl, gateway.baseUrl, [user('b')])
    expect(next.text).toBe('answer for b')
    expect(gateway.connections()).toBe(2)
    expect(events.filter(event => event.kind === 'reuse')).toHaveLength(0)
    expect(http).not.toHaveBeenCalled()
  })

  it('opens one socket for overlapping first turns in a session and sends the other over HTTP', async () => {
    const gateway = await server((_frame, socket) => setTimeout(() => send(socket, textTurn('resp_1', 'ws')), 50))
    const http = vi.fn<typeof globalThis.fetch>(async () => sseResponse(textTurn('resp_http', 'http')))
    const fetchImpl = pool().fetchFor({ sessionId: 's', http, settings, mode: 'auto' })
    const results = await Promise.all([run(fetchImpl, gateway.baseUrl, [user('a')]), run(fetchImpl, gateway.baseUrl, [user('b')])])
    expect(results.map(result => result.text).sort()).toEqual(['http', 'ws'])
    expect(gateway.connections()).toBe(1)
    expect(http).toHaveBeenCalledTimes(1)
  })

  it('reads binary frames instead of throwing in the listener', async () => {
    const gateway = await server((_frame, socket) => { for (const event of textTurn('resp_1', 'binary ok')) socket.send(Buffer.from(JSON.stringify(event)), { binary: true }) })
    const result = await run(pool().fetchFor({ sessionId: 's', http: vi.fn(), settings, mode: 'auto' }), gateway.baseUrl, [user('hi')])
    expect(result.error).toBeUndefined()
    expect(result.text).toBe('binary ok')
  })

  it('rethrows an onSend rejection without falling back, pausing or closing the socket', async () => {
    const gateway = await server((_frame, socket) => send(socket, textTurn('resp_1', 'ok')))
    const http = vi.fn<typeof globalThis.fetch>()
    const events: GoWebSocketEvent[] = []
    const p = pool(events)
    let refuse = false
    const fetchImpl = p.fetchFor({ sessionId: 's', http, settings, mode: 'auto', onSend: () => { if (refuse) throw new Error('account skipped') } })
    await run(fetchImpl, gateway.baseUrl, [user('hi')])
    refuse = true
    // pi-ai's SDK rewords thrown fetch errors; check the shim's own rejection directly.
    for (let i = 0; i < 3; i++) {
      await expect(fetchImpl(`${gateway.baseUrl}/responses`, {
        method: 'POST', headers: { authorization: 'Bearer fixture-key' }, body: JSON.stringify({ stream: true, model: 'm', input: [] }),
      })).rejects.toThrow('account skipped')
    }
    refuse = false
    expect((await run(fetchImpl, gateway.baseUrl, [user('again')])).text).toBe('ok')
    expect(http).not.toHaveBeenCalled()
    expect(gateway.connections()).toBe(1)
    expect(events.some(event => event.kind === 'paused' || event.kind === 'fallback')).toBe(false)
  })

  it('does not send a turn whose signal is already aborted', async () => {
    const gateway = await server((_frame, socket) => send(socket, textTurn('resp_1', 'ok')))
    const controller = new AbortController()
    controller.abort(new Error('already'))
    const fetchImpl = pool().fetchFor({ sessionId: 's', http: vi.fn(), settings, mode: 'auto' })
    await expect(fetchImpl(`${gateway.baseUrl}/responses`, { method: 'POST', body: JSON.stringify({ stream: true, input: [] }), signal: controller.signal }))
      .rejects.toThrow('already')
    expect(gateway.frames).toHaveLength(0)
  })

  it('reports error events after the first frame and leaves no continuation', async () => {
    const gateway = await server((_frame, socket, index) => {
      if (index === 0) send(socket, [{ type: 'response.created', response: { id: 'resp_x' } }, { type: 'response.failed', response: { id: 'resp_x', error: { code: 'rate_limit_exceeded', message: 'slow down' } } }])
      else send(socket, textTurn('resp_2', 'fresh'))
    })
    const errors: unknown[] = []
    const events: GoWebSocketEvent[] = []
    const fetchImpl = pool(events).fetchFor({ sessionId: 's', http: vi.fn(), settings, mode: 'auto', onStreamError: error => errors.push(error) })
    const failed = await run(fetchImpl, gateway.baseUrl, [user('a')])
    expect(failed.error).toBeDefined()
    expect(errors).toEqual([{ code: 'rate_limit_exceeded', message: 'slow down' }])
    await run(fetchImpl, gateway.baseUrl, [user('a'), user('b')])
    expect(gateway.frames[1]).not.toHaveProperty('previous_response_id')
    expect(events.filter(event => event.kind === 'delta')).toHaveLength(0)
  })

  it('does not count API error frames toward the pause', async () => {
    const gateway = await server((_frame, socket) => socket.send(JSON.stringify({ type: 'error', error: { code: 'context_length_exceeded', message: 'too long' } })))
    const http = vi.fn<typeof globalThis.fetch>(async () => sseResponse(textTurn('resp_http', 'http')))
    const events: GoWebSocketEvent[] = []
    const fetchImpl = pool(events).fetchFor({ sessionId: 's', http, settings, mode: 'auto' })
    for (let i = 0; i < 3; i++) await run(fetchImpl, gateway.baseUrl, [user('hi')])
    expect(events.some(event => event.kind === 'paused')).toBe(false)
    expect(gateway.frames).toHaveLength(3)
    expect(gateway.connections()).toBe(1)
  })

  it('uses a separate socket per credential', async () => {
    const gateway = await server((_frame, socket) => send(socket, textTurn('resp_1', 'ok')))
    const p = pool()
    const fetchImpl = p.fetchFor({ sessionId: 's', http: vi.fn(), settings, mode: 'auto' })
    const runWithKey = (apiKey: string) => (async () => {
      const events = responsesStream(model(gateway.baseUrl), { messages: [user('hi')] } as any, { apiKey, fetch: fetchImpl, cacheRetention: 'none' } as any)
      for await (const event of events as AsyncIterable<any>) if (event.type === 'done' || event.type === 'error') return event.type
    })()
    expect(await runWithKey('key-a')).toBe('done')
    expect(await runWithKey('key-b')).toBe('done')
    expect(await runWithKey('key-a')).toBe('done')
    expect(gateway.connections()).toBe(2)
    expect(new Set(gateway.handshakes.map(headers => headers.authorization))).toEqual(new Set(['Bearer key-a', 'Bearer key-b']))
  })

  it('closes idle sockets and forgets the session', async () => {
    const gateway = await server((_frame, socket) => send(socket, textTurn('resp_1', 'ok')))
    const events: GoWebSocketEvent[] = []
    const p = pool(events)
    await run(p.fetchFor({ sessionId: 's', http: vi.fn(), settings: { ...settings, idleTimeoutMs: 100 }, mode: 'auto' }), gateway.baseUrl, [user('hi')])
    expect(p.size).toBe(1)
    await new Promise(resolve => setTimeout(resolve, 250))
    expect(events.map(event => event.kind)).toContain('idle-close')
    expect(p.size).toBe(0)
  })

  it('replaces a socket older than maxSocketAgeMs', async () => {
    const gateway = await server((_frame, socket) => send(socket, textTurn('resp_1', 'ok')))
    let now = 1_000
    const p = new GoResponsesWebSocketPool({ now: () => now })
    cleanups.push(() => p.dispose())
    const fetchImpl = p.fetchFor({ sessionId: 's', http: vi.fn(), settings: { ...settings, maxSocketAgeMs: 1_000 }, mode: 'auto' })
    await run(fetchImpl, gateway.baseUrl, [user('hi')])
    now += 5_000
    await run(fetchImpl, gateway.baseUrl, [user('hi')])
    expect(gateway.connections()).toBe(2)
  })

  it('closes every socket on dispose', async () => {
    const gateway = await server((_frame, socket) => send(socket, textTurn('resp_1', 'ok')))
    const p = new GoResponsesWebSocketPool()
    await run(p.fetchFor({ sessionId: 's', http: vi.fn(), settings, mode: 'auto' }), gateway.baseUrl, [user('hi')])
    p.dispose()
    await new Promise(resolve => setTimeout(resolve, 50))
    expect(gateway.openClients()).toBe(0)
  })

  it('frees the session when a consumer aborts without reading or cancelling', async () => {
    const gateway = await server((_frame, socket, index) => {
      if (index === 0) socket.send(JSON.stringify({ type: 'response.created', response: { id: 'resp_1' } }))
      else send(socket, textTurn('resp_2', 'next'))
    })
    const http = vi.fn<typeof globalThis.fetch>()
    const fetchImpl = pool().fetchFor({ sessionId: 's', http, settings, mode: 'auto' })
    const controller = new AbortController()
    const response = await fetchImpl(`${gateway.baseUrl}/responses`, {
      method: 'POST', headers: { authorization: 'Bearer fixture-key' }, signal: controller.signal, body: JSON.stringify({ stream: true, model: 'm', input: [] }),
    })
    expect(response.headers.get('x-dsh-go-transport')).toBe('websocket')
    controller.abort(new Error('gone'))
    const next = await run(fetchImpl, gateway.baseUrl, [user('b')])
    expect(next.text).toBe('next')
    expect(http).not.toHaveBeenCalled()
    expect(gateway.connections()).toBe(2)
  })

  it('does not accumulate session state for sessions that failed before the first frame', async () => {
    const gateway = await server(() => {})
    const p = pool()
    const http = vi.fn<typeof globalThis.fetch>(async () => sseResponse(textTurn('resp_http', 'http')))
    for (let i = 0; i < 5; i++) {
      const controller = new AbortController()
      setTimeout(() => controller.abort(new Error('stop')), 30)
      const fetchImpl = p.fetchFor({ sessionId: `s${i}`, http, settings, mode: 'auto' })
      await fetchImpl(`${gateway.baseUrl}/responses`, { method: 'POST', signal: controller.signal, body: JSON.stringify({ stream: true, model: 'm', input: [] }) }).catch(() => {})
    }
    expect(p.size).toBe(0)
  })

  it('goes straight to HTTP in http mode', async () => {
    const gateway = await server(() => {})
    const http = vi.fn<typeof globalThis.fetch>(async () => sseResponse(textTurn('resp_http', 'http')))
    await run(pool().fetchFor({ sessionId: 's', http, settings, mode: 'http' }), gateway.baseUrl, [user('hi')])
    expect(gateway.handshakes).toHaveLength(0)
    expect(http).toHaveBeenCalledTimes(1)
  })
})

describe('continuationDelta', () => {
  const previous = { body: { model: 'm', tools: [], input: [{ role: 'user', content: 'a' }] }, responseId: 'r1', outputIds: ['rs', 'msg', 'fc'] }
  const replay = [{ type: 'reasoning', id: 'rs' }, { type: 'message', role: 'assistant', id: 'msg', content: [] }, { type: 'function_call', id: 'fc', call_id: 'c' }]
  it('drops the replayed assistant output and keeps the new items', () => {
    expect(continuationDelta({ model: 'm', tools: [], input: [
      { role: 'user', content: 'a' }, ...replay, { type: 'function_call_output', call_id: 'c', output: 'x' },
    ] }, previous)).toEqual([{ type: 'function_call_output', call_id: 'c', output: 'x' }])
  })
  it('refuses when the replayed output is not the completed response (a dropped turn)', () => {
    expect(continuationDelta({ model: 'm', tools: [], input: [{ role: 'user', content: 'a' }, { role: 'user', content: 'b' }] }, previous)).toBeUndefined()
    expect(continuationDelta({ model: 'm', tools: [], input: [{ role: 'user', content: 'a' }, replay[0], replay[1], { role: 'user', content: 'b' }] }, previous)).toBeUndefined()
  })
  it('refuses replayed output items without ids', () => {
    expect(continuationDelta({ model: 'm', tools: [], input: [{ role: 'user', content: 'a' }, { type: 'message', role: 'assistant', content: [] }, { role: 'user', content: 'b' }] },
      { ...previous, outputIds: ['x'] })).toBeUndefined()
  })
  it('refuses a request whose other fields changed', () => {
    expect(continuationDelta({ model: 'm', tools: [{ name: 't' }], input: [{ role: 'user', content: 'a' }, { role: 'user', content: 'b' }] }, previous)).toBeUndefined()
  })
  it('refuses a request whose prefix diverged', () => {
    expect(continuationDelta({ model: 'm', tools: [], input: [{ role: 'user', content: 'z' }, { role: 'user', content: 'b' }] }, previous)).toBeUndefined()
  })
})
