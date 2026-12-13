import { afterEach, describe, expect, it } from 'vitest'
import { OpencodeGoAdapter } from '../../src/host/llm/adapter.ts'
import { configOf, requestOf, drain } from '../support/host.ts'
import { closeMockGateways, mockGateway, textEvents } from '../support/gateway.ts'
import { modelsDocument, modelEntry, protocolEntry } from '../support/data.ts'
import type { GoWebSocketEvent } from '../../src/host/llm/responses-websocket.ts'
import { websocketFailureCode } from '../../src/host/llm/adapter.ts'

const listing = { status: 200, body: modelsDocument({ 'deepseek-v4.1-flash': modelEntry({ api: protocolEntry('chat-completions') }) }) }

function turn(id: string, text: string): unknown[] {
  const item = { type: 'message', id: `msg_${id}`, role: 'assistant', status: 'completed', content: [{ type: 'output_text', text, annotations: [] }] }
  return [
    { type: 'response.created', response: { id } },
    { type: 'response.output_item.added', output_index: 0, item: { ...item, content: [] } },
    { type: 'response.output_text.delta', output_index: 0, content_index: 0, delta: text },
    { type: 'response.output_item.done', output_index: 0, item },
    { type: 'response.completed', response: { id, status: 'completed', output: [item], usage: { input_tokens: 4, output_tokens: 1, total_tokens: 5 } } },
  ]
}

const text = (chunks: Array<{ type: string; text?: string }>) => chunks.filter(chunk => chunk.type === 'text-delta').map(chunk => chunk.text).join('')

describe('websocketModels through the adapter', () => {
  afterEach(closeMockGateways)

  it('runs a listed chat-completions model as Responses over WebSocket', async () => {
    const gateway = await mockGateway({ ...listing, websocket: (_frame, send) => { for (const event of turn('resp_1', 'over ws')) send(event) } })
    const events: GoWebSocketEvent[] = []
    const adapter = new OpencodeGoAdapter({
      config: () => configOf(gateway.url, { websocketModels: ['deepseek-*'] }),
      resolveApiKey: async () => 'fixture-key',
      onTransportEvent: event => events.push(event),
    })
    try {
      const chunks = await drain(adapter.stream(requestOf({ sessionId: 'session-ws' })))
      expect(text(chunks as never)).toBe('over ws')
      expect(chunks.at(-1)).toMatchObject({ type: 'finish', reason: { kind: 'stop' } })
      expect(gateway.websocketFrames[0]).toMatchObject({ type: 'response.create', model: 'deepseek-v4.1-flash' })
      expect(gateway.paths).not.toContain('/chat/completions')
      expect(gateway.paths).toContain('ws:/responses')
      expect(events.map(event => event.kind)).toContain('open')
    } finally { await adapter.dispose() }
  })

  it('reruns on chat completions when the gateway refuses WebSocket', async () => {
    const gateway = await mockGateway(listing)
    gateway.pushCompletions({ events: textEvents })
    const adapter = new OpencodeGoAdapter({
      config: () => configOf(gateway.url, { websocketModels: ['deepseek-*'] }),
      resolveApiKey: async () => 'fixture-key',
    })
    try {
      const chunks = await drain(adapter.stream(requestOf({ sessionId: 'session-ws' })))
      expect(text(chunks as never)).toBe('hello')
      expect(chunks.at(-1)).toMatchObject({ type: 'finish', reason: { kind: 'stop' } })
      expect(gateway.paths.at(-1)).toBe('/chat/completions')
      expect(gateway.paths).not.toContain('/responses')
    } finally { await adapter.dispose() }
  })

  it('leaves unlisted chat-completions models on HTTP', async () => {
    const gateway = await mockGateway({ ...listing, websocket: () => { throw new Error('should not be used') } })
    gateway.pushCompletions({ events: textEvents })
    const adapter = new OpencodeGoAdapter({ config: () => configOf(gateway.url), resolveApiKey: async () => 'fixture-key' })
    try {
      const chunks = await drain(adapter.stream(requestOf({ sessionId: 'session-ws' })))
      expect(text(chunks as never)).toBe('hello')
      expect(gateway.websocketFrames).toHaveLength(0)
    } finally { await adapter.dispose() }
  })

  it('skips WebSocket for a call without a session id', async () => {
    const gateway = await mockGateway({ ...listing, websocket: () => { throw new Error('should not be used') } })
    gateway.pushCompletions({ events: textEvents })
    const adapter = new OpencodeGoAdapter({ config: () => configOf(gateway.url, { websocketModels: ['deepseek-*'] }), resolveApiKey: async () => 'fixture-key' })
    try {
      const chunks = await drain(adapter.stream(requestOf()))
      expect(text(chunks as never)).toBe('hello')
      expect(gateway.websocketFrames).toHaveLength(0)
    } finally { await adapter.dispose() }
  })

  it('maps a rate limit reported mid-stream to RATE_LIMIT', async () => {
    const gateway = await mockGateway({ ...listing, websocket: (_frame, send) => {
      send({ type: 'response.created', response: { id: 'resp_x' } })
      send({ type: 'response.failed', response: { id: 'resp_x', error: { code: 'rate_limit_exceeded', message: 'Rate limit reached' } } })
    } })
    const adapter = new OpencodeGoAdapter({ config: () => configOf(gateway.url, { websocketModels: ['deepseek-*'] }), resolveApiKey: async () => 'fixture-key' })
    try {
      const chunks = await drain(adapter.stream(requestOf({ sessionId: 'session-ws' })))
      expect(chunks.at(-1)).toMatchObject({ type: 'finish', reason: { kind: 'error', failure: { code: 'RATE_LIMIT' } } })
    } finally { await adapter.dispose() }
  })

  it('closes its WebSocket sessions on dispose', async () => {
    const gateway = await mockGateway({ ...listing, websocket: (_frame, send) => { for (const event of turn('resp_1', 'over ws')) send(event) } })
    const adapter = new OpencodeGoAdapter({ config: () => configOf(gateway.url, { websocketModels: ['deepseek-*'] }), resolveApiKey: async () => 'fixture-key' })
    await drain(adapter.stream(requestOf({ sessionId: 'session-ws' })))
    await adapter.dispose()
    await new Promise(resolve => setTimeout(resolve, 50))
    expect(gateway.openWebSockets()).toBe(0)
  })

  it('never uses WebSocket with transport=http', async () => {
    const gateway = await mockGateway({ ...listing, websocket: () => { throw new Error('should not be used') } })
    gateway.pushCompletions({ events: textEvents })
    const adapter = new OpencodeGoAdapter({
      config: () => configOf(gateway.url, { websocketModels: ['deepseek-*'], transport: 'http' }),
      resolveApiKey: async () => 'fixture-key',
    })
    try {
      await drain(adapter.stream(requestOf({ sessionId: 'session-ws' })))
      expect(gateway.websocketFrames).toHaveLength(0)
      expect(gateway.paths.at(-1)).toBe('/chat/completions')
    } finally { await adapter.dispose() }
  })
})

describe('websocketFailureCode', () => {
  it.each([
    [{ code: 'rate_limit_exceeded', message: 'Rate limit reached' }, 'RATE_LIMIT'],
    [{ type: 'MonthlyLimitError', message: 'monthly limit reached' }, 'QUOTA'],
    [{ code: 'insufficient_quota', message: 'quota' }, 'QUOTA'],
    [{ type: 'AuthError', message: 'bad key' }, 'INVALID_CREDENTIAL'],
    [{ type: 'PermissionError', message: '403 forbidden by data policy' }, 'PERMISSION_DENIED'],
    [{ code: 'context_length_exceeded', message: 'too long' }, 'CONTEXT_WINDOW_EXCEEDED'],
    [{ message: 'Insufficient permissions for this region' }, undefined],
    [{ code: 'invalid_request_error', message: 'insufficient remaining budget' }, undefined],
    [{ message: 'rate limited, try later' }, undefined],
  ])('classifies %j as %s by code/type only', (error, expected) => {
    expect(websocketFailureCode(error)).toBe(expected)
  })
})
