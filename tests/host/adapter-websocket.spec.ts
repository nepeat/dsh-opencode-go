import { afterEach, describe, expect, it } from 'vitest'
import { OpencodeGoAdapter } from '../../src/host/llm/adapter.ts'
import { configOf, requestOf, drain } from '../support/host.ts'
import { closeMockGateways, mockGateway, textEvents } from '../support/gateway.ts'
import { modelsDocument, modelEntry, protocolEntry } from '../support/data.ts'
import type { GoWebSocketEvent } from '../../src/host/llm/responses-websocket.ts'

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
      const chunks = await drain(adapter.stream(requestOf()))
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
      const chunks = await drain(adapter.stream(requestOf()))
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
      const chunks = await drain(adapter.stream(requestOf()))
      expect(text(chunks as never)).toBe('hello')
      expect(gateway.websocketFrames).toHaveLength(0)
    } finally { await adapter.dispose() }
  })

  it('never uses WebSocket with transport=http', async () => {
    const gateway = await mockGateway({ ...listing, websocket: () => { throw new Error('should not be used') } })
    gateway.pushCompletions({ events: textEvents })
    const adapter = new OpencodeGoAdapter({
      config: () => configOf(gateway.url, { websocketModels: ['deepseek-*'], transport: 'http' }),
      resolveApiKey: async () => 'fixture-key',
    })
    try {
      await drain(adapter.stream(requestOf()))
      expect(gateway.websocketFrames).toHaveLength(0)
      expect(gateway.paths.at(-1)).toBe('/chat/completions')
    } finally { await adapter.dispose() }
  })
})
