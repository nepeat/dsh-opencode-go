import { fixtureModels, modelEntry, modelsDocument } from './data.ts'
import { createServer } from 'node:http'
import { WebSocketServer } from 'ws'
import type { IncomingMessage, Server, ServerResponse } from 'node:http'

export interface MockGateway {
  url: string
  paths: string[]
  headers: IncomingMessage['headers'][]
  bodies: unknown[]
  modelListings: number
  setModelListing: (status: number, body: unknown) => void
  pushCompletions: (script: CompletionsScript) => void
  /** Frames received over WebSocket (when the gateway was given a websocket handler). */
  websocketFrames: Array<Record<string, unknown>>
  /** WebSocket clients still open on this gateway. */
  openWebSockets: () => number
  close: () => Promise<void>
}

export interface CompletionsScript {
  status?: number
  events?: string[]
  namedEvents?: boolean
  body?: string
  headers?: Record<string, string>
  delayMs?: number
  hangOpen?: boolean
  onClose?: () => void
}

const servers: Server[] = []
const websocketServers: WebSocketServer[] = []

export async function closeMockGateways(): Promise<void> {
  // Upgraded sockets are invisible to closeAllConnections; drop them first.
  for (const wss of websocketServers.splice(0)) { for (const client of wss.clients) client.terminate(); wss.close() }
  await Promise.all(servers.splice(0).map(server => new Promise(resolve => { server.closeAllConnections(); server.close(resolve) })))
}

export const textEvents = [
  '{"choices":[{"delta":{"role":"assistant","content":""},"index":0,"finish_reason":null}]}',
  '{"choices":[{"delta":{"content":"hello"},"index":0,"finish_reason":null}]}',
  '{"choices":[{"delta":{},"index":0,"finish_reason":"stop"}],"usage":{"prompt_tokens":3,"completion_tokens":1}}',
  '[DONE]',
]

export const googleTextEvents = [
  { candidates: [{ content: { role: 'model', parts: [{ text: 'thought', thought: true }] } }] },
  { candidates: [{ content: { role: 'model', parts: [{ text: 'hello' }] }, finishReason: 'STOP' }],
    usageMetadata: { promptTokenCount: 3, candidatesTokenCount: 1, thoughtsTokenCount: 1, totalTokenCount: 5 } },
].map(event => JSON.stringify(event))

export async function mockGateway(modelListing: {
  status: number
  body: unknown
  responseBodyTransform?: (body: Buffer, request: IncomingMessage) => Buffer
  responseHeaders?: Record<string, string>
  /** Serve Responses over WebSocket: called per response.create frame with a sender for server events. */
  websocket?: (frame: Record<string, unknown>, send: (event: unknown) => void) => void
}): Promise<MockGateway> {
  const websocketFrames: Array<Record<string, unknown>> = []
  const paths: string[] = []
  const headers: IncomingMessage['headers'][] = []
  const bodies: unknown[] = []
  let listing = modelListing
  let modelListings = 0
  const completions: CompletionsScript[] = []
  const openResponses = new Set<ServerResponse>()
  const server = createServer((request: IncomingMessage, response: ServerResponse) => {
    openResponses.add(response)
    response.on('close', () => {
      openResponses.delete(response)
    })
    let body = ''
    request.on('data', (chunk: Buffer) => { body += chunk.toString('utf8') })
    request.on('end', () => {
      paths.push(request.url ?? '')
      headers.push(request.headers)
      if ((request.url === '/models' || request.url === '/v1/models') && request.method === 'GET') {
        modelListings += 1
        const payload = Buffer.from(JSON.stringify(listing.body))
        const transformed = listing.responseBodyTransform?.(payload, request) ?? payload
        response.writeHead(listing.status, {
          'content-type': 'application/json', 'content-length': String(transformed.byteLength), ...listing.responseHeaders,
        })
        response.end(transformed)
        return
      }
      bodies.push(body.length === 0 ? undefined : JSON.parse(body))
      const behavior = completions.shift()
      if (behavior === undefined) {
        response.writeHead(500, { 'content-type': 'application/json' })
        response.end('{"error":"script exhausted"}')
        return
      }
      if (behavior.onClose) response.once('close', behavior.onClose)
      if (behavior.status !== undefined && behavior.status !== 200) {
        response.writeHead(behavior.status, { 'content-type': 'application/json', ...behavior.headers })
        response.end(behavior.body ?? '{}')
        return
      }
      if (behavior.body !== undefined) {
        response.writeHead(200, { 'content-type': 'application/json', ...behavior.headers })
        response.end(behavior.body)
        return
      }
      response.writeHead(200, { 'content-type': 'text/event-stream', ...behavior.headers })
      if (behavior.hangOpen === true) {
        for (const event of behavior.events ?? []) response.write(`data: ${event}\n\n`)
        return
      }
      let index = 0
      const writeNext = (): void => {
        const event = behavior.events?.[index++]
        if (event === undefined) { response.end(); return }
        response.write(`${behavior.namedEvents ? `event: ${JSON.parse(event).type}\n` : ''}data: ${event}\n\n`)
        if (behavior.delayMs === undefined) writeNext()
        else setTimeout(writeNext, behavior.delayMs)
      }
      writeNext()
    })
  })
  // An HTTP-only gateway: refuse WebSocket upgrades without touching the scripts,
  // so the adapter's WebSocket attempt falls back to HTTP.
  const wss = modelListing.websocket ? new WebSocketServer({ noServer: true }) : undefined
  server.on('upgrade', (request: IncomingMessage, socket: import('node:stream').Duplex, head: Buffer) => {
    if (!wss || !modelListing.websocket) {
      socket.end('HTTP/1.1 426 Upgrade Required\r\nConnection: close\r\nContent-Length: 0\r\n\r\n')
      return
    }
    const handler = modelListing.websocket
    paths.push(`ws:${request.url ?? ''}`)
    headers.push(request.headers)
    wss.handleUpgrade(request, socket, head, client => {
      client.on('message', data => {
        const frame = JSON.parse(String(data)) as Record<string, unknown>
        websocketFrames.push(frame)
        handler(frame, event => client.send(JSON.stringify(event)))
      })
    })
  })
  if (wss) websocketServers.push(wss)
  servers.push(server)
  await new Promise<void>(resolve => server.listen(0, '127.0.0.1', resolve))
  const address = server.address()
  if (address === null || typeof address === 'string') throw new Error('no port')
  return {
    url: `http://127.0.0.1:${address.port}`,
    paths,
    headers,
    bodies,
    websocketFrames,
    openWebSockets: () => [...(wss?.clients ?? [])].filter(client => client.readyState === client.OPEN).length,
    get modelListings() { return modelListings },
    setModelListing: (status, bodyListing) => {
      listing = { status, body: bodyListing }
    },
    pushCompletions: (script) => {
      completions.push(script)
    },
    close: () => new Promise<void>((resolve) => {
      for (const response of openResponses) response.destroy()
      server.close(() => {
        resolve()
      })
    }),
  }
}

export function fullLiveListing(): string[] {
  return ['deepseek-v4-pro', 'deepseek-v4.1-flash', 'kimi-k3', 'minimax-m3']
}

export function listingBody(ids: readonly string[]): unknown {
  const fixtures = fixtureModels()
  return modelsDocument(Object.fromEntries(ids.map(id => [id, fixtures[id] ?? modelEntry({ name: id })])))
}
