// Tool-call round trip over Responses/WebSocket.
//   OPENCODE_API_KEY=... node scripts/probe-tools.ts <model>
import { stream } from 'opencode-go-pi-ai/api/openai-responses'
import { normalizeContext } from 'opencode-go-pi-ai'
import { DEFAULT_WEBSOCKET_OPTIONS, GoResponsesWebSocketPool } from '../src/host/llm/responses-websocket.ts'

const apiKey = process.env.OPENCODE_API_KEY!
const modelId = process.argv[2]!
const sessionId = `dsh-go-tools-${Date.now()}`
const kinds: string[] = []
let fallbacks = 0
const pool = new GoResponsesWebSocketPool({ onEvent: e => kinds.push(e.kind) })
const fetchImpl = pool.fetchFor({ sessionId, mode: 'websocket', settings: DEFAULT_WEBSOCKET_OPTIONS,
  http: (i, n) => { fallbacks++; return fetch(i, n) } })
const model = { id: modelId, name: modelId, api: 'openai-responses', provider: 'opencode-go', baseUrl: 'https://opencode.ai/inference/go/openai/v1',
  reasoning: false, input: ['text'], cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 }, contextWindow: 200_000, maxTokens: 1024 } as any
const tools = [{ name: 'lookup_code', description: 'Look up the secret code for a word.', parameters: { type: 'object', properties: { word: { type: 'string' } }, required: ['word'] } }]
const system = 'Use the lookup_code tool when asked for a code. Never guess codes.'
async function turn(messages: any[]) {
  const events = stream(model, normalizeContext({ systemPrompt: system, messages, tools } as any), { apiKey, fetch: fetchImpl, sessionId, headers: { 'x-opencode-session': sessionId } } as any)
  for await (const e of events as AsyncIterable<any>) {
    if (e.type === 'done') return e.message
    if (e.type === 'error') throw new Error(e.error.errorMessage)
  }
  throw new Error('no terminal event')
}
const messages: any[] = [{ role: 'user', content: 'What is the secret code for "otter"? Use the tool, then reply with just the code.', timestamp: Date.now() }]
try {
  const first = await turn(messages)
  const call = first.content.find((c: any) => c.type === 'toolCall')
  if (!call) { console.log(JSON.stringify({ ok: false, why: 'no tool call', stop: first.stopReason, kinds, fallbacks })); process.exit(0) }
  messages.push(first, { role: 'toolResult', toolCallId: call.id, toolName: call.name, content: [{ type: 'text', text: 'ZEBRA-7731' }], isError: false, timestamp: Date.now() })
  const second = await turn(messages)
  const text = second.content.filter((c: any) => c.type === 'text').map((c: any) => c.text).join('')
  console.log(JSON.stringify({ ok: text.includes('ZEBRA-7731'), args: call.arguments, text: text.slice(0, 60), kinds, fallbacks }))
} catch (error) {
  console.log(JSON.stringify({ ok: false, why: (error as Error).message.slice(0, 160), kinds, fallbacks }))
}
pool.dispose()
process.exit(0)
