// Live check of Responses over WebSocket against OpenCode Go.
//   OPENCODE_API_KEY=... node scripts/probe-websocket.ts [model] [baseURL]
// Two chained turns through pi-ai's openai-responses adapter and the plugin's
// WebSocket pool; prints the transport events and both answers.
import { stream } from 'opencode-go-pi-ai/api/openai-responses'
import { normalizeContext } from 'opencode-go-pi-ai'
import { DEFAULT_WEBSOCKET_OPTIONS, GoResponsesWebSocketPool } from '../src/host/llm/responses-websocket.ts'

const apiKey = process.env.OPENCODE_API_KEY
if (!apiKey) { console.error('set OPENCODE_API_KEY'); process.exit(2) }
const modelId = process.argv[2] ?? 'deepseek-v4.1-flash'
const baseUrl = process.argv[3] ?? 'https://opencode.ai/inference/go/openai/v1'
const sessionId = `dsh-go-probe-${Date.now()}`

const pool = new GoResponsesWebSocketPool({ onEvent: event => console.log('[ws]', JSON.stringify(event)) })
let httpCalls = 0
const fetchImpl = pool.fetchFor({
  sessionId, mode: 'websocket', settings: DEFAULT_WEBSOCKET_OPTIONS,
  http: (input, init) => { httpCalls++; console.log('[http] fallback', String(input)); return fetch(input, init) },
})
const model = { id: modelId, name: modelId, api: 'openai-responses', provider: 'opencode-go', baseUrl, reasoning: false,
  input: ['text'], cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 }, contextWindow: 1_000_000, maxTokens: 4096 } as any

async function turn(messages: any[]) {
  const started = Date.now()
  const events = stream(model, normalizeContext({ messages } as any), { apiKey, fetch: fetchImpl, sessionId, headers: { 'x-opencode-session': sessionId } } as any)
  for await (const event of events as AsyncIterable<any>) {
    if (event.type === 'done') return { message: event.message, ms: Date.now() - started }
    if (event.type === 'error') throw new Error(event.error.errorMessage)
  }
  throw new Error('no terminal event')
}
const textOf = (message: any) => message.content.filter((c: any) => c.type === 'text').map((c: any) => c.text).join('')

const user = (content: string) => ({ role: 'user', content, timestamp: Date.now() })
const first = await turn([user('Pick a random fruit and reply with just its name.')])
console.log(`turn 1 (${first.ms} ms):`, textOf(first.message))
const second = await turn([user('Pick a random fruit and reply with just its name.'), first.message, user('Which fruit did you just pick? Reply with just the name.')])
console.log(`turn 2 (${second.ms} ms):`, textOf(second.message))
console.log('http fallbacks:', httpCalls)
pool.dispose()
