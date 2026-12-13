// Benchmark: chat completions/HTTP vs Responses/HTTP vs Responses/WebSocket.
//   OPENCODE_API_KEY=... node scripts/bench-websocket.ts [model] [rounds] [turns]
// Each round runs the same multi-turn conversation (large system prompt, a
// short question per turn) once per mode, interleaved, and records per turn:
// time to first token, total time, output tokens, request bytes sent.
import { stream as responses } from 'opencode-go-pi-ai/api/openai-responses'
import { stream as completions } from 'opencode-go-pi-ai/api/openai-completions'
import { WebSocket } from 'undici'
import { normalizeContext } from 'opencode-go-pi-ai'
import { DEFAULT_WEBSOCKET_OPTIONS, GoResponsesWebSocketPool } from '../src/host/llm/responses-websocket.ts'

const apiKey = process.env.OPENCODE_API_KEY
if (!apiKey) { console.error('set OPENCODE_API_KEY'); process.exit(2) }
const modelId = process.argv[2] ?? 'deepseek-v4.1-flash'
const rounds = Number(process.argv[3] ?? 3)
const turns = Number(process.argv[4] ?? 5)
const baseUrl = 'https://opencode.ai/inference/go/openai/v1'

// ~40 KB of stable context, like an agent's system prompt + tool docs.
const system = 'You are a terse assistant. Reference notes follow; answer only what is asked.\n' +
  Array.from({ length: 400 }, (_, i) => `Note ${i}: the item code for entry ${i} is K${(i * 7919) % 10007}; keep answers short.`).join('\n')
const questions = ['Describe a color', 'Describe an animal', 'Explain what entry 42 in the notes is', 'Describe a city', 'Describe a fruit', 'Recall the first color you described and say more about it', 'Describe a planet', 'Describe a tree']
  .map(q => `${q} in about 120 words.`)

type Mode = 'chat-http' | 'responses-http' | 'responses-ws'
interface Sample { mode: Mode; turn: number; ttftMs: number; totalMs: number; outTokens: number; sentBytes: number }

const base = { name: modelId, provider: 'opencode-go', baseUrl, reasoning: false, input: ['text'],
  cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 }, contextWindow: 1_000_000, maxTokens: 512 }

let sent = 0
const countingFetch: typeof fetch = (input, init) => { sent += typeof init?.body === 'string' ? Buffer.byteLength(init.body) : 0; return fetch(input, init) }
const pool = new GoResponsesWebSocketPool({
  factory: (url, init) => {
    const socket = new WebSocket(url, init as never)
    const send = socket.send.bind(socket)
    socket.send = (data: any) => { sent += typeof data === 'string' ? Buffer.byteLength(data) : 0; send(data) }
    return socket
  },
})
const transportEvents: string[] = []

async function conversation(mode: Mode, round: number): Promise<Sample[]> {
  const sessionId = `bench-${mode}-${round}-${Date.now()}`
  const messages: any[] = []
  const samples: Sample[] = []
  const wsFetch = mode === 'responses-ws' ? new GoResponsesWebSocketPool({ factory: (pool as any).factory, onEvent: e => transportEvents.push(`${mode}:${e.kind}`) })
    .fetchFor({ sessionId, mode: 'websocket', settings: DEFAULT_WEBSOCKET_OPTIONS, http: (i, n) => { transportEvents.push('HTTP-FALLBACK'); return countingFetch(i, n) } }) : undefined
  for (let turn = 0; turn < turns; turn++) {
    messages.push({ role: 'user', content: questions[turn % questions.length], timestamp: Date.now() })
    sent = 0
    const started = performance.now()
    let first: number | undefined
    const options = { apiKey, sessionId, headers: { 'x-opencode-session': sessionId }, maxTokens: 512 } as any
    const events = mode === 'chat-http'
      ? completions({ ...base, id: modelId, api: 'openai-completions' } as any, normalizeContext({ systemPrompt: system, messages } as any), { ...options, fetch: countingFetch })
      : responses({ ...base, id: modelId, api: 'openai-responses' } as any, normalizeContext({ systemPrompt: system, messages } as any), { ...options, fetch: mode === 'responses-ws' ? wsFetch : countingFetch })
    let message: any
    for await (const event of events as AsyncIterable<any>) {
      if (first === undefined && (event.type === 'text_delta' || event.type === 'thinking_delta')) first = performance.now()
      if (event.type === 'done') message = event.message
      if (event.type === 'error') throw new Error(`${mode} turn ${turn}: ${event.error.errorMessage}`)
    }
    const end = performance.now()
    messages.push(message)
    samples.push({ mode, turn, ttftMs: (first ?? end) - started, totalMs: end - started, outTokens: message.usage.output, sentBytes: sent })
  }
  return samples
}

const all: Sample[] = []
const modes: Mode[] = ['chat-http', 'responses-http', 'responses-ws']
for (let round = 0; round < rounds; round++) {
  for (const mode of round % 2 ? [...modes].reverse() : modes) {
    try { all.push(...await conversation(mode, round)) } catch (error) { console.log(`! ${(error as Error).message}`) }
  }
  console.log(`round ${round + 1}/${rounds} done`)
}

const median = (xs: number[]) => { const s = [...xs].sort((a, b) => a - b); return s.length ? s[Math.floor(s.length / 2)]! : NaN }
const fmt = (n: number, d = 0) => Number.isFinite(n) ? n.toFixed(d) : '-'
console.log(`\nmodel ${modelId}, ${rounds} rounds x ${turns} turns, medians`)
console.log('mode            turns  ttft_ms  total_ms  decode_tps  e2e_tps  sent_B(turn1)  sent_B(later)')
for (const mode of modes) {
  const s = all.filter(x => x.mode === mode)
  if (!s.length) { console.log(mode.padEnd(16), 'no samples'); continue }
  const decode = s.map(x => x.outTokens / Math.max(1, (x.totalMs - x.ttftMs) / 1000))
  const e2e = s.map(x => x.outTokens / (x.totalMs / 1000))
  console.log(mode.padEnd(16), String(s.length).padStart(5), fmt(median(s.map(x => x.ttftMs))).padStart(8), fmt(median(s.map(x => x.totalMs))).padStart(9),
    fmt(median(decode), 1).padStart(11), fmt(median(e2e), 1).padStart(8),
    fmt(median(s.filter(x => x.turn === 0).map(x => x.sentBytes))).padStart(14), fmt(median(s.filter(x => x.turn > 0).map(x => x.sentBytes))).padStart(14))
}
const counts: Record<string, number> = {}
for (const e of transportEvents) counts[e] = (counts[e] ?? 0) + 1
console.log('transport events:', JSON.stringify(counts))
process.exit(0)
