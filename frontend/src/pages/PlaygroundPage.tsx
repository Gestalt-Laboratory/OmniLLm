import React, { useRef, useState } from 'react'
import { MessageSquare, Send, Trash2, Zap } from 'lucide-react'
import { ServerState } from '../types'

interface PlaygroundPageProps {
  serverState: ServerState
}

interface ChatItem {
  role: 'user' | 'assistant'
  content: string
  reasoning?: string
  stats?: {
    ttft_ms: number
    decode_tps: number
    prompt_tokens: number
    output_tokens: number
  }
}

export const PlaygroundPage: React.FC<PlaygroundPageProps> = ({ serverState }) => {
  const [messages, setMessages] = useState<ChatItem[]>([])
  const [systemPrompt, setSystemPrompt] = useState('Eres un asistente útil y conciso.')
  const [input, setInput] = useState('')
  const [temperature, setTemperature] = useState(0.7)
  const [maxTokens, setMaxTokens] = useState(2048)
  const [streaming, setStreaming] = useState(false)
  const endRef = useRef<HTMLDivElement>(null)

  const canSend = serverState.status === 'running' && !streaming && input.trim().length > 0

  const send = async () => {
    if (!canSend) return
    const userMsg: ChatItem = { role: 'user', content: input.trim() }
    const nextHistory = [...messages, userMsg]
    setMessages([...nextHistory, { role: 'assistant', content: '', reasoning: '' }])
    setInput('')
    setStreaming(true)

    try {
      const apiMsgs = [
        ...(systemPrompt.trim() ? [{ role: 'system', content: systemPrompt.trim() }] : []),
        ...nextHistory.map((m) => ({ role: m.role, content: m.content })),
      ]

      const res = await fetch('/api/chat/stream', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          messages: apiMsgs,
          temperature,
          max_tokens: maxTokens,
          stream: true,
        }),
      })

      if (!res.ok || !res.body) {
        throw new Error(`Error HTTP ${res.status}`)
      }

      const reader = res.body.getReader()
      const decoder = new TextDecoder()
      let buffer = ''

      while (true) {
        const { done, value } = await reader.read()
        if (done) break
        buffer += decoder.decode(value, { stream: true })
        const lines = buffer.split('\n')
        buffer = lines.pop() || ''

        for (const raw of lines) {
          const line = raw.trim()
          if (!line.startsWith('data:')) continue
          const dataStr = line.slice(5).trim()
          if (dataStr === '[DONE]') continue
          try {
            const parsed = JSON.parse(dataStr)
            if (parsed.error) {
              setMessages((prev) => {
                const copy = [...prev]
                const last = copy[copy.length - 1]
                last.content += `\n[Error: ${parsed.error}]`
                return copy
              })
              continue
            }
            if (parsed.llm_forge_stats) {
              setMessages((prev) => {
                const copy = [...prev]
                copy[copy.length - 1] = { ...copy[copy.length - 1], stats: parsed.llm_forge_stats }
                return copy
              })
              continue
            }
            const delta = parsed.choices?.[0]?.delta
            if (delta) {
              const contentChunk = delta.content || ''
              const reasonChunk = delta.reasoning_content || ''
              if (contentChunk || reasonChunk) {
                setMessages((prev) => {
                  const copy = [...prev]
                  const last = copy[copy.length - 1]
                  copy[copy.length - 1] = {
                    ...last,
                    content: last.content + contentChunk,
                    reasoning: (last.reasoning || '') + reasonChunk,
                  }
                  return copy
                })
                endRef.current?.scrollIntoView({ behavior: 'smooth' })
              }
            }
          } catch {
            /* ignore partial json */
          }
        }
      }
    } catch (e) {
      setMessages((prev) => {
        const copy = [...prev]
        copy[copy.length - 1].content = `Error: ${e instanceof Error ? e.message : String(e)}`
        return copy
      })
    } finally {
      setStreaming(false)
    }
  }

  return (
    <div className="chat-wrap">
      <div className="card" style={{ padding: '12px 16px' }}>
        <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 12, flexWrap: 'wrap' }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
            <MessageSquare size={16} color="var(--cyan)" />
            <strong>Chat de prueba & Benchmark en vivo</strong>
            <span className={`pill ${serverState.status === 'running' ? 'ok' : 'warn'}`}>
              {serverState.status === 'running'
                ? `${serverState.engine}: ${serverState.model_name}`
                : 'Servidor no iniciado'}
            </span>
          </div>
          <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
            <label style={{ fontSize: 12, color: 'var(--text-secondary)' }}>Temp:</label>
            <input
              type="number"
              step="0.1"
              min={0}
              max={2}
              className="input mono"
              style={{ width: 72, padding: '5px 8px' }}
              value={temperature}
              onChange={(e) => setTemperature(Number(e.target.value))}
            />
            <label style={{ fontSize: 12, color: 'var(--text-secondary)' }}>Max tokens:</label>
            <input
              type="number"
              className="input mono"
              style={{ width: 92, padding: '5px 8px' }}
              value={maxTokens}
              onChange={(e) => setMaxTokens(Number(e.target.value) || 2048)}
            />
            <button className="btn btn-sm" type="button" onClick={() => setMessages([])}>
              <Trash2 size={13} /> Limpiar
            </button>
          </div>
        </div>
        <input
          className="input"
          style={{ marginTop: 10, fontSize: 12.5 }}
          value={systemPrompt}
          onChange={(e) => setSystemPrompt(e.target.value)}
          placeholder="System prompt..."
        />
      </div>

      <div className="card chat-messages">
        {messages.length === 0 ? (
          <div style={{ margin: 'auto', textAlign: 'center', color: 'var(--text-muted)' }}>
            Envía un prompt para probar la respuesta del modelo activo y medir <span className="mono">TTFT</span> y{' '}
            <span className="mono">tok/s</span> en el Monitor.
          </div>
        ) : (
          messages.map((m, idx) => (
            <div key={idx} className={`chat-bubble ${m.role}`}>
              {m.reasoning && (
                <details className="think-box">
                  <summary style={{ cursor: 'pointer', fontWeight: 600 }}>Razonamiento</summary>
                  <div style={{ marginTop: 6 }}>{m.reasoning}</div>
                </details>
              )}
              <div>{m.content || (streaming && idx === messages.length - 1 ? 'Generando...' : '')}</div>
              {m.stats && (
                <div className="mono" style={{ marginTop: 8, fontSize: 11.5, color: 'var(--cyan)', display: 'flex', gap: 12 }}>
                  <span>
                    <Zap size={11} style={{ verticalAlign: '-1px' }} /> {m.stats.decode_tps} tok/s
                  </span>
                  <span>TTFT: {m.stats.ttft_ms} ms</span>
                  <span>
                    Tokens: {m.stats.prompt_tokens} in / {m.stats.output_tokens} out
                  </span>
                </div>
              )}
            </div>
          ))
        )}
        <div ref={endRef} />
      </div>

      <div className="card" style={{ padding: 12, display: 'flex', gap: 10 }}>
        <input
          className="input"
          placeholder={
            serverState.status === 'running'
              ? 'Escribe un mensaje para el modelo...'
              : 'Primero inicia un motor en la pestaña Lanzador...'
          }
          value={input}
          onChange={(e) => setInput(e.target.value)}
          onKeyDown={(e) => e.key === 'Enter' && !e.shiftKey && send()}
        />
        <button className="btn btn-primary" type="button" disabled={!canSend} onClick={send}>
          <Send size={15} />
          Enviar
        </button>
      </div>
    </div>
  )
}
