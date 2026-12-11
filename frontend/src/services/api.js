export const RAG_MODES = [
  { id: 'dense', label: 'Dense' },
  { id: 'hybrid', label: 'Hybrid' },
  { id: 'hybrid_rerank', label: 'Hybrid + Rerank' },
  { id: 'agentic', label: 'Agentic' },
];

export const EXAMPLE_QUERIES = [
  {
    id: 'exit',
    label: 'Netcool/Impact Exit()',
    question:
      'In Netcool/Impact IPL, what happens when Exit() is called inside a User Defined Function?',
  },
  {
    id: 'datapower-key',
    label: 'DataPower private key',
    question:
      'How can I export a private key from DataPower Gateway Appliance?\n\nIs it possible to export a private key from DataPower Gateway Appliance?',
  },
  {
    id: 'datapower-psu',
    label: 'DataPower 9235 power supply',
    question:
      "I am receiving AC power supply failures on my DataPower 9235 appliance. How can I resolve this?\n\nI am observing the following errors on my DataPower 9235 device:\n[failure] Power supply '1' has no AC input power, or is not present.\n[failure] Power supply '2' has no AC input power, or is not present.\nDo i need to replace the power supplies?",
  },
];

export function formatDuration(seconds) {
  const value = Number(seconds);
  if (!Number.isFinite(value)) return '—';
  if (value < 10) return `${value.toFixed(2).replace(/0$/, '')}s`;
  return `${value.toFixed(1)}s`;
}

export function formatScore(score, scoreLabel) {
  if (score === null || score === undefined || !Number.isFinite(Number(score))) {
    return '—';
  }
  const num = Number(score);
  if (scoreLabel === 'RRF') return num.toFixed(4);
  return num.toFixed(2);
}

export async function fetchHealth() {
  const res = await fetch('/api/health', { cache: 'no-store' });
  if (!res.ok) {
    throw new Error(`Health check failed (HTTP ${res.status})`);
  }
  return res.json();
}

export async function streamRagQuery({ question, mode, signal, onEvent }) {
  const response = await fetch('/api/query/stream', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ question, mode }),
    signal,
  });

  if (!response.ok) {
    let message = `HTTP ${response.status}`;
    try {
      const data = await response.json();
      if (data && data.error) message = data.error;
    } catch {
      // ignore non-JSON error body
    }
    throw new Error(message);
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder('utf-8');
  let buffer = '';

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true }).replace(/\r\n/g, '\n');

    const frames = buffer.split('\n\n');
    buffer = frames.pop() || '';

    for (const frame of frames) {
      let eventType = 'message';
      const dataLines = [];
      for (const line of frame.split('\n')) {
        if (line.startsWith('event:')) {
          eventType = line.slice(6).trim();
        } else if (line.startsWith('data:')) {
          dataLines.push(line.slice(5).trim());
        }
      }
      if (!dataLines.length) continue;
      try {
        onEvent(eventType, JSON.parse(dataLines.join('\n')));
      } catch {
        // ignore malformed SSE frame
      }
    }
  }
}
