/**
 * API client for docsChat backend.
 */

const BASE_URL = import.meta.env.VITE_API_URL || 'http://localhost:8000/api/v1';

export class ApiError extends Error {
  constructor(status, message) {
    super(message);
    this.name = 'ApiError';
    this.status = status;
  }
}

async function request(path, options = {}) {
  const res = await fetch(`${BASE_URL}${path}`, {
    ...options,
    headers: { 'Content-Type': 'application/json', ...options.headers },
  });
  if (!res.ok) {
    const body = await res.json().catch(() => ({ detail: res.statusText }));
    throw new ApiError(res.status, body.detail || 'Unknown error');
  }
  return res;
}

// ─── Documents ─────────────────────────────────────────────────

export async function fetchDocuments() {
  const res = await request('/documents');
  return res.json();
}

export async function fetchDocument(id) {
  const res = await request(`/documents/${id}`);
  return res.json();
}

export async function uploadDocument(file) {
  const formData = new FormData();
  formData.append('file', file);
  const res = await fetch(`${BASE_URL}/upload`, { method: 'POST', body: formData });
  if (!res.ok) {
    const body = await res.json().catch(() => ({ detail: res.statusText }));
    throw new ApiError(res.status, body.detail || 'Upload failed');
  }
  return res.json();
}

export async function deleteDocument(id) {
  await request(`/documents/${id}`, { method: 'DELETE' });
}

export async function fetchHealth() {
  const res = await request('/health');
  return res.json();
}

// ─── Streaming Chat ─────────────────────────────────────────────

/**
 * Stream chat response via SSE with conversation history.
 *
 * @param {string} question
 * @param {number[]|null} documentIds
 * @param {{ role: string, content: string }[]|null} conversationHistory - Last N messages
 * @param {{ onToken, onSources, onStats, onDone, onError }} callbacks
 */
export async function streamChat(question, documentIds, conversationHistory, callbacks) {
  let res;
  try {
    res = await fetch(`${BASE_URL}/chat/stream`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        question,
        document_ids: documentIds,
        conversation_history: conversationHistory,
      }),
    });
  } catch (err) {
    callbacks.onError(`Cannot reach server: ${err.message}`);
    return;
  }

  if (!res.ok || !res.body) {
    const body = await res.json().catch(() => ({ detail: 'Stream error' }));
    callbacks.onError(body.detail || 'Failed to connect to chat stream');
    return;
  }

  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = '';

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;

    buffer += decoder.decode(value, { stream: true });
    const lines = buffer.split('\n');
    buffer = lines.pop() || '';

    for (const line of lines) {
      if (!line.startsWith('data: ')) continue;
      const raw = line.slice(6).trim();
      if (!raw) continue;
      try {
        const event = JSON.parse(raw);
        if (event.type === 'token') callbacks.onToken(event.content);
        else if (event.type === 'sources') callbacks.onSources(event.sources);
        else if (event.type === 'stats' && callbacks.onStats) callbacks.onStats(event.stats);
        else if (event.type === 'done') callbacks.onDone();
      } catch {
        // Ignore malformed SSE frames
      }
    }
  }
}
