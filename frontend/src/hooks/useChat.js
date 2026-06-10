import { useState, useCallback } from 'react';
import { streamChat } from '../api/client';

// Max turns to keep in memory (each turn = user + assistant message)
const MAX_HISTORY_TURNS = 4;

export function useChat() {
  const [messages, setMessages] = useState([
    {
      id: 'welcome',
      role: 'assistant',
      content: "Hello! I'm docsChat. Upload a document on the left and ask me anything about it.\n\nI use hybrid search (vector + keyword) and AI reranking to find the most relevant passages before answering.",
      sources: [],
      stats: null,
      done: true,
    },
  ]);
  const [isLoading, setIsLoading] = useState(false);

  /**
   * Build conversation history from current messages to send to the backend.
   * Only includes completed user/assistant pairs (skips welcome message and in-progress).
   */
  const buildHistory = useCallback((currentMessages) => {
    const completed = currentMessages.filter(
      (m) => m.done && m.role !== 'system' && m.id !== 'welcome'
    );
    // Take last MAX_HISTORY_TURNS * 2 messages (pairs of user + assistant)
    const recent = completed.slice(-(MAX_HISTORY_TURNS * 2));
    return recent.map((m) => ({ role: m.role, content: m.content }));
  }, []);

  const sendMessage = useCallback(async (question, documentIds = null) => {
    if (isLoading || !question.trim()) return;

    const userMsg = {
      id: `user-${Date.now()}`,
      role: 'user',
      content: question,
      sources: [],
      stats: null,
      done: true,
    };

    const assistantId = `assistant-${Date.now()}`;
    const assistantMsg = {
      id: assistantId,
      role: 'assistant',
      content: '',
      sources: [],
      stats: null,
      done: false,
    };

    // Snapshot current messages for history BEFORE adding new messages
    setMessages((prev) => {
      const history = buildHistory(prev);

      // Kick off the stream with the current history
      setTimeout(() => {
        _runStream(question, documentIds, history, assistantId);
      }, 0);

      return [...prev, userMsg, assistantMsg];
    });

    setIsLoading(true);
  }, [isLoading, buildHistory]);

  const _runStream = async (question, documentIds, history, assistantId) => {
    await streamChat(question, documentIds, history, {
      onToken: (token) => {
        setMessages((prev) =>
          prev.map((m) =>
            m.id === assistantId ? { ...m, content: m.content + token } : m
          )
        );
      },
      onSources: (sources) => {
        setMessages((prev) =>
          prev.map((m) =>
            m.id === assistantId ? { ...m, sources } : m
          )
        );
      },
      onStats: (stats) => {
        setMessages((prev) =>
          prev.map((m) =>
            m.id === assistantId ? { ...m, stats } : m
          )
        );
      },
      onDone: () => {
        setMessages((prev) =>
          prev.map((m) =>
            m.id === assistantId ? { ...m, done: true } : m
          )
        );
        setIsLoading(false);
      },
      onError: (err) => {
        setMessages((prev) =>
          prev.map((m) =>
            m.id === assistantId
              ? { ...m, content: `⚠️ Error: ${err}`, done: true }
              : m
          )
        );
        setIsLoading(false);
      },
    });
  };

  const clearMessages = useCallback(() => {
    setMessages([{
      id: 'welcome',
      role: 'assistant',
      content: "Chat cleared. Upload a document and ask me anything!",
      sources: [],
      stats: null,
      done: true,
    }]);
  }, []);

  return { messages, isLoading, sendMessage, clearMessages };
}
