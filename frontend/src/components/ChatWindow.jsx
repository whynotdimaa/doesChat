import React, { useEffect, useRef, useState } from 'react';
import { Send, Trash2, Bot, User, FileSearch, Cpu } from 'lucide-react';
import SourceCard from './SourceCard';

function ThinkingDots() {
  return (
    <div className="thinking-dots">
      <span /><span /><span />
    </div>
  );
}

function StatsBar({ stats }) {
  if (!stats) return null;
  return (
    <div className="stats-bar">
      <Cpu size={11} />
      <span>{stats.retrieval_mode || stats.mode || 'hybrid + rerank'}</span>
      <span className="stats-sep">·</span>
      <span>{stats.chunks_retrieved} chunks used</span>
      {stats.retrieval_query && (
        <>
          <span className="stats-sep">·</span>
          <span
            className="stats-condensed"
            title={`Search query rewritten to: "${stats.retrieval_query}"`}
          >
            ✦ query rewritten
          </span>
        </>
      )}
    </div>
  );
}

function Message({ msg }) {
  const isUser = msg.role === 'user';
  return (
    <div className={`message-row ${isUser ? 'message-user' : 'message-assistant'}`}>
      <div className="message-avatar">
        {isUser ? 'U' : 'AI'}
      </div>
      <div className="message-body">
        <div className={`message-bubble ${isUser ? 'bubble-user' : 'bubble-assistant'}`}>
          {msg.content || (!msg.done && <ThinkingDots />)}
          {!msg.done && msg.content && (
            <span className="cursor-blink">|</span>
          )}
        </div>

        {/* Retrieval stats — shown after response completes */}
        {msg.stats && msg.done && <StatsBar stats={msg.stats} />}

        {/* Source citations */}
        {msg.sources && msg.sources.length > 0 && msg.done && (
          <div className="sources-section">
            <p className="sources-label">
              <FileSearch size={11} /> Sources ({msg.sources.length})
            </p>
            <div className="sources-list">
              {msg.sources.map((src, i) => (
                <SourceCard key={i} source={src} index={i} />
              ))}
            </div>
          </div>
        )}
      </div>
    </div>
  );
}

export default function ChatWindow({ messages, isLoading, onSend, onClear }) {
  const [input, setInput] = useState('');
  const bottomRef = useRef(null);
  const textareaRef = useRef(null);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages]);

  // Auto-grow textarea
  useEffect(() => {
    const el = textareaRef.current;
    if (!el) return;
    el.style.height = 'auto';
    el.style.height = `${Math.min(el.scrollHeight, 160)}px`;
  }, [input]);

  const handleSubmit = (e) => {
    e.preventDefault();
    const q = input.trim();
    if (!q || isLoading) return;
    setInput('');
    onSend(q);
  };

  const handleKey = (e) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      handleSubmit(e);
    }
  };

  const suggestions = [
    'What is this document about?',
    'Summarize the key points',
    'What are the main conclusions?',
    'List all action items or recommendations',
  ];

  return (
    <div className="chat-window">
      <div className="chat-header">
        <div className="chat-header-left">
          <div className="chat-header-icon">
            <Bot size={16} color="white" />
          </div>
          <div>
            <p className="chat-header-title">Ask your documents</p>
            <p className="chat-header-subtitle">Hybrid search · Reranking · Multi-turn · Groq llama-3.3-70b</p>
          </div>
        </div>
        <button className="clear-btn" onClick={onClear}>
          <Trash2 size={13} /> Clear
        </button>
      </div>

      <div className="messages-container">
        {messages.map((msg) => (
          <Message key={msg.id} msg={msg} />
        ))}
        <div ref={bottomRef} />
      </div>

      {messages.length <= 1 && (
        <div className="suggestions-row">
          {suggestions.map((s) => (
            <button key={s} className="suggestion-chip" onClick={() => onSend(s)}>
              {s}
            </button>
          ))}
        </div>
      )}

      <form className="chat-input-form" onSubmit={handleSubmit}>
        <textarea
          ref={textareaRef}
          className="chat-input"
          placeholder="Ask anything… (Enter to send, Shift+Enter for new line)"
          value={input}
          onChange={(e) => setInput(e.target.value)}
          onKeyDown={handleKey}
          rows={1}
          disabled={isLoading}
        />
        <button
          type="submit"
          className="send-btn"
          disabled={isLoading || !input.trim()}
        >
          <Send size={15} />
        </button>
      </form>
    </div>
  );
}
