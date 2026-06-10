import React, { useEffect, useState } from 'react';
import { FileText } from 'lucide-react';
import { fetchHealth } from '../api/client';

export default function Header() {
  const [health, setHealth] = useState(null);

  useEffect(() => {
    fetchHealth()
      .then(setHealth)
      .catch(() => setHealth(null));
  }, []);

  return (
    <header className="app-header">
      {/* Logo */}
      <div className="header-logo">
        <div className="logo-icon">
          <FileText size={15} color="white" strokeWidth={2} />
        </div>
        <span className="logo-text">docsChat</span>
        <span className="logo-sub">/ Chat With Your Docs</span>
      </div>

      {/* Tech stack badges */}
      <div className="header-badges">
        <div className="badge badge-llm">Groq · llama-3.3-70b</div>
        <div className="badge badge-embed">bge-small-en-v1.5</div>
        <div className="badge badge-db">pgvector</div>
      </div>

      {/* Server status */}
      {health && (
        <div className={`health-badge ${health.status === 'ok' ? 'health-ok' : 'health-degraded'}`}>
          <span className="health-dot" />
          {health.status === 'ok' ? 'Connected' : 'Degraded'}
        </div>
      )}
    </header>
  );
}
