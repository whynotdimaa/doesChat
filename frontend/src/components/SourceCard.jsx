import React, { useState } from 'react';
import { ChevronDown, ChevronUp } from 'lucide-react';

/**
 * Star rating based on rank position (not fake % scores).
 * Rank 0 = 3 stars, Rank 1 = 2 stars, Rank 2+ = 1 star.
 * Honest: shows relative importance without fabricated numbers.
 */
function StarRating({ rankIndex }) {
  const stars = rankIndex === 0 ? 3 : rankIndex === 1 ? 2 : 1;
  const total = 3;
  return (
    <div className="star-rating" title={`Relevance rank #${rankIndex + 1}`}>
      {Array.from({ length: total }, (_, i) => (
        <span key={i} className={i < stars ? 'star-filled' : 'star-empty'}>★</span>
      ))}
    </div>
  );
}

export default function SourceCard({ source, index }) {
  const [expanded, setExpanded] = useState(false);

  return (
    <div className="source-card">
      <div className="source-card-header" onClick={() => setExpanded((v) => !v)}>
        <div className="source-card-title">
          <span className="source-num">#{index + 1}</span>
          <span className="source-filename">{source.document_filename}</span>
          {source.page_number && (
            <span className="source-page">p.{source.page_number}</span>
          )}
          {source.rerank_score != null && (
            <span className="rerank-label">reranked</span>
          )}
        </div>
        <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
          <StarRating rankIndex={index} />
          {expanded
            ? <ChevronUp size={13} color="var(--text-muted)" />
            : <ChevronDown size={13} color="var(--text-muted)" />}
        </div>
      </div>
      {expanded && (
        <div className="source-card-body">
          {source.content}
        </div>
      )}
    </div>
  );
}
