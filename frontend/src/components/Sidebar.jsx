import React, { useRef, useState } from 'react';
import { Upload, FileText, Loader2, Trash2, CheckCircle2, AlertCircle, Clock } from 'lucide-react';

function DocStatusBadge({ status }) {
  if (status === 'ready') {
    return (
      <span className="doc-status-ready">
        <CheckCircle2 size={11} /> Ready
      </span>
    );
  }
  if (status === 'processing') {
    return (
      <span className="doc-status-processing">
        <Loader2 size={11} className="spin" /> Processing
      </span>
    );
  }
  return (
    <span className="doc-status-error">
      <AlertCircle size={11} /> Error
    </span>
  );
}

export default function Sidebar({ documents, uploading, uploadProgress, error, onUpload, onDelete }) {
  const fileInputRef = useRef(null);
  const [dragging, setDragging] = useState(false);

  const handleFiles = (files) => {
    if (files[0]) onUpload(files[0]);
  };

  const onDrop = (e) => {
    e.preventDefault();
    setDragging(false);
    handleFiles(e.dataTransfer.files);
  };

  const formatSize = (bytes) => {
    if (!bytes) return '';
    if (bytes < 1024) return `${bytes}B`;
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(0)}KB`;
    return `${(bytes / (1024 * 1024)).toFixed(1)}MB`;
  };

  return (
    <aside className="sidebar">
      <div className="sidebar-header">
        <span className="sidebar-title">Documents</span>
        <span className="doc-count-badge">{documents.length}</span>
      </div>

      {/* Upload Zone */}
      <div
        className={`upload-zone ${dragging ? 'dragging' : ''} ${uploading ? 'uploading' : ''}`}
        onDragOver={(e) => { e.preventDefault(); setDragging(true); }}
        onDragLeave={() => setDragging(false)}
        onDrop={onDrop}
        onClick={() => !uploading && fileInputRef.current?.click()}
      >
        <input
          ref={fileInputRef}
          type="file"
          accept=".pdf,.docx,.txt,.md"
          style={{ display: 'none' }}
          onChange={(e) => handleFiles(e.target.files)}
        />
        {uploading ? (
          <div className="upload-processing">
            <Loader2 size={20} className="spin" color="var(--accent)" />
            <p className="upload-stage">{uploadProgress?.stage || 'Processing...'}</p>
            <p className="upload-filename">{uploadProgress?.filename}</p>
          </div>
        ) : (
          <>
            <div className="upload-icon-wrap">
              <Upload size={16} color={dragging ? 'var(--accent)' : 'var(--text-muted)'} />
            </div>
            <p className="upload-label">
              {dragging ? 'Drop file here' : 'Click or drag & drop'}
            </p>
            <p className="upload-formats">PDF · DOCX · TXT · MD</p>
          </>
        )}
      </div>

      {error && (
        <div className="error-banner">
          <AlertCircle size={13} /> {error}
        </div>
      )}

      {/* Document list */}
      <div className="doc-list">
        {documents.length === 0 ? (
          <div className="doc-list-empty">
            <FileText size={28} strokeWidth={1.5} color="var(--text-muted)" />
            <p>No documents yet</p>
          </div>
        ) : (
          documents.map((doc) => (
            <div key={doc.id} className="doc-item">
              <div className="doc-icon">
                <FileText size={14} color="var(--text-secondary)" />
              </div>
              <div className="doc-info">
                <p className="doc-name" title={doc.original_filename}>{doc.original_filename}</p>
                <div className="doc-meta">
                  <DocStatusBadge status={doc.status} />
                  {doc.status === 'ready' && (
                    <span className="doc-meta-detail">
                      {doc.chunk_count}ch · {doc.page_count}p · {formatSize(doc.file_size)}
                    </span>
                  )}
                </div>
              </div>
              <button
                className="doc-delete-btn"
                onClick={(e) => { e.stopPropagation(); onDelete(doc.id); }}
                title="Delete"
              >
                <Trash2 size={13} />
              </button>
            </div>
          ))
        )}
      </div>
    </aside>
  );
}
