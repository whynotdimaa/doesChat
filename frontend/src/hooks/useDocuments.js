import { useState, useCallback, useEffect } from 'react';
import { fetchDocuments, uploadDocument, deleteDocument, fetchDocument } from '../api/client';

export function useDocuments() {
  const [documents, setDocuments] = useState([]);
  const [uploading, setUploading] = useState(false);
  const [uploadProgress, setUploadProgress] = useState(null); // { filename, stage }
  const [error, setError] = useState(null);

  const loadDocuments = useCallback(async () => {
    try {
      const data = await fetchDocuments();
      setDocuments(data.documents || []);
    } catch (e) {
      setError(e.message);
    }
  }, []);

  useEffect(() => {
    loadDocuments();
  }, [loadDocuments]);

  const upload = useCallback(async (file) => {
    setUploading(true);
    setError(null);
    setUploadProgress({ filename: file.name, stage: 'Uploading...' });

    try {
      const doc = await uploadDocument(file);
      // Optimistically add the doc as processing
      setDocuments((prev) => [doc, ...prev]);
      setUploadProgress({ filename: file.name, stage: 'Processing & embedding...' });

      // Poll until ready or error
      let attempts = 0;
      const maxAttempts = 60; // 60 * 2s = 2 min timeout
      const poll = setInterval(async () => {
        attempts++;
        try {
          const updated = await fetchDocument(doc.id);
          if (updated.status === 'ready' || updated.status === 'error') {
            clearInterval(poll);
            setDocuments((prev) =>
              prev.map((d) => (d.id === updated.id ? updated : d))
            );
            setUploading(false);
            setUploadProgress(null);
          }
          if (attempts >= maxAttempts) {
            clearInterval(poll);
            setUploading(false);
            setUploadProgress(null);
          }
        } catch {
          clearInterval(poll);
          setUploading(false);
          setUploadProgress(null);
        }
      }, 2000);

    } catch (e) {
      setError(e.message);
      setUploading(false);
      setUploadProgress(null);
    }
  }, []);

  const remove = useCallback(async (id) => {
    try {
      await deleteDocument(id);
      setDocuments((prev) => prev.filter((d) => d.id !== id));
    } catch (e) {
      setError(e.message);
    }
  }, []);

  return { documents, uploading, uploadProgress, error, upload, remove, reload: loadDocuments };
}
