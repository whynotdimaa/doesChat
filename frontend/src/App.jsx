import React from 'react';
import Header from './components/Header';
import Sidebar from './components/Sidebar';
import ChatWindow from './components/ChatWindow';
import { useDocuments } from './hooks/useDocuments';
import { useChat } from './hooks/useChat';

export default function App() {
  const { documents, uploading, uploadProgress, error, upload, remove } = useDocuments();
  const { messages, isLoading, sendMessage, clearMessages } = useChat();

  return (
    <div className="app-layout">
      <Header />
      <div className="app-body">
        <Sidebar
          documents={documents}
          uploading={uploading}
          uploadProgress={uploadProgress}
          error={error}
          onUpload={upload}
          onDelete={remove}
        />
        <ChatWindow
          messages={messages}
          isLoading={isLoading}
          onSend={sendMessage}
          onClear={clearMessages}
        />
      </div>
    </div>
  );
}
