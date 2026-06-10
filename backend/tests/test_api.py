import io
import json
import pytest
from fastapi.testclient import TestClient
from backend.app.main import app
from backend.app.core.config import settings

client = TestClient(app)


def test_health_endpoint():
    """Verify system health endpoint return properties."""
    response = client.get(f"{settings.API_V1_STR}/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] in ("ok", "degraded")
    assert "database" in data
    assert "groq_configured" in data
    assert isinstance(data["groq_configured"], bool)
    assert data["version"] == settings.VERSION


def test_list_documents():
    """Verify listing documents returns a JSON structure with total and document list."""
    response = client.get(f"{settings.API_V1_STR}/documents")
    assert response.status_code == 200
    data = response.json()
    assert "total" in data
    assert "documents" in data
    assert isinstance(data["documents"], list)


def test_upload_empty_file_rejected():
    """Verify that uploading an empty file is rejected with 400 Bad Request."""
    files = {"file": ("empty.txt", b"", "text/plain")}
    response = client.post(f"{settings.API_V1_STR}/upload", files=files)
    assert response.status_code == 400
    assert "Empty file" in response.json()["detail"]


def test_upload_valid_file_and_deletion():
    """Verify a valid document can be uploaded, fetched, and deleted."""
    # 1. Upload
    content = b"This is a test document to verify the upload and delete endpoints of docsChat."
    files = {"file": ("test_upload_integration.txt", content, "text/plain")}
    response = client.post(f"{settings.API_V1_STR}/upload", files=files)
    assert response.status_code == 202
    doc_data = response.json()
    assert doc_data["filename"] == "test_upload_integration.txt"
    assert doc_data["status"] == "processing"
    doc_id = doc_data["id"]

    # 2. Get document by ID
    response = client.get(f"{settings.API_V1_STR}/documents/{doc_id}")
    assert response.status_code == 200
    assert response.json()["id"] == doc_id

    # 3. Clean up (Delete document)
    response = client.delete(f"{settings.API_V1_STR}/documents/{doc_id}")
    assert response.status_code == 204

    # 4. Verify document is deleted
    response = client.get(f"{settings.API_V1_STR}/documents/{doc_id}")
    assert response.status_code == 404


def test_chat_general_greeting():
    """Verify that the chat endpoint can handle general greeting messages using LLM's own knowledge."""
    payload = {
        "question": "Hello, who are you? Tell me briefly.",
        "conversation_history": []
    }
    response = client.post(f"{settings.API_V1_STR}/chat", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert "answer" in data
    assert "sources" in data
    assert data["model"] == settings.GROQ_MODEL
    # Since it's a general question, sources could be empty, but should exist
    assert isinstance(data["sources"], list)


def test_chat_stream_general_greeting():
    """Verify that the chat stream endpoint returns a valid event stream for greetings."""
    payload = {
        "question": "Hi, answer with one word: Yes",
        "conversation_history": []
    }
    response = client.post(f"{settings.API_V1_STR}/chat/stream", json=payload)
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    
    # Read the event stream
    events = []
    for line in response.iter_lines():
        if isinstance(line, bytes):
            line = line.decode("utf-8")
        if line.startswith("data: "):
            data_str = line[6:]
            event_data = json.loads(data_str)
            events.append(event_data)

    # We expect token events, sources event, stats event, and done event
    assert len(events) > 0
    event_types = [e["type"] for e in events]
    assert "done" in event_types
    assert "sources" in event_types
    assert "stats" in event_types
    
    # Let's verify stats event content
    stats_event = next(e for e in events if e["type"] == "stats")
    assert "stats" in stats_event
    assert "model" in stats_event["stats"]
    assert stats_event["stats"]["model"] == settings.GROQ_MODEL
