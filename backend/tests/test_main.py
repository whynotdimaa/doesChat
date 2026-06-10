from fastapi.testclient import TestClient
from backend.app.main import app

client = TestClient(app)

def test_read_root():
    response = client.get("/")
    assert response.status_code == 200
    res_data = response.json()
    assert res_data["name"] == "docsChat"
    assert "hybrid-search" in res_data["features"]
    assert res_data["docs"] == "/api/v1/docs"
