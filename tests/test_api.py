import base64

import pytest
from fastapi.testclient import TestClient

from server.assistant import VoiceAssistant
from server.config import Settings
from server.main import create_app


def make_client(assistant: VoiceAssistant, **env: str) -> TestClient:
    settings = Settings.from_env({"MAX_AUDIO_BYTES": "1000", **env})
    return TestClient(create_app(settings, assistant, background=False))


@pytest.fixture
def client(assistant: VoiceAssistant):
    with make_client(assistant) as c:
        yield c


def test_index_and_static_files(client: TestClient) -> None:
    page = client.get("/")
    assert "किसान साथी" in page.text
    script = client.get("/static/app.js")
    assert script.status_code == 200
    # Browsers must re-check the page and script, so an update is never half-loaded.
    assert page.headers["cache-control"] == script.headers["cache-control"] == "no-cache"
    assert "cache-control" not in client.get("/api/health").headers


def test_health(client: TestClient) -> None:
    body = client.get("/api/health").json()
    assert body["data_ready"] and body["data_source"] == "demo" and body["farmer"] == ""


def test_converse_round_trip(client: TestClient) -> None:
    response = client.post(
        "/api/converse",
        files={"audio": ("speech.webm", "धान का हाल?".encode(), "audio/webm")},
        data={"session_id": "abc"},
    )
    body = response.json()
    assert response.status_code == 200
    assert body["intent"] == "question" and body["transcript"] == "धान का हाल?"
    assert base64.b64decode(body["audio_wav_b64"]).startswith(b"RIFF")


def test_converse_rejects_empty_and_oversized_audio(client: TestClient) -> None:
    empty = client.post("/api/converse", files={"audio": ("a.webm", b"", "audio/webm")})
    assert empty.status_code == 400
    big = client.post("/api/converse", files={"audio": ("a.webm", b"x" * 2000, "audio/webm")})
    assert big.status_code == 413


def test_ask_and_greeting(client: TestClient) -> None:
    assert (
        client.post("/api/ask", json={"session_id": "a", "text": "बस"}).json()["intent"] == "stop"
    )
    assert "हैलो यूज़र" in client.get("/api/greeting?session_id=a").json()["reply"]


def test_alerts_feed_and_audio(client: TestClient) -> None:
    feed = client.get("/api/alerts?after=0").json()
    assert feed["latest_seq"] == len(feed["alerts"]) > 0
    first = feed["alerts"][0]
    assert client.get(f"/api/alerts?after={feed['latest_seq']}").json()["alerts"] == []
    audio = client.get(f"/api/alerts/{first['id']}/audio")
    assert audio.status_code == 200 and audio.headers["content-type"] == "audio/wav"
    assert client.get("/api/alerts/nope/audio").status_code == 404


def test_status_endpoint(client: TestClient) -> None:
    fields = client.get("/api/status").json()["fields"]
    assert {f["field_id"] for f in fields} == {"FIELD-A1", "FIELD-B7", "FIELD-C3"}


def test_api_token_is_enforced(assistant: VoiceAssistant) -> None:
    with make_client(assistant, API_TOKEN="s3cret") as c:
        assert c.get("/").status_code == 200  # the page itself holds no data
        assert c.get("/api/health").status_code == 401
        assert c.get("/api/health", headers={"X-API-Token": "wrong"}).status_code == 401
        assert c.get("/api/health", headers={"X-API-Token": "s3cret"}).status_code == 200
        assert c.get("/api/health?token=s3cret").status_code == 200
