from __future__ import annotations

from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from wechat_agent.api import app
from wechat_agent.config import Settings


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch, tmp_path) -> TestClient:
    allowed = tmp_path / "allowed"
    allowed.mkdir()
    monkeypatch.setenv("KIMI_API_KEY", "test-key")
    monkeypatch.setenv("ALLOWED_FILE_DIRS", str(allowed))
    from wechat_agent.config import get_settings

    get_settings.cache_clear()
    return TestClient(app)


class TestAPI:
    def test_health(self, client: TestClient) -> None:
        resp = client.get("/health")
        assert resp.status_code == 200
        assert resp.json()["status"] == "ok"

    def test_index_page(self, client: TestClient) -> None:
        resp = client.get("/")
        assert resp.status_code == 200
        assert "WeChat Desktop Agent" in resp.text

    def test_create_run_requires_message(self, client: TestClient) -> None:
        resp = client.post("/api/agent/runs", json={"message": "  "})
        assert resp.status_code == 400

    def test_create_run_success(self, client: TestClient) -> None:
        with patch("wechat_agent.api._execute_run"):
            resp = client.post(
                "/api/agent/runs",
                json={"message": "给李四发消息：测试", "contact": "李四"},
            )
        assert resp.status_code == 200
        body = resp.json()
        assert "run_id" in body
        assert body["status"] == "running"

    def test_get_run_not_found(self, client: TestClient) -> None:
        resp = client.get("/api/agent/runs/does-not-exist")
        assert resp.status_code == 404

    def test_stream_events_not_found(self, client: TestClient) -> None:
        resp = client.get("/api/agent/runs/does-not-exist/events")
        assert resp.status_code == 404

    def test_stream_events_returns_sse(self, client: TestClient) -> None:
        with patch("wechat_agent.api._execute_run"):
            create = client.post("/api/agent/runs", json={"message": "打开微信"})
            run_id = create.json()["run_id"]

            from wechat_agent.events import run_store

            record = run_store.get(run_id)
            assert record is not None
            record.emitter.status("completed", "done")
            run_store.finish(run_id, status="completed", result="ok")

            resp = client.get(f"/api/agent/runs/{run_id}/events")
            assert resp.status_code == 200
            assert "data:" in resp.text
            assert "status" in resp.text
