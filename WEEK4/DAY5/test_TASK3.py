"""Offline Task 3 API tests. These tests mock Gemini and never use an API key."""
import json
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

import TASK3 as analyzer


GOOD_RESULT = {
    "candidate_name": "Jordan Lee",
    "score": 80,
    "matched_skills": ["Python", "SQL"],
    "missing_skills": ["REST APIs"],
    "reasoning": "Python and SQL are listed; REST APIs are not explicit.",
}


class FakeModels:
    def __init__(self, answers=None):
        self.answers = list(answers or [json.dumps(GOOD_RESULT)])
        self.generate_calls = 0

    async def count_tokens(self, **kwargs):
        return SimpleNamespace(total_tokens=20)

    async def generate_content(self, **kwargs):
        self.generate_calls += 1
        answer = self.answers.pop(0) if self.answers else json.dumps(GOOD_RESULT)
        return SimpleNamespace(
            text=answer,
            usage_metadata=SimpleNamespace(
                prompt_token_count=100,
                candidates_token_count=30,
                total_token_count=130,
            ),
        )


@pytest.fixture
def fake_models(monkeypatch):
    models = FakeModels()
    fake_client = SimpleNamespace(aio=SimpleNamespace(models=models))
    monkeypatch.setattr(analyzer, "get_client", lambda: fake_client)

    async def no_wait(_seconds):
        return None

    monkeypatch.setattr(analyzer.asyncio, "sleep", no_wait)
    return models


@pytest.fixture
def client():
    with TestClient(analyzer.app) as test_client:
        yield test_client


def test_success_returns_structured_result_and_request_id(client, fake_models):
    response = client.post(
        "/analyze",
        data={
            "job_description": "Python developer; required Python, REST APIs, SQL.",
            "resume_text": "Jordan Lee; Python and SQL developer.",
        },
    )

    assert response.status_code == 200
    assert response.json()["candidate_name"] == "Jordan Lee"
    assert response.json()["matched_skills"] == ["Python", "SQL"]
    assert response.headers.get("x-request-id")
    assert fake_models.generate_calls == 1


def test_invalid_json_is_retried_then_succeeds(client, fake_models, monkeypatch):
    fake_models.answers = ["not valid JSON", json.dumps(GOOD_RESULT)]

    response = client.post(
        "/analyze",
        data={
            "job_description": "Python developer; required Python, SQL.",
            "resume_text": "Jordan Lee; Python and SQL developer.",
        },
    )

    assert response.status_code == 200
    assert response.json()["candidate_name"] == "Jordan Lee"
    assert fake_models.generate_calls == 2


def test_empty_text_file_returns_422(client):
    response = client.post(
        "/analyze",
        data={"job_description": "Python developer."},
        files={"resume_file": ("empty.txt", b"", "text/plain")},
    )

    assert response.status_code == 422
    assert "no readable text" in response.json()["detail"].lower()


def test_wrong_file_type_returns_415(client):
    response = client.post(
        "/analyze",
        data={"job_description": "Python developer."},
        files={"resume_file": ("resume.docx", b"dummy", "application/octet-stream")},
    )

    assert response.status_code == 415
    assert ".pdf or .txt" in response.json()["detail"]
