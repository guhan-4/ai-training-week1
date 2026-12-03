import asyncio
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from types import SimpleNamespace

from fastapi.testclient import TestClient
from fastapi import HTTPException
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.main import (
    Base,
    GeminiChat,
    LLMChunk,
    LLMError,
    consume_rate_limit,
    create_app,
)


class FakeLLM:
    def __init__(self) -> None:
        self.calls: list[list[dict[str, str]]] = []

    async def generate(self, messages: list[dict[str, str]]) -> tuple[str, int, int]:
        self.calls.append(messages)
        return "Test reply", 3, 2

    async def stream(self, messages: list[dict[str, str]]):
        self.calls.append(messages)
        yield LLMChunk("Generated ")
        yield LLMChunk("reply", 3, 2)


def test_sessions_chat_history_window_and_delete() -> None:
    llm = FakeLLM()
    app = create_app(
        database_url="sqlite://",
        api_key="test-key",
        llm_client=llm,
        history_window=2,
    )
    headers = {"X-API-Key": "test-key"}

    with TestClient(app) as client:
        assert "Gemini Chat" in client.get("/").text

        session_response = client.post("/sessions", headers=headers)
        assert session_response.status_code == 201
        session_id = session_response.json()["id"]

        for content in ("First", "Second", "Third"):
            response = client.post(
                f"/sessions/{session_id}/messages",
                headers=headers,
                json={"content": content},
            )
            assert response.status_code == 201
            assert response.json()["content"] == "Test reply"

        last_call = llm.calls[-1]
        assert last_call[0]["role"] == "system"
        assert last_call[-2:] == [
            {"role": "assistant", "content": "Test reply"},
            {"role": "user", "content": "Third"},
        ]

        history = client.get(
            f"/sessions/{session_id}/messages", headers=headers
        ).json()["messages"]
        assert [message["role"] for message in history] == [
            "user",
            "assistant",
            "user",
            "assistant",
            "user",
            "assistant",
        ]
        assert history[0]["tokens"] == 3
        assert history[1]["tokens"] == 2

        delete_response = client.delete(f"/sessions/{session_id}", headers=headers)
        assert delete_response.status_code == 200
        assert client.get(
            f"/sessions/{session_id}/messages", headers=headers
        ).status_code == 404


def test_all_session_routes_require_api_key() -> None:
    app = create_app(database_url="sqlite://", api_key="test-key", llm_client=FakeLLM())

    with TestClient(app) as client:
        created = client.post("/sessions", headers={"X-API-Key": "test-key"})
        session_id = created.json()["id"]

        assert client.post("/sessions").status_code == 401
        assert client.get("/sessions").status_code == 401
        assert client.get(f"/sessions/{session_id}/messages").status_code == 401
        assert client.delete(f"/sessions/{session_id}").status_code == 401
        assert client.post(
            f"/sessions/{session_id}/messages", json={"content": "Hello"}
        ).status_code == 401
        assert client.post(
            f"/sessions/{session_id}/chat", json={"content": "Hello"}
        ).status_code == 401
        assert client.get(
            "/sessions", headers={"X-API-Key": "wrong-key"}
        ).status_code == 401


def test_routes_fail_closed_when_api_key_is_unconfigured() -> None:
    app = create_app(database_url="sqlite://", api_key="", llm_client=FakeLLM())

    with TestClient(app) as client:
        response = client.get("/sessions")

    assert response.status_code == 503
    assert response.json() == {"detail": "API key is not configured"}


def test_message_content_has_a_maximum_size() -> None:
    app = create_app(database_url="sqlite://", api_key="test-key", llm_client=FakeLLM())

    with TestClient(app) as client:
        session_id = client.post(
            "/sessions", headers={"X-API-Key": "test-key"}
        ).json()["id"]
        response = client.post(
            f"/sessions/{session_id}/chat",
            headers={"X-API-Key": "test-key"},
            json={"content": "x" * 32_001},
        )

    assert response.status_code == 422


def test_gemini_client_uses_model_history_and_token_counts(monkeypatch) -> None:
    from google import genai

    class FakeModels:
        async def generate_content(self, **kwargs):
            self.kwargs = kwargs
            return SimpleNamespace(
                text="Gemini reply",
                usage_metadata=SimpleNamespace(
                    prompt_token_count=4, candidates_token_count=2
                ),
            )

    class FakeAio:
        def __init__(self) -> None:
            self.models = FakeModels()
            self.closed = False

        async def aclose(self) -> None:
            self.closed = True

    fake_client = SimpleNamespace(aio=FakeAio())

    def fake_client_factory(api_key: str):
        assert api_key == "test-gemini-key"
        return fake_client

    monkeypatch.setattr(genai, "Client", fake_client_factory)
    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-key")
    monkeypatch.setenv("GEMINI_MODEL", "test-model")

    result = asyncio.run(
        GeminiChat().generate(
            [
                {"role": "system", "content": "Be concise"},
                {"role": "user", "content": "Hello"},
                {"role": "assistant", "content": "Hi"},
            ]
        )
    )

    request = fake_client.aio.models.kwargs
    assert request["model"] == "test-model"
    assert request["config"].system_instruction == "Be concise"
    assert [item.role for item in request["contents"]] == ["user", "model"]
    assert result == ("Gemini reply", 4, 2)
    assert fake_client.aio.closed


def test_gemini_client_streams_chunks_and_final_usage(monkeypatch) -> None:
    from google import genai

    class FakeModels:
        async def generate_content_stream(self, **kwargs):
            assert kwargs["model"] == "test-model"

            async def chunks():
                yield SimpleNamespace(text="One ", usage_metadata=None)
                yield SimpleNamespace(
                    text="two",
                    usage_metadata=SimpleNamespace(
                        prompt_token_count=4, candidates_token_count=2
                    ),
                )

            return chunks()

    class FakeAio:
        def __init__(self) -> None:
            self.models = FakeModels()
            self.closed = False

        async def aclose(self) -> None:
            self.closed = True

    fake_client = SimpleNamespace(aio=FakeAio())
    def fake_client_factory(api_key: str):
        assert api_key == "test-gemini-key"
        return fake_client

    monkeypatch.setattr(genai, "Client", fake_client_factory)
    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-key")
    monkeypatch.setenv("GEMINI_MODEL", "test-model")
    chunks = asyncio.run(
        collect_stream(
            GeminiChat(),
            [{"role": "system", "content": "Be concise"}],
        )
    )

    assert chunks == [
        LLMChunk("One "),
        LLMChunk("two", input_tokens=4, output_tokens=2),
    ]
    assert fake_client.aio.closed


async def collect_stream(llm: GeminiChat, messages: list[dict[str, str]]) -> list[LLMChunk]:
    return [chunk async for chunk in llm.stream(messages)]


def test_stream_saves_final_reply_usage_and_keeps_sessions_isolated() -> None:
    llm = FakeLLM()
    app = create_app(
        database_url="sqlite://",
        api_key="test-key",
        llm_client=llm,
        input_cost_per_million=1,
        output_cost_per_million=2,
    )
    headers = {"X-API-Key": "test-key"}

    with TestClient(app) as client:
        first_id = client.post("/sessions", headers=headers).json()["id"]
        second_id = client.post("/sessions", headers=headers).json()["id"]

        streamed = client.post(
            f"/sessions/{first_id}/chat",
            headers=headers,
            json={"content": "Only for the first session"},
        )
        assert streamed.status_code == 200
        assert streamed.headers["content-type"].startswith("text/event-stream")
        assert 'data: "Generated "' in streamed.text
        assert 'data: "reply"' in streamed.text

        first_history = client.get(
            f"/sessions/{first_id}/messages", headers=headers
        ).json()
        second_history = client.get(
            f"/sessions/{second_id}/messages", headers=headers
        ).json()
        assert [message["role"] for message in first_history["messages"]] == [
            "user",
            "assistant",
        ]
        assert first_history["messages"][1]["content"] == "Generated reply"
        assert first_history["usage"]["total_tokens"] == 5
        assert first_history["usage"]["total_cost_usd"] == 0.000007
        assert second_history["messages"] == []
        assert second_history["usage"]["total_tokens"] == 0

        client.post(
            f"/sessions/{second_id}/chat",
            headers=headers,
            json={"content": "Only for the second session"},
        )
        assert llm.calls[-1][-1] == {
            "role": "user",
            "content": "Only for the second session",
        }

        client.post(
            f"/sessions/{first_id}/chat",
            headers=headers,
            json={"content": "Another first-session message"},
        )
        updated_usage = client.get(
            f"/sessions/{first_id}/messages", headers=headers
        ).json()["usage"]
        assert updated_usage["total_tokens"] == 10
        assert updated_usage["total_cost_usd"] == 0.000014


def test_twenty_first_message_is_rate_limited_across_sessions() -> None:
    app = create_app(
        database_url="sqlite://",
        api_key="test-key",
        llm_client=FakeLLM(),
        rate_limit=20,
    )
    headers = {"X-API-Key": "test-key"}

    with TestClient(app) as client:
        first_id = client.post("/sessions", headers=headers).json()["id"]
        second_id = client.post("/sessions", headers=headers).json()["id"]

        for message_number in range(20):
            response = client.post(
                f"/sessions/{first_id}/chat",
                headers=headers,
                json={"content": f"Message {message_number}"},
            )
            assert response.status_code == 200

        response = client.post(
            f"/sessions/{second_id}/chat",
            headers=headers,
            json={"content": "Message 21"},
        )
        assert response.status_code == 429
        assert response.json() == {"detail": "Rate limit exceeded"}
        assert int(response.headers["Retry-After"]) > 0
        assert client.get(
            f"/sessions/{second_id}/messages", headers=headers
        ).json()["messages"] == []


def test_concurrent_rate_limit_requests_do_not_both_consume_last_slot(tmp_path) -> None:
    engine = create_engine(
        f"sqlite:///{tmp_path / 'rate-limit.sqlite'}",
        connect_args={"timeout": 10},
    )
    Base.metadata.create_all(engine)
    session_factory = sessionmaker(bind=engine)
    barrier = Barrier(2)

    def consume() -> str | int:
        db = session_factory()
        try:
            barrier.wait(timeout=5)
            consume_rate_limit(db, "test-key", max_messages=1, window_seconds=3600)
            return "accepted"
        except HTTPException as exc:
            return exc.status_code
        finally:
            db.close()

    try:
        with ThreadPoolExecutor(max_workers=2) as executor:
            results = list(executor.map(lambda _: consume(), range(2)))
        assert results.count("accepted") == 1
        assert results.count(429) == 1
    finally:
        engine.dispose()


def test_session_list_and_cors_preflight() -> None:
    app = create_app(
        database_url="sqlite://",
        api_key="test-key",
        llm_client=FakeLLM(),
        cors_origins=["http://localhost:5500"],
    )
    headers = {"X-API-Key": "test-key"}

    with TestClient(app) as client:
        created = client.post("/sessions", headers=headers).json()
        response = client.get("/sessions", headers=headers)
        assert response.status_code == 200
        assert [session["id"] for session in response.json()["sessions"]] == [
            created["id"]
        ]

        preflight = client.options(
            "/sessions",
            headers={
                "Origin": "http://localhost:5500",
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "content-type,x-api-key",
            },
        )
        assert preflight.status_code == 200
        assert preflight.headers["access-control-allow-origin"] == "http://localhost:5500"
        assert "x-api-key" in preflight.headers["access-control-allow-headers"].lower()


def test_rate_limit_is_shared_with_non_streaming_route() -> None:
    app = create_app(
        database_url="sqlite://",
        api_key="test-key",
        llm_client=FakeLLM(),
        rate_limit=1,
    )
    headers = {"X-API-Key": "test-key"}

    with TestClient(app) as client:
        session_id = client.post("/sessions", headers=headers).json()["id"]
        response = client.post(
            f"/sessions/{session_id}/messages",
            headers=headers,
            json={"content": "First"},
        )
        assert response.status_code == 201

        response = client.post(
            f"/sessions/{session_id}/chat",
            headers=headers,
            json={"content": "Second"},
        )
        assert response.status_code == 429
        assert response.json() == {"detail": "Rate limit exceeded"}


def test_stream_returns_friendly_llm_error() -> None:
    class BrokenLLM(FakeLLM):
        async def stream(self, messages: list[dict[str, str]]):
            if messages:
                raise LLMError(
                    "Sorry, I couldn't generate a reply. Please try again."
                )
            yield LLMChunk("")

    app = create_app(
        database_url="sqlite://",
        api_key="test-key",
        llm_client=BrokenLLM(),
    )

    with TestClient(app) as client:
        session_id = client.post(
            "/sessions", headers={"X-API-Key": "test-key"}
        ).json()["id"]
        response = client.post(
            f"/sessions/{session_id}/chat",
            headers={"X-API-Key": "test-key"},
            json={"content": "Fail safely"},
        )
        assert response.status_code == 200
        assert "event: error" in response.text
        assert "Please try again." in response.text
        history = client.get(
            f"/sessions/{session_id}/messages",
            headers={"X-API-Key": "test-key"},
        ).json()["messages"]
        assert [message["role"] for message in history] == ["user"]
