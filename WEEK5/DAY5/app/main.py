import hashlib
import json
import math
import os
import secrets
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, AsyncGenerator, AsyncIterator, Generator, Protocol
from uuid import uuid4

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from sqlalchemy import (
    DateTime,
    Float,
    ForeignKey,
    func,
    Index,
    Integer,
    String,
    create_engine,
    inspect,
    text,
    update,
)
from sqlalchemy.dialects.postgresql import insert as postgresql_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.orm import (
    DeclarativeBase,
    Mapped,
    Session,
    mapped_column,
    relationship,
    sessionmaker,
)
from sqlalchemy.pool import StaticPool
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential


load_dotenv(Path(__file__).resolve().parents[2] / "DAY3" / ".env")
load_dotenv(Path(__file__).resolve().parents[1] / ".env")


class Base(DeclarativeBase):
    pass


class ChatSession(Base):
    __tablename__ = "sessions"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid4()))
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(timezone.utc), nullable=False
    )
    total_tokens: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    total_cost_usd: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    messages: Mapped[list["Message"]] = relationship(
        back_populates="session", cascade="all, delete-orphan"
    )


class Message(Base):
    __tablename__ = "messages"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    session_id: Mapped[str] = mapped_column(
        ForeignKey("sessions.id", ondelete="CASCADE"), nullable=False
    )
    role: Mapped[str] = mapped_column(String(20), nullable=False)
    content: Mapped[str] = mapped_column(String, nullable=False)
    tokens: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(timezone.utc), nullable=False
    )
    session: Mapped[ChatSession] = relationship(back_populates="messages")


class ApiKeyRateLock(Base):
    __tablename__ = "api_key_rate_locks"

    key_hash: Mapped[str] = mapped_column(String(64), primary_key=True)


class RateLimitEvent(Base):
    __tablename__ = "rate_limit_events"
    __table_args__ = (Index("ix_rate_limit_key_created", "key_hash", "created_at"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    key_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(timezone.utc), nullable=False
    )


class MessageRequest(BaseModel):
    content: str = Field(min_length=1, max_length=32_000)


@dataclass(frozen=True)
class LLMChunk:
    text: str
    input_tokens: int = 0
    output_tokens: int = 0


class ChatLLM(Protocol):
    async def generate(self, messages: list[dict[str, str]]) -> tuple[str, int, int]: ...

    def stream(self, messages: list[dict[str, str]]) -> AsyncIterator[LLMChunk]: ...


class LLMError(Exception):
    pass


def retryable_gemini_error(error: BaseException) -> bool:
    from google.genai.errors import APIError

    if not isinstance(error, APIError):
        return False
    code = error.code
    return code == 429 or (isinstance(code, int) and 500 <= code <= 599)


@retry(
    wait=wait_exponential(min=1, max=8),
    stop=stop_after_attempt(3),
    retry=retry_if_exception(retryable_gemini_error),
    reraise=True,
)
async def generate_gemini_content(
    client: Any, model: str, contents: list[Any], config: Any
) -> Any:
    return await client.aio.models.generate_content(
        model=model, contents=contents, config=config
    )


@retry(
    wait=wait_exponential(min=1, max=8),
    stop=stop_after_attempt(3),
    retry=retry_if_exception(retryable_gemini_error),
    reraise=True,
)
async def start_gemini_stream(
    client: Any, model: str, contents: list[Any], config: Any
) -> tuple[AsyncIterator[Any], Any | None]:
    stream = await client.aio.models.generate_content_stream(
        model=model, contents=contents, config=config
    )
    iterator = stream.__aiter__()
    try:
        first_chunk = await iterator.__anext__()
    except StopAsyncIteration:
        first_chunk = None
    return iterator, first_chunk


class GeminiChat:
    @staticmethod
    def _request_parts(messages: list[dict[str, str]]) -> tuple[list[Any], Any]:
        from google.genai import types

        system_instruction = next(
            (message["content"] for message in messages if message["role"] == "system"),
            "",
        )
        contents = [
            types.Content(
                role="user" if message["role"] == "user" else "model",
                parts=[types.Part(text=message["content"])],
            )
            for message in messages
            if message["role"] != "system"
        ]
        return contents, types.GenerateContentConfig(system_instruction=system_instruction)

    @staticmethod
    def _new_client() -> Any:
        from google import genai

        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise LLMError("Gemini is not configured. Check WEEK5/DAY3/.env.")
        return genai.Client(api_key=api_key)

    async def generate(self, messages: list[dict[str, str]]) -> tuple[str, int, int]:
        from google.genai import errors

        client = self._new_client()
        contents, config = self._request_parts(messages)
        try:
            response = await generate_gemini_content(
                client,
                model=os.getenv("GEMINI_MODEL", "gemini-2.0-flash"),
                contents=contents,
                config=config,
            )
        except errors.APIError as exc:
            raise LLMError(
                "Sorry, I couldn't generate a reply. Please try again."
            ) from exc
        finally:
            await client.aio.aclose()

        if not response.text:
            raise LLMError("Sorry, Gemini returned an empty reply. Please try again.")
        usage = response.usage_metadata
        input_tokens = usage.prompt_token_count if usage else 0
        output_tokens = usage.candidates_token_count if usage else 0
        return response.text, input_tokens or 0, output_tokens or 0

    async def stream(self, messages: list[dict[str, str]]) -> AsyncIterator[LLMChunk]:
        from google.genai import errors

        client = self._new_client()
        contents, config = self._request_parts(messages)
        has_text = False
        try:
            iterator, first_chunk = await start_gemini_stream(
                client,
                model=os.getenv("GEMINI_MODEL", "gemini-2.0-flash"),
                contents=contents,
                config=config,
            )
            # Retry only before exposing output, so retries cannot duplicate text.
            if first_chunk is not None:
                usage = first_chunk.usage_metadata
                if first_chunk.text:
                    has_text = True
                yield LLMChunk(
                    first_chunk.text or "",
                    (usage.prompt_token_count or 0) if usage else 0,
                    (usage.candidates_token_count or 0) if usage else 0,
                )
            async for response in iterator:
                usage = response.usage_metadata
                if response.text:
                    has_text = True
                yield LLMChunk(
                    response.text or "",
                    (usage.prompt_token_count or 0) if usage else 0,
                    (usage.candidates_token_count or 0) if usage else 0,
                )
        except errors.APIError as exc:
            raise LLMError(
                "Sorry, I couldn't generate a reply. Please try again."
            ) from exc
        finally:
            await client.aio.aclose()
        if not has_text:
            raise LLMError("Sorry, Gemini returned an empty reply. Please try again.")


def get_db(request: Request) -> Generator[Session, None, None]:
    db = request.app.state.session_factory()
    try:
        yield db
    finally:
        db.close()


def initialize_database(engine: Any) -> None:
    with engine.begin() as connection:
        Base.metadata.create_all(connection)
        session_columns = {
            column["name"] for column in inspect(connection).get_columns("sessions")
        }
        if "total_tokens" not in session_columns:
            connection.execute(
                text(
                    "ALTER TABLE sessions "
                    "ADD COLUMN total_tokens INTEGER NOT NULL DEFAULT 0"
                )
            )
        if "total_cost_usd" not in session_columns:
            connection.execute(
                text(
                    "ALTER TABLE sessions "
                    "ADD COLUMN total_cost_usd FLOAT NOT NULL DEFAULT 0"
                )
            )


def consume_rate_limit(
    db: Session, api_key: str, max_messages: int, window_seconds: int
) -> None:
    now = datetime.now(timezone.utc)
    cutoff = now - timedelta(seconds=window_seconds)
    key_hash = hashlib.sha256(api_key.encode("utf-8")).hexdigest()
    dialect = db.get_bind().dialect.name
    lock_values = {"key_hash": key_hash}

    if dialect == "postgresql":
        statement = postgresql_insert(ApiKeyRateLock).values(**lock_values)
        db.execute(statement.on_conflict_do_nothing(index_elements=["key_hash"]))
    elif dialect == "sqlite":
        statement = sqlite_insert(ApiKeyRateLock).values(**lock_values)
        db.execute(statement.on_conflict_do_nothing(index_elements=["key_hash"]))
    else:
        raise RuntimeError("Rate limiting requires PostgreSQL or SQLite")

    db.query(ApiKeyRateLock).filter(
        ApiKeyRateLock.key_hash == key_hash
    ).with_for_update().one()
    db.query(RateLimitEvent).filter(
        RateLimitEvent.key_hash == key_hash,
        RateLimitEvent.created_at <= cutoff,
    ).delete(synchronize_session=False)
    recent_events = db.query(RateLimitEvent).filter(
        RateLimitEvent.key_hash == key_hash,
        RateLimitEvent.created_at > cutoff,
    )
    if recent_events.count() >= max_messages:
        oldest_event = recent_events.order_by(RateLimitEvent.created_at).first()
        retry_after = 1
        if oldest_event is not None:
            expires_at = oldest_event.created_at
            if expires_at.tzinfo is None:
                expires_at = expires_at.replace(tzinfo=timezone.utc)
            retry_after = max(
                1,
                math.ceil(
                    (expires_at + timedelta(seconds=window_seconds) - now).total_seconds()
                ),
            )
        raise HTTPException(
            status_code=429,
            detail="Rate limit exceeded",
            headers={"Retry-After": str(retry_after)},
        )

    db.add(RateLimitEvent(key_hash=key_hash, created_at=now))
    db.commit()


def calculate_cost(input_tokens: int, output_tokens: int, request: Request) -> float:
    return (
        input_tokens * request.app.state.input_cost_per_million
        + output_tokens * request.app.state.output_cost_per_million
    ) / 1_000_000


def store_assistant_reply(
    db: Session,
    session_id: str,
    user_message_id: int,
    reply: str,
    input_tokens: int,
    output_tokens: int,
    cost: float,
) -> Message:
    session = db.get(ChatSession, session_id)
    user_message = db.get(Message, user_message_id)
    if session is None or user_message is None:
        raise RuntimeError("Chat session disappeared before saving the reply")

    result = db.execute(
        update(ChatSession)
        .where(ChatSession.id == session_id)
        .values(
            total_tokens=ChatSession.total_tokens + input_tokens + output_tokens,
            total_cost_usd=func.round(ChatSession.total_cost_usd + cost, 12),
        )
    )
    if result.rowcount != 1:
        raise RuntimeError("Chat session disappeared before saving usage")

    user_message.tokens = input_tokens
    assistant_message = Message(
        session_id=session_id,
        role="assistant",
        content=reply,
        tokens=output_tokens,
    )
    db.add(assistant_message)
    db.commit()
    return assistant_message


def require_api_key(
    request: Request,
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
) -> str:
    expected_key = request.app.state.api_key
    if not expected_key:
        raise HTTPException(status_code=503, detail="API key is not configured")
    if x_api_key is None or not secrets.compare_digest(x_api_key, expected_key):
        raise HTTPException(status_code=401, detail="Invalid or missing API key")
    return x_api_key


def serialize_message(message: Message) -> dict[str, object]:
    return {
        "id": message.id,
        "session_id": message.session_id,
        "role": message.role,
        "content": message.content,
        "tokens": message.tokens,
        "created_at": message.created_at.isoformat(),
    }


def sse_event(data: object, event: str | None = None) -> str:
    event_line = f"event: {event}\n" if event else ""
    return f"{event_line}data: {json.dumps(data, ensure_ascii=False)}\n\n"


def create_app(
    database_url: str | None = None,
    api_key: str | None = None,
    llm_client: ChatLLM | None = None,
    history_window: int | None = None,
    rate_limit: int | None = None,
    rate_window_seconds: int | None = None,
    input_cost_per_million: float | None = None,
    output_cost_per_million: float | None = None,
    cors_origins: list[str] | None = None,
) -> FastAPI:
    url = database_url or os.getenv(
        "DATABASE_URL",
        "postgresql+psycopg://postgres:postgres@localhost:5432/chat_app",
    )
    window = (
        history_window
        if history_window is not None
        else int(os.getenv("HISTORY_WINDOW", "20"))
    )
    if window < 1:
        raise ValueError("history_window must be at least 1")
    max_messages = (
        rate_limit
        if rate_limit is not None
        else int(os.getenv("RATE_LIMIT_MAX_MESSAGES", "20"))
    )
    rate_window = (
        rate_window_seconds
        if rate_window_seconds is not None
        else int(os.getenv("RATE_LIMIT_WINDOW_SECONDS", "3600"))
    )
    input_price = (
        input_cost_per_million
        if input_cost_per_million is not None
        else float(os.getenv("GEMINI_INPUT_USD_PER_MILLION", "0.1"))
    )
    output_price = (
        output_cost_per_million
        if output_cost_per_million is not None
        else float(os.getenv("GEMINI_OUTPUT_USD_PER_MILLION", "0.4"))
    )
    if max_messages < 1 or rate_window < 1:
        raise ValueError("Rate limit and window must be positive")
    if input_price < 0 or output_price < 0:
        raise ValueError("Token prices cannot be negative")

    engine_options: dict[str, object] = {}
    if url.startswith("sqlite"):
        engine_options["connect_args"] = {"check_same_thread": False}
        engine_options["poolclass"] = StaticPool
    engine = create_engine(url, **engine_options)
    session_factory = sessionmaker(bind=engine, autoflush=False)

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncGenerator[None, None]:
        initialize_database(engine)
        yield
        engine.dispose()

    app = FastAPI(
        title="Simple Chat API",
        dependencies=[Depends(require_api_key)],
        lifespan=lifespan,
    )
    app.state.api_key = api_key if api_key is not None else os.getenv("API_KEY")
    app.state.session_factory = session_factory
    app.state.llm_client = llm_client if llm_client is not None else GeminiChat()
    app.state.rate_limit = max_messages
    app.state.rate_window_seconds = rate_window
    app.state.input_cost_per_million = input_price
    app.state.output_cost_per_million = output_price

    allowed_origins = (
        cors_origins
        if cors_origins is not None
        else [
            origin.strip()
            for origin in os.getenv(
                "CORS_ORIGINS",
                "http://localhost:8000,http://127.0.0.1:8000,"
                "http://localhost:5500,http://127.0.0.1:5500",
            ).split(",")
            if origin.strip()
        ]
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=allowed_origins,
        allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
        allow_headers=["Content-Type", "X-API-Key"],
        expose_headers=["Retry-After"],
        allow_credentials=False,
    )

    @app.post("/sessions", status_code=201)
    def create_session(db: Session = Depends(get_db)) -> dict[str, str]:
        session = ChatSession()
        db.add(session)
        db.commit()
        return {"id": session.id}

    @app.get("/sessions")
    def list_sessions(db: Session = Depends(get_db)) -> dict[str, object]:
        sessions = db.query(ChatSession).order_by(
            ChatSession.created_at.desc(), ChatSession.id
        ).all()
        return {
            "sessions": [
                {
                    "id": session.id,
                    "created_at": session.created_at.isoformat(),
                    "total_tokens": session.total_tokens,
                    "total_cost_usd": session.total_cost_usd,
                }
                for session in sessions
            ]
        }

    @app.get("/sessions/{session_id}/messages")
    def get_messages(
        session_id: str, db: Session = Depends(get_db)
    ) -> dict[str, object]:
        session = db.get(ChatSession, session_id)
        if session is None:
            raise HTTPException(status_code=404, detail="Session not found")
        messages = (
            db.query(Message)
            .filter(Message.session_id == session_id)
            .order_by(Message.id)
            .all()
        )
        return {
            "session_id": session_id,
            "messages": [serialize_message(m) for m in messages],
            "usage": {
                "total_tokens": session.total_tokens,
                "total_cost_usd": session.total_cost_usd,
            },
        }

    @app.delete("/sessions/{session_id}")
    def delete_session(session_id: str, db: Session = Depends(get_db)) -> dict[str, str]:
        session = db.get(ChatSession, session_id)
        if session is None:
            raise HTTPException(status_code=404, detail="Session not found")
        db.delete(session)
        db.commit()
        return {"detail": "Session deleted"}

    @app.post("/sessions/{session_id}/messages", status_code=201)
    async def send_message(
        session_id: str,
        request_body: MessageRequest,
        request: Request,
        api_key: str = Depends(require_api_key),
        db: Session = Depends(get_db),
    ) -> dict[str, object]:
        if db.get(ChatSession, session_id) is None:
            raise HTTPException(status_code=404, detail="Session not found")
        consume_rate_limit(
            db,
            api_key,
            request.app.state.rate_limit,
            request.app.state.rate_window_seconds,
        )

        user_message = Message(
            session_id=session_id, role="user", content=request_body.content
        )
        db.add(user_message)
        db.commit()

        full_history = (
            db.query(Message)
            .filter(Message.session_id == session_id)
            .order_by(Message.id)
            .all()
        )
        recent_history = full_history[-window:]
        llm_messages = [
            {"role": "system", "content": "You are a helpful assistant."},
            *[
                {"role": message.role, "content": message.content}
                for message in recent_history
            ],
        ]
        db.close()
        try:
            reply, input_tokens, output_tokens = (
                await request.app.state.llm_client.generate(llm_messages)
            )
        except LLMError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

        save_db = request.app.state.session_factory()
        try:
            cost = calculate_cost(input_tokens, output_tokens, request)
            assistant_message = store_assistant_reply(
                save_db,
                session_id,
                user_message.id,
                reply,
                input_tokens,
                output_tokens,
                cost,
            )
            return serialize_message(assistant_message)
        finally:
            save_db.close()

    @app.post("/sessions/{session_id}/chat")
    async def stream_chat(
        session_id: str,
        request_body: MessageRequest,
        request: Request,
        api_key: str = Depends(require_api_key),
        db: Session = Depends(get_db),
    ) -> StreamingResponse:
        if db.get(ChatSession, session_id) is None:
            raise HTTPException(status_code=404, detail="Session not found")
        consume_rate_limit(
            db,
            api_key,
            request.app.state.rate_limit,
            request.app.state.rate_window_seconds,
        )

        user_message = Message(
            session_id=session_id, role="user", content=request_body.content
        )
        db.add(user_message)
        db.commit()
        user_message_id = user_message.id

        full_history = (
            db.query(Message)
            .filter(Message.session_id == session_id)
            .order_by(Message.id)
            .all()
        )
        recent_history = full_history[-window:]
        llm_messages = [
            {"role": "system", "content": "You are a helpful assistant."},
            *[
                {"role": message.role, "content": message.content}
                for message in recent_history
            ],
        ]
        db.close()

        async def response_events() -> AsyncIterator[str]:
            answer_parts: list[str] = []
            input_tokens = 0
            output_tokens = 0
            try:
                async for chunk in request.app.state.llm_client.stream(llm_messages):
                    if chunk.text:
                        answer_parts.append(chunk.text)
                        yield sse_event(chunk.text)
                    input_tokens = chunk.input_tokens or input_tokens
                    output_tokens = chunk.output_tokens or output_tokens
            except LLMError as exc:
                yield sse_event(str(exc), event="error")
                yield sse_event("[DONE]")
                return

            reply = "".join(answer_parts)
            stream_db = request.app.state.session_factory()
            try:
                cost = calculate_cost(input_tokens, output_tokens, request)
                store_assistant_reply(
                    stream_db,
                    session_id,
                    user_message_id,
                    reply,
                    input_tokens,
                    output_tokens,
                    cost,
                )
            finally:
                stream_db.close()

            yield sse_event(
                {
                    "input_tokens": input_tokens,
                    "output_tokens": output_tokens,
                    "total_tokens": input_tokens + output_tokens,
                    "cost_usd": cost,
                },
                event="usage",
            )
            yield sse_event("[DONE]")

        return StreamingResponse(
            response_events(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    frontend = Path(__file__).resolve().parents[1] / "frontend"
    app.mount("/", StaticFiles(directory=frontend, html=True), name="frontend")
    return app


app = create_app()
