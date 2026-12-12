import os
from typing import Annotated
from uuid import UUID

import httpx
import psycopg
from fastapi import Depends, FastAPI, Header, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from . import dialogs, domain, memory, tools
from .auth import TokenUser
from .model_api import Endpoint, ModelAPI, ModelResponseError
from .rag import SEARCH, IndexUnavailable, ask
from .storage import async_session, one, rows


class Question(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    query: str = Field(min_length=1, max_length=SEARCH["query_chars"], pattern=r"^[^\x00]+$")


async def database(request: Request):
    async with async_session(request.app.state.scenario) as db:
        yield db


async def embeddings():
    async with httpx.AsyncClient(timeout=float(os.environ["MODEL_TIMEOUT"])) as client:
        yield ModelAPI(client, Endpoint.from_env("EMBED"))


async def domain_client(request: Request, user_id: TokenUser):
    state = request.app.state
    # A scenario must never fall through to the production domain database.
    transport = None
    if state.scenario is not None and state.domain_url is None:
        transport = httpx.ASGITransport(app=domain.create_app(state.scenario))
    async with httpx.AsyncClient(
        base_url=state.domain_url or os.environ["DOMAIN_URL"], transport=transport,
        headers={"Authorization": request.headers["Authorization"]},
        timeout=tools.LIMITS["http_timeout"], follow_redirects=False, trust_env=False,
    ) as client:
        yield client


Database = Annotated[psycopg.AsyncConnection, Depends(database)]
Embeddings = Annotated[ModelAPI, Depends(embeddings)]
DomainClient = Annotated[httpx.AsyncClient, Depends(domain_client)]
FactVersion = Annotated[int, Header(alias="X-Fact-Version", ge=1)]
RequestKey = Annotated[str, Header(alias="Idempotency-Key", pattern=r"^[!-~]{1,128}$")]


def create_app(scenario: UUID | None = None, *, domain_url: str | None = None) -> FastAPI:
    api = FastAPI(title="NimbusDesk Agent")
    api.state.scenario = scenario
    api.state.domain_url = domain_url

    @api.exception_handler(IndexUnavailable)
    async def index_error(request, exc):
        return JSONResponse({"detail": "Knowledge index unavailable. Run make seed."}, status_code=503)

    @api.exception_handler(psycopg.Error)
    async def storage_error(request, exc):
        return JSONResponse({"detail": "Storage unavailable"}, status_code=503)

    @api.exception_handler(httpx.HTTPError)
    @api.exception_handler(ModelResponseError)
    async def provider_error(request, exc):
        return JSONResponse({"detail": "Model unavailable or incomplete response"}, status_code=502)

    @api.get("/health")
    def health():
        return {"service": "agent", "status": "ok"}

    @api.post("/knowledge/ask")
    async def knowledge(question: Question, user_id: TokenUser, embed: Embeddings):
        chat = ModelAPI(embed.client, Endpoint.from_env("LLM"))
        return await ask(question.query, user_id, embed, chat, scenario)

    @api.post("/dialogs", status_code=201)
    async def create_dialog(user_id: TokenUser, db: Database):
        return await one(db, """
            INSERT INTO dialogs (user_id) VALUES (%s) RETURNING dialog_id, created_at
        """, (user_id,))

    @api.get("/dialogs")
    async def list_dialogs(user_id: TokenUser, db: Database):
        return await rows(db, """
            SELECT dialog_id, created_at FROM dialogs WHERE user_id = %s ORDER BY created_at DESC
        """, (user_id,))

    @api.get("/dialogs/{dialog_id}/messages")
    async def history(dialog_id: UUID, user_id: TokenUser, db: Database):
        return await dialogs.history(db, user_id, dialog_id)

    @api.get("/dialogs/{dialog_id}/requests")
    async def states(dialog_id: UUID, user_id: TokenUser, db: Database):
        await dialogs.owned(db, user_id, dialog_id)
        return await rows(db, """
            SELECT request_id, state, created_at, finished_at, trace_id
            FROM requests WHERE dialog_id = %s ORDER BY created_at
        """, (dialog_id,))

    @api.post("/dialogs/{dialog_id}/messages")
    async def message(dialog_id: UUID, question: Question, user_id: TokenUser, key: RequestKey,
                      db: Database, embed: Embeddings, client: DomainClient):
        chat = ModelAPI(embed.client, Endpoint.from_env("LLM"))
        return await dialogs.send(db, scenario, user_id, dialog_id, key, question.query, embed, chat, client)

    @api.get("/dialogs/{dialog_id}/proposal")
    async def pending(dialog_id: UUID, user_id: TokenUser, db: Database):
        await dialogs.owned(db, user_id, dialog_id)
        return await dialogs.pending(db, dialog_id)

    @api.post("/dialogs/{dialog_id}/confirm")
    async def confirm(dialog_id: UUID, intent: domain.Confirmation, user_id: TokenUser,
                      key: RequestKey, db: Database, client: DomainClient):
        return await dialogs.confirm(db, user_id, dialog_id, intent, key, client)

    @api.get("/memory")
    async def facts(user_id: TokenUser, db: Database):
        return await memory.list_facts(db, user_id)

    @api.post("/memory", status_code=201)
    async def remember(draft: memory.NewFact, user_id: TokenUser, db: Database, embed: Embeddings):
        fact = await memory.create_fact(db, user_id, draft)
        return await memory.index_fact(db, fact, embed)

    @api.put("/memory/{fact_id}")
    async def update(fact_id: UUID, version: FactVersion, draft: memory.FactValue,
                     user_id: TokenUser, db: Database, embed: Embeddings):
        fact = await memory.change_fact(db, user_id, fact_id, version, draft.value)
        return await memory.index_fact(db, fact, embed)

    @api.delete("/memory/{fact_id}")
    async def forget(fact_id: UUID, version: FactVersion, user_id: TokenUser, db: Database):
        return await memory.change_fact(db, user_id, fact_id, version, None)

    @api.post("/memory/search")
    async def search(question: Question, user_id: TokenUser, db: Database, embed: Embeddings):
        hits, trace, _ = await memory.search(db, user_id, question.query, embed)
        return {"facts": hits, "trace": trace}

    return api


app = create_app()
