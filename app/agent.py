import os
from uuid import UUID

import httpx
import psycopg
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from .auth import TokenUser
from .model_api import Endpoint, ModelAPI, ModelResponseError
from .rag import SEARCH, IndexUnavailable, ask


class Question(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    query: str = Field(min_length=1, max_length=SEARCH["query_chars"])


def create_app(scenario: UUID | None = None) -> FastAPI:
    api = FastAPI(title="NimbusDesk Agent")

    @api.get("/health")
    def health():
        return {"service": "agent", "status": "ok"}

    @api.post("/knowledge/ask")
    async def knowledge(question: Question, user_id: TokenUser):
        try:
            async with httpx.AsyncClient(timeout=float(os.environ["MODEL_TIMEOUT"])) as client:
                return await ask(
                    question.query, user_id, ModelAPI(client, Endpoint.from_env("EMBED")),
                    ModelAPI(client, Endpoint.from_env("LLM")), scenario,
                )
        except IndexUnavailable:
            raise HTTPException(503, "Knowledge index unavailable. Run make seed.") from None
        except psycopg.Error:
            raise HTTPException(503, "Knowledge storage unavailable") from None
        except (httpx.HTTPError, ModelResponseError):
            raise HTTPException(502, "Model unavailable or incomplete response") from None

    return api


app = create_app()
