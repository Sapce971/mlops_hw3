"""Validated model calls and the authenticated HTTP boundary to the domain service."""

import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Literal
from uuid import UUID

import httpx
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from . import rag, runtime
from .domain import Account, Confirmation, Proposal, ServiceStatus, Ticket, TicketDraft

CONFIG = tomllib.loads(Path(__file__).with_name("tools.toml").read_text(encoding="utf-8"))
LIMITS = CONFIG["limits"]


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)


class AccountLookup(Strict):
    account_only: bool = Field(default=False, description=(
        "true, если пользователь спрашивает только тариф, регион или занятое место. "
        "false, если потребуется справка о правилах или проверка сервиса."
    ))


class Search(Strict):
    query: str = Field(min_length=1, max_length=rag.SEARCH["query_chars"], pattern=r"^[^\x00]+$")


class Passage(Strict):
    source: int = Field(ge=1)
    scope: Literal["public", "tenant", "operator"]
    title: str
    text: str


class SearchResult(Strict):
    passages: list[Passage]


ServiceName = Literal["upload", "auth", "search"]


class Service(Strict):
    service_id: ServiceName


class DraftArgs(TicketDraft):
    service_id: ServiceName


class TicketLookup(Strict):
    ticket_id: str = Field(pattern=r"^[A-Za-z0-9_-]{1,64}$")


@dataclass(frozen=True)
class Spec:
    description: str
    arguments: type[BaseModel]
    result: type[BaseModel]


SPECS = {
    "search_knowledge": Spec("Поиск правил и документов по содержательному вопросу.", Search, SearchResult),
    "get_account": Spec("Текущий тариф, квота и регион своей организации.", AccountLookup, Account),
    "get_service_status": Spec("Текущее состояние сервиса upload, auth или search.", Service, ServiceStatus),
    "get_ticket": Spec("Прочитать доступное обращение по его номеру.", TicketLookup, Ticket),
    "create_ticket": Spec("Только подготовить или заменить черновик. Отправка требует кнопки подтверждения.",
                          DraftArgs, Proposal),
}
FUNCTIONS = [
    {"type": "function", "function": {"name": name, "description": spec.description,
                                      "parameters": spec.arguments.model_json_schema()}}
    for name, spec in SPECS.items()
]
# Only the separate client command may use the write phase of create_ticket.
CONFIRM = Spec("Подтвердить точную версию черновика.", Confirmation, Ticket)


class ToolError(Exception):
    def __init__(self, code: str, status: int = 422):
        super().__init__(code)
        self.code = code
        self.status = status


class Function(Strict):
    name: str
    arguments: str


class Call(Strict):
    id: str = Field(min_length=1, max_length=256)
    # Ollama also sends the stream position on non-streaming calls.
    index: int | None = Field(default=None, ge=0, exclude=True)
    type: Literal["function"]
    function: Function


def parse_call(raw: dict):
    try:
        call = Call.model_validate(raw)
        name = call.function.name
        if name not in SPECS:
            raise ToolError("unknown_tool")
        args = SPECS[name].arguments.model_validate_json(call.function.arguments, strict=True)
        return call, args
    except ValidationError:
        raise ToolError("invalid_arguments") from None


async def domain(client: httpx.AsyncClient, spec: Spec, method: str, path: str,
                 *, body: BaseModel | None = None, key: str | None = None):
    options = {}
    if body is not None:
        options["json"] = body.model_dump(mode="json")
    if key is not None:
        options["headers"] = {"Idempotency-Key": key}
    attempt = 0
    while True:
        try:
            with runtime.span("domain.http", method=method, attempt=attempt + 1) as info:
                response = await client.request(method, path, **options)
                info["http_status"] = response.status_code
                if response.status_code == 429 or response.status_code >= 500:
                    response.raise_for_status()
                if not response.is_success:
                    info["status"] = "error"
                break
        except httpx.HTTPError as exc:
            # A proposal is not idempotent. Confirmation reuses the same body and key.
            if (method != "GET" and not key) or not await runtime.retry(exc, attempt):
                raise ToolError("domain_unavailable", 502) from None
            attempt += 1
    if response.status_code in (401, 403, 404, 409, 422):
        code = {401: "unauthorized", 403: "access_denied", 404: "not_found_or_forbidden",
                409: "conflict", 422: "invalid_arguments"}[response.status_code]
        raise ToolError(code, response.status_code)
    if not response.is_success:
        raise ToolError("domain_unavailable", 502)
    try:
        return spec.result.model_validate_json(response.content, strict=True)
    except ValidationError:
        raise ToolError("invalid_result", 502) from None


async def read(client: httpx.AsyncClient, name: str, args: BaseModel):
    if name == "get_account":
        path = "/account"
    elif name == "get_service_status":
        path = f"/services/{args.service_id}/status"
    elif name == "get_ticket":
        path = f"/tickets/{args.ticket_id}"
    else:
        raise ToolError("unknown_tool")
    result = await domain(client, SPECS[name], "GET", path)
    if name == "get_ticket" and result.ticket_id != args.ticket_id:
        raise ToolError("invalid_result", 502)
    if name == "get_service_status" and result.service_id != args.service_id:
        raise ToolError("invalid_result", 502)
    return result


async def propose(client: httpx.AsyncClient, draft: TicketDraft, previous: dict | None):
    path = "/ticket-proposals"
    if previous:
        path += "/" + str(UUID(previous["proposal_id"]))
    result = await domain(client, SPECS["create_ticket"], "PUT" if previous else "POST", path, body=draft)
    if result.model_dump(exclude={"proposal_id"}) != draft.model_dump():
        raise ToolError("invalid_result", 502)
    return result


async def confirm(client: httpx.AsyncClient, intent: Confirmation, key: str, snapshot: dict):
    ticket = await domain(client, CONFIRM, "POST", "/tickets", body=intent, key=key)
    if any(getattr(ticket, field) != snapshot[field] for field in TicketDraft.model_fields):
        raise ToolError("invalid_result", 502)
    return ticket
