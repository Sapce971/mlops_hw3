"""NimbusDesk account, incident and ticket API."""

import os
import secrets
from dataclasses import dataclass
from typing import Annotated, Literal
from uuid import UUID

import psycopg
from fastapi import APIRouter, Depends, FastAPI, Header, HTTPException, Path, Request, Response
from fastapi.responses import JSONResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from psycopg.rows import dict_row
from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from .storage import connect

router = APIRouter()
bearer = HTTPBearer(auto_error=False)


class Account(BaseModel):
    tenant_id: str
    name: str
    plan: str
    region: str
    storage_used_gib: int
    storage_limit_gib: int


class ServiceStatus(BaseModel):
    service_id: str
    region: str
    status: str
    incident_id: str | None
    description: str


ServiceId = Annotated[str, StringConstraints(pattern=r"^[a-z][a-z0-9_-]{0,63}$")]


class TicketDraft(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    service_id: ServiceId
    subject: str = Field(min_length=1, max_length=160, pattern=r"^[^\x00]+$")
    description: str = Field(min_length=1, max_length=4000, pattern=r"^[^\x00]+$")
    priority: Literal["P1", "P2", "P3"]


class Proposal(TicketDraft):
    proposal_id: UUID


class Confirmation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    proposal_id: UUID


class Ticket(TicketDraft):
    ticket_id: str
    tenant_id: str
    user_id: str
    status: str


@dataclass
class Session:
    db: psycopg.Connection
    user_id: str
    role: str
    account: Account


def authenticate(
    request: Request,
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer)],
):
    token = credentials.credentials.encode() if credentials else b""
    users = [
        name.removeprefix("TOKEN_").lower()
        for name, value in os.environ.items()
        if name.startswith("TOKEN_") and value and secrets.compare_digest(value.encode(), token)
    ]
    if len(users) != 1:
        raise HTTPException(401, "Invalid token", headers={"WWW-Authenticate": "Bearer"})
    if request.query_params:
        raise HTTPException(422, "Unexpected query parameters")

    with connect(request.app.state.scenario) as db:
        db.row_factory = dict_row
        db.autocommit = True
        row = db.execute("""
            SELECT i.user_id, i.role, a.*
            FROM identities i JOIN accounts a USING (tenant_id)
            WHERE i.user_id = %s
        """, (users[0],)).fetchone()
        if not row:
            raise HTTPException(401, "Invalid token", headers={"WWW-Authenticate": "Bearer"})
        yield Session(db, row["user_id"], row["role"], Account.model_validate(row))


Current = Annotated[Session, Depends(authenticate)]


@router.get("/health")
def health():
    return {"service": "domain", "status": "ok"}


@router.get("/account")
def get_account(session: Current) -> Account:
    return session.account


def service_status(session: Session, service_id: str) -> ServiceStatus:
    row = session.db.execute("""
        SELECT * FROM service_statuses WHERE region = %s AND service_id = %s
    """, (session.account.region, service_id)).fetchone()
    if not row:
        raise HTTPException(422, "Unknown service")
    return ServiceStatus.model_validate(row)


@router.get("/services/{service_id}/status")
def get_service_status(service_id: ServiceId, session: Current) -> ServiceStatus:
    return service_status(session, service_id)


@router.get("/tickets/{ticket_id}")
def get_ticket(
    ticket_id: Annotated[str, Path(pattern=r"^[A-Za-z0-9_-]{1,64}$")],
    session: Current,
) -> Ticket:
    row = session.db.execute("""
        SELECT ticket_id, tenant_id, user_id, service_id, subject, description, priority, status
        FROM tickets
        WHERE ticket_id = %s AND tenant_id = %s AND (user_id = %s OR %s)
    """, (ticket_id, session.account.tenant_id, session.user_id, session.role == "operator")).fetchone()
    if not row:
        raise HTTPException(404, "Ticket not found")
    return Ticket.model_validate(row)


def validate_service(session: Session, draft: TicketDraft):
    status = service_status(session, draft.service_id)
    if draft.priority == "P1" and status.status != "outage":
        raise HTTPException(422, "P1 requires a confirmed outage")


@router.post("/ticket-proposals", status_code=201)
def propose_ticket(draft: TicketDraft, session: Current) -> Proposal:
    validate_service(session, draft)
    row = session.db.execute("""
        INSERT INTO ticket_proposals (user_id, tenant_id, service_id, subject, description, priority)
        VALUES (%s, %s, %s, %s, %s, %s) RETURNING proposal_id
    """, (session.user_id, session.account.tenant_id, draft.service_id,
          draft.subject, draft.description, draft.priority)).fetchone()
    return Proposal(**row, **draft.model_dump())


def lock_proposal(session: Session, proposal_id: UUID) -> Proposal:
    row = session.db.execute("""
        SELECT proposal_id, service_id, subject, description, priority, superseded
        FROM ticket_proposals WHERE proposal_id = %s AND user_id = %s AND tenant_id = %s
        FOR UPDATE
    """, (proposal_id, session.user_id, session.account.tenant_id)).fetchone()
    if not row:
        raise HTTPException(404, "Proposal not found")
    if row.pop("superseded"):
        raise HTTPException(409, "Proposal has been replaced")
    return Proposal.model_validate(row)


@router.put("/ticket-proposals/{proposal_id}", status_code=201)
def replace_proposal(proposal_id: UUID, draft: TicketDraft, session: Current) -> Proposal:
    with session.db.transaction():
        lock_proposal(session, proposal_id)
        if session.db.execute("SELECT 1 FROM tickets WHERE proposal_id = %s", (proposal_id,)).fetchone():
            raise HTTPException(409, "Proposal already confirmed")
        session.db.execute(
            "UPDATE ticket_proposals SET superseded = true WHERE proposal_id = %s", (proposal_id,)
        )
        return propose_ticket(draft, session)


@router.post("/tickets", status_code=201, responses={200: {"model": Ticket}})
def confirm_ticket(
    confirmation: Confirmation,
    session: Current,
    response: Response,
    idempotency_key: Annotated[str, Header(pattern=r"^[!-~]{1,128}$")],
) -> Ticket:
    """Confirm one immutable proposal. Repeating its key returns the original ticket."""
    with session.db.transaction():
        proposal = lock_proposal(session, confirmation.proposal_id)
        previous = session.db.execute("""
            SELECT ticket_id, idempotency_key FROM tickets WHERE proposal_id = %s
        """, (proposal.proposal_id,)).fetchone()
        if previous:
            if previous["idempotency_key"] != idempotency_key:
                raise HTTPException(409, "Proposal already confirmed with another key")
            response.status_code = 200
            return get_ticket(previous["ticket_id"], session)

        validate_service(session, proposal)
        row = session.db.execute("""
            INSERT INTO tickets (user_id, tenant_id, service_id, subject, description, priority,
                                 status, idempotency_key, proposal_id)
            VALUES (%s, %s, %s, %s, %s, %s, 'open', %s, %s)
            ON CONFLICT (user_id, idempotency_key) DO NOTHING
            RETURNING ticket_id
        """, (session.user_id, session.account.tenant_id, proposal.service_id, proposal.subject,
              proposal.description, proposal.priority, idempotency_key, proposal.proposal_id)).fetchone()
        if not row:
            raise HTTPException(409, "Key already used for another proposal")
        return get_ticket(row["ticket_id"], session)


def create_app(scenario: UUID | None = None) -> FastAPI:
    api = FastAPI(title="NimbusDesk Domain API")
    api.state.scenario = scenario
    api.include_router(router)

    @api.exception_handler(psycopg.Error)
    async def database_error(request: Request, exc: psycopg.Error):
        return JSONResponse(status_code=503, content={"detail": "Domain storage unavailable"})

    return api


app = create_app()
