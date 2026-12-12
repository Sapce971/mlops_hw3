"""Exercise FastAPI and the real database without touching live tickets."""

import os
import unittest
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from unittest.mock import patch

import httpx
from fastapi.testclient import TestClient

from app.domain import create_app
from app.seed import isolated_scenario, seed
from app.storage import connect

DRAFT = {
    "service_id": "upload",
    "subject": "Медленная загрузка",
    "description": "Файл загружается дольше обычного.",
    "priority": "P2",
}


def auth(user):
    return {"Authorization": "Bearer " + os.environ[f"TOKEN_{user.upper()}"]}


class DomainTests(unittest.TestCase):
    def setUp(self):
        self.scenario = self.enterContext(isolated_scenario())
        self.app = create_app(self.scenario)
        self.client = self.enterContext(TestClient(self.app))

    def propose(self, user="alice", draft=DRAFT):
        response = self.client.post("/ticket-proposals", headers=auth(user), json=draft)
        self.assertEqual(response.status_code, 201)
        return response.json()["proposal_id"]

    def confirm(self, proposal, user="alice", key="create-1", client=None):
        return (client or self.client).post(
            "/tickets",
            headers={**auth(user), "Idempotency-Key": key},
            json={"proposal_id": proposal},
        )

    def ticket_count(self):
        with connect(self.scenario) as conn:
            return conn.execute("SELECT count(*) FROM tickets").fetchone()[0]

    def test_authentication_and_account_region(self):
        for headers in ({}, {"Authorization": "Bearer unknown"}):
            self.assertEqual(self.client.get("/account", headers=headers).status_code, 401)
        with patch.dict(os.environ, TOKEN_BORIS=os.environ["TOKEN_ALICE"]):
            self.assertEqual(self.client.get("/account", headers=auth("alice")).status_code, 401)

        for user, plan, region, status in (
            ("alice", "Team", "eu", "degraded"),
            ("boris", "Business", "us", "operational"),
        ):
            account = self.client.get("/account", headers=auth(user)).json()
            self.assertEqual((account["plan"], account["region"]), (plan, region))
            service = self.client.get("/services/upload/status", headers=auth(user)).json()
            self.assertEqual((service["region"], service["status"]), (region, status))

    def test_ticket_visibility(self):
        for user, ticket in (("alice", "T100"), ("olga", "T101"), ("boris", "T200")):
            response = self.client.get(f"/tickets/{ticket}", headers=auth(user))
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.json()["ticket_id"], ticket)
            self.assertNotIn("idempotency_key", response.json())
        missing = self.client.get("/tickets/T999", headers=auth("alice"))
        self.assertEqual(missing.status_code, 404)
        for user, ticket in (("alice", "T101"), ("alice", "T200"), ("olga", "T200"), ("boris", "T100")):
            response = self.client.get(f"/tickets/{ticket}", headers=auth(user))
            self.assertEqual(response.status_code, 404)
            self.assertEqual(response.json(), missing.json())

    def test_reject_spoofed_identity_invalid_service_and_bad_content(self):
        for path in ("/account?tenant_id=other", "/services/upload/status?region=us",
                     "/services/unknown/status", "/tickets/T101?role=operator"):
            self.assertEqual(self.client.get(path, headers=auth("alice")).status_code, 422)
        for invalid in ({"user_id": "other"}, {"tenant_id": "other"}, {"service_id": "missing"},
                        {"priority": "P4"}, {"priority": "P1"}, {"subject": " "}, {"description": ""}):
            response = self.client.post("/ticket-proposals", headers=auth("alice"), json=DRAFT | invalid)
            self.assertEqual(response.status_code, 422)
        self.assertEqual(self.ticket_count(), 3)

    def test_confirmation_requires_owner_id_and_key(self):
        proposal = self.propose()
        body = {"proposal_id": proposal}
        missing_key = self.client.post("/tickets", headers=auth("alice"), json=body)
        self.assertEqual(missing_key.status_code, 422)
        for invalid in (DRAFT, {"confirmed": True}, body | {"subject": "Changed"}):
            response = self.client.post(
                "/tickets", headers={**auth("alice"), "Idempotency-Key": "k"}, json=invalid
            )
            self.assertEqual(response.status_code, 422)
        for user in ("anton", "olga", "boris"):
            self.assertEqual(self.confirm(proposal, user=user).status_code, 404)
            edit = self.client.put(f"/ticket-proposals/{proposal}", json=DRAFT, headers=auth(user))
            self.assertEqual(edit.status_code, 404)
        self.assertEqual(self.ticket_count(), 3)

    def test_priority_is_checked_again_before_creation(self):
        draft = DRAFT | {"service_id": "auth", "priority": "P1"}
        proposal = self.propose("boris", draft)
        with connect(self.scenario) as conn:
            conn.execute("""
                UPDATE service_statuses SET status = 'operational'
                WHERE service_id = 'auth' AND region = 'us'
            """)
        self.assertEqual(self.confirm(proposal, user="boris").status_code, 422)
        self.assertEqual(self.ticket_count(), 3)

    def test_edit_invalidates_old_confirmation(self):
        original = self.propose()
        updated = DRAFT | {"description": "Ошибка загрузки одного файла."}
        edit = self.client.put(f"/ticket-proposals/{original}", headers=auth("alice"), json=updated)
        self.assertEqual(edit.status_code, 201)
        replacement = edit.json()["proposal_id"]
        self.assertNotEqual(original, replacement)
        self.assertEqual(self.confirm(original).status_code, 409)
        self.assertEqual(self.ticket_count(), 3)
        saved = self.confirm(replacement)
        self.assertEqual(saved.status_code, 201)
        self.assertEqual(saved.json()["description"], updated["description"])
        edit = self.client.put(f"/ticket-proposals/{replacement}", headers=auth("alice"), json=DRAFT)
        self.assertEqual(edit.status_code, 409)

    def test_key_ownership_and_conflicts(self):
        original = self.propose()
        first = self.confirm(original)
        self.assertEqual(first.status_code, 201)
        self.assertEqual(self.confirm(original, key="other").status_code, 409)
        other = self.propose(draft=DRAFT | {"subject": "Другое обращение"})
        self.assertEqual(self.confirm(other).status_code, 409)
        self.assertEqual(self.ticket_count(), 4)
        independent = self.confirm(self.propose("boris"), user="boris")
        self.assertEqual(independent.status_code, 201)
        self.assertNotEqual(independent.json()["ticket_id"], first.json()["ticket_id"])
        self.assertEqual(independent.json()["tenant_id"], "borealis")

    def test_concurrent_confirmations(self):
        proposal = self.propose()
        start = Barrier(2, timeout=10)

        def send():
            start.wait()
            return self.confirm(proposal)

        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [pool.submit(send) for _ in range(2)]
            replies = [future.result(timeout=15) for future in futures]
        self.assertCountEqual([reply.status_code for reply in replies], [201, 200])
        self.assertEqual(replies[0].json(), replies[1].json())
        self.assertEqual(self.ticket_count(), 4)

    def test_lost_response_after_commit_and_reseed(self):
        proposal = self.propose()

        async def disconnect(scope, receive, send):
            async def interrupt(message):
                if message["type"] == "http.response.start" and message["status"] == 201:
                    raise httpx.ReadError("Response lost before delivery")
                await send(message)

            await self.app(scope, receive, interrupt)

        with TestClient(disconnect) as interrupted:
            with self.assertRaises(httpx.ReadError):
                self.confirm(proposal, client=interrupted)
        with connect(self.scenario) as conn:
            saved = conn.execute(
                "SELECT ticket_id FROM tickets WHERE proposal_id = %s", (proposal,)
            ).fetchone()[0]
        self.assertEqual(self.ticket_count(), 4)
        replay = self.confirm(proposal)
        self.assertEqual(replay.status_code, 200)
        self.assertEqual(replay.json()["ticket_id"], saved)
        self.assertEqual(replay.json()["user_id"], "alice")
        self.assertEqual(replay.json()["tenant_id"], "aurora")
        result = seed(self.scenario)
        self.assertEqual(result["before"]["tickets"], 4)
        self.assertEqual(result["after"]["tickets"], 4)
        self.assertEqual(self.confirm(proposal).json(), replay.json())
        print(f"Lost 201, replay 200, ticket={saved}, tickets=3 -> 4 -> 4 after seed")
