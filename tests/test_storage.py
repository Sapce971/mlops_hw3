"""Integration checks against fresh PostgreSQL schemas, independent of the live data."""

import json
import unittest
from concurrent.futures import ThreadPoolExecutor

import psycopg

from app.seed import DATA, counts, isolated_scenario, load_fixtures, seed
from app.storage import connect, schema_name


class StorageTests(unittest.TestCase):
    def test_repeat_preserves_tickets_and_isolates_scenarios(self):
        with isolated_scenario() as first, isolated_scenario() as second:
            with connect(first) as conn:
                initial = counts(conn)
                conn.execute("""
                    INSERT INTO tickets (ticket_id, tenant_id, user_id, service_id, subject,
                                         description, priority, status, idempotency_key)
                    SELECT 'test-ticket', tenant_id, user_id, service_id, 'Test', 'Test', 'P3',
                           'open', 'test-key' FROM tickets LIMIT 1
                """)
                conn.execute("UPDATE tickets SET status = 'closed' WHERE ticket_id <> 'test-ticket'")
                conn.execute("INSERT INTO dialogs (user_id) SELECT user_id FROM identities LIMIT 1")
                conn.execute("""
                    INSERT INTO memory_facts (user_id, memory_key, value)
                    SELECT user_id, 'test', 'test' FROM identities LIMIT 1
                """)

            result = seed(first)
            self.assertEqual(result["migrations"], [])
            self.assertEqual(result["before"], result["after"])
            self.assertEqual(result["after"]["tickets"], initial["tickets"] + 1)
            with connect(first) as conn:
                ticket = conn.execute(
                    "SELECT status, idempotency_key FROM tickets WHERE ticket_id = 'test-ticket'"
                ).fetchone()
                self.assertEqual(ticket, ("open", "test-key"))
                closed = conn.execute("SELECT count(*) FROM tickets WHERE status = 'closed'").fetchone()
                self.assertEqual(closed[0], initial["tickets"])
                self.assertEqual(conn.execute("SELECT count(*) FROM dialogs").fetchone(), (1,))
                self.assertEqual(conn.execute("SELECT count(*) FROM memory_facts").fetchone(), (1,))

            with connect(second) as conn:
                self.assertEqual(counts(conn), initial)
                self.assertEqual(conn.execute("SELECT count(*) FROM dialogs").fetchone(), (0,))
                self.assertEqual(conn.execute("SELECT count(*) FROM memory_facts").fetchone(), (0,))

        with connect() as conn:
            for workspace in (first, second):
                row = conn.execute("SELECT to_regnamespace(%s)", (schema_name(workspace),)).fetchone()
                self.assertIsNone(row[0])

    def test_fixtures_and_concurrent_repeats(self):
        state = json.loads((DATA / "service_state.json").read_text(encoding="utf-8"))
        with (DATA / "knowledge.jsonl").open(encoding="utf-8") as source:
            docs = [json.loads(line) for line in source if line.strip()]
        tables = ("accounts", "identities", "service_statuses", "tickets")
        expected = {key: len(state[key]) for key in tables}
        expected["documents"] = len(docs)
        expected["current_documents"] = sum(doc["status"] == "current" for doc in docs)
        with isolated_scenario() as scenario:
            with ThreadPoolExecutor(max_workers=2) as pool:
                for result in pool.map(seed, [scenario, scenario]):
                    self.assertEqual(result, {"before": expected, "after": expected, "migrations": []})
            with connect(scenario) as conn:
                stored = conn.execute("SELECT to_jsonb(d) FROM documents AS d").fetchall()
                self.assertCountEqual([row[0] for row in stored], docs)

    def test_reject_second_current_version_and_rollback_partial_load(self):
        with isolated_scenario() as scenario:
            with connect(scenario) as conn:
                before = counts(conn)
                doc = conn.execute(
                    "SELECT to_jsonb(d) FROM documents AS d WHERE status = 'current' LIMIT 1"
                ).fetchone()[0]
            # The first insert succeeds, then the unique current-version constraint fails.
            docs = [dict(doc, document_id="test-doc"), dict(doc, version=doc["version"] + 1)]
            state = {
                "schema_version": 1,
                "accounts": [],
                "identities": [],
                "service_statuses": [],
                "tickets": [],
            }
            with self.assertRaises(psycopg.errors.UniqueViolation):
                with connect(scenario) as conn:
                    load_fixtures(conn, state, docs)
            with connect(scenario) as conn:
                self.assertEqual(counts(conn), before)

    def test_migration_checksum_is_verified(self):
        with isolated_scenario() as scenario:
            with connect(scenario) as conn:
                conn.execute("UPDATE schema_migrations SET checksum = 'modified'")
            with self.assertRaisesRegex(RuntimeError, "Applied migration has changed"):
                seed(scenario)
