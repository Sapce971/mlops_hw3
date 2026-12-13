"""Check the actual SSE frames, including a disconnect while the model is idle."""

import asyncio
import json
from unittest.mock import patch

import httpx

from app.model_api import ChatEvent, ModelAPI, ModelResponseError
from test_agent import AgentFixture, DRAFT, auth, call, invoke

SEARCH = invoke(call("search_knowledge", query="Размер файла Team"))
PREFIX = '{"recall":0,"evidence":[{"source":1,"quote":"Team — 1024 МиБ"}],"answer":"На Team'
QUESTION = "Какой лимит файла на Team?"


def frames(text):
    for frame in text.strip().split("\n\n"):
        fields = dict(line.split(": ", 1) for line in frame.splitlines())
        yield int(fields["id"]), fields["event"], json.loads(fields["data"])


def answer(events):
    return "".join(data["text"] for _, event, data in events if event == "delta")


class StreamingTests(AgentFixture):
    def stream(self, query=QUESTION, key="stream", user="alice"):
        return self.client.post(self.path + "/messages/stream", json={"query": query},
                                headers={**auth(user), "Idempotency-Key": key})

    def get(self, endpoint):
        return self.client.get(self.path + endpoint, headers=auth("alice")).raise_for_status().json()

    def test_web_and_access(self):
        self.assertIn('lang="ru"', self.client.get("/").raise_for_status().text)
        for path in ("chat.js", "chat.css", "api.js", "memory.js", "hello.svg", "cloud.svg"):
            self.client.get("/static/" + path).raise_for_status()
        self.assertIn("text/event-stream", self.client.get("/openapi.json").raise_for_status().text)
        url = self.path + "/messages/stream"
        self.assertEqual(self.client.post(url, json={"query": "x"}).status_code, 401)
        self.assertEqual(self.client.post(url, json={"query": "x"}, headers=auth("alice")).status_code, 422)
        self.assertEqual(self.stream(user="boris").status_code, 404)
        self.chat.assert_not_awaited()

    def test_answer_replay_conflict_and_history(self):
        async def tokens(model, messages, **kwargs):
            yield ChatEvent(text=PREFIX)
            yield ChatEvent(text=' предел 1024 МиБ.\\nВторая строка."}')
            yield ChatEvent(usage={"total_tokens": 42})

        self.chat.side_effect = [SEARCH]
        with patch.object(ModelAPI, "stream", tokens):
            response = self.stream().raise_for_status()
        self.assertTrue(response.headers["content-type"].startswith("text/event-stream"))
        self.assertNotIn("content-length", response.headers)
        events = list(frames(response.text))
        self.assertEqual([seq for seq, _, _ in events], list(range(1, len(events) + 1)))
        self.assertEqual([e for _, e, _ in events if e != "delta"],
                         ["start", "status", "status", "status", "done"])
        self.assertEqual([d["stage"] for _, e, d in events if e == "status"],
                         ["planning", "tool", "generating"])
        self.assertEqual(events[2][2]["name"], "search_knowledge")
        self.assertEqual(events[0][2]["state"], "running")
        self.assertFalse(events[0][2]["replay"])
        self.assertEqual(events[-1][2]["state"], "completed")
        self.assertEqual(len({d["request_id"] for _, _, d in events}), 1)
        self.assertEqual(answer(events), "На Team предел 1024 МиБ.\nВторая строка. [upload_limits@v2]")
        self.assertEqual(events[-1][2]["sources"][0]["quote"], "Team — 1024 МиБ")
        self.assertNotIn(auth("alice")["Authorization"], response.text)
        again = list(frames(self.stream().raise_for_status().text))
        self.assertTrue(again[0][2]["replay"])
        self.assertEqual(again[-1], (len(again), "done", events[-1][2]))
        self.assertEqual(answer(again), answer(events))
        self.assertNotIn("status", [e for _, e, _ in again])
        self.assertEqual(self.stream(query="Другая тема").status_code, 409)
        self.chat.assert_awaited_once()
        history = self.get("/messages")
        self.assertEqual([row["content"] for row in history], [QUESTION, answer(events)])
        self.assertEqual(history[-1]["sources"], events[-1][2]["sources"])
        self.assertEqual(self.client.get("/dialogs", headers=auth("alice")).json()[0]["title"], QUESTION)

    def test_invalid_evidence_never_reaches_client(self):
        async def invalid(*args, **kwargs):
            yield ChatEvent(text=PREFIX.replace("1024", "9999") + ' секретный текст"}')

        self.chat.side_effect = [SEARCH]
        with patch.object(ModelAPI, "stream", invalid):
            events = list(frames(self.stream().raise_for_status().text))
        self.assertEqual(events[-1][2]["outcome"], "invalid_evidence")
        self.assertNotIn("секретный", answer(events))
        self.assertFalse(events[-1][2]["sources"])

    def test_answer_before_evidence_is_buffered_until_verified(self):
        async def reordered(*args, **kwargs):
            yield ChatEvent(text='{"answer":"Предел 1024 МиБ.","recall":0,')
            yield ChatEvent(text='"evidence":[{"source":1,"quote":"Team — 1024 МиБ"}]}')

        self.chat.side_effect = [SEARCH]
        with patch.object(ModelAPI, "stream", reordered):
            events = list(frames(self.stream().raise_for_status().text))
        self.assertEqual(answer(events), "Предел 1024 МиБ. [upload_limits@v2]")
        self.assertEqual(events[-1][1], "done")

    def test_changed_prefix_does_not_splice_answers(self):
        async def changed(*args, **kwargs):
            yield ChatEvent(text=PREFIX)
            yield ChatEvent(text='","answer":"Предел 1024 МиБ."}')

        self.chat.side_effect = [SEARCH]
        with patch.object(ModelAPI, "stream", changed):
            events = list(frames(self.stream().raise_for_status().text))
        self.assertEqual(answer(events), "На Team")
        self.assertEqual(events[-1][1], "error")
        self.assertEqual(self.get("/messages"), [])

    def test_provider_error_discards_partial_answer(self):
        async def broken(*args, **kwargs):
            yield ChatEvent(text=PREFIX)
            raise ModelResponseError("private provider error")

        self.chat.side_effect = [SEARCH]
        with patch.object(ModelAPI, "stream", broken):
            events = list(frames(self.stream().raise_for_status().text))
        self.assertEqual(answer(events), "На Team")
        self.assertEqual(events[-1][1], "error")
        self.assertNotIn("private", str(events))
        self.assertEqual(self.get("/requests")[0]["state"], "failed")
        self.assertEqual(self.get("/messages"), [])
        self.assertEqual(self.stream().status_code, 409)

    def test_streamed_draft_requires_separate_idempotent_confirmation(self):
        count, _ = self.counts()
        self.chat.side_effect = [invoke(call("create_ticket", **DRAFT))]
        events = list(frames(self.stream(query="Создай обращение").raise_for_status().text))
        proposal = events[-1][2]["proposal"]
        self.assertEqual(self.get("/proposal"), proposal)
        self.assertEqual(self.counts()[0], count)
        key = "confirm-" + proposal["proposal_id"]
        created = self.confirm(proposal, key=key).raise_for_status().json()
        replay = self.confirm(proposal, key=key).raise_for_status().json()
        self.assertEqual(replay["ticket"], created["ticket"])
        self.assertEqual(self.counts()[0], count + 1)
        self.assertIsNone(self.get("/proposal"))

    def test_parallel_and_disconnect_during_generation(self):
        other = self.new_dialog()
        self.chat.side_effect = [SEARCH, {"content": "GREETING"}]

        async def exercise():
            first_delta = asyncio.Event()
            closed = asyncio.Event()

            async def paused(*args, **kwargs):
                try:
                    yield ChatEvent(text=PREFIX)
                    await asyncio.Event().wait()  # No further token and no model EOF.
                finally:
                    closed.set()

            body = bytearray()

            async def send(message):
                body.extend(message.get("body", b""))
                if b"event: delta" in body:
                    first_delta.set()

            # TestClient and HTTPX buffer the entire stream. Drive this connection
            # at the ASGI boundary so cancellation can happen between two tokens.
            headers = {**auth("alice"), "Idempotency-Key": "stream"}
            path = self.path + "/messages/stream"
            request = httpx.Request("POST", "http://test" + path, json={"query": QUESTION}, headers=headers)
            scope = {"type": "http", "asgi": {"version": "3.0"}, "method": "POST", "scheme": "http",
                     "path": path, "query_string": b"",
                     "headers": [(key.lower(), val) for key, val in request.headers.raw],
                     "http_version": "1.1", "server": ("test", 80), "client": ("client", 1)}
            incoming = asyncio.Queue()
            incoming.put_nowait({"type": "http.request", "body": request.content})

            with patch.object(ModelAPI, "stream", paused):
                work = asyncio.create_task(self.app(scope, incoming.get, send))
                try:
                    await asyncio.wait_for(first_delta.wait(), timeout=5)
                    self.assertIn("На Team", body.decode())
                    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=self.app),
                                                 base_url="http://test", headers=headers) as client:
                        state = await client.get(self.path + "/requests")
                        self.assertEqual(state.json()[0]["state"], "running")
                        same = await client.post(path, headers={"Idempotency-Key": "other"},
                                                 json={"query": "Привет"})
                        self.assertEqual(same.status_code, 409)
                        parallel = await client.post(other + "/messages/stream", json={"query": "Привет"})
                        self.assertIn("event: done", parallel.raise_for_status().text)
                finally:
                    incoming.put_nowait({"type": "http.disconnect"})
                    await asyncio.wait_for(work, timeout=5)
            self.assertTrue(closed.is_set())
            self.assertNotIn(b"event: done", body)

        asyncio.run(exercise())
        cancelled = self.get("/requests")[0]
        self.assertEqual(cancelled["state"], "cancelled")
        row = self.client.get("/traces/" + cancelled["trace_id"], headers=auth("alice")).json()["details"]
        self.assertEqual(row["state"], "cancelled")
        self.assertGreater(row["first_text_ms"], 0)
        self.assertEqual(self.get("/messages"), [])
        self.assertEqual(self.stream().status_code, 409)
        self.chat.side_effect = [invoke(call("get_account", account_only=True))]
        fresh = list(frames(self.stream(query="Какой тариф у нас?", key="fresh").raise_for_status().text))
        self.assertIn("Team", answer(fresh))
        self.assertEqual(fresh[-1][1], "done")
        self.assertEqual(json.loads(self.chat.await_args.args[0][1]["content"])["history"], [])
        self.assertEqual(len(self.get("/messages")), 2)
