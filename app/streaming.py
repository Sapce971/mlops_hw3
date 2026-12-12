"""POST-based server-sent events with backpressure and disconnect cancellation."""

import asyncio
import json
import logging

from fastapi import HTTPException
from fastapi.encoders import jsonable_encoder
from fastapi.responses import Response

from . import runtime
from .model_api import ModelResponseError

logger = logging.getLogger(__name__)


class Events:
    def __init__(self, send, headers):
        self.send = send
        self.headers = headers
        self.request_id = None
        self.sequence = 0
        self.text = ""

    async def emit(self, event, **data):
        try:
            if event == "start":
                if run := runtime.CURRENT.get():
                    run.events = self
                    data["trace_id"] = run.id
                self.request_id = str(data.pop("request_id"))
                await self.send({"type": "http.response.start", "status": 200, "headers": self.headers})
            self.sequence += 1
            payload = json.dumps(jsonable_encoder({"request_id": self.request_id, **data}),
                                 ensure_ascii=False, separators=(",", ":"))
            frame = f"id: {self.sequence}\nevent: {event}\ndata: {payload}\n\n"
            await self.send({"type": "http.response.body", "body": frame.encode(), "more_body": True})
        except OSError as exc:
            raise asyncio.CancelledError from exc

    async def extend(self, text: str, size: int):
        """Publish only the new suffix. Never splice a changed answer into a partial one."""
        if not text.startswith(self.text):
            raise ModelResponseError("Streamed prefix changed")
        for offset in range(len(self.text), len(text), size):
            chunk = text[offset:offset + size]
            await self.emit("delta", text=chunk)
            run = runtime.CURRENT.get()
            if run and run.first_text_ms is None and chunk.strip():
                run.first_text_ms = runtime.elapsed(run.start)
            self.text += chunk


class EventStream(Response):
    media_type = "text/event-stream"

    def __init__(self, run):
        super().__init__(headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"})
        del self.headers["content-length"]
        self.run = run

    async def deliver(self, send):
        events = Events(send, self.raw_headers)
        try:
            result = await self.run(events)
        except Exception as exc:
            if events.request_id is None:
                # Ownership, idempotency and lock failures are ordinary HTTP errors.
                raise
            # Keep provider payloads, tool arguments and queries out of diagnostics.
            logger.warning("SSE request %s failed (%s)", events.request_id, type(exc).__name__)
            code = "context_changed" if isinstance(exc, HTTPException) and exc.status_code == 409 else "failed"
            if isinstance(exc, runtime.Limit):
                code = "limit_reached"
            await events.emit("error", state="failed", code=code, trace_id=runtime.trace_id())
        else:
            await events.emit("done", state=result["state"], trace_id=result["trace_id"],
                              sources=result["sources"], proposal=result["proposal"],
                              outcome=result["trace"]["outcome"])
        await send({"type": "http.response.body", "body": b"", "more_body": False})

    async def __call__(self, scope, receive, send):
        async def disconnected():
            while (await receive())["type"] != "http.disconnect":
                pass

        # Do not wait for another provider token to notice that the browser has left.
        work = asyncio.create_task(self.deliver(send))
        watch = asyncio.create_task(disconnected())
        try:
            await asyncio.wait({work, watch}, return_when=asyncio.FIRST_COMPLETED)
            if work.done() and not work.cancelled():
                await work
        finally:
            for task in (work, watch):
                if not task.done():
                    task.cancel()
            await asyncio.gather(work, watch, return_exceptions=True)
