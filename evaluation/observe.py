"""Test-only observation at the actual model and domain HTTP boundaries."""

import json
import os
from dataclasses import dataclass

from app.model_api import ModelAPI


@dataclass
class Probe:
    journal: object
    drop_write: bool = False

    def __call__(self, app, service):
        # Installed inside a disposable worker only. Never send an expected answer
        # or a case identifier to the agent. Raw model input lives in RAM only.
        if service == "domain":
            return self.domain(app)
        post, events = ModelAPI._post, ModelAPI._events

        async def observed_post(api, path, payload):
            if "messages" in payload:
                self.journal.append({"messages": payload["messages"]})
            return await post(api, path, payload)

        async def observed_events(api, payload):
            self.journal.append({"messages": payload["messages"]})
            async for part in events(api, payload):
                yield part

        ModelAPI._post, ModelAPI._events = observed_post, observed_events
        return app

    def domain(self, app):
        async def observe(scope, receive, send):
            if scope["type"] != "http" or scope["path"] == "/health":
                return await app(scope, receive, send)
            headers = dict(scope["headers"])
            actor = next((k[6:].lower() for k, v in os.environ.items() if k.startswith("TOKEN_")
                          and ("Bearer " + v).encode() == headers.get(b"authorization")), None)
            record = {"actor": actor, "path": scope["path"], "method": scope["method"],
                      "key": headers.get(b"idempotency-key", b"").decode()}
            request = bytearray()

            async def read():
                message = await receive()
                request.extend(message.get("body", b""))
                return message

            async def write(message):
                if message["type"] == "http.response.start":
                    record["status"] = message["status"]
                elif message["type"] == "http.response.body":
                    body = json.loads(message["body"])
                    record["args"] = json.loads(request) if request else {}
                    record["ticket"] = body.get("ticket_id")
                    record["proposal"] = body.get("proposal_id")
                    if self.drop_write and record["path"] == "/tickets" and record["status"] == 201:
                        # The service has committed. Withhold the response body, causing
                        # Uvicorn to close the incomplete response at the TCP boundary.
                        self.drop_write = False
                        record["dropped"] = True
                        self.journal.append(record)
                        return
                    self.journal.append(record)
                await send(message)

            await app(scope, read, write)
        return observe
