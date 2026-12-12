"""Real model and TCP streaming on disposable agent and domain HTTP servers."""

import json
import unittest
from time import monotonic, sleep

from app.seed import isolated_scenario, seed
from evaluation.workers import worker


class LiveStream(unittest.TestCase):
    def test_stream_and_cancel(self):
        scenario = self.enterContext(isolated_scenario())
        seed(scenario, index=True)
        domain = self.enterContext(worker(scenario, "domain"))
        client = self.enterContext(worker(scenario, domain_url=str(domain.base_url)))
        dialog = client.post("/dialogs").raise_for_status().json()["dialog_id"]
        path = f"/dialogs/{dialog}"
        question = "Разрешён ли файл 1200 МиБ по нашему текущему тарифу?"

        def stream(key):
            return client.stream("POST", path + "/messages/stream", headers={"Idempotency-Key": key},
                                 json={"query": question})

        with stream("live") as response:
            response.raise_for_status()
            event, chunks, stages = None, [], []
            for line in response.iter_lines():
                if line.startswith("event: "):
                    event = line[7:]
                if not line.startswith("data: "):
                    continue
                data = json.loads(line[6:])
                if event == "status":
                    stages.append(data.get("name", data["stage"]))
                if event == "delta":
                    chunks.append(data["text"])
            print("stages", stages, "chunks", len(chunks), "terminal", event, flush=True)
            self.assertEqual(event, "done")
            self.assertGreater(len(chunks), 1)
            text = "".join(chunks)
            self.assertIn("1024", text)
            self.assertIn("[upload_limits@v2]", text)
        history = client.get(path + "/messages").raise_for_status().json()
        self.assertEqual([m["content"] for m in history], [question, text])

        with stream("interrupted") as response:
            response.raise_for_status()
            self.assertIn("event: start", response.iter_lines())
        deadline = monotonic() + 5
        while True:
            state = client.get(path + "/requests").raise_for_status().json()[-1]["state"]
            if state != "running" or monotonic() >= deadline:
                break
            sleep(0.05)
        self.assertEqual(state, "cancelled")
        self.assertEqual(history, client.get(path + "/messages").raise_for_status().json())
        print("disconnect", state, "history unchanged", flush=True)
