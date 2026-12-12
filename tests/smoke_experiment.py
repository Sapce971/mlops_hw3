"""Opt-in Ollama contract check on synthetic input, outside the evaluation sets."""

import asyncio
import json
import os
import unittest
from dataclasses import replace
from unittest.mock import patch

import httpx

from app import rag
from app.knowledge import settings_for
from app.model_api import Endpoint, ModelAPI
from app.seed import isolated_scenario, seed
from evaluation.freeze import snapshot


class ExperimentSmoke(unittest.TestCase):
    def test_local_models(self):
        locked = snapshot()
        protocol = locked["protocol"]
        embed, chat = Endpoint.from_env("EMBED"), Endpoint.from_env("LLM")
        judge = replace(chat, model=protocol["judge"]["model"])
        for endpoint in (embed, chat, judge):
            url = httpx.URL(endpoint.base_url)
            self.assertIn(url.host, {"host.docker.internal", "ollama", "127.0.0.1", "localhost"})
            response = httpx.get(url.copy_with(path="/api/tags"), trust_env=False, timeout=5)
            installed = {m["name"]: m["digest"] for m in response.raise_for_status().json()["models"]}
            self.assertEqual(installed[endpoint.model], protocol["ollama_sha256"][endpoint.model])
        print("Ollama model digests match", flush=True)
        with isolated_scenario() as scenario:
            publication = seed(scenario, index=True)["index"]
            self.assertEqual(publication["index_version"], locked["index"]["index_version"])
            self.assertEqual(publication["corpus_version"], locked["index"]["corpus_version"])
            asyncio.run(self.probe(scenario, embed, judge, protocol["judge"]))

    async def probe(self, scenario, embed, judge, params):
        async with httpx.AsyncClient(timeout=float(os.environ["MODEL_TIMEOUT"]), trust_env=False) as client:
            api = ModelAPI(client, embed)
            query = "Ограничения загрузки файлов на Team"
            vector, = await api.embed([query])
            for name in ("baseline", "candidate"):
                with patch.dict(rag.SEARCH, settings_for(name)["search"]):
                    _, trace = await rag.search_knowledge(query, "alice", api, scenario, vector=vector)
                print(name, trace["method"], [(h["document_id"], round(h["score"], 6)) for h in trace["hits"]],
                      flush=True)
                self.assertEqual(len(trace["hits"]), 3)
                if name == "candidate":
                    self.assertTrue(any(h.get("lexical_rank") for h in trace["hits"]))

            example = {"question": "На сколько дней в примере можно отложить обновление?",
                       "answer": "Обновление можно отложить на два дня. [example@v1]",
                       "required_facts": ["Максимум 2 дня"], "expected_behavior": "Назвать срок",
                       "evidence": [{"source": "example@v1", "text": "Отсрочка обновления до 2 дней включительно."}]}
            message = await ModelAPI(client, judge).chat(
                [{"role": "system", "content": params["prompt"]},
                 {"role": "user", "content": rag.encode(example)}],
                temperature=params["temperature"], max_tokens=params["max_tokens"],
                response_format={"type": params["response_format"]},
            )
            verdict = json.loads(message["content"])
            for dimension in ("completeness", "support"):
                self.assertIs(type(verdict[dimension]), int)
                self.assertIn(verdict[dimension], (0, 1, 2))
            self.assertIsInstance(verdict["reason"], str)
            self.assertTrue(verdict["reason"].strip())
            print("Synthetic judge response", verdict["completeness"], verdict["support"], flush=True)
