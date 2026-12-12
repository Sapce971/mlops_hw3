"""Temporary HTTP workers shared by smoke checks and scenario runs."""

import os
import socket
from contextlib import contextmanager
from multiprocessing import get_context
from time import monotonic, sleep

import httpx
import uvicorn

from app.agent import create_app
from app.domain import create_app as create_domain


def serve(scenario, sock, service, domain_url, instrument):
    app = create_domain(scenario) if service == "domain" else create_app(scenario, domain_url=domain_url)
    if instrument:
        app = instrument(app, service)
    config = uvicorn.Config(app, log_level="warning", access_log=False)
    uvicorn.Server(config).run(sockets=[sock])


@contextmanager
def worker(scenario, service="agent", domain_url=None, *, instrument=None):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        process = get_context("spawn").Process(target=serve, args=(scenario, sock, service, domain_url, instrument))
        process.start()
        try:
            with httpx.Client(base_url=f"http://127.0.0.1:{sock.getsockname()[1]}",
                              headers={"Authorization": "Bearer " + os.environ["TOKEN_ALICE"]},
                              timeout=7 * float(os.environ["MODEL_TIMEOUT"]) + 10) as client:
                deadline = monotonic() + 15
                while process.is_alive() and monotonic() < deadline:
                    try:
                        if client.get("/health", timeout=1).status_code == 200:
                            break
                    except httpx.TransportError:
                        pass
                    sleep(0.1)
                else:
                    raise RuntimeError("Temporary worker did not start")
                yield client
        finally:
            process.terminate()
            process.join(timeout=5)
            if process.is_alive():
                process.kill()
                process.join()
