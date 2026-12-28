"""Access control of the HTTP eval server: Host/Origin checks and the server token."""

import asyncio

import httpx
import pytest

from lmms_eval.entrypoints import client as client_module
from lmms_eval.entrypoints import http_server
from lmms_eval.entrypoints.server_args import ServerArgs

TOKEN = "test-token"
AUTH = {"Authorization": f"Bearer {TOKEN}"}
JOB = {"model": "async_openai", "tasks": ["mme"]}


class RecordingScheduler:
    queue_size = 0

    def __init__(self):
        self.jobs = []

    async def add_job(self, request):
        self.jobs.append(request)
        return "job-id", 0


@pytest.fixture
def serve(monkeypatch):
    scheduler = RecordingScheduler()
    monkeypatch.setattr(http_server.app.state, "scheduler", scheduler, raising=False)
    monkeypatch.setattr(http_server.app.state, "auth_token", TOKEN, raising=False)

    def configure(**kwargs):
        monkeypatch.setattr(http_server.app.state, "server_args", ServerArgs(**kwargs), raising=False)
        return scheduler

    configure()
    configure.scheduler = scheduler
    return configure


def request(method, path, headers=None, json=None):
    async def send():
        transport = httpx.ASGITransport(app=http_server.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://localhost:8000") as client:
            return await client.request(method, path, headers=headers, json=json)

    return asyncio.run(send())


@pytest.mark.parametrize("token", [{}, AUTH])
def test_rebound_page_cannot_submit_a_job(serve, token):
    headers = {"Host": "rebind.attacker.example:8000", "Origin": "http://rebind.attacker.example:8000", **token}

    assert request("POST", "/evaluate", headers, JOB).status_code == 403
    assert serve.scheduler.jobs == []


@pytest.mark.parametrize("origin", ["http://attacker.example", "http://localhost.attacker.example:8000", "null", "http://localhost@attacker.example"])
def test_foreign_origin_is_refused(serve, origin):
    assert request("POST", "/evaluate", {"Origin": origin, **AUTH}, JOB).status_code == 403
    assert serve.scheduler.jobs == []


@pytest.mark.parametrize("authorization", [None, "Bearer wrong", "Bearer ", f"Basic {TOKEN}", TOKEN])
def test_job_needs_the_server_token(serve, authorization):
    headers = {"Authorization": authorization} if authorization is not None else None

    assert request("POST", "/evaluate", headers, JOB).status_code == 401
    assert serve.scheduler.jobs == []


def test_every_route_but_health_and_docs_needs_the_token(serve):
    for route in http_server.app.routes:
        path = route.path.replace("{job_id}", "x")
        if path in {"/health", "/docs", "/redoc", "/openapi.json"}:
            assert request("GET", path).status_code == 200
            continue
        for method in route.methods:
            assert request(method, path).status_code == 401, (method, path)


@pytest.mark.parametrize("host", ["localhost/health?", "localhost/health#", "x@localhost", "localhost:port", ""])
@pytest.mark.parametrize("bind", ["localhost", "0.0.0.0"])
def test_malformed_host_cannot_pass_for_a_public_path(serve, host, bind):
    serve(host=bind)

    assert request("GET", "/queue", {"Host": host}).status_code == 403


@pytest.mark.parametrize("host", ["localhost:8000", "127.0.0.1:8000", "[::1]:8000", "LOCALHOST"])
def test_local_client_with_token_can_submit(serve, host):
    assert request("POST", "/evaluate", {"Host": host, **AUTH}, JOB).status_code == 200
    assert len(serve.scheduler.jobs) == 1


def test_zero_limit_is_rejected_before_queueing(serve):
    response = request("POST", "/evaluate", AUTH, {**JOB, "limit": 0})

    assert response.status_code == 422
    assert response.json()["detail"][0]["loc"] == ["body", "limit"]
    assert serve.scheduler.jobs == []


def test_non_loopback_bind_accepts_any_host_but_still_needs_the_token(serve):
    serve(host="0.0.0.0")
    remote = {"Host": "eval-server:8000"}

    assert request("POST", "/evaluate", remote, JOB).status_code == 401
    assert request("POST", "/evaluate", {**remote, **AUTH}, JOB).status_code == 200
    assert request("POST", "/evaluate", {**remote, **AUTH, "Origin": "http://attacker.example"}, JOB).status_code == 403


def test_allowed_hosts_restrict_a_non_loopback_bind(serve):
    serve(host="0.0.0.0", allowed_hosts=["Eval-Server"])

    assert request("POST", "/evaluate", {"Host": "eval-server:8000", **AUTH}, JOB).status_code == 200
    assert request("POST", "/evaluate", {"Host": "other:8000", **AUTH}, JOB).status_code == 403


def test_token_comes_from_args_then_environment_then_is_generated(monkeypatch):
    monkeypatch.setenv(http_server.TOKEN_ENV_VAR, "from-env")
    assert http_server._resolve_auth_token(ServerArgs(auth_token="from-args")) == "from-args"
    assert http_server._resolve_auth_token(ServerArgs()) == "from-env"

    monkeypatch.delenv(http_server.TOKEN_ENV_VAR)
    first, second = (http_server._resolve_auth_token(ServerArgs()) for _ in range(2))
    assert first != second
    assert len(first) >= 32


@pytest.mark.parametrize("client_class", [client_module.EvalClient, client_module.AsyncEvalClient])
def test_clients_send_the_token(monkeypatch, client_class):
    monkeypatch.delenv("LMMS_EVAL_SERVER_TOKEN", raising=False)
    assert "Authorization" not in client_class().client.headers
    assert client_class(token="explicit").client.headers["Authorization"] == "Bearer explicit"

    monkeypatch.setenv("LMMS_EVAL_SERVER_TOKEN", "from-env")
    assert client_class().client.headers["Authorization"] == "Bearer from-env"
