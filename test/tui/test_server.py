import asyncio
from types import SimpleNamespace

import httpx
import pytest

from lmms_eval.tui import cli, server


def _request(
    method: str,
    path: str,
    *,
    headers: dict[str, str] | None = None,
    json: dict | None = None,
) -> httpx.Response:
    async def send() -> httpx.Response:
        transport = httpx.ASGITransport(app=server.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://localhost:8000") as client:
            return await client.request(method, path, headers=headers, json=json)

    return asyncio.run(send())


def test_default_tui_origins_are_exact_local_origins(monkeypatch):
    monkeypatch.delenv("LMMS_EVAL_TUI_ALLOWED_ORIGINS", raising=False)

    assert server._allowed_tui_origins() == (
        "http://localhost:8000",
        "http://127.0.0.1:8000",
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    )


@pytest.mark.parametrize(
    "value",
    [
        "*",
        "https://tui.example/path",
        "https://user:pass@tui.example",
        "https://*.example.com",
        "https://tui .example",
        "https://tui.example?",
        "https://tui.example#",
        "https://:",
        "https://tui.example:not-a-port",
        "https://tui.example:65536",
    ],
)
def test_invalid_tui_origin_override_fails_closed(monkeypatch, value):
    monkeypatch.setenv("LMMS_EVAL_TUI_ALLOWED_ORIGINS", value)

    with pytest.raises(RuntimeError, match="LMMS_EVAL_TUI_ALLOWED_ORIGINS"):
        server._allowed_tui_origins()


def test_cors_allows_only_configured_origin():
    allowed = _request(
        "OPTIONS",
        "/eval/preview",
        headers={"Origin": "http://localhost:5173", "Access-Control-Request-Method": "POST"},
    )
    denied = _request(
        "OPTIONS",
        "/eval/preview",
        headers={"Origin": "https://attacker.invalid", "Access-Control-Request-Method": "POST"},
    )

    assert allowed.status_code == 200
    assert allowed.headers["access-control-allow-origin"] == "http://localhost:5173"
    assert "access-control-allow-credentials" not in allowed.headers
    assert denied.status_code == 400
    assert "access-control-allow-origin" not in denied.headers


@pytest.mark.parametrize("host", ["rebind.attacker.example:8000", "localhost.attacker.example", "localhost/health?", "x@localhost", ""])
def test_rebound_page_cannot_read_from_the_ui(host):
    response = _request("GET", "/logs/runs", headers={"Host": host})

    assert response.status_code == 403
    assert response.json() == {"detail": "Host not allowed"}


@pytest.mark.parametrize("host", ["localhost:8000", "127.0.0.1:3000", "[::1]:8000", "tui.internal.example"])
def test_loopback_and_configured_hosts_can_read(monkeypatch, tmp_path, host):
    monkeypatch.setattr(server, "_ALLOWED_TUI_HOSTS", frozenset({"tui.internal.example"}))

    assert _request("GET", f"/logs/runs?logs_path={tmp_path}", headers={"Host": host}).status_code == 200


@pytest.mark.parametrize(("configured", "expected"), [(None, "localhost"), ("0.0.0.0", "0.0.0.0")])
def test_ui_listens_on_loopback_unless_told_otherwise(monkeypatch, capsys, configured, expected):
    commands = []
    monkeypatch.delenv("LMMS_SERVER_HOST", raising=False)
    if configured:
        monkeypatch.setenv("LMMS_SERVER_HOST", configured)
    monkeypatch.setattr(cli, "check_web_built", lambda: True)
    monkeypatch.setattr(cli.webbrowser, "open", lambda url: None)
    monkeypatch.setattr(cli.subprocess, "Popen", lambda command: commands.append(command) or SimpleNamespace(wait=lambda: 0))

    assert cli.main() == 0
    assert commands[0][commands[0].index("--host") + 1] == expected
    assert ("without authentication" in capsys.readouterr().err) == (configured is not None)


def test_disallowed_origin_cannot_stop_job(monkeypatch):
    job_id = "disallowed-origin-stop"
    job = {"status": "running", "process": None}
    monkeypatch.setitem(server._jobs, job_id, job)

    response = _request(
        "POST",
        f"/eval/{job_id}/stop",
        headers={"Origin": "https://attacker.invalid"},
    )

    assert response.status_code == 403
    assert response.json() == {"detail": "Origin not allowed"}
    assert "stopped" not in job


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("env_setup", "source .venv/bin/activate; touch /tmp/pwned"),
        ("env_vars", "OPENAI_API_KEY=$(cat ~/.ssh/id_rsa)"),
    ],
)
def test_preview_and_start_reject_request_environment_text(field, value):
    payload = {"model": "dummy", "tasks": ["mme"], field: value}

    for endpoint in ("/eval/preview", "/eval/start", "/eval/export-yaml"):
        response = _request("POST", endpoint, json=payload)
        assert response.status_code == 400
        assert response.json()["detail"] == "Request-level environment setup is disabled; configure the TUI server environment instead."


def test_preview_quotes_hostile_values_without_shell_prefix():
    request = server.PreviewRequest(
        model="demo; touch /tmp/model",
        model_args="token=$(touch /tmp/args)",
        tasks=["mme; touch /tmp/task", "task with spaces"],
        output_path="../logs; touch /tmp/path",
        device="cuda:0; touch /tmp/device",
    )

    preview = server._build_command(request)

    assert preview.startswith("python -m lmms_eval ")
    assert "source " not in preview
    assert "export " not in preview
    assert "'demo; touch /tmp/model'" in preview
    assert "'token=$(touch /tmp/args)'" in preview
    assert "'mme; touch /tmp/task,task with spaces'" in preview
    assert "'../logs; touch /tmp/path'" in preview
    assert "'cuda:0; touch /tmp/device'" in preview


def test_stream_launches_hostile_values_as_structured_argv(monkeypatch):
    request = server.EvalRequest(
        model="demo; touch /tmp/model",
        model_args="token=$(touch /tmp/args)",
        tasks=["mme; touch /tmp/task", "task with spaces"],
        output_path="../logs; touch /tmp/path",
        device="cuda:0; touch /tmp/device",
    )
    job_id = "structured-argv-test"
    monkeypatch.setitem(
        server._jobs,
        job_id,
        {
            "status": "starting",
            "argv": server._build_eval_argv(request),
            "process": None,
            "request": request,
        },
    )
    captured: dict[str, object] = {}

    class FakeProcess:
        stdout = None
        returncode = 0

        async def wait(self):
            return 0

    async def fake_exec(*argv, **kwargs):
        captured["argv"] = argv
        captured["kwargs"] = kwargs
        return FakeProcess()

    async def shell_must_not_run(*args, **kwargs):
        raise AssertionError("create_subprocess_shell must not be called")

    monkeypatch.setattr(server.asyncio, "create_subprocess_exec", fake_exec)
    monkeypatch.setattr(server.asyncio, "create_subprocess_shell", shell_must_not_run)

    async def consume() -> list[str]:
        return [event async for event in server._stream_output(job_id)]

    events = asyncio.run(consume())

    assert any('"type": "done"' in event for event in events)
    assert captured["argv"] == (
        server.sys.executable,
        "-m",
        "lmms_eval",
        "--model",
        "demo; touch /tmp/model",
        "--model_args",
        "token=$(touch /tmp/args)",
        "--tasks",
        "mme; touch /tmp/task,task with spaces",
        "--batch_size",
        "1",
        "--limit",
        "10",
        "--output_path",
        "../logs; touch /tmp/path",
        "--log_samples",
        "--verbosity",
        "INFO",
        "--device",
        "cuda:0; touch /tmp/device",
    )
    assert "sh" not in captured["argv"]
    assert "bash" not in captured["argv"]
    assert "zsh" not in captured["argv"]
    assert "-c" not in captured["argv"]
    assert captured["kwargs"] == {
        "stdout": server.asyncio.subprocess.PIPE,
        "stderr": server.asyncio.subprocess.STDOUT,
        "start_new_session": True,
        "cwd": server.get_repo_root() or None,
    }


def test_list_log_runs_skips_non_utf8_results_file(tmp_path):
    bad_file = tmp_path / "20260101_000000_results.json"
    bad_file.write_bytes(b"\xff\xfeinvalid utf-8")

    good_file = tmp_path / "20260102_000000_results.json"
    good_file.write_text(
        '{"model_name": "demo", "date": "20260102_000000", "results": {"mme": {"acc": 0.5}}}',
        encoding="utf-8",
    )

    response = _request("GET", f"/logs/runs?logs_path={tmp_path}")

    assert response.status_code == 200
    data = response.json()
    assert len(data) == 1
    assert data[0]["model_name"] == "demo"
    assert data[0]["tasks"] == ["mme"]


def test_get_log_run_results_handles_non_utf8_file(tmp_path):
    bad_file = tmp_path / "20260101_000000_results.json"
    bad_file.write_bytes(b"\xff\xfeinvalid utf-8")

    response = _request("GET", f"/logs/runs/20260101_000000_results.json/results?logs_path={tmp_path}")

    assert response.status_code == 500
    assert response.json() == {"detail": "Run results JSON is invalid"}


def test_get_log_run_samples_skips_non_utf8_lines(tmp_path):
    results_file = tmp_path / "20260101_000000_results.json"
    results_file.write_text('{"results": {"mme": {}}}', encoding="utf-8")

    samples_file = tmp_path / "20260101_000000_samples_mme.jsonl"
    samples_file.write_bytes(b'{"doc_id": 0}\n\xff\xfeinvalid utf-8\n{"doc_id": 1}\n')

    response = _request("GET", f"/logs/runs/20260101_000000_results.json/samples/mme?logs_path={tmp_path}")

    assert response.status_code == 200
    data = response.json()
    assert data["total"] == 2
    assert data["samples"] == [{"doc_id": 0}, {"doc_id": 1}]
