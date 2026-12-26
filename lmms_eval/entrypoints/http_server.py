"""
HTTP Server for LMMS-Eval.

This module provides a FastAPI-based HTTP server for running lmms-eval evaluations.
Jobs are managed through a JobScheduler that processes requests sequentially.
"""

import asyncio
import ipaddress
import os
import secrets
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Optional
from urllib.parse import urlsplit

import uvicorn
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from fastapi.security import HTTPBearer
from loguru import logger

from lmms_eval.entrypoints.job_scheduler import JobScheduler
from lmms_eval.entrypoints.protocol import (
    EvaluateRequest,
    HealthResponse,
    JobInfo,
    JobStatus,
    JobSubmitResponse,
    MergeRequest,
    MergeResponse,
    QueueStatusResponse,
)
from lmms_eval.entrypoints.server_args import ServerArgs

# =============================================================================
# Security Warning
# =============================================================================
# WARNING: This server is intended for use in trusted environments only.
# A client that holds the server token can run code on this machine as the user
# running the server (for example, by evaluating a model with remote code).
# Do NOT expose this server to untrusted networks without additional security
# layers such as TLS, rate limiting, and network isolation.
# =============================================================================


# =============================================================================
# Access Control
# =============================================================================

TOKEN_ENV_VAR = "LMMS_EVAL_SERVER_TOKEN"

# Liveness and the static API description. Everything else needs the token.
_PUBLIC_PATHS = frozenset({"/health", "/docs", "/redoc", "/openapi.json"})


def _hostname(netloc: str) -> Optional[str]:
    """Return the lower-case host name of ``host[:port]``, or None if it is malformed."""
    if any(character in "/\\?#@" or character.isspace() for character in netloc):
        return None
    try:
        parsed = urlsplit(f"//{netloc}")
        parsed.port  # Raises ValueError for an invalid port.
        return parsed.hostname
    except ValueError:
        return None


def _is_loopback(hostname: str) -> bool:
    if hostname == "localhost":
        return True
    try:
        return ipaddress.ip_address(hostname).is_loopback
    except ValueError:
        return False


def _check_host_and_origin(request: Request, args: ServerArgs) -> Optional[str]:
    """
    Return why the request must be refused, or None.

    A web page can point its own host name at this machine (DNS rebinding) and
    become same-origin with the server, but the browser still sends that name in
    the Host and Origin headers.
    """
    allowed_hosts = {host.lower() for host in args.allowed_hosts}
    any_host = not allowed_hosts and not _is_loopback(args.host.strip("[]").lower())

    host = _hostname(request.headers.get("host", ""))
    if host is None or not (any_host or _is_loopback(host) or host in allowed_hosts):
        return "Host not allowed"

    origin = request.headers.get("origin")
    if origin is not None:
        origin_host = _hostname(origin.partition("://")[2])
        if origin_host is None or not (origin_host == host or _is_loopback(origin_host) or origin_host in allowed_hosts):
            return "Origin not allowed"
    return None


def _resolve_auth_token(args: ServerArgs) -> str:
    """Return the configured token, or generate one for this launch and print it."""
    token = args.auth_token or os.environ.get(TOKEN_ENV_VAR)
    if token:
        return token
    token = secrets.token_urlsafe(32)
    logger.info(f"Generated server token (set {TOKEN_ENV_VAR} to choose your own): {token}")
    return token


# =============================================================================
# FastAPI App with Lifespan
# =============================================================================


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Manage server lifecycle.

    Initializes the JobScheduler and attaches it to app.state for
    access from route handlers.
    """
    # Startup: Initialize and start the job scheduler
    # Get scheduler config from app.state if available (set by launch_server)
    server_args: Optional[ServerArgs] = getattr(app.state, "server_args", None)
    if server_args is None:
        server_args = app.state.server_args = ServerArgs()
    app.state.auth_token = _resolve_auth_token(server_args)
    scheduler = JobScheduler(
        max_completed_jobs=server_args.max_completed_jobs,
        temp_dir_prefix=server_args.temp_dir_prefix,
    )
    await scheduler.start()
    app.state.scheduler = scheduler
    logger.info("Evaluation server started")

    yield

    # Shutdown: Stop the scheduler
    await app.state.scheduler.stop()
    logger.info("Evaluation server shutdown complete")


app = FastAPI(
    title="LMMS-Eval Server",
    description="HTTP server for running lmms-eval evaluations",
    version="0.1.0",
    lifespan=lifespan,
    # Only declares the scheme, so that /docs offers "Authorize". enforce_access does the check.
    dependencies=[Depends(HTTPBearer(auto_error=False))],
)


@app.middleware("http")
async def enforce_access(request: Request, call_next):
    """Refuse requests from other web origins and requests without the server token."""
    refusal = _check_host_and_origin(request, request.app.state.server_args)
    if refusal is not None:
        return JSONResponse(status_code=403, content={"detail": refusal})

    # Not request.url.path: Starlette builds request.url from the Host header, which the client controls.
    if request.scope["path"] not in _PUBLIC_PATHS:
        scheme, _, token = request.headers.get("authorization", "").partition(" ")
        if scheme.lower() != "bearer" or not secrets.compare_digest(token.strip().encode(), request.app.state.auth_token.encode()):
            return JSONResponse(
                status_code=401,
                content={"detail": f"Missing or invalid server token. Send 'Authorization: Bearer <token>'; EvalClient reads it from {TOKEN_ENV_VAR}."},
                headers={"WWW-Authenticate": "Bearer"},
            )
    return await call_next(request)


# =============================================================================
# Routes
# =============================================================================


@app.get("/health", response_model=HealthResponse)
async def health_check(request: Request):
    """Health check endpoint."""
    scheduler: JobScheduler = request.app.state.scheduler
    return HealthResponse(
        status="healthy",
        timestamp=datetime.now().isoformat(),
        queue_size=scheduler.queue_size,
    )


@app.post("/evaluate", response_model=JobSubmitResponse)
async def submit_evaluation(request: Request, eval_request: EvaluateRequest):
    """
    Submit an evaluation job to the queue.

    The job will be queued and processed sequentially.
    Use GET /jobs/{job_id} to check status and retrieve results.
    """
    scheduler: JobScheduler = request.app.state.scheduler
    job_id, position = await scheduler.add_job(eval_request)

    return JobSubmitResponse(
        job_id=job_id,
        status=JobStatus.QUEUED,
        position_in_queue=position,
        message=f"Job queued successfully. Position in queue: {position}",
    )


@app.get("/jobs/{job_id}", response_model=JobInfo)
async def get_job_status(request: Request, job_id: str):
    """Get the status and results of a job."""
    scheduler: JobScheduler = request.app.state.scheduler
    job = await scheduler.get_job_with_position(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found")
    return job


@app.get("/queue", response_model=QueueStatusResponse)
async def get_queue_status(request: Request):
    """Get the current queue status."""
    scheduler: JobScheduler = request.app.state.scheduler
    stats = await scheduler.get_queue_stats()

    return QueueStatusResponse(
        queue_size=len(stats["queued"]),
        running_job=stats["running_job"],
        queued_jobs=stats["queued"],
        completed_jobs=stats["completed"],
        failed_jobs=stats["failed"],
    )


@app.delete("/jobs/{job_id}")
async def cancel_job(request: Request, job_id: str):
    """
    Cancel a queued job.

    Note: Running jobs cannot be cancelled.
    """
    scheduler: JobScheduler = request.app.state.scheduler
    success, message = await scheduler.cancel_job(job_id)

    if not success:
        # Determine appropriate status code based on message
        if "not found" in message:
            raise HTTPException(status_code=404, detail=message)
        raise HTTPException(status_code=400, detail=message)

    return {"message": message}


@app.get("/tasks")
async def list_available_tasks():
    """List all available evaluation tasks."""
    try:
        from lmms_eval.tasks import TaskManager

        task_manager = TaskManager()
        return {"tasks": task_manager.all_tasks}
    except Exception as e:
        return {"tasks": [], "error": str(e)}


@app.get("/models")
async def list_available_models():
    """List all available model types."""
    try:
        from lmms_eval.models import list_available_models as list_models

        return {"models": list_models()}
    except Exception as e:
        return {"models": [], "error": str(e)}


@app.post("/merge", response_model=MergeResponse)
async def merge_checkpoint(request: Request, merge_request: MergeRequest):
    """
    Merge FSDP2 sharded checkpoint into a single consolidated checkpoint.

    This endpoint allows merging of distributed training checkpoints for use
    in evaluation or inference. The merge operation runs synchronously.
    """
    checkpoint_path = Path(merge_request.checkpoint_path)
    output_path = Path(merge_request.output_path) if merge_request.output_path else None

    try:
        merged_path = await asyncio.to_thread(
            _perform_merge,
            checkpoint_path,
            output_path,
            merge_request.checkpoint_type,
        )
        return MergeResponse(
            success=True,
            message="Checkpoint merged successfully",
            merged_path=str(merged_path),
        )
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except ImportError as e:
        raise HTTPException(status_code=500, detail=f"lmms_engine not available: {e}")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Merge failed: {e}")


# =============================================================================
# Server Launch
# =============================================================================


def _perform_merge(
    checkpoint_path: Path,
    output_path: Path | None,
    checkpoint_type: str,
) -> Path:
    """
    Perform the actual FSDP2 checkpoint merge.

    This function runs in a thread pool to avoid blocking the async event loop.
    It dynamically imports lmms_engine since it's not a dependency of lmms-eval.
    """
    try:
        from lmms_engine.merger import FSDP2Merger
    except ImportError as e:
        raise ImportError("lmms_engine package not found. Please install lmms-engine to use checkpoint merging.") from e

    merger = FSDP2Merger(checkpoint_type=checkpoint_type)
    result_path = merger.merge(checkpoint_path, output_path=output_path)
    return result_path


def launch_server(args: ServerArgs):
    """
    Launch the evaluation server with the given arguments.

    Args:
        args: ServerArgs instance containing host, port, and scheduler configuration.

    Example:
        >>> from lmms_eval.entrypoints import ServerArgs, launch_server
        >>> args = ServerArgs(host="0.0.0.0", port=8080, max_completed_jobs=200)
        >>> launch_server(args)
    """
    logger.info(f"Starting LMMS-Eval server at http://{args.host}:{args.port}")
    logger.info("API docs available at /docs")

    # Store server args in app.state for the lifespan function to access
    app.state.server_args = args

    uvicorn.run(
        app,
        host=args.host,
        port=args.port,
        log_level="info",
    )
