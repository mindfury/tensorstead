"""Coordinator FastAPI application.

Creates the coordinator's HTTP surface. The key concern here is mapping domain
errors to HTTP responses that *preserve the structured failure shape*
``{code, message, node_id, detail}`` rather than collapsing to
a generic 500.

The routes themselves are thin projections of the service layer and
are wired incrementally and in stages. This module provides the app, the auth
dependency, and the error mapping they build on. Routes attach
``app.state.auth.require_auth`` as a dependency so a management token gates
every route.
"""

from __future__ import annotations

import logging
import os
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from tensorstead.contracts.admission import BodyLimitMiddleware, WorkAdmission
from tensorstead.contracts.validation import handle_validation_error
from tensorstead.coordinator.auth import CoordinatorAuth
from tensorstead.domain import errors as domain_errors
from tensorstead.version import VERSION

_logger = logging.getLogger("tensorstead.coordinator")

# HTTP status for each typed domain error code. Exit-code parity with the CLI
# is its own concern; here the status reflects the nature of the failure.
_STATUS_BY_CODE: dict[str, int] = {
    "not_found": 404,
    "already_exists": 409,
    "already_in_state": 200,  # a satisfied request, not a failure
    "agent_unreachable": 503,
    # The node replied; the work failed. 502 rather than 500: the failure was
    # reported by something upstream of the coordinator, not caused by it.
    "node_operation_failed": 502,
    "agent_version_incompatible": 409,
    "operation_unsupported_by_agent": 409,
    "still_referenced": 409,
    "endpoint_conflict": 409,
    "model_change_refused": 409,
    "served_name_conflict": 409,
    "runtime_not_distributed": 422,
    "node_reserved": 422,
    "invalid_agent_endpoint": 422,
    "credential_resolution_failed": 422,
    "tensorfold_rank_secret_unavailable": 422,
    # Some nodes changed and others did not: the request could not be applied
    # consistently, which is a conflict with the state on the ground.
    "partial_failure": 409,
    "authorization_refused": 403,
    "invalid_deployment": 422,
    "concurrent_modification": 409,
    "acquisition_in_progress": 409,
    "replication_failed": 409,
    "digest_mismatch": 409,
    "image_staging_failed": 502,
    "invalid_credential_source": 422,
    "busy": 429,
}


def build_coordinator_app(
    *,
    management_token: str | None = None,
    repository: Any | None = None,
    node_client: Any | None = None,
    runtime_adapters: dict[str, Any] | None = None,
    credential_provider: Any | None = None,
    store: str | Path | None = None,
) -> FastAPI:
    """Create the coordinator application.

    ``management_token``, when given, is the token that gates every route.
    When not given, it is read from ``TENSORSTEAD_MGMT_TOKEN``.
    The auth dependency is exposed as ``app.state.auth`` so route modules attach
    ``app.state.auth.require_auth`` to every management route.

    The service seams are injectable for tests:
    ``repository``, ``node_client``, ``runtime_adapters``, and
    ``credential_provider``. When omitted, production defaults are built lazily
    (an in-memory repository is used only when no ``store`` is configured; the
    real SQLite adapter is wired by ``coordinator serve``). An injected
    ``repository`` takes precedence over ``store``.
    """
    token = management_token if management_token is not None else management_token_from_env()
    # No unauthenticated docs or schema (CodeGuard CG-18): FastAPI's defaults
    # serve /docs, /redoc and /openapi.json outside every route dependency,
    # disclosing the release and the whole API surface to anyone who can
    # connect. The schema is served behind the management token at
    # /v1/openapi.json instead.
    app = FastAPI(
        title="tensorstead coordinator",
        version=VERSION,
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
    )
    app.state.auth = CoordinatorAuth(token)

    _wire_services(app, repository, node_client, runtime_adapters, credential_provider, store)
    _mount_routes(app)
    # Admission budgets (CodeGuard CG-15): bounded request bodies and nesting,
    # and a fixed number of background-operation slots.
    app.add_middleware(BodyLimitMiddleware)
    app.state.work_admission = WorkAdmission()

    app.add_exception_handler(RequestValidationError, handle_validation_error)

    @app.exception_handler(domain_errors.DomainError)
    async def _handle_domain_error(
        request: Request, exc: domain_errors.DomainError
    ) -> JSONResponse:
        status = _STATUS_BY_CODE.get(exc.code, 500)
        return JSONResponse(status_code=status, content=exc.as_failure())

    @app.exception_handler(Exception)
    async def _handle_unexpected(request: Request, exc: Exception) -> JSONResponse:
        # Logged in full -- message and traceback -- under an id the response
        # carries, so the cause is diagnosable from the coordinator's own log.
        # The response itself names only the exception type: exception text is
        # not guaranteed free of request or provider content, and returning it
        # to the client was the error-echo path CodeGuard CG-12 found.
        error_id = uuid.uuid4().hex[:12]
        _logger.exception("unexpected internal error (error_id=%s)", error_id)
        return JSONResponse(
            status_code=500,
            content={
                "code": "internal_error",
                "message": "unexpected internal error",
                "detail": {"exception_type": type(exc).__name__, "error_id": error_id},
            },
        )

    @app.get("/health")
    async def health() -> dict[str, str]:
        # Deliberately minimal and unauthenticated: it answers "is the process
        # up" for a readiness check. Version lives behind auth below, so a
        # reachable port does not disclose the running release.
        return {"status": "ok"}

    return app


def _wire_services(
    app: FastAPI,
    repository: Any | None,
    node_client: Any | None,
    runtime_adapters: dict[str, Any] | None,
    credential_provider: Any | None = None,
    store: str | Path | None = None,
) -> None:
    """Attach the services to ``app.state`` (injectable for tests)."""
    from tensorstead.adapters.runtimes.exllama import ExLlamaAdapter
    from tensorstead.adapters.runtimes.llamacpp import LlamaCppAdapter
    from tensorstead.adapters.runtimes.sglang import SGLangAdapter
    from tensorstead.adapters.runtimes.tensorfold import TensorFoldAdapter
    from tensorstead.adapters.runtimes.trtllm import TRTLLMAdapter
    from tensorstead.adapters.runtimes.vllm import VLLMAdapter
    from tensorstead.service.credentials import CredentialService
    from tensorstead.service.deployments import DeploymentService
    from tensorstead.service.lifecycle import LifecycleService
    from tensorstead.service.models_ import ModelService
    from tensorstead.service.nodes import NodeService
    from tensorstead.service.operations import OperationService

    # The shipped runtimes: vLLM and SGLang distribute; llama.cpp, ExLlama
    # and TensorRT-LLM do not. Shipping the counter-example is what makes the refusal
    # real, and shipping a third adapter is what keeps the seam a seam rather
    # than two implementations of one shape.
    #
    # A fourth, ComfyUI, was built, ran, and was deliberately removed --
    # it is a graph-executing workstation tool, not a request/response
    # inference server, and every seam this port defines (one deployment, one
    # model, one endpoint) had to be bent to fit it.
    adapters = (
        runtime_adapters
        if runtime_adapters is not None
        else {
            "vllm": VLLMAdapter(),
            "llamacpp": LlamaCppAdapter(),
            "tensorfold": TensorFoldAdapter(),
            "sglang": SGLangAdapter(),
            "exllama": ExLlamaAdapter(),
            "trtllm": TRTLLMAdapter(),
        }
    )
    app.state.runtime_adapters = adapters

    # A caller-provided repository is used as-is. Otherwise the explicit store
    # selected by ``coordinator serve`` wins, followed by TENSORSTEAD_STORE, with
    # an in-memory repository reserved for callers that configure neither.
    if repository is None:
        from tensorstead.adapters.sqlite.connection import connect
        from tensorstead.adapters.sqlite.migrations import migrate
        from tensorstead.adapters.sqlite.repository import SQLiteRepository

        _store = (
            Path(store)
            if store is not None
            else Path(os.environ.get("TENSORSTEAD_STORE", ":memory:"))
        )
        _conn = connect(_store)
        migrate(_conn, Path(__file__).resolve().parents[1] / "adapters" / "sqlite" / "migrations")
        repository = SQLiteRepository(_conn)

    # Credentials: the provider owns the secret values; the repository
    # holds only references. The model service resolves a reference to a value
    # at acquisition time and passes it per-request. Resolved
    # before node_client below: a per-node management token
    # is stored through this same provider, so
    # NodeHTTPClient needs it at construction, not after.
    provider = credential_provider or _default_credential_provider()
    app.state.credential_provider = provider
    import_root, protected = _credential_import_policy(provider, store)
    app.state.credentials_service = CredentialService(
        repository, provider, import_root=import_root, protected=protected
    )

    if node_client is None:
        from tensorstead.coordinator.node_http import NodeHTTPClient

        node_client = NodeHTTPClient(
            management_token=os.environ.get("TENSORSTEAD_MGMT_TOKEN", ""),
            verify=os.environ.get("TENSORSTEAD_AGENT_CA_BUNDLE", True),
            credential_provider=provider,
        )

    app.state.repository = repository
    app.state.node_client = node_client

    app.state.nodes_service = NodeService(repository, node_client, provider)
    app.state.models_service = ModelService(
        repository, node_client, credentials=app.state.credentials_service
    )
    from tensorstead.service.deployment_locks import DeploymentLocks

    # One lock registry for definition changes and lifecycle operations.
    app.state.deployment_locks = DeploymentLocks()
    app.state.deployments_service = DeploymentService(
        repository, adapters, node_client, deployment_locks=app.state.deployment_locks
    )
    from tensorstead.service.image_staging import ImageStager

    # One stager for starts and explicit pulls, so both serialize per reference.
    app.state.image_stager = ImageStager(repository, node_client)
    app.state.lifecycle_service = LifecycleService(
        repository,
        node_client,
        adapters,
        image_stager=app.state.image_stager,
        deployment_locks=app.state.deployment_locks,
    )
    app.state.operations_service = OperationService(repository)

    from tensorstead.service.approvals import ApprovalService
    from tensorstead.service.credentials import InferenceCredentialService
    from tensorstead.service.models_ import ImageBuildService

    # The product owns the inference credential, storing a reference
    # and resolving it per start.
    app.state.inference_credentials = InferenceCredentialService(
        repository, provider, import_root=import_root, protected=protected
    )
    # The product builds and imports runtime images, so repairing a broken upstream
    # image does not require SSH.
    app.state.image_builds = ImageBuildService(repository, node_client)
    app.state.code_approvals = ApprovalService(repository)
    # Lifecycle resolves a bound credential immediately before each start.
    app.state.lifecycle_service._inference_credentials = app.state.inference_credentials

    from tensorstead.service.export import ExportService

    app.state.export_service = ExportService(repository)

    from tensorstead.service.observation import ObservationService

    app.state.observation_service = ObservationService(repository, node_client)

    # Resolve non-terminal operations left from a prior coordinator
    # run. Operations still pending or running when the coordinator
    # terminated are marked failed with outcome_unknown — no probe, no replay.
    _repo = app.state.repository
    _repo.resolve_non_terminal_operations(finished_at=datetime.now().astimezone())


def _credential_import_policy(provider: Any, store: Any) -> tuple[Path | None, list[Path]]:
    """Where ``from_file`` credential imports may be read from, and what it must not overlap.

    ``TENSORSTEAD_CREDENTIAL_IMPORT_DIR``; unset disables file imports. The
    credential store and the coordinator's state directory are protected:
    an import directory overlapping either is refused (CodeGuard CG-03).
    """
    raw = os.environ.get("TENSORSTEAD_CREDENTIAL_IMPORT_DIR", "").strip()
    protected: list[Path] = []
    provider_root = getattr(provider, "root", None)
    if provider_root is not None:
        protected.append(Path(provider_root))
    if isinstance(store, (str, Path)) and str(store) not in ("", ":memory:"):
        protected.append(Path(store).parent)
    return (Path(raw) if raw else None), protected


def _default_credential_provider() -> Any:
    """Build the v1 local-file credential provider.

    The store's location is the adapter's own business — the coordinator knows
    nothing about any filesystem layout, which is what keeps it free of a
    colocation assumption. The directory is created on first
    write, so a coordinator that never sets a credential never creates it.
    """
    from tensorstead.adapters.credentials.local_file import LocalFileCredentialProvider

    return LocalFileCredentialProvider()


def _mount_routes(app: FastAPI) -> None:
    """Register the coordinator route modules onto the app."""
    from tensorstead.coordinator.routes import router as coordinator_router
    from tensorstead.coordinator.routes.credentials import router as credentials_router

    app.include_router(coordinator_router)
    app.include_router(credentials_router)


def management_token_from_env() -> str | None:
    """Read the management token from the environment, if configured."""
    return os.environ.get("TENSORSTEAD_MGMT_TOKEN")
