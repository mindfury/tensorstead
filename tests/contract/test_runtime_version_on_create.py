"""The declared runtime version reaches the agent's create call.

TensorFold 1.4.0 refuses the ``TF_GLM_*`` position variables and places ranks
by ``--tp``/``--rank`` argv instead. The adapter can only choose between those
forms if the node is told which release the revision declares -- and the
agent's create payload carried ``runtime_type`` and the image reference but no
version label at all. The label is the revision's own ``runtime_version``, so
it travels on every create, like ``restore_on_boot``.
"""

from __future__ import annotations

from typing import Any

import pytest
from fastapi.testclient import TestClient

from tensorstead.adapters.runtimes.tensorfold import TensorFoldAdapter
from tests.fakes.node_agent import FakeNodeAgent
from tests.helpers import build_test_coordinator, poll_operation

pytestmark = pytest.mark.contract

_AUTH = {"Authorization": "Bearer test"}


def _register(client: TestClient, name: str, endpoint: str) -> str:
    resp = client.post("/v1/nodes", json={"name": name, "agent_endpoint": endpoint}, headers=_AUTH)
    assert resp.status_code == 201
    return str(resp.json()["id"])


def _deployment(runtime_version: str, *, two_nodes: bool = False) -> tuple[TestClient, Any, str]:
    app, _ = build_test_coordinator()
    app.state.runtime_adapters["tensorfold"] = TensorFoldAdapter()
    client = TestClient(app)
    node_client = app.state.node_client
    nodes = [_register(client, "spark-01", "https://10.0.0.11:8443")]
    if two_nodes:
        nodes.append(_register(client, "spark-02", "https://10.0.0.12:8443"))
    for node in nodes:
        node_client.agents[node] = FakeNodeAgent()
    resp = client.post(
        "/v1/models:acquire",
        json={
            "source_id": "huggingface",
            "source_model_id": "org/model",
            "revision": "e1f2a3b",
            "nodes": nodes,
        },
        headers=_AUTH,
    )
    poll_operation(client, resp.json()["operation_id"])
    model_id = client.get("/v1/models", headers=_AUTH).json()[0]["id"]
    created = client.post(
        "/v1/deployments",
        json={
            "name": "versioned",
            "model_id": model_id,
            "runtime_type": "tensorfold",
            "runtime_version": runtime_version,
            "image_reference": "local/tensorfold:1.5.0-cuda13.4-nccl2.32.3",
            "runtime_config": {"distributed_interface": "enP2p1s0f0np0"},
            "participating_nodes": nodes,
            "endpoint": "10.0.0.11:8000",
        },
        headers=_AUTH,
    )
    assert created.status_code == 202, created.text
    dep_id = client.get("/v1/deployments", headers=_AUTH).json()[0]["declared"]["id"]
    return client, node_client, dep_id


def test_every_create_carries_the_declared_runtime_version() -> None:
    client, node_client, dep_id = _deployment("1.5.0")

    resp = client.post(f"/v1/deployments/{dep_id}:start", headers=_AUTH)

    assert resp.status_code in (200, 202), resp.text
    sent = [payload.get("runtime_version") for _node, payload in node_client.create_payloads]
    assert sent == ["1.5.0"] * len(sent) and sent, sent


def test_a_restart_carries_it_too() -> None:
    client, node_client, dep_id = _deployment("1.3.3")
    assert client.post(f"/v1/deployments/{dep_id}:start", headers=_AUTH).status_code in (200, 202)
    node_client.create_payloads.clear()

    assert client.post(f"/v1/deployments/{dep_id}:restart", headers=_AUTH).status_code in (
        200,
        202,
    )
    sent = [payload.get("runtime_version") for _node, payload in node_client.create_payloads]
    assert sent == ["1.3.3"] * len(sent) and sent, sent


def test_an_unparseable_label_is_sent_as_declared_not_replaced() -> None:
    """A label like ``latest`` reaches the agent unchanged; the adapter treats
    anything it cannot parse as "keep the earlier form" rather than guessing."""
    client, node_client, dep_id = _deployment("latest")

    assert client.post(f"/v1/deployments/{dep_id}:start", headers=_AUTH).status_code in (200, 202)
    sent = [payload.get("runtime_version") for _node, payload in node_client.create_payloads]
    assert sent == ["latest"] * len(sent) and sent, sent


def test_restart_checks_live_contract_before_stopping() -> None:
    client, node_client, dep_id = _deployment("1.3.3")
    assert client.post(f"/v1/deployments/{dep_id}:start", headers=_AUTH).status_code == 202
    agent = next(iter(node_client.agents.values()))
    agent.contract_version = "1.15"
    node_client.create_payloads.clear()

    refused = client.post(f"/v1/deployments/{dep_id}:restart", headers=_AUTH)

    assert refused.status_code == 409, refused.text
    assert refused.json()["code"] == "operation_unsupported_by_agent"
    assert not node_client.stops
    assert not node_client.create_payloads


def test_restart_checks_rank_key_before_stopping_the_group(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, node_client, dep_id = _deployment("1.4.1", two_nodes=True)
    assert client.post(f"/v1/deployments/{dep_id}:start", headers=_AUTH).status_code == 202
    changed = client.patch(
        f"/v1/deployments/{dep_id}", json={"runtime_version": "1.5.0"}, headers=_AUTH
    )
    assert changed.status_code == 200, changed.text
    node_client.create_payloads.clear()

    refused = client.post(f"/v1/deployments/{dep_id}:restart", headers=_AUTH)

    assert refused.status_code == 422, refused.text
    assert refused.json()["code"] == "tensorfold_rank_secret_unavailable"
    assert not node_client.stops
    assert not node_client.create_payloads

    get_info = node_client.get_info
    monkeypatch.setattr(
        node_client,
        "get_info",
        lambda node: {**get_info(node), "tensorfold_rank_secret_ready": True},
    )
    restarted = client.post(f"/v1/deployments/{dep_id}:restart", headers=_AUTH)

    assert restarted.status_code == 202, restarted.text
    assert len(node_client.stops) == 2
    assert [payload["runtime_version"] for _, payload in node_client.create_payloads] == [
        "1.5.0",
        "1.5.0",
    ]
