"""Tests for head nodes started without a raylet (`ray start --head --no-raylet`)."""

import os
import subprocess
import sys

import pytest

import ray
import ray._private.node
import ray._private.ray_constants as ray_constants
from ray._private.parameter import RayParams


@pytest.fixture
def head_node_without_raylet(ray_start_cluster):
    """A cluster whose head node runs no raylet."""
    cluster = ray_start_cluster
    # A `dashboard_port` of None makes the dashboard pick a free port, as the
    # cluster fixtures do, so that concurrent tests don't conflict.
    cluster.add_node(no_raylet=True, dashboard_port=None)
    yield cluster


def test_no_raylet_is_head_node_only():
    ray_params = RayParams(no_raylet=True, gcs_address="127.0.0.1:6379")
    with pytest.raises(ValueError, match="only be set on the head node"):
        ray._private.node.Node(
            ray_params, head=False, shutdown_at_exit=False, spawn_reaper=False
        )


def test_no_raylet_cli_flag_is_head_node_only():
    result = subprocess.run(
        ["ray", "start", "--address=127.0.0.1:6379", "--no-raylet"],
        capture_output=True,
        text=True,
        # `ray start --address` aborts early on Windows and OSX otherwise.
        env={**os.environ, ray_constants.ENABLE_RAY_CLUSTERS_ENV_VAR: "1"},
    )
    assert result.returncode != 0
    assert "--no-raylet" in result.stdout + result.stderr


@pytest.mark.parametrize(
    "call_ray_start",
    ["ray start --head --no-raylet --port 0"],
    indirect=True,
)
def test_cli_start_head_without_raylet(call_ray_start):
    gcs_client = ray._raylet.GcsClient(address=call_ray_start)

    assert gcs_client.get_all_node_info(timeout=30) == {}
    assert (
        gcs_client.internal_kv_get(
            ray_constants.KV_HEAD_NO_RAYLET_KEY, ray_constants.KV_NAMESPACE_SESSION
        )
        == b"1"
    )


def test_head_node_processes(head_node_without_raylet):
    """The head node runs the cluster-level services, but no raylet."""
    head_node = head_node_without_raylet.head_node

    assert ray_constants.PROCESS_TYPE_RAYLET not in head_node.all_processes
    assert ray_constants.PROCESS_TYPE_GCS_SERVER in head_node.all_processes
    assert ray_constants.PROCESS_TYPE_LOG_MONITOR in head_node.all_processes
    assert head_node.remaining_processes_alive()
    # Without a raylet, the head node doesn't register in the GCS node table.
    assert head_node_without_raylet.global_state._live_node_ids() == set()


def test_worker_node_joins_and_runs_tasks(head_node_without_raylet):
    """A worker node can join a cluster whose head node runs no raylet.

    The worker node picks up the head node's directories from the internal KV,
    since the head node has no entry in the GCS node table to read them from.
    """
    cluster = head_node_without_raylet
    worker_node = cluster.add_node(num_cpus=1)

    assert worker_node.get_temp_dir_path() == cluster.head_node.get_temp_dir_path()

    ray.init(address=cluster.address)

    # Only the worker node is part of the cluster.
    assert len(ray.nodes()) == 1
    assert ray.cluster_resources()["CPU"] == 1

    @ray.remote
    def get_node_id():
        return ray.get_runtime_context().get_node_id()

    assert ray.get(get_node_id.remote()) == worker_node.node_id


def test_head_node_dirs_published_to_kv(head_node_without_raylet):
    head_node = head_node_without_raylet.head_node
    gcs_client = head_node.get_gcs_client()

    def kv_get(key):
        return gcs_client.internal_kv_get(key, ray_constants.KV_NAMESPACE_SESSION)

    assert kv_get(ray_constants.KV_HEAD_TEMP_DIR_KEY).decode() == head_node.temp_dir
    assert (
        kv_get(ray_constants.KV_HEAD_SESSION_DIR_KEY).decode()
        == head_node.get_session_dir_path()
    )
    assert kv_get(ray_constants.KV_HEAD_NO_RAYLET_KEY) == b"1"


if __name__ == "__main__":
    sys.exit(pytest.main(["-sv", __file__]))
