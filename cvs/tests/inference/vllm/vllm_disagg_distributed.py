'''Disaggregated prefill/decode vLLM benchmark suite.

The orchestrator hosts split in two: the first `server_params.prefill_nnodes`
hosts (half of them when it is null) serve the prefill instance and the rest
serve the decode instance. A proxy on the first prefill host takes the client
requests, runs each prompt on the prefill instance and hands the KV cache to the
decode instance over the `server_params.kv_connector` connector.

Run:
  cvs run vllm_disagg_distributed \\
    --cluster_file cvs/input/cluster_file/cluster_container.json \\
    --config_file cvs/input/config_file/inference/vllm/mi3xx_vllm_deepseek-r1-0528_fp8_disaggregated.json

Tests performed (in order):
1. test_launch_container          - Launch the vLLM container on every node
2. test_setup_sshd                - Always skipped; vLLM needs no in-container sshd
3. test_support_matrix_gate       - Stop on a framework/model the GPU arch or ROCm does not support
4. test_wide_ep_mori              - MoRI all2all backend or MoRIIOConnector only: check every node's container can
                                    import mori, and stop the run if one cannot
5. test_discover_topology         - Check each role's GPUs per node and resolve the IB HCAs across nodes
6. test_model_fetch               - Verify every node's model cache has weights
7. test_launch_prefill_servers    - Launch the prefill instance on the prefill hosts
8. test_launch_decode_servers     - Launch the decode instance on the decode hosts
9. test_poll_for_server_ready     - Wait for both instances to answer
10. test_launch_proxy_router      - Launch the proxy on the first prefill host
11. test_openai_compatible_smoke  - The OpenAI-compatible API answers through the proxy
12. test_vllm_inference[cell]     - Benchmark one sweep cell through the proxy and verify its metrics
13. test_accuracy_eval[task]      - lm-eval accuracy tasks, if configured
14. test_print_results_table      - Console summary table
15. test_teardown                 - Tear the containers down

The launch stages start the servers of the first cell; later cells reuse them
while their server signature matches and restart all three otherwise. Cells are
parametrized from the config's `runs`; the shared stage logic lives in _common.py.
'''

from cvs.lib.inference.utils import inference_suite_lifecycle
from cvs.tests.inference.vllm import _common, _shared
from cvs.tests.inference.vllm._common import pytest_generate_tests  # noqa: F401


def test_launch_container(orch, vllm_targets, lifecycle, request):
    """Launch the vLLM container on every node and verify it is running."""
    return _common.launch_container(orch, vllm_targets, lifecycle, request)


def test_setup_sshd():
    """Skipped: vLLM uses host-network NCCL and gloo rather than in-container sshd."""
    return _common.setup_sshd()


def test_support_matrix_gate(orch, variant_config, lifecycle, request):
    """Stop the run if this framework/model is unsupported on the detected GPU
    arch or ROCm version (CVS_SUPPORT_MATRIX_GATE controls enforcement)."""
    return _common.support_matrix_gate(orch, variant_config, lifecycle, request)


def test_wide_ep_mori(orch, variant_config, lifecycle, request):
    """With a MoRI all2all backend or the MoRIIOConnector KV connector, check every node's container can import mori."""
    return _common.wide_ep_mori(orch, variant_config, lifecycle, request)


def test_discover_topology(orch, variant_config, vllm_targets, lifecycle, request):
    """Check every role's hosts show the GPUs the instance needs, and discover the IB HCAs across all hosts."""
    return _common.discover_topology(orch, variant_config, vllm_targets, lifecycle, request)


def test_model_fetch(orch, variant_config, lifecycle, request):
    """Verify the mounted model cache holds weights on every node."""
    return _common.model_fetch(orch, variant_config, lifecycle, request)


def test_launch_prefill_servers(orch, variant_config, vllm_targets, lifecycle, request):
    """Launch the prefill instance of the first sweep cell on the prefill hosts.

    ``vllm_targets`` is requested so the topology is resolved and bound to ``variant_config``
    before the launch, even when this stage runs alone; the value itself is not used here.
    """
    return _common.launch_prefill_servers(orch, variant_config, lifecycle, request)


def test_launch_decode_servers(lifecycle, request):
    """Launch the decode instance on the decode hosts."""
    return _common.launch_decode_servers(lifecycle, request)


def test_poll_for_server_ready(orch, lifecycle, request):
    """Wait for the prefill and decode instances to answer."""
    return _common.poll_for_server_ready(orch, lifecycle, request)


def test_launch_proxy_router(lifecycle, request):
    """Launch the proxy on the first prefill host and wait until it is healthy."""
    return _common.launch_proxy_router(lifecycle, request)


def test_openai_compatible_smoke(lifecycle, request):
    """Check the OpenAI-compatible endpoints answer through the live proxy."""
    return _common.disagg_openai_smoke(lifecycle, request)


def test_vllm_inference(orch, variant_config, vllm_targets, run, inf_res_dict, lifecycle, request, subtests):
    """Benchmark one sweep cell through the proxy, then report its metrics and verify enforced thresholds as subtests."""
    return _common.vllm_inference(orch, variant_config, vllm_targets, run, inf_res_dict, lifecycle, request, subtests)


def test_accuracy_eval(orch, variant_config, accuracy_task, lifecycle, request):
    """Run one configured lm-eval accuracy task against the live proxy."""
    return inference_suite_lifecycle.test_accuracy_eval(orch, variant_config, accuracy_task, lifecycle, request)


def test_print_results_table(inf_res_dict):
    """Log the per-cell results table."""
    return _shared.print_results_table(inf_res_dict)


def test_teardown(orch, lifecycle, request):
    """Tear the containers down and verify they are gone."""
    return _common.teardown(orch, lifecycle, request)
