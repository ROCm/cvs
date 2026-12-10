'''
Copyright 2025 Advanced Micro Devices, Inc.
All rights reserved.

PyTorch Vision Multi-Node Training Validation Suite.

Tests performed (in order):
1. test_stage_dataset                 - Stage the dataset onto every node (training.dataset_staging)
2. test_launch_container              - Launch the training container on every node
3. test_support_matrix_gate           - Stop if a sweep's model or precision is unsupported on this GPU/ROCm
4. test_verify_environment            - Verify GPUs, Python modules and RDMA devices per node
5. test_real_data_smoke[sweep]        - rocAL smoke profiles only: short real-data run
6. test_training[sweep]               - Run one training sweep across all nodes
7. test_rocal_overhead_comparisons    - Require the rocAL CPU/GPU and augmentation baselines
8. test_metric[sweep]                 - Validate every metric against its threshold
9. test_loss_curve[sweep]             - Render the loss curve and check it decreases
10. test_convergence[sweep]            - Steps/time to the configured accuracy target
11. test_print_results_table          - Console tables + metric-results HTML
12. test_teardown                     - Tear the containers down

This is the MULTI-NODE variant. The config must set
``training.distributed: true`` and the cluster file must contain two or more
nodes. torchrun is launched once per node with its own ``--node-rank``, using
the first cluster host as the rendezvous endpoint on
``training.master_port``; the dataset path must therefore resolve identically
on every node. ``paths.log_dir`` must be on a filesystem every node shares:
each node reads rank zero's result artifact from it, and the metric stage fails
a sweep whose nodes report different readings.

Before training, every node opens each RDMA device ``NCCL_IB_HCA`` lists.
``training.host_libibverbs`` optionally replaces the image's libibverbs with the
host's copy first, for fabrics whose kernel driver needs a newer library.

Scaling efficiency and accuracy scale parity are computed only when the config
gives a reference (``scaling_baseline``); the shipped smoke configs record them
without one.

Sweeps are parametrized in conftest.py from the config's
``enabled_sweep_list``; the shared stage logic lives in _common.py, so a
sweep executes identical code in both variants and differs only in topology.

Example usage:
  cvs run pytorch_vision_distributed --cluster_file <2n_cluster>.json \
      --config_file <mi325x_pytorch_vision_resnet50_distributed_smoke_config.json> \
      --html log_dir/<out>.html --self-contained-html --capture=tee-sys
'''

from cvs.tests.training.pytorch_vision import _common


def test_stage_dataset(orch, variant_config, lifecycle, request):
    """Copy the dataset volume onto local storage when training.dataset_staging
    is enabled, reusing a verified copy from an earlier run."""
    return _common.stage_dataset(orch, variant_config, lifecycle, request)


def test_launch_container(orch, lifecycle, request):
    """Launch and verify the training container on every cluster node."""
    return _common.launch_container(orch, lifecycle, request)


def test_support_matrix_gate(orch, variant_config, lifecycle, request):
    """Stop the run if a sweep's model or precision is unsupported on the detected
    GPU arch or ROCm version (CVS_SUPPORT_MATRIX_GATE controls enforcement)."""
    return _common.support_matrix_gate(orch, variant_config, lifecycle, request)


def test_verify_environment(orch, variant_config, lifecycle, request):
    """Verify torch, torchvision, HIP, visible GPU count, and GPU architecture
    on every node; a mismatch on any host fails the run."""
    return _common.verify_environment(orch, variant_config, lifecycle, request)


def test_real_data_smoke(  # noqa: PLR0913
    orch, variant_config, sweep_name, training_results, loss_series, lifecycle, request
):
    """rocAL smoke profiles only: prove real data flows end to end across
    nodes before any longer profile is trusted. Skipped outside
    ``run_mode=smoke``."""
    return _common.real_data_smoke(orch, variant_config, sweep_name, training_results, loss_series, lifecycle, request)


def test_training(  # noqa: PLR0913
    orch, variant_config, sweep_name, training_results, loss_series, lifecycle, request
):
    """Run one full training sweep across all nodes, then parse its metrics.

    Each node receives its own ``--node-rank``; rank zero owns the result
    artifact. A failure is isolated to this sweep's row.
    """
    return _common.training(orch, variant_config, sweep_name, training_results, loss_series, lifecycle, request)


def test_rocal_overhead_comparisons(variant_config, training_results):
    """Fail if a heavy-augmentation or CPU-decode sweep has no matching
    GPU-standard baseline to compare against."""
    return _common.rocal_overhead_comparisons(variant_config, training_results)


def test_metric(sweep_name, variant_config, training_results, metric_rows, lifecycle, request):
    """One row per sweep: check every metric against the sweep's threshold cell and
    record each verdict (PASS / FAIL / RECORD / skip) in a collapsible panel."""
    return _common.metric(sweep_name, variant_config, training_results, metric_rows, lifecycle, request)


def test_loss_curve(  # noqa: PLR0913
    sweep_name, variant_config, training_results, loss_series, lifecycle, request
):
    """Render a per-sweep loss PNG and fail if the curve is not decreasing."""
    return _common.loss_curve(sweep_name, variant_config, training_results, loss_series, lifecycle, request)


def test_convergence(sweep_name, variant_config, training_results):
    """Assert the configured accuracy target was reached, recording the step
    and wall-clock time it took."""
    return _common.convergence(sweep_name, variant_config, training_results)


def test_print_results_table(variant_config, training_results, metric_rows, train_res_dict, loss_series, request):
    """Log the per-sweep result table, write metric-results HTML, and fill
    the Run Deck's flat ``train_res_dict``."""
    return _common.print_results_table(
        variant_config, training_results, metric_rows, train_res_dict, loss_series, request
    )


def test_teardown(orch, variant_config, lifecycle, request):
    """Tear the containers down and verify they are gone on every node."""
    return _common.teardown(orch, variant_config, lifecycle, request)
