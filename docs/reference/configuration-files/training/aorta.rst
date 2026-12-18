.. meta::
  :description: Configure Aorta benchmark JSON variants and performance thresholds
  :keywords: Aorta, ROCm, RCCL, benchmark, CVS

Aorta benchmark configuration file for Cluster Validation Suite (CVS)
=====================================================================

Aorta uses JSON variants in |cvs-input-config-file-benchmark-aorta|_:

* ``mi3xx_aorta_profile_overlap_2gpu_single.json``
* ``mi3xx_aorta_profile_overlap_2gpu_distributed.json``
* ``mi3xx_aorta_profile_overlap_2gpu_threshold.json``

The variants preserve the short profiling workload from the previous sample: the base file
is ``config/profile_overlap_2gpu.yaml``, with ``training.max_steps=15`` and
``profiling.active=6``. Set the GPU count explicitly and adapt the base YAML for the intended
node count. All ``<changeme>`` values must be replaced before launch.

Paths and containers
--------------------

The shared loader resolves ``{user-id}`` from the cluster username, references within
``paths`` such as ``{shared_fs}``, and cross-block references such as ``{paths.shared_fs}``.
Unresolved placeholders fail configuration loading. The previous ``{home}``, ``{user}``,
``{home-mount-dir}`` and ``{node-dir-name}`` Aorta placeholders should be replaced by explicit
paths or the shared loader's supported references.

.. list-table:: 
   :header-rows: 1
   :widths: 30 70

   * - Field
     - Meaning
   * - ``aorta_path``
     - Absolute repository directory on each cluster host. It need not exist on the CVS machine.
   * - ``container_mount_path``
     - Repository path inside the container; default ``/mnt``. Declare the corresponding writable host/container volume explicitly.
   * - ``aorta_auto_clone``, ``aorta_clone_url``
     - Clone a missing repository on every host before container launch when enabled. A URL and host ``git`` installation are required.
   * - ``container``
     - Shared container schema: ``name``, ``image``, ``lifetime``, ``runtime: {name, args}``, and string-valued ``env``.
   * - ``container.runtime.args``
     - Devices, volumes, network, IPC, privileges, capabilities, groups, security options and ulimits. The sample uses ``network: host`` and ``ipc: host``.
   * - ``container.lifetime``
     - ``per_run`` launches and removes containers; ``persistent`` keeps them; ``no_launch`` attaches to containers already running.
   * - ``paths`` and ``model``
     - Shared schema fields. Aorta does not use ``models_dir`` or ``hf_token_file`` to download models; ``model.remote`` must be zero. ``hf_token_file`` ships as ``/home/{user-id}/.hf_token`` only because the schema requires it; Aorta never reads the file, so you can leave it as shipped.
   * - ``output_dir``
     - Local CVS output root on the machine running CVS; default ``aorta_results``. A relative path resolves against the ``cvs run`` working directory. Each invocation gets a unique run subdirectory.

Use storage writable by the container user. Root-squashed NFS might prevent root containers
from writing output. The suite restores repository ownership to each host's login user
before delegating container teardown to the orchestrator.
At launch, CVS also resolves each host's numeric ``render`` group ID and adds the
discovered IDs to the containers so GPU device access does not depend on the image's
group-name mapping.

Workload and launch
-------------------

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Field
     - Meaning
   * - ``base_config``
     - Aorta YAML path relative to the repository.
   * - ``experiment_script``
     - Script-mode launcher. Receives the config path followed by one ``--override`` group.
       When ``training_overrides`` is non-empty, the config path is a run-local copy of
       ``base_config`` with the overrides applied
       (``<container_mount_path>/.cvs-aorta/<run-id>/node_0/<base name>``). Launchers that
       read only the YAML path, such as Aorta's ``scripts/launch_rocm.sh``, still honour the overrides.
       Runs with ``MASTER_ADDR``, ``MASTER_PORT``, ``NODE_RANK`` and ``NPROC`` (ranks per node) exported.
   * - ``build_script``, ``skip_rccl_build``
     - Optional RCCL build script and skip gate. The sample skips the build and uses container-native RCCL.
   * - ``rccl``
     - ``clone_url``, ``branch``, ``build_path``. Exposed to scripts through ``RCCL_CLONE_URL``, ``RCCL_BRANCH``, and ``rccl_path``; the build script must consume its checkout/build settings.
   * - ``training_overrides``
     - Dotted-key settings. Torchrun mode forwards them after one ``--override`` argument to
       ``train.py``. Script mode also writes them into the run-local YAML, keeping JSON value
       types. Keys missing from the base YAML are added with a warning. A key whose path
       crosses a non-mapping value fails the benchmark stage. The applied YAML is saved as
       ``effective_config.yaml`` in the run output directory.
   * - ``gpus_per_node``
     - Required positive GPU count used per node. Sets the ranks launched per node unless ``multi_node.nproc_per_node`` is set: exported as ``NPROC`` to ``experiment_script`` (read by Aorta's ``launch_rocm.sh``) and passed as torchrun ``--nproc_per_node``. Also used to aggregate metrics. A configured ``NPROC`` is replaced, with a warning. Both launch modes fail before the container starts when ``ROCR_VISIBLE_DEVICES``, ``HIP_VISIBLE_DEVICES`` or ``CUDA_VISIBLE_DEVICES`` in ``container.runtime.args.env``, ``container.env`` or ``multi_node.extra_env`` leave fewer GPUs than ranks per node. After the containers start, the launch stage counts the GPUs PyTorch sees in each container with those variables and fails when a node sees fewer than ranks per node. If the container has no ``python3`` with ``torch``, CVS logs that it could not verify visibility and continues.
   * - ``timeout_seconds``
     - Positive bound for each build, benchmark or analysis phase; default 3600 seconds.
   * - ``multi_node.master_launch_mode``
     - ``auto`` selects script mode for one node and torchrun for multiple nodes. Explicit ``script`` requires one node; explicit ``torchrun`` also works with one node.
   * - ``multi_node.nproc_per_node``
     - Ranks per node in both launch modes. Omit or use zero to select ``gpus_per_node``.
   * - ``multi_node.master_addr``
     - Optional rendezvous address, exported as ``MASTER_ADDR`` in both launch modes. Default: first node's ``vpc_ip``, then its node identifier.
   * - ``multi_node.master_port``
     - Rendezvous port in 1024..65535 in both launch modes. Omit or use zero to probe an available port on the first node; the head container needs ``python3`` for this probe. The selected port is reused for this run.
   * - ``multi_node.train_script``
     - Training entry point relative to the repository; default ``train.py``.
   * - ``multi_node.extra_torchrun_args``, ``extra_train_args``
     - Additional shell argument fragments, preserving the previous launcher convention.
   * - ``multi_node.extra_env``
     - Environment overrides, including cluster-specific ``NCCL_SOCKET_IFNAME``, ``GLOO_SOCKET_IFNAME`` and ``NCCL_IB_HCA``. Set the socket interfaces to the data-plane interface that carries the rendezvous address; otherwise NCCL or Gloo can pick an unreachable interface and ranks hang after initialising.
   * - ``multi_node.collect_traces``
     - Default true: gather all node traces in torchrun mode. False: collect only the head's newest tree; use true for complete distributed metrics.

Aorta's ``scripts/launch_rocm.sh`` reads only its first argument (``$1``). To honour
``--override`` itself, it would need to forward ``"${@:2}"`` to ``train.py``. That change
is in the Aorta repository, outside CVS.

Environment values move from the old ``environment`` block to ``container.env``.
``TENSILE_STREAMK_MAX_CUS`` defaults to 256 minus ``NCCL_MAX_NCHANNELS``. The launch environment
prepends the RCCL build and ROCm library paths unless ``LD_LIBRARY_PATH`` is explicitly set.
The benchmark requires passwordless ``sudo dmesg`` on every node for the bounded kernel-error scan.

Analysis and thresholds
-----------------------

``analysis.enable_tracelens`` enables the configured ``tracelens_script``;
``analysis.enable_gemm_analysis`` enables ``gemm_script``. Both scripts run in the head
container against its original output tree. ``analysis.skip_if_exists`` permits reuse of an
existing ``tracelens_analysis`` directory. Analysis failures are warnings; raw traces remain
available. Multi-node metrics always come from raw traces from the collected nodes.

``threshold_json`` points to a sibling JSON file with an ``expected_results`` block:

.. code-block:: json

   {
     "expected_results": {
       "max_avg_iteration_ms": 12000,
       "min_compute_ratio": 0.01,
       "min_overlap_ratio": 0.0,
       "max_time_variance_ratio": 0.5
     }
   }

These starting thresholds come from the previous gfx942 sample. Calibrate them for the
selected hardware and workload. Ratios are in 0..1; time and variance limits are non-negative.
With ``enforce_thresholds: true`` at least one non-null threshold is required. False records
metrics without threshold assertions. Unknown threshold names are rejected.

Migration and backend support
-----------------------------

Replace the former YAML runner configuration with a JSON variant plus threshold file. Move
Docker settings under ``container``, environment values under ``container.env``, and
``expected_results`` into the threshold file. Set ``shm_size`` under
``container.runtime.args`` (restored to match the legacy runner's 17G default); ``ipc: host``
is also available if needed. Run ``cvs run aorta_single`` or ``cvs run aorta_distributed``
with the matching node count.

Artifacts now live under the local ``output_dir/<run-id>/``. The distributed parser layout
remains ``combined_traces/node_<rank>/<original-output>/torch_profiler/``. The suite excludes
stale profiler files using each node's benchmark-start timestamp and preserves surviving
artifacts after execution failures.

Runtime and transport support comes from the shared orchestrator. The Enroot runtime in
this checkout is not implemented; this migration does not add that backend.


.. |cvs-input-config-file-benchmark-aorta| replace:: ``cvs/input/config_file/benchmark/aorta/``
.. _cvs-input-config-file-benchmark-aorta: https://github.com/ROCm/cvs/tree/release/cvs-0.4.0/cvs/input/config_file/benchmark/aorta/
