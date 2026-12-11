.. meta::
  :description: Reference for the vLLM inference benchmark configuration in CVS, covering container setup, sweep cells, threshold files, accuracy tests, and multi-node execution.
  :keywords: CVS, vLLM, inference, ROCm, LLM, benchmark, GPU, AMD, threshold, multinode, accuracy, JSON, configuration

******************************************************************************
vLLM inference benchmark configuration file for Cluster Validation Suite (CVS)
******************************************************************************

The vLLM suites benchmark LLM serving throughput, latency, and accuracy on AMD Instinct GPUs. ``vllm_single`` runs on the first cluster host and ignores additional hosts. ``vllm_distributed`` uses every host in the cluster file. One host does not raise: ``resolve_vllm_topology`` returns an effective single-node topology, and ``vllm serve`` omits the multi-host flags. ``vllm_disagg_distributed`` splits the hosts into a prefill group and a decode group (see :ref:`vllm-disagg-reference`). Packaged distributed recipes are laid out for two hosts. Their threshold values are zeros, not measured pass/fail limits.

For a mapping-style ``node_dict``, "first cluster host" means the first JSON key
in insertion order. ``vllm_single`` scopes execution to that host and rewrites
``head_node_dict.mgmt_ip`` to match, even if the original head names another
node. Put the intended single-node target first in ``node_dict``.

Run it with:

.. code:: bash

  cvs run vllm_single --cluster_file <cluster.json> --config_file <config.json>

For a step-by-step walkthrough of a first run, see :doc:`/how-to/test-suites/inference/vllm`. This page is the schema and metric reference.

Lifecycle
=========

Each stage of the run is an independent test, so every stage becomes its own timed, pass/fail row in the HTML report. The suite pins this order explicitly rather than relying on definition order:

.. list-table::
   :widths: 1 3 6
   :header-rows: 1

   * - Order
     - Test
     - Purpose
   * - 0
     - ``test_launch_container``
     - Pull/load the image and start the container on every node.
   * - 1
     - ``test_support_matrix_gate``
     - Stop the run when the model is unsupported on the detected GPU architecture or ROCm version.
   * - 2
     - ``test_setup_sshd``
     - Always skipped for vLLM (see note below).
   * - 3
     - ``test_wide_ep_mori``, ``test_disagg_mori``
     - ``test_wide_ep_mori`` is in ``vllm_distributed`` only and ``test_disagg_mori`` in ``vllm_disagg_distributed`` only. Check that every node's container can import ``mori``. Skipped unless wide-EP uses a MoRI all-to-all backend or ``vllm_disagg_distributed`` sets ``server_params.kv_transfer_backend`` to ``mori``. See :ref:`vllm-wide-ep`.
   * - 4
     - ``test_discover_topology``
     - Resolve IB HCA devices on multi-host runs. With wide-EP on, check the GPU count on every node. ``vllm_disagg_distributed`` always checks the GPU count of each role's hosts.
   * - 5
     - ``test_model_fetch``
     - Stage model weights.
   * - 6
     - ``test_launch_prefill_servers``
     - ``vllm_disagg_distributed`` only. Launch the prefill instance for the first benchmark cell.
   * - 7
     - ``test_launch_decode_servers``
     - ``vllm_disagg_distributed`` only. Launch the decode instance.
   * - 8
     - ``test_poll_for_server_ready``
     - ``vllm_disagg_distributed`` only. Wait until both instances answer.
   * - 9
     - ``test_launch_proxy_router``
     - ``vllm_disagg_distributed`` only. Start the proxy on the first prefill host.
   * - 10
     - ``test_openai_compatible_smoke``
     - Short-lived server; verifies the OpenAI-compatible API answers. ``vllm_disagg_distributed`` checks the live proxy instead.
   * - 11
     - ``test_vllm_inference``
     - Run one benchmark cell (parametrized per sweep run) and verify its metrics; configured threshold gates are listed as subtests.
   * - 12
     - ``test_accuracy_eval``
     - lm-eval accuracy tasks, if any are configured.
   * - 13
     - ``test_print_results_table``
     - Console + report summary table.
   * - 14
     - ``test_teardown``
     - Stop the server and tear down the container.

.. note::

  ``test_setup_sshd`` always skips in this suite. The skip reason is ``vLLM uses host-network NCCL/gloo rather than in-container sshd``. A skipped row here is expected.

.. note::

  vLLM suite execution is serial and single-pass. Do not use xdist workers or
  ``pytest-repeat`` counts above one: later stages consume results collected
  earlier in the same pytest process.

If a stage fails, later stages are skipped rather than cascading into confusing downstream errors. The container is still torn down by a leak-guard even when a mid-sweep test fails.

.. _vllm-config-structure:

Configuration file structure
============================

A vLLM configuration file has these top-level keys:

.. list-table::
   :widths: 3 2 5
   :header-rows: 1

   * - Key
     - Required
     - Description
   * - ``enforce_thresholds``
     - no (default ``true``)
     - When ``false``, or without ``threshold_json``, metrics record and no threshold spec is asserted. Packaged Llama files set ``false``.
   * - ``threshold_json``
     - no
     - Path to the threshold file. See :ref:`vllm-threshold-file`.
   * - ``hf_id``
     - no
     - The model's Hugging Face repo ID, as ``org/name``, checked at load. It is not the weights path, which goes in ``server_params.model``.
   * - ``container``
     - yes
     - Container/Docker settings. See :ref:`vllm-container`.
   * - ``paths``
     - yes
     - Filesystem locations. See :ref:`vllm-paths`.
   * - ``server_params``
     - yes
     - Shared server fields; other ``vllm serve`` options go in ``engine_args``. See :ref:`vllm-roles`.
   * - ``benchmark_params``
     - yes
     - Shared client fields; other ``vllm bench serve`` options go in ``client_args``. See :ref:`vllm-params`.
   * - ``timeouts``
     - no
     - ``server_ready_s`` and ``client_s`` totals in seconds. See :ref:`vllm-timeouts`.
   * - ``sweeps``
     - yes
     - Canonical run-cell keys mapped to client options for that cell.
   * - ``runs``
     - yes
     - Nonempty ordered list of the sweep cells to execute.
   * - ``thresholds``
     - no
     - Per-cell pass/fail specs. See :ref:`vllm-thresholds`.
   * - ``accuracy``
     - no
     - ``lm_eval`` task selection. See :ref:`vllm-accuracy`.
   * - ``vllm``
     - no
     - ``distributed_executor_backend``, ``"mp"`` (default) or ``"ray"``. See :ref:`vllm-backends`.
   * - ``ib_hca_devices``, ``ib_netdev``
     - no
     - Fallbacks for ``container.env.NCCL_IB_HCA`` and the socket interfaces.

.. important::

  Every block **forbids unknown keys**. Other ``vllm serve`` options go in
  ``server_params.engine_args``, and other ``vllm bench serve`` options in
  ``benchmark_params.client_args`` or a sweep cell, all in snake case. CVS
  converts them to kebab-case CLI flags. ``null`` omits a flag, ``true`` emits
  a bare flag, scalars emit one value, lists emit one flag followed by values,
  and mappings emit compact JSON. ``false`` is rejected, except for the client
  options ``ignore_eos`` and ``trust_remote_code``; use an option's negative
  form for any other flag. Keys that start with ``_`` are comments and are
  ignored, except inside ``container.env``. In a threshold cell, only metric
  names starting with ``_comment`` or ``_example`` are comments. A ``<changeme>``
  left in any value fails config load, and the error names every such field.
  Shipped files mark each value to fill with a bare ``<changeme>``; for the
  volume entries, a ``_volumes_example`` sibling key shows sample values.

  A 0.3.0 vLLM config and its threshold file still load: CVS converts the old
  keys and logs one deprecation warning naming each of them.

Placeholder substitution
------------------------

Values are resolved in three passes, so later forms can reference earlier ones:

1. **Cluster placeholders** — ``{user-id}`` resolves to the cluster file ``username``, then ``$USER``, then ``root``. ``{user}``, ``{home}``, ``{home-mount-dir}``, ``{node-dir-name}``, and ``{run_dir}`` are replaced in the same pass.
2. **Self-reference within** ``paths`` — ``{shared_fs}`` expands to the already-resolved ``paths.shared_fs``.
3. **Cross-block** — ``{paths.models_dir}`` expands anywhere else in the file, such as in a volume mount.

.. code:: json

    {
      "paths": {
        "shared_fs": "/mnt/dtni/{user-id}",
        "models_dir": "{shared_fs}/models",
        "log_dir": "{shared_fs}/LOGS",
        "hf_token_file": "{shared_fs}/.cache/huggingface/token"
      },
      "container": {
        "runtime": {
          "args": {
            "volumes": ["{paths.models_dir}:/models"]
          }
        }
      }
    }

.. _vllm-backends:

Execution backends
==================

Three different things in this stack are called a "backend". They are unrelated, and confusing them is the most common configuration mistake.

.. list-table::
   :widths: 3 2 5
   :header-rows: 1

   * - Setting
     - Values
     - What it selects
   * - ``vllm.distributed_executor_backend``
     - ``"mp"`` (default), ``"ray"``
     - How vLLM distributes the model across nodes. This is the multinode setting.
   * - ``container.runtime.name``
     - ``"docker"``
     - The container runtime.
   * - Cluster file ``orchestrator``
     - ``"baremetal"``, ``"container"``
     - Whether CVS runs commands on the host or inside a container. See :doc:`/reference/cluster/cluster-file`.

.. warning::

  The vLLM schema accepts only ``container.runtime.name`` ``"docker"``. ``enroot`` and podman are rejected at config load, before ``test_launch_container``.

Distributed executor: mp and ray
--------------------------------

Multinode runs support **two** executor backends. ``mp`` is the default and requires no configuration key at all.

**mp (default).** Used when ``vllm.distributed_executor_backend`` is absent or ``"mp"``. On two or more hosts the suite injects the full distributed block into each rank's ``vllm serve`` command:

.. code:: bash

  vllm serve <model> --tensor-parallel-size <tp> --port <port> \
    --node-rank <rank> --master-addr <addr> --master-port <port> \
    --nnodes <n> --pipeline-parallel-size <pp> \
    --distributed-executor-backend mp

Every rank above 0 additionally gets ``--headless``. Two or more hosts on this path **require pipeline parallelism** (``server_params.pp`` greater than 1). One host does not: the serve command stays single-node, and ``--pipeline-parallel-size`` is added only when that size is greater than 1. ``--distributed-executor-backend`` is not passed on one host.

**ray (opt-in).** Selected by setting ``vllm.distributed_executor_backend`` to the exact lowercase string ``"ray"``. Other values are configuration errors. On two or more hosts, Ray takes a different route:

1. Bootstrap the cluster head: ``ray start --head --port=<master_port>``
2. Bootstrap each worker: ``ray start --address=<cluster-head>:<master_port>``
3. Launch ``vllm serve`` on the **head node only** — workers run no serve process
4. On teardown, broadcast ``ray stop`` after the process kill

Under ray, none of the mp distributed flags are emitted. ``--pipeline-parallel-size`` is added only when ``server_params.pp`` is greater than 1.

.. note::

  Ray does not *enable* multinode — it **relaxes** the pipeline-parallelism requirement. With ray, ``server_params.pp`` of 1 is legal and is the expected configuration for pure tensor-parallel multinode serving. With mp, pipeline parallelism is mandatory.

Because only the head node serves under ray, worker ranks produce no per-rank server log. That is expected.

Topology validation rules
-------------------------

These rules are enforced when the configuration file loads, before anything starts:

.. list-table::
   :widths: 4 6
   :header-rows: 1

   * - Condition
     - Rule
   * - two or more cluster hosts, backend is not ray
     - ``server_params.pp`` **must** be greater than 1, unless wide-EP is on
   * - two or more cluster hosts, backend is ray
     - ``server_params.pp`` of 1 is valid
   * - two or more cluster hosts, wide-EP (``server_params.dp`` greater than 1)
     - ``server_params.pp`` of 1 is valid, and required. See :ref:`vllm-wide-ep`.
   * - two or more cluster hosts, either backend
     - ``container.env.NCCL_SOCKET_IFNAME`` is **required**

One host never hits these rules. ``resolve_vllm_topology`` returns mode ``single`` and does not raise. The exact multi-host errors are:

.. code:: text

  vllm_distributed requires server_params.pp>1 unless vllm.distributed_executor_backend=ray
  vllm_distributed requires container.env.NCCL_SOCKET_IFNAME on multi-host clusters

A top-level ``ib_netdev`` also satisfies the socket-interface check. If ``container.env`` sets any of ``NCCL_SOCKET_IFNAME``, ``GLOO_SOCKET_IFNAME``, or ``TP_SOCKET_IFNAME``, it must set all three, and none of them can be empty.

.. _vllm-wide-ep:

Wide expert parallelism (wide-EP)
---------------------------------

Wide-EP serves a mixture-of-experts model as ``server_params.dp`` data-parallel ranks with expert parallelism across all of them. It is on when ``server_params.ep`` is ``true`` and ``server_params.dp`` is greater than 1. These rules are checked when the configuration loads:

.. list-table::
   :widths: 4 6
   :header-rows: 1

   * - Rule
     - Error when broken
   * - ``ep`` is ``true``
     - ``server_params.dp > 1 requires server_params.ep=true``
   * - ``pp`` is 1 and ``vllm.distributed_executor_backend`` is ``"mp"``
     - ``server_params.dp > 1 requires server_params.pp=1 and vllm.distributed_executor_backend=mp``
   * - ``tp`` is a multiple of ``dp``
     - ``tp must be a multiple of dp``

With wide-EP on, ``tp`` is the total GPU count of the group across all hosts, and the cell keys use ``tp``. Each of the ``dp`` ranks runs ``tp`` ÷ ``dp`` GPUs, so ``tp`` 16 and ``dp`` 16 is one GPU per rank. CVS passes ``tp`` ÷ ``dp`` as ``--tensor-parallel-size`` and adds ``--enable-expert-parallel`` and ``--data-parallel-size``. On two or more hosts it adds ``--data-parallel-size-local`` (``dp`` divided by the host count), ``--data-parallel-address`` (the cluster head), and ``--data-parallel-rpc-port`` (``master_port``). Every host above the first also gets ``--data-parallel-start-rank`` and ``--headless``. The mp ``--node-rank``, ``--master-addr``, and ``--nnodes`` flags are not emitted. Set ``dp`` to a multiple of the host count.

``ep`` with ``dp`` 1 adds only ``--enable-expert-parallel``. That is not wide-EP, and ``test_wide_ep_mori`` skips.

MoRI check
~~~~~~~~~~

``test_wide_ep_mori`` runs after the container starts and before topology discovery. Inside the container on every node, it runs ``import mori`` from ``/``. It installs nothing.

The stage fails when a node cannot import ``mori``, and the later stages are skipped, so the servers are never launched. The failure names the node and what needs ``mori``, and says the image must ship the ``amd_mori`` package. The check runs when either of these applies; otherwise the stage skips:

- wide-EP is on in ``vllm_distributed`` or ``vllm_disagg_distributed`` and ``engine_args.all2all_backend`` is a MoRI backend, such as ``mori_high_throughput``;
- ``vllm_disagg_distributed`` has ``server_params.kv_transfer_backend`` set to ``mori`` (``MoRIIOConnector``), with or without wide-EP.

Use an image that ships ``amd_mori``.

``vllm_single`` accepts the same wide-EP settings and runs the GPU check in ``test_discover_topology``, but it has no ``test_wide_ep_mori`` stage. A one-host run that uses the MoRI backend is therefore not checked for ``mori`` before the server starts.

The packaged ``mi3xx_vllm_deepseek-v4-flash_base_distributed.json`` runs wide-EP on two eight-GPU hosts: ``tp`` 16, ``dp`` 16, ``ep`` true, and ``all2all_backend`` ``mori_high_throughput`` in ``engine_args``. Its threshold file is ``mi325x_vllm_deepseek-v4-flash_base_distributed_threshold.json``.

Multinode prerequisites
-----------------------

Beyond the validation rules, a multinode run needs:

- ``server_params.master_port`` — default ``29501``; CVS derives the head address from the cluster.
- ``container.env.NCCL_IB_HCA`` — the comma-separated RDMA HCA names available on every node. The packaged MI3xx configurations set ``rdma0`` through ``rdma7``.
- ``container.env.NCCL_SOCKET_IFNAME`` — the Linux netdev associated with the selected RNICs.
- ``container.env.GLOO_SOCKET_IFNAME`` and ``TP_SOCKET_IFNAME`` — generally the frontend/control-plane interface.
- ``container.env.NCCL_IB_GID_INDEX`` — the index for the intended RoCE/IB fabric. Use ``show_gids`` inside the container and choose an entry available on every selected HCA and node. If that command is unavailable, inspect ``ibv_devinfo -v`` and ``/sys/class/infiniband/<hca>/ports/<port>/gid_attrs/``.

With wide-EP on, ``test_discover_topology`` also runs on one host and checks GPUs. It counts them with ``torch.cuda.device_count()`` in the container. Each node must have ``tp`` divided by the host count, so a 16-GPU run on two hosts needs 8 per host. A short node fails with the count it saw.

On two or more hosts, ``test_discover_topology`` checks HCAs. It checks that every node has the same non-empty HCA list (``ibv_devinfo -l``, otherwise ``/sys/class/infiniband``) and that every requested ``NCCL_IB_HCA`` name is in that list. A missing name fails with ``ib_discovery preflight: requested HCA devices <missing> not found on <host>. Available: <devs>``. It does not check socket-interface names, the GID index, or link state. One host, including one-host ``vllm_distributed``, skips the HCA check. When ``NCCL_IB_HCA`` is set, discovery does not overwrite it. When it is unset, the discovered list is exported as ``NCCL_IB_HCA`` in the per-command env script.

.. _vllm-container:

Container and Docker configuration
==================================

The vLLM ``container`` block selects the image, the container name, the lifetime, ``container.env``, and a small set of ``docker run`` arguments. The container orchestrator adds further flags from its defaults and from the cluster file. Packaged MI3xx configurations leave Hugging Face hub access online. Their volume list includes both NIC families, labeled by ``_comment_bnxt_mount`` (Broadcom Thor2, ``libbnxt_re-rdmav34.so``) and ``_comment_ionic_mounts`` (AMD Pensando Ionic / AINIC: ``libionic.so``, ``libionic.so.1``, the versioned ``libionic.so.1.*`` soname, ``libionic-rdmav34.so``, and ``ionic.driver``). Replace the ``<changeme>`` entry for the versioned soname with the filename from ``readlink -f /usr/lib/x86_64-linux-gnu/libionic.so.1``, as ``_volumes_example`` shows, and delete the family that is not installed. ``docker run`` fails when a listed host path is missing.

.. code:: json

    {
      "container": {
        "lifetime": "per_run",
        "name": "vllm_llama33-70b_fp8_single_mi325x",
        "image": "<changeme>",
        "runtime": {
          "name": "docker",
          "args": {
            "network": "host",
            "ipc": "host",
            "privileged": true,
            "volumes": [
              "/home/{user-id}:/home/{user-id}",
              "<changeme>"
            ],
            "_volumes_example": ["/data/models:/models:ro"]
          }
        }
      }
    }

Container block keys
--------------------

``container`` accepts only these keys. Anything else, including ``image_tar``, is a validation error.

.. list-table::
   :widths: 3 2 5
   :header-rows: 1

   * - Key
     - Default
     - Description
   * - ``image``
     - none
     - Container image. **Required.** An empty string makes the orchestrator log ``Container image not specified in config`` and ``test_launch_container`` fails because ``setup_containers()`` returned false.
   * - ``name``
     - required
     - Container name. The orchestrator's ``<user>_<sanitized-image>`` fallback applies only when a container block reaches it without a name. The vLLM schema requires ``name``.
   * - ``lifetime``
     - ``"per_run"``
     - One of ``no_launch``, ``per_run``, ``persistent``.
   * - ``runtime.name``
     - ``"docker"``
     - The only value the vLLM schema accepts.
   * - ``runtime.args``
     - see below
     - The Docker keys under :ref:`vllm-runtime-args`. ``env`` is rejected.
   * - ``env``
     - ``{}``
     - Environment variables passed as ``docker run -e``. **On** ``container``, not under ``runtime.args``. ``HF_TOKEN`` and ``HUGGING_FACE_HUB_TOKEN`` are rejected in the vLLM file; set ``paths.hf_token_file`` instead. A token in the cluster file's ``container.env`` is passed to the container, and logs redact it.

``image_tar`` is not a field of this model; set it on the cluster file's ``container`` block. ``runtime.args`` keys such as ``registry``, ``shm_size``, and ``cap_add`` can be set in either file. CVS deep-merges the vLLM ``container`` block onto the cluster file's block and keeps cluster keys the vLLM file does not set. The orchestrator emits them: ``image_tar`` loads an image, ``registry`` logs in before a pull, ``shm_size`` becomes ``--shm-size``, and ``cap_add`` appends to the orchestrator's default capabilities. See :doc:`/reference/cluster/cluster-file` for the orchestrator container keys that page documents.

.. warning::

  Put ``env`` on ``container``. ``env`` under ``runtime.args`` is rejected at config load.

.. _vllm-runtime-args:

Runtime arguments
-----------------

``runtime.args`` accepts only the keys below. ``volumes``, ``devices``, ``network``, ``ipc`` and ``privileged`` come from the vLLM file or its schema defaults. ``shm_size``, ``cap_add`` and ``registry`` keep a cluster value when the vLLM file leaves them out. The orchestrator then appends its own mounts and devices; you cannot drop those defaults from the vLLM file.

.. list-table::
   :widths: 3 7
   :header-rows: 1

   * - Key
     - What the vLLM file may set
   * - ``volumes``
     - Bind mounts, ``host:container[:ro]``. The orchestrator also adds ``/home/$USER/.ssh:/host_ssh``.
   * - ``devices``
     - Extra ``--device`` paths, appended to the orchestrator defaults ``/dev/kfd``, ``/dev/dri``, and each ``/dev/infiniband/*`` node the host has. Packaged files list ``/dev/kfd`` and ``/dev/dri`` again; that appends a second copy, it does not replace the defaults.
   * - ``network``
     - ``--network``. Schema default ``host``.
   * - ``ipc``
     - ``--ipc``. Schema default ``host``.
   * - ``privileged``
     - ``--privileged`` when true. Schema default true.
   * - ``cap_add``, ``security_opt``, ``group_add``, ``ulimit``
     - Lists appended to the orchestrator's default capabilities, security options, groups, and ulimits.
   * - ``user``
     - ``--user``.
   * - ``shm_size``
     - ``--shm-size``.
   * - ``registry``
     - Registry login before a pull. See `Registry authentication`_.

The assembled command is:

.. code:: bash

  docker run -d --name <name> <args> <image> sleep infinity

The container is a long-lived sidecar; every workload command runs through ``docker exec`` inside it. InfiniBand devices are additionally passed through by per-host shell expansion at launch time, so each node mounts the devices it actually has.

.. note::

  ``--gpus`` is deliberately never emitted. GPU access on AMD hardware comes from the ``/dev/kfd`` and ``/dev/dri`` device mounts plus the ``video`` group, which the orchestrator adds. Image-tar load is orchestrator behavior; set ``image_tar`` in the cluster file.

Container lifetime
------------------

The ``lifetime`` key controls when the container is started and stopped relative to the test lifecycle.

.. list-table::
   :widths: 2 4 4
   :header-rows: 1

   * - ``lifetime``
     - Setup behavior
     - Teardown behavior
   * - ``no_launch``
     - Verifies a container of that name is already running; never starts one.
     - No-op
   * - ``per_run``
     - Force-removes any stale container of the same name, then launches.
     - ``docker rm -f``
   * - ``persistent``
     - Attaches if running on all hosts; cold-starts if absent on all hosts; **refuses** on partial or failed probe.
     - No-op

.. tip::

  With ``persistent``, always pin ``container.name`` explicitly. The default name is derived from the image, so bumping an image tag silently abandons the old container and starts a new one.

Registry authentication
-----------------------

Set ``runtime.args.registry`` in either file, and ``image_tar`` on the cluster file's ``container`` block, if you need a private pull or a ``docker load``. The orchestrator then does the following. ``username`` and ``password_file`` are required; ``server`` defaults to Docker Hub. The password is read from a file on each remote host. There is no inline password key, and the login is kept out of the logs. Login is skipped when ``image_tar`` is set, because a tar load does not pull.

Image resolution order at launch:

1. If ``image_tar`` is set and the image is absent, ``docker load`` it.
2. Otherwise, if ``registry`` is set, log in.
3. Check whether the image exists on **all** hosts.
4. If not, ``docker pull`` it, with no retry or fallback.

.. note::

  The image-exists check matches ``Repository:Tag`` exactly, so an image referenced without a tag or by digest never matches and is pulled on every run.

Cluster file merge
------------------

The variant's ``container`` block is deep-merged **onto** the cluster file's block: dictionaries merge key-wise, while scalars and lists are replaced. Cluster-set values survive unless the variant sets the same key.

.. warning::

  A loaded vLLM ``container`` block always contributes ``lifetime``, ``name``, and ``image``. ``name`` and ``image`` are required, so omitting them fails validation. An empty ``image`` string overwrites a cluster-file image. The orchestrator then logs ``Container image not specified in config`` and ``test_launch_container`` fails because ``setup_containers()`` returned false. Set ``image`` in the vLLM file. The packaged files ship ``<changeme>`` there, which fails config load until you replace it.

.. _vllm-paths:

Paths
=====

All four keys are required.

.. list-table::
   :widths: 3 7
   :header-rows: 1

   * - Key
     - Description
   * - ``shared_fs``
     - Root of the shared filesystem, typically the anchor other paths reference.
   * - ``models_dir``
     - In-container directory exported as ``HF_HUB_CACHE``. ``test_model_fetch`` runs ``du -sb`` on this path inside the container. In the packaged Llama files it is ``/models``, not the host weight directory. The host directory is the source of the models volume, the ``<changeme>`` entry that ``_volumes_example`` shows as ``/data/models:/models:ro``.
   * - ``log_dir``
     - Root for run artifacts. In the packaged Llama files it is ``{shared_fs}/LOGS``, and ``shared_fs`` is ``/home/{user-id}``, which is also bind-mounted into the container. ``per_run`` teardown deletes the container, not that host directory, so the logs remain.
   * - ``hf_token_file``
     - Path of the Hugging Face token file as seen inside the container. In the packaged Llama files it is ``{shared_fs}/.hf_token``. CVS does not read the file on the machine that starts ``cvs run``. The env script reads it inside the container when a server or benchmark command is sourced. A missing or empty file exports an empty ``HF_TOKEN`` and the run continues.

``{user-id}`` becomes the login name of the ``cvs run`` process unless the cluster file sets ``username``. Place the token file on each node at the substituted host path. The home volume makes that path visible inside the container. Do not put the token in ``container.env``.

Per-cell artifacts land in::

  <log_dir>/vllm/out-node<rank>/isl<isl>_osl<osl>_conc<conc>/
    vllm_serve_server.log
    client.log
    results

.. _vllm-model:

Model
=====

Model configuration keys and their defaults are listed below.

.. list-table::
   :widths: 3 2 5
   :header-rows: 1

   * - Key
     - Default
     - Description
   * - ``server_params.model``
     - none
     - Path ``vllm serve`` opens inside the container. Packaged Llama files set ``<changeme>``. With their mount, use a path under ``/models``.

.. _vllm-roles:

Server role
===========

``server_params`` controls the ``vllm serve`` process. Every other ``vllm serve``
option goes in ``engine_args``, in snake case.

.. list-table::
   :widths: 3 2 5
   :header-rows: 1

   * - Key
     - Default
     - Description
   * - ``model``
     - none
     - Local model path supplied as the positional ``vllm serve`` argument.
   * - ``tp``
     - none
     - Tensor-parallel degree; equals TP in every cell key. With wide-EP on it
       is the total GPU count of the group, and each ``dp`` rank runs
       ``tp`` ÷ ``dp`` GPUs.
   * - ``pp``
     - ``1``
     - Pipeline-parallel degree; equals PP in every cell key. On one host, vLLM
       needs ``tp`` × ``pp`` GPUs on that machine, so a TP 8 × PP 2 recipe needs 16.
   * - ``port``
     - ``8888``
     - OpenAI-compatible server port. The client calls ``http://0.0.0.0:<port>``.
   * - ``master_port``
     - ``29501``
     - Head-node port for multi-host startup: ``--master-port`` on mp, the Ray
       head port on ray. Ignored on one host.
   * - ``dp``
     - ``1``
     - Data-parallel ranks. Greater than 1 turns on wide-EP and needs ``ep``
       true, ``pp`` 1, the ``mp`` backend, and ``tp`` a multiple of ``dp``.
       See :ref:`vllm-wide-ep`.
   * - ``ep``
     - ``false``
     - Expert parallel across the full ``tp`` group, with the size derived.
       Adds ``--enable-expert-parallel``. See :ref:`vllm-wide-ep`.
   * - ``max_model_length``
     - derived
     - ``--max-model-len``. See below.
   * - ``engine_args``
     - ``{}``
     - Every other ``vllm serve`` option in snake case, such as ``kv_cache_dtype``.
       It cannot name a shared field or a flag CVS sets itself: ``master_addr``,
       ``node_rank``, ``headless``, ``tensor_parallel_size``,
       ``pipeline_parallel_size``, ``data_parallel_size``,
       ``enable_expert_parallel``, ``max_model_len`` and
       ``distributed_executor_backend``.
   * - ``prefill_nnodes``
     - null
     - Shared key vLLM does not run yet. The hosts split evenly between prefill and decode. Any value other than the
       default fails at load with a not-implemented error naming vLLM and the field.

``server_params.nnodes`` is refused, as CVS derives the node count from the
cluster.

How engine_args are flattened
-----------------------------

.. list-table::
   :widths: 3 3 4
   :header-rows: 1

   * - JSON value
     - Emitted
     - Example
   * - Scalar
     - ``--flag value``
     - ``"kv_cache_dtype": "fp8"`` → ``--kv-cache-dtype fp8``
   * - ``true``
     - ``--flag`` (bare)
     - ``"enforce_eager": true`` → ``--enforce-eager``
   * - ``false``
     - rejected
     - Omit the setting or use vLLM's explicit negative option.
   * - List
     - One flag followed by its values.
     - ``"x": ["a","b"]`` → ``--x a b``

When ``server_params.max_model_length`` is absent, CVS derives one for each
benchmark cell from its effective parameters after sweep overrides:

.. code:: text

  ceil((ISL + OSL) * (1 + random_range_ratio)) + random_prefix_len + 8

An explicit non-null ``server_params.max_model_length`` takes precedence and
emits exactly one ``--max-model-len`` flag. An explicit null value is an
intentional opt-out: CVS emits no flag, so vLLM uses the model or image default.

.. _vllm-per-model-knobs:

Per-model launch settings
-------------------------

Each model's config sets its own launch values. Put each setting in the block that owns it.
These blocks are the same for every inference engine; SGLang differences are listed in
:ref:`sglang-per-model-knobs`.

.. list-table::
   :widths: 3 3 5
   :header-rows: 1

   * - Setting
     - Where it goes
     - Example
   * - Tensor and pipeline parallelism
     - ``server_params.tp``, ``server_params.pp`` (see :ref:`vllm-roles`)
     - ``"tp": 8``, ``"pp": 2``
   * - Attention backend and memory fraction
     - ``server_params.engine_args``
     - ``"attention_backend": "TRITON_ATTN"``, ``"gpu_memory_utilization": 0.85``
   * - Other server launch options
     - ``server_params.engine_args``
     - ``"kv_cache_dtype": "fp8"``
   * - Environment for the server and benchmark
     - ``container.env``
     - ``"NCCL_DEBUG": "ERROR"``
   * - Client options for every cell
     - ``benchmark_params.client_args``
     - ``"trust_remote_code": true``
   * - Client options for one cell
     - ``sweeps.<cell>``
     - ``"num_prompts": 50``

In a disaggregated run, launch options for one role go in ``server_params.prefill_engine_args``
or ``server_params.decode_engine_args``; see :ref:`vllm-disagg-reference`.

.. _vllm-disagg-reference:

Disaggregated prefill and decode
--------------------------------

``vllm_disagg_distributed`` runs one prefill instance and one decode instance on
separate host groups, behind a proxy on ``server_params.port``. Each instance takes
the shared ``server_params`` (``tp``, ``pp``, ``dp``, ``ep`` and ``engine_args``).
The disaggregated keys below sit beside them in ``server_params``, the same flat layout
SGLang uses for its disaggregated keys.

.. list-table::
   :widths: 3 2 5
   :header-rows: 1

   * - Key
     - Default
     - Description
   * - ``server_params.kv_transfer_backend``
     - null
     - KV-cache transfer backend for both roles, required for a disaggregated run:
       ``nixl`` (NixlConnector), ``mori`` (MoRIIOConnector) or ``mooncake``
       (MooncakeConnector). CVS writes each role's ``kv_transfer_config`` from this
       key, so ``kv_transfer_config`` in any ``engine_args`` field is rejected. The
       shipped config sets ``nixl``. ``mooncake`` is not in the supported image, so the
       shipped config does not use it.
   * - ``server_params.kv_connector_extra_config``
     - ``{}``
     - Connector options, written under ``kv_connector_extra_config``. With
       MoRIIOConnector, CVS sets ``proxy_ip``, ``proxy_ping_port``, ``http_port``,
       ``handshake_port`` and ``notify_port`` automatically, so set the ports with the
       flat keys in this table instead.
   * - ``server_params.prefill_port``, ``server_params.decode_port``
     - ``8100``, ``8200``
     - ``vllm serve`` port of each instance. The two ports and ``server_params.port``
       must differ.
   * - ``server_params.prefill_engine_args``, ``server_params.decode_engine_args``
     - ``{}``
     - Role-specific ``vllm serve`` options, merged over ``server_params.engine_args``
       and flattened the same way. They cannot name a shared field or a flag CVS sets
       itself.
   * - ``server_params.bootstrap_port``
     - ``8998``
     - MooncakeConnector only: bootstrap server port of the prefill instance.
   * - ``server_params.proxy_ping_port``
     - ``36367``
     - MoRIIOConnector only: port on the proxy where each instance registers its
       address.
   * - ``server_params.handshake_port``, ``server_params.notify_port``
     - ``6301``, ``61005``
     - MoRIIOConnector only: first handshake and notify ports of each instance. Each
       node uses these base ports for its connector handshake.
   * - ``server_params.side_channel_port``
     - ``5600``
     - NixlConnector only: handshake port of each instance's NIXL side channel, on
       that instance's host. Data-parallel rank N listens on this port plus N. It
       must differ from ``server_params.port`` and the role ports.

The suite checks the connector settings before it starts a container: with
MoRIIOConnector, the CVS proxy registers one host per role, so each role runs on one
host; MooncakeConnector and NixlConnector allow several. CVS checks that the ports of the connector ``kv_transfer_backend`` names differ from each
other and from ``server_params.port``, ``prefill_port`` and ``decode_port``. Ports that belong
to the other connectors are not checked, so update them if you switch connectors. A role with
more than one host follows the multi-host rules in :ref:`vllm-backends`, and
``test_discover_topology`` checks the GPU count of every host. Cells run through the proxy,
so the cell key describes one instance and throughput per GPU divides by the GPUs of both.

Environment variables: two mechanisms
-------------------------------------

These are separate and are frequently confused.

.. list-table::
   :widths: 2 4 4
   :header-rows: 1

   * -
     - ``container.env``
     - generated per-command environment
   * - Applied by
     - ``docker run -e``
     - A sourced shell script inside the container after HCA discovery.
   * - Scope
     - Every command in the container, for its whole lifetime.
     - Hugging Face path/token variables and legacy network fallbacks.
   * - Changing it
     - Requires recreating the container.
     - Takes effect on the next command.
   * - Defaults
     - Orchestrator adds ``GPUS=8`` and ``MULTINODE=true`` as ``docker run -e`` unless ``container.env`` overrides them.
     - No network overrides unless a legacy top-level field is set.

The generated per-command environment always exports:

.. code:: bash

  if [ -s <paths.hf_token_file> ]; then export HF_TOKEN="$(tr -d '[:space:]' < <paths.hf_token_file>)"; else export HF_TOKEN=; fi
  export HF_HUB_CACHE=<paths.models_dir>

Packaged multi-host MI3xx files set the HCA, socket-interface, GID, and NCCL
debug settings in ``container.env`` so every command inherits them and
topology discovery does not overwrite ``NCCL_IB_HCA``. The packaged Llama
single-node file sets no ``container.env``. The legacy top-level
``ib_hca_devices`` and ``ib_netdev`` fields remain fallbacks for external
configurations that omit their corresponding container environment variables.
Put other static ROCm, NCCL, and vLLM exports in ``container.env``.

Packaged ``container.env`` AITER settings differ by recipe. The commit id
``4bdc8a788`` appears only as documentation context; it is not stored in the
JSON. Follow the env block of the file you copied. Current files that set
AITER-related variables:

- DeepSeek V4 Flash, DeepSeek V4 Pro, GLM 5.1 FP8, and GLM 5.2 FP8 single-node
  files set ``VLLM_ROCM_USE_AITER=1``, ``VLLM_ROCM_USE_AITER_MHA=0``, and
  ``GPU_ARCHS=gfx942``. Their distributed twins, and GLM 5.1 BF16 distributed,
  add ``VLLM_ROCM_USE_AITER_FP4BMM=0``.
- Mistral Large 3 FP8 distributed sets ``VLLM_ROCM_USE_AITER=1``,
  ``VLLM_ROCM_USE_AITER_MHA=0``, and ``GPU_ARCHS=gfx942``.
- DeepSeek R1 0528 FP8 distributed sets ``VLLM_ROCM_USE_AITER=1`` and disables
  ``VLLM_ROCM_USE_AITER_MHA``, ``VLLM_ROCM_USE_AITER_MLA``, and
  ``VLLM_ROCM_USE_AITER_FUSION_SHARED_EXPERTS``, with ``GPU_ARCHS=gfx942``.
- Kimi K2.5 sets ``VLLM_ROCM_USE_AITER=1`` and disables
  ``VLLM_ROCM_USE_AITER_MHA``, ``VLLM_ROCM_USE_AITER_FP4BMM``,
  ``VLLM_ROCM_USE_AITER_FUSION_SHARED_EXPERTS``, and
  ``VLLM_ROCM_USE_AITER_MLA``. The distributed file also sets ``GPU_ARCHS=gfx942``.
- Kimi K2.6 and Kimi K2.7 Code distributed set ``VLLM_ROCM_USE_AITER=0`` and
  disable the same four feature variables, with ``GPU_ARCHS=gfx942``.
- DeepSeek R1 0528 MXFP4 distributed and Qwen3.5 397B MXFP4 distributed set
  only ``VLLM_ROCM_USE_AITER_FP4BMM=0``.
- The MI455X DeepSeek V4 Flash single file sets ``VLLM_ROCM_USE_AITER=1`` and
  ``AITER_JIT_DIR``.

Llama 3.3 70B and the other packaged recipes that do not appear above set no
AITER variables. Do not copy an AITER block from another recipe without
checking the image you actually run.

.. _vllm-params:

Benchmark parameters
====================

``benchmark_params`` holds client defaults. Per-cell entries in ``sweeps``
override these values. CVS owns endpoint construction, result paths, and
percentile reporting, and always sends ``--backend vllm``.

.. list-table::
   :widths: 3 2 5
   :header-rows: 1

   * - Key
     - Default
     - Description
   * - ``num_prompts``
     - none
     - Total prompts per cell. The packaged Llama single file sets 320; the distributed file sets 64.
   * - ``burstiness``
     - ``1.0``
     - 1.0 is a uniform arrival process; lower is burstier.
   * - ``seed``
     - ``0``
     - Random seed.
   * - ``request_rate``
     - ``"inf"``
     - Arrival rate; ``inf`` sends as fast as concurrency allows.
   * - ``random_range_ratio``
     - ``0.0``
     - Length jitter around ISL/OSL; also feeds the derived max-model-len.
   * - ``random_prefix_len``
     - ``0``
     - Shared prefix length.
   * - ``tokenizer_mode``
     - ``"auto"``
     - Tokenizer mode.
   * - ``scaling_baseline_output_throughput``
     - null
     - Not implemented for vLLM; any value fails at load.
   * - ``client_args``
     - ``{}``
     - Every other ``vllm bench serve`` option in snake case, such as ``temperature``.

The client always gets ``--dataset-name random``, ``--ignore-eos``, and
``--trust-remote-code`` only when asked. Set ``client_args.dataset_name`` to use
another dataset, ``client_args.ignore_eos`` to ``false`` to drop
``--ignore-eos``, and ``client_args.trust_remote_code`` to ``true`` for
``--trust-remote-code``. A sweep cell can set the same options for one cell.

``client_args`` cannot set a shared client field, and neither ``client_args``
nor a sweep cell can set a flag CVS sets itself: ``backend``, ``base_url``, ``model``, ``max_concurrency``,
``random_input_len``, ``random_output_len``, ``result_dir``,
``result_filename``, ``percentile_metrics``, ``metric_percentiles``, and the
timeouts' ``client_initial_wait_s``, ``client_poll_iterations`` and
``client_poll_wait_s``. A cell also cannot set a server field. Failed requests
above 1 percent raise ``client failed:``, including
``Failed requests: <n>/<total> (<percent>)``. At or below 1 percent the cell
continues.

.. tip::

  Snake-case keys under ``benchmark_params.client_args`` and a cell override are
  translated to ``vllm bench serve`` options. They cannot override model,
  endpoint, sequence lengths, concurrency, result paths, or harness-owned
  percentile reporting.

.. _vllm-timeouts:

Timeouts
========

``timeouts`` holds two totals in seconds; null keeps the default.

.. list-table::
   :widths: 3 2 5
   :header-rows: 1

   * - Key
     - Default
     - Description
   * - ``server_ready_s``
     - ``3930``
     - From launch to a ready server, after a fixed 30-second log precheck.
   * - ``client_s``
     - ``1320``
     - For one cell's client run.

Each total is spent on its suite's schedule. ``vllm_single`` waits 330
seconds, then checks readiness every 60 seconds, and starts polling the client
after 120 seconds, then every 60 seconds. ``vllm_distributed`` uses 30 and 10
seconds for the server and 10 and 10 seconds for the client. The number of
polls covers the total, so the last check can fall up to one interval past it.
When the server poll budget runs out, CVS raises ``vllm server did not become
ready before timeout``; when the client budget runs out, ``client did not
complete before poll cap``.

A 0.3.0 config's wait and poll keys become these totals: the first wait plus
polls × the wait per poll. Per-cell client waits become one ``client_s``, the
longest of any cell.

.. _vllm-sweep:

Sweep
=====

The sweep is an explicit list of canonical cells, not a cartesian product.
``sweeps`` defines optional overrides and ``runs`` selects the cells to execute.

.. code:: json

    {
      "sweeps": {
        "ISL=1000,OSL=1000,TP=8,PP=2,CONC=16": { "num_prompts": 50 },
        "ISL=1000,OSL=1000,TP=8,PP=2,CONC=32": {}
      },
      "runs": [
        "ISL=1000,OSL=1000,TP=8,PP=2,CONC=16",
        "ISL=1000,OSL=1000,TP=8,PP=2,CONC=32"
      ]
    }

.. list-table::
   :widths: 3 7
   :header-rows: 1

   * - Key
     - Description
   * - ``sweeps.<cell>``
     - Client options for that cell only.
   * - ``runs[]``
     - Canonical key declared in ``sweeps``.

An undeclared, malformed, duplicated, or TP/PP-inconsistent cell key is a
load-time error.

Cell keys
---------

Each run is one **cell**, identified by a canonical key used to look up thresholds:

.. code:: text

  ISL=<isl>,OSL=<osl>,TP=<tp>,PP=<pp>,CONC=<conc>

``PP=`` is always present, including single-node and Ray runs with ``PP=1``.
The host count is placement information, not a threshold dimension.
Examples::

  ISL=1000,OSL=1000,TP=8,PP=1,CONC=16
  ISL=1000,OSL=1000,TP=8,PP=2,CONC=16

Server reuse
------------

Cells with identical server arguments share a server identity, so the suite
reuses the running server instead of stopping it, restarting, and reloading
weights. The derived ``--max-model-len`` is part of that identity: different
derived values force a restart, while cells with equal derived values reuse the
server. For example, with zero range ratio and prefix, 1024/8192 and 8192/1024
both derive ``9224`` and can share. An explicit
non-null ``server_params.max_model_length`` can also allow different ISL/OSL
cells to share. Explicit null removes the max-model-len option from the server
identity entirely, so different ISL/OSL cells share when their other server
arguments match. Concurrency remains client-only, so ordering runs with
concurrency varying fastest makes a sweep substantially quicker.

.. _vllm-thresholds:

Thresholds
==========

Thresholds are keyed by canonical cell, then by a bare metric name:

.. code:: json

    {
      "ISL=1000,OSL=1000,TP=8,PP=1,CONC=16": {
        "output_throughput": {"kind": "min", "value": 4000},
        "mean_ttft_ms": {"kind": "max", "value": 500},
        "failed": {"kind": "max", "value": 0}
      }
    }

The ``4000`` and ``500`` figures only illustrate the grammar. Packaged threshold files use ``0``.

A cell may contain any subset of the registry, including an empty object. Each
cell then gets an ``info`` spec for every metric the shipped vLLM threshold
files gate that it leaves out: the throughput, latency, success and failure,
GPU, and queue and prefill timing metrics. Those metrics are recorded without
gating. When
``enforce_thresholds`` is true and a threshold file is loaded, every selected run must have a threshold cell,
but only the ``min`` and ``max`` specs in that cell create verification subtests. When it is
false, recorded metrics keep status ``pass`` and no threshold subtest is
emitted.

Sweep specs are strict at load time regardless of enforcement:

- A spec contains exactly ``kind`` and ``value``.
- ``kind`` must equal the registry direction, exactly ``min`` or ``max``, or
  be ``info``, which records the metric without gating it; ``max_ms`` and
  ``min_tok_s`` are rejected. A 0.3.0 file's ``queue_time_p50_ms``,
  ``queue_time_p95_ms``, ``prefill_time_p50_ms``, ``prefill_time_p95_ms`` and
  ``decode_throughput_p50`` convert to the names below, with the deprecation
  warning.
- ``value`` must be a finite JSON number. Booleans, strings, null, arrays,
  objects, NaN, and infinity are rejected.
- Cell-level keys beginning with ``_comment`` or ``_example`` are comments and
  are ignored; all other keys must name a registered metric.
- Prefixed names (``client.*``, ``gpu.*``, ``prom.*``), unknown names,
  references, tolerances, units, ``optional``, and extra fields are rejected. A
  shared metric name vLLM does not report, such as ``output_throughput_per_gpu``
  or ``mfu``, fails as not implemented.

``min`` fails below its value and passes at or above it. ``max`` fails above
its value and passes at or below it. A gated actual that is missing, null,
boolean, string, collection, NaN, or infinity fails for every datasource.

The optional ``accuracy`` block holds one ``lm_eval`` section per task id and is
exempt from these vLLM sweep-name rules. Each of its specs is a ``min``, ``max``
or ``info`` kind and a number; a 0.3.0 file's ``max_ms`` or ``min_tok_s``
converts to ``max`` or ``min``, with the deprecation warning. Its
``custom_eval``, ``quant_parity``
and ``mtp_quality`` sections are not implemented for vLLM and must stay empty.

.. _vllm-threshold-file:

Threshold file
--------------

Set ``threshold_json`` to the threshold file. A relative path resolves against
the configuration file's directory. If that file is missing, CVS warns and
uses the packaged file of the same name. Copy the sibling beside the config
when you want to edit the numbers. A ``threshold_json`` that names a missing
file with no packaged copy fails the load.

Without ``threshold_json``, metrics record without gating, as if
``enforce_thresholds`` were ``false``, and CVS logs a warning. CVS does not
look for a threshold file beside the configuration file.

There are 34 packaged threshold files. Every numeric ``value`` in them is
``0``. Those zeros are uncalibrated placeholders, not measured limits. The
Llama 3.3 70B FP8 single file has two cells
(``ISL=1024,OSL=1024,TP=8,PP=1,CONC=16`` and ``CONC=32``), each with the same
32-metric subset, and ``enforce_thresholds`` false. Its distributed sibling
has one cell, ``ISL=1024,OSL=1024,TP=8,PP=2,CONC=16``, with the same 32 zeros.
Most other MI3xx files also use that 32-metric subset, with one, two, or three
cells. ``mi455x_vllm_deepseek-v4-flash_fp8_single_threshold.json`` is the
exception: six cells, each gating only ``failed`` at ``0``, and the paired
config sets ``enforce_thresholds`` to true. All 56 registry metrics remain
supported, and every finite produced value is reported whether or not it has
a threshold spec. You can add any other registered metric or remove any
packaged entry.

Metrics
=======

vLLM uses one ordered 56-entry bare-name registry. The metric name owns its
raw source or derivation inputs, display unit, datasource, display category,
and exact threshold direction. ``median_*`` and ``p50_*`` remain separate.

Run and health (7)
------------------

``max_concurrency``, ``max_concurrent_requests``, ``num_prompts``,
``completed``, ``failed``, ``success_rate``, ``duration``.

Throughput and totals (10)
--------------------------

``request_throughput``, ``goodput``, ``output_throughput``,
``total_token_throughput``, ``per_gpu_throughput``,
``p50_decode_throughput``, ``max_output_tokens_per_s``, ``rtfx``,
``total_input_tokens``, ``total_output_tokens``.

TTFT (8)
--------

``mean_ttft_ms``, ``median_ttft_ms``, ``std_ttft_ms``, ``p50_ttft_ms``,
``p90_ttft_ms``, ``p95_ttft_ms``, ``p99_ttft_ms``,
``normalized_ttft_ms_per_tok``.

TPOT (7)
--------

``mean_tpot_ms``, ``median_tpot_ms``, ``std_tpot_ms``, ``p50_tpot_ms``,
``p90_tpot_ms``, ``p95_tpot_ms``, ``p99_tpot_ms``.

ITL (8)
-------

``mean_itl_ms``, ``median_itl_ms``, ``std_itl_ms``, ``p50_itl_ms``,
``p90_itl_ms``, ``p95_itl_ms``, ``p99_itl_ms``, ``decode_latency_ratio``.

End-to-end latency (7)
----------------------

``mean_e2el_ms``, ``median_e2el_ms``, ``std_e2el_ms``, ``p50_e2el_ms``,
``p90_e2el_ms``, ``p95_e2el_ms``, ``p99_e2el_ms``.

GPU (5)
-------

``peak_gpu_memory_mb``, ``model_load_memory_mb``, ``model_load_s``,
``gpu_bandwidth_util_pct``, ``gpu_compute_util_pct``. Load time and memory are
captured once after successful readiness and reused for cells sharing that
server. Load time remains available whenever the elapsed measurement is finite.
Load memory requires finite pre/post VRAM snapshots; missing snapshots do not
disable server reuse or the elapsed measurement. A real zero memory delta
remains zero.

Prometheus (4)
--------------

``p50_queue_time_ms``, ``p95_queue_time_ms``, ``p50_prefill_time_ms``, and
``p95_prefill_time_ms``. CVS diffs before/after histogram scrapes so reused
server counters remain isolated to one cell.

Directions
----------

The following are ``min``: ``max_concurrency``,
``max_concurrent_requests``, ``num_prompts``, ``completed``, ``success_rate``,
``request_throughput``, ``goodput``, every token throughput/total metric,
``rtfx``, ``gpu_bandwidth_util_pct``, and ``gpu_compute_util_pct``. Every other
registry metric is ``max``.

Projection and derivation
-------------------------

The vLLM result projector accepts only finite built-in integer and float values;
booleans are not numeric. Known metadata is ignored: ``date``,
``endpoint_type``, ``backend``, ``label``, ``model_id``, ``tokenizer_id``,
``burstiness``, and ``request_rate`` (including a finite request rate). Any
unknown finite top-level numeric field fails parsing and names the artifact.
The raw ``request_goodput`` field maps only to ``goodput``.

Derived metrics are emitted only when their result is finite:

.. code:: text

  per_gpu_throughput          = total_token_throughput / (tp * pp)
  normalized_ttft_ms_per_tok  = mean_ttft_ms / isl
  decode_latency_ratio        = p99_itl_ms / p50_itl_ms
  p50_decode_throughput       = 1000 / median_tpot_ms
  success_rate                = completed / (completed + failed)

Reporting and compatibility
---------------------------

Each ``test_vllm_inference[<cell>]`` row verifies its own cell. The ``<cell>``
id is the canonical key, such as ``ISL=1024,OSL=1024,TP=8,PP=1,CONC=16``.
After the benchmark completes, CVS builds every host row before emitting one
subtest for each enforced spec, so one failure does not hide sibling verdicts.
A missed threshold fails that cell's row but does not skip later cells.

With ``enforce_thresholds`` false, ``evaluate_metric_verdicts`` sets ``status``
to ``pass`` and emits no threshold subtest. The HTML Result column shows
Passed. The Note column is one of:

- ``metric produced without a configured threshold``
- ``threshold enforcement disabled; no threshold asserted``
- ``<metric>: unavailable or non-finite actual recorded; no threshold asserted``

A spec that is not enforced is labeled ``reference: <kind> <value>`` in the
gate column. With enforcement on, finite values without a spec still pass, and
each enforced spec is a single subtest. A non-finite gated actual fails with
``<metric>: actual must be a finite built-in int or float, got <value>``.

The row also emits one compact JUnit property with ``actuals_by_host`` and
metric contract ``{"id":"vllm-bare","version":1}``.

Run Deck tables, charts, and highlights use selected registry metrics rather
than all 56 columns. Historical namespaced vLLM Run Deck artifacts do not match
the contract: previous-run and manually selected viewer baselines display an
explicit incompatibility and suppress performance comparisons. A compatible
task-qualified accuracy section in the same baseline remains independently
eligible for accuracy comparison.

Results table
-------------

The summary table uses ``VLLM_RESULTS_COLUMNS``: Model, GPU, ISL, OSL, Policy,
Conc, Host, then Req/s, Total tok/s, Mean TTFT (ms), P95 TTFT (ms), Mean TPOT
(ms), P95 TPOT (ms), P99 ITL (ms), and Goodput (req/s). The GPU column is an
empty string. The Policy column is the full cell key.

.. _vllm-accuracy:

Accuracy tests
==============

Accuracy evaluation runs `lm-evaluation-harness <https://github.com/EleutherAI/lm-evaluation-harness>`_ against the live server after the performance sweep. Task **selection** lives in the configuration file's ``accuracy.lm_eval.tasks``; **gating values** live in the threshold file. ``accuracy.custom_eval``, ``quant_parity`` and ``mtp_quality`` are not implemented for vLLM and must stay at their defaults.

.. code:: json

    {
      "accuracy": {
        "lm_eval": {
          "tasks": [
            {
              "id": "gsm8k_strict",
              "tasks": "gsm8k",
              "backend": "vllm",
              "lm_eval_model": "local-completions",
              "num_fewshot": 5,
              "batch_size": "auto",
              "limit": 100,
              "num_concurrent": 8,
              "exec_timeout_sec": 7200,
              "extra_model_args": "tokenizer_backend=huggingface"
            }
          ]
        }
      }
    }

.. list-table::
   :widths: 3 2 5
   :header-rows: 1

   * - Key
     - Default
     - Description
   * - ``id``
     - none
     - Unique label for this entry; duplicates are rejected.
   * - ``tasks`` (or legacy ``task``)
     - none
     - lm-eval task name or task list.
   * - ``lm_eval_model``
     - endpoint-derived
     - ``local-completions`` or ``local-chat-completions``
   * - ``num_fewshot``
     - lm-eval default
     - Few-shot example count, if explicitly set.
   * - ``num_concurrent``
     - ``8``
     - Concurrent requests.
   * - ``apply_chat_template``
     - ``false``
     - Enables or names the chat template.
   * - ``metadata``
     - ``{}``
     - Passed through to lm-eval.
   * - ``include_path``
     - ``""``
     - Directory of custom task definitions.
   * - ``gen_kwargs``
     - ``{}``
     - Generation arguments.

``lm_eval_model`` selects the API surface. If omitted, CVS derives it from
``apply_chat_template``:

.. list-table::
   :widths: 2 3 4
   :header-rows: 1

   * - Value
     - lm-eval model
     - Endpoint
   * - ``false``
     - ``local-completions``
     - ``/v1/completions``
   * - ``true``
     - ``local-chat-completions``
     - ``/v1/chat/completions``

CVS pins runtime installation to ``lm-eval[api,math]==0.4.12``. The shared
accuracy schema also exposes that release's evaluation controls, including
``batch_size``, ``max_batch_size``, ``device``, ``limit``, ``samples``,
``use_cache``, ``cache_requests``, ``check_integrity``,
``system_instruction``, ``fewshot_as_multiturn``, ``predict_only``, ``seed``,
``trust_remote_code``, ``confirm_run_unsafe_code``, ``metadata``, and
``gen_kwargs``. CVS owns the endpoint, model path, output path, and sample
logging. Results land under ``<log_dir>/accuracy``.

.. note::

  Most lm-eval tasks download their dataset from the Hugging Face Hub, and
  lm-eval inherits ``container.env``. If ``HF_HUB_OFFLINE=1`` or
  ``TRANSFORMERS_OFFLINE=1`` is set there, a dataset that is not already cached
  fails to load with ``OfflineModeIsEnabled``, and ``test_accuracy_eval`` fails
  after the whole performance sweep. Set these flags only on clusters without
  Hub access, and pre-cache every task's dataset first, for example by mounting
  a populated datasets cache and pointing ``HF_DATASETS_CACHE`` at it. The
  server needs no Hub access, because ``server_params.model`` is a local path.

Accuracy metric keys
--------------------

Accuracy metrics are keyed ``<lm_task_name>.<metric_key>``, with any comma in the name replaced by a double underscore. For example, gsm8k's ``exact_match,strict-match`` becomes:

.. code:: text

  gsm8k.exact_match__strict-match

Gate them in the threshold file's ``accuracy.lm_eval`` block, keyed by the task ``id``:

.. code:: json

    {
      "accuracy": {
        "lm_eval": {
          "gsm8k_strict": {
            "gsm8k.exact_match__strict-match": { "kind": "min", "value": 0.75 }
          }
        }
      }
    }

.. note::

  An accuracy failure does not mark the shared lifecycle as failed, so the remaining stages — the results table and teardown — still run normally.

Troubleshooting
===============

Common error messages and their causes and fixes are listed below.

.. list-table::
   :widths: 5 5
   :header-rows: 1

   * - Message
     - Cause and fix
   * - ``vllm_distributed requires server_params.pp>1 unless vllm.distributed_executor_backend=ray``
     - Two or more hosts on ``mp`` without wide-EP. Raise ``server_params.pp``, set ``vllm.distributed_executor_backend`` to ``"ray"``, or turn on wide-EP. One host does not raise this.
   * - ``server_params.dp > 1 requires server_params.ep=true``
     - Set ``server_params.ep`` to ``true``, or set ``server_params.dp`` to 1.
   * - ``server_params.dp > 1 requires server_params.pp=1 and vllm.distributed_executor_backend=mp``
     - Wide-EP runs on ``mp`` without pipeline parallelism.
   * - ``tp must be a multiple of dp``
     - ``tp`` is the group's total GPU count and each of the ``dp`` ranks gets ``tp`` ÷ ``dp`` of them. Set ``tp`` to a multiple of ``dp``.
   * - ``mori check failed``
     - A node's container cannot import ``mori``. The message ends with that node's import error. Use an image that ships ``amd_mori``.
   * - ``wide-EP GPU count check failed``
     - A node reports fewer GPUs than ``tp`` divided by the host count. The message gives the count the node reported. Lower ``tp``, or run on hosts with enough GPUs. ``could not read the GPU count`` means ``python3`` or ``torch`` did not load in the container, and the message ends with that output.
   * - ``disaggregated GPU count check failed``
     - A node in the prefill or decode group reports fewer GPUs than ``tp`` times ``pp`` divided by that group's host count. Each line starts with the group and gives the count the node reported. Lower ``tp`` or ``pp``, or run on hosts with enough GPUs.
   * - ``vllm_distributed requires container.env.NCCL_SOCKET_IFNAME on multi-host clusters``
     - Set the socket interface. If you set any of the three socket variables, set all of them. A legacy ``ib_netdev`` also satisfies this check.
   * - ``ib_discovery preflight: requested HCA devices <missing> not found on <host>``
     - Multi-host only. A name in ``NCCL_IB_HCA`` is absent on that node. Preflight does not check socket-interface names, GID index, or link state, and it does not run for one host.
   * - ``vllm server did not become ready before timeout``
     - Readiness polls were exhausted. Raise ``timeouts.server_ready_s``; see :ref:`vllm-timeouts`.
   * - ``client did not complete before poll cap``
     - The benchmark client did not print a serving result within ``timeouts.client_s``.
   * - ``client failed:`` … ``Failed requests:``
     - Failed requests were more than 1% of successful plus failed requests.
   * - ``Container image not specified in config``
     - ``container.image`` is empty. Note that a variant ``container`` block with no ``image`` overwrites the cluster file's value.
   * - ``runs must list at least one sweeps key``
     - ``runs`` is empty. List at least one canonical cell key from ``sweeps``.
   * - ``runs repeats``
     - The same cell key appears twice in ``runs``.
   * - ``runs names keys missing from sweeps``
     - A ``runs`` entry is not a key in ``sweeps``.
   * - ``not a cell key of the form ISL=<n>,OSL=<n>,TP=<n>,PP=<n>,CONC=<n>``
     - A sweep or threshold cell key is malformed.
   * - ``TP and PP must equal server_params.tp and server_params.pp``
     - The TP or PP in a cell key does not match ``server_params``.
   * - ``duplicate task id(s)``
     - Two ``accuracy.lm_eval.tasks`` entries share an ``id``.
   * - ``not implemented for vLLM: <fields>``
     - The config sets a field or threshold metric vLLM does not run yet. Leave each named one at its default.
   * - ``Deprecated vLLM config keys: …``
     - A 0.3.0 config or threshold file loaded with old key names. It runs; rename the keys the warning lists.
   * - ``unknown vLLM threshold metric '<metric>'``
     - The name is not one of the 56 registry metrics. Names beginning with ``_comment`` or ``_example`` are ignored.
   * - ``<metric> threshold kind must be '<direction>', got '<kind>'``
     - ``kind`` does not match the registry direction. Use the required ``min`` or ``max`` value shown in the message.
   * - ``<metric>: actual must be a finite built-in int or float, got <value>``
     - The gated datasource did not produce a valid value. Inspect the benchmark artifact, GPU telemetry, or server metrics for that cell; percentile collection is harness-owned.
   * - Unknown key under ``container`` or ``runtime.args``
     - ``container`` and ``runtime.args`` forbid keys they do not define. ``env`` belongs on ``container``, and ``image_tar`` on the cluster file. See :doc:`/reference/cluster/cluster-file`.
   * - ``<block>: replace <changeme> with the value for your setup in <fields>``
     - A template value was not replaced. The error lists every such field.
   * - ``runtime.name`` is not ``docker``
     - The vLLM schema accepts only ``docker``.

Related resources
=================

- :doc:`/how-to/test-suites/inference/vllm` — step-by-step first run
- :doc:`/reference/cluster/cluster-file` — cluster file and orchestrator backends
- :doc:`/how-to/run-with-containers` — container backend walkthrough
- :doc:`/how-to/test-suites/index` — running other CVS suites
