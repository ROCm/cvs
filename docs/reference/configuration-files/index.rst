.. meta::
  :description: Reference index for all CVS test configuration files, covering burn-in, network, training, and inference JSON schemas used with cvs run.
  :keywords: CVS, configuration files, JSON, ROCm, test suite, health, RCCL, platform, training, inference, preflight

*****************************************************************
Cluster Validation Suite (CVS) test configuration files reference
*****************************************************************

Each CVS test has a corresponding JSON configuration file. You must configure the JSON file for each test you want to run in CVS.

The test configuration files are in the ``cvs/input/config_file`` directory of the cloned repo. You can go to each directory and edit the parameters as necessary for your testing requirements.

.. note::

  Ensure `ROCm <https://rocm.docs.amd.com/projects/install-on-linux/en/latest/>`_ is installed correctly, and the GPU drivers are loaded.

Cluster file
============

In addition to a per-test ``--config_file``, every ``cvs run`` invocation needs a ``--cluster_file`` that declares the SSH credentials, the node list, and the **execution backend** (baremetal or container). See :doc:`/reference/cluster/cluster-file` for the full schema, the container block reference, and which suites consume the orchestrator today.

The cluster file is shared across all test suites and must be configured once per cluster before running any CVS tests.

Test configuration files
========================

Configuration references are grouped by test category. Each page documents parameters and example JSON for suites under |cvs-input-config-file|_.

- :doc:`Burn-in and diagnostics </reference/configuration-files/burn-in-diag/index>`
- :doc:`Network </reference/configuration-files/network/index>`
- :doc:`Training </reference/configuration-files/training/index>`
- :doc:`Inference </reference/configuration-files/inference/index>`

Burn-in and diagnostics
--------------

- :doc:`Platform </reference/configuration-files/burn-in-diag/platform>` — host OS, BIOS, firmware, and PCIe checks
- :doc:`Health </reference/configuration-files/burn-in-diag/health>` — AGFHC, TransferBench, and RVS burn-in configs
- :doc:`Preflight </reference/configuration-files/burn-in-diag/preflight>` — node smoke and cluster preflight checks

Network
-------

- :doc:`Topology validation </reference/configuration-files/network/topology>` — GPU and backend NIC pairing
- :doc:`InfiniBand (IB Perf) </reference/configuration-files/network/ib>` — IB bandwidth and latency benchmarks
- :doc:`RCCL </reference/configuration-files/network/rccl>` — multi-node collective communication performance
- :doc:`MORI (RDMA Performance) </reference/configuration-files/network/mori>` — RDMA read/write bandwidth and latency

Training
--------

- :doc:`JAX MaxText </reference/configuration-files/training/jaxmaxtext>` — MaxText pre-training (single-node and distributed)
- :doc:`Megatron </reference/configuration-files/training/megatron>` — Llama and DeepSeek, single-node and distributed
- :doc:`TorchTitan </reference/configuration-files/training/torchtitan>` — TorchTitan pre-training (single-node and distributed)
- :doc:`Aorta (Distributed Training) </reference/configuration-files/training/aorta>` — Aorta RCCL/training throughput benchmark

Inference
---------

- :doc:`ATOM </reference/configuration-files/inference/atom>` — ATOM inference benchmarks
- :doc:`vLLM Inference </reference/configuration-files/inference/vllm>` — vLLM serving throughput and latency
- :doc:`SGLang Inference </reference/configuration-files/inference/sglang>` — single-node, distributed, and disaggregated LLM serving
- :doc:`xDiT Inference </reference/configuration-files/inference/xdit>` — FLUX.1/FLUX.2 text-to-image and WAN 2.2 image-to-video

.. _rdma-network-settings:

RDMA network settings
=====================

Multi-node suites name the RDMA devices, socket interface, and GID index in environment variables. Each value must be valid on every node.

- **RDMA device (HCA) names**, such as ``NCCL_IB_HCA`` or ``MORI_RDMA_DEVICES``: comma-separated verbs device names, for example ``rdma0``, ``mlx5_0``, ``bnxt_re0``, or ``ionic_0``. They are not network interface names. List them with ``ibv_devinfo -l`` on each node.
- **Socket interface**, such as ``NCCL_SOCKET_IFNAME``, ``GLOO_SOCKET_IFNAME``, or ``TP_SOCKET_IFNAME``: a Linux network interface name, such as ``ens3``, that carries TCP traffic between nodes. NCCL bootstraps over it even when data moves over RDMA, and ``GLOO_SOCKET_IFNAME`` sets the interface for PyTorch's Gloo process group (``TP_SOCKET_IFNAME`` for its TensorPipe RPC). None of them sets how torchrun reaches its master address. Pick an interface whose address the other nodes can reach (``ip -br addr``), with the same name on every node.
- **GID index**, such as ``NCCL_IB_GID_INDEX`` or ``MC_GID_INDEX``: the row of a NIC's GID table to use. On RoCE, pick the ``RoCE v2`` row whose address is the NIC's IPv4 address (``::ffff:a.b.c.d``) in ``ibv_devinfo -v`` or ``/sys/class/infiniband/<device>/ports/<port>/gids/`` (``show_gids`` prints the same table where it is installed). Use the same index on every selected NIC. On InfiniBand it is normally 0.
- **Device to interface mapping**: ``rdma link show`` prints each RDMA device with its network interface (``netdev``).


.. |cvs-input-config-file| replace:: ``cvs/input/config_file/``
.. _cvs-input-config-file: https://github.com/ROCm/cvs/tree/main/cvs/input/config_file/
