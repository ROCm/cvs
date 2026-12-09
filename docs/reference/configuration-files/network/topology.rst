.. meta::
  :description: CVS topology validation configuration fields and CVS_TOPO environment overrides.
  :keywords: CVS, topology, GPU, NIC, TransferBench, configuration, CVS_TOPO_NICS, CVS_TOPO_TB_BIN, CVS_TOPO_ROCM_PATH, CVS_TOPO_EXPECTED_GPUS, CVS_TOPO_EXPECTED_NICS

*******************************************
Topology validation configuration reference
*******************************************

The shipped file is ``topology/topology_config.json``. All fields are under ``topology_validation``. It runs as shipped.

Rail validation has no configuration fields; CVS infers rails from LLDP neighbours.

.. list-table::
   :header-rows: 1

   * - Field
     - Meaning
   * - ``advanced.transferbench_env``
     - User-owned environment values CVS passes to TransferBench when it reads the topology.

``advanced.transferbench_env`` accepts ``NUM_CPU_DEVICES``, ``IP_ADDRESS_FAMILY``, ``ROCE_VERSION``, ``NIC_SERVICE_LEVEL``, ``NIC_RELAX_ORDER`` and ``NIC_CHUNK_BYTES``. Any other key is rejected.

.. _topology-env-overrides:

Environment overrides (``CVS_TOPO_*``)
======================================

The topology suite reads these values on the CVS host. Leave them unset to use detection and defaults. A malformed value stops the run and names the variable.

.. list-table::
   :header-rows: 1

   * - Variable
     - Value
     - Effect when set
   * - ``CVS_TOPO_NICS``
     - Comma-separated RDMA device names
     - Selects the backend NICs instead of classifying them with ``lshw``.
   * - ``CVS_TOPO_TB_BIN``
     - Absolute binary or directory path
     - Replaces the TransferBench search. If it is not an executable TransferBench on a node, the pairing test fails and names the variable.
   * - ``CVS_TOPO_ROCM_PATH``
     - Absolute path
     - Replaces ROCm path detection.
   * - ``CVS_TOPO_EXPECTED_GPUS``
     - Positive integer
     - Logical GPUs expected on every node. A node whose TransferBench GPU count differs fails, naming the node, the expected and the found count. Unset, the count is detected and only compared across nodes.
   * - ``CVS_TOPO_EXPECTED_NICS``
     - Positive integer
     - Backend NICs expected on every node, checked the same way. Unset, the count is detected and only compared across nodes.

The resolved settings table in the report shows each value and its source: ``env`` when set, or ``auto (detected)`` for the expected counts.
