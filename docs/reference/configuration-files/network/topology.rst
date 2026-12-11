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
   * - ``coverage``
     - ``full``, ``quick`` or ``auto`` for the NIC bandwidth measurement. ``auto`` measures every cross-node pair up to 64 nodes and from two reference nodes above that.
   * - ``flag_below_pct_of_median``
     - A NIC pair, NIC or node pair measuring below this percentage of the cluster median is flagged and fails the run.
   * - ``traffic_class``
     - ``auto`` or an integer from 0 to 255, passed to TransferBench as ``NIC_TRAFFIC_CLASS``. ``auto`` follows the cluster file's ``NCCL_IB_TC`` when set, so the measurement runs on the class the workload uses. The latency measurement uses the same class when the installed ``ib_write_lat`` accepts ``--tclass``; when it does not, that measurement runs without one and the run log says so.
   * - ``traceroute``
     - ``true`` runs ``traceroute`` between NIC addresses alongside the latency measurement and records the hops in ``topology.json``. Off by default, and it needs ``traceroute`` installed on the nodes. One trace per node pair, up to 64, run one at a time, so a fabric that does not answer adds to the run instead of the measurement. These switches often do not answer traceroute, so it is recorded as supporting evidence and never decides a result.
   * - ``advanced.message_size``
     - Transfer size for the NIC bandwidth measurement. An integer byte count or a number with a ``K``, ``M`` or ``G`` suffix (powers of 1024), as TransferBench reads it. It must be greater than 0 and a multiple of 4 bytes.
   * - ``advanced.queue_pairs``
     - Queue pairs per transfer in the NIC bandwidth measurement.
   * - ``advanced.iterations``
     - Measurement iterations per NIC pair.
   * - ``advanced.warmup_iterations``
     - Warmup iterations per NIC pair, excluded from the result.
   * - ``advanced.timeout``
     - Seconds to allow a TransferBench run. Leave it unset and CVS derives one from the number of pairs; a value that cannot cover the work is reported before the run starts.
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
   * - ``CVS_TOPO_GID_INDEX``
     - Non-negative integer
     - RDMA GID index for the latency measurement. Unset, CVS picks each NIC's lowest RoCE v2 GID with an IPv4-mapped address, and names this variable for any NIC where it cannot.
   * - ``CVS_TOPO_TB_PORT``
     - Port 1 to 65535
     - TCP port the NIC bandwidth measurement's rank 0 listens on while the other nodes join it. Default 31337.
   * - ``CVS_TOPO_LAT_PORT``
     - Port 1 to 65535
     - Base TCP port the latency measurement's server side listens on. Default 18515. A node hosting more than one measurement at a time uses consecutive ports from this one, up to one per backend NIC.

The resolved settings table in the report shows each value and its source: ``env`` when set, or ``auto (detected)`` for the expected counts.
