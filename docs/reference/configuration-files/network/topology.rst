.. meta::
  :description: CVS topology validation configuration fields and TransferBench overrides.
  :keywords: CVS, topology, GPU, NIC, TransferBench, configuration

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
   * - ``traceroute``
     - Enable tracing in a later rail check.
   * - ``traffic_class``
     - ``auto`` or an integer from 0 to 255, passed to TransferBench as ``NIC_TRAFFIC_CLASS``. ``auto`` follows the cluster file's ``NCCL_IB_TC`` when set, so the measurement runs on the class the workload uses.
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
     - User-owned TransferBench environment values.

``advanced.transferbench_env`` accepts ``NUM_CPU_DEVICES``, ``IP_ADDRESS_FAMILY``, ``ROCE_VERSION``, ``NIC_SERVICE_LEVEL``, ``NIC_RELAX_ORDER`` and ``NIC_CHUNK_BYTES``. CVS owns ``TB_*``, ``IB_GID_INDEX``, ``NIC_TRAFFIC_CLASS``, ``NUM_ITERATIONS``, ``NUM_WARMUPS`` and ``HIDE_ENV``. Set GID and NIC selection through ``CVS_TOPO_GID_INDEX`` and ``CVS_TOPO_NICS``; set traffic class, iterations and warmups through their configuration fields. See :doc:`/reference/cvs-at-scale` for all topology environment overrides.
