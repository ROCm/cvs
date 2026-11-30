.. meta::
  :description: CVS topology NIC bandwidth JSON configuration schema, covering coverage mode, median threshold, RDMA traffic class, and TransferBench settings.
  :keywords: CVS, topology, NIC, bandwidth, configuration, JSON, TransferBench, traffic class, ROCm, AMD, GPU

****************************************************
Topology NIC bandwidth configuration
****************************************************

Schema for ``topology/topology_config.json``. Every field has a working default; copy the shipped file and change only what you need. See :doc:`/how-to/test-suites/network/topology` for running the suite.

All fields live under the top-level ``topology`` key.

Coverage and thresholds
=======================

.. list-table::
   :header-rows: 1
   :widths: 30 15 55

   * - Field
     - Default
     - Meaning
   * - ``coverage``
     - ``auto``
     - Which pairs to measure. ``full`` measures every cross-node NIC pair. ``quick`` measures two reference nodes against every other node. ``auto`` uses ``full`` while a full run stays within a pair budget of 2000 and ``quick`` above that. The budget counts measured pairs rather than nodes because a full run grows with the square of both the node count and the NICs per node: with 8 backend NICs per node ``auto`` stays on ``full`` up to 6 nodes, and with 2 it stays on ``full`` up to 22. Set ``coverage`` to ``full`` explicitly to measure every pair regardless of how long that takes.
   * - ``flag_below_pct_of_median``
     - ``90``
     - A pair is flagged when its bandwidth is below this percentage of the median of all measured pairs. It is also the heatmap threshold: cells below it are red.

Fabric
======

.. list-table::
   :header-rows: 1
   :widths: 30 15 55

   * - Field
     - Default
     - Meaning
   * - ``traffic_class``
     - ``auto``
     - RDMA traffic class, passed to TransferBench as ``NIC_TRAFFIC_CLASS``. ``auto`` uses ``NCCL_IB_TC`` from the cluster file's ``env_vars`` when set, otherwise ``0``. You can also set an integer from 0 to 255. The report prints the class used.
   * - ``nic_filter``
     - ``""``
     - Restricts the run to matching NICs (``TB_NIC_FILTER``). Empty means every selected backend NIC. The filter is applied before the IB port is chosen, so a NIC on a less common port is still measured. A node with no matching NIC is left out of the run rather than failed; a filter matching no NIC on any node fails the run.

TransferBench
=============

.. list-table::
   :header-rows: 1
   :widths: 30 15 55

   * - Field
     - Default
     - Meaning
   * - ``tb_binary``
     - ``TransferBench``
     - Executable name or absolute path. A bare name is resolved on each node.
   * - ``use_sudo``
     - ``false``
     - Run TransferBench itself under ``sudo``. This setting covers only the measurement binary. The suite always needs passwordless ``sudo`` on the host to read the kernel log around the run, whatever this is set to; see the suite page's prerequisites.
   * - ``transferbench_env``
     - ``{}``
     - Extra environment for the TransferBench process, such as ``LD_LIBRARY_PATH``. Keys must be valid shell environment variable names.

Advanced
========

Under ``topology.advanced``:

.. list-table::
   :header-rows: 1
   :widths: 30 15 55

   * - Field
     - Default
     - Meaning
   * - ``message_size``
     - ``64M``
     - Transfer size per measurement: digits with an optional ``K``, ``M`` or ``G`` suffix, at most 1 TiB. A bare byte count must be a multiple of 4. Zero is rejected, with or without a suffix, because it makes TransferBench sweep a range of sizes instead of measuring one.
   * - ``queue_pairs``
     - ``4``
     - RDMA queue pairs per transfer.
   * - ``iterations``
     - ``10``
     - Measured iterations per pair.
   * - ``warmup_iterations``
     - ``3``
     - Unmeasured warmup iterations per pair.
   * - ``timeout``
     - derived
     - Seconds allowed for the TransferBench run. Omitted by default and derived from the number of pairs the run generates, so it tracks both coverage modes and the cluster size. Set it only to cap a run; a value too small for the work is logged as a warning, and a run killed at the timeout reports no results at all.
   * - ``master_port``
     - ``31337``
     - TCP port for the multi-rank bootstrap. The ``CVS_TOPO_TB_PORT`` environment variable overrides it.

See :doc:`/reference/configuration-files/network/index` for the other network suites.
