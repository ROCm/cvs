.. meta::
  :description: Learn how CVS scales parallel SSH execution from small labs to thousands of nodes using gevent sharding, and how to tune performance with environment variables.
  :keywords: CVS, ROCm, AMD, AMD Instinct, scalability, performance, parallel SSH, sharding, gevent, cluster, CVS_HOSTS_PER_SHARD, CVS_WORKERS_PER_CPU, CVS_TOPO_NICS, CVS_TOPO_GID_INDEX, CVS_TOPO_TB_BIN, CVS_TOPO_ROCM_PATH, CVS_TOPO_TB_PORT, CVS_TOPO_LAT_PORT

***********************************************************************
Cluster Validation Suite (CVS) scalability and parallel SSH performance
***********************************************************************

CVS automatically scales to handle clusters from small lab setups to large enterprise deployments with thousands of nodes.

Parallel execution
==================

CVS runs cluster-wide SSH concurrently—it does not connect to hosts one at a time.

- **Default (up to 32 hosts)**: A single process uses gevent-based concurrent SSH (``ParallelSSHClient``) across all hosts.
- **Large host lists** (more than 32 hosts, or ``CVS_HOSTS_PER_SHARD``): CVS additionally splits hosts into shards and runs each shard in a separate worker process. Each worker still uses gevent concurrency inside the process.
- **Results**: Output is merged while preserving the original host order.

**Example:** with 50 hosts and default settings, CVS:

- Splits hosts into shards of 32
- Runs each shard in a parallel worker process (gevent concurrency within each shard)
- Merges results maintaining original host order

**Example:** with 8 hosts, CVS runs one gevent-based ``ParallelSSHClient`` over all hosts—no process sharding.

Environment variables
=====================

Configure CVS parallel SSH operations and optimize performance for your cluster size:

``CVS_HOSTS_PER_SHARD`` (default: 32)
-------------------------------------

When the host count exceeds this value, CVS splits work across multiple worker processes. Each process still uses gevent-based concurrent SSH. Lower the value to enable process sharding on smaller clusters; set ``0`` to disable process sharding (always one gevent client in the parent process).

.. code:: bash

  export CVS_HOSTS_PER_SHARD=64  # Process 64 hosts per shard instead of default 32

``CVS_WORKERS_PER_CPU`` (default: 4)
------------------------------------

Sets the number of worker processes per CPU core for parallel operations. The total number of workers is calculated as ``CPU_COUNT * CVS_WORKERS_PER_CPU``.

.. code:: bash

  export CVS_WORKERS_PER_CPU=8  # Use 8 workers per CPU core instead of default 4

Topology validation overrides (``CVS_TOPO_*``)
----------------------------------------------

The topology suite reads these values on the CVS host. Leave them unset to use inference and defaults.

.. list-table::
   :header-rows: 1

   * - Variable
     - Value
     - Effect when set
   * - ``CVS_TOPO_NICS``
     - Comma-separated RDMA device names
     - Selects backend NICs; PCI-topology fallback still probes ``lshw``.
   * - ``CVS_TOPO_GID_INDEX``
     - Non-negative integer
     - Replaces the inferred RoCE v2 IPv4-mapped GID index.
   * - ``CVS_TOPO_TB_BIN``
     - Absolute binary or directory path
     - Replaces the TransferBench search through ``PATH``, ROCm ``bin``, ``/opt/rocm/bin`` and ``/opt/amdtools/transferbench``.
   * - ``CVS_TOPO_ROCM_PATH``
     - Absolute path
     - Replaces ROCm path detection.
   * - ``CVS_TOPO_TB_PORT``
     - Port 1–65535
     - Replaces the default TransferBench master port for later checks.
   * - ``CVS_TOPO_LAT_PORT``
     - Port 1–65535
     - Replaces the default latency port for later checks.

Performance tuning examples
===========================

The following examples show recommended settings for common cluster sizes.

For large clusters (1,000 or more nodes):

.. code:: bash

  export CVS_HOSTS_PER_SHARD=64
  export CVS_WORKERS_PER_CPU=6

For smaller clusters or resource-constrained environments:

.. code:: bash

  export CVS_HOSTS_PER_SHARD=16
  export CVS_WORKERS_PER_CPU=2

Recommended settings by cluster size
------------------------------------

- **Large clusters (1,000+ nodes)**: ``CVS_HOSTS_PER_SHARD=64``, ``CVS_WORKERS_PER_CPU=6-8``
- **Medium clusters (fewer than 1,000 nodes)**: Default values (32 hosts per shard, 4 workers per CPU) work well for most cases
- **Small clusters (fewer than 32 nodes)**: Defaults use single-process gevent concurrency; tune ``CVS_HOSTS_PER_SHARD`` only if you want process sharding at smaller host counts
- **Resource-constrained systems**: Lower both values to reduce memory and CPU usage
