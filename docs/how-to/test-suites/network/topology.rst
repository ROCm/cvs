.. meta::
  :description: Run CVS topology validation to check GPU and backend NIC pairing across cluster nodes.
  :keywords: CVS, topology, GPU, NIC, TransferBench, ROCm, RDMA

*********************************
Run CVS topology validation tests
*********************************

``topology_validation`` checks node reachability and compares each logical GPU's closest active backend NIC across nodes. It uses the topology table printed by TransferBench.

Prerequisites
=============

- SSH key access to the nodes in the cluster file.
- TransferBench built with NIC support on each node. The suite looks in ``PATH``, ``<ROCm path>/bin``, ``/opt/rocm/bin``, the health suite's ``install_transferbench`` location (``/home/<user>/INSTALL/TransferBench``, where ``<user>`` is the cluster file ``username``), ``/opt/amdtools/transferbench`` and ``/opt/amdtools/rvs/bin``. Set ``CVS_TOPO_TB_BIN`` for any other location.
- ``lshw`` and ``rdma`` available on every node.

Set up config
=============

Copy the shipped config. It has no ``<changeme>`` values and runs without edits:

.. code:: bash

  cvs config copy topology/topology_config.json --output ~/cvs_workspace/topology/topology_config.json

See :doc:`/reference/configuration-files/network/topology` for its fields.

Run tests
=========

.. code:: bash

  cvs run topology_validation \
    --cluster_file ~/cvs_workspace/cluster.json \
    --config_file ~/cvs_workspace/topology/topology_config.json \
    --workspace ~/cvs_workspace --capture=tee-sys -vvv

Run on managed compute
----------------------

See :doc:`/how-to/run-on-managed-compute` to start CVS through a scheduler.

Test results
============

A pass means every GPU has an active closest backend NIC and the GPUs-per-NIC ratio and GPU-to-NIC pattern agree across nodes.

GPU-to-NIC pairing comes from the table TransferBench prints. TransferBench lists each GPU's single closest NIC, so a backend NIC that no GPU picks is still a backend NIC. The report notes it, and it is not a failure. A GPU that TransferBench pairs with a NIC outside the backend set, a front-end NIC or one deselected by ``CVS_TOPO_NICS``, is a failure that names that NIC and why it was excluded.

A reachable node whose TransferBench topology cannot be read fails the test and names ``CVS_TOPO_TB_BIN``. The test skips only when no node is reachable. When the nodes disagree on the GPUs-per-NIC ratio or the GPU-to-NIC pattern and no value has a majority, every node is flagged. Set ``CVS_TOPO_EXPECTED_GPUS`` and ``CVS_TOPO_EXPECTED_NICS`` to also check each node against known counts; see :ref:`topology-env-overrides`.

The :ref:`pytest report bundle <pytest-html-report-and-bundle>` includes the topology Run Deck and ``topology.json``. Scale-up admission is covered by preflight ``test_node_health``.

Troubleshooting
===============

.. list-table::
   :header-rows: 1

   * - Message
     - Action
   * - ``TransferBench not found`` or ``printed no NIC table``
     - Install a NIC-enabled TransferBench and set ``CVS_TOPO_TB_BIN`` if it is outside the search locations. The test fails on a node where it cannot be read.
   * - ``could not classify backend NICs``
     - Check ``lshw`` and ``rdma``; set ``CVS_TOPO_NICS`` if backend NICs cannot be inferred.
   * - ``expected N GPUs`` or ``expected N backend NICs``
     - The node's detected count differs from ``CVS_TOPO_EXPECTED_GPUS`` or ``CVS_TOPO_EXPECTED_NICS``. Check the node's hardware or the variable.
   * - ``has no closest backend NIC`` or ``is not Active``
     - Inspect the named GPU or NIC in the Run Deck.
   * - ``no GPU selects``
     - Informational. The NIC stays a backend NIC and is not a failure.
