.. meta::
  :description: Run CVS topology validation to check GPU and backend NIC pairing across cluster nodes.
  :keywords: CVS, topology, GPU, NIC, TransferBench, ROCm, RDMA

*********************************
Run CVS topology validation tests
*********************************

``topology_validation`` checks node reachability, compares each logical GPU's closest active backend NIC across nodes, and validates backend NIC cabling through LLDP. It uses the topology table printed by TransferBench.

Prerequisites
=============

- SSH key access to the nodes in the cluster file.
- TransferBench built with NIC support on each node for primary pairing. The health suite's ``install_transferbench`` step installs it, but its default ``/home/{user-id}/INSTALL/TransferBench`` path is outside this suite's search locations. Set ``CVS_TOPO_TB_BIN`` to that binary when needed. If TransferBench is unavailable, the suite uses PCI-topology fallback.
- ``amd-smi`` or ``rocm-smi`` available on every node for PCI-topology fallback.
- ``lshw`` and ``rdma`` available on every node.
- ``lldpd`` running on every node, with ``lldpcli`` reachable through passwordless sudo or membership in the ``_lldpd`` group, and LLDP enabled on switch ports. CVS does not install it. If ``lldpcli`` is missing on every node, ``test_rail_validation`` skips.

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

GPU-to-NIC pairing comes from the table TransferBench prints. TransferBench lists each GPU's single closest NIC, so a backend NIC that no GPU picks is still a backend NIC. The report notes it, and it is not a failure. For a node where TransferBench cannot be read, or lists no NIC at all for a GPU, the suite pairs by PCI topology instead and reports an advisory naming the node and the reason. A GPU that TransferBench pairs with a NIC outside the backend set, a front-end NIC or one deselected by ``CVS_TOPO_NICS``, is a failure that names that NIC and why it was excluded; it is not re-paired. The Run Deck, the Resolved settings table and ``topology.json`` record the pairing source for each node (``transferbench`` or ``pci_fallback``). The test skips only when neither source works. The :ref:`pytest report bundle <pytest-html-report-and-bundle>` includes the topology Run Deck and ``topology.json``. Scale-up admission is covered by preflight ``test_node_health``.

Rails
-----

A rail is the LLDP switch (system name and chassis ID) reached by each backend NIC. With several switches, GPU *N* must reach the same switch on every node or the run fails. With one switch, CVS compares each GPU's NIC subnet and reports differences as advisories that do not fail the run. ``topology.json`` includes NIC-to-switch-port wiring and a NIC-to-IPv4 map.

NIC bandwidth
-------------

After the rail checks, the suite measures RDMA bandwidth between every cross-node NIC pair with TransferBench and compares each pair against the cluster median. A single weak pair points at one link, a NIC that is slow in every direction points at that NIC or its cable, and a node pair slow on every NIC points at an uplink or placement problem.

TransferBench measures a whole run on one IB port, so the suite picks the port that reaches the most nodes, breaking a tie on the number of NICs, and leaves out any NIC that does not have that port up, with the reason in the report. Only cross-node pairs are measured: the ``nicp2p`` preset cannot skip NIC self-loopback, and a loopback run has been implicated in a host-fatal machine check, so CVS generates its own transfer list that never pairs a node with itself.

``coverage`` decides how much is measured. ``full`` measures every cross-node pair, ``quick`` measures from two reference nodes on different rails where LLDP allows, and ``auto`` uses ``full`` up to 64 nodes and ``quick`` above. The run is timed against ``advanced.timeout``; leave it unset and CVS derives one from the number of pairs, and warns when a value you set cannot cover the work.

The stage fails when any pair, NIC, or node pair falls below ``flag_below_pct_of_median`` percent of the cluster median, and a NIC says whether it is slow sending, receiving, or both, because the two are separate faults. It also fails, naming the node, when a node could not be discovered, reported NICs but none CVS can address, or produced no measurement. A node CVS could not measure is never silently dropped: good bandwidth on the remaining nodes does not certify a node that was never tested. A node left out by ``CVS_TOPO_NICS`` is reported as out of scope rather than failed, but an override that matches no NIC on any node fails the run.

The Run Deck adds a cluster-wide NIC-to-NIC grid, a node-to-node rollup of the worst pair between each ordered node pair, and a per-node heatmap. Cells show bandwidth as a percentage of the cluster median, so one threshold reads the same on any cluster. ``topology.json`` carries the full matrix and the flagged entries under ``nic_bandwidth``.

The stage skips when fewer than two nodes have backend NICs, since only cross-node pairs are measured.

Troubleshooting
===============

.. list-table::
   :header-rows: 1

   * - Message
     - Action
   * - ``TransferBench not found`` or ``printed no NIC table``
     - Install a NIC-enabled TransferBench and set ``CVS_TOPO_TB_BIN`` if it is outside the search path.
   * - ``could not classify backend NICs``
     - Check ``lshw`` and ``rdma``; set ``CVS_TOPO_NICS`` if backend NICs cannot be inferred.
   * - ``has no netdev/IPv4``
     - Check the NIC network address and set ``CVS_TOPO_NICS`` to backend NICs with IPv4 addresses.
   * - ``has no closest backend NIC`` or ``is not Active``
     - Inspect the named GPU or NIC in the Run Deck.
   * - ``used the PCI-topology fallback``
     - TransferBench could not be read, or listed no NIC for a GPU. Check the reason in the message and the TransferBench output on that node.
   * - ``no GPU selects``
     - Informational. The NIC stays a backend NIC and is not a failure.
   * - ``lldpcli not found``
     - Install and enable ``lldpd`` on the node.
   * - ``printed no neighbour JSON``
     - Start ``lldpd`` and check passwordless sudo access to ``lldpcli``.
   * - ``has no LLDP neighbour``
     - Check the cable and LLDP on the switch port.
   * - ``shares switch`` and ``port``
     - Correct the cabling to use a unique switch port.
   * - ``share rail`` or ``GPU N is on``
     - Recable the backend NICs to match the other nodes.
   * - ``is below threshold``
     - Inspect the named NIC pair, NIC or node pair in the Run Deck heatmaps, then the cable and switch port behind it.
   * - ``has no addressable backend NIC``
     - Every backend link on that node is down or on another IB port. Check the link state and port.
   * - ``was not measured``
     - The node dropped out after discovery. Check its connectivity and the reduced-coverage warnings in the run log.
   * - ``CVS_TOPO_NICS matched no usable NIC``
     - The override names no NIC that exists and is up on any node. Correct it or unset it.
