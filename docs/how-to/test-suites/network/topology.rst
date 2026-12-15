.. meta::
  :description: Run CVS topology validation to check GPU and backend NIC pairing across cluster nodes.
  :keywords: CVS, topology, GPU, NIC, TransferBench, ROCm, RDMA

*********************************
Run CVS topology validation tests
*********************************

``topology_validation`` checks node reachability, compares each logical GPU's closest active backend NIC across nodes, and validates backend NIC cabling through LLDP. It uses the topology table printed by TransferBench.

Prerequisites
=============

Meet the following prerequisites before running topology validation.

- TransferBench built with NIC support on each node. The suite looks in ``PATH``, ``<ROCm path>/bin``, ``/opt/rocm/bin``, the health suite's ``install_transferbench`` location (``/home/<user>/INSTALL/TransferBench``, where ``<user>`` is the cluster file ``username``), ``/opt/amdtools/transferbench`` and ``/opt/amdtools/rvs/bin``. Set ``CVS_TOPO_TB_BIN`` for any other location.
- ``lshw`` and ``rdma`` available on every node.
- ``lldpd`` running on every node, with ``lldpcli`` reachable through passwordless sudo or membership in the ``_lldpd`` group, and LLDP enabled on switch ports. CVS does not install it. If ``lldpcli`` is missing on every node, ``test_rail_validation`` skips.
- The nodes able to open TCP connections to each other on their cluster-file addresses, on port 31337 for the bandwidth measurement and 18515 for the latency one. Both are configurable; see :ref:`topology-env-overrides`.
- ``traceroute`` on every node, only if you set ``traceroute`` to ``true`` in the config.

Set up config
=============

Copy the shipped config. It has no ``<changeme>`` values and runs without edits:

.. code:: bash

  cvs config copy topology/topology_config.json --output ~/cvs_workspace/topology/topology_config.json

See :doc:`/reference/configuration-files/network/topology` for its fields.

Run tests
=========

Run topology validation using the following command.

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

Rails
-----

A rail is the LLDP switch (system name and chassis ID) reached by each backend NIC. With several switches, GPU *N* must reach the same switch on every node or the run fails. With one switch, CVS compares each GPU's NIC subnet and reports differences as advisories that do not fail the run. ``topology.json`` includes NIC-to-switch-port wiring and a NIC-to-IPv4 map.

NIC bandwidth
-------------

After the rail checks, the suite measures RDMA bandwidth between every cross-node NIC pair with TransferBench and compares each pair against the cluster median. A single weak pair points at one link, a NIC that is slow in every direction points at that NIC or its cable, and a node pair slow on every NIC points at an uplink or placement problem.

TransferBench measures a whole run on one IB port, so the suite picks the port that reaches the most nodes, breaking a tie on the number of NICs, and leaves out any NIC that does not have that port up, with the reason in the report. Only cross-node pairs are measured: the ``nicp2p`` preset cannot skip NIC self-loopback, and a loopback run has been implicated in a host-fatal machine check, so CVS generates its own transfer list that never pairs a node with itself.

The measurement is one TransferBench run with a rank on every node, so the ranks join rank 0 over an ordinary TCP connection before any RDMA starts. That connection goes to rank 0's cluster-file address on port 31337 (``CVS_TOPO_TB_PORT``), not to a backend NIC, so the nodes have to reach each other there and the port must not be blocked between them.

``coverage`` decides how much is measured. ``full`` measures every cross-node pair, ``quick`` measures from two reference nodes on different rails where LLDP allows, and ``auto`` uses ``full`` up to 64 nodes and ``quick`` above. The run is timed against ``advanced.timeout``; leave it unset and CVS derives one from the number of pairs, and warns when a value you set cannot cover the work.

The stage fails when any pair, NIC, or node pair falls below ``flag_below_pct_of_median`` percent of the cluster median, and a NIC says whether it is slow sending, receiving, or both, because the two are separate faults. It also fails, naming the node, when a node could not be discovered, reported NICs but none CVS can address, or produced no measurement. A node CVS could not measure is never silently dropped: good bandwidth on the remaining nodes does not certify a node that was never tested. A node left out by ``CVS_TOPO_NICS`` is reported as out of scope rather than failed, but an override that matches no NIC on any node fails the run.

The Run Deck adds a cluster-wide NIC-to-NIC grid, a node-to-node rollup of the worst pair between each ordered node pair, and a per-node heatmap. Cells show bandwidth as a percentage of the cluster median, so one threshold reads the same on any cluster. ``topology.json`` carries the full matrix and the flagged entries under ``nic_bandwidth``.

The stage skips when fewer than two nodes have backend NICs, since only cross-node pairs are measured.

Switch proximity
----------------

``test_proximity`` estimates how many switches separate each node pair, so you can place a job on nodes that are close together. It runs only when LLDP found more than one switch. On a single-switch fabric every pair is one hop by construction, so the stage skips with that reason and the report shows 1 hop for every pair.

Switches do not answer RDMA, so a hop count cannot be measured directly and is inferred from latency. CVS measures one ``ib_write_lat`` per cross-node NIC pair, at a fixed 8-byte message size and 2000 iterations so results compare across clusters. Pairs whose two NICs report the same LLDP switch cross exactly one switch, and the median of those is the baseline. The remaining latencies are grouped into tiers above it, each tier a further two switches, giving 1, 3 and 5 hops. A node pair is reported at the lowest hop count any of its NIC pairs achieved, because that is the best path a job would use.

The estimated delay per switch is half the average step between tiers. It is an average that **includes the cable** either side of the switch, not a pure switch latency. With only one tier there is no step to measure and the report says so rather than printing zero.

CVS reports what it cannot answer instead of guessing. With no same-switch pair the tiers are still shown but no hop count is claimed, because nothing ties the lowest tier to one switch. If the latencies split into more tiers than a Clos fabric produces, the spread is noise rather than hops and no hop count is reported. A pair that shares a switch yet is slower than the other one-switch pairs is reported as a bad link and left out of the baseline, rather than being allowed to create a tier of its own. When every same-switch pair is slow there is none left to re-anchor on, so the hop counts are still reported but the report says they rest on a baseline it cannot vouch for. A pair slower than the others at its own hop count is reported as congestion or a longer path.

Pairs follow the same ``coverage`` setting as the bandwidth matrix, cross-node only, and each pair is measured once because latency is symmetric. Under ``quick`` the two reference nodes would otherwise serialize the whole run, so CVS keeps every same-switch pair and samples the rest. Measurements run in rounds in which no NIC appears twice, so each is taken on an otherwise idle NIC. Every process carries its own timeout, so none outlives the run even if the connection to the node drops; the stage fails if one is still running afterwards.

``ib_write_lat`` comes from perftest. CVS looks in ``PATH``, ``/usr/bin``, ``/usr/local/bin``, ``/opt/perftest/bin`` and the ibperf suite's own install location (``/home/<user>/INSTALL/perftest``), and skips with that list when it is on fewer than two nodes.

Before any RDMA happens, ``ib_write_lat`` exchanges queue-pair details over an ordinary TCP connection. CVS points that at the node address from the cluster file, not at the backend NIC's own address: on a routed fabric the backend NICs are point-to-point ``/31`` links towards the switch and carry no host-to-host IP traffic, so dialling them never connects. Which link is measured is fixed by the RDMA device and GID index, so this changes only the rendezvous. The nodes therefore need to reach each other on their cluster-file addresses, and the latency port (18515 by default, ``CVS_TOPO_LAT_PORT``) must not be blocked between them. Set ``traceroute`` to ``true`` to also record ``traceroute`` output between NIC addresses: one trace per node pair, up to 64, run one at a time. These switches often do not answer it, so it is supporting evidence in ``topology.json``, never decides a result, and a fabric that stays silent spends the run's time without adding to the measurement.

The Run Deck adds a node-by-node grid colored by estimated switch count, with the latency and its distance from the baseline on each cell's hover, plus the proximity groups and a hostfile ordering hint. ``topology.json`` carries the tiers, the per-switch estimate, every measured pair and the nodes that went unmeasured, under ``proximity``.

Troubleshooting
===============

Use the following table to diagnose common failures.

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
   * - ``no LLDP neighbour could be read``
     - ``test_proximity`` has no switch map, because rail validation could not read LLDP on any node. Fix ``test_rail_validation`` first; this is not the same as a single-switch fabric, and no hop count is claimed.
   * - ``Couldn't connect to`` in the run log
     - The nodes cannot reach each other on their cluster-file addresses, or the latency port is blocked. Check both, and ``CVS_TOPO_LAT_PORT`` if the port is in use.
   * - ``ib_write_lat was not found``
     - Install perftest, or put ``ib_write_lat`` on ``PATH`` on every node. ``test_proximity`` skips when it is on fewer than two.
   * - ``one-switch baseline could not be established``
     - No NIC pair shares an LLDP switch, so no hop count is claimed. Check LLDP wiring in ``test_rail_validation`` first.
   * - ``more than the ... a Clos fabric produces``
     - Latency did not separate into clean tiers, so no hop count is reported. Re-run on an idle cluster; a loaded one adds spread that looks like extra tiers.
   * - ``shares a switch but is slower``
     - That NIC pair is on one switch yet slower than its peers. Check the cable and the switch port for both NICs.
   * - ``is slower than the other pairs``
     - That NIC pair is behind the others at the same hop count. Re-run on an idle cluster to rule out congestion, then check the cable and both switch ports.
   * - ``every LLDP-confirmed one-switch pair is slower``
     - No healthy same-switch pair was left to calibrate against, so the hop counts are provisional. Fix the one-switch pairs reported above this message, then re-run.
   * - ``an ib_write_lat process outlived the run``
     - A measurement process is still running on the named node. Check it, and the node's load, before trusting that run's latencies.
