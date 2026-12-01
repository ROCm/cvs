.. meta::
  :description: Run the CVS topology NIC bandwidth test to measure cross-node RDMA bandwidth for every NIC pair and find a weak cable, NIC, or uplink on an AMD Instinct cluster.
  :keywords: CVS, topology, NIC, RDMA, bandwidth, heatmap, TransferBench, AMD Instinct, ROCm, AMD, GPU, network

****************************************************
Run CVS topology NIC bandwidth tests
****************************************************

The topology ``nic_bandwidth`` suite measures RDMA bandwidth between every cross-node NIC pair with TransferBench, then compares each pair against the cluster median. A single weak pair points at one link, a NIC that is slow in every direction points at that NIC or its cable, and a node pair that is slow on every NIC points at an uplink or placement problem.

Run it after IB Perf passes, when you want to know which nodes to place a job on rather than whether the fabric works at all.

.. _topology-prerequisites:

Prerequisites
=============

- A cluster file with at least two nodes. The suite skips on a single node, because only cross-node pairs are measured.
- SSH key access from the machine where you run ``cvs``, as in your cluster file.
- ``amd-smi`` on every node, on ``PATH`` or at ``/opt/rocm/bin``. GPU discovery uses it.
- TransferBench on every node, on ``PATH`` or at the path you set in ``tb_binary``. The health suite's ``install_transferbench`` test can install it.
- Backend NICs with the link up. A NIC whose link is down, or that has no GPU in its own PCI domain (typically the management NIC), is left out and listed in the report with the reason.
- One IB port carrying the backend link on every node. TransferBench measures a whole run on a single port, so the suite picks the port that reaches the most nodes, breaking a tie on the number of NICs, and leaves out any NIC that does not have that port up, again with the reason in the report. When ``nic_filter`` is set, the port is chosen over the NICs the filter keeps, so a filter naming a NIC on a less common port is measured on that port.
- Passwordless ``sudo`` for ``dmesg`` on every node, for the host OS. The suite reads the kernel log around the measurement, because a GPU reset or a NIC/PCIe error during the run leaves the bandwidth numbers looking healthy. It checks by running ``sudo -n dmesg`` itself before the measurement, rather than assuming a general ``sudo`` rule covers it: a sudoers entry can permit other commands and still deny ``dmesg``. The check is non-interactive, so a rule that would prompt for a password counts as unavailable. Afterwards the suite judges each host on what its own kernel-log read returned, and accepts it only if real timestamped kernel lines came back. A read that was refused, cut short, empty, or answered with an error is reported with that error rather than passing as a clean log. A host whose kernel log cannot be read is reported as not checked and fails the test. This is separate from the ``use_sudo`` setting, which only decides whether TransferBench itself is launched under ``sudo``; leaving ``use_sudo`` at ``false`` does not remove this requirement.

Set up config
=============

Copy the shipped config and edit your copy:

.. code:: bash

   cvs config list                       # show config file paths
   cp <path>/topology/topology_config.json ./my_topology_config.json

The shipped defaults run everywhere. See :doc:`/reference/configuration-files/network/topology` for every field.

Run the tests
=============

.. code:: bash

   cvs run nic_bandwidth --cluster_file ./my_cluster.json \
           --config_file ./my_topology_config.json

Run on managed compute
----------------------

See :doc:`/how-to/run-on-managed-compute` for running CVS under a scheduler. This suite adds no scheduler-specific requirement.

Test results
============

The test fails when any pair, NIC, or node pair falls below ``flag_below_pct_of_median`` percent of the cluster median. Each failure names what is involved, and a NIC says whether it is slow sending, receiving, or both, because the two are separate faults.

It also fails, naming the node, when:

- a node could not be fully discovered: it was unreachable, its NIC probe found no RDMA devices or did not finish, no GPU PCI addresses were found, or TransferBench could not report its NIC table
- a node reported NICs but none CVS can address, for example every backend link is down. A dead fabric is a fault, not a reason the suite does not apply, so this fails rather than skips. A node left out only by your own ``nic_filter`` is out of scope rather than failed, but a filter that matches no NIC on any node fails the run
- a node produced no measurement, for example because it became unreachable after discovery
- the kernel log could not be read on a host, so that host was not checked for errors. The failure says whether ``sudo`` refused, the host stopped answering, the read timed out, or it came back empty, because those need different follow-up
- the kernel log shows GPU, NIC or PCIe errors during the measurement. The node they were found on is marked failed in the report, even where its bandwidth was fine

A node CVS could not measure is never silently dropped: good bandwidth on the remaining nodes does not certify a node that was never tested.

The run writes ``topology.json`` with the full matrix, the flagged entries, and any node the run could not validate or left out of scope, next to the run's other artefacts.

The Run Deck adds a ``nic_bandwidth`` group:

- a **cluster-wide NIC-to-NIC grid**, every source NIC against every destination NIC
- a **per-node heatmap** for each node, its own NICs against every peer NIC. Under ``quick`` coverage only the reference nodes send, so every other node gets the reverse view instead, its own NICs against each source NIC, with the axes labelled accordingly
- a **node-to-node rollup**, the worst NIC pair between each ordered node pair

Cells show bandwidth as a percentage of the cluster median, so one threshold reads the same on any cluster. Colour runs from red through orange and yellow-green to green as a pair approaches the median; red is below the threshold.

A node whose NICs were all excluded still appears, marked as not measured, with the reason for each NIC. A node your ``nic_filter`` left out is marked as not in scope instead, since it does have backend NICs. A node that failed validation appears marked failed, with the reason: one CVS could not discover, one left without an addressable NIC, one lost before the measurement, or one whose kernel log could not be read. A node whose bandwidth was fine but whose kernel log was not read is marked failed and keeps its heatmap, so the report never disagrees with the test result.

The Run Deck group and ``topology.json`` are written even when nothing could be measured, so a failed run still says which nodes went untested and why: the deck marks each node, and ``topology.json`` lists them under ``unvalidated`` and ``out_of_scope``.

Same-node cells are blank. Only cross-node pairs are measured: TransferBench's ``nicp2p`` preset cannot skip NIC self-loopback, and a loopback run has been implicated in a host-fatal machine check, so CVS generates its own transfer list that never pairs a node with itself.

See :doc:`/how-to/test-suites/index` for common ``cvs run`` flags, the report bundle, and the workflow.
