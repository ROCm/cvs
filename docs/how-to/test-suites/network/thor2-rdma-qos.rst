.. meta::
  :description: Validate Broadcom Thor2 (BCM57608/BCM57504) RDMA NIC QoS control-plane settings on AMD Instinct GPU cluster nodes using CVS host configuration checks.
  :keywords: CVS, Thor2, Broadcom, RDMA, RoCE, QoS, PFC, ETS, DCQCN, niccli, AMD Instinct, host config

*****************************************************
Validate Thor2 RDMA NIC QoS settings (host_configs)
*****************************************************

The ``host_configs`` test suite includes a Thor2 RDMA QoS check that validates the
control-plane configuration of Broadcom Thor2 NICs (BCM57608, BCM57504) on every
cluster node. CVS does not modify any NIC settings — it only verifies that the
configuration already applied to the NIC matches the expected values in the config
file.

This page explains the QoS concepts behind each parameter so that you can fill in
the config file with the correct values for your cluster.

Background
==========

RoCE (RDMA over Converged Ethernet) is sensitive to network congestion. Unlike TCP,
it does not retransmit lost packets — a dropped packet corrupts the RDMA transfer.
To protect RoCE traffic, the network and NICs must be configured with:

- **PFC (Priority Flow Control)** — a lossless Ethernet mechanism that sends a
  pause frame to the upstream switch when a priority queue fills up, preventing
  packet drops for that priority.
- **ETS (Enhanced Transmission Selection)** — a bandwidth scheduling mechanism
  that allocates minimum bandwidth percentages to traffic classes (TCs) so RoCE
  and IP traffic share the link fairly.
- **ECN / DCQCN** — Explicit Congestion Notification lets switches mark packets
  when queues build up. The NICs respond by reducing their send rate
  (Data Center Quantized Congestion Notification).
- **DSCP markings** — Differentiated Services Code Point values in the IP header
  classify packets so switches and NICs can apply the right QoS treatment.

The Broadcom Thor2 NIC ships with default settings tuned for RoCE. The CVS check
validates that these defaults (or your site-specific overrides) are in place on
every node before you run RCCL or other distributed workloads.

.. _thor2-nic-indices:

Finding NIC indices
===================

The ``niccli`` tool addresses NICs by index, not by PCI address. To find the indices
of your RDMA NICs, run this script on a cluster node:

.. code:: bash

   for dev in $(rdma link show | grep <netdev_prefix> | awk '{print $NF}'); do
     pci=$(basename $(readlink /sys/class/net/$dev/device))
     idx=$(sudo niccli --list | awk -v p="$pci" 'tolower($0) ~ tolower(p) {gsub(/\)/,"",$1); print $1}')
     echo "$idx  $dev  $pci"
   done

Replace ``<netdev_prefix>`` with the netdev prefix for your backend NICs (for
example ``benic`` on Dell systems). The output lists the niccli index, netdev name,
and PCI address for each RDMA NIC. Use these indices in the ``nic_indices`` config
field.

If you leave ``nic_indices`` empty, CVS auto-detects indices by cross-referencing
``ibv_devices`` sysfs paths with ``niccli --list``.

Set up config
=============

Enable the Thor2 block in your ``host_config.json``:

.. code:: json

   "rdma_qos": {
     "enabled": true,
     "thor2": {
       "enabled": true,
       "nic_indices": [1, 7, 8, 9, 10, 12, 13, 14]
     }
   }

Then fill in the expected values as described below.

Run
===

Run the host configuration check using the following command.

.. code:: bash

   cvs run host_configs --cluster_file <cluster.json> --config_file <host_config.json>

Config field reference
======================

nic_indices
-----------

The niccli indices of the backend RDMA NICs to check. Leave empty (``[]``) to
auto-detect. See :ref:`thor2-nic-indices` above for how to find these values.

prio_map
--------

**Command:** ``niccli -i <idx> qos --ets --show`` → ``PRIO_MAP`` line

Maps each 802.1p user priority (0–7) to a traffic class (TC). The format is a
space-separated list of ``priority:tc`` pairs.

Default: ``0:0 1:0 2:0 3:1 4:0 5:0 6:0 7:2``

This means:

- Priority 3 → TC 1 (RoCE data traffic)
- Priority 7 → TC 2 (CNP — Congestion Notification Packets, strict priority)
- All other priorities → TC 0 (general IP traffic)

tc_bandwidth
------------

**Command:** ``niccli -i <idx> qos --ets --show`` → ``TC Bandwidth`` line

The minimum bandwidth guarantee for each TC as a percentage, allocated by ETS.
The format is a space-separated list in TC order (TC0 TC1 TC2 ...).

Default: ``50% 50% 0%``

This means TC 0 (IP) and TC 1 (RoCE) each get a minimum of 50% of link bandwidth.
TC 2 (CNP) has 0% because it uses strict priority scheduling (see ``tsa_map``) and
drains ahead of other traffic regardless of bandwidth allocation.

tsa_map
-------

**Command:** ``niccli -i <idx> qos --ets --show`` → ``TSA_MAP`` line

The scheduling algorithm for each TC. The format is a space-separated list of
``tc:algorithm`` pairs.

Default: ``0:ets 1:ets 2:strict``

- ``ets`` — weighted fair queuing; the TC competes for bandwidth according to
  ``tc_bandwidth``.
- ``strict`` — strict priority; this TC always drains before any ``ets`` TC.
  TC 2 (CNP) uses strict priority so congestion signals are never delayed by
  competing traffic.

pfc_enabled
-----------

**Command:** ``niccli -i <idx> qos --ets --show`` → ``PFC enabled`` line

A decimal bitmask of priorities that have PFC enabled. Each bit position
corresponds to a priority (bit 0 = priority 0, bit 3 = priority 3, etc.).

Default: ``3``

Binary ``00000011`` means PFC is enabled on priorities 0 and 1. For RoCE, PFC is
typically enabled on the priority carrying RoCE data (priority 3 in this setup).
Check this value against your switch configuration — the PFC-enabled priorities
must match on both the NIC and the switch port.

app_tlv
-------

**Command:** ``niccli -i <idx> qos --ets --show`` → ``APP TLV`` section

Application TLV entries advertised via LLDP DCBX. These tell the connected switch
which DSCP values or UDP ports map to which priority.

Default entries:

- Priority 7, Selector 5 (DSCP), DSCP 48 — CNP traffic
- Priority 3, Selector 5 (DSCP), DSCP 26 — RoCE data traffic
- Priority 3, Selector 3 (UDP/DCCP), port 4791 — RoCE UDP port

``Selector 5`` means the classification is based on the DSCP field in the IP
header. ``Selector 3`` means the classification is based on a Layer 4 UDP or DCCP
port number. Port 4791 is the standard RoCE v2 UDP port.

tc_rate_limit
-------------

**Command:** ``niccli -i <idx> qos --ets --show`` → ``TC Rate Limit`` line

Maximum transmit rate for each TC as a percentage of link speed. ``100%`` means
no rate limiting for that TC.

Default: ``100% 100% 100% 0% 0% 0% 0% 0%``

dscp_roce
---------

**Command:** ``niccli -i <idx> qos --dscp2prio``

The DSCP-to-priority mapping entry for RoCE data traffic. This entry must be
present in the dscp2prio table so that the NIC applies the correct priority to
outbound RoCE packets.

Default: ``priority:3 dscp:26``

DSCP 26 (CS3) is the standard DSCP value for RoCE data. Priority 3 maps to TC 1
(RoCE TC) per ``prio_map``.

dscp_cnp
--------

**Command:** ``niccli -i <idx> qos --dscp2prio``

The DSCP-to-priority mapping entry for CNP (Congestion Notification Packet) traffic.

Default: ``priority:7 dscp:48``

DSCP 48 (CS6) is the standard DSCP value for CNP packets. Priority 7 maps to TC 2
(strict priority TC) per ``prio_map``, ensuring CNP packets are never delayed.

pri3_tc1
--------

**Command:** ``niccli -i <idx> qos --listmap --pri2cos``

Verifies that priority 3 is mapped to TC 1 in the hardware queue assignment table.

Default: ``3         1``

The spacing matches the niccli output format exactly. This confirms that the
priority-to-TC mapping is applied in the hardware, consistent with ``prio_map``.

pri7_tc2
--------

**Command:** ``niccli -i <idx> qos --listmap --pri2cos``

Verifies that priority 7 is mapped to TC 2 in the hardware queue assignment table.

Default: ``7         2``

bidi_optimization
-----------------

**Command:** ``niccli -i <idx> qos --listmap --pri2cos``

RoCE Bi-Directional Optimization improves throughput when both ends of a connection
send simultaneously (bidirectional traffic). It is enabled or disabled via an NVM
option.

Default expected: ``RoCE Bi-Di Optimization : Enabled``

To enable this on a node:

.. code:: bash

   sudo niccli -i <idx> nvm --setoption enable_roce_bidi_optimization --value 1

A reboot or driver reload is required after changing NVM options.

NVM parameters
==============

NVM (Non-Volatile Memory) parameters are firmware-level settings that persist
across reboots. They are read with ``niccli -i <idx> nvm --getoption <name>``.

support_rdma
------------

Controls whether RDMA is enabled on the NIC. Must be ``True`` (value 1) for RoCE
to function. On BCM57608 NICs this is set to 1 by the Broadcom installer. On
BCM574XX NICs the default is 0 (disabled).

Default expected: ``True``

performance_profile
-------------------

Selects the internal NIC performance tuning profile. Two profiles are available:

- ``Default`` (value 0) — optimized for non-RoCE (L2/IP) traffic
- ``RoCE`` (value 1) — optimized for RoCE traffic

Broadcom recommends the RoCE profile for clusters running RDMA workloads.

Default expected: ``RoCE``

To set the RoCE profile:

.. code:: bash

   sudo niccli -i <idx> nvm --setoption performance_profile --value 1

pcie_relaxed_ordering
---------------------

Controls PCIe relaxed ordering for DMA operations. Enabling this can improve
throughput by allowing the PCIe fabric to reorder transactions. Some platforms
report ``Auto`` rather than ``Enabled`` — set the config value to match what your
hardware reports.

Default expected: ``Enabled``

enable_sriov
------------

Controls SR-IOV (Single Root I/O Virtualization). Set this field to ``Enabled`` or
``Disabled`` to validate the SR-IOV state. Set to ``null`` to skip the check.

Default: ``null`` (skip)
