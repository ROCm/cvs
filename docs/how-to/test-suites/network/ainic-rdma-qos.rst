.. meta::
  :description: Validate AMD AI NIC Pollara 400 (AINIC) RDMA QoS control-plane settings on AMD Instinct GPU cluster nodes using CVS host configuration checks.
  :keywords: CVS, AINIC, Pollara, AMD AI NIC, RDMA, RoCE, QoS, PFC, DSCP, DCQCN, nicctl, AMD Instinct, host config

***********************************************************
Validate AINIC RDMA NIC QoS settings (host_configs)
***********************************************************

The ``host_configs`` test suite includes an AINIC RDMA QoS check that validates
the control-plane configuration of AMD AI NIC Pollara 400 adapters on every
cluster node. CVS does not modify any NIC settings — it only verifies that the
configuration already applied to the NIC matches the expected values in the
config file.

This page explains the QoS concepts behind each parameter so that you can fill
in the config file with the correct values for your cluster.

Background
==========

RoCE (RDMA over Converged Ethernet) requires lossless Ethernet. The AMD AI NIC
Pollara 400 supports three mechanisms for this:

- **PFC (Priority Flow Control)** — a lossless Ethernet mechanism that prevents
  packet drops for specific priority queues by signaling pause frames to the
  upstream switch.
- **DSCP and PCP classification** — maps the DSCP value (or 802.1p PCP value) of
  incoming packets to an internal priority queue. The correct classification
  ensures RoCE, CNP, and control traffic each land in the right queue.
- **DCQCN (Data Center Quantized Congestion Notification)** — a rate-control
  algorithm for RoCE. When ECN-marked packets arrive, the receiver sends
  Congestion Notification Packets (CNP) back to the sender, which reduces its
  transmission rate. DCQCN is disabled by default and must be explicitly enabled.

For AI backend scale-out networks, traffic separates into three categories:

- **ROCEv2 / RDMA** — bulk data transfer, priority 3, DSCP 26
- **CNP (Congestion Notification Packets)** — congestion signals, priority 7, DSCP 48
- **CTS (RCCL Credit-to-Send control traffic)** — RCCL control path, separate priority

The network switch must be configured with matching DSCP and PCP markings and PFC
settings. CVS validates only the NIC side.

Set up config
=============

Enable the AINIC block in your ``host_config.json``:

.. code:: json

   "rdma_qos": {
     "enabled": true,
     "ainic": {
       "enabled": true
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

pfc block
---------

Validated via ``nicctl show port`` and ``nicctl show qos``.

pause_type
~~~~~~~~~~

The PFC pause mechanism. Set to ``pfc`` to enable per-priority flow control.
With plain ``pause``, the entire port is paused — not per-priority.

Default: ``pfc``

rx_pause / tx_pause
~~~~~~~~~~~~~~~~~~~

Whether the NIC processes incoming PFC pause frames (``rx_pause``) and
transmits pause frames when its receive buffers fill (``tx_pause``). Both
must be ``enabled`` for a lossless RoCE configuration.

Default: ``enabled``

To configure:

.. code:: bash

   nicctl update port --pause-type pfc --rx-pause enable --tx-pause enable

pfc_priority_bitmap
~~~~~~~~~~~~~~~~~~~

**Command:** ``nicctl show qos pfc``

A bitmask indicating which priorities have no-drop (lossless) behavior
enabled. Bit N set means priority N is no-drop. For example, ``0x8`` = binary
``00001000`` = priority 3 no-drop (the RoCE data priority). The AMD AI NIC
currently supports up to 2 no-drop classes.

Default: ``0x8``

To configure:

.. code:: bash

   nicctl update qos pfc --priority 3 --no-drop enable

qos block
---------

classification_type
~~~~~~~~~~~~~~~~~~~

**Command:** ``nicctl show qos``

Whether incoming packets are classified by their DSCP field (``dscp``) or
their 802.1p PCP field (``pcp``). Backend AI networks use DSCP classification.
The classification type must be set before configuring priority mappings.

Default: ``dscp``

To configure:

.. code:: bash

   nicctl update qos --classification-type dscp

dscp_to_priority
~~~~~~~~~~~~~~~~

**Command:** ``nicctl show qos dscp-to-priority``

A list of DSCP-to-priority mapping entries. Each entry specifies a DSCP value
and the priority queue it maps to. These mappings determine how incoming packets
are classified into the NIC's internal priority queues.

Default entries:

- ``dscp: 26, priority: 3`` — RoCE data traffic (DSCP CS3)
- ``dscp: 48, priority: 7`` — CNP packets (DSCP CS6)

To configure:

.. code:: bash

   nicctl update qos dscp-to-priority --dscp 26 --priority 3
   nicctl update qos dscp-to-priority --dscp 48 --priority 7

cts_dscp / cts_prio
~~~~~~~~~~~~~~~~~~~

**Command:** ``nicctl show qos``

DSCP value and priority queue for CTS (Credit-to-Send) traffic. CTS is the
RCCL control path used to manage send credits between communicating nodes.

data_dscp / data_prio
~~~~~~~~~~~~~~~~~~~~~

**Command:** ``nicctl show qos``

DSCP value and priority queue for general RDMA data traffic. Used to classify
non-RoCE RDMA transfers.

default_prio
~~~~~~~~~~~~

**Command:** ``nicctl show qos``

The default priority queue for packets that do not match any DSCP mapping.

cnp_dscp / cnp_prio
~~~~~~~~~~~~~~~~~~~

**Command:** ``nicctl show qos``

DSCP value and priority queue for CNP (Congestion Notification Packets). CNP
packets must be delivered with strict priority to ensure congestion signals
are not delayed by competing traffic.

dcqcn block
-----------

All parameters validated via ``nicctl show dcqcn -r <device> -i 1``.

DCQCN is disabled by default. Enable it and set parameters with
``nicctl update dcqcn``. Optimal values depend on cluster topology, node
count, and network latency. The defaults below are AMD-recommended starting
points for AI backend networks.

token_bucket_size
~~~~~~~~~~~~~~~~~

Size of the per-flow token bucket (congestion window). Controls the maximum
burst a sender can transmit before rate limiting takes effect.

Default: ``800000``

ai_rate
~~~~~~~

Rate increase per round-trip during the Additive Increase (AI) phase, in
Mb/s. Applied when congestion is not detected.

Default: ``160``

hai_rate
~~~~~~~~

Rate increase per round-trip during the Hyper-Additive Increase (HAI) phase,
in Mb/s. Applied after a period of sustained no-congestion, allowing faster
recovery.

Default: ``300``

alpha_update_g
~~~~~~~~~~~~~~

Gain factor used to update the DCQCN alpha (decrease factor). Higher values
make alpha respond faster to congestion signals.

Default: ``512``

initial_alpha_value
~~~~~~~~~~~~~~~~~~~

Starting value of the DCQCN alpha parameter. Alpha controls how aggressively
the sender reduces its rate upon receiving a CNP. Range 0–1024; 1024 = maximum
aggressiveness.

Default: ``64``

rate_increase_byte_count
~~~~~~~~~~~~~~~~~~~~~~~~

Number of bytes a sender transmits between rate increase steps during the AI
phase. Smaller values increase the rate faster.

Default: ``431068``

rate_increase_interval
~~~~~~~~~~~~~~~~~~~~~~

Time interval (in microseconds) between rate increase steps.

Default: ``1``

rate_increase_threshold
~~~~~~~~~~~~~~~~~~~~~~~

Number of consecutive AI steps that must occur before switching to the HAI
phase.

Default: ``1``

rate_reduce_monitor_period
~~~~~~~~~~~~~~~~~~~~~~~~~~

Monitoring period (in microseconds) for detecting whether the sender should
reduce its rate again.

Default: ``1``

alpha_update_interval
~~~~~~~~~~~~~~~~~~~~~

Time interval (in microseconds) between alpha updates.

Default: ``1``

cnp_dscp
~~~~~~~~

DSCP value used by the receiver when generating CNP packets. Must match the
DSCP value configured for CNP traffic on the switch and the sender's DSCP
mapping.

Default: ``46``
