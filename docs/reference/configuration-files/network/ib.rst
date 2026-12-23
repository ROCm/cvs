.. meta::
  :description: Reference for the CVS InfiniBand IB Perf test configuration file, covering bandwidth and latency benchmarks, queue pairs, message sizes, and expected results.
  :keywords: CVS, InfiniBand, IB, RDMA, ROCm, bandwidth, latency, benchmark, GPU, AMD, JSON, configuration, network

*******************************************************************************
InfiniBand (IB Perf) test configuration file for Cluster Validation Suite (CVS)
*******************************************************************************

IB Perf measures throughput and latency with perftest. Bandwidth tests report Gbps. Latency tests report microseconds.

The suite reads the ``ibperf`` object. The shipped file is ``input/config_file/ibperf/ibperf_config.json``. Keys whose names start with ``_`` (the ``_comment_*`` entries in that file) are not settings.

.. note::

  ``{user-id}`` is replaced with the cluster file ``username``, then ``$USER``, then ``root``. ``{user}``, ``{home}``, ``{home-mount-dir}``, ``{node-dir-name}``, and ``{run_dir}`` are replaced in the same pass.
  Any string that still contains ``<changeme>`` stops the run with ``Unresolved placeholder found in test config``. That check runs before ROCm auto-detect. The shipped ``rocm_dir`` value ``<changeme>`` does not auto-detect. Set a path, or ``""``, or omit ``rocm_dir``.

.. dropdown:: ``ibperf_config.json``

  The block below matches the shipped values the suite reads. The file on disk also has ``_comment_*`` keys.

  .. code:: json

    {
        "ibperf":
        {
          "install_perf_package": "True",
          "install_system_packages": "False",
          "install_dir": "/home/{user-id}/",
          "rocm_dir": "<changeme>",
          "require_dmabuf": "True",
          "pairing_mode": "sequential",
          "vpod_source": "afm",
          "afmctl_path": "afmctl",
          "qp_count_list": [ "8", "16" ],
          "ib_bw_test_list": [ "ib_write_bw", "ib_send_bw" ],
          "ib_lat_test_list": [ "ib_write_lat", "ib_send_lat", "ib_read_lat" ],
          "msg_size_list": [ 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536, 8388608 ],
          "gid_index": "auto",
          "gid_type": "RoCE v2",
          "port_no": "1516",
          "duration": "10",
          "sweep_mode": "list",
          "nic_link_speed": "400000",
          "path_bars": {
            "loopback": { "400000": "390" },
            "nic_switch_nic": { "400000": "770" },
            "gpu_switch_gpu": { "400000": "770" }
          },
          "verify_bw": "True",
          "expected_results": {}
        }
    }

Which tests run
===============

``configured_bw_tests`` reads ``ib_bw_test_list``. ``configured_lat_tests`` reads ``ib_lat_test_list``. Each name becomes one pytest case, ``test_ib_bw_perf[<name>]`` or ``test_ib_lat_perf[<name>]``. When ``path_type_list`` is set, each name runs once per path type and the case is ``test_ib_bw_perf[<name>-<path_type>]``.

.. list-table::
   :widths: 3 7
   :header-rows: 1

   * - List value
     - What collection does
   * - Key omitted
     - Bandwidth defaults to ``ib_write_bw``, ``ib_read_bw``, ``ib_send_bw``. Latency defaults to ``ib_write_lat``, ``ib_send_lat``.
   * - A list of supported names
     - Those binaries run, in that order. The shipped file omits ``ib_read_bw`` and includes ``ib_read_lat``.
   * - ``[]``
     - No cases on that side. The chart tests are still collected.
   * - Unknown name, duplicate, or a non-list
     - Collection fails with ``ValueError`` from ``configured_bw_tests`` or ``configured_lat_tests``.

Supported bandwidth names are ``ib_write_bw``, ``ib_read_bw``, and ``ib_send_bw``. Supported latency names are ``ib_write_lat``, ``ib_read_lat``, and ``ib_send_lat``.

Parameters
==========

Write ``install_perf_package``, ``install_system_packages``, and ``verify_bw`` as strings (``"True"`` or ``"False"``). A JSON ``true`` or ``false`` there stops the run with a ``TypeError``. They are on when the string contains ``true`` in any case. ``require_dmabuf`` also accepts JSON booleans, and the strings ``true`` / ``1`` / ``yes`` / ``on`` and ``false`` / ``0`` / ``no`` / ``off``. Any other ``require_dmabuf`` value is treated as true.

.. list-table::
   :widths: 3 3 5
   :header-rows: 1

   * - Parameter
     - If you omit the key
     - What it changes
   * - ``install_perf_package``
     - The install test errors (the key is required there)
     - ``True`` clones perftest tag ``25.07.0-0.104``, or resets an existing checkout to it, then configures and installs it on the head node. ``False`` skips that work.
   * - ``install_system_packages``
     - ``False``
     - Used only when ``install_perf_package`` is true. ``True`` runs ``sudo apt install`` for the perftest build and runtime packages, ``lshw``, and ``iproute2`` on every node before the build. Skipped inside SPUR/Slurm job steps. The install test fails if ``numactl``, ``lshw``, ``rdma``, ``libibverbs``, or ``librdmacm`` is missing, after the apt install when true. It always fails on a node without ``amd-smi`` on ``PATH`` or at ``/opt/rocm/bin``, which apt never installs. The head node also needs the build tools and the ``libibverbs`` / ``librdmacm`` development packages when you install from source.
   * - ``install_dir``
     - The perf tests error (the key is required there)
     - Directory for the perftest checkout, on storage shared by every node at the same path. Tests run ``<install_dir>/perftest/bin/<tool>``. The install check looks at ``<install_dir>/perftest/ib_write_bw``.
   * - ``rocm_dir``
     - Auto-detect
     - ROCm prefix passed to perftest ``--with-rocm`` and put first on ``LD_LIBRARY_PATH`` for the probe and every perftest launch. ``""`` auto-detects ``/opt/rocm/core-*``, then ``/opt/rocm``. A path without ``lib/libamdhip64.so`` logs a warning and auto-detects. If nothing is found, ``/opt/rocm`` is used. The shipped ``<changeme>`` stops the run before auto-detect.
   * - ``require_dmabuf``
     - True
     - Fail before launch if any node's binary was built without ``--use_rocm_dmabuf``. ``False`` runs without DMA-BUF and records ``dmabuf=off``. Configure tries ``--enable-rocm --enable-rocm-dmabuf``, then retries without DMA-BUF. If the DMA-BUF configure fails, the install suite logs a warning, builds without it, and still passes. The bandwidth and latency tests then fail while ``require_dmabuf`` is true.
   * - ``pairing_mode``
     - ``sequential``
     - ``sequential`` pairs cluster-file order. ``inter_vpod`` pairs across vPODs. ``intra_vpod`` pairs inside one vPOD.
   * - ``vpod_source``
     - ``afm``
     - Used only for vPOD modes. ``afm`` runs ``sudo -n afmctl show device --json``. ``cluster_file`` reads ``node_dict[<node>].vpod_id``.
   * - ``afmctl_path``
     - ``afmctl``
     - ``afmctl`` binary for AFM discovery. An absolute path is used as given. A bare name is resolved with ``command -v`` and then run under ``sudo -n``.
   * - ``qp_count_list``
     - The bandwidth test errors
     - Queue-pair counts for bandwidth only. Latency does not pass ``-q``. Strings or integers both work.
   * - ``ib_bw_test_list``
     - The three write/read/send bandwidth tools
     - Bandwidth cases. See the table above.
   * - ``ib_lat_test_list``
     - ``ib_write_lat`` and ``ib_send_lat``
     - Latency cases. See the table above.
   * - ``msg_size_list``
     - The perf tests error
     - Message sizes in bytes, passed as perftest ``-s``, for both bandwidth and latency. The shipped list ends at 8388608 (8 MiB), the largest size in the acceptance sweep. Not used when ``sweep_mode`` is ``all``.
   * - ``sweep_mode``
     - ``list``
     - ``list`` runs perftest once per ``msg_size_list`` entry with ``-s``, and bandwidth runs last ``duration`` seconds. ``all`` runs one perftest ``-a`` run per test, path and QP count that walks every size from 2 B to 8 MiB. ``-a`` runs do not use ``duration``, because perftest rejects duration mode with ``-a``. Their exit and result waits grow with the number of sizes. Any other value fails at config load.
   * - ``path_type_list``
     - ``["gpu_switch_gpu"]``
     - Network paths to run, each reported separately. See :ref:`ib-path-types`.
   * - ``nic_link_speed``
     - Unset
     - Expected NIC link speed in Mb/s (for example ``"400000"``), the same unit and meaning as ``nic_link_speed`` in the platform host config. When set, a GPU instance whose NIC reports a different speed in ``/sys/class/net/<iface>/speed`` fails the ``path_bars`` check, and an unreadable speed is taken to be this value. When unset, the bar is chosen from the speed each NIC reports.
   * - ``path_bars``
     - No path is gated
     - Minimum ``ib_write_bw`` Gbps per path type and NIC link speed. See :ref:`ib-path-types`.
   * - ``gid_index``
     - ``auto``
     - GID index passed as perftest ``-x``, checked on every selected NIC before launch. ``auto``, ``""``, or omitting the key selects the lowest index common to every NIC: ``gid_type`` with an IPv4-mapped address on RoCE, or the lowest populated index (normally 0) on InfiniBand. The shipped file uses ``auto``. To pin an index, set it as a string such as ``"1"``; on RoCE, use the RoCE v2 entry whose address is the NIC's IPv4 (``::ffff:a.b.c.d``) in ``show_gids`` or ``ibv_devinfo -v`` output. A pinned index that is missing, all-zero, or not ``gid_type`` on any NIC fails the test before launch.
   * - ``gid_type``
     - ``RoCE v2``
     - Expected sysfs GID type: ``RoCE v2`` (default) or ``IB/RoCE v1``. ``any`` skips the type check. InfiniBand link layers are not type-checked. An all-zero GID still fails on every link layer.
   * - ``port_no``
     - The perf tests error
     - First TCP port. The *n*-th GPU instance on a node (counting from 0) listens on ``port_no`` + *n*, so every client must reach its server on ``port_no`` through ``port_no`` + GPU count − 1.
   * - ``duration``
     - The bandwidth test errors
     - Seconds each bandwidth run lasts (perftest ``-D``) when ``sweep_mode`` is ``list``. Latency and ``all`` mode ignore it. The exit and result waits are listed under *Client did not complete* in the how-to troubleshooting table.
   * - ``verify_bw``
     - Off (only a value containing ``true`` turns it on)
     - Apply ``expected_results`` to bandwidth and to latency.
   * - ``expected_results``
     - Nothing is gated
     - Thresholds. Shape and direction are below.

``expected_results.<bw_test>.<msg_size>.<qp_count>`` is the minimum bandwidth in Gbps for each GPU instance. The test fails if any instance is below it. An equal value passes. Bandwidth runs are bidirectional (perftest ``-b``), so the value is the sum of both directions.

``expected_results.<lat_test>.<msg_size>`` is the maximum average latency in microseconds (perftest ``t_avg``) for each GPU instance. The test fails if any instance is above it. A latency entry must be a number. A QP object under a latency test fails with ``must be a latency in usec``.

JSON keys are strings. The checker stringifies the message size and the QP count from the sweep, so ``8192`` and ``"8192"`` in the sweep match the key ``"8192"``.

Message sizes and QP counts in ``expected_results`` that are outside ``msg_size_list`` and ``qp_count_list`` log ``expected_results.<path> is not covered by msg_size_list/qp_count_list and will not be checked`` when ``verify_bw`` is on. A sweep point with no threshold logs ``No expected result configured for <test> msg_size=<size>; not gated`` and does not fail.

The shipped sample leaves ``expected_results`` empty, so no per-size threshold is applied. Add entries for your fabric. The checker uses the numbers in the file you pass. It does not keep a second threshold table. The path bars below are separate and are applied by ``verify_bw`` too.

For ``ib_read_lat``, only the client side of each pair has results. An empty server result is skipped. Other latency tests fail a node that returns no rows.

The failure lines are ``Actual BW <bw> Gbps less than the expected BW <threshold> Gbps`` and ``Actual latency <t_avg> us greater than the expected latency <threshold> us``, including the node and GPU index.

.. _ib-vpod-pairing:

vPOD-aware pairing
==================

``sequential`` pairs consecutive nodes in cluster-file order. ``inter_vpod`` pairs nodes from different vPODs for scale-out tests. ``intra_vpod`` pairs nodes within each vPOD. Nodes left without a partner are excluded and logged. Discovery errors and pairs excluded during the test cause a test failure.

With ``vpod_source`` ``afm``, the suite runs ``sudo -n afmctl show device --json`` on each node. AFM vPOD identity is ``(scaleup_fabric.physical_pod.id, scaleup_fabric.virtual_pod.id)``. Older AFM builds without these IDs fall back to ``vpod_accelerators``, which is unique only within one physical pod. Overlapping accelerator IDs stop discovery and recommend ``vpod_source`` ``cluster_file``. The SSH user must have passwordless sudo for ``afmctl``.

For an explicit cluster-file mapping, set ``vpod_source`` to ``cluster_file`` and label each node:

.. code:: json

   "node_dict": {
     "n1": {"vpod_id": "A"},
     "n2": {"vpod_id": "A"},
     "n3": {"vpod_id": "B"},
     "n4": {"vpod_id": "B"}
   }

``inter_vpod`` then forms ``(n1, n3)`` and ``(n2, n4)``.

GPUs per node
=============

The number of GPU instances follows GPU discovery. Both nodes of a pair must report the same GPU cards, and all active pairs must use the same card list. A mismatched pair fails and is excluded while eligible pairs continue.

IB Perf has no NIC setting. Each GPU uses the nearest active backend RDMA NIC that has a network interface, chosen as described below. The candidates are the ``rdma link`` devices in state ``ACTIVE`` that list a ``netdev``; run ``rdma link`` on a node to see each RDMA device name and its interface. The GID index comes from ``gid_index`` above.

When GPU and backend-NIC PCI domains overlap, each GPU is paired only with an active NIC in its own domain (nearest bus, then nearest device). A GPU with no eligible NIC is left unmapped. The bandwidth or latency test then fails before perftest with ``No active backend RDMA NIC in the PCI domain of <card>``. If a domain has more GPUs than NICs, a NIC can be shared. That is logged (``shares NIC``) and the test still launches.

``HIP_VISIBLE_DEVICES``, ``ROCR_VISIBLE_DEVICES``, ``CUDA_VISIBLE_DEVICES``, and ``GPU_DEVICE_ORDINAL`` are cleared for the HIP device probe and for every perftest launch, so values set by a scheduler or in the cluster file ``env_vars`` do not change which GPU each perftest uses.

.. _ib-path-types:

Path types and path bars
========================

``path_type_list`` selects the paths every bandwidth and latency test runs over, following the AMD Instinct system acceptance guide. Each path is a separate pytest case, is reported separately in the Run Deck, and has its own Excel sheets.

.. list-table::
   :widths: 3 7
   :header-rows: 1

   * - Path type
     - What runs
   * - ``gpu_switch_gpu``
     - GPU to switch to GPU between a node pair, each GPU on its PCIe-local NIC. This is the only path when ``path_type_list`` is omitted.
   * - ``nic_switch_nic``
     - NIC to switch to NIC between a node pair, with no GPU memory (no ``--use_rocm``).
   * - ``loopback``
     - GPU to its adjacent NIC on one node. Each node runs its own server on host memory and a client on the adjacent GPU, against ``127.0.0.1``, so no pairing is needed. With only ``loopback`` listed, ``ib_perf_bw_test`` forms no node pairs, but ``install_ibperf_tools`` still needs at least two nodes in the cluster file. With other paths too, ``loopback`` runs on every cluster node, and the other paths still run on the paired nodes only.

``path_bars.<path_type>.<link speed in Mb/s>`` is the minimum ``ib_write_bw`` bandwidth in Gbps. With ``verify_bw`` on, a GPU instance passes when its highest average bandwidth over the sweep reaches the bar, as in the acceptance guide ("at some point during the test"). It is not the value at the largest size. With ``-s`` runs the peak is taken across the sizes of one QP count, so each QP count must reach the bar. A path with no entry is recorded but not gated and logs ``not gated``. On a path that has bars, a GPU instance whose NIC speed has no entry fails, and so does one whose speed cannot be read when ``nic_link_speed`` is unset. When ``nic_link_speed`` is set, an instance whose NIC reports another speed fails even if ``path_bars`` has an entry for that speed, so a link that trained down cannot pass against a lower bar. Only ``ib_write_bw`` is gated; the other tests run every path and report without a bar. A bad path type, speed or bar value fails at config load, and, when ``path_type_list`` is set, a bar for a path it does not run logs a warning.

The link speed of each NIC is read from ``/sys/class/net/<iface>/speed`` on the NIC the GPU instance runs on. A failing instance reports ``peak <value> Gbps (at msg_size <size>) is below the <bar> Gbps bar for a <speed> Mb/s NIC``, with the node and GPU index. The Run Deck lists every gated instance under Path bars.

Runs under ``loopback`` are one per GPU and NIC pair on each node. Loopback keeps the guide's ``-b`` bidirectional flag.

Acceptance profile
==================

``ibperf/ibperf_acceptance_config.json`` sets ``"profile": "acceptance"``. With it, these keys take the AMD Instinct System Acceptance guide's values. Leave them out or set them to the same value; any other value fails at config load:

.. list-table::
   :widths: 4 6
   :header-rows: 1

   * - Key
     - Value
   * - ``ib_bw_test_list``
     - ``ib_write_bw``, ``ib_send_bw``
   * - ``ib_lat_test_list``
     - ``ib_write_lat``, ``ib_send_lat``, ``ib_read_lat``
   * - ``path_type_list``
     - ``loopback``, ``nic_switch_nic``, ``gpu_switch_gpu``
   * - ``path_bars``
     - ``loopback`` 390, ``nic_switch_nic`` 770, ``gpu_switch_gpu`` 770, each for a 400000 Mb/s NIC
   * - ``sweep_mode``
     - ``all``
   * - ``qp_count_list``
     - ``1``
   * - ``verify_bw``
     - ``True``
   * - ``acceptance.test_duration_s``
     - ``7200``, the seconds each test spends across all paths

``profile`` accepts only ``"acceptance"``. ``msg_size_list``, ``duration`` and ``expected_results`` are not used, because ``-a`` walks every size. Install, ROCm, GID, port and pairing keys stay configurable.
