.. meta::
  :description: Reference for the CVS platform test configuration file, covering OS version, kernel, ROCm version, BIOS, PCIe, and firmware validation parameters.
  :keywords: CVS, platform, ROCm, OS version, kernel, BIOS, PCIe, firmware, GPU, AMD, configuration, JSON, host check

*******************************************************************************
Platform test configuration file reference for Cluster Validation Suite (CVS)
*******************************************************************************

Run host check scripts to validate host-side configurations, such as model load balancing enablement, PCIe checks, kernel version, and ROCm version.

The following sample shows the ``host_config.json`` structure. Replace the values with your cluster's actual versions before running:

See :doc:`/how-to/test-suites/burn-in-diag/platform` for more information on running these tests.

.. dropdown:: ``host_config.json``
     
  .. code:: json
    
    {
        "_comment": "Replace every <changeme> with this cluster's value before running. Keys whose names start with _ are examples or comments and are ignored.",
        "host":
        {
          "os_version": "<changeme>",
          "_example_os_version": "Ubuntu 24.04.1 LTS",
          "kernel_version": "<changeme>",
          "_example_kernel_version": "6.8.0-60-generic",
          "rocm_version": "<changeme>",
          "_example_rocm_version": "7.0.2",
          "bios_version": "<changeme>",
          "_example_bios_version": "20171212",
          "pci_realloc": "<changeme>",
          "_example_pci_realloc": "off",
          "online_memory": "<changeme>",
          "_example_online_memory": "1.3T",
          "gpu_count": "<changeme>",
          "_example_gpu_count": "8",
          "gpu_pcie_speed": "<changeme>",
          "_example_gpu_pcie_speed": "32",
          "gpu_pcie_width": "<changeme>",
          "_example_gpu_pcie_width": "16",
          "nic_pcie_speed": "<changeme>",
          "_example_nic_pcie_speed": "32",
          "_comment_nic_pcie_speed": "If the NIC is connected via UALink (for example, MI450) delete nic_pcie_speed. Otherwise replace <changeme> with the NIC PCIe speed.",
          "nic_pcie_width": "<changeme>",
          "_example_nic_pcie_width": "16",
          "_comment_nic_pcie_width": "If the NIC is connected via UALink (for example, MI450) delete nic_pcie_width. Otherwise replace <changeme> with the NIC PCIe width.",
          "nic_link_speed": "400000",
          "_comment_nic_link_speed": "Expected backend NIC link speed in Mb/s as reported by /sys/class/net/<iface>/speed. 400000 (400 Gb/s) is the AMD Instinct acceptance requirement; change it only for a different NIC generation.",
          "backend_nic_count": "<changeme>",
          "_example_backend_nic_count": "8",
          "_comment_backend_nic_count": "Number of backend (scale-out) NICs every node must have, for example 8 on MI355X. Must equal the length of nic_link_interfaces when that list is set.",
          "nic_link_interfaces": ["<changeme>"],
          "_example_nic_link_interfaces": ["enp28s0np0", "enp62s0np0", "enp79s0np0", "enp96s0np0", "enp158s0np0", "enp190s0np0", "enp206s0np0", "enp222s0np0"],
          "_comment_nic_link_interfaces": "Backend (scale-out) NIC netdev names as listed in /sys/class/net (not RDMA device names such as rocep28s0 or mlx5_0). Set to [] to auto-detect per node; auto-detect leaves out netdevs carrying the default route or SSH session (management NIC). Every node must have exactly backend_nic_count NICs. List names to rule out any other non-backend NIC.",
          "fw_dict":
          {
              "CP_MEC1": "<changeme>",
              "_example_CP_MEC1": "32945",
              "CP_MEC2": "<changeme>",
              "_example_CP_MEC2": "32945",
              "RLC": "<changeme>",
              "_example_RLC": "65",
              "SDMA0": "<changeme>",
              "_example_SDMA0": "24",
              "SDMA1": "<changeme>",
              "_example_SDMA1": "24",
              "VCN": "<changeme>",
              "_example_VCN": "09.11.70.09",
              "RLC_RESTORE_LIST_GPM_MEM": "<changeme>",
              "_example_RLC_RESTORE_LIST_GPM_MEM": "4",
              "RLC_RESTORE_LIST_SRM_MEM": "<changeme>",
              "_example_RLC_RESTORE_LIST_SRM_MEM": "4",
              "RLC_RESTORE_LIST_CNTL": "<changeme>",
              "_example_RLC_RESTORE_LIST_CNTL": "4",
              "PSP_SOSDRV": "<changeme>",
              "_example_PSP_SOSDRV": "00.36.02.56",
              "TA_RAS": "<changeme>",
              "_example_TA_RAS": "1B.36.02.14",
              "TA_XGMI": "<changeme>",
              "_example_TA_XGMI": "20.00.00.14",
              "PM": "<changeme>",
              "_example_PM": "07.85.11.01",
              "PLDM_BUNDLE": "<changeme>",
              "_example_PLDM_BUNDLE": "01.25.06.08"
            },
          "ifoe_fw_version": "",
          "_example_ifoe_fw_version": "0.14.15",
          "ifoe_kmod_version": "",
          "_example_ifoe_kmod_version": "1.0.0"
        }
      }

Parameters
==========

The following parameters are available in the platform configuration file. Set each to the expected value for your cluster — the test compares the actual system state against these values.

.. list-table::
   :widths: 3 3 5
   :header-rows: 1

   * - Configuration parameters
     - Default values
     - Description
   * - ``os_version``
     - Ubuntu 24.04.1 LTS
     - Version of OS
   * - ``kernel_version``
     - ``6.8.0-60-generic``
     - Version of kernel
   * - ``rocm_version``
     - ``<cluster-specific>``
     - ROCm version installed on the cluster nodes
   * - ``bios_version``
     - ``20171212``
     - BIOS version
   * - ``pci_realloc``
     - Off
     - PCI reallocation
   * - ``online_memory``
     - 1.3T
     - Available system RAM
   * - ``gpu_count``
     - 8
     - Number of GPUs
   * - ``gpu_pcie_speed``
     - 32
     - PCIe speed
   * - ``gpu_pcie_width``
     - 16
     - Width of PCIe
   * - ``nic_link_speed``
     - ``400000``
     - Expected backend NIC link speed in Mb/s (``/sys/class/net/<iface>/speed``)
   * - ``backend_nic_count``
     - ``<cluster-specific>``
     - Backend NICs required on every node; must equal the length of ``nic_link_interfaces``
   * - ``nic_link_interfaces``
     - ``<cluster-specific>``
     - Backend NIC netdev names; ``[]`` auto-detects, leaving out the management NIC
   * - ``CP_MEC1``
     - 32945
     - Compute Pipeline MicroEngine Controller 1 firmware
   * - ``CP_MEC2``
     - 32945
     - Compute Pipeline MicroEngine Controller 2 firmware
   * - ``RLC``
     - 65
     - RunList Controller firmware
   * - ``SDMA0``
     - 24
     - System DMA Engine 0 firmware
   * - ``SDMA1``
     - 24
     - System DMA Engine 1 firmware
   * - ``VCN``
     - ``09.11.70.09``
     - Video Core Next firmware
   * - ``RLC_RESTORE_LIST_GPM_MEM``
     - 4
     - RunList Controller restore mechanisms for power state transitions
   * - ``RLC_RESTORE_LIST_SRM_MEM``
     - 4
     - RunList Controller restore mechanisms for power state transitions
   * - ``RLC_RESTORE_LIST_CNTL``
     - 4
     - RunList Controller restore mechanisms for power state transitions
   * - ``PSP_SOSDRV``
     - ``00.36.02.56``
     - Platform Security Processor SOS driver
   * - ``TA_RAS``
     - ``1B.36.02.14``
     - Trusted application for RAS (Reliability, Availability, and Serviceability)
   * - ``TA_XGMI``
     - ``20.00.00.14``
     - Trusted application for xGMI (External Global Memory Interconnect)
   * - ``PM``
     - ``07.85.11.01``
     - Power Management firmware
   * - ``PLDM_BUNDLE``
     - ``01.25.06.08``
     - PLDM firmware bundle reported by ``amd-smi firmware``
   * - ``ifoe_fw_version``
     - ``""`` (report-only)
     - Expected IFoE/AFM device firmware version from ``afmctl show device --json``. Applies to MI4XX IFoE compute trays; other nodes report NA. Leave blank to record the detected version; set a value to require an exact match
   * - ``ifoe_kmod_version``
     - ``""`` (report-only)
     - Expected ``ifoe`` kernel module version from ``modinfo ifoe``. Applies to MI4XX IFoE compute trays; other nodes report NA. Leave blank to record the detected version; set a value to require an exact match

.. _platform-host-readiness-config:

Host readiness parameters
=========================

The ``host_readiness`` object inside ``host`` configures the six host readiness tests described in :ref:`platform-host-readiness`. It ships with working defaults and no ``<changeme>`` values. A section that is missing or has ``enabled`` set to ``false`` skips its test. A key that is not listed here is rejected and fails that section's test, naming the key. A section name that is not listed here is ignored with a warning.

.. dropdown:: ``host.host_readiness``

  .. code:: json

    "host_readiness":
    {
        "idle_state":
        {
            "enabled": true,
            "on_mismatch": "fail",
            "samples": 3,
            "interval_sec": 2,
            "gfx_util_max_pct": 5,
            "mem_util_max_pct": 5,
            "vram_used_max_pct": 5,
            "temp_max_c": {"hotspot": 85, "mem": 85, "edge": 85},
            "allowed_procs": "gpuagent,rocm-smi-daemon,amd-smi,dcgm-exporter",
            "fail_on_gpu_processes": true
        },
        "kernel_params":
        {
            "enabled": true,
            "on_mismatch": "fail",
            "drift": "warn",
            "required": ["pci=realloc=off", "pci=bfsort", "iommu=pt", "numa_balancing=disable", "modprobe.blacklist=amdgpu"],
            "required_intel": ["intel_iommu=on"],
            "required_amd": [],
            "forbidden": []
        },
        "os_tuning":
        {
            "enabled": true,
            "on_mismatch": "fail",
            "drift": "warn",
            "disable_idle_states_from": 2,
            "max_cstate_params": [],
            "cpu_governor": null
        },
        "env":
        {
            "enabled": true,
            "on_mismatch": "fail",
            "drift": "warn",
            "required": {"HIP_FORCE_DEV_KERNARG": "1", "HSA_OVERRIDE_CPU_AFFINITY_DEBUG": "0"},
            "sources": ["/etc/environment"],
            "check_session": true
        },
        "inventory":
        {
            "enabled": true,
            "on_mismatch": "fail",
            "drift": "warn",
            "default_profile": "",
            "sku_profiles": [],
            "export_json": true
        },
        "platform_extras":
        {
            "enabled": true,
            "on_mismatch": "fail",
            "large_bar": true,
            "atomic_ops": true,
            "cwsr_enable": null,
            "limits": {"memlock": "unlimited", "nofile_min": 1048576},
            "rdma_modules": ["ib_core", "ib_uverbs", "rdma_ucm", "rdma_cm"],
            "rocm_lib_deps": {"enabled": false, "max_depth": 2, "timeout_sec": 120},
            "rocm_path": "/opt/rocm"
        }
    }

Common fields
-------------

.. list-table::
   :widths: 3 3 7
   :header-rows: 1

   * - Field
     - Default
     - Description
   * - ``enabled``
     - ``true``
     - ``false`` skips the section's test. Must be a JSON boolean
   * - ``on_mismatch``
     - ``"fail"``
     - ``fail`` fails a node that differs from the configured value; ``warn`` records a warning and the node passes
   * - ``drift``
     - ``"warn"``
     - ``kernel_params``, ``os_tuning``, ``env`` and ``inventory`` only. How a difference from the other nodes of the same hardware group is reported: ``warn``, ``fail`` or ``off``

``idle_state``
--------------

.. list-table::
   :widths: 3 3 7
   :header-rows: 1

   * - Field
     - Default
     - Description
   * - ``samples``, ``interval_sec``
     - ``3``, ``2``
     - Number of ``amd-smi metric`` samples per node and the seconds between them
   * - ``gfx_util_max_pct``, ``mem_util_max_pct``, ``vram_used_max_pct``
     - ``5``
     - Ceilings, compared with the lowest sample so one burst does not fail an idle GPU
   * - ``temp_max_c``
     - ``hotspot``, ``mem``, ``edge`` ``85``
     - Ceilings in degrees C, compared with the highest sample. ``null`` for one sensor ignores it; ``null`` for the object ignores temperature
   * - ``allowed_procs``
     - ``gpuagent,rocm-smi-daemon,amd-smi,dcgm-exporter``
     - Comma-separated process names allowed to hold a GPU
   * - ``fail_on_gpu_processes``
     - ``true``
     - Fail a node when a process outside ``allowed_procs`` holds a GPU

``kernel_params``
-----------------

.. list-table::
   :widths: 3 3 7
   :header-rows: 1

   * - Field
     - Default
     - Description
   * - ``required``
     - ``pci=realloc=off``, ``pci=bfsort``, ``iommu=pt``, ``numa_balancing=disable``, ``modprobe.blacklist=amdgpu``
     - Tokens that must be on the kernel command line. A ``key=value`` token needs that value; a comma-separated value such as ``pci=realloc=off,bfsort`` is split, so order does not matter. ``numa_balancing=disable`` is read from ``/proc/sys/kernel/numa_balancing``
   * - ``required_intel``
     - ``["intel_iommu=on"]``
     - Extra required tokens, applied only on Intel CPUs
   * - ``required_amd``
     - ``[]``
     - Extra required tokens, applied only on AMD CPUs, for example ``["amd_iommu=on"]``
   * - ``forbidden``
     - ``[]``
     - Tokens that must not be present
   * - ``drift_ignore``
     - ``BOOT_IMAGE``, ``root``, ``resume`` and other per-node keys
     - Command line keys left out of the drift comparison. Setting it replaces the list

With ``modprobe.blacklist=amdgpu`` required, a node whose ``amdgpu`` driver is not loaded (``initstate`` ``live``) is an error in both ``fail`` and ``warn`` mode.

``os_tuning``
-------------

.. list-table::
   :widths: 3 3 7
   :header-rows: 1

   * - Field
     - Default
     - Description
   * - ``disable_idle_states_from``
     - ``2``
     - Every CPU idle state at this index or deeper must be disabled on every CPU. The failure names the state and ``cpupower idle-set -d <index>``. ``null`` skips the check. A node with no cpuidle driver is reported in a note
   * - ``max_cstate_params``
     - ``[]``
     - Kernel command line tokens that must be present, for example ``["processor.max_cstate=1"]``
   * - ``cpu_governor``
     - ``null``
     - Required cpufreq governor, for example ``"performance"``; ``null`` only compares it across nodes

``env``
-------

.. list-table::
   :widths: 3 3 7
   :header-rows: 1

   * - Field
     - Default
     - Description
   * - ``required``
     - ``HIP_FORCE_DEV_KERNARG=1``, ``HSA_OVERRIDE_CPU_AFFINITY_DEBUG=0``
     - Variables that must be set, with their value. Numbers are accepted and compared as text
   * - ``sources``
     - ``["/etc/environment"]``
     - Files or directories (``*.sh``) to read. They are parsed, never sourced, and the last definition wins. Two different static values are a mismatch; a value that is computed at login is a warning
   * - ``check_session``
     - ``true``
     - Also compare the value a new SSH session sees. Skipped under SPUR and Slurm, and noted on every node

Drift for ``env`` covers every ``HIP_``, ``HSA_``, ``ROCM_`` and ``MIOPEN_`` variable found in ``sources``, not only ``required``.

``inventory``
-------------

.. list-table::
   :widths: 3 3 7
   :header-rows: 1

   * - Field
     - Default
     - Description
   * - ``sku_profiles``
     - ``[]``
     - One object per hardware type. With the list empty, nothing is compared with a profile, a warning says so, and nodes are still compared with each other
   * - ``default_profile``
     - ``""``
     - Name of the profile for nodes no other rule matches. Must name a profile in ``sku_profiles``
   * - ``export_json``
     - ``true``
     - Write the inventory JSON to the run directory. A write failure is logged and does not fail the test

A node resolves to a profile by, in order: its name in a profile's ``nodes``, its DMI product name equal (case-insensitive) to ``dmi_product_name``, then ``default_profile``. A profile name used twice, a node in two profiles, and a ``default_profile`` that names no profile are configuration errors.

Each profile sets only the fields it checks:

.. list-table::
   :widths: 3 7
   :header-rows: 1

   * - Profile field
     - Description
   * - ``name``
     - Required profile name
   * - ``nodes``, ``dmi_product_name``
     - How nodes are matched to the profile
   * - ``cpu_sockets``, ``min_cpu_cores``
     - Expected CPU sockets, and minimum total cores
   * - ``dimm_count``, ``dimm_size_gb``
     - Expected DIMM count and size per DIMM, from ``dmidecode -t 17``, or from EDAC ``dimm*`` entries when ``dmidecode`` is not allowed
   * - ``min_ram_gb``
     - Minimum RAM in GiB
   * - ``nvme_count``, ``nvme_min_size_gb``
     - Expected NVMe drive count and minimum size in decimal GB
   * - ``frontend_nic_count``, ``frontend_nic_interfaces``
     - Expected front-end NICs: physical, non-VF NICs that are not backend. Backend NICs are those in ``nic_link_interfaces``; when that list is empty, every RDMA-capable NIC counts as backend

Example profile:

.. code:: json

  {
      "name": "gpu-node",
      "dmi_product_name": "<product string from host_inventory.json>",
      "cpu_sockets": 2,
      "min_cpu_cores": 128,
      "dimm_count": 24,
      "dimm_size_gb": 64,
      "nvme_count": 8,
      "nvme_min_size_gb": 3000,
      "min_ram_gb": 1500
  }

Drift compares the profile group's DIMM count, DIMM size, CPU, NVMe and NIC values. ``MemTotal`` allows a 1% difference.

``platform_extras``
-------------------

.. list-table::
   :widths: 3 3 7
   :header-rows: 1

   * - Field
     - Default
     - Description
   * - ``large_bar``
     - ``true``
     - Every GPU's VRAM BAR covers its VRAM. ``false`` skips the check
   * - ``atomic_ops``
     - ``true``
     - PCIe AtomicOps are enabled on every GPU. Needs passwordless ``sudo`` for ``lspci``. ``false`` skips the check
   * - ``cwsr_enable``
     - ``null``
     - The ``amdgpu`` ``cwsr_enable`` parameter is always recorded; it is compared only when set to a number
   * - ``limits``
     - ``memlock`` ``"unlimited"``, ``nofile_min`` ``1048576``
     - Persistent login limits from ``limits.conf`` and ``limits.d``, resolved the way ``pam_limits`` does for the SSH user. ``null`` skips both; ``null`` on one field skips it
   * - ``rdma_modules``
     - ``ib_core``, ``ib_uverbs``, ``rdma_ucm``, ``rdma_cm``
     - Kernel modules that must be loaded
   * - ``rocm_lib_deps``
     - ``enabled`` ``false``, ``max_depth`` ``2``, ``timeout_sec`` ``120``
     - When enabled, runs ``ldd`` on the ROCm binaries and libraries under ``rocm_path`` down to ``max_depth`` directories and reports shared libraries that are not found. The scan stops after ``timeout_sec``
   * - ``rocm_path``
     - ``/opt/rocm``
     - ROCm install path, an absolute path without spaces
