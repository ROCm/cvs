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
          "pci_realloc": "off",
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
     - ``off``
     - Expected ``pci=realloc`` value. It must agree with the ``pci=realloc=`` token in ``host.kernel_params``; the host readiness test fails with a configuration error if they differ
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

Each host readiness section is a key of ``host``, next to the other fields of this file. The ``kernel_params``, ``os_tuning`` and ``env`` sections configure the tests described in :ref:`platform-host-readiness`. They ship with defaults and no ``<changeme>`` values. A section that is missing or has ``enabled`` set to ``false`` skips its test, and a section name that is mistyped is a missing section, so its test is skipped with ``kernel_params is not configured``. A section that is present but not an object, such as ``null``, fails the test; remove the key to skip it. A key that is not listed here is rejected and fails that section's test, naming the key.

.. dropdown:: ``host.kernel_params``

  .. code:: json

    "kernel_params":
    {
        "enabled": true,
        "on_mismatch": "fail",
        "drift": "warn",
        "required": ["pci=realloc=off", "iommu=pt", "numa_balancing=disable"],
        "required_intel": ["intel_iommu=on"],
        "required_amd": [],
        "optional": ["pci=bfsort", "modprobe.blacklist=amdgpu"],
        "forbidden": []
    }

.. dropdown:: ``host.os_tuning``

  .. code:: json

    "os_tuning":
    {
        "enabled": true,
        "on_mismatch": "fail",
        "drift": "warn",
        "disable_idle_states_from": 2,
        "max_cstate_params": [],
        "cpu_governor": null
    }

.. dropdown:: ``host.env``

  .. code:: json

    "env":
    {
        "enabled": true,
        "on_mismatch": "fail",
        "drift": "warn",
        "required": {"HIP_FORCE_DEV_KERNARG": "1", "HSA_OVERRIDE_CPU_AFFINITY_DEBUG": "0"},
        "optional": {},
        "sources": ["/etc/environment"],
        "check_session": true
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
     - ``fail`` fails a node that differs from the configured value; ``warn`` records a warning and the node passes. It does not apply to ``optional`` entries, which only ever warn
   * - ``drift``
     - ``"warn"``
     - Sections that compare nodes (``kernel_params``, ``os_tuning`` and ``env``). How a difference from the other nodes in the cluster is reported: ``warn``, ``fail`` or ``off``

``kernel_params``
-----------------

.. list-table::
   :widths: 3 3 7
   :header-rows: 1

   * - Field
     - Default
     - Description
   * - ``required``
     - ``pci=realloc=off``, ``iommu=pt``, ``numa_balancing=disable``
     - Tokens that must be on the kernel command line. A ``key=value`` token needs that value; a comma-separated value such as ``pci=realloc=off,bfsort`` is split, so order does not matter, and options given on separate arguments (``pci=realloc=off pci=bfsort``) are combined. When the same parameter or option is given more than once, the last one applies and a warning is recorded, so ``pci=realloc=off pci=realloc=on`` does not satisfy ``pci=realloc=off``. A ``numa_balancing`` token (``disable`` or ``0``, ``enable`` or ``1``) is judged from ``/proc/sys/kernel/numa_balancing``, whether it is listed here or in ``required_intel`` or ``required_amd``: a node in the wrong state fails, and a node in the right state without the token on its command line, for example one tuned with ``sysctl``, passes with a warning
   * - ``required_intel``
     - ``["intel_iommu=on"]``
     - Extra required tokens, applied only on Intel CPUs. If the CPU vendor cannot be read from ``/proc/cpuinfo`` or is neither Intel nor AMD, a node fails with an error while either vendor list is not empty; set both to ``[]`` to skip them
   * - ``required_amd``
     - ``[]``
     - Extra required tokens, applied only on AMD CPUs, for example ``["amd_iommu=pgtbl_v2"]``
   * - ``optional``
     - ``pci=bfsort``, ``modprobe.blacklist=amdgpu``
     - Tokens that should be on the kernel command line. A missing one is recorded as a warning and never fails the node, whatever ``on_mismatch`` says. Tokens are matched the same way as in ``required``, and a ``numa_balancing`` token is judged from ``/proc/sys/kernel/numa_balancing``. A token listed in both ``required`` and ``optional`` is required
   * - ``forbidden``
     - ``[]``
     - Tokens that must not be present. A ``numa_balancing=enable`` or ``numa_balancing=disable`` token is judged from ``/proc/sys/kernel/numa_balancing`` and fails a node in that state
   * - ``drift_ignore``
     - ``BOOT_IMAGE``, ``BOOTIF``, ``ip``, ``root``, ``resume`` and other per-node keys
     - Command line keys left out of the drift comparison. Setting it replaces the list

The default ``required`` and ``optional`` lists are the AMD host readiness list of kernel parameters for GPU nodes. Remove a token your platform does not need, or move it between the lists. If you change the ``pci=realloc=`` token in ``required``, set ``host.pci_realloc`` to the same value.

When ``amdgpu`` is blacklisted on the kernel command line, whether or not ``required`` asks for it, a node whose ``amdgpu`` driver is not loaded (``initstate`` is not ``live``) is an error in both ``fail`` and ``warn`` mode: the blacklist is only safe when something loads the driver after boot.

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
     - Every CPU idle state at this index or deeper must be disabled on every CPU, read from ``/sys/devices/system/cpu/cpu*/cpuidle/state*/disable``. The failure names the state and the command ``cpupower idle-set -d <index>``, but ``cpupower`` itself is not required. A node with no cpuidle driver passes with a note. ``null`` skips this part
   * - ``max_cstate_params``
     - ``[]``
     - Kernel parameters that must be on the command line, for example ``["processor.max_cstate=1"]``, matched the same way as ``kernel_params.required``. Empty skips this part
   * - ``cpu_governor``
     - ``null``
     - The governor every CPU must use, for example ``"performance"``, read from ``cpufreq/scaling_governor``. ``null`` skips this part

With ``drift`` on, each node is compared with the others on which idle states are disabled and on the governor, even when ``cpu_governor`` is not set.

``env``
-------

.. list-table::
   :widths: 3 3 7
   :header-rows: 1

   * - Field
     - Default
     - Description
   * - ``required``
     - ``HIP_FORCE_DEV_KERNARG`` ``"1"``, ``HSA_OVERRIDE_CPU_AFFINITY_DEBUG`` ``"0"``
     - Variable names and the value each must have in ``sources``. The files are parsed and never sourced, and the last definition of a name wins. Two different static values fail. A value that expands ``$`` or backticks is a warning, because it cannot be read statically. A number is read as text
   * - ``optional``
     - ``{}``
     - Variables that should have these values. A missing or different one is a warning and never fails the node, whatever ``on_mismatch`` says. A name cannot be in both ``required`` and ``optional``
   * - ``sources``
     - ``["/etc/environment"]``
     - Absolute paths of files to read. A directory means its ``*.sh`` files
   * - ``check_session``
     - ``true``
     - Also compare the value a remote command sees, which is what a new SSH session gets, for the ``required`` names. A name set in ``sources`` but not visible to the session is a warning that points at ``pam_env``. With the container orchestrator the value inside the container is compared too. Under SPUR and Slurm this comparison is skipped and every node says so, because the job step does not go through ``pam_env``; the file check still runs

With ``drift`` on, each node is compared with the others on every variable whose name starts with ``HIP_``, ``HSA_``, ``ROCM_`` or ``MIOPEN_`` or is listed in ``required`` or ``optional``. A variable set on some nodes and absent on others is reported.

Version compatibility
=====================

``version_compatibility_check.json`` configures :ref:`version-compatibility-check`. Every field has a default. Drift always runs. The matrix check runs only when ``version_matrix_file`` is set; ``input/config_file/version_matrix/mi3xx.json`` and ``mi4xx.json`` are blank templates to copy and fill in; a template that is not filled in fails setup. The matrix check is also skipped when the matrix has no rows. The expected-values check runs only when ``expected_values_file`` is set. ``input/config_file/version_matrix/expected_values.json`` is the template for that file. A blank expected value is not checked. A key whose name starts with ``_`` in a version matrix or an expected-values file is an example or a comment and is ignored.

.. dropdown:: ``version_compatibility_check.json``

   .. code:: json

      {
          "version": {
              "version_matrix_file": "",
              "version_matrix_enforce": "True",
              "version_drift_reference": "",
              "expected_values_file": ""
          }
      }

.. list-table::
   :header-rows: 1
   :widths: 32 68

   * - Field
     - Meaning
   * - ``version_matrix_file``
     - Path to a version matrix. Blank skips the matrix check. Copy ``mi3xx.json`` or ``mi4xx.json`` to make one.
   * - ``version_matrix_enforce``
     - ``"True"`` fails a node that matches no approved or deprecated entry; a match with a deprecated entry passes with a warning. ``"False"`` records compliance without failing the test. Drift always fails.
   * - ``version_drift_reference``
     - Hostname or IP of the node every other node is compared with. It must be one of the nodes in ``node_dict`` in ``cluster.json``. Blank uses the head node. A host that is not in the run fails setup.
   * - ``expected_values_file``
     - Path to an expected-values file. Blank skips the expected-values check. Copy ``expected_values.json`` to make one. A blank value in the file is not checked. A set value must match on every node.

A version matrix is a JSON file with ``schema_version`` 1, a ``platform`` string, a ``skus`` object, and a ``bkcs`` list. A SKU names itself and may add ``match.market_name`` and ``match.device_id`` to select it. Without ``match``, the SKU name is matched inside the GPU market name, so ``MI325X`` selects ``AMD Instinct MI325X``. Each ``bkcs`` entry is one whole stack: a unique ``bkc_id``, ``status`` of ``approved`` or ``deprecated``, ``comments``, the SKU names it covers in ``skus``, and every component value it constrains, such as ``rocm``, ``amdgpu``, ``nic`` and ``gpu_fw``. A node is compliant only when it matches every value of one entry, so components from two entries never combine. List an approved entry and a deprecated prior entry for the same SKU side by side. ``PLDM_BUNDLE.bundle`` is the PLDM bundle version and ``PLDM_BUNDLE.ifwi`` is the GPU IFWI. Comparison is exact after trimming whitespace. A component omitted from an entry is not constrained. ``required_env`` is optional. It lists variables a BKC depends on, mapped to the expected value or to ``null`` when the variable only has to be set. ``ROCM_PATH`` is not part of a packaged matrix or ``expected_values.json``, and drift does not compare it. ``unset_env`` is optional and lists variables that must not be set. ``SLURM_*`` and ``SPUR_*`` are not part of the check.

Component values are lists of approved strings. A node passes when every value it reports is in the list; it does not need to report all of them. ``gpu_fw`` maps a firmware ID to a list of versions. ``nic`` is keyed by driver name (``version`` and ``firmware``). These are the ``version`` and ``firmware-version`` lines of ``ethtool -i``, compared exactly as printed and not parsed per driver. ``transceiver`` is keyed by module part number (``firmware`` and ``revision``). ``nvme`` is keyed by controller model (``firmware``). A bad matrix fails setup and names the file and the key. It is not reported as a node failure.

A bare ``bios`` or ``bmc`` string such as ``2.0a`` can mean different releases on different server vendors. To scope an entry to an OEM and board, list ``system_vendor``, ``product_name``, ``board_vendor`` and ``board_name`` beside ``bios``, and ``bmc_vendor`` beside ``bmc``. CVS reads the first four from ``/sys/class/dmi/id/`` and ``bmc_vendor`` from ``Manufacturer Name`` in ``ipmitool mc info``, which needs passwordless ``sudo``. Copy the values exactly as the node reports them. A second vendor gets its own entry. The same keys are available in the expected-values file, where a blank value is not checked.

For ``nic``, ``transceiver`` and ``nvme``, the check covers the devices that are on the node. A listed driver, part number or model that the node does not have is not required. A device on the node whose driver, part number or model is not listed fails the node. A node with no devices of a class the entry lists fails, because the hardware is missing. The expected-values file works differently: it names one driver, part or model, and a node without that device fails. Other devices are not checked there.

When the devices on one node report different values and every one is in the approved list, the node is still compliant. The summary starts with ``WARN`` and names the component, the log lists it, and the report marks the cell. Different values on different nodes are reported by ``test_check_version_drift``, which fails them.
