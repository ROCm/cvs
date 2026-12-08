.. meta::
  :description: Run CVS platform host configuration check tests to verify OS, kernel, ROCm, BIOS, PCIe, and GPU firmware versions across AMD Instinct cluster nodes.
  :keywords: CVS, platform, AMD Instinct, ROCm, AMD, GPU, Linux, Ubuntu, BIOS, PCIe, kernel, host configuration

************************************************************************
Run CVS platform host configuration check tests on AMD Instinct clusters
************************************************************************

Platform tests validate host OS configuration, BIOS version, firmware, driver, PCIe settings, and GPU health on each cluster node. Run platform tests before burn-in to catch configuration mismatches early.

.. _platform-prerequisites:

Prerequisites
=============

``test_check_dmesg_driver_errors`` reads each node's kernel journal with ``journalctl -k``. The user that runs CVS must be in the ``systemd-journal`` or ``adm`` group, or have passwordless ``sudo`` for ``journalctl -k``. A node where neither works fails the check as denied. A ``sudo`` rule that allows only ``dmesg`` is no longer enough.

.. _platform-set-up-config:

Set up config
=============

1. Copy the platform configuration file:

   .. code:: bash

     cvs config copy platform/host_config.json --output ~/cvs_workspace/platform/host_config.json

2. Edit the file and replace the values with your cluster's actual versions — leave no ``<changeme>`` placeholders:

   - ``os_version``
   - ``kernel_version``
   - ``rocm_version``
   - ``bios_version``
   - ``nic_link_interfaces``
   - ``backend_nic_count``

For the complete field reference and expected-value format, see :doc:`/reference/configuration-files/burn-in-diag/platform`.

.. _platform-run-tests:

Run tests
=========

Run host check scripts to validate host-side configurations, such as model load balancing enablement, PCIe checks, kernel version, and ROCm version.

You can list all available host check test cases using the CLI:

.. code:: bash

  cvs list host_configs_cvs

.. code:: text

  Available tests in host_configs_cvs:
    - test_check_os_release
    - test_check_kernel_version
    - test_check_bios_version
    - test_check_rocm_version
    - test_check_gpu_fw_version
    - test_check_pci_realloc
    - test_check_iommu_pt
    - test_check_numa_balancing
    - test_check_online_memory
    - test_check_pci_accelerators
    - test_check_gpu_pcie_speed_width
    - test_check_be_nic_pcie_speed_width
    - test_check_be_nic_link_speed
    - test_check_pci_acs
    - test_check_dmesg_driver_errors
    - test_check_ifoe_sw_details

Run the platform host check suite:

.. code:: bash

  cvs run host_configs_cvs \
    --cluster_file ~/cvs_workspace/cluster.json \
    --config_file ~/cvs_workspace/platform/host_config.json \
    --capture=tee-sys -vvv -s

Run on managed compute
~~~~~~~~~~~~~~~~~~~~~~

See :doc:`/how-to/run-on-managed-compute` for guidance on running these platform tests on managed compute.
