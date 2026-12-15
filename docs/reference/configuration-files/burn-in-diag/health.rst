.. meta::
  :description: Reference for the CVS health test configuration file, covering AGFHC, TransferBench, and RVS burn-in parameters for AMD GPU cluster validation.
  :keywords: CVS, health, AGFHC, TransferBench, RVS, ROCm, GPU, burn-in, AMD Instinct, configuration, JSON, benchmark

***************************************************************************
Health test configuration file reference for Cluster Validation Suite (CVS)
***************************************************************************

The health configuration file controls AGFHC, `TransferBench <https://rocm.docs.amd.com/projects/TransferBench/en/latest/index.html>`_, and `ROCm Validation Suite (RVS) <https://rocm.docs.amd.com/projects/ROCmValidationSuite/en/latest/index.html>`_ burn-in parameters. Use these tests to validate GPU hardware, memory bandwidth, and compute throughput on each cluster node before production workloads.

See :doc:`/how-to/test-suites/burn-in-diag/health` for more information on running these tests.

.. note::

  In this configuration file, ``{user-id}`` resolves to the current username at runtime. You can also manually change this value to your username.

.. dropdown:: ``health_config.json``

  .. code:: json

    {

        "agfhc":
        {
            "path": "/opt/amd/agfhc",
            "package_tar_ball": "/home/{user-id}/PACKAGES/agfhc-mi300x_1.22.0_ub2204.tar.bz2",
            "install_dir": "/home/{user-id}/INSTALL/agfhc/",
            "_comment_env": "Companion-tool paths. Defaults match an /opt/amd install. Update every value when path changes. A missing key falls back to the directory next to path. FIREXS2_APP_PATH and LD_LIBRARY_PATH are derived from FIREXS_PATH; Optional ROCM_PATH is exported too; unset, each node keeps an inherited ROCM_PATH or picks its newest /opt/rocm/core-X.Y whose lib/ provides libamdhip64.so.7 (else any libamdhip64.so*, else /opt/rocm), and appends <ROCM_PATH>/lib to LD_LIBRARY_PATH only when ldconfig does not already resolve libamdhip64.so.7 (an explicit agfhc.env.ROCM_PATH appends unconditionally).",
            "env": {
                "TXB_PATH": "/opt/amd/transferbench",
                "MINIHPL_PATH": "/opt/amd/minihpl",
                "MEMROCKER_PATH": "/opt/amd/memrocker",
                "FIREXS_PATH": "/opt/amd/firexs2",
                "AFIDSAG_PATH": "/opt/amd/afid"
            },
            "_comments_log_dir": "log_dir has to be a NON NFS local file system. CVS runs mkdir -p and test -w on each node before the recipes.",
            "log_dir": "/root/agfhc_logs",
            "hbm_test_duration": "00:01:30"
        },
        "transferbench":
        {
          "path": "/home/{user-id}/INSTALL/TransferBench",
          "git_install_path": "/home/{user-id}/INSTALL/",
          "git_url": "https://github.com/ROCm/TransferBench.git",
          "git_tag": "v1.71.01",
          "_comment_rocm_path": "ROCm installation path. Set the placeholder changeme to auto-detect from /opt/rocm or /opt/rocm/core-*",
          "rocm_path": "<changeme>",
          "_comment_a2asweep_timeout": "Orch.exec timeout seconds for the a2asweep preset. Default 1500 covers the shipped 24-combo sweep plus buffer. Override directly, or omit and derive via a2asweep_combos / a2asweep_sec_per_combo / a2asweep_timeout_buffer.",
          "a2asweep_timeout": 1500,
          "results":
          {
              "bytes_to_transfer": "268435456",
              "path": "/home/{user-id}/INSTALL/TransferBench",
              "_comment_gpu_to_gpu_a2a_per_link_min": "Required a2a guide bar (GB/s): every GPU RTotal_i/(N-1) >= 32.9. Legacy alias gpu_to_gpu_a2a_avg is accepted.",
              "gpu_to_gpu_a2a_per_link_min": "32.9",
              "_comment_gpu_to_gpu_a2a_rtotal": "If set, Run Deck plots raw RTotal with no threshold. Not used for pass/fail.",
              "gpu_to_gpu_a2a_rtotal": "320.0",
              "avg_gpu_to_gpu_p2p_unidir_bw": "33.9",
              "avg_gpu_to_gpu_p2p_bidir_bw": "43.9",
              "best_gpu0_bw": "480.0",
              "32_cu_local_read": "1650",
              "32_cu_local_write": "1250.0",
              "32_cu_local_copy": "800.0",
              "32_cu_rem_read": "48.0",
              "32_cu_rem_write": "48.0",
              "32_cu_rem_copy": "48.0"

          }
        },
        "rvs":
        {
            "path": "<changeme>/bin",
            "git_install_path": "/home/{user-id}/INSTALL/rvs",
            "git_url": "https://github.com/ROCm/ROCmValidationSuite.git",
            "nfs_install": "True",
            "_comment_rocm_path": "ROCm installation path.Set to placeholder changeme auto-detect from /opt/rocm or /opt/rocm/core-*",
            "rocm_path": "<changeme>",
            "_comment_config_path": "RVS config folder. Set config_path_default only. The run suite auto-detects each node's GPU type with amd-smi and uses the matching subfolder (for example conf/MI355X or conf/MI300X) when one exists, so no per-GPU key is needed.",
            "config_path_default": "/opt/rocm/share/rocm-validation-suite/conf",
            "_comment_rvs_test_level": "RVS test level (0-5). 0 runs the individual module tests (mem, gst, iet, pebb, pbqt, babel) and skips the LEVEL test. 1-5 run one combined LEVEL test (test_rvs_level_config) on RVS >= 1.3.0. The individual module tests are then reported as skipped by design, because the LEVEL test covers those modules. On RVS < 1.3.0 the individual tests run instead. Default is 4.",
            "rvs_test_level": 4,
            "tests": [
                {
                    "name": "level_config",
                    "description": "RVS LEVEL Configuration Test - Runs all modules collectively",
                    "timeout": 14400,
                    "expected_pass": true,
                    "fail_regex_patterns": [
                        "met:\\s*FALSE",
                        "pass:\\s*FALSE",
                        "\\[ERROR\\s*\\]",
                        "FAIL",
                        "ERROR:",
                        "peqt false",
                        "RVS-ERROR",
                        "Missing packages\\s*:\\s*([1-9]\\d*)",
                        "Version mismatch packages\\s*:\\s*([1-9]\\d*)"
                    ]
                },
                {
                    "name": "mem_test",
                    "config_file": "mem.conf",
                    "description": "Memory Test",
                    "timeout": 10000,
                    "expected_pass": true,
                    "fail_regex_pattern": "FAIL|\\[ERROR\\s*\\]|RVS-ERROR"
                },
                {
                    "name": "gst_single",
                    "config_file": "gst_single.conf",
                    "description": "GPU Stress Test",
                    "timeout": 18000,
                    "expected_pass": true,
                    "fail_regex_pattern": "met:\\s*FALSE|RVS-ERROR"
                },
                {
                    "name": "iet_stress",
                    "config_file": "iet_stress.conf",
                    "description": "Peak Power Test",
                    "timeout": 3600,
                    "expected_pass": true,
                    "fail_regex_pattern": "pass:\\s*FALSE|RVS-ERROR"
                },
                {
                    "name": "pebb_single",
                    "config_file": "pebb_single.conf",
                    "description": "PCI Express Bandwidth Benchmark",
                    "timeout": 3600,
                    "expected_pass": true,
                    "fail_regex_pattern": "\\[ERROR\\s*\\]|RVS-ERROR"
                },
                {
                    "name": "pbqt_single",
                    "config_file": "pbqt_single.conf",
                    "description": "P2P Benchmark and Qualification Tool",
                    "timeout": 3600,
                    "expected_pass": true,
                    "fail_regex_pattern": "FAIL|ERROR:|RVS-ERROR"
                },
                {
                    "name": "babel_stream",
                    "config_file": "babel.conf",
                    "description": "BABEL Benchmark Test",
                    "timeout": 9000,
                    "expected_pass": true,
                    "fail_regex_pattern": "\\[ERROR\\s*\\]|RVS-ERROR"
                }
            ]
        }

    }



Parameters
==========

The following parameters are available in the health configuration file.

AGFHC
-----

.. |br| raw:: html

    <br />

AGFHC configuration parameters and their defaults are listed below.

.. list-table::
   :widths: 3 3 5
   :header-rows: 1

   * - Configuration parameters
     - Default values
     - Description
   * - ``path``
     - ``/opt/amd/agfhc``
     - Directory that contains the ``agfhc`` executable. Any other path runs ``./install --rocm-tar -o`` on the parent of ``path``, without sudo. That parent must be writable on the nodes.
   * - ``package_tar_ball``
     - ``/home/{user-id}/`` |br| ``PACKAGES/agfhc-mi300x`` |br| ``_1.22.0_ub2204.tar.bz2``
     - Path where the tar ball is downloaded
   * - ``install_dir``
     - ``/home/{user-id}/INSTALL/agfhc/``
     - Path where AGFHC runs
   * - ``env``
     - ``TXB_PATH=/opt/amd/transferbench``, ``MINIHPL_PATH=/opt/amd/minihpl``, ``MEMROCKER_PATH=/opt/amd/memrocker``, ``FIREXS_PATH=/opt/amd/firexs2``, ``AFIDSAG_PATH=/opt/amd/afid``, optional ``ROCM_PATH``
     - Companion-tool paths exported for every AGFHC run, including ``/opt/amd``. Update them when ``path`` changes. A missing key falls back to ``<parent of path>/transferbench``, ``minihpl``, ``memrocker``, ``firexs2``, or ``<path>/sag`` for ``AFIDSAG_PATH``. ``FIREXS2_APP_PATH`` and ``LD_LIBRARY_PATH`` are derived from ``FIREXS_PATH``; ``ROCM_PATH`` is exported too; when unset, each node preserves an inherited ``ROCM_PATH`` or uses its newest ``/opt/rocm/core-X.Y`` whose ``lib`` directory provides ``libamdhip64.so.7`` (falling back to any ``libamdhip64.so*``, then ``/opt/rocm``), and appends ``<ROCM_PATH>/lib`` after inherited ``LD_LIBRARY_PATH`` only when ``ldconfig`` does not already resolve ``libamdhip64.so.7`` (an explicit ``agfhc.env.ROCM_PATH`` appends unconditionally).
   * - ``log_dir``
     - ``/root/agfhc_logs``
     - Local, non-NFS log directory. CVS runs ``mkdir -p`` and ``test -w`` on each node before the recipes.
   * - ``hbm_test_duration``
     - 00:01:30
     - HBM test duration
   * - ``recipe_timeouts``
     - Not set
     - Optional, ``csp_qual_agfhc`` only. Seconds each recipe may run before CVS stops waiting; each value must be more than 30. The run stops before the first recipe if a name is not one of the recipes below or a value is not valid. Keyed by ``all_lvl5``, ``hbm_lvl5``, ``minihpl``, ``xgmi_lvl1``, ``pcie_lvl2`` or ``all_perf``. A recipe you leave out keeps its built-in limit: 10830 ``all_lvl5``, 43260 ``hbm_lvl5``, 18060 ``minihpl``, 1230 ``xgmi_lvl1``, 3030 ``pcie_lvl2``, 7200 ``all_perf``. Each node stops ``agfhc`` and its tools itself about 30 seconds before the limit, so they do not run past the limit even if CVS is gone. At the limit CVS also sweeps any that remain, fails the recipe with ``TIMEOUT``, and shows ``TIMEOUT`` in the Run Deck. If you stop the run with Ctrl-C or SIGTERM, CVS stops ``agfhc`` on the nodes the same way; after a SIGKILL or a lost connection it keeps running until the limit.

TransferBench
-------------

TransferBench configuration parameters and their defaults are listed below.

.. list-table::
   :widths: 3 3 5
   :header-rows: 1

   * - Configuration parameters
     - Default values
     - Description
   * - ``path``
     - ``/opt/amd/transferbench``
     - Path where TransferBench is installed
   * - ``git_install_path``
     - ``/home/{user-id}/INSTALL/``
     - Path where the Git repo is installed
   * - ``git_url``
     - `https://github.com/ROCm/TransferBench.git <https://github.com/ROCm/TransferBench.git>`_
     - URL for Git repo
   * - ``git_tag``
     - ``v1.71.01``
     - Git tag to checkout after cloning TransferBench
   * - ``rocm_path``
     - ``<changeme>``
     - Set the path of rocm
   * - ``a2asweep_timeout``
     - ``1500``
     - Orchestrator timeout in seconds for ``test_transfer_bench_a2asweep``. When set, this value wins. When omitted, CVS derives the timeout as ``a2asweep_combos`` × ``a2asweep_sec_per_combo`` + ``a2asweep_timeout_buffer`` (defaults ``24``, ``50``, ``300`` → ``1500``), and never returns less than ``600`` (the former hard-coded 10-minute limit). Raise this on slower nodes or larger custom sweep ranges so a healthy sweep is not aborted mid-run.
   * - ``a2asweep_combos``
     - ``24``
     - Optional. Combo count used only when ``a2asweep_timeout`` is omitted. Matches the default TransferBench a2asweep table size (block size × unroll combinations).
   * - ``a2asweep_sec_per_combo``
     - ``50``
     - Optional. Seconds assumed per combo when deriving ``a2asweep_timeout``.
   * - ``a2asweep_timeout_buffer``
     - ``300``
     - Optional. Extra seconds added after ``combos`` × ``sec_per_combo`` when deriving ``a2asweep_timeout``.
   * - ``bytes_to_transfer``
     - 268435456
     - Amount of data to transfer in bytes (256 MB); this is the payload size for bandwidth tests
   * - ``gpu_to_gpu_a2a_per_link_min``
     - 32.9
     - Required guide bar for ``test_transfer_bench_a2a`` (GB/s). For each GPU, ``RTotal_i / (N-1)`` must be at least this value (coverage-matrix bar 32.9). Pytest and Run Deck both require this key (or the legacy alias ``gpu_to_gpu_a2a_avg``). Benign VMware provider ``No such file`` lines are ignored by scanning; other provider failures are not.
   * - ``gpu_to_gpu_a2a_rtotal``
     - 320.0
     - If present, Run Deck also plots raw per-GPU RTotal series **without** a threshold (annotation only), so chart status cannot disagree with the per-link cell gate. Not used for pass/fail; omitting ``gpu_to_gpu_a2a_per_link_min`` fails a2a in both pytest and Run Deck.
   * - ``avg_gpu_to_gpu_p2p_unidir_bw``
     - 33.9
     - Average peer-to-peer unidirectional bandwidth (GB/s) between GPU pairs
   * - ``avg_gpu_to_gpu_p2p_bidir_bw``
     - 43.9
     - Average peer-to-peer bidirectional bandwidth (GB/s) between GPU pair
   * - ``best_gpu0_bw``
     - 480.0
     - Best measured bandwidth (GB/s) for GPU 0
   * - ``32_cu_local_read``
     - 1650
     - Local memory read bandwidth (GB/s) using 32 CUs
   * - ``32_cu_local_write``
     - 1250.0
     - Local memory write bandwidth (GB/s) using 32 CUs
   * - ``32_cu_local_copy``
     - 800.0
     - Local memory copy bandwidth (GB/s) using 32 CUs
   * - ``32_cu_rem_read``
     - 48.0
     - Remote memory read bandwidth (GB/s) using 32 CUs
   * - ``32_cu_rem_write``
     - 48.0
     - Remote memory write bandwidth (GB/s) using 32 CUs
   * - ``32_cu_rem_copy``
     - 48.0
     - Remote memory copy bandwidth (GB/s) using 32 CUs

ROCm Validation Suite (RVS)
---------------------------

RVS configuration parameters and their defaults are listed below.

.. list-table::
   :widths: 3 3 5
   :header-rows: 1

   * - Configuration parameters
     - Default values
     - Description
   * - ``path``
     - ``<changeme>/bin``
     - Directory that holds ``rvs``. The tests look here first, then in ``/opt/rocm/extras-<ROCm major>/bin`` and ``<rocm_path>/bin``, then ``<git_install_path>/bin``, then on ``PATH``. The directory they find goes on ``PATH`` when they run ``rvs``.
   * - ``tarball_url``
     - ``https://stable.repo.amd.com/``
       |br| ``rocm/extras/rvs/tarball/``
       |br| ``amdrocm10-rvs-1.7.112-1077-Linux.tar.gz``
     - RVS tarball that ``install_rvs`` downloads on ROCm 10 and newer when the package install is not used. Older ROCm ignores it.
   * - ``tarball_sha256``
     - ``""``
     - Optional SHA-256 of the tarball in ``tarball_url``, as 64 hexadecimal characters. ``install_rvs`` checks it before extracting the tarball and fails the install on a mismatch. When empty, the tarball is not verified.
   * - ``rocm_runtime_lib_path``
     - ``""``
     - Optional colon-separated directories placed first in ``LD_LIBRARY_PATH`` for ``rvs``. The tests already add the ``lib`` directory of the RVS install and the ``lib`` and ``lib/llvm/lib`` directories of the detected ROCm.
   * - ``git_install_path``
     - ``/home/{user-id}/INSTALL/rvs``
     - Directory the RVS tarball is downloaded to, and extracted under on every node when any node lacks passwordless sudo
   * - ``git_url``
     - `https://github.com/ROCm/ROCmValidationSuite.git <https://github.com/ROCm/ROCmValidationSuite.git>`_
     - URL for Git repo
   * - ``nfs_install``
     - True
     - Set the flag to install nfs
   * - ``rocm_path``
     - ``<changeme>``
     - Set the path of rocm
   * - ``config_path_default``
     - ``/opt/rocm/share/`` |br| ``rocm-validation`` |br| ``-suite/conf``
     - Base folder for the RVS config files. The run suite detects each node's GPU type with ``amd-smi`` and uses the matching subfolder, such as ``MI355X``, when it exists. There is no per-GPU key to set.
   * - ``rvs_test_level``
     - 4
     - Test level (0-5). ``0`` runs the individual module tests and skips the LEVEL test. ``1`` to ``5`` run one combined LEVEL test on RVS 1.3.0 or newer, and the individual module tests are reported as skipped because the LEVEL test covers them. On earlier RVS versions the individual tests run instead.
   * - ``name``
     - ``level_config``
     - Test name
   * - ``description``
     - RVS LEVEL Configuration Test - Runs all modules collectively
     - Test description
   * - ``timeout``
     - 14400
     - Timeout in secs
   * - ``expected_pass``
     - True
     - Result
   * - ``fail_regex_pattern``
     - Values:
        - ``"met:\\s*FALSE",``
        - ``"pass:\\s*FALSE",``
        - ``"\\[ERROR\\s*\\]",``
        - ``"FAIL",``
        - ``"ERROR:",``
        - ``"peqt false",``
        - ``"RVS-ERROR",``
        - ``"Missing packages\\s*:\\s*([1-9]\\d*)",``
        - ``"Version mismatch packages\\s*:\\s*([1-9]\\d*)"``
     - Regular expressions
   * - ``name``
     - ``mem_test``
     - Test name
   * - ``config_file``
     - ``mem_test.conf``
     - Test config file
   * - ``description``
     - Memory test
     - Test description
   * - ``timeout``
     - 10000
     - Timeout in secs
   * - ``expected_pass``
     - True
     - Result
   * - ``fail_regex_pattern``
     - ``FAIL|\\[ERROR\\s*\\]|RVS-ERROR``
     - Failure expression
   * - ``name``
     - ``gst_single``
     - Test name
   * - ``config_file``
     - ``gst_single.conf``
     - Test config file
   * - ``description``
     - GPU Stress Test
     - Test description
   * - ``timeout``
     - 18000
     - Timeout in secs
   * - ``expected_pass``
     - True
     - Result
   * - ``fail_regex_pattern``
     - ``met:\\s*FALSE|RVS-ERROR``
     - Failure expression
   * - ``name``
     - ``iet_stress``
     - Test name
   * - ``config_file``
     - ``iet_stress.conf``
     - Test config file
   * - ``description``
     - Peak Power Test
     - Test description
   * - ``timeout``
     - 3600
     - Timeout in secs
   * - ``expected_pass``
     - True
     - Result
   * - ``fail_regex_pattern``
     - ``\\[ERROR\\s*\\]|RVS-ERROR``
     - Failure expression
   * - ``name``
     - ``pbqt_single``
     - Test name
   * - ``config_file``
     - ``pbqt_single.conf``
     - Test config file
   * - ``description``
     - P2P Benchmark and Qualification Tool
     - Test description
   * - ``timeout``
     - 3600
     - Timeout in secs
   * - ``expected_pass``
     - True
     - Result
   * - ``fail_regex_pattern``
     - ``FAIL|ERROR:|RVS-ERROR``
     - Failure expression
   * - ``name``
     - ``babel_stream``
     - Test name
   * - ``config_file``
     - ``babel_stream.conf``
     - Test config file
   * - ``description``
     - BABEL Benchmark Test
     - Test description
   * - ``timeout``
     - 9000
     - Timeout in secs
   * - ``expected_pass``
     - True
     - Result
   * - ``fail_regex_pattern``
     - ``\\[ERROR\\s*\\]|RVS-ERROR``
     - Failure expression
