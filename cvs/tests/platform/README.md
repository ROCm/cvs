Host OS config checks, BIOS checks, Firmware/Driver checks, Network config checks
The host check scripts, which can validate anything on host side like new model load balancing enable, PCIE checks, kernel version, rocm version, IFoE/AFM device firmware and ifoe kernel module version and so on.


# Host readiness checks

Host readiness tests check that each node is configured for a GPU workload: `test_gpu_idle_state`, `test_host_kernel_params`, `test_host_os_tuning`, `test_host_persistent_env`, `test_host_inventory` and `test_host_platform_extras`. They read the `host.idle_state`, `host.kernel_params`, `host.os_tuning`, `host.env`, `host.inventory` and `host.platform_extras` sections of the same `host_config.json`; a missing or disabled section skips its test, while a section set to `null` fails it. Probes are in `cvs/lib/platform/host_*.py`, and each test is wired through `_run_host_readiness` in `host_configs_cvs.py`.

To run only these:

```
cvs run host_configs_cvs test_gpu_idle_state test_host_kernel_params test_host_os_tuning test_host_persistent_env test_host_inventory test_host_platform_extras --cluster_file ~/cvs_workspace/cluster.json --config_file ~/cvs_workspace/platform/host_config.json --capture=tee-sys -vvv -s
```

For the fields and drift, see the platform pages under `docs/how-to/test-suites/burn-in-diag/platform.rst` and `docs/reference/configuration-files/burn-in-diag/platform.rst`.

# How to run the tests

This Pytest script can be run in the following fashion (for the details on arguments and their purpose, please refer the main README under the CVS parent folder

```
(myenv) [user@host]~/cvs:(main)$
(myenv) [user@host]~/cvs:(main)$pwd
/home/user/cvs/cvs
(myenv) [user@host]~/cvs:(main)$pytest -vvv --log-file=/tmp/test.log -s ./tests/platform/host_configs_cvs.py --cluster_file input/cluster_file/cluster.json  --config_file input/config_file/platform/host_config.json --html=/var/www/html/cvs/rochpl.html --capture=tee-sys --self-contained-html

```
