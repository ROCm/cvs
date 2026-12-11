# cvs accept: run an acceptance guide

> **NOTE: `cvs accept` is a PREVIEW feature. Use it at your own risk.** It is partly built and may change or break in a later CVS release, including the acceptance manifests, the results and the summary format. It is not in the CVS documentation, and `cvs` hides it unless `CVS_PREVIEW` is set to `1`, `true`, `yes` or `on`.

```bash
export CVS_PREVIEW=1
```

`cvs accept` runs an acceptance guide requirement by requirement. An **acceptance manifest** lists every requirement of the guide, whether it is enabled, and the CVS suite and tests that verify it. `cvs accept` derives the suites to run from the enabled requirements, fills every suite config from your cluster's facts and your answers, runs each suite once, and judges each requirement from the results of its own tests.

CVS ships one manifest per guide. This release ships the AMD Instinct Customer Acceptance Guide, MI325X page.

## Before you begin

- A cluster file for the nodes, as for `cvs run`, and passwordless SSH from the machine running `cvs` to the nodes. On a cluster reachable only through Slurm or SPUR, a job instead (see [Run on a Slurm or SPUR cluster](#run-on-a-slurm-or-spur-cluster)).
- A node you trust to be configured correctly, passed as `--golden_node`. Its readings fill the configs, and every node is compared with them.

## Copy the manifest

List the shipped manifests and copy the one for your guide into your workspace folder. The `acceptance_manifest` folder is listed only while `CVS_PREVIEW` is set.

```bash
cvs config list acceptance_manifest
mkdir -p ./cvs_accept_workspace
cvs config copy cluster_file/cluster.json --output ./cvs_accept_workspace/cluster.json
cvs config copy acceptance_manifest/mi325x_acceptance_manifest_v1.json \
  --output ./cvs_accept_workspace/mi325x_acceptance_manifest.json
```

Edit the copy, not the shipped file, and leave `guide.guide_version` as it is: `cvs accept` uses it to find the shipped manifest your copy belongs to.

In the copy:

- `acceptance_check_list` lists every requirement in run order. Set `enabled` to `false` to leave one out, and say why in `_reason`. A requirement CVS has no test for yet ships disabled, with its reason.
- `guide_requirements.<REQ_ID>` names the suite and tests that verify a requirement. Changing them changes what the requirement means, and the run is labeled Customer Acceptance (see below). A `config_file` there runs that requirement's suite with that config; each suite runs once per distinct config.
- `suite_inputs.<suite>.config_overrides` answers fields of that suite's config, with the same keys as `cvs generate suite_config_json --override_config`. Suites that share a config share one generated file, so they must not set the same field to different values.
- `global_config_overrides` holds values that are the same for every suite, such as a shared folder. An entry fills a field only where the config ships a placeholder, and each entry can also be used as `{name}` inside any override value.
- `bkc` holds the guide's best known configuration. A value shown as `<amd-pending: ...>` is not supplied yet; until it is, nodes are compared with your golden node, and you answer the field yourself.

## Detect the cluster facts

`cvs accept` reads the facts it needs from the golden node the first time it runs in a workspace, and writes them to `<workspace>/detected_config_inputs.json`. To review them first, detect them into that file yourself. `cvs generate detected_config_json` may be a beta command, shown only with `CVS_BETA` set; `cvs accept` sets it for the generators it calls.

```bash
CVS_BETA=1 cvs generate detected_config_json \
  --template ./cvs_accept_workspace/detected_config_template.json \
  --cluster_file ./cvs_accept_workspace/cluster.json \
  --golden_node 192.168.1.11 \
  -o ./cvs_accept_workspace/detected_config_inputs.json
```

Later runs reuse the file only when it was detected with the same cluster file and, if you pass `--golden_node`, from that node. Otherwise the run stops and says what differs. Pass `--redetect` to read the facts again; the old file is kept with its date in the name.

## Check the plan with a dry run

```bash
cvs accept --manifest ./cvs_accept_workspace/mi325x_acceptance_manifest.json \
  --cluster_file ./cvs_accept_workspace/cluster.json \
  --golden_node 192.168.1.11 --dry_run
```

The dry run checks the manifest, detects or reuses the facts, generates every config the plan needs, and prints the plan: the installers, then each suite with the requirements it serves. It installs and runs nothing.

If a field is still unanswered, the run lists each one with its file, its suites, the key to set and the marker it holds, and stops. Answer each in that suite's `config_overrides` (or in `global_config_overrides`) and run the dry run again. The generated configs are rebuilt on every run, so editing them is not a fix.

## Run the acceptance

Run the same command without `--dry_run`. The run can take many hours, so start it in `tmux` or `screen`.

- The installers the plan needs run first, once each. A failed installer marks the suites that need it as not run; the others still run. `--skip_install` skips the installers when the tools are already in place; their config fields then need no answers.
- Each suite runs once, in the order of the guide. A failed suite does not stop the run. `--fail_fast` stops after the first failed suite instead, and the rest are reported as not run.
- Ctrl-C lets the running suite stop, marks the rest as not run and still writes the summary.

Each suite runs only the tests its enabled requirements name, plus the setup and report tests it needs (for example the RCCL firewall and host-information tests, or the preflight report); a requirement that names `*` runs the whole suite, and the training, inference and benchmark suites always run whole, because their checks read the workload run earlier in the suite. A test name selects that test with all its cases, `name[case]` selects one case, and a test in a class is named `TestClass::test_name`; names are matched exactly, and the older preflight names are understood as `cvs run` understands them. A test that needs another one's results brings it in (for example Node Smoke Tier 2 brings Tier 1). `PYTEST_ADDOPTS` is not passed to these runs. Before anything is installed, the run, and the dry run, collect each suite with your generated config and stop if a test a requirement names is not found.

## Run on a Slurm or SPUR cluster

When the nodes are reachable only through Slurm, allocate them first and pass the job ID. `cvs accept` runs on a Slurm submit host, never as a job step, and starts every node-side action as a step of that job, one at a time: fact detection, each installer and each suite. Everything else (the manifest, the configs, the unresolved gate, the collect-only check, judging, the summary and the report) runs on the submit host.

```bash
salloc -N 2 --ntasks-per-node 1 --gpus-per-node 8 --exclusive -t 24:00:00 --no-shell   # job 1234
export CVS_PREVIEW=1
cvs accept --manifest /shared/$USER/acc/mi325x_acceptance_manifest.json \
  --workspace /shared/$USER/acc --job_id 1234 --dry_run
cvs accept --manifest /shared/$USER/acc/mi325x_acceptance_manifest.json \
  --workspace /shared/$USER/acc --job_id 1234
```

It can also run inside the job's own `salloc` shell or batch script; `--job_id` must then be that job. On a site whose `salloc` shell is itself a step (`use_interactive_step`), `cvs accept` refuses it: allocate with `salloc --no-shell` and run it on the submit host. Each step is

```
srun --jobid=1234 --overlap --nodes=N --ntasks=N --nodelist=<the job's nodes> --ntasks-per-node=1 --mpi=none \
  --job-name=cvs-accept:<attempt token>:<run> [--gpus-per-node=G]
```

with the Slurm and `srun` options of the shell removed from its environment (the controller settings `SLURM_CONF`, `SLURM_CONF_SERVER` and `SLURM_CLUSTERS` stay), so nothing else shapes the step. The token keeps the step names of two attempts in one job apart. Inside each step `cvs run` runs as on any managed run: rank 0 runs pytest, the other nodes host agents.

- **Before anything runs** the job must be `RUNNING` and yours. A `--cluster_file` is optional and may name only nodes of the job; it is copied into the attempt folder for the suite steps, and the collect-only check always uses every node of the job; `--golden_node` must be a node of the job (default: its first node, recorded as unverified). One step on every node checks that it sees the attempt folder and runs the same `cvs` as the submit host, so the workspace must be on storage every node mounts at the same path, and CVS must be installed there too.
- **Facts** are read on every node with `cvs generate detected_config_json --local` into `<attempt>/facts/<node>.json`; the golden node's file is used. A saved facts file is reused only when it was read on the same nodes.
- **Time.** The job's time limit covers the whole attempt. The dry run prints the time left next to the guide's minimum run times of the planned suites, and warns when the job looks too short; those are the guide's minimums, not what CVS takes. After every step the job is read again; if it has ended, or now runs on other nodes, the remaining runs are not run, and the summary is still written.
- **Ctrl-C** cancels the running step (`scancel <job>.<step>`), never the job. Keep the submit-host session alive (`tmux` or `screen`): a step ends with its `srun`.
- The summary records the job in `evidence.test_environment.cluster` (scheduler, job ID, nodes, GPUs per node) and each run's step name.

### SPUR

> **NOTE: SPUR support has not been run on a SPUR cluster yet.** It follows what CVS knows of SPUR from its managed `cvs run` support and is covered by unit tests only, so `--job_id` on SPUR may not work as described here. Run a dry run first, and report what you find.

On SPUR, start `cvs accept` from the allocation's own shell or batch script, where `SPUR_JOB_ID` is set; `--job_id` must be that allocation. Attaching to an allocation from outside it is not supported. Each step is

```
spur run --overlap -N N -n N --ntasks-per-node 1 --mpi=none [--gpus-per-node G]
```

- The nodes come from `SPUR_NODES`, and GPUs per node from `SPUR_GPUS_PER_NODE` or `SLURM_GPUS_PER_NODE`; allocate with `--gpus-per-node`, or the steps request no GPUs (the run warns).
- SPUR 0.11 ignores `--nodelist` on steps, so every step uses the whole allocation. Its steps are unnamed: Ctrl-C stops the running step through `spur run`, and the allocation keeps running.
- The allocation is not read again after a step and its time left is not known, so the dry run shows no time check and a step that cannot start fails its suite.
- The node check, facts as a step, the collect-only check and the summary work as on Slurm, with `"scheduler": "spur"`.

## Read the results

Every run creates a new folder in the workspace, `accept-<timestamp>`, so an earlier attempt is never overwritten. It holds:

- `acceptance_manifest.json`, a read-only copy of the manifest that ran.
- The generated configs, the override file each was generated with, and the facts used.
- Each suite's own run folder with its report and bundle, and its JUnit results.
- `acceptance_compliance_summary.json`, the result.
- `report/`, the consolidated report of this attempt's suite runs, built with `cvs consolidate-report` after the summary when this CVS has that command (the run says at the start if it does not). The report opens with an acceptance section that renders the summary: the label and verdict as the summary states them, the requirement table, suite coverage and deviations. It comes from `cvs consolidate-report --acceptance_summary <summary>`, which the run passes for you; without that flag a consolidated report has no acceptance section. If the report cannot be built, the run warns and the result stands. When a suite runs with two configs, the report may show them as two runs of the same suite; the summary judges each requirement from the run of its own config. A suite that fails before it writes its Run Deck is not in the report at all; the run names such suites at the end, and their results are in the summary.

The summary gives one result per requirement, in the guide's order. A requirement is:

- `passed` when every test it lists passed;
- `failed` when one failed or errored, was not collected, or its suite wrote no results;
- `skipped` when none failed but one was skipped: a skipped test does not meet the requirement;
- `not_run` when its suite did not run;
- `disabled` when the manifest turns it off, with the reason.

The run passes when every enabled requirement passed, except Record and Optional ones, which are reported without deciding the result.

Every run also gets a label, from a comparison of your manifest with the shipped manifest of the same guide. The label says what ran, not whether it passed:

- **AMD Acceptance**: the guide as shipped. Every requirement it enables is enabled, with its suite, tests and config, and every override either answers a site field or matches the shipped manifest.
- **Modified Acceptance**: part of the guide is left out (a requirement disabled) or a suite runs another config file, but no bar is changed.
- **Customer Acceptance**: a bar is changed: a requirement's tests or suite, a value the shipped manifest sets, a concrete value in a shipped config, a threshold, or a BKC value. A manifest whose `guide_version` starts with `custom:` is always Customer Acceptance.

Answering a field that ships as a placeholder never changes the label. Requirements you enable beyond the shipped manifest are listed but do not change it either. The dry run prints the label, the summary lists every difference behind it, and the summary and the last console line show the label with the result as `display_verdict`, for example `AMD Acceptance — FAILED (2 of 23 requirements failed)`, with the number of requirements passed over those enabled and over the whole guide.

The summary also records the CVS version, the hashes of the manifest, cluster file and facts, the golden node's software, and each BKC value against the golden node's reading.

`cvs accept` exits `0` when the run passes, `1` when it does not, `2` when it stopped before any suite ran, and `130` when it was interrupted. It runs over SSH, or with `--job_id` as steps of a Slurm job; it does not run inside a job step itself.
