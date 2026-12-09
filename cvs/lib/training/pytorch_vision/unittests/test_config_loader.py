import json
import re
import tempfile
import unittest
import warnings
from pathlib import Path

from cvs.lib.training.pytorch_vision.utils.config_loader import (
    load_vision_variant,
    resolve_node_thresholds,
    validate_sweep_selector,
)
from cvs.lib.training.pytorch_vision.utils.metrics import GATED_METRICS


def _config():
    return {
        "schema_version": 1,
        "framework": "pytorch_vision_training",
        "gpu_name": "MI325X",
        "enforce_thresholds": True,
        "threshold_json": "w1_threshold.json",
        "paths": {
            "shared_fs": "/home/{user-id}",
            "models_dir": "{shared_fs}/models",
            "log_dir": "{shared_fs}/LOGS",
            "hf_token_file": "{shared_fs}/.hf_token",  # nosec B105 # path or label, not a credential
        },
        "model": {"id": "torchvision/resnet50", "remote": 0},
        "container": {
            "lifetime": "per_run",
            "name": "vision_w1",
            "image": "rocm/pytorch:test",
            "runtime": {"name": "docker", "args": {}},
        },
        "training": {
            "distributed": False,
            "gpus_per_node": 8,
            "warmup_steps": 2,
            "steps": 4,
            "peak_tflops_per_gpu": 1307.4,
            "env_vars": {},
            "error_patterns": {},
            "sweeps": [
                {
                    "name": "cell-w1",
                    "label": "W1-BF16-R224-B128",
                    "model": "resnet50",
                    "precision": "BF16",
                    "batch_size": 128,
                    "image_size": 224,
                    "gradient_accumulation_steps": 1,
                    "training_flops_per_image": 24600000000,
                }
            ],
            "enabled_sweep_list": ["cell-w1"],
        },
    }


def _thresholds():
    return {"cell-w1": {f"training.{metric}": {"kind": "info"} for metric in GATED_METRICS}}


def _target_accuracy_config(enabled=True):
    config = _config()
    config["training"].update(
        {
            "enabled": enabled,
            "run_mode": "train_to_accuracy",
            "phase": "accuracy",
            "max_epochs": 90,
            "eval_enabled": True,
            "eval_every_epochs": 1,
            "eval_sample_count": 50_000,
            "warmup_steps": 0,
            "learning_rate": 0.8,
            "momentum": 0.9,
            "weight_decay": 0.0001,
            "lr_schedule": {
                "name": "multistep",
                "warmup_epochs": 5,
                "milestones_epochs": [30, 60, 80],
                "gamma": 0.1,
            },
            "accuracy": {"target_top1_pct": 75.5, "target_top5_pct": 92.5},
            "convergence": {
                "enabled": True,
                "stop_when_reached": True,
                "target_top1_pct": 75.5,
            },
        }
    )
    config["training"]["sweeps"][0].update(
        {
            "model": "resnet50",
            "precision": "BF16",
            "batch_size": 256,
            "image_size": 224,
            "gradient_accumulation_steps": 1,
            "data_mode": "rocal",
            "dataset_path": "/datasets/imagenet",
            "rocal_device": "gpu",
            "augmentation": "standard",
        }
    )
    return config


class TestVisionConfigLoader(unittest.TestCase):
    def _load(self, config=None, thresholds=None):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        (root / "w1_config.json").write_text(json.dumps(config or _config()))
        (root / "w1_threshold.json").write_text(json.dumps(thresholds or _thresholds()))
        return load_vision_variant(root / "w1_config.json", {"username": "tester"})

    def test_gpu_name_is_uppercased_and_exposed_as_gpu_arch(self):
        """gpu_name matches Megatron/TorchTitan; gpu_arch stays an alias for the
        shared report layer."""
        config = _config()
        config["gpu_name"] = "mi325x"
        variant = self._load(config)
        self.assertEqual(variant.gpu_name, "MI325X")
        self.assertEqual(variant.gpu_arch, "MI325X")

    def test_unknown_gpu_name_is_rejected(self):
        config = _config()
        config["gpu_name"] = "MI999X"
        with self.assertRaisesRegex(ValueError, "gpu_name must be one of"):
            self._load(config)

    def test_inline_documentation_keys_are_accepted(self):
        """The shipped configs carry _*_comment keys like the other training
        suites; they must not trip schema validation."""
        config = _config()
        config["_format_note"] = "doc"
        config["_sweeps_comment"] = "doc"
        variant = self._load(config)
        self.assertEqual(variant.training.workload, "W1")

    def test_loads_and_resolves_paths(self):
        variant = self._load()
        self.assertEqual(variant.paths.log_dir, "/home/tester/LOGS")
        self.assertEqual(variant.cell_key("cell-w1"), "cell-w1")
        self.assertEqual(variant.cell_key("W1-BF16-R224-B128", 224, 128), "cell-w1")

    def test_rejects_unknown_run(self):
        config = _config()
        config["training"]["enabled_sweep_list"] = ["missing"]
        with self.assertRaisesRegex(ValueError, "unknown sweeps"):
            self._load(config=config)

    def test_rejects_invalid_error_pattern(self):
        config = _config()
        config["training"]["error_patterns"] = {"bad": "["}
        with self.assertRaisesRegex(ValueError, "is invalid"):
            self._load(config=config)

    def test_rejects_sweep_name_label_collision(self):
        config = _config()
        config["training"]["sweeps"][0]["label"] = "cell-w1"
        with self.assertRaisesRegex(ValueError, "names and labels must be distinct"):
            self._load(config=config)

    def test_the_log_bind_follows_a_non_default_log_dir(self):
        from cvs.lib.utils.config_loader import substitute_config

        config = _config()
        config["paths"]["log_dir"] = "/shared/project/LOGS"
        config["container"]["runtime"]["args"]["volumes"] = ["{paths.log_dir}:{paths.log_dir}"]
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path = Path(tmp.name) / "w1_config.json"
        path.write_text(json.dumps(config))
        (Path(tmp.name) / "w1_threshold.json").write_text(json.dumps(_thresholds()))
        raw, _ = substitute_config(path, {"username": "tester"})
        self.assertEqual(raw["container"]["runtime"]["args"]["volumes"], ["/shared/project/LOGS:/shared/project/LOGS"])

    def test_threshold_tolerance_and_reference_are_checked_at_load(self):
        bad_specs = (
            {"kind": "within", "value": 100, "tolerance_pct": -1},
            {"kind": "min_ratio", "value": 0.9, "reference": "training.images_per_sec_typo"},
            {"kind": "min_ratio", "value": 0.9, "reference": "images_per_sec"},
            {"kind": "within", "by_nodes": {"1": {"value": 100, "tolerance_pct": -1}}},
        )
        for spec in bad_specs:
            with self.subTest(spec=spec):
                thresholds = _thresholds()
                thresholds["cell-w1"]["training.images_per_sec"] = spec
                with self.assertRaises(ValueError):
                    self._load(thresholds=thresholds)
        thresholds = _thresholds()
        thresholds["cell-w1"]["training.images_per_sec"] = {
            "kind": "min_ratio",
            "value": 0.9,
            "reference": "training.images_per_sec_per_gpu",
        }
        self.assertTrue(self._load(thresholds=thresholds))

    def test_sweep_label_must_be_one_safe_path_component(self):
        for label in ("../escape", "a/b", "a\\b", ".", "..", "", "bad\nlabel", "x" * 65):
            with self.subTest(label=label):
                config = _config()
                config["training"]["sweeps"][0]["label"] = label
                with self.assertRaises(ValueError):
                    self._load(config=config)

    def test_epoch_limit_with_a_synthetic_sweep_is_rejected_before_launch(self):
        config = _config()
        config["training"]["max_epochs"] = 2
        with self.assertRaisesRegex(ValueError, "max_epochs is epoch-based and needs rocAL data"):
            self._load(config=config)

    def test_rejects_ga_sweep_without_enabled_baseline(self):
        config = _config()
        sweep = config["training"]["sweeps"][0]
        sweep.update(
            {
                "name": "cell-ga4",
                "label": "W1-GA4",
                "batch_size": 32,
                "gradient_accumulation_steps": 4,
            }
        )
        config["training"]["enabled_sweep_list"] = ["cell-ga4"]
        with self.assertRaisesRegex(ValueError, "requires exactly one enabled GA=1"):
            self._load(config=config)

    def test_ga_sweep_needs_no_baseline_outside_perf(self):
        config = _config()
        config["training"].update({"phase": "smoke", "run_mode": "smoke"})
        config["training"]["sweeps"][0]["gradient_accumulation_steps"] = 2
        training = self._load(config=config).training
        self.assertEqual(training.enabled_sweeps()[0].gradient_accumulation_steps, 2)

    def test_zero_init_residual_is_limited_to_resnets(self):
        config = _config()
        config["training"]["zero_init_residual"] = True
        self.assertTrue(self._load(config).training.zero_init_residual)
        config["training"]["sweeps"][0]["model"] = "vit_b_16"
        with self.assertRaisesRegex(ValueError, "zero_init_residual applies to torchvision ResNets"):
            self._load(config=config)

    def test_rejects_disabled_checkpoint_validation(self):
        config = _config()
        config["training"]["checkpoint_enabled"] = False
        with self.assertRaisesRegex(ValueError, "checkpoint_enabled"):
            self._load(config=config)

    def test_rejects_disabled_dmesg_scan(self):
        config = _config()
        config["training"]["verify_dmesg"] = False
        with self.assertRaisesRegex(ValueError, "verify_dmesg"):
            self._load(config=config)

    def _staged(self, source, destination):
        config = _config()
        config["container"]["runtime"]["args"] = {"volumes": [f"{source}:/datasets/imagenet-1k:ro"]}
        config["training"]["dataset_staging"] = {"enabled": True, "source": source, "destination": destination}
        return self._load(config=config)

    def test_staging_rejects_destinations_that_resolve_inside_the_source(self):
        for destination in (
            "/data/cache/../images/local",
            "/data/images/./local",
            "/data/images/local",
            "/data",
            "/data//images/local",
        ):
            with self.subTest(destination=destination), self.assertRaises(ValueError):
                self._staged("/data/images", destination)

    def test_staging_rejects_a_source_below_the_destination(self):
        with self.assertRaisesRegex(ValueError, "must not contain each other"):
            self._staged("/dev/shm/cvs/images", "/dev/shm/cvs")  # nosec B108 # path on the target host or a fixture string, not a local temp file

    def test_staging_requires_a_container_this_run_launches(self):
        for lifetime in ("persistent", "no_launch"):
            config = _config()
            config["container"]["lifetime"] = lifetime
            config["container"]["runtime"]["args"] = {"volumes": ["/data/images:/datasets/imagenet-1k:ro"]}
            config["training"]["dataset_staging"] = {
                "enabled": True,
                "source": "/data/images",
                "destination": "/data/images-local",
            }
            with self.subTest(lifetime=lifetime), self.assertRaisesRegex(ValueError, "lifetime='per_run'"):
                self._load(config=config)

    def test_a_reused_container_is_fine_when_nothing_is_staged(self):
        config = _config()
        config["container"]["lifetime"] = "persistent"
        self.assertEqual(self._load(config=config).container.lifetime, "persistent")

    def test_staging_accepts_a_sibling_destination(self):
        variant = self._staged("/data/images", "/data/images-local")
        self.assertEqual(variant.training.dataset_staging.destination, "/data/images-local")
        variant = self._staged("/data/images", "/dev/shm/cvs-images")  # nosec B108 # path on the target host or a fixture string, not a local temp file
        self.assertTrue(variant.training.dataset_staging.enabled)

    def test_loads_explicit_phase_and_iterator_modes(self):
        config = _config()
        config["training"].update(
            {
                "phase": "smoke",
                "run_mode": "smoke",
                "eval_enabled": True,
            }
        )
        config["training"]["sweeps"][0].update(
            {
                "data_mode": "rocal",
                "dataset_path": "/datasets/imagenet",
                "rocal_device": "cpu",
                "augmentation": "heavy",
            }
        )
        variant = self._load(config=config)
        self.assertEqual(variant.training.run_mode, "smoke")
        self.assertEqual(variant.training.enabled_sweeps()[0].rocal_device, "cpu")
        self.assertEqual(variant.training.enabled_sweeps()[0].augmentation, "heavy")

    def test_image_trainer_requires_a_container_path(self):
        config = _config()
        config["training"]["trainer"] = "image"
        with self.assertRaisesRegex(ValueError, "image_script"):
            self._load(config=config)
        config["training"]["image_script"] = "/opt/vision/benchmark.py"
        variant = self._load(config=config)
        self.assertEqual(variant.training.image_script, "/opt/vision/benchmark.py")

    def test_staged_trainer_rejects_an_image_script(self):
        config = _config()
        config["training"]["image_script"] = "/opt/vision/benchmark.py"
        with self.assertRaisesRegex(ValueError, "image_script"):
            self._load(config=config)

    def test_protects_long_profiles(self):
        config = _target_accuracy_config()
        with self.assertRaisesRegex(ValueError, "protected long run"):
            self._load(config=config)

    def test_target_accuracy_requires_early_stop(self):
        config = _target_accuracy_config(enabled=False)
        config["training"]["convergence"]["stop_when_reached"] = False
        with self.assertRaisesRegex(ValueError, "stop_when_reached"):
            self._load(config=config)

    def test_accepts_target_accuracy_with_safety_cap(self):
        config = _target_accuracy_config(enabled=False)
        config["enforce_thresholds"] = False
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            variant = self._load(config=config)
        self.assertEqual(variant.training.lr_schedule.milestones_epochs, [30, 60, 80])
        self.assertEqual(variant.training.warmup_steps, 0)
        self.assertTrue(variant.training.convergence.stop_when_reached)

    def test_target_accuracy_recipe_is_configurable(self):
        config = _target_accuracy_config(enabled=False)
        config["enforce_thresholds"] = False
        config["training"]["learning_rate"] = 0.4
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            variant = self._load(config=config)
        self.assertEqual(variant.training.learning_rate, 0.4)

    def test_accuracy_profile_rejects_uncounted_optimizer_warmup(self):
        config = _config()
        config["training"].update(
            {
                "run_mode": "train_5k",
                "phase": "accuracy",
                "steps": 5000,
                "eval_enabled": True,
                "warmup_steps": 5,
            }
        )
        with self.assertRaisesRegex(ValueError, "uncounted optimizer updates"):
            self._load(config=config)

    def _train_5k_config(self, milestone_steps):
        config = _config()
        config["enforce_thresholds"] = False
        config["training"].update(
            {
                "run_mode": "train_5k",
                "phase": "accuracy",
                "steps": 5000,
                "eval_enabled": True,
                "warmup_steps": 0,
                "milestone_steps": milestone_steps,
            }
        )
        return config

    def test_train_5k_rejects_an_incomplete_milestone_list_naming_the_missing_steps(self):
        with self.assertRaisesRegex(ValueError, r"missing \[100, 500, 1000\]"):
            self._load(config=self._train_5k_config([5000]))

    def test_train_5k_accepts_a_superset_of_the_required_milestones(self):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            variant = self._load(config=self._train_5k_config([100, 250, 500, 1000, 2500, 5000]))
        self.assertIn(250, variant.training.milestone_steps)

    def test_rejects_missing_gated_threshold_when_enforced(self):
        thresholds = _thresholds()
        next(iter(thresholds.values())).pop("training.images_per_sec")
        with self.assertRaisesRegex(ValueError, "missing gated-metric"):
            self._load(thresholds=thresholds)

    def test_rejects_unknown_metric_name(self):
        thresholds = _thresholds()
        thresholds["cell-w1"]["training.top1_acuracy_pct"] = {"kind": "min", "value": 99}
        with self.assertRaisesRegex(ValueError, r"cell-w1: unknown metric 'training.top1_acuracy_pct'"):
            self._load(thresholds=thresholds)

    def test_rejects_unknown_metric_name_even_when_record_only(self):
        config = _config()
        config["enforce_thresholds"] = False
        thresholds = _thresholds()
        thresholds["cell-w1"]["images_per_sec"] = {"kind": "min", "value": 1}
        with self.assertRaisesRegex(ValueError, "unknown metric 'images_per_sec'"):
            self._load(config=config, thresholds=thresholds)

    def test_rejects_malformed_specs_naming_cell_and_metric(self):
        metric = "training.images_per_sec"
        cases = {
            "misspelled value": ({"kind": "min", "vaule": 5}, "unknown field"),
            "missing value": ({"kind": "min"}, "needs"),
            "string value": ({"kind": "max", "value": "5"}, "must be a number"),
            "bool value": ({"kind": "max", "value": True}, "must be a number"),
            "unknown kind": ({"kind": "minimum", "value": 5}, "unknown kind"),
            "no kind": ({"value": 5}, "no kind"),
            "within without tolerance": ({"kind": "within", "value": 5}, "tolerance_pct"),
            "not an object": (5, "must be an object"),
        }
        for name, (spec, pattern) in cases.items():
            with self.subTest(case=name):
                thresholds = _thresholds()
                thresholds["cell-w1"][metric] = spec
                with self.assertRaisesRegex(ValueError, rf"cell-w1 {metric}: .*{pattern}"):
                    self._load(thresholds=thresholds)

    def test_warns_for_missing_threshold_when_record_only(self):
        config = _config()
        config["enforce_thresholds"] = False
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            self._load(config=config, thresholds={"unused": {}})
        self.assertTrue(any("record-only" in str(item.message) for item in caught))

    def test_rejects_unfilled_placeholder(self):
        config = _config()
        config["container"]["image"] = "<changeme>"
        with self.assertRaisesRegex(ValueError, "container.image"):
            self._load(config=config)

    def test_shipped_samples_load_once_placeholders_are_filled(self):
        samples = Path(__file__).resolve().parents[4] / "input" / "config_file" / "training" / "pytorch_vision"
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        for path in samples.glob("*_threshold.json"):
            (root / path.name).write_text(path.read_text())
        configs = sorted(samples.glob("*_config.json"))
        self.assertTrue(configs)
        for path in configs:
            raw = path.read_text()
            filled = root / path.name
            filled.write_text(re.sub(r"<changeme[^\"]*>", "/filled", raw))
            nodes = 2 if '"distributed": true' in raw else 1
            cluster = {"username": "tester", "node_dict": {f"10.0.0.{i}": {} for i in range(nodes)}}
            with self.subTest(config=path.name):
                with warnings.catch_warnings():
                    warnings.simplefilter("error")
                    load_vision_variant(filled, cluster)

    def test_the_shipped_smoke_container_receives_only_the_dataset_and_the_log_directory(self):
        from unittest import mock

        from cvs.core.orchestrators.container import ContainerOrchestrator
        from cvs.core.orchestrators.factory import OrchestratorConfig

        sample = (
            Path(__file__).resolve().parents[4]
            / "input"
            / "config_file"
            / "training"
            / "pytorch_vision"
            / "mi325x_pytorch_vision_resnet50_single_smoke_config.json"
        )
        container = json.loads(re.sub(r"<changeme[^\"]*>", "/imagenet", sample.read_text()))["container"]
        config = OrchestratorConfig(
            orchestrator="container",
            node_dict={"10.0.0.1": {}},
            username="tester",
            priv_key_file="/dev/null",
            password=None,
            head_node_dict={"mgmt_ip": "10.0.0.1"},
            container=container,
        )
        with (
            mock.patch("cvs.core.orchestrators.baremetal.MultiProcessParallelHandle"),
            mock.patch("cvs.core.orchestrators.container.RuntimeFactory"),
        ):
            volumes = ContainerOrchestrator(mock.MagicMock(), config).get_volumes()
        self.assertEqual(len(volumes), 2)
        self.assertEqual([v for v in volumes if v.endswith(":ro")], ["/imagenet:/datasets/imagenet-1k:ro"])
        self.assertFalse([v for v in volumes if ".ssh" in v or "host_ssh" in v])
        self.assertFalse(container["runtime"]["args"]["privileged"])

    def test_rejects_the_removed_checkpoint_loss_tolerance_setting(self):
        config = _config()
        config["training"]["checkpoint_loss_tolerance"] = 1e-5
        with self.assertRaisesRegex(ValueError, "checkpoint_loss_tolerance"):
            self._load(config=config)

    def test_rejects_unknown_enum_value(self):
        config = _config()
        config["training"]["harness"] = "magic"
        with self.assertRaisesRegex(ValueError, "harness"):
            self._load(config=config)

    def test_rejects_named_changeme_placeholder(self):
        config = _config()
        config["paths"]["models_dir"] = "<changeme-imagenet-host-path>"
        with self.assertRaisesRegex(ValueError, r"paths\.models_dir"):
            self._load(config=config)

    def test_shipped_samples_name_every_unfilled_field(self):
        samples = Path(__file__).resolve().parents[4] / "input" / "config_file" / "training" / "pytorch_vision"
        configs = sorted(samples.glob("*_config.json"))
        self.assertTrue(configs)
        cluster = {"username": "tester", "node_dict": {"10.0.0.1": {}, "10.0.0.2": {}}}
        for path in configs:
            raw = path.read_text()
            if "<changeme" not in raw:
                continue
            with self.subTest(config=path.name):
                with self.assertRaises(ValueError) as caught:
                    load_vision_variant(path, cluster)
                message = str(caught.exception)
                self.assertIn("<changeme", message)
                self.assertIn("paths.models_dir", message)
                if '"distributed": true' in raw:
                    for field in ("NCCL_IB_HCA", "NCCL_IB_GID_INDEX", "NCCL_SOCKET_IFNAME"):
                        self.assertIn(field, message)

    def _task_config(self, task="detection"):
        config = _config()
        config["training"].update({"harness": "task", "task": task})
        config["training"]["sweeps"][0].update(
            {
                "model_id": "facebook/detr-resnet-50",
                "backend": "transformers",
                "data_mode": "dataset",
                "dataset_path": "/datasets/coco",
            }
        )
        return config

    def test_only_real_data_smoke_requires_evaluation(self):
        config = _config()
        config["training"].update({"run_mode": "smoke", "phase": "smoke", "eval_enabled": False})
        self.assertFalse(self._load(config=config).training.eval_enabled)
        config["training"]["sweeps"][0].update(
            {"data_mode": "rocal", "dataset_path": "/datasets/imagenet-1k", "rocal_device": "gpu"}
        )
        with self.assertRaisesRegex(ValueError, "smoke requires training.eval_enabled=true"):
            self._load(config=config)

    def test_scale_parity_needs_metric_and_value_together(self):
        config = _config()
        config["training"]["scaling_baseline"] = {"images_per_sec_total": 1000.0, "accuracy_value": 80.0}
        with self.assertRaisesRegex(ValueError, "must be set together"):
            self._load(config=config)
        config["training"]["scaling_baseline"]["accuracy_metric"] = "images_per_sec"
        with self.assertRaisesRegex(ValueError, "accuracy_metric must be one of"):
            self._load(config=config)
        config["training"]["scaling_baseline"]["accuracy_metric"] = "top1_accuracy_pct"
        self.assertEqual(self._load(config=config).training.scaling_baseline.accuracy_value, 80.0)

    def test_sweep_baseline_overrides_the_workload_baseline(self):
        config = _config()
        config["training"]["scaling_baseline"] = {"images_per_sec_total": 1000.0, "num_nodes": 1}
        config["training"]["sweeps"][0]["scaling_baseline"] = {"images_per_sec_total": 2500.0, "num_nodes": 1}
        variant = self._load(config=config)
        own = config["training"]["sweeps"][0]["name"]
        self.assertEqual(variant.scaling_baseline_for(own).images_per_sec_total, 2500.0)
        self.assertEqual(
            variant.scaling_baseline_for(config["training"]["sweeps"][0]["label"]).images_per_sec_total, 2500.0
        )

    def test_sweep_without_baseline_falls_back_to_the_workload_baseline(self):
        config = _config()
        config["training"]["scaling_baseline"] = {"images_per_sec_total": 1000.0, "num_nodes": 1}
        variant = self._load(config=config)
        self.assertEqual(
            variant.scaling_baseline_for(config["training"]["sweeps"][0]["name"]).images_per_sec_total, 1000.0
        )

    def test_sweep_baseline_of_zero_disables_efficiency_even_with_a_workload_baseline(self):
        config = _config()
        config["training"]["scaling_baseline"] = {"images_per_sec_total": 1000.0, "num_nodes": 1}
        config["training"]["sweeps"][0]["scaling_baseline"] = {"images_per_sec_total": 0.0, "num_nodes": 1}
        variant = self._load(config=config)
        self.assertEqual(
            variant.scaling_baseline_for(config["training"]["sweeps"][0]["name"]).images_per_sec_total, 0.0
        )

    def test_rejects_unknown_top_level_field(self):
        config = _config()
        config["gpu_arhc"] = "typo"
        with self.assertRaisesRegex(ValueError, "gpu_arhc"):
            self._load(config=config)


class TestSweepSelector(unittest.TestCase):
    def test_rejects_duplicates(self):
        with self.assertRaisesRegex(ValueError, "duplicate"):
            validate_sweep_selector(["w1", "w1"], ["w1"])

    def test_accepts_selected_subset(self):
        validate_sweep_selector(["w1", "w2"], ["w1"])


class TestNodeThresholds(unittest.TestCase):
    SPEC = {"kind": "min", "by_nodes": {"2": {"value": 4000}, "4": {"value": 3500}}}

    def _resolve(self, spec, num_nodes):
        cell = resolve_node_thresholds({"cell": {"training.images_per_sec_per_gpu": spec}}, num_nodes)["cell"]
        return cell["training.images_per_sec_per_gpu"]

    def test_picks_the_entry_for_the_node_count(self):
        self.assertEqual(self._resolve(self.SPEC, 2), {"kind": "min", "value": 4000})
        self.assertEqual(self._resolve(self.SPEC, 4), {"kind": "min", "value": 3500})

    def test_uncalibrated_node_count_is_record_only(self):
        self.assertEqual(self._resolve(self.SPEC, 5), {"kind": "info"})

    def test_uncalibrated_node_count_keeps_a_top_level_value(self):
        self.assertEqual(self._resolve({**self.SPEC, "value": 3000}, 5), {"kind": "min", "value": 3000})

    def test_plain_specs_pass_through(self):
        self.assertEqual(self._resolve({"kind": "max", "value": 1}, 4), {"kind": "max", "value": 1})

    def test_rejects_malformed_by_nodes(self):
        with self.assertRaisesRegex(ValueError, "by_nodes"):
            self._resolve({"kind": "min", "by_nodes": {"two": {"value": 1}}}, 2)
        with self.assertRaisesRegex(ValueError, "by_nodes"):
            self._resolve({"kind": "min", "by_nodes": {"2": 4000}}, 2)

    def test_rejects_a_negative_tolerance_in_a_node_override(self):
        with self.assertRaisesRegex(ValueError, "tolerance_pct must not be negative"):
            self._resolve({"kind": "within", "by_nodes": {"2": {"value": 100, "tolerance_pct": -1}}}, 2)

    def test_rejects_node_counts_that_lookup_would_never_match(self):
        for key in ("02", "0", "-2", "2.0", " 2", "\u0662"):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "canonical node counts"):
                self._resolve({"kind": "min", "by_nodes": {key: {"value": 300}}}, 2)

    def test_a_configured_node_count_always_keeps_its_gate(self):
        resolved = self._resolve({"kind": "min", "by_nodes": {"2": {"value": 300}}}, 2)
        self.assertEqual(resolved["kind"], "min")
        self.assertEqual(resolved["value"], 300)

    def test_listed_topology_with_a_typo_is_an_error_not_record_only(self):
        spec = {"kind": "min", "by_nodes": {"2": {"vaule": 4000}}}
        with self.assertRaisesRegex(ValueError, r"by_nodes\[2\].*unknown field"):
            self._resolve(spec, 2)

    def test_listed_topology_without_a_value_fails_validation(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        thresholds = _thresholds()
        thresholds["cell-w1"]["training.images_per_sec"] = {"kind": "min", "by_nodes": {"2": {}}}
        (root / "w1_config.json").write_text(json.dumps(_config()))
        (root / "w1_threshold.json").write_text(json.dumps(thresholds))
        cluster = {"username": "tester", "node_dict": {"10.0.0.1": {}, "10.0.0.2": {}}}
        with self.assertRaisesRegex(ValueError, "cell-w1 training.images_per_sec: .*needs"):
            load_vision_variant(root / "w1_config.json", cluster)
        # The same file on an uncalibrated topology is the documented record-only fallback.
        cluster["node_dict"]["10.0.0.3"] = {}
        variant = load_vision_variant(root / "w1_config.json", cluster)
        self.assertEqual(variant.thresholds["cell-w1"]["training.images_per_sec"], {"kind": "info"})

    def test_typo_in_an_unselected_topology_is_still_rejected(self):
        spec = {"kind": "min", "by_nodes": {"2": {"value": 1}, "4": {"vaule": 1}}}
        with self.assertRaisesRegex(ValueError, r"by_nodes\[4\]"):
            self._resolve(spec, 2)

    def test_a_misspelled_top_level_field_is_rejected_on_every_topology(self):
        spec = {"kind": "min", "vaule": 300, "by_nodes": {"2": {"value": 400}}}
        for nodes in (1, 2, 5):
            with self.subTest(nodes=nodes), self.assertRaisesRegex(ValueError, "unknown field"):
                self._resolve(spec, nodes)

    def test_a_bad_top_level_type_is_rejected_before_the_record_only_fallback(self):
        for spec in (
            {"kind": "minimum", "by_nodes": {"2": {"value": 400}}},
            {"kind": "min", "value": "fast", "by_nodes": {"2": {"value": 400}}},
        ):
            with self.subTest(spec=spec), self.assertRaises(ValueError):
                self._resolve(spec, 1)

    def test_a_valid_uncalibrated_topology_stays_record_only(self):
        # No top-level value is required: it may legitimately come from by_nodes.
        self.assertEqual(self._resolve({"kind": "min", "by_nodes": {"2": {"value": 400}}}, 1), {"kind": "info"})

    def test_loader_resolves_for_the_cluster_size(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        thresholds = _thresholds()
        thresholds["cell-w1"]["training.images_per_sec_per_gpu"] = self.SPEC
        (root / "w1_config.json").write_text(json.dumps(_config()))
        (root / "w1_threshold.json").write_text(json.dumps(thresholds))
        cluster = {"username": "tester", "node_dict": {"10.0.0.1": {}, "10.0.0.2": {}}}
        variant = load_vision_variant(root / "w1_config.json", cluster)
        spec = variant.thresholds["cell-w1"]["training.images_per_sec_per_gpu"]
        self.assertEqual(spec, {"kind": "min", "value": 4000})


if __name__ == "__main__":
    unittest.main()
