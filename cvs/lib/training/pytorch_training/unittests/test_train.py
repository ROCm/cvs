import importlib
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

try:
    import torch
except ModuleNotFoundError:
    torch = None

PACKAGE = Path(__file__).resolve().parents[1]
RUNTIME = PACKAGE.parent / "pytorch_common" / "training_runtime.py"
STAGED = ("train", "trainer", "training_runtime")

REQUIRED = [
    "--workload=W2",
    "--model=llama-3.1-8b",
    "--model-path=/models/llama",
    "--seq-len=8192",
    "--micro-batch-size=4",
    "--gradient-accumulation-steps=4",
    "--steps=20",
    "--run-mode=perf",
    "--phase=performance",
    "--gpus-per-node=8",
    "--peak-tflops-per-gpu=1307.4",
    "--checkpoint-dir=/checkpoints",
    "--output=/results/out.json",
]


def _is_staged(name):
    return any(name == staged or name.startswith(f"{staged}.") for staged in STAGED)


@unittest.skipIf(torch is None, "PyTorch is only installed in the benchmark container")
class TestStagedLayout(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        stage = Path(tmp.name)
        shutil.copy(PACKAGE / "train.py", stage / "train.py")
        shutil.copy(RUNTIME, stage / "training_runtime.py")
        shutil.copytree(
            PACKAGE / "trainer", stage / "trainer", ignore=shutil.ignore_patterns("__pycache__", "unittests")
        )
        saved = {name: module for name, module in sys.modules.items() if _is_staged(name)}
        for name in saved:
            del sys.modules[name]
        sys.path.insert(0, str(stage))

        def restore():
            sys.path.remove(str(stage))
            for name in [n for n in sys.modules if _is_staged(n)]:
                del sys.modules[name]
            sys.modules.update(saved)

        self.addCleanup(restore)

    def test_train_imports_the_trainer_package_and_the_shared_runtime_beside_it(self):
        train = importlib.import_module("train")
        self.assertIs(train.runtime, importlib.import_module("training_runtime"))
        self.assertEqual(train.TRAINING.startup_ok, "PYTORCH_TRAINING_STARTUP_OK")
        self.assertEqual(train.TRAINING.ready_key, "pytorch_training_ready")

    def test_the_required_launch_arguments_parse_with_the_documented_defaults(self):
        train = importlib.import_module("train")
        with patch.object(sys, "argv", ["train.py", *REQUIRED]):
            args = train._parse_args()
        self.assertEqual(args.workload, "W2")
        self.assertEqual(args.fsdp_strategy, "full_shard")
        self.assertFalse(args.codecarbon_required)
        self.assertEqual(args.resume_steps, 2)

    def test_a_launch_without_its_output_path_is_refused(self):
        train = importlib.import_module("train")
        argv = [arg for arg in REQUIRED if not arg.startswith("--output")]
        with patch.object(sys, "argv", ["train.py", *argv]), patch("sys.stderr"):
            with self.assertRaises(SystemExit):
                train._parse_args()


if __name__ == "__main__":
    unittest.main()
