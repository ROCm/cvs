import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from cvs.lib.training.pytorch_training import prepare_data

try:
    import pyarrow
    import pyarrow.parquet as pq
except ModuleNotFoundError:
    pyarrow = None


class FakeTokenizer:
    eos_token_id = 0

    def __init__(self):
        self.calls = 0

    def __call__(self, batch, add_special_tokens=False):
        self.calls += 1
        return {"input_ids": [[len(word) for word in text.split()] for text in batch]}

    def __len__(self):
        return 100


class TestTokenizerFiles(unittest.TestCase):
    def test_the_digest_follows_the_tokenizer_files_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "tokenizer.json").write_text("a")
            (root / "config.json").write_text("x")
            first = prepare_data.tokenizer_digest(root)
            (root / "config.json").write_text("y")
            self.assertEqual(prepare_data.tokenizer_digest(root), first)
            (root / "tokenizer.json").write_text("b")
            self.assertNotEqual(prepare_data.tokenizer_digest(root), first)

    def test_sharded_split_files_are_preferred_and_a_missing_split_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ("train-00001.parquet", "train-00000.parquet", "train.parquet", "test.parquet"):
                (root / name).touch()
            self.assertEqual(
                [p.name for p in prepare_data.split_files(root, "train")],
                ["train-00000.parquet", "train-00001.parquet"],
            )
            self.assertEqual([p.name for p in prepare_data.split_files(root, "test")], ["test.parquet"])
            with self.assertRaisesRegex(FileNotFoundError, "no validation parquet"):
                prepare_data.split_files(root, "validation")


class TestTokenizeSplit(unittest.TestCase):
    def test_tokens_are_written_as_uint32_with_eos_and_no_temporary_file_is_left(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "train.bin"
            with patch.object(prepare_data, "documents", return_value=iter(["aa b", "ccc"])):
                count = prepare_data.tokenize_split([], FakeTokenizer(), "text", True, out)
            self.assertEqual(count, 5)
            self.assertEqual(np.fromfile(out, dtype=np.uint32).tolist(), [2, 1, 0, 3, 0])
            self.assertEqual([p.name for p in Path(tmp).iterdir()], ["train.bin"])

    def test_eos_requested_without_an_eos_token_is_rejected(self):
        tokenizer = FakeTokenizer()
        tokenizer.eos_token_id = None
        with self.assertRaisesRegex(ValueError, "no EOS token"):
            prepare_data.tokenize_split([], tokenizer, "text", True, Path("unused.bin"))


class TestMain(unittest.TestCase):
    def _run(self, root, tokenizer):
        argv = ["prepare_data.py", "--source", str(root / "src"), "--tokenizer", str(root / "tok")]
        argv += ["--cache-dir", str(root / "cache"), "--splits", "train", "--append-eos"]
        transformers = SimpleNamespace(AutoTokenizer=SimpleNamespace(from_pretrained=lambda *a, **k: tokenizer))
        out = io.StringIO()
        with (
            patch.object(sys, "argv", argv),
            patch.dict(sys.modules, {"transformers": transformers}),
            patch.object(prepare_data, "documents", side_effect=lambda *a: iter(["one two"])),
            redirect_stdout(out),
        ):
            prepare_data.main()
        return json.loads(out.getvalue().split(prepare_data.DATA_OK, 1)[1])

    def test_a_finished_split_is_reused_until_its_source_changes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "src").mkdir()
            (root / "tok").mkdir()
            (root / "tok" / "tokenizer.json").write_text("{}")
            (root / "src" / "train.parquet").write_text("v1")
            tokenizer = FakeTokenizer()
            first = self._run(root, tokenizer)
            self.assertFalse(first["splits"]["train"]["reused"])
            self.assertEqual(first["splits"]["train"]["tokens"], 3)
            self.assertTrue(self._run(root, tokenizer)["splits"]["train"]["reused"])
            self.assertEqual(tokenizer.calls, 1)
            (root / "src" / "train.parquet").write_text("v2 longer")
            self.assertFalse(self._run(root, tokenizer)["splits"]["train"]["reused"])


@unittest.skipIf(pyarrow is None, "pyarrow is only installed in the benchmark container")
class TestDocuments(unittest.TestCase):
    def test_wikitext_lines_are_grouped_into_articles(self):
        lines = [" = A = \n", " text one \n", "", " = B = \n", " text two \n"]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "train.parquet"
            pq.write_table(pyarrow.table({"text": lines}), path)
            docs = list(prepare_data.documents([path], "text"))
        self.assertEqual(docs, [" = A = \n text one \n", " = B = \n text two \n"])

    def test_plain_rows_are_one_document_each(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "train.parquet"
            pq.write_table(pyarrow.table({"text": ["first", "", None, "second"]}), path)
            self.assertEqual(list(prepare_data.documents([path], "text")), ["first", "second"])


if __name__ == "__main__":
    unittest.main()
