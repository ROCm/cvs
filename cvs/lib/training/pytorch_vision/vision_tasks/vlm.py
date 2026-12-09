"""Multimodal SFT: Qwen2.5-VL on ChartQA."""

from __future__ import annotations

import contextlib
import io
from pathlib import Path

import torch
import torch.distributed as dist

from . import base

_CHARTQA_PROMPT = "Answer the question with a single word or number."


def _chartqa_rows(path, split, limit=None):
    import glob

    import pyarrow.parquet as pq

    files = sorted(glob.glob(str(Path(path) / "**" / f"{split}-*.parquet"), recursive=True))
    if not files:
        raise FileNotFoundError(f"no ChartQA {split} parquet under {path}")
    rows = []
    for file in files:
        rows.extend(pq.read_table(file, columns=["image", "query", "label"]).to_pylist())
        if limit is not None and len(rows) >= limit:
            break
    return base.take_first(rows, limit, f"ChartQA {split}")


def _eval_share(count, rank, world_size, batch_size):
    """This rank's contiguous share of ``count`` samples, and the generate rounds every rank runs.

    Shares differ by at most one sample, so no sample is dropped when ``count`` is not a
    multiple of ``world_size``. Every rank runs the rounds the largest share needs.
    """
    share = range(rank * count // world_size, (rank + 1) * count // world_size)
    largest = -(-count // world_size)
    return share, -(-largest // batch_size)


def _relaxed_match(prediction, targets, tolerance=0.05):
    """ChartQA relaxed accuracy: 5% numeric tolerance, otherwise exact match."""

    def _number(text):
        text = text.strip().rstrip("%").replace(",", "")
        try:
            return float(text)
        except ValueError:
            return None

    prediction = prediction.strip().strip(".").lower()
    for target in targets:
        target = str(target).strip().lower()
        p, t = _number(prediction), _number(target)
        if p is not None and t is not None:
            if t == 0 and p == 0 or t != 0 and abs(p - t) / abs(t) <= tolerance:
                return True
        elif prediction == target:
            return True
    return False


def _empty_model(model_cls, model_id):
    """The model on the meta device: shapes and no weights, so a non-zero rank holds no host copy.

    ``config._attn_implementation`` and ``_from_config`` are private transformers API; they are the
    ones in transformers 4.57, the version this suite is tested on.
    """
    from accelerate import init_empty_weights
    from transformers import AutoConfig

    config = AutoConfig.from_pretrained(model_id)  # nosec B615 # offline snapshot staged by cvs (HF_HUB_OFFLINE), no hub download
    config._attn_implementation = "sdpa"
    with init_empty_weights(include_buffers=False):
        return model_cls._from_config(config, torch_dtype=torch.bfloat16)


class _ChartQA(torch.utils.data.Dataset):
    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        from PIL import Image

        row = self.rows[index]
        image = Image.open(io.BytesIO(row["image"]["bytes"])).convert("RGB")
        return {"image": image, "query": row["query"], "answers": list(row["label"])}


class VLMTask(base._Task, task="vlm_sft"):
    # Every ChartQA sample carries exactly one image, so samples/s is also images/s.
    unit = "samples"
    measures_loader = False

    def build(self):
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
        from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import (
            Qwen2_5_VLDecoderLayer,
            Qwen2_5_VLVisionBlock,
        )

        self.processor = AutoProcessor.from_pretrained(  # nosec B615 # offline snapshot staged by cvs (HF_HUB_OFFLINE), no hub download
            self.args.model_id,
            min_pixels=self.opts["min_pixels"],
            max_pixels=self.opts["max_pixels"],
        )
        self.processor.tokenizer.padding_side = "left"
        self.max_new_tokens = self.opts["max_new_tokens"]
        # Every rank holds the whole train split, image bytes included, in host memory.
        self.train_set = _ChartQA(_chartqa_rows(self.args.dataset_path, "train"))
        self.eval_set = _ChartQA(_chartqa_rows(self.args.dataset_path, "test", self.eval_limit))
        self.val_set = _ChartQA(_chartqa_rows(self.args.dataset_path, "val", self.opts["eval_loss_samples"]))
        # Only global rank 0 reads the weights; every other rank builds on the
        # meta device and receives its shard from FSDP's rank-0 broadcast. A
        # 72B checkpoint loaded on all eight ranks of a node would need over a
        # terabyte of host memory per node.
        if self.rank == 0:
            model = Qwen2_5_VLForConditionalGeneration.from_pretrained(  # nosec B615 # offline snapshot staged by cvs (HF_HUB_OFFLINE), no hub download
                self.args.model_id, torch_dtype=torch.bfloat16, attn_implementation="sdpa"
            )
        else:
            model = _empty_model(Qwen2_5_VLForConditionalGeneration, self.args.model_id)
        model.config.use_cache = False
        self.parameter_count = sum(p.numel() for p in model.parameters())
        return self._wrap(
            model,
            layer_classes=(Qwen2_5_VLDecoderLayer, Qwen2_5_VLVisionBlock),
            sync_from_rank0=True,
        )

    def _messages(self, item, answer=None):
        user = {
            "role": "user",
            "content": [{"type": "image"}, {"type": "text", "text": f"{item['query']}\n{_CHARTQA_PROMPT}"}],
        }
        if answer is None:
            return [user]
        return [user, {"role": "assistant", "content": [{"type": "text", "text": answer}]}]

    def collate(self, items):
        prompts = [
            self.processor.apply_chat_template(self._messages(item), add_generation_prompt=True) for item in items
        ]
        full = [self.processor.apply_chat_template(self._messages(item, item["answers"][0])) for item in items]
        images = [item["image"] for item in items]
        self.processor.tokenizer.padding_side = "right"
        encoded = self.processor(text=full, images=images, return_tensors="pt", padding=True)
        prompt_lengths = [len(ids) for ids in self.processor(text=prompts, images=images, padding=False)["input_ids"]]
        self.processor.tokenizer.padding_side = "left"
        labels = encoded["input_ids"].clone()
        labels[encoded["attention_mask"] == 0] = -100
        for row, length in enumerate(prompt_lengths):
            labels[row, :length] = -100
        encoded["labels"] = labels
        return dict(encoded)

    def samples(self, batch):
        return batch["input_ids"].shape[0]

    def tokens(self, batch):
        return int(batch["attention_mask"].sum())

    def flops(self, samples, tokens):
        # 6 * parameters * tokens, the dense-transformer training estimate.
        return 6.0 * self.parameter_count * tokens

    def loss(self, model, batch):
        inputs = {k: v.to(self.device, non_blocking=True) for k, v in batch.items()}
        return model(**inputs).loss

    def evaluate(self, model):
        from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

        loss_loader = base.make_loader(
            self.bench,
            self.val_set,
            1,
            self.rank,
            self.world_size,
            self.collate,
            False,
            workers=self.opts["loader_workers"],
        )
        totals = torch.zeros(4, dtype=torch.float64, device=self.device)
        model.eval()
        with torch.no_grad():
            for batch in loss_loader:
                with self.bench._autocast(self.args.precision):
                    totals[0] += float(self.loss(model, batch))
                totals[1] += 1
            # Every rank must issue the same number of forward passes under FSDP, so each
            # rank runs as many generate() rounds as the largest share needs, with
            # synced_gpus so a rank that finishes early keeps serving all-gathers. A rank
            # whose share is exhausted generates for a sample it does not score.
            share, rounds = _eval_share(len(self.eval_set), self.rank, self.world_size, self.opts["eval_batch_size"])
            batch_size = self.opts["eval_batch_size"]
            context = (
                FSDP.summon_full_params(model, recurse=False, writeback=False)
                if base.is_fsdp(model)
                else contextlib.nullcontext()
            )
            raw = model.module if hasattr(model, "module") else model
            with context:
                for round_index in range(rounds):
                    start = round_index * batch_size
                    scored = share[start : start + batch_size]
                    items = [self.eval_set[i] for i in (scored or [0])]
                    prompts = [
                        self.processor.apply_chat_template(self._messages(item), add_generation_prompt=True)
                        for item in items
                    ]
                    encoded = self.processor(
                        text=prompts, images=[item["image"] for item in items], return_tensors="pt", padding=True
                    ).to(self.device)
                    with self.bench._autocast(self.args.precision):
                        generated = raw.generate(
                            **encoded,
                            max_new_tokens=self.max_new_tokens,
                            do_sample=False,
                            synced_gpus=True,
                            use_cache=True,
                        )
                    answers = self.processor.batch_decode(
                        generated[:, encoded["input_ids"].shape[1] :], skip_special_tokens=True
                    )
                    for item, answer in zip(items[: len(scored)], answers):
                        totals[2] += float(_relaxed_match(answer, item["answers"]))
                        totals[3] += 1
                    if self.rank == 0 and round_index == 0:
                        print(
                            f"PYTORCH_VISION_VLM_SAMPLE q={items[0]['query']!r} a={answers[0]!r} "
                            f"ref={items[0]['answers']}",
                            flush=True,
                        )
        model.train()
        dist.all_reduce(totals)
        return {
            "vlm_benchmark_score_pct": float(totals[2] / totals[3] * 100.0),
            "eval_loss": float(totals[0] / totals[1]),
            "eval_sample_count": float(totals[3]),
            "eval_completed": 1.0,
        }
