"""Object detection: DETR on COCO."""

from __future__ import annotations

import contextlib
import io
import random
from pathlib import Path

import torch
import torch.distributed as dist

from . import base


class _CocoDetection(torch.utils.data.Dataset):
    def __init__(self, root, split, processor, limit=None, train=False):
        from pycocotools.coco import COCO

        with contextlib.redirect_stdout(io.StringIO()):
            self.coco = COCO(str(Path(root) / "annotations" / f"instances_{split}.json"))
        ids = sorted(self.coco.getImgIds())
        if train:
            ids = [i for i in ids if self.coco.getAnnIds(imgIds=i, iscrowd=False)]
        self.ids = base.take_first(ids, limit, f"COCO {split}")
        self.root = Path(root) / split
        self.processor = processor
        self.train = train

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, index):
        from PIL import Image

        image_id = self.ids[index]
        info = self.coco.loadImgs(image_id)[0]
        image = Image.open(self.root / info["file_name"]).convert("RGB")
        anns = [a for a in self.coco.loadAnns(self.coco.getAnnIds(imgIds=image_id)) if not a.get("iscrowd", 0)]
        if self.train and random.random() < 0.5:  # nosec B311 # sampling and shuffling, not security
            image = image.transpose(Image.FLIP_LEFT_RIGHT)
            width = info["width"]
            anns = [dict(a, bbox=[width - a["bbox"][0] - a["bbox"][2], *a["bbox"][1:]]) for a in anns]
        encoded = self.processor(
            images=image,
            annotations={"image_id": image_id, "annotations": anns},
            return_tensors="pt",
        )
        return {
            "pixel_values": encoded["pixel_values"][0],
            "labels": encoded["labels"][0],
            "image_id": image_id,
            "orig_size": (info["height"], info["width"]),
        }


def _coco_map(coco, detections, image_ids):
    """COCO box AP at IoU 0.50:0.95 and at 0.50, in percent."""
    from pycocotools.cocoeval import COCOeval

    with contextlib.redirect_stdout(io.StringIO()):
        evaluator = COCOeval(coco, coco.loadRes(detections), "bbox")
        evaluator.params.imgIds = list(image_ids)
        evaluator.evaluate()
        evaluator.accumulate()
        evaluator.summarize()
    return evaluator.stats[0] * 100.0, evaluator.stats[1] * 100.0


class DetectionTask(base._Task, task="detection"):
    def build(self):
        from transformers import DetrForObjectDetection, DetrImageProcessor

        self.processor = DetrImageProcessor.from_pretrained(self.args.model_id)  # nosec B615 # offline snapshot staged by cvs (HF_HUB_OFFLINE), no hub download
        root = self.args.dataset_path
        self.train_set = _CocoDetection(root, "train2017", self.processor, train=True)
        self.eval_set = _CocoDetection(root, "val2017", self.processor, limit=self.eval_limit)
        # The DETR checkpoint already carries its backbone weights; without
        # use_pretrained_backbone=False timm tries to fetch ImageNet weights.
        model = DetrForObjectDetection.from_pretrained(self.args.model_id, use_pretrained_backbone=False)  # nosec B615 # offline snapshot staged by cvs (HF_HUB_OFFLINE), no hub download
        return self._wrap(model)

    def collate(self, items):
        pixel = [item["pixel_values"] for item in items]
        # Rounding the padded canvas up to a bucket bounds the number of
        # distinct conv shapes, so MIOpen tunes a few dozen instead of one
        # per batch.
        bucket = self.opts["pad_multiple"]
        height = -(-max(p.shape[1] for p in pixel) // bucket) * bucket
        width = -(-max(p.shape[2] for p in pixel) // bucket) * bucket
        values = torch.zeros(len(pixel), 3, height, width)
        mask = torch.zeros(len(pixel), height, width, dtype=torch.long)
        for index, p in enumerate(pixel):
            values[index, :, : p.shape[1], : p.shape[2]] = p
            mask[index, : p.shape[1], : p.shape[2]] = 1
        return {
            "pixel_values": values,
            "pixel_mask": mask,
            "labels": [item["labels"] for item in items],
            "image_ids": [item["image_id"] for item in items],
            "orig_sizes": [item["orig_size"] for item in items],
        }

    def samples(self, batch):
        return batch["pixel_values"].shape[0]

    def loss(self, model, batch):
        labels = [{k: v.to(self.device, non_blocking=True) for k, v in t.items()} for t in batch["labels"]]
        outputs = model(
            pixel_values=batch["pixel_values"].to(self.device, non_blocking=True),
            pixel_mask=batch["pixel_mask"].to(self.device, non_blocking=True),
            labels=labels,
        )
        return outputs.loss

    def _detections(self, model):
        """This rank's detections over its shard, and the loss summed over it."""
        loader = torch.utils.data.DataLoader(
            base.shard(self.eval_set, self.rank, self.world_size),
            batch_size=self.opts["eval_batch_size"],
            num_workers=self.opts["loader_workers"],
            collate_fn=self.collate,
        )
        raw = model.module if hasattr(model, "module") else model
        results, loss_sum, count = [], 0.0, 0
        model.eval()
        with torch.no_grad():
            for batch in loader:
                with self.bench._autocast(self.args.precision):
                    labels = [{k: v.to(self.device) for k, v in t.items()} for t in batch["labels"]]
                    outputs = raw(
                        pixel_values=batch["pixel_values"].to(self.device),
                        pixel_mask=batch["pixel_mask"].to(self.device),
                        labels=labels,
                    )
                loss_sum += float(outputs.loss) * len(labels)
                count += len(labels)
                outputs.logits = outputs.logits.float()
                outputs.pred_boxes = outputs.pred_boxes.float()
                processed = self.processor.post_process_object_detection(
                    outputs, threshold=0.0, target_sizes=torch.tensor(batch["orig_sizes"], device=self.device)
                )
                for image_id, item in zip(batch["image_ids"], processed):
                    for score, label, box in zip(item["scores"], item["labels"], item["boxes"]):
                        x0, y0, x1, y1 = box.tolist()
                        results.append(
                            {
                                "image_id": int(image_id),
                                "category_id": int(label),
                                "bbox": [x0, y0, x1 - x0, y1 - y0],
                                "score": float(score),
                            }
                        )
        model.train()
        return results, loss_sum, count

    def evaluate(self, model):
        results, loss_sum, count = self._detections(model)
        everything = [r for part in base.gather_objects(results, self.world_size) for r in part]
        totals = torch.tensor([loss_sum, count], dtype=torch.float64, device=self.device)
        dist.all_reduce(totals)
        if not everything:
            raise RuntimeError(f"DETR produced no detections on {int(totals[1])} eval images")
        map_50_95, map_50 = base.on_rank0(
            self.bench,
            self.args,
            self.rank,
            "COCO evaluation",
            lambda: _coco_map(self.eval_set.coco, everything, self.eval_set.ids),
        )
        return {
            "map_50_95_pct": map_50_95,
            "map_50_pct": map_50,
            "eval_loss": float(totals[0] / totals[1]),
            "eval_sample_count": float(totals[1]),
            "eval_completed": 1.0,
        }
