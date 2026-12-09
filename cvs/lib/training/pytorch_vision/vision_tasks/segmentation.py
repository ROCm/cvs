"""Semantic segmentation: SegFormer on ADE20K."""

from __future__ import annotations

import random
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F

from . import base

_IGNORE_LABEL = 255


class _Ade20k(torch.utils.data.Dataset):
    """ADEChallengeData2016 with reduce_labels: 0 (other) -> 255 ignore."""

    def __init__(self, root, split, crop, train, mean, std, limit=None):
        folder = "training" if split == "train" else "validation"
        images = sorted((Path(root) / "images" / folder).glob("*.jpg"))
        self.images = base.take_first(images, limit, f"ADE20K {folder}")
        self.labels = Path(root) / "annotations" / folder
        self.crop = crop
        self.train = train
        self.mean = torch.tensor(mean).view(3, 1, 1)
        self.std = torch.tensor(std).view(3, 1, 1)

    def __len__(self):
        return len(self.images)

    def _pair(self, index):
        import numpy as np
        from PIL import Image

        image = Image.open(self.images[index]).convert("RGB")
        label = Image.open(self.labels / (self.images[index].stem + ".png"))
        label = np.array(label, dtype=np.int64)
        label = np.where(label == 0, _IGNORE_LABEL, label - 1)
        return image, label

    def __getitem__(self, index):
        import numpy as np
        from PIL import Image

        image, label = self._pair(index)
        if self.train:
            scale = random.uniform(0.5, 2.0)  # nosec B311 # sampling and shuffling, not security
            short = int(self.crop * scale)
            width, height = image.size
            ratio = short / min(width, height)
            size = (max(1, int(width * ratio)), max(1, int(height * ratio)))
            image = image.resize(size, Image.BILINEAR)
            label = np.array(Image.fromarray(label.astype(np.uint8)).resize(size, Image.NEAREST), dtype=np.int64)
            if random.random() < 0.5:  # nosec B311 # sampling and shuffling, not security
                image = image.transpose(Image.FLIP_LEFT_RIGHT)
                label = label[:, ::-1]
            pixels = torch.from_numpy(np.array(image, dtype=np.float32)).permute(2, 0, 1) / 255.0
            target = torch.from_numpy(np.ascontiguousarray(label))
            pad_h = max(0, self.crop - pixels.shape[1])
            pad_w = max(0, self.crop - pixels.shape[2])
            if pad_h or pad_w:
                pixels = F.pad(pixels, (0, pad_w, 0, pad_h))
                target = F.pad(target, (0, pad_w, 0, pad_h), value=_IGNORE_LABEL)
            top = random.randint(0, pixels.shape[1] - self.crop)  # nosec B311 # sampling and shuffling, not security
            left = random.randint(0, pixels.shape[2] - self.crop)  # nosec B311 # sampling and shuffling, not security
            pixels = pixels[:, top : top + self.crop, left : left + self.crop]
            target = target[top : top + self.crop, left : left + self.crop]
        else:
            resized = image.resize((self.crop, self.crop), Image.BILINEAR)
            pixels = torch.from_numpy(np.array(resized, dtype=np.float32)).permute(2, 0, 1) / 255.0
            target = torch.from_numpy(label)
        return {"pixel_values": (pixels - self.mean) / self.std, "labels": target}


def _scores(confusion):
    """Mean IoU and pixel accuracy, in percent, of a class confusion matrix."""
    labelled = confusion.sum()
    if labelled == 0:
        raise RuntimeError("segmentation evaluation saw no labelled pixels")
    intersection = confusion.diag().double()
    union = confusion.sum(0).double() + confusion.sum(1).double() - intersection
    present = union > 0
    iou = intersection[present] / union[present]
    return float(iou.mean() * 100.0), float(intersection.sum() / labelled * 100.0)


class SegmentationTask(base._Task, task="segmentation"):
    def build(self):
        from transformers import SegformerForSemanticSegmentation

        crop = self.args.image_size
        self.num_classes = self.args.num_classes
        mean, std = self.bench._input_normalization("imagenet")
        self.train_set = _Ade20k(self.args.dataset_path, "train", crop, True, mean, std)
        self.eval_set = _Ade20k(self.args.dataset_path, "val", crop, False, mean, std, limit=self.eval_limit)
        model = SegformerForSemanticSegmentation.from_pretrained(  # nosec B615 # offline snapshot staged by cvs (HF_HUB_OFFLINE), no hub download
            self.args.model_id, num_labels=self.num_classes, ignore_mismatched_sizes=True
        )
        return self._wrap(model)

    @staticmethod
    def collate(items):
        return {
            "pixel_values": torch.stack([item["pixel_values"] for item in items]),
            "labels": torch.stack([item["labels"] for item in items]),
        }

    def samples(self, batch):
        return batch["pixel_values"].shape[0]

    def loss(self, model, batch):
        return model(
            pixel_values=batch["pixel_values"].to(self.device, non_blocking=True),
            labels=batch["labels"].to(self.device, non_blocking=True),
        ).loss

    def evaluate(self, model):
        loader = torch.utils.data.DataLoader(
            base.shard(self.eval_set, self.rank, self.world_size),
            batch_size=1,
            num_workers=self.opts["loader_workers"],
            collate_fn=self.collate,
        )
        raw = model.module if hasattr(model, "module") else model
        confusion = torch.zeros(self.num_classes, self.num_classes, dtype=torch.int64, device=self.device)
        totals = torch.zeros(2, dtype=torch.float64, device=self.device)
        model.eval()
        with torch.no_grad():
            for batch in loader:
                pixels = batch["pixel_values"].to(self.device)
                labels = batch["labels"].to(self.device)
                with self.bench._autocast(self.args.precision):
                    logits = raw(pixel_values=pixels).logits.float()
                upsampled = F.interpolate(logits, size=labels.shape[-2:], mode="bilinear", align_corners=False)
                totals[0] += F.cross_entropy(upsampled, labels, ignore_index=_IGNORE_LABEL).double()
                totals[1] += 1
                predictions = upsampled.argmax(1)
                valid = labels != _IGNORE_LABEL
                confusion += torch.bincount(
                    labels[valid] * self.num_classes + predictions[valid], minlength=self.num_classes**2
                ).view(self.num_classes, self.num_classes)
        model.train()
        dist.all_reduce(confusion)
        dist.all_reduce(totals)
        miou_pct, pixel_accuracy_pct = _scores(confusion)
        return {
            "miou_pct": miou_pct,
            "pixel_accuracy_pct": pixel_accuracy_pct,
            "eval_loss": float(totals[0] / totals[1]),
            "eval_sample_count": float(totals[1]),
            "eval_completed": 1.0,
        }
