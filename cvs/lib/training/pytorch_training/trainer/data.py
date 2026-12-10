"""Token data the in-container LLM trainer reads."""

import numpy as np
import torch


# A prime larger than any window count, so stepping by it visits every window
# of a token file once before repeating, in an order unrelated to file layout.
_WINDOW_STRIDE = 1_000_000_007


class TokenWindows:
    """Fixed-length windows over a flat uint32 token file.

    The window for a global sample index is a pure function of that index, so
    replaying a step after a checkpoint reload feeds it the same tokens.
    """

    def __init__(self, path, seq_len):
        self.tokens = np.memmap(path, dtype=np.uint32, mode="r")
        self.seq_len = seq_len
        self.count = (len(self.tokens) - 1) // seq_len
        if self.count < 1:
            raise ValueError(f"{path} holds {len(self.tokens)} tokens, fewer than one {seq_len}-token window")

    def window(self, sample_index, shuffle=True):
        slot = (sample_index * _WINDOW_STRIDE) % self.count if shuffle else sample_index % self.count
        start = slot * self.seq_len
        return np.asarray(self.tokens[start : start + self.seq_len + 1], dtype=np.int64)

    def batch(self, sample_indices, device, shuffle=True):
        rows = np.stack([self.window(index, shuffle) for index in sample_indices])
        tensor = torch.from_numpy(rows).to(device, non_blocking=True)
        return tensor[:, :-1], tensor[:, 1:]


class SyntheticTokens:
    def __init__(self, vocab_size, seq_len, seed):
        self.vocab_size = vocab_size
        self.seq_len = seq_len
        self.seed = seed

    def batch(self, sample_indices, device, shuffle=True):
        del shuffle
        generator = torch.Generator().manual_seed(self.seed * 1_000_003 + int(sample_indices[0]))
        rows = torch.randint(0, self.vocab_size, (len(sample_indices), self.seq_len + 1), generator=generator)
        rows = rows.to(device, non_blocking=True)
        return rows[:, :-1], rows[:, 1:]


def data_parallel(rank, world_size, args):
    """This rank's data-parallel index and the data-parallel width.

    A tensor-parallel group is ``tensor_parallel`` consecutive ranks, and
    every rank of a group must read the same batch.
    """
    return rank // args.tensor_parallel, world_size // args.tensor_parallel


def micro_batch_indices(step, micro, args, rank, world_size):
    dp_rank, dp_size = data_parallel(rank, world_size, args)
    first = ((step * args.gradient_accumulation_steps + micro) * dp_size + dp_rank) * args.micro_batch_size
    return list(range(first, first + args.micro_batch_size))
