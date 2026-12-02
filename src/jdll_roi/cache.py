"""Memory-bounded caching for region-readable arrays."""
import itertools
from collections import OrderedDict

import numpy as np


def choose(entries, budget):
    """Choose whole sources for a run with at most five eligible images.

    Entries contain a source path, its decoded byte size and its expected reads.
    """
    entries = sorted(entries)
    chosen = ()
    best = (-1, 0)
    for count in range(len(entries) + 1):
        for group in itertools.combinations(entries, count):
            size = sum(row[1] for row in group)
            score = sum(row[2] for row in group), -size
            if size <= budget and score > best:
                chosen, best = group, score
    return {path for path, _, _ in chosen}


class ChunkCache:
    def __init__(self):
        self.blocks = OrderedDict()
        self.bytes = 0

    def trim(self, limit):
        while self.blocks and self.bytes > limit:
            self.bytes -= self.blocks.popitem(last=False)[1].nbytes

    def region(self, key, array, selection, limit):
        """Read a writable crop and retain intersecting decoded storage chunks."""
        if limit <= 0 or len(selection) != len(array.shape) or not all(isinstance(s, slice) for s in selection):
            return np.asarray(array[selection])
        spans = [s.indices(n) for s, n in zip(selection, array.shape)]
        if any(step != 1 or hi <= lo for lo, hi, step in spans):
            return np.asarray(array[selection])
        target = np.empty(tuple(hi - lo for lo, hi, _ in spans), array.dtype)
        touched = [range(lo // c, (hi - 1) // c + 1) for (lo, hi, _), c in zip(spans, array.chunks)]
        for offsets in itertools.product(*touched):
            block_key = key, offsets
            start = [i * c for i, c in zip(offsets, array.chunks)]
            if block_key in self.blocks:
                block = self.blocks[block_key]
                self.blocks.move_to_end(block_key)
            else:
                selection = tuple(slice(a, min(n, a + c)) for a, c, n in zip(start, array.chunks, array.shape))
                block = np.asarray(array[selection])
                if block.nbytes <= limit:
                    self.trim(limit - block.nbytes)
                    self.blocks[block_key] = block
                    self.bytes += block.nbytes
            low = [max(a, s[0]) for a, s in zip(start, spans)]
            high = [min(a + n, s[1]) for a, n, s in zip(start, block.shape, spans)]
            src = tuple(slice(l - a, h - a) for l, h, a in zip(low, high, start))
            dst = tuple(slice(l - s[0], h - s[0]) for l, h, s in zip(low, high, spans))
            target[dst] = block[src]
        return target
