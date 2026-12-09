"""Replay CosyVoice 2's flow estimator from CUDA graphs.

The estimator runs 10 times per line to turn speech tokens into a mel
spectrogram, with the same launch overhead as the LLM (see fast_llm). A CUDA
graph needs fixed shapes, so inputs are padded up to a few fixed lengths. The
estimator is causal and masks padded frames, so padding does not change the
result: tests/test_fast_llm.py checks this against the original.
"""

import torch

# Mel frames (50 per second), voice prompt included. Longer inputs run as before.
BUCKETS = (1536, 1280, 1024, 896, 768, 640, 512, 384)


def _skip_mask_check() -> None:
    """CosyVoice reads a value back from the GPU in every block to look for
    all-masked rows, which a graph cannot do. Without chunking (non-streaming)
    the mask is returned unchanged and, with at least one real frame, has no
    such row, so return it directly. Other cases go to the original."""
    from cosyvoice.flow import decoder

    original = decoder.add_optional_chunk_mask
    if getattr(original, "skips_check", False):
        return

    def add_optional_chunk_mask(xs, masks, use_dynamic_chunk, use_dynamic_left_chunk,
                                decoding_chunk_size, static_chunk_size,
                                num_decoding_left_chunks, enable_full_context=True):
        if not use_dynamic_chunk and static_chunk_size <= 0:
            return masks
        return original(xs, masks, use_dynamic_chunk, use_dynamic_left_chunk,
                        decoding_chunk_size, static_chunk_size,
                        num_decoding_left_chunks, enable_full_context)

    add_optional_chunk_mask.skips_check = True
    decoder.add_optional_chunk_mask = add_optional_chunk_mask


class GraphEstimator(torch.nn.Module):
    """Stands in for `flow.decoder.estimator` in non-streaming synthesis."""

    def __init__(self, estimator: torch.nn.Module, buckets: tuple = BUCKETS):
        super().__init__()
        _skip_mask_check()
        self.estimator = estimator
        self.graphs = {}
        pool = torch.cuda.graph_pool_handle()
        device = next(estimator.parameters()).device
        # Largest first, so the smaller graphs fit in the memory it reserved.
        for length in sorted(buckets, reverse=True):
            self.graphs[length] = self._capture(length, device, pool)

    def _capture(self, length: int, device, pool):
        # Classifier-free guidance: always a batch of 2.
        inputs = {
            "x": torch.zeros(2, 80, length, device=device),
            "mask": torch.ones(2, 1, length, device=device),
            "mu": torch.zeros(2, 80, length, device=device),
            "t": torch.zeros(2, device=device),
            "spks": torch.zeros(2, 80, device=device),
            "cond": torch.zeros(2, 80, length, device=device),
        }
        with torch.no_grad(), torch.autocast("cuda", cache_enabled=False):
            for _ in range(2):  # let one-off allocations happen before capture
                self.estimator(**inputs, streaming=False)
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, pool=pool):
                output = self.estimator(**inputs, streaming=False)
        return graph, inputs, output

    def forward(self, x, mask, mu, t, spks=None, cond=None, streaming=False):
        frames = x.shape[2]
        length = min((b for b in self.graphs if b >= frames), default=None)
        if streaming or length is None or x.shape[0] != 2:
            return self.estimator(x, mask, mu, t, spks, cond, streaming=streaming)
        graph, inputs, output = self.graphs[length]
        for name, value in (("x", x), ("mask", mask), ("mu", mu), ("cond", cond)):
            inputs[name].zero_()
            inputs[name][..., :frames] = value
        inputs["t"].copy_(t)
        inputs["spks"].copy_(spks)
        graph.replay()
        return output[..., :frames].to(x.dtype)
