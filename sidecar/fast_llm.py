"""Replay CosyVoice 2's token-by-token LLM step as one CUDA graph.

Generating speech tokens runs a 24-layer Qwen2 once per token (25 tokens per
second of audio). Each pass is about a thousand small GPU operations, and on
Windows launching them costs far more than computing them. Capturing the pass
once as a CUDA graph and replaying it removes that cost. The maths is the same:
tests/test_fast_llm.py compares the logits with the original model.

The KV cache has a fixed size so that every pass has the same shape; positions
not yet written are masked out.
"""

import torch
import torch.nn.functional as F

# Text tokens plus speech tokens. 1024 is about 38 s of speech, far longer
# than a script line.
MAX_TOKENS = 1024
# The Qwen2 base weights are bfloat16, so they are run as released. (On small
# samples, fp16 was not clearly better or worse for broken takes.)
DTYPE = torch.bfloat16


def ras_sample(logp: torch.Tensor, history: list, top_p: float = 0.8, top_k: int = 25,
               win_size: int = 10, tau_r: float = 0.1) -> int:
    """CosyVoice's repetition-aware sampling (`ras_sampling`), without its
    Python loop over candidates, which cost milliseconds per token.

    Draw from the top_k / top_p nucleus; if that token already appears in the
    last `win_size` tokens, ban it and draw from the whole distribution.
    `logp` is a CPU tensor and may be modified.
    """
    values, indices = logp.softmax(dim=0).topk(top_k)
    keep = int(((values.cumsum(0) - values) < top_p).sum())
    token = int(indices[values[:keep].multinomial(1, replacement=True)])
    if history[-win_size:].count(token) >= win_size * tau_r:
        logp[token] = -float("inf")
        token = int(logp.softmax(dim=0).multinomial(1, replacement=True))
    return token


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


class GraphDecoder:
    """One-token decoding for a CosyVoice 2 `Qwen2LM`, replayed from a CUDA graph."""

    def __init__(self, llm, max_tokens: int = MAX_TOKENS):
        self.llm = llm.to(DTYPE)
        # The model's own sampling settings (top_p, top_k).
        self.sampling = dict(getattr(llm.sampling, "keywords", {}))
        # Set by the caller to stop a runaway take early (None: model's limit).
        self.token_limit = None
        self.qwen = llm.llm.model.model
        self.max_tokens = max_tokens
        config = llm.llm.model.config
        self.heads = config.num_attention_heads
        self.kv_heads = config.num_key_value_heads
        self.head_dim = config.hidden_size // config.num_attention_heads

        device = next(llm.parameters()).device
        shape = (1, self.kv_heads, max_tokens, self.head_dim)
        self.keys = [torch.zeros(shape, device=device, dtype=DTYPE) for _ in self.qwen.layers]
        self.values = [torch.zeros_like(k) for k in self.keys]
        self.input = torch.zeros(1, 1, config.hidden_size, device=device, dtype=DTYPE)
        self.position = torch.zeros(1, dtype=torch.long, device=device)
        self.mask = torch.zeros(1, 1, 1, max_tokens, dtype=torch.bool, device=device)
        self._capture()

    def _step(self) -> torch.Tensor:
        """Log-probabilities of the next token. Reads and writes only fixed buffers."""
        h = self.input
        cos, sin = self.qwen.rotary_emb(h, self.position[None])
        cos, sin = cos[:, None], sin[:, None]
        repeat = self.heads // self.kv_heads
        for layer, keys, values in zip(self.qwen.layers, self.keys, self.values):
            attention = layer.self_attn
            x = layer.input_layernorm(h)
            q = attention.q_proj(x).view(1, 1, self.heads, self.head_dim).transpose(1, 2)
            k = attention.k_proj(x).view(1, 1, self.kv_heads, self.head_dim).transpose(1, 2)
            v = attention.v_proj(x).view(1, 1, self.kv_heads, self.head_dim).transpose(1, 2)
            q = (q * cos + _rotate_half(q) * sin).to(DTYPE)
            k = (k * cos + _rotate_half(k) * sin).to(DTYPE)
            keys.index_copy_(2, self.position, k)
            values.index_copy_(2, self.position, v)
            out = F.scaled_dot_product_attention(
                q, keys.repeat_interleave(repeat, dim=1), values.repeat_interleave(repeat, dim=1),
                attn_mask=self.mask)
            h = h + attention.o_proj(out.transpose(1, 2).reshape(1, 1, -1))
            h = h + layer.mlp(layer.post_attention_layernorm(h))
        h = self.qwen.norm(h)
        return self.llm.llm_decoder(h[:, -1]).float().log_softmax(dim=-1)

    def _capture(self) -> None:
        self.mask[..., 0] = True
        with torch.no_grad(), torch.autocast("cuda", enabled=False):
            for _ in range(3):  # let one-off allocations happen before capture
                self._step()
            torch.cuda.synchronize()
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):
                self.output = self._step()

    def prefill(self, lm_input: torch.Tensor) -> torch.Tensor:
        """Run the text through the model and load its keys and values."""
        length = lm_input.shape[1]
        causal = torch.ones(1, length, length, device=lm_input.device).tril().bool()
        out, cache = self.llm.llm.forward_one_step(lm_input.to(DTYPE), masks=causal, cache=None)
        for i, (keys, values) in enumerate(zip(self.keys, self.values)):
            past_keys, past_values = cache[i]
            keys[:, :, :length] = past_keys
            values[:, :, :length] = past_values
        self.mask[:] = False
        self.mask[..., :length] = True
        self.length = length
        return self.llm.llm_decoder(out[:, -1]).float().log_softmax(dim=-1)

    def next(self, token: int) -> torch.Tensor:
        """Feed one speech token and return the next token's log-probabilities."""
        self.input.copy_(self.llm.speech_embedding.weight[token].reshape(1, 1, -1))
        self.position.fill_(self.length)
        self.mask[..., self.length] = True
        self.length += 1
        self.graph.replay()
        return self.output

    def generate(self, lm_input, sampling, min_len, max_len, uuid):
        """Drop-in for `Qwen2LM.inference_wrapper`."""
        with torch.inference_mode(), torch.autocast("cuda", enabled=False):
            max_len = min(max_len, self.max_tokens - lm_input.shape[1])
            if self.token_limit is not None:
                max_len = min(max_len, self.token_limit)
            if max_len <= 0:
                raise ValueError(f"text too long: {lm_input.shape[1]} tokens, limit {self.max_tokens}")
            tokens = []
            logp = self.prefill(lm_input)
            for i in range(max_len):
                # Sample on the CPU: one copy back instead of dozens of GPU round trips.
                scores = logp[0].cpu()
                if i < min_len:
                    scores[self.llm.speech_token_size] = -float("inf")  # no stop yet
                token = ras_sample(scores, tokens, **self.sampling)
                if token in self.llm.stop_token_ids:
                    break
                yield token
                tokens.append(token)
                if i + 1 < max_len:
                    logp = self.next(token)
