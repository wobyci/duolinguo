"""The CUDA-graph versions must give the same results as the original models."""

import pytest
import torch

from sidecar import fast_llm, tts


@pytest.fixture(scope="module")
def engine():
    if not (tts.MODEL_DIR / "llm.pt").exists() or not tts.VOICE_REF.exists():
        pytest.skip("CosyVoice weights or voice reference missing")
    return tts.KoreanTTS()


def test_graph_step_matches_original_model(engine):
    decoder = engine.decoder
    llm = decoder.llm
    generator = torch.Generator().manual_seed(0)
    dim = decoder.input.shape[-1]
    text = torch.randn(1, 20, dim, generator=generator).cuda() * 0.02
    tokens = torch.randint(0, 6000, (40,), generator=generator).tolist()

    with torch.inference_mode():
        # Original path: Hugging Face model with its growing cache.
        def mask(n):
            return torch.ones(1, n, n, device="cuda").tril().bool()

        out, cache = llm.llm.forward_one_step(text.to(fast_llm.DTYPE), masks=mask(20), cache=None)
        expected = [llm.llm_decoder(out[:, -1]).float().log_softmax(-1)]
        for token in tokens:
            step = llm.speech_embedding.weight[token].reshape(1, 1, -1)
            out, cache = llm.llm.forward_one_step(step, masks=mask(1), cache=cache)
            expected.append(llm.llm_decoder(out[:, -1]).float().log_softmax(-1))

        got = [decoder.prefill(text).clone()]
        got += [decoder.next(token).clone() for token in tokens]

    for step, (want, have) in enumerate(zip(expected, got)):
        # Compare the probabilities that sampling actually draws from.
        assert (want.exp() - have.exp()).abs().max() < 0.02, f"step {step}"
        assert want.argmax() == have.argmax() or want.exp().max() < 0.3, f"step {step}"


@pytest.mark.parametrize("frames", [301, 640, 777])
def test_graph_estimator_matches_original_model(engine, frames):
    wrapper = engine.model.model.flow.decoder.estimator
    torch.manual_seed(frames)
    x, mu, cond = (torch.randn(2, 80, frames, device="cuda") for _ in range(3))
    mask = torch.ones(2, 1, frames, device="cuda")
    t = torch.full((2,), 0.3, device="cuda")
    spks = torch.randn(2, 80, device="cuda")
    with torch.inference_mode(), torch.autocast("cuda"):
        want = wrapper.estimator(x, mask, mu, t, spks, cond, streaming=False).float()
        have = wrapper(x, mask, mu, t, spks, cond, streaming=False).float()
    assert have.shape == want.shape
    assert (want - have).abs().max() < 0.03 * want.abs().max()
