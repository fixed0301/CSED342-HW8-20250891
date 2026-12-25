# Problem 3 (OPTIONAL): edit or extend this configuration.
# Keep block_size=128, vocab_size=512 and at most 5M parameters.
#
# Each experiment is a named preset. DEFAULT_PRESET is used unless the
# environment variable HW8_PRESET names another one, e.g.
#   HW8_PRESET=baseline python train.py --module model_refined --out runs/r_baseline
# The chosen fields are stored in every checkpoint, so evaluate.py and
# sample.py rebuild the right architecture without HW8_PRESET.
import os
from dataclasses import dataclass

PRESETS = {
    # E0: identical to Problem 2 (post-LN "Add & Norm", learned positions, GELU MLP)
    "baseline": dict(norm="post", pos_emb="learned", mlp="gelu", dropout=0.1),
    # E1: pre-LN blocks + final LayerNorm (GPT-2 style)
    "preln": dict(norm="pre", pos_emb="learned", mlp="gelu", dropout=0.1),
    # E2: + rotary position embedding instead of learned absolute positions
    "preln_rope": dict(norm="pre", pos_emb="rope", mlp="gelu", dropout=0.1),
    # E3: + SwiGLU feed-forward (parameter-matched)
    "preln_rope_swiglu": dict(norm="pre", pos_emb="rope", mlp="swiglu", dropout=0.1),
    # E5: same as E3 without dropout (5,000 x 16 x 128 = 10M tokens is only ~3 epochs)
    "preln_rope_swiglu_drop0": dict(norm="pre", pos_emb="rope", mlp="swiglu", dropout=0.0),
}
DEFAULT_PRESET = "preln_rope_swiglu"
_P = PRESETS[os.environ.get("HW8_PRESET", DEFAULT_PRESET)]


@dataclass
class GPTConfig:
    vocab_size: int = 512
    block_size: int = 128
    n_layer: int = 6
    n_head: int = 8
    n_embd: int = 256
    dropout: float = _P["dropout"]
    norm: str = _P["norm"]          # "post" (Add & Norm as in the lecture) or "pre"
    pos_emb: str = _P["pos_emb"]    # "learned" or "rope"
    mlp: str = _P["mlp"]            # "gelu" or "swiglu"
