"""Latent feedback (the Full-bandwidth transformer, Wang, Pearce, Langford
et al., arXiv 2608.08888): the input of the layers at token t may be,
instead of the token's embedding e_t alone, the top state of the token
before gated by it (the paper's Eq. 4):

    u_t = RMSNorm(W^U h_{t-1} ⊙ σ(W^G RMSNorm(e_t)))

W^U and W^G are D x D. The state h_{t-1} occupies the value path and the
token only gates it, so a pass that reads u cannot drop the state and fall
back on the plain token (the paper's reason for the asymmetry).

h is what the output head reads, the final norm's output before its fixed
multiplier (transfer.output): an RMS near 1 at every width, so the
training's jitter on it (the paper's σ = 0.02) means the same at every
width. The paper says only "the top-layer hidden state"; with tied tables
it recommends, this is the state that lives in the embeddings' basis.

The two norms are the paper's (its Listing 3 applies one norm,
input_rmsnorm_1, to the embedding before the gate and to the fused input);
here each has its own weight, since the two read different things. The
first token of a text has no state before it and reads its plain
embedding (the paper's Eq. 8); so do the tokens a pass marks plain (the
training's prefix mixin, a prompt read without feedback).

The module passes on (carry.py) the top state of the last token read,
"top", a tail of one step: the generation cache keeps it from one call to
the next, so each new token reads the state of the one before (the model's
extend).
"""

import torch
import torch.nn as nn

from .carry import Tail
from .layers import EPS


ASYMMETRIC_ALPHA = 0.3  # Recurloop (arXiv 2612.03907, Fig. 4c): feedback scale on the augmented stream


def _triton_kernels():
    try:
        from . import feedback_kernels
        return feedback_kernels
    except ImportError:
        return None


class Feedback(nn.Module):
    """W^U, W^G and the two norms of latent feedback (the module's docstring).
    mode "single": single-stream multiplicative fusion (arXiv 2608.08888).
    mode "asymmetric": Recurloop two-stream [e_t, e_t + 0.3 a_t] with
    stopgrad(RMS(e_t)) rescaling (arXiv 2612.03907), zeroed where plain."""

    def __init__(self, width, mode="single"):
        super().__init__()
        self.mode = mode
        self.up = nn.Linear(width, width, bias=False)  # W^U, which reads the state
        self.gate = nn.Linear(width, width, bias=False)  # W^G, which reads the token's embedding
        self.embedding_norm = nn.RMSNorm(width, eps=EPS)
        self.norm = nn.RMSNorm(width, eps=EPS)

    def passes_on(self):
        return {"top": Tail(1)}

    def plain_source(self, embedding):
        """Pass-1 input source: embedding in single mode, (embedding, embedding) in asymmetric mode."""
        return (embedding, embedding) if self.mode == "asymmetric" else embedding

    def forward(self, before, embedding, plain):
        """The layers' input: (B, T, D) in single mode, or a 2-tuple of
        initial Attention Residuals sources (e_t, e_t + 0.3 a_t) in
        asymmetric mode; where plain (B, T) or (T,) is true, no feedback is
        added."""
        up_out = self.up(before.to(embedding.dtype))
        gate_logits = self.gate(self.embedding_norm(embedding))
        if (embedding.is_cuda and not torch.compiler.is_compiling()
                and embedding.shape[-1] <= 4096 and (fk := _triton_kernels()) is not None):
            out = fk.feedback_fuse(up_out, gate_logits, self.norm.weight, embedding, plain,
                                   self.mode == "asymmetric", ASYMMETRIC_ALPHA, EPS)
            return (embedding, out) if self.mode == "asymmetric" else out
        gate = torch.sigmoid(gate_logits.float())
        fused = self.norm((up_out.float() * gate).to(embedding.dtype))
        if self.mode == "asymmetric":
            e_rms = (embedding.detach().float().square().mean(-1, keepdim=True) + EPS).sqrt()
            a_t = (fused.float() * e_rms).to(embedding.dtype)
            a_t = torch.where(plain[..., None], torch.zeros_like(a_t), a_t)
            return (embedding, embedding + ASYMMETRIC_ALPHA * a_t)
        return torch.where(plain[..., None], embedding, fused.to(embedding.dtype))
