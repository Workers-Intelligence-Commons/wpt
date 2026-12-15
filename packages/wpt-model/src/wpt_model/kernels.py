"""What computes the two attention operations whose cost grows with the
text:

    exact_attention   an exact layer's attention over every earlier token,
                      which also gives each query's top rows
    sparse_attention  a sparse layer's attention over each query's chosen
                      rows and its last tokens

pytorch_kernels.py states their contract and is their reference. Three
forms compute them, each a module with that contract:

    PyTorch   pytorch_kernels.py, on every device
    Triton    triton_kernels.py, on an NVIDIA or AMD GPU where Triton is
              installed
    TileLang  tilelang_kernels.py, on an NVIDIA GPU under Linux with
              TileLang installed and the CUDA compiler (nvcc)

Which form runs is decided once per process, at the first GPU pass (or
before, by wpt train, wpt eval and wpt chat, which may name it: FORMS).
Unnamed, the form is Triton where it is installed, the faster of the two,
else TileLang where it is installed for this GPU, else PyTorch; a later
call that names another form is KernelUnavailable. A kernel form, named or installed, that cannot work (not
installed when named, TileLang off an NVIDIA GPU under Linux or without its
CUDA compiler, no GPU, an import that fails, a kernel that does not compile
or run on this GPU) is KernelUnavailable, which stops the run. A failure
inside a later call is an error like any other, never a switch to another
form. Off a GPU, PyTorch runs.

A loop KV model's passes after the first give both operations own, each
query's own key and value at its token (pytorch_kernels.py). The PyTorch and Triton forms compute them; the TileLang form
does not, so a loop KV model with TileLang is KernelUnavailable too
(LOOP_KV).

A Parallax layer's attention (attention.py) gives both operations probe,
each query head's probe. No GPU kernel computes it: such a call runs the
PyTorch form on every device, and the first on a GPU says so once
(reference_only), so a run on a GPU pays for it in time and memory.

A Softpick model's attention (ModelConfig.softpick) gives both operations
softpick. No GPU kernel computes it either: such a call runs softpick.py's
PyTorch form on every device, probe, own and forget included, and says so
once.

A forget gate's layer (attention.py) gives both operations forget, the
sums of its log gates at every row, which adds a bias to every pair of
query and row. The Triton form computes it (its module's FORGET); the
TileLang form does not, nor does any form with probe, so such a call runs
the PyTorch form, and the first on a GPU says so once (forget_only).
"""

import argparse
import importlib.util
import os
import shutil
import sys
from pathlib import Path

import torch

from wic_utils.lines import WARNING, say

from . import pytorch_kernels, softpick as picked
from .layers import compute_dtype

FORMS = ("tilelang", "triton", "pytorch")  # the forms a run may name
LOOP_KV = ("triton", "pytorch")  # the forms that compute a loop KV model's passes after the first
_NAMES = {"tilelang": "TileLang", "triton": "Triton"}
_UNDECIDED = object()
_kernels = _UNDECIDED
_form = None  # the form decided, one of FORMS, once _kernels is
_said = False  # whether reference_only has said that the PyTorch form runs a Parallax layer on a GPU
_said_forget = False  # whether forget_only has said that it runs a forget gate's layer on a GPU


def named_form(text):
    """A form a command's --kernels or WPT_KERNELS names (FORMS), as an
    argparse type."""
    if text not in FORMS:
        raise argparse.ArgumentTypeError(f"not one of {', '.join(FORMS)}: {text!r}")
    return text


class KernelUnavailable(RuntimeError):
    """The kernels named, or installed for this GPU, cannot work here: the
    reason says why. Nothing has been computed."""


def kernels(device, form=None, loop_kv=False):
    """The kernel module that computes the attention on device (NAME,
    exact_attention, sparse_attention), or None for the PyTorch form;
    decided at the first call on a GPU. form, one of FORMS, names the form
    at that call; None chooses it. loop_kv: the attention is a loop KV
    model's, whose form must be one of LOOP_KV. Raises KernelUnavailable
    when the kernels named or installed cannot work, when a later call
    names another form than the one decided, or when a loop KV model's
    form cannot compute its passes after the first."""
    global _kernels, _form
    if form not in (None, *FORMS):
        raise ValueError(f"no attention form {form!r}: one of {', '.join(FORMS)}")
    if device.type != "cuda":
        if form in _NAMES:
            raise KernelUnavailable(f"{_NAMES[form]} kernels run on a GPU, and this process runs on {device.type}")
        return None
    if _kernels is _UNDECIDED:
        form = form or ("triton" if _installed("triton")
                        else "tilelang" if torch.version.cuda and sys.platform == "linux" and _installed("tilelang")
                        else "pytorch")
        _refuse_loop_kv(form, loop_kv)
        _kernels, _form = _decide(device, form, loop_kv), form
    elif form not in (None, _form):
        raise KernelUnavailable(f"the attention's form is {_form} in this process, decided at its first GPU "
                                f"pass, and {form} was asked for after it")
    else:
        _refuse_loop_kv(_form, loop_kv)
    return _kernels


def reference_only(device):
    """Says once per process, on a GPU, that a Parallax layer's attention
    runs in the PyTorch form there: no GPU kernel computes its probe."""
    global _said
    if device.type == "cuda" and not _said:
        _said = True
        say("Parallax: no GPU kernel computes the probe's correction, so the attention of the layers parallax names "
            "runs in the PyTorch form on this GPU, slower and with more memory than the kernels", WARNING)


def forget_only(device):
    """Says once per process, on a GPU, that a forget gate's layer runs its
    attention in the PyTorch form there: the kernels that run take no
    bias, or not with Parallax or Softpick."""
    global _said_forget
    if device.type == "cuda" and not _said_forget:
        _said_forget = True
        say("Forget gate: only the Triton kernels add its bias to the scores, and not with Parallax or Softpick, so "
            "the attention of the layers forget_gate names runs in the PyTorch form on this GPU, slower and with more "
            "memory than the kernels", WARNING)


def _refuse_loop_kv(form, loop_kv):
    if loop_kv and form not in LOOP_KV:
        raise KernelUnavailable(f"{_NAMES[form]} kernels do not compute a loop KV model's passes after the first, "
                                f"which read each token's own key and value: name {' or '.join(LOOP_KV)}")


def _decide(device, form, loop_kv):
    if form in _NAMES and not _installed(form):
        raise KernelUnavailable(f"{_NAMES[form]} kernels were asked for, and {form} is not installed")
    if form == "pytorch":
        return None
    if form == "tilelang":
        if not (torch.version.cuda and sys.platform == "linux"):
            raise KernelUnavailable("TileLang kernels run on an NVIDIA GPU under Linux only")
        if nvcc() is None:
            raise KernelUnavailable("TileLang compiles its attention kernels with the CUDA compiler (nvcc), which "
                                    "is not here: install the CUDA Toolkit and put nvcc on PATH or set CUDA_HOME, "
                                    "or name the Triton kernels instead")
        try:
            from . import tilelang_kernels as chosen
        except Exception as error:  # an ImportError, or an error of TileLang's own while it starts
            raise KernelUnavailable(f"TileLang is installed but does not import: {error}") from error
    else:
        try:
            from . import triton_kernels as chosen
        except Exception as error:
            raise KernelUnavailable(f"Triton is installed but does not import: {error}") from error
    try:  # every kernel compiled and run once, forward and backward, so that a GPU they cannot run on stops now
        _try(chosen, device, loop_kv)
    except Exception as error:
        raise KernelUnavailable(f"{chosen.NAME} kernels do not run on this GPU: {type(error).__name__}: {error}"
                                ) from error
    return chosen


def _installed(name):
    """Whether a module is installed, without importing it."""
    try:
        return importlib.util.find_spec(name) is not None
    except ValueError:  # a module already imported without a spec
        return True


def _try(chosen, device, loop_kv=False):
    """Both operations once, forward and backward, on a small input of the
    orders' shapes, with gradients on even when the first GPU pass runs
    under torch.no_grad (generation, evaluation); with loop_kv, also with
    own keys and values."""
    with torch.enable_grad():
        _try_both(chosen, device, loop_kv)


def _try_both(chosen, device, loop_kv):
    generator = torch.Generator().manual_seed(0)
    B, T, H, c, window, top_k = 1, 8, 4, 128, 2, 4

    def leaf(*shape):
        return torch.randn(*shape, generator=generator).to(device, torch.bfloat16).requires_grad_()

    q, k, v = leaf(B, T, H, c), leaf(B, T, c), leaf(B, T, c)
    sink = torch.zeros(H, device=device, requires_grad=True)
    positions = torch.arange(T, device=device).expand(B, T)
    total = 0
    for own in ((None, (leaf(B, T, c), leaf(B, T, c))) if loop_kv else (None,)):
        out, chosen_rows = chosen.exact_attention(q, k, v, positions, c ** -0.5, top_k, window, own)
        sparse = chosen.sparse_attention(q, k, v, sink, chosen_rows, positions, c ** -0.5, window, own)
        total = total + out.float().sum() + sparse.float().sum()
    total.backward()
    torch.cuda.synchronize(device)


def nvcc():
    """The CUDA compiler's path, looked for where TileLang looks (CUDA_HOME,
    CUDA_PATH, PATH, /usr/local/cuda), or None."""
    homes = [os.environ.get("CUDA_HOME"), os.environ.get("CUDA_PATH")]
    found = [Path(home) / "bin" / "nvcc" for home in homes if home] + [shutil.which("nvcc"), "/usr/local/cuda/bin/nvcc"]
    return next((str(path) for path in found if path and Path(path).is_file()), None)


def _positions(positions, B):
    """positions (T,) or (B, T) -> (B, T) int64, as the contract reads them."""
    return positions.to(torch.long).expand(B, -1).contiguous()


def _own(own, c, dtype):
    """own (B, T, 2c), a layer's keys and values side by side, as the contract's (own_k, own_v); None stays None."""
    return None if own is None else (own[..., :c].to(dtype), own[..., c:].to(dtype))


def _cast(x, dtype):
    return None if x is None else x.to(dtype)


def _reference(device, probe, forget):
    """Says, once each, why a call runs the PyTorch form on a GPU."""
    if probe is not None:
        reference_only(device)
    if forget is not None:
        forget_only(device)


def _module(device, own, forget):
    """The module that computes a call: the kernels decided (kernels), the
    PyTorch form where they are None or where forget is given to kernels
    that do not compute it (no FORGET)."""
    form = kernels(device, loop_kv=own is not None) or pytorch_kernels
    if forget is not None and not getattr(form, "FORGET", False):
        forget_only(device)
        return pytorch_kernels
    return form


def _gated(forget):
    """forget=c in FP32 as keyword arguments when given, else none: kernels
    without the forget gate are called as before it existed."""
    return {} if forget is None else {"forget": forget.to(torch.float32)}


@torch.compiler.disable
def exact_attention(q, k, v, positions, scale, top_k, window, own=None, probe=None, forget=None, softpick=False):
    """q (B, T, H, c); k, v (B, N, c), token p at row p; positions (T,) or
    (B, T). Returns (output (B, T, H, c) in the compute dtype (compute_dtype),
    each query's chosen rows (B, T, K), K = chosen_columns(top_k, window, N),
    -1 for none): the top_k rows it weighs most among those at least window
    tokens before it (pytorch_kernels.py). own: (B, T, 2c), the layer's own
    key and value at each query's token, side by side, which it reads in
    place of its own row (a loop KV model's pass after the first), or None.
    probe: (B, T, H, c), a Parallax layer's probes (attention.py), never
    with own; the PyTorch form computes them alone. forget: (B, N, H), a
    forget gate's sums of log f at every row (attention.py), never with
    own, which the PyTorch and Triton forms compute. softpick: Softpick's
    weights in place of the softmax's, in softpick.py's form alone,
    forget's bias added to the scores it weighs."""
    dtype = compute_dtype(q)
    if softpick:
        if forget is not None:
            forget_only(q.device)
        with torch.autocast(q.device.type, enabled=False):
            return picked.exact_attention(q.to(dtype), k.to(dtype), v.to(dtype), _positions(positions, q.shape[0]),
                                          scale, top_k, window, _own(own, q.shape[-1], dtype), _cast(probe, dtype),
                                          _cast(forget, torch.float32))
    if probe is not None:
        _reference(q.device, probe, forget)
        with torch.autocast(q.device.type, enabled=False):
            return pytorch_kernels.exact_attention(q.to(dtype), k.to(dtype), v.to(dtype),
                                                   _positions(positions, q.shape[0]), scale, top_k, window,
                                                   _own(own, q.shape[-1], dtype), _cast(probe, dtype),
                                                   _cast(forget, torch.float32))
    form = _module(q.device, own, forget)
    with torch.autocast(q.device.type, enabled=False):
        return form.exact_attention(q.to(dtype), k.to(dtype), v.to(dtype), _positions(positions, q.shape[0]), scale,
                                    top_k, window, _own(own, q.shape[-1], dtype), **_gated(forget))


@torch.compiler.disable
def sparse_attention(q, k, v, sink, idx, positions, scale, window, own=None, probe=None, forget=None, softpick=False):
    """The output (B, T, H, c), in the compute dtype (compute_dtype), of attention
    over each query's rows idx (B, T, K) and its last window tokens, with
    sink (H,) added to each head's denominator; k, v (B, N, c), own,
    probe, forget and softpick as exact_attention's."""
    dtype = compute_dtype(q)
    if softpick:
        if forget is not None:
            forget_only(q.device)
        with torch.autocast(q.device.type, enabled=False):
            return picked.sparse_attention(q.to(dtype), k.to(dtype), v.to(dtype), sink.float(), idx,
                                           _positions(positions, q.shape[0]), scale, window,
                                           _own(own, q.shape[-1], dtype), _cast(probe, dtype),
                                           _cast(forget, torch.float32))
    if probe is not None:
        _reference(q.device, probe, forget)
        with torch.autocast(q.device.type, enabled=False):
            return pytorch_kernels.sparse_attention(q.to(dtype), k.to(dtype), v.to(dtype), sink.float(), idx,
                                                    _positions(positions, q.shape[0]), scale, window,
                                                    _own(own, q.shape[-1], dtype), _cast(probe, dtype),
                                                    _cast(forget, torch.float32))
    form = _module(q.device, own, forget)
    with torch.autocast(q.device.type, enabled=False):
        return form.sparse_attention(q.to(dtype), k.to(dtype), v.to(dtype), sink.float(), idx,
                                     _positions(positions, q.shape[0]), scale, window, _own(own, q.shape[-1], dtype),
                                     **_gated(forget))
