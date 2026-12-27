"""Estimate a peak learning rate for a training order before running it.

A small calculator over published scaling laws and one measured anchor
from WPT's own runs. It does not replace a sweep near the chosen rate:
the laws disagree by factors of two to three, come from other optimizers,
shapes and schedules, and none is calibrated for WPT's mixture-of-experts,
Attention Residuals and schedule. Their useful part is the regime and the
direction: the best peak rate falls as training gets longer, and width
transfer under CompleteP only carries it across widths at an equal
number of tokens per parameter.

Sources, read in full or in the parts cited:
- Bjorck et al., "Scaling Optimal LR Across Token Horizons" (arXiv
  2409.19913, ICLR 2025): LR* = C N^-a D^-b with C=1.55e-3, a=0.23,
  b=0.32 (N and D in billions), fitted at 760M-2.7B parameters for GPT-3
  style AdamW, batch 0.5M tokens, cosine decay and standard
  parameterization. It reports the best rate falls with token horizon and
  that muP does not remove that fall.
- Tarlton, "Hyperparameter Transfer for Muon under CompleteP: Width,
  Depth, and Training Length at Small Scale" (arXiv 2612.32809, 2026):
  log2(lr*) = a + b t + q t^2 + (d + s t) log2(m), t=log2(steps/1000),
  m=width/128, for Kimi-scaled Muon + AdamW under CompleteP, GPT-style
  1.5M-59M parameters on FineWeb-edu, 1k-11k steps. For the Muon-paper
  1/m width rule, (b,q,d,s)=(-1.02,0.049,0.05,0.015); for the spectral
  1/sqrt(m) rule, (-1.13,0.071,-0.35,0.096). The spectral rule converges
  to the 1/m rule's best loss by 8k-11k steps. The law's out-of-domain
  test on credit-card transactions confirmed 3 of 8 predictions.
- Shen et al., "Predictable Scale: Part I, Step Law" (arXiv
  2503.04715): for dense and MoE models up to 1B parameters trained with
  AdamW, eta(N,D) = 1.79 N^-0.713 D^0.307, N and D in raw counts; its
  positive exponent on D conflicts with Bjorck et al. and with the
  Microsoft study's direction, so it is shown only as a reference.
- The measured WPT anchor: `cobaye:256-26l-c5-lr008`, the 26-layer,
  width-256 shape at 5 tokens per body parameter, 2304 updates, validation
  best at nominal lr 0.008 (loss 2.5050, against 2.5080 at 0.004 and
  2.5319 at 0.016). One seed, one schedule, one shape.
- WPT's own prior width-128 measurement: nominal lr 0.016 at 5 tokens per
  parameter and 0.008 at 20 (docs/knowledge/learning-rate.md), a halving
  for four times the tokens per parameter.

Usage:
    uv run python scripts/choose_lr.py pocket:1024
    uv run python scripts/choose_lr.py pocket:1024 --readings 1
    uv run python scripts/choose_lr.py pocket:704 --readings 2 --json
    uv run python scripts/choose_lr.py --width 1024 --depth 26 \
        --body-params 959328760 --tokens 160000000000
"""

import argparse
import json
import math
from pathlib import Path

from wpt_orders import Orders, counts

ROOT = Path(__file__).resolve().parent.parent

# WPT anchor (cobaye:256-26l-c5-lr008, 5 tokens per body parameter).
ANCHOR_WIDTH = 256
ANCHOR_STEPS = 2304
ANCHOR_BODY = 60504382
ANCHOR_TOKENS = 301989888
ANCHOR_LR = 0.008

# Tarlton (arXiv 2612.32809), table 4.
MUON_LAW = {
    "muon": {"b": -1.02, "q": 0.049, "d": 0.05, "s": 0.015},
    "spectral": {"b": -1.13, "q": 0.071, "d": -0.35, "s": 0.096},
}
# log2 of the optimal base rate at width 128 and 1,000 steps in that paper.
MUON_LOG2_AT_128_1K = -5.35

# Bjorck et al. (arXiv 2409.19913), eq. 4, N and D in billions.
BJORCK_C, BJORCK_N, BJORCK_D = 1.55e-3, 0.23, 0.32
# Step Law (arXiv 2503.04715), eq. 1 and table 2, N and D in raw counts.
STEP_LAW_C, STEP_LAW_N, STEP_LAW_D = 1.79, -0.713, 0.307
# Tokens-per-parameter exponent: published 0.32 at large scale, 0.5 measured by WPT at width 128.
TPP_BETAS = (0.32, 0.5)


def muon_term(rule: str, width: int, steps: int) -> float:
    """The part of log2(optimal base lr) that depends on width and steps, in octaves."""
    c = MUON_LAW[rule]
    t = math.log2(max(steps, 1) / 1000.0)
    m = math.log2(max(width, 1) / 128.0)
    return c["b"] * t + c["q"] * t * t + (c["d"] + c["s"] * t) * m


def estimates(width, depth, body, total, active, tokens, steps, base_width, parametrization,
              anchor_lr=ANCHOR_LR, anchor_width=ANCHOR_WIDTH, anchor_steps=ANCHOR_STEPS,
              anchor_body=ANCHOR_BODY, anchor_tokens=ANCHOR_TOKENS, anchor=True):
    """The estimates in nominal learning rate (the order's `lr` at base_width) and the hidden
    matrices' rate (after CompleteP's m^-1/2 factor), with their sources."""
    tpp = tokens / body if body else 0.0
    anchor_tpp = anchor_tokens / anchor_body
    hidden = (width / base_width) ** -0.5 if parametrization == "complete" and base_width else 1.0
    found = []

    def add(name, nominal, note, wpt_compatible=False):
        found.append({"name": name, "lr": nominal, "hidden_lr": nominal * hidden,
                      "note": note, "wpt_compatible": wpt_compatible})

    for rule in ("spectral", "muon"):
        if anchor and anchor_lr:
            # Calibrate the law's constant so that it gives the measured anchor at the anchor shape.
            a = math.log2(anchor_lr) - muon_term(rule, anchor_width, anchor_steps)
            log2_lr = a + muon_term(rule, width, steps)
            note = ("arXiv 2612.32809, CompleteP+Muon law, anchored on the WPT sweep; "
                    + ("1/sqrt(m) width rule, the rule WPT's transfer.py uses" if rule == "spectral"
                       else "1/m Muon-paper rule"))
            add("muon-completep-" + rule, 2.0 ** log2_lr, note, rule == "spectral")
        else:
            log2_lr = MUON_LOG2_AT_128_1K + muon_term(rule, width, steps)
            add("muon-completep-" + rule, 2.0 ** log2_lr,
                f"arXiv 2612.32809, CompleteP+Muon law, {rule} width rule, no anchor")
    if anchor and anchor_lr and body and anchor_body:
        for beta in TPP_BETAS:
            nominal = anchor_lr * (tpp / anchor_tpp) ** (-beta)
            add(f"tokens-per-param-beta{beta:g}", nominal,
                f"anchored WPT rate scaled by (tokens/body param)^-{beta:g}", True)
    if body:
        nominal = BJORCK_C * (body / 1e9) ** (-BJORCK_N) * (tokens / 1e9) ** (-BJORCK_D)
        add("bjorck-joint-absolute", nominal,
            "arXiv 2409.19913, C=1.55e-3, N and D in billions; AdamW GPT-3 recipe, not WPT's")
        if anchor and anchor_lr:
            nominal = anchor_lr * (body / anchor_body) ** (-BJORCK_N) * (tokens / anchor_tokens) ** (-BJORCK_D)
            add("bjorck-joint-anchored", nominal,
                "arXiv 2409.19913 exponents N^-0.23 D^-0.32, anchored on the WPT sweep; "
                "do not combine with CompleteP width scaling")
            nominal = anchor_lr * (tokens / anchor_tokens) ** (-BJORCK_D)
            add("tokens-only-D-0.32", nominal,
                "D^-0.32 only, anchored on the WPT sweep; no width factor")
    if body:
        nominal = STEP_LAW_C * body ** STEP_LAW_N * tokens ** STEP_LAW_D
        add("step-law-absolute", nominal,
            "arXiv 2503.04715, 1.79 N^-0.713 D^0.307, AdamW dense/MoE; its +0.307 on D "
            "conflicts with the other laws")
    return found


def order_info(name: str, readings: int | None = None) -> dict:
    """Shape and training length of a WPT order name, from its family."""
    orders = Orders(ROOT)
    order = orders.model_order(name)
    model = order["model"]
    vocab = order["data"]["vocabulary"]["size"]
    body, total = counts.parameters(model, vocab)
    active = counts.active_parameters(model)
    settings = order["steps"][0]["settings"]
    r = settings.get("readings", 1) if readings is None else readings
    tokens = settings["prefix_tokens"] * r
    steps = max(1, round(tokens / settings["tokens_per_update"]))
    return {
        "order": name,
        "width": model["d_model"],
        "depth": len(counts.layer_kinds(model)),
        "body": body,
        "total": total,
        "active": active,
        "tokens": tokens,
        "steps": steps,
        "readings": r,
        "tokens_per_update": settings["tokens_per_update"],
        "base_width": model.get("base_width") or model["d_model"],
        "parametrization": model.get("parametrization", "standard"),
    }


def report(info: dict, values: list[dict]) -> str:
    lines = [f"{info.get('order', 'shape')}: d={info['width']}, L={info['depth']}, "
             f"corps {info['body']:,} params, total {info['total']:,}, actifs {info['active']:,}"]
    lines.append(f"  {info['tokens'] / 1e9:.1f}B tokens lus ({info['readings']} lecture"
                 + ("s" if info['readings'] > 1 else "") + f"), {info['steps']:,} updates, "
                 f"{info['tokens'] / info['body']:.1f} tokens par paramètre du corps, "
                 f"lr de base à largeur {info['base_width']}")
    lines.append("  estimation du lr nominal (et du taux des matrices cachées après CompleteP) :")
    for one in values:
        lines.append(f"    {one['name']:28s} {one['lr']:.6f}  (cachées {one['hidden_lr']:.6f})  {one['note']}")
    compatible = [one["lr"] for one in values if one["wpt_compatible"]]
    if compatible:
        lo, hi = min(compatible), max(compatible)
        center = math.exp(sum(math.log(x) for x in compatible) / len(compatible))
        lines.append(f"  estimations compatibles avec CompleteP : {lo:.6f} à {hi:.6f}, centre géométrique "
                     f"{center:.6f}")
        grid = [center * f for f in (0.5, 2 ** -0.5, 1.0, 2 ** 0.5, 2.0)]
        lines.append("  grille de sweep suggérée : " + ", ".join(f"{x:.6f}" for x in grid))
    lines.append("  les lois divergent d'un facteur 2 à 4 et aucune n'est calibrée pour la forme, "
                 "l'optimiseur, le MoE et le schedule de WPT : vérifier près du centre.")
    return "\n".join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("order", nargs="?", help="ordre WPT, par exemple pocket:1024")
    parser.add_argument("--width", type=int)
    parser.add_argument("--depth", type=int, default=0)
    parser.add_argument("--body-params", type=int)
    parser.add_argument("--tokens", type=int)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--readings", type=int, choices=(1, 2))
    parser.add_argument("--base-width", type=int)
    parser.add_argument("--parametrization", default="complete")
    parser.add_argument("--anchor-lr", type=float, default=ANCHOR_LR,
                        help="lr mesuré au point d'ancrage (0 : aucune ancre)")
    parser.add_argument("--anchor-width", type=int, default=ANCHOR_WIDTH)
    parser.add_argument("--anchor-steps", type=int, default=ANCHOR_STEPS)
    parser.add_argument("--anchor-body", type=int, default=ANCHOR_BODY)
    parser.add_argument("--anchor-tokens", type=int, default=ANCHOR_TOKENS)
    parser.add_argument("--json", action="store_true", help="sortie JSON")
    args = parser.parse_args(argv)
    if args.order:
        info = order_info(args.order, args.readings)
        if any(getattr(args, name) is not None for name in ("width", "body_params", "tokens", "steps", "base_width")):
            parser.error("give an ORDER or the numeric shape, not both")
    else:
        if not (args.width and args.body_params and args.tokens):
            parser.error("give ORDER, or --width, --body-params and --tokens")
        steps = args.steps or round(args.tokens / 131072)
        info = {"width": args.width, "depth": args.depth, "body": args.body_params, "total": args.body_params,
                "active": 0, "tokens": args.tokens, "steps": steps, "readings": 1,
                "base_width": args.base_width or args.width, "parametrization": args.parametrization}
    values = estimates(info["width"], info["depth"], info["body"], info["total"], info["active"], info["tokens"],
                       info["steps"], info["base_width"], info["parametrization"], anchor_lr=args.anchor_lr,
                       anchor_width=args.anchor_width, anchor_steps=args.anchor_steps,
                       anchor_body=args.anchor_body, anchor_tokens=args.anchor_tokens, anchor=args.anchor_lr > 0)
    if args.json:
        print(json.dumps({"input": info, "estimates": values}, indent=2))
    else:
        print(report(info, values))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
