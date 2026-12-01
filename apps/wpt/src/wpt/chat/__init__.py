"""Continue text with a trained model, or chat with one trained on conversations.

You type some text and press Enter; the model continues it until it ends the
document or reaches the length limit. There are no roles and no history: a
model trained on text only continues text. An empty line quits, and so does
the end of the input (a pipe or a file that is read to its end, Ctrl+D or
Ctrl+Z); a byte order mark that starts the input is not part of the first
text. The model writes
through its generation cache (wpt_inference), so text and conversations
may grow past its block_size. It writes by speculative decoding with the
folder's drafter (drafter/), the same text faster: a model and its
drafter are one unit, and a folder whose drafter is missing or was
trained against other weights is refused (wpt_model.load_model). The
scheduler's pass times are measured once, when the model is loaded;
--scheduler-costs RECORD_FOLDER reads instead those a run recorded
(scheduler-costs.json in that record folder of the dock DOCK
names, environment or .env), refused when they were measured on another
setup (the model's config, the drafter's block, the device). A folder
that wpt train --no-drafter saved has no drafter and says so: the model
writes alone, slower, the start line says so, and --scheduler-costs is
refused.

--kernels FORM (WPT_KERNELS: tilelang, triton or pytorch) names what computes
the model's attention on the GPU, as for wpt train (docs/model.md,
"Attention"); a form that cannot work here stops the command before the
model loads.

--chat talks to a model trained on conversations (the answer-as-assistant
step, docs/training.md; docs/chat-format.md):
each line you type is a user message, the conversation so far goes through
the chat format (wpt_formats.render), and the model writes the assistant's
message until <|im_end|>, at the reasoning level --effort names (a number from 0
to 100, rounded to a step of 5; default 50), which each of its messages
keeps. Its thinking and tool calls are shown with their tags; tool calls are
not run.

--about prints the model folder's NOTICE: the licenses of the weights and of
generated text, and the texts the model learned from.
"""

import argparse
import io
import os
import sys
from pathlib import Path

from wpt_inference import COSTS_FILE, costs_setup, measure_costs, next_message, replayed_costs, sample_tokens
from wpt_model import TokenizerMismatch, check_drafter, load_drafter, load_model, load_tokenizer
from wpt_model.kernels import FORMS, KernelUnavailable, kernels, named_form
from wpt_model.notice import LICENSE, NOTICE_NAME, OUTPUT_LICENSE, REPOSITORY
from dock import api as dock_api
from dock.api import DockError
from wpt_formats import DEFAULT_EFFORT, level, read, show
from wpt_tokenizer import Tokenizer
from wpt_utils.device import describe, select_device
from wic_utils.lines import say

MAX_NEW_TOKENS = 200


def continue_text(model, tokenizer, text, max_new_tokens=MAX_NEW_TOKENS, drafter=None, costs=None) -> str:
    """The model's continuation of text, stopping at the end-of-document
    token; with drafter, written by speculative decoding (costs: the
    scheduler's pass times, wpt_inference.measure_costs)."""
    ids = [Tokenizer.END] + tokenizer.encode(text.encode())  # END: a document starts here
    generated = []
    for next_id in sample_tokens(model, ids, max_new_tokens=max_new_tokens, drafter=drafter, costs=costs):
        if next_id == Tokenizer.END:
            break
        generated.append(next_id)
    return tokenizer.decode(generated).decode("utf-8", errors="replace")


def answer(model, tokenizer, conversation, max_new_tokens=MAX_NEW_TOKENS, drafter=None, costs=None,
           effort=DEFAULT_EFFORT) -> tuple[list[dict], str]:
    """The assistant's next message, written at the reasoning level effort:
    its blocks, and its text with tags shown; drafter and costs as
    continue_text's."""
    generated = next_message(model, tokenizer, conversation, max_new_tokens=max_new_tokens, effort=effort,
                             drafter=drafter, costs=costs)
    return read(tokenizer, generated, conversation.get("tools"))["content"], show(tokenizer, generated)


def ask(prompt: str) -> str:
    """The next line typed or piped in; "" (the empty line that quits) when
    the input has ended."""
    try:
        return input(prompt)
    except EOFError:
        return ""


def licenses_line(folder) -> str:
    """What the start line says about licenses, and where the notices are."""
    notice = Path(folder) / NOTICE_NAME
    where = (f"the texts it learned from and their notices: {notice} (wpt chat --about)" if notice.exists() else
             f"this folder has no {NOTICE_NAME}; notices: {REPOSITORY}")
    return f"generated text: {OUTPUT_LICENSE}; weights: {LICENSE}; {where}"


def about(folder) -> str:
    notice = Path(folder) / NOTICE_NAME
    if notice.exists():
        return notice.read_text(encoding="utf-8")
    return (f"{folder} has no {NOTICE_NAME} (wpt train writes one). WPT weights are {LICENSE} and the text they "
            f"generate is {OUTPUT_LICENSE}; the notices are at {REPOSITORY}\n")


def main(argv=None):
    # notices and generated text can hold any character; Windows pipes default to a narrower code page;
    # utf-8-sig drops the byte order mark that PowerShell puts first on a file it pipes in
    for stream, encoding in ((sys.stdout, "utf-8"), (sys.stdin, "utf-8-sig")):
        if isinstance(stream, io.TextIOWrapper):  # not when a caller replaced it (a test, a host program)
            stream.reconfigure(encoding=encoding)
    parser = argparse.ArgumentParser(prog="wpt chat", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model", nargs="?", default="runs/default", help="model folder (default: runs/default)")
    parser.add_argument("--max-new-tokens", type=int, default=MAX_NEW_TOKENS, help="length limit of each continuation")
    parser.add_argument("--chat", action="store_true", help="chat with a model trained on conversations (roles and history)")
    parser.add_argument("--effort", type=float, default=DEFAULT_EFFORT,
                        help=f"with --chat: the reasoning level of each answer, 0 to 100 (default {DEFAULT_EFFORT})")
    parser.add_argument("--about", action="store_true", help="print the model's licenses and the texts it learned from, then quit")
    parser.add_argument("--scheduler-costs", metavar="RECORD_FOLDER",
                        help="read the drafter scheduler's pass times that a run recorded on the same setup: the name "
                             f"of its record folder on the dock, which holds {COSTS_FILE} (default: measure them)")
    try:
        default = named_form(os.environ["WPT_KERNELS"]) if "WPT_KERNELS" in os.environ else None
    except argparse.ArgumentTypeError as error:
        parser.error(f"WPT_KERNELS={os.environ['WPT_KERNELS']!r}: {error}")
    parser.add_argument("--kernels", type=named_form, default=default, metavar="FORM",
                        help=f"what computes the attention on the GPU: {', '.join(FORMS)}; one that cannot work "
                             "here stops the command (WPT_KERNELS; default: the first kernels installed for the "
                             "GPU, else pytorch)")
    args = parser.parse_args(argv)
    if args.about:
        print(about(args.model), end="")
        return

    device = select_device()
    if device.type == "cuda" or args.kernels:  # decided once, before the model loads (docs/model.md, "Attention")
        try:
            kernels(device, args.kernels)
        except KernelUnavailable as error:
            sys.exit(f"KernelUnavailable: {error}")
    try:
        tokenizer = Tokenizer.from_bytes(load_tokenizer(args.model))
        model = load_model(args.model, device)  # refuses a folder whose drafter is missing or of other weights
        drafter = load_drafter(args.model, device) if check_drafter(args.model) else None  # None: --no-drafter
    # ValueError: a vocabulary of another tokenizer version, or a DrafterMismatch
    except (TokenizerMismatch, ValueError) as error:
        sys.exit(f"{type(error).__name__}: {error}")
    if model.config.loop_kv:  # the form decided must compute its passes after the first (docs/model.md, "Loop KV")
        try:
            kernels(device, loop_kv=True)
        except KernelUnavailable as error:
            sys.exit(f"KernelUnavailable: {error}")
    model.eval()
    if drafter is None:
        if args.scheduler_costs:
            sys.exit(f"--scheduler-costs: {args.model} was saved without a drafter (wpt train --no-drafter), so no "
                     "drafts are scheduled")
        costs = None
    elif args.scheduler_costs:  # a run's recorded pass times, on this setup only
        try:
            env_file = Path.cwd() / ".env"
            dock = dock_api.url(env_file)
            recorded = dock_api.read_record(dock, args.scheduler_costs, COSTS_FILE)
            costs = replayed_costs(recorded, costs_setup(model.config, 1, drafter.block, device))
        except (DockError, ValueError) as error:
            sys.exit(f"{type(error).__name__}: {error}")
    else:
        costs = measure_costs(model, 1, drafter.block)  # this machine's pass times, once
    what = "type a message" if args.chat else "type text to continue"
    drafting = ("with its drafter" if drafter is not None else
                "without a drafter, saved by wpt train --no-drafter: it writes alone, slower")
    say(f"model loaded ({tokenizer.vocab_size} tokens, {drafting}) on {describe(device)}. {what}, "
        "an empty line or the end of the input quits.")
    say(licenses_line(args.model))
    conversation = {"messages": []}  # docs/chat-format.md
    while args.chat:
        text = ask("you> ")
        if not text:
            return
        conversation["messages"].append({"role": "user", "content": [{"type": "text", "text": text}]})
        effort = level(args.effort)
        blocks, shown = answer(model, tokenizer, conversation, args.max_new_tokens, drafter, costs, effort)
        print(f"wpt> {shown}")
        if blocks:
            conversation["messages"].append({"role": "assistant", "effort": effort, "content": blocks})
    while True:
        text = ask("> ")
        if not text:
            break
        print(text + continue_text(model, tokenizer, text, args.max_new_tokens, drafter, costs))
