---
name: wpt-training-run
description: How to start a WPT training run so it survives a closed terminal or SSH session and keeps its log. Use it before running wpt train (or any long `wpt` subcommand such as a large build or evaluation) on Windows, Linux or macOS, locally or over SSH, and when a run must be followed, stopped or resumed.
---

# Starting a training run

Read the `wpt` skill first for the commands and their options. This skill
is how a run is started and looked after.

## Before the run

- The order's vocabulary and corpus are on the dock: `uv run wpt
  build-resources ORDER` asks the freight for both and prints their
  delivery notes.
- PyTorch is installed for this machine's GPU: a plain `uv sync` removes
  it, `uv run scripts/setup.py` puts it back.
- The model folder (`--out`, under `runs/`, which git ignores) is new, or
  holds a checkpoint to resume.

## Always start it detached

A program started from a terminal or an SSH session ends when the session
closes, and its output is lost. Start every run, and every command that
takes more than a few minutes, through the detach script of the machine,
from the repository folder:

| System | Command |
| --- | --- |
| Windows (PowerShell) | `.\scripts\detach.ps1 uv run wpt train ORDER [CORPUS_ID] --out runs/NAME [options]` |
| Linux, macOS | `scripts/detach.sh uv run wpt train ORDER [CORPUS_ID] --out runs/NAME [options]` |

Without a corpus id, `wpt train` reads the corpus delivery whose key the
order gives; `uv run freight deliveries` lists the deliveries the dock
holds, and `uv run wpt list` the corpora the depot built before the
freight.

On a Windows machine, use the Windows row from PowerShell, never a WSL
shell (the `wpt` skill, "Setting up a machine").

Both run the command outside the session, write everything it prints to
`runs/logs/<date-time>.log` (UTF-8, line by line), and print the process
id with how to follow and stop it:

| | Windows | Linux, macOS |
| --- | --- | --- |
| follow | `Get-Content -Wait 'runs\logs\<file>.log'` | `tail -f 'runs/logs/<file>.log'` |
| stop | `taskkill /T /F /PID <id>` | `kill <id>` |

`kill <id>` lets the run finish its step and write a checkpoint before it
exits (code 130). `taskkill /F` ends it at once: the steps since the last
checkpoint (every `--checkpoint-every` steps) are lost.

Inside a container (Docker, RunPod) whose main process's output accepts
writes (`/proc/1/fd/1`), `scripts/detach.sh` also copies the log's lines to
that output as they are written and until the run ends, so the provider's
console shows the run; it prints `console: the log also goes to the
container's log` then. Elsewhere it does nothing more.

Over SSH, start the run with the script, end the SSH command, and read the
log in later commands; never keep a run attached to the connection.

## While it runs

Read the log to report progress: each evaluation line gives the step, the
training and validation loss, and the time. The run ends with
`saved runs/NAME` followed by a sample of generated text. A process that is
gone without that line has failed: the end of the log says why.

On a CUDA GPU, the log's line that starts with `memory:` gives the cap on
PyTorch's memory (docs/machines.md, "The GPU's own memory"). When updates
turn many times slower on Windows and the GPU shows its memory full,
report it with that line: an out-of-memory error is expected there, never
a slowdown.

## After a crash or a stop

A crash restarts every process on its own, up to `--max-restarts` times
(default 3), from the last checkpoint; the log says `starting every process
again`. A refusal (exit code 2: missing corpus, other settings than the
checkpoint's) is never restarted.

After a stop, or once the restarts are used up, the same command with
`--resume` continues from `runs/NAME/checkpoint/`, started the same
detached way. Without `--resume`, a leftover checkpoint stops the run, so
an unfinished run is never overwritten by mistake.

## Long windows

An order's stages grow the window (docs/training.md, "Stages"). Without
`--micro-batch` and `--segment`, each stage chooses its windows per pass
and, when one window does not fit the GPU, its segments, with
`--recompute` or `--no-recompute` too (docs/training.md, "Recomputing
layers"). Otherwise a stage whose window does not fit the GPU, even with
`--recompute --micro-batch 1`, needs one of these options, which change
nothing in the training (docs/training.md, "Long windows"):

- one GPU: `--segment N`, with N a multiple of 128 that fits (the memory
  of an N-token window, plus what the segments hand on: for
  `coherent:512`, about 44 KiB per token of the whole window with N =
  1024, 34 KiB with 2048 and 28 KiB with 4096; docs/training.md, "Long
  windows", gives the rule for another shape), up to twice the time;
- several GPUs: `--strategy split` with `--processes N`, each
  window's length a multiple of 128 times the number of processes;
- several GPUs whose slices still do not fit: `--strategy split` with
  `--segment N`, each process training its slice in segments of N.

Any of them may be added or changed when resuming.

## A run over several machines

With `--run NAME`, the checkpoint is kept on the dock (`DOCK`)
instead of the model folder: any machine using the same dock continues
the run with the same command plus `--run NAME --resume`. Use it when a run
may move to another machine.

The GPUs may be on another machine than the dock: start a gpu worker
there (`docker compose -f compose.yaml -f compose.nvidia.yaml up` with the files of `deploy/gpu-worker/` and `wpt_worker/` and `wic_utils/` copied beside them, or `compose.amd.yaml`) and give its
key to `wpt train` as `WPT_GPU_WORKERS` (docs/machines.md). The run is
started, followed, stopped and resumed on the manager's machine, as above.
