---
name: wpt-training-run
description: Use before starting a training run or any `wpt` command that takes more than a few minutes, on any system, locally or over SSH, and when a run must be followed, stopped or resumed.
---

# Starting a training run

## Before the run

- The order's vocabulary and corpus are on the dock (`wpt build-resources`).
- The model folder is new, or holds the checkpoint to resume.

## Always start it detached

A program started from a terminal or an SSH session ends when the session
closes, and its output is lost. Start every run, and every command that
takes more than a few minutes, through the machine's detach script from
the repository folder: `scripts/detach.sh` on Linux and macOS,
`scripts\detach.ps1` on Windows. It writes the output to a log and says how
to follow and stop the run.

Over SSH, start the run with the script, end the SSH command, and read the
log in later commands. Never keep a run attached to the connection.

## While it runs

Report progress from the log. A run that ended well prints `saved` and the
model folder. A process that is gone without that line has failed: the end
of the log says why.

## Stopping and resuming

Stop a run the way that lets it save first (`kill`, not `kill -9` or
`taskkill /F`): the run finishes its update and writes a checkpoint.

After a stop or a crash, the same command with `--resume` continues from
the checkpoint, started detached the same way. When the run may move to
another machine, give it `--run NAME`, so its checkpoint is kept on the
dock and any machine can resume it.
