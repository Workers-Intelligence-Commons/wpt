---
name: wpt-long-jobs
description: Use before starting a training run or any `wpt` command that takes more than a few minutes, on any system, locally or over SSH, and when such a run or command must be followed, stopped or resumed.
---

# Long jobs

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

## Everything it taught is written down

After a job, write down what it taught (skill `wpt-knowledge`), even when
nobody asked: what it cost, what surprised, what failed and why. A job
whose lessons are not written is paid for again by the next one.
