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

## Several runs in a row go through the queue

Runs that follow one another are given to the queue
(`scripts/run_queue.py`), itself started detached like any long job. Nobody
is there to notice a run that hangs, and the machine behind it computes
nothing for as long as it hangs, so the queue watches each run's log. It
stops a run whose log has gone silent, kills one that ignores the stop, and
goes on to the next, so a run that hangs costs the others a bounded wait.

The queue guards on silence only. Stopping a run because its result looks
bad stays a decision of whoever reads the results.

Add the next runs at the end of the queue's file while it runs, so that it
never ends for lack of a command. Its record says how each run ended. A run
it stopped or killed has failed like any other, and the end of its log says
where it went silent.

To test a line of runs, ask what happens to the second one when the first
never ends. If it waits, the runs are not in the queue.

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
