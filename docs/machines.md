# Machines for training

A training run has three roles, which may share one machine or each have
their own:

- the **wpt manager**: the machine that runs `wpt train` (or `wpt manager`,
  below). It holds the dock and its credentials, the tokenizer, the run's
  record, the checkpoint and the model folder, and it plays every agentic
  attempt;
- a **gpu worker**: a process that does only the GPU work of the training,
  for one manager at a time (`packages/wpt-worker`);
- the **sandboxes**: the Docker containers agentic attempts run in.

## One code path

`wpt train` always trains through gpu workers. `WPT_GPU_WORKERS` lists
their keys, one gpu worker per machine. With none, `wpt train` starts a
local worker on its own machine (`python -m wpt_worker --local`), reached
over the same link: the training runs the same way on one machine and on
several. A local worker ends with its manager, and its folder is
`WPT_WORKER_FOLDER` when set, else a temporary folder it removes.

## The gpu worker

The worker deals only in token ids: its job cannot import the tokenizer,
so nothing on it turns text into tokens or back. The manager encodes and
decodes, and sends the stop tokens the job needs.

Started with `python -m wpt_worker` (`deploy/gpu-worker/compose.yaml`; see
"Starting a gpu worker by hand"), it makes its own certificate, kept in its folder
so the certificate stays the same from one start to the next, and prints
its key, after the time and level every printed line starts with
([observability.md](observability.md), "Printed lines"):

```
wpt-worker://TOKEN@HOST:PORT#PIN
```

With `WPT_WORKER_PLACE` and `WPT_WORKER_PRIVATE` set (a rented cluster's
machines get them), the key also carries `?place=NAME&private=ADDRESS`
before the pin ("Several machines").

`TOKEN` is its secret token (`WPT_WORKER_TOKEN`, else a new one at each
start), and `PIN` is its certificate's sha256. A token set in
`WPT_WORKER_TOKEN` is printed as its first 4 characters and stars, never
whole. Give the key to the manager in `WPT_GPU_WORKERS`, with `HOST` the
address the manager reaches the worker at. The manager talks to it over
TLS and accepts only the pinned certificate. Its first frame carries the
token, and the worker closes any connection whose first frame does not.
One manager at a time: a second one is refused while the first is
connected.

A worker with no manager for `WPT_WORKER_WAIT` seconds (default 3600, 1
hour) ends. Its container then stays down, and a rented machine is given
back.

Every value that crosses the link is a JSON header and a body of bytes, so
neither side ever runs what the other sends.

### Starting a gpu worker by hand

`deploy/gpu-worker/compose.yaml` starts a worker on any machine with
Docker. The worker's server files are three things the person copies from the
repository to the machine, beside the Compose file: `start.sh`
(`deploy/gpu-worker/`), the folder `wpt_worker`
(`packages/wpt-worker/src/`) and the folder `wic_utils`
(`packages/wic-utils/src/`), for the form of its printed lines. Compose mounts
them read-only from there into the container. Without `wpt_worker` or
`wic_utils`, `start.sh` says so and exits with code 2. There is no mount of a
checkout: the libraries the jobs need come from the manager's checkout, which
the manager sends (below).

The main file asks for no GPU and installs the CPU build of PyTorch. A GPU
kind adds a small file of its own, by the command or by a setting:

```sh
docker compose -f compose.yaml -f compose.nvidia.yaml up   # NVIDIA, CUDA build
docker compose -f compose.yaml -f compose.amd.yaml up      # AMD, ROCm build
COMPOSE_FILE=compose.yaml:compose.nvidia.yaml              # the same, in the environment or in a .env beside them
```

`compose.nvidia.yaml` reserves every NVIDIA GPU. `compose.amd.yaml` gives
the container `/dev/kfd` and `/dev/dri` and the `video` group. Each sets
`WPT_WORKER_TORCH`. The worker's own settings are `WPT_WORKER_TOKEN`,
`WPT_WORKER_PORT` (default 8470), `WPT_WORKER_ADDRESS` (default
`0.0.0.0`) and `WPT_WORKER_WAIT`.

## The checkout

At the start, the manager sends the worker its own checkout: every file
git tracks and every file it does not ignore, as the working tree holds it
(uncommitted changes included), without `data/`. The job runs from that
checkout, so the worker always runs the manager's code. With
`WPT_WORKER_INSTALL=1` (its container sets it), the worker installs the
libraries the checkout's `uv.lock` names, with the PyTorch build
`WPT_WORKER_TORCH` names (`cuda`, `rocm`, `xpu` or `cpu`), into its own
folder, for Python 3.14. The container's own Python and PyTorch are not
used.

A step's fingerprint holds the code it trains with, as the manager finds
it (`wic_utils.programs.code`: the commit of its checkout and a hash of
its uncommitted changes), since the worker runs that checkout; it holds
no version number. So a local and a remote worker give the same
fingerprints for the same order. The worker gives its libraries'
versions (`torch`, `numpy`, `pyarrow`) for the model's provenance only.

## The data path

The worker never holds the dock's settings or credentials: a local worker
gets the manager's environment without `DOCK` and the dock's keys
(`DOCK_*`). Everything
the job reads, the manager sends:

- the files of the run's corpus and of the states it starts from,
  checked against their sha256 when they arrive, and no other file. The
  job asks for those of its first step from its start, on a thread of its
  own, while it checks its kernels, starts the model and probes the GPU's
  memory (`Step.prepare`): for text windows, it copies the token files
  and builds the step's file of their tokens, which the step's first
  windows wait for;
- the files of the order's steps and strategy that live outside the
  repository.

Everything the job writes goes back to the manager:

- each line it prints (`update N | train loss ...` of a training run, for
  one), which the manager prints on its own output, in the order the job
  wrote them. A worker that is not the manager's local one (a rented
  machine's container, or one started by hand) also writes each line on its
  own standard output or standard error, so the provider's console and
  `docker logs` show them; a failure to write there never stops the job or
  the lines sent to the manager. The local worker `wpt train` starts does not
  echo them, as the manager already prints them;
- each line of the run's record, which goes to the manager's dock before
  the job's call returns; the job's flushes are that dock's, so on S3 the
  lines it holds back are sent when the job's flush returns
  ([observability.md](observability.md));
- the checkpoints, as `WPT_LINK_CHECKPOINTS` says (below);
- each step's end, which the manager keeps as the step's result;
- the drafter (none with `--no-drafter`) and the sample's token ids, from
  which the manager writes the model folder.

An environment that needs the manager, such as `agent-tasks`, which plays
attempts in sandboxes, has a part on the manager that the job calls; that
part asks the model on the worker to write tokens.

## The GPU's own memory

A training or evaluation job on a CUDA device caps PyTorch's allocator
at what the GPU has free when the job starts, plus what PyTorch already
holds on it (`wpt_utils.device.keep_to_gpu_memory`), and logs the cap in
one line that starts with `memory:`. An allocation past the cap raises an
out-of-memory error. Without the cap, the NVIDIA driver on Windows (its
"CUDA sysmem fallback") lets the allocation go on into the machine's
memory, about 50 times slower, and raises nothing. The allocator checks
the cap against what it holds before it asks the driver for more
memory, so the driver's fallback never sees an allocation past it. Where
the driver has no fallback, the cap stops what the driver would refuse
anyway. What other processes and the CUDA context hold stays outside
the cap. Memory taken outside PyTorch's allocator, by a library that asks
the driver itself, is not capped.

The measure each stage of text windows makes of the memory reads the cap
as the limit ([training.md](training.md), "Recomputing layers"), and the
pass it chooses is tried once, so a pass that does not fit gives way to a
smaller one before the stage starts. A pass that still runs out of
memory later, such as a compiled pass whose recorded CUDA graphs hold more
than the uncompiled trial ([training.md](training.md), "Compiling the
passes"), crashes the job's processes, which start again from the last
checkpoint as after any crash.

Whether the cap holds under a given PyTorch and driver depends on them,
not on WPT's code: `uv run packages/wpt-utils/tests/check_memory_cap.py`
checks it by hand on a machine with a CUDA GPU.

## The compile cache

Before training, a job compiles: Triton compiles the attention's kernels
and times their tile sizes (its autotuner), and `torch.compile` turns
each pass over whole windows into kernels of its own and tunes some of
them ([training.md](training.md), "Compiling the passes"). Both keep what
they made in a cache on disk, which a later process reads instead of
compiling and timing again. The dock keeps those caches from one run to
the next, so a newly rented machine starts with them
(`wpt_worker.compile_cache` on the worker, `wpt.train.compile_cache` on
the manager).

A training job points Triton's cache (`TRITON_CACHE_DIR`) and inductor's
(`TORCHINDUCTOR_CACHE_DIR`) at `compile-cache/triton` and
`compile-cache/inductor` in the worker's folder, whatever its environment
held, so the files it sends are those it made. Before its first kernel,
its first process on the
machine describes the machine and asks the manager for what the dock keeps
under that description's key. The manager offers the archives it finds
under `cache/compile/<key>/`, and the job adds each file it lacks to its
folders, each written whole before it takes its name. From then on, a
thread of that process looks at the folders every 10 seconds: once files
were added and none was added for 30 seconds, as once the first passes
of a stage have compiled, it sends them as one tar archive while the GPU
trains on, and the manager keeps it there as `<its sha256>.tar`. When the
job ends, however it ends, it sends what is left. A machine lost in the
middle of a run has thus kept what it compiled up to its last quiet
moment. On the RTX 5080 laptop GPU, the short run below sent three
archives, during its first and second stages and at its end, in the same
time as one archive at its end. The worker never reaches the dock itself.
The local worker's folder is temporary unless
`WPT_WORKER_FOLDER` names one, so a run on the manager's own machine also
starts from what the dock keeps.

The key is the GPU's name followed by the first 16 characters of the
sha256 of everything a cache depends on: the GPU's name, its compute
capability (and its architecture's name on AMD), the versions of
PyTorch, of its CUDA or ROCm, of Triton and of Python, the Python
implementation, the system and the processor. Triton and inductor name
every file of their caches by what made it (the kernel's source, the
compiler and library versions, the device, the tuning's key), so a
file is only ever read where it is right. The key keeps one folder's
files to the machines that can use them. A run that reads the cache
runs the kernels and tile sizes the run that wrote it chose. Those are
the ones a start without the cache would choose, except where timing
the configs on this machine would rank them otherwise, which changes
only the rounding.

On an RTX 5080 laptop GPU, a short run of pocket:256 through windows of
128, 512 and 1,024 tokens took 422 seconds with no cache and 209 to 239
with the dock's: the kernels' check went from 49 to 10 seconds, the first
updates of the stages of 512 tokens from 102 to about 38 seconds, and
fetching and unpacking the cache took about 16 seconds. Its key then held
one archive of 49 MB on the dock (7,422 files). Two runs from the same
cache are not the same to the bit on that GPU, as two runs without it are
not (the FP32 atomic additions of [model.md](model.md), "Attention"), and
their losses differ as much as those of a run without the cache.

A cache that is missing, partial or damaged never stops a run. A failure
of the link, of the dock or of an archive is one warning in the log, and
the job compiles what it lacks. An archive whose bytes do not match its
name is removed from the dock.

What the dock holds stays bounded:

- one key's folder holds its archives and `about.json` (the
  description, and when a run last read it);
- once a key holds 32 archives, the next run sends its whole cache as one
  archive, which replaces those it read;
- a key whose archives take more than 2 GiB on the dock is emptied by the
  next run that reads it, which compiles everything and keeps what it
  made;
- a key no run read for 30 days is removed by the next run that reads
  another key.

`cache/compile/` can also be removed by hand at any time: the next run of
each machine compiles again and fills it. `wpt train --no-compile-cache`
(`WPT_COMPILE_CACHE=0`, in the environment or `.env`, which `wpt manager`
passes on) turns the cache off for a run: the job compiles everything in its
own folders, as it would with an empty dock, and sends nothing. The
training is the same.

## Checkpoints

The job writes every checkpoint on the worker's disk, where a restart of
its processes reads it. A checkpoint, like every state the link carries, is
a safetensors file: the tensors are stored by name, and the rest of the
state (the optimizer's lists and numbers, a step's counters) is a layout in
the file's own metadata as JSON, with a layout of its own for the optimizer
state. No pickle is read from the link or from a file the link carried.
`WPT_LINK_CHECKPOINTS` says which ones come back to the manager:

- `step-ends` (the default): only each step's last checkpoint, sent with
  the step's end;
- `every`: each one as it is written.

A checkpoint that comes back is the run's checkpoint on the manager, in the
model folder or, with `--run`, on the dock ([training.md](training.md),
"Checkpoints and resuming"). With `step-ends`, a checkpoint written inside
a step stays on the worker, and `--resume` on the manager starts a step
that crashed or failed over. A stop is the exception: whatever
`WPT_LINK_CHECKPOINTS` says, the checkpoint a stop saves comes back before
the job ends. Each job keeps its checkpoints in a folder of the
worker named after the run's record folder, and the first start of a job
removes the folders earlier runs left there.

## Several machines

A run on several machines has one gpu worker per machine, each running
`--processes` processes, and every worker's processes train as one synced
run: each update waits for the gradients of every process. How the
workers exchange them depends on where they are:

- in one place (a home network, one provider's cluster), they meet through
  NCCL at full speed (gloo on the CPU), at gpu worker 0's private address,
  on the port after its own. A worker joins only peers at a private
  address, since NCCL's ports have no password, and nothing is added on
  top of the network. Each worker refuses a meeting address or a private
  address of its own that is not private, and keeps NCCL's and gloo's
  traffic to the network interface that has its own private address. The
  worker's container uses its machine's own network for that;
- across places, NCCL's ports never cross the public internet. Each
  machine's processes meet on that machine only, and the machines'
  gradients go directly between the gpu workers over their TLS links,
  through each worker's own port: gpu worker 0's job adds every machine's
  gradients up and sends the sum back. The other workers' jobs reach it
  with its pinned certificate and a secret the manager makes for the run;
  worker 0's own token never leaves the manager. What crosses is JSON and
  tensors' bytes, never pickle. This is the
  same math as one machine with as many processes, and GPUs wait for the
  slowest link. Only `--strategy ddp` runs that way.

A key may say where its worker is: `?place=NAME` and `&private=ADDRESS`,
before `#PIN`. Workers whose keys all give the same place are in one
place, and meet at worker 0's private address (else its address). Keys
that give no place are in one place when every address is private.
Otherwise the workers are in different places. Worker 0's meeting
address may be this machine's own (`127.0.0.1`) only when every worker's
is: the others would reach themselves there, so the run is refused.

Every link and every connection between workers notices a machine that
is gone without closing its connections (power cut, network cut) within
about 90 seconds, through TCP's own checks: its link breaks, and the
worker is lost.

A crashed process restarts the job's processes on one machine only. On
several machines, a crash ends the job on every worker, and `wpt train`
exits with code 5. The manager resumes the run from the last checkpoint
like a lost worker ("A lost gpu worker").

## Rented gpu workers

`wpt manager` rents its gpu workers itself when `WPT_GPU_WORKERS` is a
number: how many to rent. A provider is one small interface of ours, with
four operations: rent machines running gpu workers, give their addresses,
stop them, and say what they cost (`apps/wpt/src/wpt/manager/rental.py`). SkyPilot
(Apache-2.0, its `sky` command, in the manager's image) is one
implementation, from `deploy/gpu-worker/skypilot.yaml`. It starts the
worker with SkyPilot's own file mounts, which copy `start.sh`, `wpt_worker`
and `wic_utils` onto the machine. Code of our own for a provider SkyPilot
lacks or handles badly is another implementation of the same interface.

Several workers at one provider are rented as one cluster in one request,
when the provider supports it (SkyPilot does: `--num-nodes`). A cluster is
one place, named after the rental. Each node's `start.sh` computes the
node's private address from the cluster's address list and its rank, gives
it to the worker (`WPT_WORKER_PRIVATE`, with `WPT_WORKER_PLACE`) and prints
it, so the keys the manager holds carry `place` and `private`, and the
workers meet through NCCL at worker 0's private address. The cluster shares
one token, and is one rental: a lost worker replaces the whole cluster. A
provider that cannot rent a cluster is asked once per worker, and those
workers are in different places.

SkyPilot gets only its own provider keys: the shell's basics, the names of
the clouds it supports (`RUNPOD_`, `LAMBDA_`, `GOOGLE_` and the like), and
`WPT_WORKER_WAIT`, which it passes on to the workers. Its clouds' keys
include `AWS_*`, which the dock never reads. It never gets the dock's
settings or keys (`DOCK` and `DOCK_*`).

The manager runs the training, and the evaluation with `WPT_EVALUATE=1`,
on rented workers with `WPT_KERNELS=triton`, so the Triton kernels compute
the attention on the rented GPUs ([model.md](model.md), "Attention"). A
`WPT_KERNELS` in the settings is passed on unchanged. Workers a person
started get no `WPT_KERNELS` from the manager.

The manager sets each rented worker's token itself and never prints it
whole: at most its first 4 characters, then stars. Rental kind is a
setting: on-demand by default, interruptible (spot) when chosen. A
provider's keys come from the environment or `.env`, as other settings
do.

RunPod's key is `RUNPOD_API_KEY`. SkyPilot reads RunPod's key only from its
own file, `.runpod/config.toml` under the manager's `HOME`. The manager
writes that file from `RUNPOD_API_KEY` before each `sky` command and
replaces any file already there. The folder and the file are readable by
their owner only. Without `RUNPOD_API_KEY`, the manager leaves the file
alone. SkyPilot copies that file onto each machine it rents.

The run's workers stay on the manager's disk (`WPT_MANAGER_STATE`, one file
per run, readable by its owner only), never on the dock: each worker's
key, its token included, and for a rented one its provider and rental
name. A rental's name is kept before the provider rents it, so a rental a
crash cuts short is one the manager can still stop. The rentals are
stopped once the evaluation (or, without one, the training) ends, whatever
its outcome: each one is tried, and each failed try is recorded
(`manager.rental_stop_failed`).

A rental that could not be stopped stays named in its run's file. The manager
tries to stop every rental still named in any run file at each start and,
until none is left, every 300 seconds, each try a record of its own
(command `wpt manager`, name `rentals`). It stays up trying, since a
machine costs money while it runs.

One manager at a time runs a run: it holds the run's lock in
`WPT_MANAGER_STATE` while it runs it, which the system releases when the
manager ends, crash included. Another manager sharing that folder leaves
a run whose lock is held, and refuses to start it (exit code 2).

## Stopping a run on purpose

```sh
uv run wpt manager stop                 # on the manager's machine
docker compose exec manager uv run --frozen --no-sync wpt manager stop     # in its container
```

`docker compose stop`, or a SIGTERM to `wpt manager`, is the same stop. No
other run starts after it. A run a crash cut short that the manager had not
gone on with yet starts no command: its rentals are given back, and a run
that holds none is left for the next start. The exit code of `wpt manager`
is 130 when the SIGTERM stopped a run or kept one from starting. A run that
finished before the stop reached it keeps its exit code 0, and its model.
The manager's container exits with code 0, as
it does after any run that ended, and Docker does not start it again.
During the setup that comes before the manager in its container, the stop
ends the container, and the manager does not start.
Compose's `stop_grace_period` for the manager is 20 minutes: the stop's
deadline and the time to give the machines back. Once it is over, Docker
kills the container, and the next start goes on as after a crash ("The
manager comes back"). A SIGINT is not this stop.

`wpt manager stop` asks the running manager to stop its run, through a file
beside the run's in `WPT_MANAGER_STATE`; with several managers sharing that
folder, `wpt manager stop RUN` names the run. It is refused (exit code 2)
when no manager runs a run. The manager looks every 5 seconds, then sends
`wpt train` one stop signal, which goes on to the worker's job: the job
finishes its update, saves a checkpoint, even inside a step and with
`--checkpoint-every 0`, and sends it to the manager, which keeps it on the
dock. Then the rentals are given back, and the run ends with exit code
130. `docker compose up` again, or `wpt manager` with the same `WPT_RUN`,
goes on from that checkpoint, with `--resume`.

The checkpoint's way back is the same as a signal to `wpt train`, so a run
stopped by hand keeps its step under either `WPT_LINK_CHECKPOINTS`. An
evaluation under way gets the same signal and ends there; what is kept is
what training kept. A stop asked while the images of a run that holds no
rental are built waits for them to end, and then nothing is rented. A
run that went on after a crash may hold rentals by then: those commands
get the signal too, and the rentals are given back. A stop asked while a
worker is being rented takes effect once the provider has started the
machines, without waiting for the worker's address, and the rental is
given back. A worker lost while a stop is under way is not replaced.

### The stop's deadline

A stop gives the command it signals `WPT_STOP_DEADLINE` seconds (default
600) to end. The manager then kills that command and gives the machines
back, and its log says that the updates since the last checkpoint sent are
lost (`manager.stop_deadline`). A checkpoint that had not fully reached the
dock does not count: the run's checkpoint stays the one before it. A gpu
worker that loses its manager stops the job. Sandboxes the killed command
was running are left on their Docker host.

The deadline covers `wpt train`, `wpt eval`, and the commands before them
when they got the signal. It does not cover an image build that gets no
signal, which holds no rental. It does not cover the provider's launch
either. `sky launch` runs in SkyPilot's own server, which goes on when the
command is killed, and `sky down` finds no cluster to stop until the launch
has recorded one, so ending the launch early could leave a cluster that is
billed and that no file names as stopped. A stop during a launch waits for
it to return. With Compose, a launch that outlasts `stop_grace_period` is
killed with the container, and its rental stays named in the run's file,
for the next start to give back.

A larger `WPT_STOP_DEADLINE` under Compose needs a larger
`stop_grace_period` in `deploy/manager/compose.yaml`.

## The cost cap

`WPT_BUDGET` is the most a run may spend on rentals, in dollars, at the
provider's price. `WPT_MAX_HOURS` is the most hours it may hold rentals.
Either one, or both, may be set: the first reached stops the run. The cap
stops a run the way `wpt manager stop` does ("Stopping a run on purpose"),
and the time that stop takes, at most the stop's deadline, is spent above
the cap, apart from a launch under way. Neither is set by
default, and neither counts workers a person started.

Before each rental, the manager asks the provider what the machines cost an
hour, and prints that price, what the run has spent, and how many more
hours and what total the cap allows. SkyPilot's price is the one `sky launch
--dryrun` gives for the same request: the machines' own hourly price,
without storage or traffic. How long a whole run takes is what a measured
start of it says ([training.md](training.md), "A limit and a measure"). With
`WPT_BUDGET` set, a provider that gives no price refuses the rental;
without it, the rental goes on, its cost unknown, and it counts for the
hours alone.

The manager keeps every rental of a run in the run's file, with its price
and the times it started and stopped, so the cap holds over every start of
the run: a rental counts from the moment it is asked for until it is
stopped, a crash of the manager included, and a replacement counts beside
the rental it replaced. The hours are those with at least one rental
running. A run stopped by its cap stops again at once, before renting
anything, until a person raises the cap.

## A lost gpu worker

`wpt train` exits with code 4 when a gpu worker is lost: it cannot be
reached, refuses the link, or its link breaks. Its record names it
(`gpu_worker.lost`). The manager then looks at each worker: one that
answers on its port with its pinned certificate is there. Each worker it
rented that is not there is reported (`manager.worker_lost`), stopped,
and replaced by a new rental (`manager.worker_replaced`), and the training
runs again with `--resume`, from the last checkpoint on the dock. A
rental of several workers is replaced whole.

A crash of a training process on several workers (exit code 5) resumes the
same way, on the workers that answer, and no rental is replaced when every
worker answers. A crash and a lost worker count against the same limit:
the run resumes at most `WPT_REPLACEMENTS` times (default 3) from one
start of the run to its end, and a manager that comes back goes on with
the same count. A lost worker that a person started is not replaced: the
run stops, and the message says to start it again.

## The manager comes back

When it starts, the manager first goes on with each of its own runs that
did not end: no other manager holds its lock, there is no model under the
run's name on the dock, and the run's last `wpt manager` record there has
no end. A run's file is marked ended once the run ends, whatever its
outcome, and the manager reads only the others. It reconnects to that
run's workers with the keys its disk holds; a rented worker that is gone
by then, such as one that waited its hour and ended, is lost, and
replaced. Then it starts the run the settings ask for.

In its Compose file, the manager's container exits when its runs are over,
finished or failed (`WPT_MANAGER_CONTAINER=1` makes a failed or refused run
exit with code 0; the failure is in its output and its record). Compose
restarts it only after a crash or a Docker restart (`restart: on-failure`),
and it then goes on with the run the crash cut short. `docker compose up`
again continues a failed run: with no `WPT_RUN`, the manager takes the name
in `wpt-run.txt` when it is a run of the same order whose model is not in
the dock yet, and otherwise makes a new name.

## Evaluation

With `WPT_EVALUATE=1`, or by hand with `wpt eval FOLDER`, the evaluation
runs its model on a gpu worker through the link. The tests stay on the
manager, which holds the tokenizer, the dock and the sandboxes. A job
(`wpt_worker.evaluation`) loads the model folder's weights on the worker,
which the manager offers as files, and answers what the tests ask of the
model: a seeded generator, writers that write until a stop token or a limit
(the same ones a training attempt uses), greedy writing, and the
next-token losses and ranks of windows of tokens. The tests cannot tell where the model is.

`wpt eval` uses the first key in `WPT_GPU_WORKERS` (the manager passes it
the rentals it still holds, before it gives them back), else a local
worker. Its `--kernels` (`WPT_KERNELS`) goes to the job in the job's spec;
the job decides the attention's form before it loads the model, and a form
that cannot work on the worker ends the job with exit code 2 and the
reason on the manager's standard error, which refuses the evaluation. A number in `WPT_GPU_WORKERS` is refused: `wpt eval` rents nothing.

## Sandboxes

The sandboxes run wherever the `docker` command reaches its daemon: the
manager's machine, or the Docker host `DOCKER_HOST` names. On a remote
Docker host, the host's cores, memory and idle cores are measured there,
through a short-lived container with no network
(`wpt_agent.host`), for the sizing rule of `wic_utils.parallel`.

## The manager's Compose file

`wpt manager` trains an order on a corpus the dock already holds, each
step its own command:

1. the corpus: `WPT_CORPUS`, or the order's, as `wpt train` finds it
   (the corpus delivery its data section names on the dock); the manager
   neither downloads nor builds, so the corpus is made first (`wpt
   build-resources ORDER`), and a run without one is refused, saying so; then `wpt agent build-image
   NAME` for each image the corpus's tasks name, where `DOCKER_HOST`
   reaches Docker (nothing without tasks);
2. `wpt train ORDER CORPUS_ID --run NAME --resume`: the training, through
   the run's gpu workers (rented first when `WPT_GPU_WORKERS` is a
   number), its checkpoint on the dock under the run's name;
3. `wpt eval`, only with `WPT_EVALUATE=1`;
4. the model folder onto the dock, under the run's name; the manager's
   own copy of the folder is then removed.

A failed step stops the run with its exit code, and the same command with
the same run name continues from what is kept.

`deploy/manager/compose.yaml` runs it in a container, from the repository's
root:

```sh
docker compose up
```

The settings file is one file, the `.env` at the repository's root.
Compose reads it, with `COMPOSE_FILE=deploy/manager/compose.yaml` in it
(or `-f deploy/manager/compose.yaml --env-file .env` on the command line).
The manager reads the same file again inside the container for what its
environment leaves unset or empty, so `wpt train`'s options (such as
`WPT_STRATEGY` and `WPT_PROCESSES`) come from there. Where a setting names
a path of the host and the container has its own, the container's value
wins (`DOCK`, the manager's folders, `HOME`, `DOCKER_HOST`).

| Setting | Meaning |
| --- | --- |
| `WPT_ORDER` | the order to train, `FAMILY:SIZE` for a size of a model family, or `FAMILY:SIZE:RUN` for another run of it; required, Compose refuses to start without it |
| `WPT_CORPUS` | the corpus the run trains on, its id or a start of it; unset, the corpus delivery of the order's delivery key |
| `WPT_RUN` | the run's name; unset, the manager makes one and writes it into `wpt-run.txt` at the repository's root (git-ignored), with the line that copies its model out of the dock |
| `WPT_EVALUATE` | `1`: evaluate the model at the end; off by default |
| `DOCK` | the dock; unset, a folder on the Compose volume `wpt-store`. A `file://` dock must name a folder on a volume or a mounted folder: the manager refuses one in the container's own files, which go with the container |
| `DOCK_FOLDER` | a folder of the machine, mounted at the same path in the container in place of the volume `wpt-store`; set `DOCK` to `file://` and that path |
| `DOCK_ACCESS_KEY_ID`, `DOCK_SECRET_ACCESS_KEY`, `DOCK_SESSION_TOKEN`, `DOCK_ENDPOINT_URL`, `DOCK_REGION` | an S3 dock's keys and place; the dock reads no `AWS_*` setting |
| `WPT_KERNELS` | `tilelang`, `triton` or `pytorch`: what computes the attention; unset, rented workers get `triton` for the training and the evaluation |
| `WPT_COMPILE_CACHE` | `0`: the gpu workers compile everything and send nothing to the dock ("The compile cache"); unset or `1`, they start from what the dock keeps |
| `WPT_GPU_WORKERS` | the gpu workers' keys, or how many to rent; unset, a local worker in the container |
| `WPT_RENTAL_PROVIDER` | who rents the gpu workers; default `skypilot` |
| `WPT_RENTAL_KIND` | `on-demand` (the default) or `interruptible` |
| `WPT_RENTAL_GPUS` | what each rented machine has, in the provider's own words (SkyPilot: `H100:8`); required to rent |
| `WPT_RENTAL_WAIT` | seconds a rented worker has to give its address; default 1800 |
| `WPT_BUDGET` | the most a run may spend on rentals, in dollars; unset, no such limit ("The cost cap") |
| `WPT_MAX_HOURS` | the most hours a run may hold rentals; unset, no such limit |
| `WPT_STOP_DEADLINE` | seconds a stop or a cap gives the command it stops, then the manager ends it; default 600 ("The stop's deadline") |
| `WPT_REPLACEMENTS` | how many times a run resumes after a lost gpu worker; default 3 |
| `WPT_WORKER_WAIT` | seconds a rented worker waits with no manager, then ends; default 3600 |
| `WPT_LINK_CHECKPOINTS` | `every` or `step-ends` |
| `DOCKER_HOST` | where the sandboxes run; unset, the machine's own Docker, whose socket the file mounts |

The live view ([observability.md](observability.md), "The live view") is
optional: `deploy/manager/compose.live.yaml`, added to `COMPOSE_FILE`
(`COMPOSE_FILE=deploy/manager/compose.yaml:deploy/manager/compose.live.yaml`,
with `;` on Windows), starts it with the manager and points the manager at
it, and only then is `WPT_GRAFANA_PASSWORD` required. The file mounts the
checkout at `/repo`:
the manager runs that code and sends it to its gpu workers. The volume
`wpt manager` holds the manager's own files: its runs' workers
(`WPT_MANAGER_STATE`), the model folders before they go onto the dock,
the libraries, and its `HOME`, where SkyPilot keeps its clusters and keys.

## The final model

The model folder goes onto the dock under the run's name: its real files
lie in `models/NAME/`, beside `files.json`, which lists each file's
sha256 and size and is written last. At the end, the manager prints the line
that copies it out:

```sh
uv run wpt copy-out NAME runs/NAME
```

`wpt copy-out` writes the folder into a new folder, beside it first,
then renames it into place, and checks every file against its sha256 and
size: a file that differs stops it and leaves no folder. `wpt list`
lists every corpus and model the dock holds.
