# The freight's api

The freight runs a program on a snapshot of a depot and keeps what the
program writes on the dock. A caller sends a request that holds the
program's code, its settings, the snapshot, and earlier deliveries as
inputs. The freight
runs the code in a sandbox, answers what the code asks, and leaves on the
dock the files the code wrote, a delivery note and a read log. The read
log says what the code read of the depot. From the texts whose content the
code read, the authors of everything a delivery holds can always be
credited, and the freight finds the deliveries an erasure reached and
deletes their files.

The freight knows nothing of what the code does. It has no notion of a
corpus, a part, a weight or a conversation. What to read, what to keep
and what to write are the code's choices.

`freight.api` is what code outside the freight asks of it, and the only
module of the package `freight` that code outside it imports. The command
`freight` (`apps/freight`) is a controller over the same functions. The
freight reads the depot only through `depot.api` ([api.md](../../packages/depot/docs/api.md))
and the dock only through `dock.api` ([dock.md](dock.md)). A change to
the module or to the exchange changes this document in the same commit.

## Settings

Each function takes the settings it needs as keyword arguments. One not
given is read from the environment, else from the `.env` file of the
working folder.

| Setting | What it names |
| --- | --- |
| `FREIGHT_HOME` (`home`) | the freight's own folder: its queue and the work of its jobs, which nothing backs up |
| `DEPOT` (`depot`) | the depot it reads, by its address on this machine |
| `DOCK` (`dock`) | the dock it delivers on, by its URL |
| `FREIGHT_SANDBOX` | the sandbox the code runs in: `bwrap` (the default) or `none` ([The sandbox](#the-sandbox)) |
| `FREIGHT_MEMORY`, `FREIGHT_CPU_SECONDS` | the bytes of address space and the processor seconds the program may take; three quarters of the machine's memory and no limit by default |
| `FREIGHT_READERS` | how many processes read the content the program asks ahead ([Reading the snapshot](#reading-the-snapshot)); 4 by default |

## Rules of every call

Every argument and every answer is a value JSON can carry, or bytes. No
call takes a function, and none hands out a connection, a row object or a
path into the freight's own files. So each call can become a route
without its callers changing. The same holds for every message between
the freight and the program it runs.

## A request

A request is a JSON object:

```json
{
  "depot": "<the depot's public address>",
  "snapshot": {"name": "<name>", "owner": "<depot>", "change": 32118, "digest": "<sha256>"},
  "code": {"files": {"wpt_corpus/build.py": "..."}, "entry": "wpt_corpus.build:corpus"},
  "settings": {"bytes": 4718592000},
  "inputs": {"vocabulary": "<delivery key>"},
  "origin": {"repository_commit": "<the sender's commit>", "repository_dirty": false}
}
```

- `depot`: the public address of the depot the setting `DEPOT` names. The
  freight reads the depot `DEPOT` names, and writes `depot` into the
  delivery note and the read log as the depot's name.
- `snapshot`: the snapshot the code reads, in one of three forms.
  - `{name, owner, change, digest}`: its `change` and `digest` are
    checked against the `at_change` and `digest` that
    `depot.api.snapshot` gives for it.
  - `{name, owner}`, by its name alone: the freight reads its `change`
    and `digest` from `depot.api.snapshot`.
  - absent or `null`: the freight takes the snapshot the depot made last,
    as `depot.api.snapshot` gives it. The freight never makes a snapshot,
    so a depot without one refuses the request.

  `owner` is the depot that made the snapshot, for a snapshot of the
  upstream; by default, the depot asked. A request resolved by the
  freight is queued with its snapshot's `change` and `digest`, so its job
  reads the snapshot it was resolved to, and the delivery note records
  them.
- `code`: the program, as Python files and the function it runs. Each
  path is relative and made of plain names. The files hold at most 8 MiB
  in all. `entry` is `module:function`, a function that takes no
  argument. The code imports any module of the freight's own Python
  environment, and the files it sends come first.
- `settings`: a JSON object the code reads. The freight never reads it.
- `inputs`: earlier deliveries on the dock, each under a name the code
  uses, by its key. None by default.
- `origin`, optional: the commit of the checkout the request was sent
  from and whether it had uncommitted changes, each `null` when unknown.
  The delivery note records it.

## The delivery key

The delivery key of a request is the SHA-256 of the canonical JSON of
what decides the result. That is the code's SHA-256,
the settings, the snapshot's change and digest, the inputs' keys by name,
and the version of what the freight makes of what the code does
(`FORMAT`). A code's SHA-256 covers its entry and every file, path and
text, so any change to the code is another delivery.

The key never covers the depot's address, the snapshot's name, the
request's `origin` or the machine. So the same request lands under the
same key wherever it runs. A caller works the key out with no depot and
no freight at hand once the request gives its snapshot's `change` and
`digest`. A request that names its snapshot by its name alone, or not at
all, has a key only once resolved against the depot.

`key(request)` gives the delivery key of a request, and refuses
(`Refused`) one whose snapshot gives no `change` and `digest`.
`canonical(request)` gives the request in the form the key covers, its
code checked. `resolve(request, depot=)` gives the request as sent, its
snapshot `{name, owner, change, digest}` read from the depot. A caller
that sends several requests meant to read the same snapshot resolves it
once and sends every request with that `change` and `digest`, so a
snapshot made meanwhile cannot mix in.

## The exchange with the code

The freight runs the code as a program in the sandbox and talks to it on
its standard input and output. Each message is one line of JSON in UTF-8,
ended by a line feed. A message that carries bytes names their length in
`bytes`, and exactly that many bytes follow the line. The program asks,
and the freight answers each question in order.

The program may send several questions before it reads the answers. The
freight reads its questions while it writes its answers, so neither side
waits on a full pipe, and still answers them in the order asked, each
answer the one it would get alone. A program that asks the content of the
snapshot ahead, with `content`, `contents`, `matched` or `quoted`, gets it
read side by side by the freight's readers ([Reading the
snapshot](#reading-the-snapshot)); any other question is answered once
every question before it is.

The freight's first message is `start`:

```json
{"type": "start", "settings": {},
 "snapshot": {"name": "...", "owner": "...", "at_change": 32118, "digest": "...", "summary": {}},
 "inputs": {"vocabulary": {"key": "...", "files": [{"path": "vocabulary.json", "bytes": 1234}]}},
 "threads": 8}
```

`at_change` and `digest` are the depot's, the same as the request's once
checked. `summary` is the snapshot's summary as the depot gives it, so the
code learns what the snapshot holds without walking its rows. `inputs` lists
the files of each input. `threads` is how many threads the program may
use: three quarters of the machine's cores, less one for each of the
freight's readers past the first.

### Reading the snapshot

The program reads the snapshot with `{"type": "depot", "call": C, "args":
{...}}`. `call` is one of the read calls of `depot.api`, and `args` are
its arguments, by their names there, except the depot and the snapshot,
which the freight fills in. The answer is `{"type": "depot", "answer":
...}`, followed by bytes for a call that gives content.

| Call | Its args | What the code gets in `answer` |
| --- | --- | --- |
| `listing` | `after`, `limit` | `{entries, after}`: the next entries of the snapshot's listing after `after`, at most `limit` (4,096 by default, 65,536 at most), and the place to ask after, `null` once the listing ended |
| `listing_size` | none | what `depot.api` gives for the snapshot |
| `sampled` | `points` | the same |
| `texts`, `holds` | `texts` | the same |
| `content` | `text`, `revision`, `piece`, `span` | `null`, the content in the bytes |
| `contents` | `asked` | the length of each entry's content, in order, the contents joined in the bytes; at most 4,096 entries a call |
| `matched` | `text`, `revision`, `selectors`, `pieced` | where quote selectors match in a text of the snapshot |
| `quoted` | `text`, `revision` | the texts a conversation quotes |
| `credits` | `texts` | the credits of texts of the snapshot, each named `[id, revision]` |
| `licenses`, `notices` | `named` | the licenses and notices named |

The freight refuses a text the snapshot does not hold and a revision that
is not the one the snapshot reads. So no other state of the depot reaches
a delivery. The code never reads the depot's tables. A call the freight
refuses, or that the depot refuses, fails the job.

The freight reads the content calls (`content`, `contents`, `matched`,
`quoted`) the program asks ahead on readers, processes of its own that
each read the depot, as many as the setting `FREIGHT_READERS` says (4 by
default, never more than the three quarters of the cores `threads` counts
from). While a read goes on it takes up the program's next questions, at
most four for each reader, and hands each content call among them to a
reader at once, even behind a question of another kind; it answers each
question once those before it are answered. The program's answers, the
read log and a resumed job's journal are the same whatever the readers,
and with one reader the freight takes up one question at a time and reads
each call itself when its turn comes.
The answers the freight sent wait in the pipe, and in the freight's memory,
until the program reads them, so a program bounds that memory by how many
questions it sends ahead. A program that asks one question at a time gets
no read in parallel.

### Reading an input

`{"type": "input", "name": N, "path": P, "span": [start, end]}` gives the
bytes of a file of the input `N`, from `start` to `end` excluded, or the
whole file without `span`. The answer is `{"type": "input"}`, followed by
the bytes.

### Writing a file of the delivery

`{"type": "write", "path": P, "bytes": B}`, followed by the file's bytes,
writes a file of the delivery under `files/`. Its path is relative and
made of plain names. The answer is `{"type": "written", "sha256": ...}`.

A large file, such as a corpus shard of 256 MiB, is written in pieces
instead of in one message:

| The program sends | The freight answers |
| --- | --- |
| `{"type": "open", "path": P}` | `{"type": "opened"}`: the file is empty |
| `{"type": "append", "path": P, "bytes": B}`, followed by the bytes | `{"type": "appended"}`: the bytes are added at the end of the file |
| `{"type": "close", "path": P}` | `{"type": "written", "sha256": ...}`: the file is part of the delivery |

Each path is written once, by `write` or by `open`: a second one for the
same path fails the job. So does an `append` or a `close` of a path that
is not open, and a file still open when the program sends `done`.

### The store

The store keeps values for the code during its job. `{"type": "put",
"name": N, "value": V}` keeps a JSON value under a name, or bytes when the
message names `bytes`, and is answered `{"type": "put"}`. `{"type": "get",
"name": N}` gives the value kept under that name: `{"type": "get",
"value": V}`, `V` being `null` when there is none, or `{"type": "get"}`
followed by the bytes kept. The store belongs to one job and is not kept
on the dock.

### Logging and ending

The program ends the job with `done` or `failed`, and writes the job's
log with `log`.

| The program sends | What it means |
| --- | --- |
| `{"type": "log", "level": L, "text": T}` | a line of the job's log; `level` one of `DEBUG`, `INFO`, `WARNING`, `ERROR`; no answer |
| `{"type": "done", "result": {...}}` | the end: `result` goes into the delivery note |
| `{"type": "failed", "reason": R}` | the code cannot do its job, and the job fails with that reason |

Neither `done` nor `failed` gets an answer: the program exits after
sending one. A program that exits before `done` or `failed`, or writes a
line that is no message, fails the job.

### Resuming

A job stopped at any point resumes, up to the number of restarts [The queue](#the-queue) allows. The freight runs the program again
from the start, and each call gets back the answer it got before, without
the work being done twice. Once the program has made every call the
stopped run made, the job goes on as if it had never stopped.

So the code must make the same calls in the same order when it gets the
same answers. A run that asks something other than what the stopped run
asked at the same place fails the job. The code must also write the same
files from the same settings, snapshot and inputs, so that a delivery
made again is the same delivery.

## The read log

For each text revision the code read, the read log holds bit flags that
say which fields the answers gave:

| Flag | Set by |
| --- | --- |
| `listed` | `listing`, `sampled`, `texts`: the text's kind, tags and bytes |
| `held` | `holds`, for a text whose revision the snapshot still reads |
| `content` | `content`, `contents`, whole or in part |
| `places` | `matched` |
| `quotes` | `quoted` |
| `credits` | `credits` |

The log holds indexes into the depot only: the depot, the text and the
revision. It never copies a credit or a license, because the exact
credits are always found again in the depot from these indexes. It is
kept compact, about one bit for each text revision of the snapshot and
each flag.

A text's id is the name of the depot that numbers it, a hyphen and its
number, and a snapshot reads one revision of a text. So the log keeps, for
each depot whose numbering the ids are in, the revision and the flags at
each text's number, the numbers in order. The same reads of the same
snapshot give the same log, and the depot's own numbers are dense, so a
log that read most of a snapshot takes about nothing more once
compressed. An input's log keeps its own snapshot apart.

A delivery's log also holds the logs of the inputs the code read. When the
code reads a file of an input, it has read everything that input read, so
the input's whole log joins the delivery's.

Every read is logged, but only a read of a text's content counts: the
flags `content`, `places` and `quotes`, which give the text's content,
where quotes match in it and the texts it quotes. A text whose content
was read is credited, because the code declares nothing about what it
kept of what it read, and an erasure of it reaches the delivery
([Erasures](#erasures)). A text only listed, held, or whose credits,
licenses or notices were asked is neither credited nor reached by an
erasure: its kind, tags, size and credits say nothing of what it wrote.

## The sandbox

The program runs in the sandbox the setting `FREIGHT_SANDBOX` names:

- `bwrap`, the default: bubblewrap, in new namespaces of every kind, so
  with no network at all. Its environment is empty and every capability
  dropped. It sees the machine's system folders and the freight's own
  Python environment read only, its code read only, a private `/tmp`, and
  nothing else of the machine. It dies with the freight.
- `none`: the program runs as the freight's user with no confinement, its
  environment emptied but for the search path. It runs only when the
  setting names it, and is meant for a machine without bubblewrap.

Either way the program's address space and processor time are bounded
(`FREIGHT_MEMORY`, `FREIGHT_CPU_SECONDS`), each file it writes in the
sandbox holds at most 64 GiB, and it holds at most 4,096 files open at
once. A job whose sandbox cannot run fails.

On Ubuntu, bubblewrap is the package `bubblewrap`, and its AppArmor
profile `bwrap-userns-restrict` lets it make the user namespaces Ubuntu
restricts for unprivileged programs.

## Who may send a request

A request makes the freight run its code, so only the freight's own user
sends one. The freight answers no route, so a request reaches it only
through `freight.api` or the command, run as its user. The freight's home
is readable and writable by its user alone, and the freight refuses
(`Unsafe`) a home or a queue another user owns or may write. A route that
takes requests from elsewhere needs its own authentication before it
queues anything.

## The calls

`request(request, home=, depot=, dock=)` queues a request and gives its
job's state. It first looks for the erasures carried out since the last
check ([Erasures](#erasures)). It then checks the request, checks or
resolves its snapshot against the depot, and checks that the dock holds
its inputs. The job keeps the request resolved. A
request whose delivery the dock holds is a job done at once, its answer
that delivery's note. It refuses a request that cannot be met
(`Refused`), which includes a request when an erasure reached its
delivery or one of its inputs. It refuses a request when a job of the
same key is queued or running (`Busy`), and a home or a queue as [Who may
send a request](#who-may-send-a-request) says (`Unsafe`).

`wait(job, home=, seconds=)` gives the job's state once it ended, or after
`seconds`. While no other process runs the queue, this one runs it, the
jobs queued before first.

`work(home=, seconds=)` runs the queue until the process is stopped, or
for `seconds`. A job running when `work` stops resumes when the queue
runs again. It gives `False` when another process runs the queue.

`job(job)` gives a job's state, `jobs(limit=)` every job queued or running
followed by the latest that ended, and `cancel(job)` cancels one. A job's
state is `{id, key, request, state, answer, problem, created, started,
ended, restarts}`, its request with the code named by its SHA-256.

`delivery(key, dock=)` gives the note of the delivery of that key, `null`
when the dock holds none. `deliveries_on(dock=)` gives every note, the
last made first.

`reads(key, dock=)` gives the read log of a delivery as a stream of
entries `{depot, id, revision, flags, credited}`, `flags` the names of the
flags set and `credited` whether one of them is a content read, which
credits the text. It refuses (`Refused`) a delivery that has no read log.

`check(home=, depot=, dock=)` looks for the erasures carried out since
the last check and gives `{mark, erasures, reached}`: the depot's mark
now, the erasures' ids, and the keys of the deliveries they reached.

`sandbox()`, or `freight sandbox`, runs a probe in the configured sandbox
and gives what the probe said when the sandbox confines it: no network,
and no file of the machine it was not handed. It refuses with `SandboxUnavailable` when the sandbox
cannot run a program or does not confine it.

`settings_home(home)`, `settings_depot(depot)` and `settings_dock(dock)`
give the freight's home, the depot's address and the dock's URL, each the
one given, else `FREIGHT_HOME`, `DEPOT` or `DOCK`
from the settings.

The module names what its calls refuse: `Refused`, `Busy`, `Unsafe`,
`SandboxUnavailable`, `SettingMissing` for a setting named nowhere,
`NoJob` for a job the queue does not hold (`job`, `wait`, `cancel`), and
`QueueError` for cancelling a job that ended. `Busy`, `Unsafe` and `NoJob`
are kinds of `QueueError`.

## The queue

The queue lives in the freight's home. One process at a time runs it,
one job at a time, in the order the requests came, each job in a process
of its own that has the whole machine.

A job's state is `queued`,
`running`, `done` (its answer is the delivery note), `refused` (the
request cannot be met as it is), `failed` or `cancelled`. Each delivery
key has at most one job queued or running. A job cut short resumes when
the queue runs again, at most three times. A cancelled job never runs,
and a running one's process is stopped.

## A delivery on the dock

A delivery lies on the dock under its key:

```
deliveries/<delivery key>/
    delivery.json      the delivery note, written last
    code.json          the code the request sent
    reads              the read log
    files/...          what the code wrote
```

A job that ends without a delivery (refused, failed or cancelled) leaves
no delivery note, and the freight deletes the files it wrote. A delivery
keeps under `files/` only the files its note names. A delivery stays on
the dock, and the freight deletes only the files of one an erasure reached
([Erasures](#erasures)).

A delivery made before this contract has no read log. It stays on the
dock as it is. The freight refuses it as an input, because nothing says
what its code read. It stays outside the erasure check: the freight
cannot tell whether an erasure reached it, so it never deletes its files
nor writes an erasure into its note. A caller may still read its files
for its own use, such as measuring a model on the corpus it was trained
from; nothing new is built on it through the freight.

The delivery note holds:

| Field | What it holds |
| --- | --- |
| `key` | the delivery key |
| `id` | the SHA-256 of the canonical JSON of the key, the `path` and `sha256` of each file, and the read log's `sha256` |
| `depot`, `request` | the request, its code named by its SHA-256 and entry |
| `origin` | the checkout the request that made the delivery was sent from, as the request said it |
| `snapshot` | its `id`, `name`, `owner`, `change` and `digest` |
| `inputs` | the key of each input, by name |
| `result` | what the code answered with `done` |
| `files` | each file the code wrote, by its path: its `path` under `files/`, its `key`, `sha256` and `bytes` on the dock |
| `code` | the `key`, `sha256` and `bytes` of `code.json` on the dock |
| `reads` | the read log's `key`, `sha256` and `bytes` on the dock, how many text revisions it holds (`revisions`), and how many of them had their content read (`credited`) |
| `erasures` | the erasures that reached the delivery, each its `id` and `found_at`, when the freight found it, in UTC |
| `made_at`, `format` | when the delivery was made, in UTC, and under which `FORMAT` |

## Erasures

The freight finds which deliveries an erasure reached, since the depot
marks no delivery. It asks the depot (`depot.api.erasures`) which
erasures the depot carried out since the last mark the freight saw,
which its home keeps. An erasure reaches a delivery when the
delivery's read log says the code read the content of a text the erasure
removed or cut ([The read log](#the-read-log)); a text the code only
listed, or whose metadata alone it read, does not. The freight
writes each erasure into the note of every delivery it reached. It asks
before every job, before it answers a request, and whenever `check` runs,
so a delivery is known to be reached only once the freight has asked. Once
a job wrote its note, it also asks which erasures the depot carried out
while the job ran.

The freight deletes from the dock the files under `files/` of a delivery
an erasure reached, since an erasure obliges whoever holds the text to
remove it. The note, the code and the read log stay, and the note's
`erasures` says which erasure reached the delivery and when. The freight
refuses a reached delivery as an input, before it queues a request and
again before the job runs.

Nothing makes a reached delivery again. The erasure changes the depot, so
a request on a newer snapshot has another key, and its job is the
rebuild. A request on the same snapshot gives the key of the reached
delivery, and the freight refuses it.
