# The freight's api

The freight is an executor tied to a depot. It reads a request, runs the
code each part of the request sends on a snapshot of the depot, in a
sandbox, and leaves what that code writes on the dock with a delivery
note. It finds a delivery again by its key, and marks stale what an
erasure reached. It reads the depot only through `depot.api`
([depot.md](depot.md)).

The freight holds no rule on what a corpus takes. Which texts a part
takes, how many, in which order and the form they are written in are the
business of the part's code: its selection, which this document describes,
and its preparation ([preparation.md](preparation.md)). The freight gives
the mechanism, such as which texts earlier parts took, never the policy.

`freight.api` is what code outside the freight asks of it, and the only
module of the package `freight` that code outside it imports. The command
`freight` (`apps/freight`) is a controller over the same functions. A
change to the module changes this document in the same commit.

The dock is the one `dock.api` opens: `DOCK` names it.

## Settings

Each function takes the settings it needs as keyword arguments; one not
given is read from the environment, else from the `.env` file of the
working folder:

| Setting | What it names |
| --- | --- |
| `FREIGHT_HOME` (`home`) | the freight's own folder: its queue (`queue.sqlite`) and the work of its jobs (`work/<delivery key>/`), which nothing backs up |
| `DEPOT` (`depot`) | the depot it reads, by its address |
| `DOCK` (`dock`) | the dock it delivers on, by its URL |
| `FREIGHT_CAP` (`cap`) | the bytes its deliveries may take on the dock together; none by default |
| `FREIGHT_SANDBOX` | the sandbox the code of a request runs in: `bwrap` (the default) or `none` ([The sandbox](#the-sandbox)) |
| `FREIGHT_MEMORY`, `FREIGHT_CPU_SECONDS` | the bytes of address space and the processor seconds a program of a request may take; three quarters of the machine's memory and no limit by default |

## Rules of every call

Every argument and every answer is a value JSON can carry, or a file's
content as bytes. No call takes a function, and none hands out a
connection, a row object or a path into the freight's own files, so each
can become a route without its callers changing.

## A request

```json
{
  "depot": "<the depot's public address>",
  "snapshot": {"name": "<name>", "change": 32118, "digest": "<sha256>"},
  "origin": {"repository_commit": "<the sender's commit>", "repository_dirty": false},
  "parts": [
    {
      "name": "pretrain",
      "selection": {"code": {"files": {"wpt_corpus/parts/entries.py": "..."},
                             "entry": "wpt_corpus.parts.entries:pretrain"},
                    "settings": {"shares": [{"tag": "books", "share": 1.0}], "alpha": 0.7,
                                 "bytes": 4718592000}},
      "preparation": {"code": {"files": {"...": "..."}, "entry": "wpt_corpus.programs:wpt_texts"},
                      "settings": {},
                      "inputs": {}}
    }
  ]
}
```

- `snapshot`: the snapshot to choose in, its change number and digest
  checked against the depot's; `owner`, the depot that made it, when it
  is the upstream's (the depot asked by default).
- `origin`, optional: the commit of the checkout the request was sent
  from (`repository_commit`) and whether it had uncommitted changes
  (`repository_dirty`), each `null` when unknown, as a model's provenance
  says them. The delivery note records it; the key never covers it, so the
  same request sent from two commits of the same code is the same
  delivery, and its note keeps the origin of the request that made it.
  `wpt build-resources` fills it from its own checkout.
- `parts`: the parts of the delivery, in the order they run, at least one.
  A part's name is 1 to 64 letters, digits, `_` or `-`, each name once; its
  files go under the folder of its name.
- A part's `selection` is the code that chooses its items and the settings
  that code reads; its `preparation` is the code that writes them, its
  settings, and its `inputs`, each an earlier delivery by its key and one
  of its parts by name (`null` for the whole delivery). The freight fetches
  each input's files from the dock and hands the preparation a folder for
  each, read only.
- Code is `{"files": {path: text}, "entry": "module:function"}`: Python
  files, each path relative and made of plain names, at most 8 MiB in all,
  and the function the program runs, which takes no argument. The code
  imports any module of the freight's own Python environment; the files it
  sends come first.

Two parts may hold texts of the same kind; nothing in the freight ties a
kind to a part. A part learns which texts earlier parts took, and leaves
them out only when its code says so.

## A part's selection

The freight runs a part's selection as a program in the sandbox and talks
to it on its standard input and output, one line of JSON a message
([preparation.md](preparation.md), "The format"). The program asks; the
freight answers each question in order. The freight starts the part's
preparation first, so a selection may ask for weights.

The freight's first message:

```json
{"type": "start", "part": "pretrain", "parts": ["held_out", "pretrain", "finetune"],
 "earlier": ["held_out"], "settings": {},
 "snapshot": {"name": "...", "owner": "...", "at_change": 32118, "digest": "...", "summary": {}},
 "preparation": {"unit": "bytes", "weighs": true, "kinds": ["plain", "conversation", "task"]}}
```

`summary` is the snapshot's summary as the depot gives it, the kinds and
the plain tag sets with their texts, characters and bytes, so code reads
what a snapshot holds without walking its rows: WPT's selections balance
a part by tag from its plain tag sets, less what `earlier` says the
earlier parts took, before they walk a row ([data-selection.md](../data-selection.md),
"Balancing by tag"). `preparation` is the preparation's answer to its own
start.

| The program asks | The freight answers |
| --- | --- |
| `{"type": "rows", "after", "limit", "kinds"}` | `{"type": "rows", "rows", "next", "more"}`: the next rows of the snapshot in the depot's order, after the place `after` (`null` for the first), of the kinds named (`null` for every kind), at most `limit`; each row `{key, owner, number, id, piece, name, revision, kind, tags, bytes, earlier}`, `earlier` the earlier part that took its text or `null`; `next` the place to ask after |
| `{"type": "earlier"}` | `{"type": "earlier", "kinds", "plain_tagsets"}`: what earlier parts took, by kind and by plain tag set (sorted and joined by NUL), each `{texts, bytes}`, every row of a text one took counted |
| `{"type": "contents", "items"}` | `{"type": "contents", "sizes", "bytes"}` followed by the contents of the items, in order, `sizes` the length of each |
| `{"type": "weigh", "items"}` | `{"type": "weights", "weights"}`: the weight of each item in the preparation's unit, which the freight asks of the preparation and keeps for the item's take |
| `{"type": "match", "id", "selectors", "pieced"}` | `{"type": "matched", "places"}`: where each quote selector matches in the text at the snapshot's revision (`depot.api.matched`) |
| `{"type": "choose", "items"}` | nothing: the items, each `{id, piece, pool}`, join the part after those chosen before |
| `{"type": "log", "level", "text"}` | nothing: a line of the job's log |
| `{"type": "done", "result"}` | the end: `result` goes into the note |

An item is `{id, piece}`, as a row names it (`piece` `null` for a whole
text); `pool` is a label the preparation gets with the item. A question
names at most 4,096 items, and a page at most 65,536 rows. The freight
refuses an item that is not a row it handed out, so no text outside the
snapshot, and no other revision, reaches a delivery. `failed` with a
`reason`, or an exit before `done`, fails the job.

A job that goes on after a stop takes exactly the items the selection
chose before: the chosen items are kept in the part's work folder with
their SHA-256, and a selection that must run again and chooses other items
fails the job. A selection's code therefore chooses the same items from
the same snapshot and settings.

## The sandbox

Each program of a request, selection or preparation, runs in a sandbox the
setting `FREIGHT_SANDBOX` names (`freight.sandbox`):

- `bwrap`, the default: bubblewrap, in new namespaces of every kind (no
  network at all), with an empty environment, every capability dropped,
  the machine's system folders and the freight's own Python environment
  read only, its code and its inputs read only, the one folder it writes
  (a preparation's output) writable, a private `/tmp` and nothing else of
  the machine. It dies with the freight.
- `none`: the program runs as the freight's user with no confinement, its
  environment emptied but for the search path. For a machine without
  bubblewrap only, by choice.

Either way the program's address space, processor time, file sizes and open
files are bounded (`FREIGHT_MEMORY`, `FREIGHT_CPU_SECONDS`). `sandbox()`,
or `freight sandbox`, runs a probe in the configured sandbox and says
whether it is confined: no network, no file of the machine it was not
handed. A job whose sandbox cannot run fails.

On Ubuntu, bubblewrap is the package `bubblewrap`, and its AppArmor profile
`bwrap-userns-restrict` lets it make the user namespaces Ubuntu restricts
for unprivileged programs.

## Who may send a request

A request makes the freight run its code, so only the freight's own user
sends one. The freight answers no route: a request reaches it only through
`freight.api` or the command, run as its user, which write the queue's file
in the freight's home. The queue makes that home readable and writable by
its user alone, and refuses (`Unsafe`) a home or a queue file another user
owns or may write. A route that takes requests from elsewhere will need its
own authentication before it queues anything.

## The delivery key

`key(request)` gives the delivery key of a request: the SHA-256 of the
canonical JSON of the snapshot's change and digest, each part in order
(its name, the SHA-256 of its selection's code and its settings, the
SHA-256 of its preparation's code, its settings and its inputs) and the
version of what the freight makes of what the code writes
(`freight.requests.FORMAT`). A code's SHA-256 covers its entry and every
file, path and text, so any change to the code is another delivery. The
key never covers the depot's address, the snapshot's name, the commit of
the freight's code, the request's `origin` or the machine: the same
request lands in the same folder wherever it runs, and a caller works
the key out with no depot and no freight at hand. `canonical(request)`
gives the request in the form the key covers, its code checked.

## The calls

`request(request, home=, depot=, dock=, cap=)` queues a request and gives
its job's state. It first marks what the erasures carried out since the
last check did ([Erasures](#erasures)), then checks the request (its code)
and checks it against the depot (its snapshot, change and digest) and the
dock (its inputs). A request whose delivery the dock holds, fresh, is a job
done at once, its answer that delivery's note. `Refused` for a request that
cannot be met; `Busy` when a job of the same key is queued or running,
which `jobs()` lists by its `key`; `Unsafe` as [Who may send a
request](#who-may-send-a-request) says.

`wait(job, home=, seconds=)` gives the job's state once it ended, or after
`seconds`. While no other process runs the queue, this one runs it, the
jobs queued before first.

`work(home=, seconds=)` runs the queue until the process is stopped, or
for `seconds`; a job running then goes on from its checkpoint when the
queue runs again. `False` when another process runs the queue.

`job(job)`, `jobs(limit=)` and `cancel(job)` give a job's state, every
job queued or running followed by the latest that ended, and cancel one.
A job's state is `{id, key, request, state, stages, progress, answer,
problem, created, started, ended, restarts}`, its request with each code
named by its SHA-256.

`delivery(key, dock=)` gives the note of the delivery of that key, `null`
when the dock holds none; `deliveries_on(dock=)` every note, the last made
first; `items(key, dock=)` the rows of its items tables, in order.

`check(home=, depot=, dock=)` marks what the erasures carried out since
the last check did ([Erasures](#erasures)): `{mark, erasures, stale,
noted, corpora}`, the depot's mark now, the erasures' ids, the keys of the
deliveries marked stale and of those whose note took an erasure in, and
the ids of the corpora under `corpora/` marked stale.

`sandbox()` runs the probe of [The sandbox](#the-sandbox): what it said,
`confined` when it is. `SandboxUnavailable` when the sandbox cannot run a
program or does not confine it.

`adopt(key, files, result, about, on_erasure=, items=, dock=)` puts files
made elsewhere on the dock as the delivery of `key`, which starts with
`ADOPTED` (`adopted-`): `files` maps a path under `files/` to its bytes, `result` is
what a preparation would have answered, `about` what the note says of
where they come from (`adopted`), `on_erasure` (`"stale"` by default, or
`"note"`) what an erasure that reaches one of its items does, and `items`
the rows of its items table in order, each an object with at least the
`depot` and `id` of a text, which is how an erasure finds it (none by
default). The rows go into parts of at most a million rows; the note's
`items` gives their count as `texts`, and its id covers the files and the
parts. A fresh delivery of that key stays as it is. Some docks hold
vocabularies a depot's tokenizer recipes trained as deliveries adopted so
([tokenizer.md](../tokenizer.md), "A vocabulary in an order"); outside
the tests, nothing in the repository calls `adopt`.

`settings_home(home)` and `settings_dock(dock)` give the freight's home
and the dock's URL, each the one given, else `FREIGHT_HOME` or `DOCK` from
the settings.

The module names what its calls refuse: `Refused`, `Busy`, `Unsafe`,
`SandboxUnavailable`, and `SettingMissing` for a setting named nowhere.

## The queue

The queue is the SQLite file `queue.sqlite` of the freight's home
(`freight.jobs`). One process at a time runs it (the lock
`worker.lock`), one job at a time, in the order the requests came, each
job in a process of its own that has the whole machine. A job's state is
`queued`, `running`, `done` (its answer, the delivery note), `refused`
(the request cannot be met as it is), `failed` or `cancelled`. Each
delivery key has at most one job queued or running. A job cut short goes
on from its checkpoint when the queue runs again, at most three times. A
cancelled job never runs; a running one's process is stopped.


## A delivery on the dock

```
deliveries/<delivery key>/
    delivery.json              the delivery note, written last
    code/<sha256>.json         each code the request sent
    items/part-NNNNN.parquet   the items taken, in order, with their credits
    licenses.parquet, notices.parquet
    files/<part>/...           what each part's preparation wrote
```

A failed job leaves no delivery note. A job uploads a preparation's files
as it says them, with the items rows taken so far, and keeps a checkpoint;
run again, it goes on from there.

The delivery note holds:

| Field | What it holds |
| --- | --- |
| `key` | the delivery key |
| `id` | covers the key, the content hash of every file, the items rows, the licenses and the notices |
| `depot`, `request` | the request, each code named by its SHA-256 and entry |
| `origin` | `repository_commit` and `repository_dirty`: the checkout the request that made the delivery was sent from, `null` each when it said none |
| `code` | each code the request sent, a file on the dock |
| `snapshot` | its `id`, `name`, `owner`, `change` and `digest` |
| `parts` | for each part, in order: its `name`; its `selection` (`code`, `settings`, and `result`, what the code answered with `done`); its `preparation` (`code`, `settings`, `inputs`, and the `version`, `unit` and `on_erasure` its `ready` gave); `result`, what the preparation answered with `done`; `items` (`texts`, `pieces`, the items taken by kind); `weight` in the preparation's unit (`null` for one with none) and `bytes` |
| `files` | each file a preparation said: `part`, `path` (under `files/<part>/`), its `key`, `sha256` and `bytes` on the dock, and `said`, its `file` message as the program sent it |
| `tables` | the items parts (`rows`, `text_bytes`, `fingerprint` each), `licenses`, `notices` |
| `items` | `texts`, `pieces`, and the items taken by kind, over every part |
| `erasures` | the erasures that had reached the snapshot |
| `on_erasure` | what an erasure that reaches one of its items does: `note` when every part's preparation says `note`, else `stale` |
| `erasures_since` | with `on_erasure` `note`, the erasures that reached one of its items since it was made |
| `made_at`, `code_commit`, `format` | when, from which code of the freight, under which `FORMAT` |
| `stale`, `deleted` | once an erasure reached it, or once its files are deleted |

The items tables are the texts table of a corpus (`depot`, `id`,
`revision`, `kind`, `title`, `authors`, `address`, `licenses`, `tags`,
`notice`, `scores`, `piece`, `quotes`), then `bytes`, what the listing
gives the item, `part`, its part's name, the fields of its `at`, and its
`weight` in the preparation's unit (`null` for a preparation with none).
They are how an erasure finds the deliveries that hold a text. A job holds
a bounded number of the rows of the table part it is making in memory and
the others in local files of its work folder until it writes it
(`freight.job.SPILL_ROWS`), so a job whose preparation says its files late
does not hold every row in memory.

With a cap, a job that would pass it alone is refused before its first
upload. Otherwise it makes room as it uploads, deleting a file at a time:
first the files of a folder that holds no note (left by a job that failed),
then those of a delivery whose deletion is not whole, then those of the
delivery made least recently. A delivery whose files go is marked
deleted. The cap never deletes an adopted delivery, which nothing can make
again, nor a delivery that another one on the dock, or the one being made,
names as an input: their files count, and stay.

A request whose delivery the dock holds, fresh, is never run again. A
stale delivery is made again into the same folder, and the files its note
no longer names are deleted.

## Erasures

The depot marks no delivery. The freight asks the depot
(`depot.api.erasures`) which erasures it carried out since the mark it
saw last there, which the queue's file keeps, and writes what each did into
the note of every delivery whose items hold a text it reached
(`freight.erasures`). It asks before every job, before it answers a
request, and whenever `check` runs, so a delivery is known stale only once
the freight has asked.

What an erasure does to a delivery is its note's `on_erasure`, which the
program's `ready` gives: `stale`, the default, marks it stale, and an input
or a request that names it is refused until the same request makes it
again; `note` adds the erasure to its `erasures_since` and leaves it fresh,
for what models keep using after an erasure, such as a vocabulary
([tokenizer.md](../tokenizer.md)).

The corpora the depot built before the freight stay under `corpora/` of
the dock, each with its record `corpus.json` (`freight.corpora`). The
freight marks stale, at the same moments, every one whose texts table
holds a text an erasure reached; WPT reads them itself, through the dock
(`wpt_corpus.corpora`), and `freight.api` offers no call on them. The
depot marks none of them, so a corpus an erasure reached stays fresh until
the freight's next check marks it ([erasure.md](../erasure.md), "What it
covers").
