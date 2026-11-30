# Data selection

This document covers what WPT trains on: the texts of a depot, the tags
that group them, the snapshots that fix which texts a model may read, and
the corpus the freight delivers for a model order's data section from a snapshot. How a depot stores them is in
[architecture.md](architecture.md), "The depot"; which licenses a text may
carry and how decisions work is in [licenses.md](licenses.md).

## Texts

A text is one piece of final training text, such as an article, a book
or a repository with all its files, with its metadata. Each text is a row of a depot's
`texts` table:

- its text, or, for a structured item, its kind and its content
  ("Items", below);
- its licenses: one or more ids of the depot's licenses, as a choice, so
  one allowed license is enough ([licenses.md](licenses.md), "Licenses
  and notices");
- its notice: the copyright notice exactly as the source gives it, or the
  proof that the work is in the public domain, stored once in the depot
  and shared by every text that gives it;
- its credits: a title, its authors, and the address it came from, each
  optional;
- its tags ("Tags", below);
- its scores ("Scores", below);
- its decisions, in order.

A text holds final text only. A text its source publishes as text, such
as a code file, a record's text field or a plain-text edition, is kept
exactly as the source gives it. When a source publishes a work both as
text and as a page, the text edition is taken. Only a page a source gives
as HTML or wikitext alone is converted, to Markdown that marks its
headings, paragraphs, lists, emphasis, quotes and tables. That Markdown
escapes no character and breaks no line with a backslash. Where a
text came from survives in its address, so changing how a text was made
means making it again from its origin.

A text never changes by itself. A newer version of a work is another
text, under review. An older one stays where it is until someone refuses
it or asks for its erasure ([erasure.md](erasure.md)).

Every change of a text but a decision on it or a change of its tags makes
a new revision of it: a new row under the same id, with the next revision
number (1, 2, 3...) and the depot's change number ("Change numbers",
below). Its rows before stay as they were, and the highest revision is the
current one. A revision holds the small fields (licenses, notice, credits,
scores), the number of the content version it reads and that version's
kind, length in characters and bytes, never the content itself. A
decision on a text is linked to it with the change number it was made at,
and the current revision stores the status its decisions make, so a
decision changes that status and makes no revision.

A text's content is stored apart, as content versions numbered 1, 2,
3..., each with the change number it was made at. A content version never
changes but by an erasure, which cuts its passages from every version
([erasure.md](erasure.md)). Each content version is stored as the ordered
list of its parts, so a text of any size is one text
([architecture.md](architecture.md), "Contents").

Its licenses change only through `depot relicense`, which starts its
decisions over ([licenses.md](licenses.md), "Who decides").

Its content changes through `depot content ID FILE` or the content of
the Texts page of `depot web`: a plain text in a text editor whose find
and replace, by words or a regular expression, works inside that text
only, an item through the form of its kind's schema, which its new content
must still match. Saving is the content change alone, and says so before
the click. The change is a new content version and a new revision that
reads it. It is a decision under review, with the person's declaration,
whose reason the depot writes, `content changed from version OLD to version NEW`. It starts
the text's decisions over, as a license change does
([licenses.md](licenses.md), "Who decides"): the text is under review
again. A snapshot made before keeps reading the content version of the
revision it read. A content that changes nothing writes nothing.

The Texts page can also show a plain text translated, read only, in place
of its editor, so a person can judge a text in a language they do not
read. The translation runs in the browser with Mozilla's models, from the
language Firefox's detector finds in the text, else the one a tag names.
Nothing of it is saved: it is never content, data or training material.

The plain texts of many texts change at once through `depot
content-file FILE`, or `POST /api/texts/content`
([architecture.md](architecture.md), "Two interfaces"). FILE holds one
JSON object per line, one line per text,

    {"id": "my-depot-17", "text": "The text as its source publishes it.", "was": 1}

with `text` the text's new plain text and `was`, optional, the content
version the line was written from: the depot changes the text only while
that is still its current content version, and otherwise leaves it out, so
a file written from an earlier reading never undoes a change made since.
Each text the change changes gets what a change of its content alone gives
it: a new content version, a new revision that reads it, its decisions
started over, so it is under review again, and a snapshot made before keeps
reading the content version of the revision it read. Its credits, licenses, tags and scores stay as they are. The
change is one decision under review for each pair of old and new content
versions, on the texts it moves, with the person's declaration and the
reason `content changed from version OLD to version NEW`. A text whose
content is that already is left out, and the command and the route report
each decision, how many texts changed, how many were left out because
their content is that already, and how many because their `was` no longer
holds, with the first of those. An item's content changes one item at a
time, so a change that names an item is refused. One change names at most
350,000 texts, and is refused whole, writing nothing, for the same reasons
as a change of the credits of many texts below, and when a new text holds a
passage an erasure removed from that text. The depot reads the lines a few
at a time and stores each text in turn, so the program's memory is that of
one text whatever the number of texts.

Its credits, tags and notice change through `depot credits ID` or
"Edit credits" on the Texts page, whose review panel also toggles
tags. The change is a decision under
review, with the person's declaration, whose reason the depot writes,
naming each credit's old and new value. The decisions before it keep
counting, so the text keeps its status
([licenses.md](licenses.md), "Who decides"). A changed notice is stored
once, as on an add.

The credits of many texts change at once through `depot credits-file
FILE`, or `POST /api/texts/credits` ([architecture.md](architecture.md),
"Two interfaces"). FILE holds one JSON object per line, one line per text,

    {"id": "my-depot-17", "title": "owner/repo/src/main.py", "authors": ["Ann Lee"]}

with any of the credits `title`, `authors`, `tags`, `address` and
`notice`. A credit given replaces the text's, `null` clears it, and a
credit left out stays as it is. Each text the change changes gets a new
revision, and the change is one decision under review on all of them, with
the person's declaration, whose reason the depot writes naming the credits
that changed (`credits changed: title, authors`). As for one text's
credits, the decisions before it keep counting, so the texts keep their
status, and a snapshot made before keeps reading the revision it read. A text whose credits would stay as they are is left
out of the change, and the command and the route report how many texts
changed and how many were left out.

A line may also name the values its writer read of some credits, under
`was`:

    {"id": "my-depot-17", "title": "owner/repo/src/main.py", "was": {"title": null}}

The depot changes the text only while each credit named there still has
that value, `null` meaning none, and otherwise leaves the text out. A file
written from an earlier reading of the depot therefore never undoes a
change made since.

One change names at most 350,000 texts. The change holds the depot's
lock while it writes, so a larger set of texts is sent as several changes,
each its own decision, and the depot's other writers wait for one change
at a time only. The depot refuses the whole change, writing nothing, when
a line is not of that shape, when it names more texts than that, when no
text would change, when a text is named twice or is no text of the depot,
or when a text belongs to the upstream of a clone. The depot checks and
applies a change where its lines are, so the program's memory stays the
same whatever the number of texts.

### Titles from a text's source

A text's title comes from its source, by the rule of the kind of source
it came from. Most rules read the text's own row: its address, its notice
or its own text; Project Gutenberg's rule reads the project's catalogue. A
rule that finds nothing leaves the title empty; no title is made up. A
text that has a title keeps it.

- A code file from a dataset of source files (Stack V2 Edu, Stack V2
  HTML), whose address is
  `https://raw.githubusercontent.com/<owner>/<repo>/<commit>/<path>`:
  `<owner>/<repo>/<path>`, as the address writes it.
- A GitHub repository, whose address is `https://github.com/<owner>/<name>`:
  `<owner>/<name>`.
- A GitHub issue or pull request (GitHub Archive): the first line of its
  text, when a blank line or the end of the text follows it.
- A research paper of peS2o: the first line of its text, when a blank
  line or the end of the text follows it. When every line of the text's
  first paragraph but the last ends in a backslash, a hard line break, the
  paragraph is the title, its lines joined by a space.
- A Python Enhancement Proposal: the `Title:` field of the header that
  starts its text, up to the header's next field.
- A Standard Ebooks book: the first `dc:title` of the
  `=== src/epub/content.opf` block inside its text.
- A Bible translation of eBible.org: its notice's text before
  `, eBible.org`.
- A Project Gutenberg ebook: the title Project Gutenberg's catalogue
  `pg_catalog.csv` (https://www.gutenberg.org/cache/epub/feeds/pg_catalog.csv)
  gives the ebook number in the text's address, the last folder of the
  address made of digits alone. A catalogue title of several lines is
  its lines, each trimmed, the empty ones skipped, joined by `: `.
- A PubMed Central article has no title.

A title read from a text is read as its Markdown shows it: a backslash
that escapes a punctuation character is dropped, a hard line break (a
backslash at the end of a line) is a space, and spaces at both ends are
trimmed.

A title read from the first line or paragraph of a text is left empty when
it is longer than 300 characters or holds `\documentclass`: such a line
runs into the text's body.

An author stored as the text of a Python dict, `{'first': 'Jean M',
'last': 'Feugang'}`, is the name its parts make, `Jean M Feugang`: the
parts that are not empty, in the order first, last. An author whose parts
are both empty is dropped, and a text left with no author has none.

The depot's script `packages/depot/scripts/source_credits.py` reads a
depot through the depot's library, read only, and writes the files of
`depot credits-file` by these rules, one family of sources
at a time, in files of at most 350,000 lines. Each line names under
`was` the title or authors it read, so a title set after the reading
stays. It learns which source each text came from from the ledgers of the
run that added them.

### Scores

A text's scores are pairs of a name and a decimal number, under any name,
such as `machine-made` 0.03 or `source-rank` 4. Each score also records the
content version of the text it was made from. A text has at most one score
of each name, and a text without scores has none at all.

Scores change through `depot scores FILE`, or `POST /api/texts/scores`
([architecture.md](architecture.md), "Two interfaces"). One change covers
many texts: FILE holds one JSON object per line, one line per text,

    {"id": "my-depot-17", "scores": [{"name": "source-rank", "value": 4, "content_version": 1}], "remove": ["old-rank"]}

with the scores to set and the names of the scores to remove, each part
optional. A score set under a name the text has already replaces it. Each
text the change changes gets a new revision, and the change is one
decision under review on all of them, with the person's declaration, whose
reason the depot writes naming the scores set and removed. Scoring a whole
depot is so one decision and one new revision per text. As for credits,
the decisions before it keep counting, so the texts keep their status, and
a snapshot made before keeps reading the revision it read. A text whose scores would stay as they are is left out of the
change, and the command and the route report how many texts changed and
how many were left out. The depot refuses the whole change, writing
nothing, when a line is not of that shape, when no text would change, when
a text is named twice or is no text of the depot, when a value is not a
finite number, when a score names a content version the text does not
have, or when a text belongs to the upstream of a clone. The depot checks
and applies a change where its lines are, so scoring every text of a large
depot takes no more of the program's memory and no larger record of the
change than scoring a few.

One score is set on, or removed from, every text a condition matches
through `depot score NAME (--value V | --remove) WHERE`, or `POST
/api/texts/score` on a selection. A score it sets is made from each text's
current content version. It is recorded as a change of scores is, one
decision under review on every text it changes. `depot score-names`,
or `GET /api/scores`, lists every name of a score a text has, with how
many texts have it, read from the depot's counts at once.
`depot score-values NAME`, or `GET /api/scores/{name}/values`, gives
the values the score has across every current text, read at once from
the depot's counts, each to three significant digits: how many have it,
its smallest and largest value, and its most frequent values. The review
panel of the Texts page offers them as its choices.

A filter of the texts takes scores too: the texts that have a score of
each name it gives, its value within the bounds given, each included
(`scores` of a filter, the "Scores" menu of the Texts page's filter bar).

A score's value comes from a person or from a program a person chose,
never from the judgment of another company's AI assistant ("Models in
training", below).

Every other change of a text, a new content version included, keeps its
scores as they are, each still naming the content version it was made
from.

### Measures

`depot measure WHERE --out FOLDER [--lines N]` measures how much of
each plain text the SQL condition WHERE matches is writing, and writes
the two values as scores files of at most N lines (1,000,000 by default)
into the new folder FOLDER, each value made from the text's current
content version; `depot scores` records each file. It only reads the
depot, and leaves items out. The measures read the text alone, never its
tags, its kind or its language (`depot/measures.py`):

- `symbols`: the share of the text's characters that are neither a
  letter, a mark, a digit nor white space, in any script. An underscore is
  a symbol.
- `running-text`: the share of the text's characters that stand in
  ordinary lines. A table row (a line whose first character other than a
  space is `|`) and a heading (`#`) are not ordinary. In an ordinary line,
  the image placeholders (`[image]`, `[image: words]`) and the targets of
  links count for nothing, and a line left without a letter counts for
  nothing.

An empty text has 0 for both, and each value has 4 decimals. A page that
is an infobox, a list of table rows or a skeleton of empty headings has
little running text; prose has close to 1, and most of its characters
are letters. Which values a text must reach is a person's choice, made
by reviewing the texts by their scores; a decision then admits or
refuses the texts a condition on the scores selects.

### Change numbers

Every change of a depot has a number, one past the last: a text added, a
decision, a revision, a snapshot, an erasure. Each revision and each
decision records the number of the change that made it, so the depot can
be read as it was at any change number, which a snapshot names.

`depot add FILE` adds one text, under review, with its licenses,
notice, tags and credits; `depot show ID` shows it with its decisions
and revisions, and `--from N --characters M` shows one passage of a plain
text of any size; `depot sql "SELECT ..."` answers any read query over
the depot's tables. `depot web` does the same as pages
([architecture.md](architecture.md), "Two interfaces").

Duplicate texts are kept. Nothing judges a text's content: people decide
on it ([licenses.md](licenses.md), "Who decides").

### Kinds and items

Every text has a kind, and a kind is a format: how its content is written
and which training step reads it. What a text is or where it comes from
(a book, code, a forum) is a tag, never a kind ("Tags", below). A text's
kind is set when it is added and never changes: a change of content keeps
it, and a change that names another kind is refused; to have the same
work in another kind, add a new text.

A plain text, of kind `plain`, is a text read as it is: its row holds its
`text`, and its content is stored as it is, never as JSON. A structured
item is a text of any other kind: its content is JSON, its row holds its
`content` and no `text`, and a binary file inside the content is written
in base64. The depot's `kinds` table holds each kind's meaning and the
JSON Schema its content must match (for `plain`, a JSON string, which
every text is), and the depot checks every item against it when it is
added. A new depot starts with five kinds:

| Kind | What it is | Who reads it |
| --- | --- | --- |
| `plain` | a text read as it is | the `read-text` step, as text windows |
| `conversation` | a conversation in the chat format ([chat-format.md](chat-format.md)) | the `answer-as-assistant`, `answer-as-assistant-dft`, `answer-as-assistant-neftune` and `answer-as-assistant-anchored` steps |
| `task` | a task for agentic training: what it asks, its starting files and its check ([training.md](training.md), "Tasks") | the `finish-tasks` and `finish-tasks-with-less-writing` steps |
| `rating` | a person's pass or fail on one attempt of a `wpt eval` run | no step: a measure only |
| `probe` | a question to ask a model and the patterns that flag a reply as alarming | no step: a measure only |

An item gets the same licenses, notice, credits, tags and decisions as a
plain text. Kinds are a closed list, the rows of `kinds`: the depot's
counts, a snapshot's summary and the web app's pages count each kind on
its own. The kind of a text is picked once, from cards on the "Add a text"
page, and its page names it beside the title as a plain word: a text keeps its kind. Each training step names the kinds it reads ([training.md](training.md),
"Steps"), and a corpus keeps the texts of each kind in text files of
their own ("Corpora", below).

## Tags

Tags say what a text is. A tag is a language code or a word. Names are
flat: a tag has no parent, and a share for a wider area names one of its
tags ("Shares", below).

Tags are free text for everyone, AI assistants included: a text takes any
tag that says what it is, and a new tag needs no change anywhere first.
The table below lists tags in use, and the notes after it give the meaning
each of them has.

| Family | What it says | Tags |
| --- | --- | --- |
| Form | the kind of document | `novel`, `short-story`, `poetry`, `drama`, `essay`, `letters`, `speech`, `biography`, `memoir`, `diary`, `scripture`, `encyclopedia`, `dictionary`, `textbook`, `research-paper`, `news`, `periodical`, `government`, `manual`, `guidebook`, `conversation`, `web`, `code` |
| Subject | what it is about | `history`, `philosophy`, `religion`, `mythology`, `politics`, `economics`, `society`, `law`, `education`, `language`, `art`, `music`, `travel`, `nature`, `agriculture`, `cookery`, `medicine`, `science`, `biology`, `physics`, `chemistry`, `mathematics`, `astronomy`, `earth-science`, `engineering`, `computing`, `technical`, `warfare` |
| Fiction genre | the kind of story and its readers | `adventure`, `romance`, `mystery`, `science-fiction`, `fantasy`, `horror`, `historical-fiction`, `humour`, `children` |
| Broad group | a wide grouping of books | `literature`, `books` |
| Period | when the text was written | `ancient`, `medieval`, `early-modern`, `19th-century`, `20th-century`, `21st-century` |
| Text state | how the text reached the depot | `scanned`, `translated`, `verse-numbers` |
| Code language | the programming language of a file | `code-<language>` |
| Length | how big the work is | `short`, `medium`, `long`, `huge` |
| File format | the format of the file the text came from | `format-html`, `format-xhtml`, `format-text`, `format-markdown`, `format-code`, `format-records` |
| Structure | what the text holds | `with-images`, `with-tables`, `with-footnotes`, `with-dialogue` |

A word that is also a language code means the language, so a topic never
takes a language code in use: `warfare` has that name because `war` is
Waray's code. The exceptions are `law` and `web`, which are topics.

Meanings the word alone does not give:

- `memoir`: a first-person account of the writer's own life.
- `periodical`: one issue of a magazine or a journal.
- `government`: published by a government or a public body.
- `science`: science with no narrower subject stated.
- `technical`: technical writing outside the other subjects.
- `literature`: literary works, and writing about language and literature.
- `books`: books outside `literature`.
- `ancient`: written before 500. `medieval`: from 500 to 1499.
  `early-modern`: from 1500 to 1799. Each century tag covers its own
  hundred years.
- `scanned`: machine-read from paper, so it can hold reading errors.
- `translated`: a translation of a text first written in another language.
- `verse-numbers`: each verse starts with its reference.
- `code-<language>`: the language's name in Linguist, GitHub's list of
  languages and their file endings, in lower case. `+` becomes `p`, `#`
  becomes `sharp`, and any other character that is not a letter, a digit
  or `-` becomes `-`.
- `short`: under 100 KB. `medium`: from 100 KB to 1 MB. `long`: from 1 MB
  to 1 GB. `huge`: over 1 GB.
- `with-tables`: holds at least one table. `with-footnotes`: holds at
  least one footnote. `with-dialogue`: a large part of it is speech
  between people.

Tags are plain stored data. Nothing computes the Length, File format or
Structure tags: whoever adds a text writes the tags it has, and the depot
keeps them as written.

A hand-picked selection of texts is a tag: tick the texts on the Texts
page of `depot web` and add a tag to them, or remove one, from its bulk
bar (`POST /api/texts/retag`). Existing tags are one click each, and only a
new tag is typed. The change is one decision under review on every text it
changes, whose reason the depot writes, `tags changed: added x; removed y`,
and each text keeps its status. A text's tags are kept beside it, never
as a revision of their own: each text it changes gets a row for each tag it
gains or loses, a row of its decisions, its rows in the tag listings and
the copy of its tags on its current revision written again in place, and no
new revision, so the page shows the texts changed, the rows and bytes written and the time
before the confirming click, and refuses to write when that cost grew
since it was shown. From the command line, `depot retag WHERE --add T
--remove T` makes the same change over every text an SQL condition
matches: it says the same cost and writes only with `--yes`. A text a
change would leave as it is gets nothing. In a clone, a change that reaches a text the upstream owns is refused whole.

## Snapshots

A snapshot is a change number, named by the UTC time it was made: the
texts admitted at that change, each read at its revision as of it, so it reads the same whatever
its texts did since. A model order names the snapshot its corpus is built
from ("Corpora", below), so a snapshot is what fixes the texts a model may
read. A snapshot holds every admitted text of every kind; an order chooses
among them by kind and by tag.

`depot snapshot new [--note TEXT]`, or "Make a snapshot" on the
Snapshots page of `depot web`, makes one of the texts admitted now.
The depot names it by the UTC time it makes it, `YYYY-MM-DDTHH-MM-SSZ`
(`2026-11-26T14-03-27Z`): a second snapshot made in the same second waits
for the next one, so a name is unique among the snapshots of the depot that
made it, and a clone's own snapshot may bear a name its upstream uses. A
snapshot with another name, such as one the upgrade to format 13 made,
keeps it. The page shows what making it
takes (its texts, the time and the disk) before the one confirming click;
it runs as a job of the heavy lane, one at a time
([depot-web.md](depot-web.md), "Jobs and downloads"), and reads the change
current when it ends, which its page then shows. Making one reads no text: its
texts come from the index of the admitted texts and its summary from the
depot's counts ([architecture.md](architecture.md), "Snapshots"), so it
stores a fraction of a byte a text and reads several hundred thousand
texts a second.
`depot snapshot list` lists them and `depot snapshot show NAME`
shows one.

A snapshot keeps its texts as sets of the numbers of their ids, one for
each part and each depot whose texts it holds, each with its bound: the
change of that depot's numbering its texts are read at. A snapshot made
now has one part, read at its change for the depot's own texts and, in a
clone, at the change of the upstream's numbering its pulls had brought by
then. A snapshot the upgrade to format 13 made from a dataset has one part
for each library the dataset read, in its order, and a text several parts
hold is read in the first of them. Its summary says what it holds by kind,
by tag, by plain tag set, by license and by depot, in texts, characters
and bytes, so a part's code reads the summary and never counts the
texts again.

A snapshot is never changed, renamed nor removed. An erasure cuts its
texts in place and removes a text whole without touching the snapshot:
reading it skips the removed text and counts it, and its page says how
many texts erasures reached since ([erasure.md](erasure.md)). A text
refused after a snapshot stays in it.

The page of a snapshot shows its name, its change, its digest with a copy
button, what it holds by kind and by tag, and the texts erased since: what
an order's data section names it by.

### A snapshot's digest

A snapshot's digest is the SHA-256, in hexadecimal, of these bytes, which
depend on its numbers alone, never on how a roaring library lays them out,
so anyone holding the sets (`GET /api/snapshots/{id}/sets`, or a clone)
recomputes it with any tool:

    b"wpt-snapshot-1\n"
    the snapshot's change (at_change) in decimal, b"\n"
    then for each set, in the order of its part, then of its owner's name
    compared by its UTF-8 bytes:
        the part in decimal, b"\n"
        the owner's name in UTF-8, b"\n"
        the bound in decimal, b"\n"
        how many numbers it holds, in decimal, b"\n"
        its numbers in increasing order, each as 4 bytes, an unsigned
        integer in little-endian order

A decimal number is written in ASCII digits with no sign, no leading zero
and no separator. A number above 2**32 - 1 cannot be held, and making a
snapshot of a depot that holds one admitted is refused. A clone and a pull
check every snapshot they receive against its digest, the freight checks
the request's digest against the snapshot's, and a read checks the sets once in
each process.

## The data section of a model order

A model order's data section, written in a model family for its sizes
([model.md](model.md), "Model families"),
says what its corpus takes: the depot by its public address, the snapshot
by its name with the change and digest it reads, the parts its corpus is
made of (`roles`, see "The parts of a corpus"), its shares, the exponent
of its balancing by tag (`alpha`, see "Balancing by tag"), the size of
its pretraining part (`total_tokens`), the size of its fine-tuning part
(`finetune_tokens`), both in tokens, each part sized by their bytes (see
"The parts of a corpus"), and its vocabulary:
`{"sha256", "size"}`, one the dock holds, or `{"size", "sample_bytes"}`,
one learned for the section from that many bytes of the plain texts of its
snapshot, chosen with its shares and alpha ([tokenizer.md](tokenizer.md), "A
vocabulary in an order"). It never picks single texts: a hand-picked
selection is a tag, which a share names.

`wpt build-resources ORDER` asks the freight for the section's vocabulary
and corpus, each part of them chosen by the rules below, which are WPT's
code (`wpt_corpus.parts`) sent in the request and run by the freight
([api/freight.md](api/freight.md)), and `wpt train ORDER` finds both on
the dock.

Orders are files a person keeps; the depot reads no code repository. The
snapshot's page gives the name, change and digest its data section
writes.

### Shares

Shares are optional and ordered, each a tag and a share of the bytes
(`0.3` is 30%), each share from 0 to 1, each tag once, their sum at most 1
and not 0. A text counts for the first share whose tag it has. A text that has none of the
shares' tags is left out. Without shares, every plain text is taken, as
one pool.

Inside a share, its part is balanced over the tags its texts carry, the
share's own tag left out; without shares, the one pool is balanced over
every tag (see "Balancing by tag"). Every tag counts alike, languages and
length tags such as `long` or `huge` included: the rule reads the texts'
tags and nothing else. A pool a delivery keeps whole without a size takes
every text it holds.

WPT's rule (`wpt_corpus.parts.shares`) brings the shares to their
proportions, and each share's tags near their targets, without repeating
a text.
Without a size (`total_tokens`), it finds the share with the fewest bytes relative to
its proportion and keeps every text of that share; each other share fills
its proportion of the scarcest share's bytes, a piece of a long text
counting for its share of the text's bytes, split evenly among its
pieces. The bytes of each share come from
the snapshot's summary, as the items' share does (see "Corpora"). With a size, each share fills
its part of it. A text enters a corpus once at most, whole or as some of
its pieces. The order depends on
the texts' ids alone, so the same snapshot gives the same corpus, and a
change of the size keeps its order. What a part's selection answers, in
the delivery note, counts the texts it took and the conversations it left
out for their quotes (`left_out`).

A share with no text fails the part. Shares apply to plain texts only:
only a size trims conversations and tasks, to their natural share of it.

### Balancing by tag

A pool of plain texts whose budget is smaller than what it holds splits
that budget over its tag sets: a tag set is the tags a text carries, the
share's own tag left out, and every text of a tag set has the same tags.
The bytes of each tag set come from the snapshot's summary, less what the
parts before took. The balancing (`wpt_corpus.parts.balance`) knows no
tag's meaning and no list of tags: it reads the bytes of each tag set and
nothing else, so it works on any depot.

The tags' structure comes from those bytes. A tag lies inside another
when at least 99 percent of its bytes also carry the other and the other
holds more bytes (between two tags of the same bytes, the one whose name
comes later). A tag's parent is the smallest tag it lies inside, so the
tags form a tree. A tag inside no other is a child of the pool itself,
and so are the texts that carry no tag, as one more child. Tags whose
texts do not overlap, such as two languages, are siblings, and so are
tags whose texts overlap without one lying inside the other. A text
counts for each of its tags.

Each tag aims at a part of its parent's target, the pool's target being
its budget. Among siblings, each one's part follows its bytes over its
parent's raised to the order's `alpha`, scaled so the siblings together
keep the share of their parent their texts hold together. `alpha` is a
field of the data section, from 0 to 1, 0.7 when the section names none:
1 keeps the snapshot's own proportions, 0.5 takes their square root, and
0 gives siblings equal parts. Below 1, a big tag stays the biggest and a
small one gets more than its natural share.

The balancing then finds, for each tag set, the fraction of its bytes the
part takes, from 0 to 1, so that no text is taken twice. It starts from
the same fraction for every tag set and repeats one round: each tag set's
fraction is multiplied by the mean, over its tags, of each tag's target
over the bytes the fractions give the tag now; the fractions are then
scaled so the pool takes its budget, every fraction that would pass 1
held at 1 and its excess shared by the others. It stops once a round moves
at most a millionth of the budget, or after 10,000 rounds. The targets
need not be reachable together: a tag that holds less than its target
gives all it has, and siblings that overlap ask for more than their
parent holds, so every tag ends near the same multiple of its target. The
fit is an approximation, and gives the same fractions for the same tag
sets whatever the machine: its sums run in a fixed order, and the targets
are rounded to 12 significant digits.

Each tag set's part of the budget is its fraction of its bytes, rounded
down to a whole byte; the bytes the rounding leaves go one each to the tag
sets it cut the most, so the parts add up to the budget. Each tag set then
fills its part in the snapshot's order (see "Filling a part").

### Filling a part

Every pool of a part fills the same way: the items' share and each tag
set of a pool of plain texts (see "Balancing by tag"). The texts
come in the snapshot's order. A text that fits what is left of its part is
taken. A text that would pass it is left out, and the next text is tried.
A part closes once what is left of it is at most a thousandth of it, or
once a thousand of its texts in a row did not fit. The part stops reading
once every part is closed. A smaller part takes the same texts as a
larger one up to the first text it leaves out; past it, it takes only
what fits what is left of it. The tag sets of a pool fill side by side in
one walk of the order, each its own part, so a smaller size takes the
start of each tag set's texts, each tag set's part following the size.
A tag set whose part is smaller than each of its texts takes none of
them, so a pool of many small tag sets of long texts holds less than its
budget.

WPT's parts choose on bytes, the bytes the snapshot's rows give, and ask
the preparation for no weight. The freight keeps the items a part's code
chose in its job's work folder, so a job cut short takes the same texts
when it goes on, and fails when the code, run again, chooses others.

### Long texts

A plain text longer than 1,048,576 characters, such as a repository the
depot holds as one text, comes into a corpus as pieces of about that
length (`depot/pieces.py`). The depot keeps the text whole. A piece
ends right before a line that begins with `=== `, the line that begins
each file of a repository, when one comes within the next piece's length;
otherwise before the first line start there, or at the length itself when
the text has no line break there. Each piece has its own place in the
snapshot's order and counts as a text of its own for every part, so a long
text spreads through the corpus, and a corpus of any size takes about its
share of it. Each piece counts for its text's tag set as a text of its
own. An item is never cut.

### Parts

A request to the freight makes a delivery of one or more named parts, in
order, each with the code that chooses its texts and the code that writes
them ([api/freight.md](api/freight.md), "A request"). The freight knows a
part only by its name and its code, and never what it is for: what a part
means, and every rule it follows, is the business of its code.

The freight runs the parts one after the other, in the order given. It
tells each part which texts the parts before it took: each row it hands
out names the earlier part that took its text, and the part can ask what
they took in all, by kind and by plain tag set, to measure what is left
without reading every row. Whether a part leaves those texts out is its
code's choice. WPT's parts all leave them out, whole or as some of their
pieces: once one piece of a long text is in a part, no later part takes
any piece of it, and what a part may take is the snapshot's summary less
what the parts before it took.

A conversation is taken in one of WPT's parts only with every passage its
excerpts quote in that same part (see "Conversations that quote texts"):
one that quotes a text an earlier part took is left out of the later ones
(`quoted text left out`), so no passage of a text reaches a second part
through a conversation.

The delivery note counts each part apart (`parts`: what its selection
answered, its items, weight and bytes, what its preparation answered),
and each row of its items table names its part. The key covers each part's
name, code and settings, so a change to the code of a part makes another
delivery.

The rule reads texts by their id: two editions of one work held as two
texts of the depot can fall in two parts.

### The parts of a corpus

WPT makes the corpus of an order of parts (see "Parts"), each with its
rules in its code (`wpt_corpus.roles`, `wpt_corpus.parts`), never in an
order. An order's data section only says which parts its corpus has
(`roles`; left out: `held_out` and `pretrain`) and the sizes the rules
leave to it. The parts run in this order:

| Part | What it holds | Its shares and balancing | Its size |
| --- | --- | --- | --- |
| `held_out` | plain texts that no training reads, to measure a model on | the section's shares and `alpha` | `HELD_OUT_BYTES`, 64 MiB of the bytes the snapshot's rows give its texts, the same for every corpus |
| `pretrain` | plain texts, what the steps that read text windows learn from | the section's shares and `alpha` | the bytes of `total_tokens` |
| `finetune` | conversations and tasks, what the steps that read them learn from | none, and no balancing | the bytes of `finetune_tokens`; left out: every conversation and task left |

Every part is sized in bytes, the bytes the snapshot's rows give its
texts: an order's size in tokens becomes bytes at the bytes per token
measured for its vocabulary, 2 percent more (`wpt_corpus.roles.part_bytes`;
[tokenizer.md](tokenizer.md), "Bytes per token"), and the part's settings
keep the size in tokens beside it. How many tokens a part holds is known
once training makes its tokens ("Tokens at training time"), and a step
reads what it holds.

`pretrain` is always one of the parts, so `total_tokens` keeps meaning the
plain text the model reads; `finetune_tokens` without `finetune` is
refused.

A corpus with a held-out part asks for a `total_tokens` of at least
`HELD_OUT_MIN_TOKENS`, which is `HELD_OUT_BYTES` as a count of tokens,
some 67 million. The pretraining part is then sized at least four times
the bytes of the held-out part, so the held-out part is at most a fifth of
the plain text when the snapshot holds enough. An order
that asks for fewer tokens names its parts without `held_out`
(`["pretrain"]`), as the small test orders do, and its models are measured
on nothing held out, unless they start from a model whose corpus has a
held-out part and learn no plain text: that part measures them
([evaluation.md](evaluation.md), "Writing a test"). The check of the orders (`ci/data.py`) and
`wpt build-resources` refuse a held-out part in a smaller corpus, the
second before it asks the freight for anything.

The held-out part comes first and is sized in bytes, so it reads nothing
of the sizes or the parts after it: two corpora of one snapshot, one set
of shares and one `alpha` hold exactly the same held-out texts, whatever
their sizes, and a model is measured on texts it never read. The
held-out part is balanced by tag as the pretraining part is, on its own
size, and the pretraining part balances what the held-out part left. Bits per byte measured on 2 MiB is known to about 1.7
percent, too coarse beside the gaps between the variants it compares; its
error shrinks as the square root of the text measured, so 64 MiB, 32 times
as much, brings it to about 0.3 percent. 64 MiB is some 16 million tokens
at four bytes a token, about a seventieth of the text of an order of a
billion tokens.

A training step reads the part it names (`PART` in its file;
[training.md](training.md), "Steps"): the steps that read text windows the
pretraining part, as they read the start of the corpus (each size of a
model family reads its first part of it), the steps that read
conversations and tasks the fine-tuning one. A step never finds a part by
the kind of its texts, so two parts may hold conversations. Of the
held-out part, the record training is given names the token files of its
plain text alone, which the steps that read text windows measure their
validation loss on and never train on, and the texts a model learned from
(`CREDITS`, `provenance.json`) never name one of its texts. One of the
corpora the depot built under `corpora/` is all of it its pretraining
part, read as a whole, every step reading its kinds there, and has no
held-out part.

The fine-tuning part holds no plain text, so a conversation that quotes a
text is left out of it (`quoted text left out`): only conversations that
quote nothing reach it.

The rule reads texts by their id: two editions of one work held as two
texts of the depot can fall in two parts, one held out and one trained
on.

A vocabulary an order learns is asked for apart, a delivery of one part,
`vocabulary`, from `sample_bytes` bytes of the plain texts of the snapshot
with the section's shares and `alpha` (see "The data section of a model
order"). Its sample is chosen as the held-out part is, on a larger size,
so each of its tag sets begins with about the texts the held-out part
takes of it: a learned vocabulary has read them, though the model's
weights have not. A vocabulary named by its sha256 was learned elsewhere.

`wpt eval`'s test `bits_per_byte` measures a model on the held-out part
of its corpus ([evaluation.md](evaluation.md)).

### Choosing in a snapshot again

A snapshot names the change number it reads and the texts it holds, and a
depot keeps every revision, so the same request on a snapshot chooses the
same texts whatever its texts did since. Only an admitted erasure changes
that choice: the texts it removes are gone, and the passages it cuts are
cut in every revision ([erasure.md](erasure.md)).

## Corpora

`wpt build-resources FAMILY:SIZE` asks the freight for the corpus of a
size of a model family: a request whose parts are written as texts by
`wpt-texts`, which the freight delivers on the dock (`DOCK`), what
training reads once it has made their tokens ("Tokens at training time") ([api/freight.md](api/freight.md),
[api/preparation.md](api/preparation.md)). The depot builds no corpus. The
order names this depot, or the upstream it follows, by its public address,
and a snapshot of it by name. A rented GPU machine only reads the corpus
and trains ([machines.md](machines.md)). The request carries the order's
data section: the snapshot (its name, and the change number and digest it
reads, which the freight checks), the parts of the section in order, each
with its code and settings (see "The parts of a corpus"). A corpus names
no vocabulary. What follows describes how one part is chosen and
written. A snapshot
whose change number or digest is not the request's refuses the request
and names both: "snapshot S of depot D reads change N with digest H; the
request says M, G".

The freight hands a part's selection the snapshot's rows in the
snapshot's order (see "The order" below), from the depot's listing, and
reads a text, at its revision as of the change number its part of the
snapshot reads, only when the code asks for it or chose it. WPT's rule
reads the bytes of each tag set from the snapshot's summary and chooses as
it walks the order once, reading no content to choose (see "Balancing by
tag"). The
preparation writes its text files as the items come; the freight uploads each to the dock as soon as
the program says it is complete, with the part of the items table that
lists its texts, and deletes the local copy, so the local disk a job takes
stays bounded whatever the snapshot's size. A job cut short goes on from
the first text after the last text file uploaded, from a state named by
its delivery key, and writes the same bytes as a job that never stopped;
when an erasure reached the snapshot meanwhile, it starts over.

What the corpus may take comes from the snapshot's summary, read at once:
the bytes and texts of each kind and of each set of tags of its plain
texts. A plain text counts once, for the first share whose tag it has.
Conversations and tasks together have their natural share of the size:
the share they hold of the UTF-8 bytes of the corpus without a size
(every conversation and task the kinds take, and the plain texts the
shares keep, see "Shares"), rounded down to a whole byte, so every size
has the mix of the corpus of every byte. The items fill that share in
the snapshot's order (see "Filling a part"), each weighing the bytes its
row gives. Each share then fills its proportion of what the items left,
or, without shares, the plain texts fill all of it, each balanced by tag
(see "Balancing by tag"). Without a size, every conversation and task is taken. The
program's result gives the bytes the plain texts and the items hold
(`plain_bytes`, `items_bytes`).

WPT's rule chooses nothing by score. `wpt-texts` keeps:

- every plain text (kind `plain`), as its content, in the text files of
  kind `plain`; a long text as its pieces, each a row of its own, named by
  its text's id, `#` and its number (`depot-12#3`);
- every conversation whose quoted texts its part took (see
  "Conversations that quote texts" below), as its JSON, its excerpts
  written as the passages they quote, in the text files of kind
  `conversation`;
- every task, as one line of `tasks.jsonl`.

Its result lists the text files by kind (`files`, `{"plain": [...],
"conversation": [...]}`), and the freight puts each part's files under the
folder of its name, so a reader finds the files of one part and one kind
and nothing else. Items of the kinds a part does not take are not taken.

### Tokens at training time

Training turns a corpus delivery's texts into tokens with the vocabulary
its order names, before any step runs (`wpt_corpus.tokens`, called by
`wpt train` and by `wpt eval`'s `bits_per_byte`). Every row goes through
the model's formats (`wpt_formats.render`; [chat-format.md](chat-format.md)):
a plain text or a piece becomes its tokens followed by the end-of-document
token, a conversation the tokens of the chat format. Each text file
becomes one token file of the same rows in the same order
(`wpt_corpus.shards`), which the steps read. The tokens of a part are kept
in the dock's cache, under a key of the delivery's id, the vocabulary's
sha256 and the formats' fingerprint (`wpt_formats.fingerprint`), then the
part:

- `cache/tokens/<key>/<part>/<kind>-NNNNN.parquet`: the token file of the
  text file of that name;
- `cache/tokens/<key>/<part>/<kind>-starts.bin`: each row's first token
  over the token files of its kind, as unsigned 64-bit numbers, which the
  notice of a model reads to know which plain texts it learned from;
- `cache/tokens/<key>/<part>/tokens.json`: what the part holds as tokens,
  written last.

A part whose `tokens.json` the dock holds is read from it; another is
made whole, and the run says how long it took. The files of a part are
made on four threads: 200 MiB of source code, with a vocabulary of 8,192
entries, take about 5 seconds (7 on one thread). The fingerprint a
training step reads for a kind covers the texts the program wrote, the
vocabulary and the formats, so another vocabulary or another chat format
trains again.

### The order

The texts go in the order of their export keys, a hash of each text's id,
so that any first part of the corpus is drawn from all of it. A piece's
key is the same hash of its name. The depot's listing finds the long texts
through an index of its long content versions, so it never reads every
text to find them. A snapshot can hold a number in several parts (a part
for each library of the dataset an upgrade made the snapshot from): the
text is taken once, read as of its first part's change number. Texts of
one key go by their depot's name, then their number, then their piece.
The order depends on nothing but the snapshot, so the sizes of a model
family that share a corpus read it in the same order, each its first part
([model.md](model.md), "Model families"). The order takes 8 bytes a text in
memory, and at most 16 while it is made.

### What a corpus holds

The rows of a corpus name each text's depot by the name of the depot that
made the snapshot, never by a file or an address, so the same snapshot
gives the same bytes wherever its file is, and a clone holding its
upstream's snapshot gives the same corpus. The delivery note names the
depot by the address the request names, which on a clone is its
upstream's, and the snapshot by its id, name, owner, change number and
digest.

A corpus says everything about what it holds, even once the depot it read
changes or vanishes. Beside its token files and `tasks.jsonl`, under
`files/`, its delivery holds these tables:

- the items tables: every text it took, in parts, with its depot's name
  (above), its id there, its revision, its kind, its credits, licenses and
  tags copied, its scores copied with the content version each was made
  from, its notice, and its row among the rows of its kind (`row`; the
  steps that read conversations and tasks pick them by tag from these
  tables); a piece
  taken has a row of its own with its text's credits and its number
  (`piece`, empty for a whole text); a conversation's row names the texts
  it quotes (`quotes`), each in the corpus with its own row, credits,
  licenses and notice, so a model that learned the conversation credits
  the texts it quotes;
- `licenses` and `notices`: the license texts and notices those texts
  name, copied from the depot.

Everything goes under `deliveries/<delivery key>/` on the dock, with the
delivery note, `delivery.json`, written last, so a job that fails leaves
no delivery ([api/freight.md](api/freight.md), "A delivery on the dock").
The delivery key covers the snapshot's digest and change, and each part's
name, the code of its selection and preparation and their settings,
never the address the request came from, so a clone and the server key
the same corpus, and another size or code goes into another folder. Two
vocabularies read the same corpus. The delivery id covers the key, every file's content and every row of
its tables, so the same request is answered with the delivery the dock
holds and writes nothing. When an erasure reached the snapshot, the same
request makes the delivery again into the same folder, with a new id, and
the files of the note it replaces that it no longer names are deleted. The
result also gives a fingerprint of the texts the corpus holds of each kind
a training step reads, `plain`, `conversation` and `task`
(`fingerprints`), which training joins to the vocabulary and the formats,
so a step's result depends on the kinds it reads alone
([training.md](training.md), "Step results and reuse").

An erasure carried out while a job runs is checked once the job ends:
when it reached a text the corpus took, the delivery is written stale.

`wpt train` reads the corpus it is given, or else the corpus delivery its
order names on the dock, and without one the latest corpus under the
dock's `corpora/` made for the order's snapshot, shares and size,
which the depot built before the freight; with neither it refuses and says
to run `wpt build-resources` ([training.md](training.md), "Training").
A corpus under `corpora/` is all of it its pretraining part and has no
held-out one.
Training never builds or queues anything. A corpus is a cache: the same
request on the same snapshot gives it again, so a model's reproducibility
rests on the depot's address, the snapshot and the order, never on a kept
corpus.

### Conversations that quote texts

A conversation depends on every text its excerpts quote
([chat-format.md](chat-format.md), "Excerpts"), which nobody declares: the
part's code reads them from its excerpts. WPT's parts take a conversation only
when, for each excerpt:

- it takes the quoted text, from the conversation's own depot; of a text
  taken as pieces, every piece the passage lies in;
- the selector matches exactly one place of the content version of the
  quoted text it took.

Otherwise the conversation is left out, whatever left the quoted text out:
the size, the shares, the snapshot, the kinds or an erasure. The rule reads
the depot alone, with no model, so the same depot gives the same corpus.
A part chooses its plain texts first, in the snapshot's order, keeping
which ones it took, and then the conversations, in their own order, each
counting only the texts its own part took. A conversation left out still
counted for the items' part of the size, so a part with a size holds fewer
bytes of items by as many. What the part's selection answers counts these
conversations in `left_out`: `quoted text left out` and `quote unmatched`.
The freight asks the depot where a selector matches (`depot.api.matched`)
when the code asks, and records in a conversation's row the texts it
quotes (`quotes`), whatever the code made of them.

## Languages and translation

As many languages as possible, plus translation as a capability. Clean
parallel text is scarce. It comes from:

- public-domain works and their public-domain translations, aligned by
  sentence;
- texts published in several languages under a license on the allowed list
  ([licenses.md](licenses.md));
- translations people add to a depot, under their declaration
  ([licenses.md](licenses.md), "Who decides").

## Models in training

WPT's own models may be used in training, their output included: as a
reference a reward compares with, such as a model's own full attempt in
the terse-versus-full reward of the `finish-tasks` step
([training.md](training.md), "Rewards"), as a draft a person edits or
confirms ([chat-format.md](chat-format.md), "Model drafts"), or as
`answer-as-assistant` conversations made of its attempts that passed
their task's check. Every such use says exactly what the WPT model did, so
it is open to review.

Other companies' models stay forbidden as a source and as a judge: no
text they write of their own enters the data or the training, and they
take no role in it as data, a simulator or a judge. Another company's AI
assistant may carry out work on the data that a person directs: set the
scores or other fields that person decided, run the program the person
chose to compute scores, apply an edit the person described exactly (for
example removing stray backslashes), find texts and show them for review,
or sum up what a text says. It may also choose a text's tags. It never
acts as a judge: it does not choose a score by its own judgment, admit or
refuse a text, or decide what a text is worth. It writes no text into the
data unless a person said exactly what to write, and a person reviews what
it wrote. Synthetic data not made by a WPT model is forbidden too; puzzles
and tasks a program generates are not that kind of synthetic data
([licenses.md](licenses.md), "No distillation from another company's
model").

## Model size

The repository is orders, scripts and environment setups usable for any
model size. Flags and features let a smaller model train on a subset (for
example a computer-use subset for every training step).
