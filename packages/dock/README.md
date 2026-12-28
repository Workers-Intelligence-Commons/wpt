# wic-dock

The dock is a service that keeps what machines made: files, JSON records,
results that can be made again, and the logs of runs. Anyone may read what
it holds. Writing and deleting need a token.

`openapi.yaml` describes everything another program may ask of it, and is
all a caller needs.

## Running it

```
dock serve [--host H] [--port P]
```

It listens on `127.0.0.1:8001` unless told otherwise. Its settings come from
the environment, else from the `.env` file of the working folder.

| Setting | What it says |
| --- | --- |
| `DOCK_STORE` | where the service keeps its files: `file:///path`, a folder that exists, or `s3://bucket/prefix`, an S3-compatible bucket |
| `DOCK_STORE_ACCESS_KEY_ID`, `DOCK_STORE_SECRET_ACCESS_KEY` | a bucket's keys, both needed |
| `DOCK_STORE_SESSION_TOKEN`, `DOCK_STORE_ENDPOINT_URL`, `DOCK_STORE_REGION` | a bucket's session token, its endpoint when it is not AWS, its region (`us-east-1` by default) |
| `DOCK_TOKENS` | the file of who may write |

The tokens file has one line for each caller, its name then the SHA-256 of
its token, so the file never holds a token. The service reads it when it
starts. `printf %s "$TOKEN" | sha256sum` gives the second part.

One service runs on a store at a time. On one machine a second one refuses
to start. Nothing stops one started on another machine over the same bucket,
so never start it: each would add to the logs of runs without knowing what
the other added.

An upload is gathered on the service's own disk before it takes its place,
in `.local/incoming/` of the store's folder, or in the user's cache folder
for a bucket. That disk needs room for twice the largest files sent at the
same time.

## Asking it from a terminal

`DOCK` gives the service's address, such as `http://127.0.0.1:8001`, and
`DOCK_TOKEN` the caller's token, which only `put` needs.

```
dock find PREFIX
dock fetch KEY [--sha256 S] [--out FILE]
dock put KEY FILE
```

## How the code is cut

- `dock.service` reads and checks what a request asks. Nothing below it
  knows HTTP.
- `dock.store` finds, reads and puts files in place. `dock.runs` does it for
  the logs of runs.
- `dock.kinds` holds the places files can be kept in, and the few file
  operations each supplies.
- `dock_app` is the command.
- `dock.api` is the dock without its service, inside the caller's process,
  for callers that do not ask the service yet.

## Tests

```
uv pip install -e . --group test
pytest
```
