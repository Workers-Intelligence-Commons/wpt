from http import HTTPStatus
from typing import Any, cast
from urllib.parse import quote

import httpx2

from ...client import AuthenticatedClient, Client
from ...models.problem import Problem
from ...types import UNSET, File, Response


def _get_kwargs(
    run: str,
    name: str,
    *,
    body: File,
    writer: str,
    sequence: int,
) -> dict[str, Any]:
    headers: dict[str, Any] = {}

    params: dict[str, Any] = {}

    params["writer"] = writer

    params["sequence"] = sequence

    params = {k: v for k, v in params.items() if v is not UNSET and v is not None}

    _kwargs: dict[str, Any] = {
        "method": "post",
        "url": "/v1/runs/{run}/files/{name}/lines".format(
            run=quote(str(run), safe=""),
            name=quote(str(name), safe=""),
        ),
        "params": params,
    }

    _kwargs["content"] = body.payload
    headers["Content-Type"] = "application/octet-stream"

    _kwargs["headers"] = headers
    return _kwargs


def _parse_response(
    *, client: AuthenticatedClient | Client, response: httpx2.Response
) -> Any | Problem:
    if response.status_code == 204:
        response_204 = cast(Any, None)
        return response_204

    response_default = Problem.from_dict(response.json())

    return response_default


def _build_response(
    *, client: AuthenticatedClient | Client, response: httpx2.Response
) -> Response[Any | Problem]:
    return Response(
        status_code=HTTPStatus(response.status_code),
        content=response.content,
        headers=response.headers,
        parsed=_parse_response(client=client, response=response),
    )


def sync_detailed(
    run: str,
    name: str,
    *,
    client: AuthenticatedClient | Client,
    body: File,
    writer: str,
    sequence: int,
) -> Response[Any | Problem]:
    """Add lines at the end of a run's file

     The lines are on the dock when it answers. A caller gathers lines and sends them together, since
    each request
    costs a round trip. Several writers may add to one file at once, and their lines never mix.

    Each writer numbers its requests. The dock adds a request it already added nothing more for, so a
    caller that
    got no answer sends the same request again.

    Refused with `mixed_record` for a file written whole.

    Args:
        run (str):
        name (str):
        writer (str):
        sequence (int):
        body (File):

    Raises:
        errors.UnexpectedStatus: If the server returns an undocumented status code and Client.raise_on_unexpected_status is True.
        httpx2.TimeoutException: If the request takes longer than Client.timeout.

    Returns:
        Response[Any | Problem]
    """

    kwargs = _get_kwargs(
        run=run,
        name=name,
        body=body,
        writer=writer,
        sequence=sequence,
    )

    response = client.get_httpx_client().request(
        **kwargs,
    )

    return _build_response(client=client, response=response)


def sync(
    run: str,
    name: str,
    *,
    client: AuthenticatedClient | Client,
    body: File,
    writer: str,
    sequence: int,
) -> Any | Problem | None:
    """Add lines at the end of a run's file

     The lines are on the dock when it answers. A caller gathers lines and sends them together, since
    each request
    costs a round trip. Several writers may add to one file at once, and their lines never mix.

    Each writer numbers its requests. The dock adds a request it already added nothing more for, so a
    caller that
    got no answer sends the same request again.

    Refused with `mixed_record` for a file written whole.

    Args:
        run (str):
        name (str):
        writer (str):
        sequence (int):
        body (File):

    Raises:
        errors.UnexpectedStatus: If the server returns an undocumented status code and Client.raise_on_unexpected_status is True.
        httpx2.TimeoutException: If the request takes longer than Client.timeout.

    Returns:
        Any | Problem
    """

    return sync_detailed(
        run=run,
        name=name,
        client=client,
        body=body,
        writer=writer,
        sequence=sequence,
    ).parsed


async def asyncio_detailed(
    run: str,
    name: str,
    *,
    client: AuthenticatedClient | Client,
    body: File,
    writer: str,
    sequence: int,
) -> Response[Any | Problem]:
    """Add lines at the end of a run's file

     The lines are on the dock when it answers. A caller gathers lines and sends them together, since
    each request
    costs a round trip. Several writers may add to one file at once, and their lines never mix.

    Each writer numbers its requests. The dock adds a request it already added nothing more for, so a
    caller that
    got no answer sends the same request again.

    Refused with `mixed_record` for a file written whole.

    Args:
        run (str):
        name (str):
        writer (str):
        sequence (int):
        body (File):

    Raises:
        errors.UnexpectedStatus: If the server returns an undocumented status code and Client.raise_on_unexpected_status is True.
        httpx2.TimeoutException: If the request takes longer than Client.timeout.

    Returns:
        Response[Any | Problem]
    """

    kwargs = _get_kwargs(
        run=run,
        name=name,
        body=body,
        writer=writer,
        sequence=sequence,
    )

    response = await client.get_async_httpx_client().request(**kwargs)

    return _build_response(client=client, response=response)


async def asyncio(
    run: str,
    name: str,
    *,
    client: AuthenticatedClient | Client,
    body: File,
    writer: str,
    sequence: int,
) -> Any | Problem | None:
    """Add lines at the end of a run's file

     The lines are on the dock when it answers. A caller gathers lines and sends them together, since
    each request
    costs a round trip. Several writers may add to one file at once, and their lines never mix.

    Each writer numbers its requests. The dock adds a request it already added nothing more for, so a
    caller that
    got no answer sends the same request again.

    Refused with `mixed_record` for a file written whole.

    Args:
        run (str):
        name (str):
        writer (str):
        sequence (int):
        body (File):

    Raises:
        errors.UnexpectedStatus: If the server returns an undocumented status code and Client.raise_on_unexpected_status is True.
        httpx2.TimeoutException: If the request takes longer than Client.timeout.

    Returns:
        Any | Problem
    """

    return (
        await asyncio_detailed(
            run=run,
            name=name,
            client=client,
            body=body,
            writer=writer,
            sequence=sequence,
        )
    ).parsed
