from http import HTTPStatus
from typing import Any

import httpx2

from ...client import AuthenticatedClient, Client
from ...models.problem import Problem
from ...models.stored import Stored
from ...types import UNSET, File, Response, Unset


def _get_kwargs(
    *,
    body: File,
    sha256: str | Unset = UNSET,
    key: str,
) -> dict[str, Any]:
    headers: dict[str, Any] = {}

    params: dict[str, Any] = {}

    params["sha256"] = sha256

    params["key"] = key

    params = {k: v for k, v in params.items() if v is not UNSET and v is not None}

    _kwargs: dict[str, Any] = {
        "method": "put",
        "url": "/v1/file",
        "params": params,
    }

    _kwargs["content"] = body.payload
    headers["Content-Type"] = "application/octet-stream"

    _kwargs["headers"] = headers
    return _kwargs


def _parse_response(
    *, client: AuthenticatedClient | Client, response: httpx2.Response
) -> Problem | Stored:
    if response.status_code == 200:
        response_200 = Stored.from_dict(response.json())

        return response_200

    response_default = Problem.from_dict(response.json())

    return response_default


def _build_response(
    *, client: AuthenticatedClient | Client, response: httpx2.Response
) -> Response[Problem | Stored]:
    return Response(
        status_code=HTTPStatus(response.status_code),
        content=response.content,
        headers=response.headers,
        parsed=_parse_response(client=client, response=response),
    )


def sync_detailed(
    *,
    client: AuthenticatedClient | Client,
    body: File,
    sha256: str | Unset = UNSET,
    key: str,
) -> Response[Problem | Stored]:
    """Store a file, in place of any earlier one

     The file takes its place whole once the dock received all of it. One cut short, or that does not
    match
    `sha256`, changes nothing, and the caller sends it again.

    One key may be a file and the folder of others: `a` and `a/b` are two files, whichever came first. A
    key that
    names a content, `cache/files/` then a sha256, takes only the bytes of that sha256.

    Args:
        sha256 (str | Unset):
        key (str): Names joined by slashes
        body (File):

    Raises:
        errors.UnexpectedStatus: If the server returns an undocumented status code and Client.raise_on_unexpected_status is True.
        httpx2.TimeoutException: If the request takes longer than Client.timeout.

    Returns:
        Response[Problem | Stored]
    """

    kwargs = _get_kwargs(
        body=body,
        sha256=sha256,
        key=key,
    )

    response = client.get_httpx_client().request(
        **kwargs,
    )

    return _build_response(client=client, response=response)


def sync(
    *,
    client: AuthenticatedClient | Client,
    body: File,
    sha256: str | Unset = UNSET,
    key: str,
) -> Problem | Stored | None:
    """Store a file, in place of any earlier one

     The file takes its place whole once the dock received all of it. One cut short, or that does not
    match
    `sha256`, changes nothing, and the caller sends it again.

    One key may be a file and the folder of others: `a` and `a/b` are two files, whichever came first. A
    key that
    names a content, `cache/files/` then a sha256, takes only the bytes of that sha256.

    Args:
        sha256 (str | Unset):
        key (str): Names joined by slashes
        body (File):

    Raises:
        errors.UnexpectedStatus: If the server returns an undocumented status code and Client.raise_on_unexpected_status is True.
        httpx2.TimeoutException: If the request takes longer than Client.timeout.

    Returns:
        Problem | Stored
    """

    return sync_detailed(
        client=client,
        body=body,
        sha256=sha256,
        key=key,
    ).parsed


async def asyncio_detailed(
    *,
    client: AuthenticatedClient | Client,
    body: File,
    sha256: str | Unset = UNSET,
    key: str,
) -> Response[Problem | Stored]:
    """Store a file, in place of any earlier one

     The file takes its place whole once the dock received all of it. One cut short, or that does not
    match
    `sha256`, changes nothing, and the caller sends it again.

    One key may be a file and the folder of others: `a` and `a/b` are two files, whichever came first. A
    key that
    names a content, `cache/files/` then a sha256, takes only the bytes of that sha256.

    Args:
        sha256 (str | Unset):
        key (str): Names joined by slashes
        body (File):

    Raises:
        errors.UnexpectedStatus: If the server returns an undocumented status code and Client.raise_on_unexpected_status is True.
        httpx2.TimeoutException: If the request takes longer than Client.timeout.

    Returns:
        Response[Problem | Stored]
    """

    kwargs = _get_kwargs(
        body=body,
        sha256=sha256,
        key=key,
    )

    response = await client.get_async_httpx_client().request(**kwargs)

    return _build_response(client=client, response=response)


async def asyncio(
    *,
    client: AuthenticatedClient | Client,
    body: File,
    sha256: str | Unset = UNSET,
    key: str,
) -> Problem | Stored | None:
    """Store a file, in place of any earlier one

     The file takes its place whole once the dock received all of it. One cut short, or that does not
    match
    `sha256`, changes nothing, and the caller sends it again.

    One key may be a file and the folder of others: `a` and `a/b` are two files, whichever came first. A
    key that
    names a content, `cache/files/` then a sha256, takes only the bytes of that sha256.

    Args:
        sha256 (str | Unset):
        key (str): Names joined by slashes
        body (File):

    Raises:
        errors.UnexpectedStatus: If the server returns an undocumented status code and Client.raise_on_unexpected_status is True.
        httpx2.TimeoutException: If the request takes longer than Client.timeout.

    Returns:
        Problem | Stored
    """

    return (
        await asyncio_detailed(
            client=client,
            body=body,
            sha256=sha256,
            key=key,
        )
    ).parsed
