from http import HTTPStatus
from typing import Any

import httpx2

from ...client import AuthenticatedClient, Client
from ...models.list_files_response_200 import ListFilesResponse200
from ...models.problem import Problem
from ...types import UNSET, Response, Unset


def _get_kwargs(
    *,
    prefix: str,
    after: str | Unset = UNSET,
    limit: int | Unset = 1000,
) -> dict[str, Any]:

    params: dict[str, Any] = {}

    params["prefix"] = prefix

    params["after"] = after

    params["limit"] = limit

    params = {k: v for k, v in params.items() if v is not UNSET and v is not None}

    _kwargs: dict[str, Any] = {
        "method": "get",
        "url": "/v1/files",
        "params": params,
    }

    return _kwargs


def _parse_response(
    *, client: AuthenticatedClient | Client, response: httpx2.Response
) -> ListFilesResponse200 | Problem:
    if response.status_code == 200:
        response_200 = ListFilesResponse200.from_dict(response.json())

        return response_200

    response_default = Problem.from_dict(response.json())

    return response_default


def _build_response(
    *, client: AuthenticatedClient | Client, response: httpx2.Response
) -> Response[ListFilesResponse200 | Problem]:
    return Response(
        status_code=HTTPStatus(response.status_code),
        content=response.content,
        headers=response.headers,
        parsed=_parse_response(client=client, response=response),
    )


def sync_detailed(
    *,
    client: AuthenticatedClient | Client,
    prefix: str,
    after: str | Unset = UNSET,
    limit: int | Unset = 1000,
) -> Response[ListFilesResponse200 | Problem]:
    """The files whose key starts with a prefix

    Args:
        prefix (str):
        after (str | Unset):
        limit (int | Unset):  Default: 1000.

    Raises:
        errors.UnexpectedStatus: If the server returns an undocumented status code and Client.raise_on_unexpected_status is True.
        httpx2.TimeoutException: If the request takes longer than Client.timeout.

    Returns:
        Response[ListFilesResponse200 | Problem]
    """

    kwargs = _get_kwargs(
        prefix=prefix,
        after=after,
        limit=limit,
    )

    response = client.get_httpx_client().request(
        **kwargs,
    )

    return _build_response(client=client, response=response)


def sync(
    *,
    client: AuthenticatedClient | Client,
    prefix: str,
    after: str | Unset = UNSET,
    limit: int | Unset = 1000,
) -> ListFilesResponse200 | Problem | None:
    """The files whose key starts with a prefix

    Args:
        prefix (str):
        after (str | Unset):
        limit (int | Unset):  Default: 1000.

    Raises:
        errors.UnexpectedStatus: If the server returns an undocumented status code and Client.raise_on_unexpected_status is True.
        httpx2.TimeoutException: If the request takes longer than Client.timeout.

    Returns:
        ListFilesResponse200 | Problem
    """

    return sync_detailed(
        client=client,
        prefix=prefix,
        after=after,
        limit=limit,
    ).parsed


async def asyncio_detailed(
    *,
    client: AuthenticatedClient | Client,
    prefix: str,
    after: str | Unset = UNSET,
    limit: int | Unset = 1000,
) -> Response[ListFilesResponse200 | Problem]:
    """The files whose key starts with a prefix

    Args:
        prefix (str):
        after (str | Unset):
        limit (int | Unset):  Default: 1000.

    Raises:
        errors.UnexpectedStatus: If the server returns an undocumented status code and Client.raise_on_unexpected_status is True.
        httpx2.TimeoutException: If the request takes longer than Client.timeout.

    Returns:
        Response[ListFilesResponse200 | Problem]
    """

    kwargs = _get_kwargs(
        prefix=prefix,
        after=after,
        limit=limit,
    )

    response = await client.get_async_httpx_client().request(**kwargs)

    return _build_response(client=client, response=response)


async def asyncio(
    *,
    client: AuthenticatedClient | Client,
    prefix: str,
    after: str | Unset = UNSET,
    limit: int | Unset = 1000,
) -> ListFilesResponse200 | Problem | None:
    """The files whose key starts with a prefix

    Args:
        prefix (str):
        after (str | Unset):
        limit (int | Unset):  Default: 1000.

    Raises:
        errors.UnexpectedStatus: If the server returns an undocumented status code and Client.raise_on_unexpected_status is True.
        httpx2.TimeoutException: If the request takes longer than Client.timeout.

    Returns:
        ListFilesResponse200 | Problem
    """

    return (
        await asyncio_detailed(
            client=client,
            prefix=prefix,
            after=after,
            limit=limit,
        )
    ).parsed
