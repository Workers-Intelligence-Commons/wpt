from http import HTTPStatus
from typing import Any

import httpx2

from ...client import AuthenticatedClient, Client
from ...models.problem import Problem
from ...models.snapshot import Snapshot
from ...types import UNSET, Response, Unset


def _get_kwargs(
    *,
    owner: str | Unset = UNSET,
    name: str | Unset = UNSET,
    limit: int | Unset = 100,
) -> dict[str, Any]:

    params: dict[str, Any] = {}

    params["owner"] = owner

    params["name"] = name

    params["limit"] = limit

    params = {k: v for k, v in params.items() if v is not UNSET and v is not None}

    _kwargs: dict[str, Any] = {
        "method": "get",
        "url": "/v1/snapshots",
        "params": params,
    }

    return _kwargs


def _parse_response(
    *, client: AuthenticatedClient | Client, response: httpx2.Response
) -> Problem | list[Snapshot]:
    if response.status_code == 200:
        response_200 = []
        _response_200 = response.json()
        for response_200_item_data in _response_200:
            response_200_item = Snapshot.from_dict(response_200_item_data)

            response_200.append(response_200_item)

        return response_200

    response_default = Problem.from_dict(response.json())

    return response_default


def _build_response(
    *, client: AuthenticatedClient | Client, response: httpx2.Response
) -> Response[Problem | list[Snapshot]]:
    return Response(
        status_code=HTTPStatus(response.status_code),
        content=response.content,
        headers=response.headers,
        parsed=_parse_response(client=client, response=response),
    )


def sync_detailed(
    *,
    client: AuthenticatedClient | Client,
    owner: str | Unset = UNSET,
    name: str | Unset = UNSET,
    limit: int | Unset = 100,
) -> Response[Problem | list[Snapshot]]:
    """Snapshots, the last made first

     `limit=1` gives the last snapshot made. `name` gives the one snapshot of that name.

    Args:
        owner (str | Unset):
        name (str | Unset):
        limit (int | Unset):  Default: 100.

    Raises:
        errors.UnexpectedStatus: If the server returns an undocumented status code and Client.raise_on_unexpected_status is True.
        httpx2.TimeoutException: If the request takes longer than Client.timeout.

    Returns:
        Response[Problem | list[Snapshot]]
    """

    kwargs = _get_kwargs(
        owner=owner,
        name=name,
        limit=limit,
    )

    response = client.get_httpx_client().request(
        **kwargs,
    )

    return _build_response(client=client, response=response)


def sync(
    *,
    client: AuthenticatedClient | Client,
    owner: str | Unset = UNSET,
    name: str | Unset = UNSET,
    limit: int | Unset = 100,
) -> Problem | list[Snapshot] | None:
    """Snapshots, the last made first

     `limit=1` gives the last snapshot made. `name` gives the one snapshot of that name.

    Args:
        owner (str | Unset):
        name (str | Unset):
        limit (int | Unset):  Default: 100.

    Raises:
        errors.UnexpectedStatus: If the server returns an undocumented status code and Client.raise_on_unexpected_status is True.
        httpx2.TimeoutException: If the request takes longer than Client.timeout.

    Returns:
        Problem | list[Snapshot]
    """

    return sync_detailed(
        client=client,
        owner=owner,
        name=name,
        limit=limit,
    ).parsed


async def asyncio_detailed(
    *,
    client: AuthenticatedClient | Client,
    owner: str | Unset = UNSET,
    name: str | Unset = UNSET,
    limit: int | Unset = 100,
) -> Response[Problem | list[Snapshot]]:
    """Snapshots, the last made first

     `limit=1` gives the last snapshot made. `name` gives the one snapshot of that name.

    Args:
        owner (str | Unset):
        name (str | Unset):
        limit (int | Unset):  Default: 100.

    Raises:
        errors.UnexpectedStatus: If the server returns an undocumented status code and Client.raise_on_unexpected_status is True.
        httpx2.TimeoutException: If the request takes longer than Client.timeout.

    Returns:
        Response[Problem | list[Snapshot]]
    """

    kwargs = _get_kwargs(
        owner=owner,
        name=name,
        limit=limit,
    )

    response = await client.get_async_httpx_client().request(**kwargs)

    return _build_response(client=client, response=response)


async def asyncio(
    *,
    client: AuthenticatedClient | Client,
    owner: str | Unset = UNSET,
    name: str | Unset = UNSET,
    limit: int | Unset = 100,
) -> Problem | list[Snapshot] | None:
    """Snapshots, the last made first

     `limit=1` gives the last snapshot made. `name` gives the one snapshot of that name.

    Args:
        owner (str | Unset):
        name (str | Unset):
        limit (int | Unset):  Default: 100.

    Raises:
        errors.UnexpectedStatus: If the server returns an undocumented status code and Client.raise_on_unexpected_status is True.
        httpx2.TimeoutException: If the request takes longer than Client.timeout.

    Returns:
        Problem | list[Snapshot]
    """

    return (
        await asyncio_detailed(
            client=client,
            owner=owner,
            name=name,
            limit=limit,
        )
    ).parsed
