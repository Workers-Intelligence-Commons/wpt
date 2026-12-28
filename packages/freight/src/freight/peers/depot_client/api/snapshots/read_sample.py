from http import HTTPStatus
from typing import Any
from urllib.parse import quote

import httpx2

from ...client import AuthenticatedClient, Client
from ...models.entry import Entry
from ...models.problem import Problem
from ...types import UNSET, Response


def _get_kwargs(
    snapshot: str,
    *,
    points: int,
) -> dict[str, Any]:

    params: dict[str, Any] = {}

    params["points"] = points

    params = {k: v for k, v in params.items() if v is not UNSET and v is not None}

    _kwargs: dict[str, Any] = {
        "method": "get",
        "url": "/v1/snapshots/{snapshot}/sample".format(
            snapshot=quote(str(snapshot), safe=""),
        ),
        "params": params,
    }

    return _kwargs


def _parse_response(
    *, client: AuthenticatedClient | Client, response: httpx2.Response
) -> Problem | list[Entry]:
    if response.status_code == 200:
        response_200 = []
        _response_200 = response.json()
        for response_200_item_data in _response_200:
            response_200_item = Entry.from_dict(response_200_item_data)

            response_200.append(response_200_item)

        return response_200

    response_default = Problem.from_dict(response.json())

    return response_default


def _build_response(
    *, client: AuthenticatedClient | Client, response: httpx2.Response
) -> Response[Problem | list[Entry]]:
    return Response(
        status_code=HTTPStatus(response.status_code),
        content=response.content,
        headers=response.headers,
        parsed=_parse_response(client=client, response=response),
    )


def sync_detailed(
    snapshot: str,
    *,
    client: AuthenticatedClient | Client,
    points: int,
) -> Response[Problem | list[Entry]]:
    """A few whole texts spread over a snapshot

     The same snapshot and the same number of points give the same texts.

    Args:
        snapshot (str):
        points (int):

    Raises:
        errors.UnexpectedStatus: If the server returns an undocumented status code and Client.raise_on_unexpected_status is True.
        httpx2.TimeoutException: If the request takes longer than Client.timeout.

    Returns:
        Response[Problem | list[Entry]]
    """

    kwargs = _get_kwargs(
        snapshot=snapshot,
        points=points,
    )

    response = client.get_httpx_client().request(
        **kwargs,
    )

    return _build_response(client=client, response=response)


def sync(
    snapshot: str,
    *,
    client: AuthenticatedClient | Client,
    points: int,
) -> Problem | list[Entry] | None:
    """A few whole texts spread over a snapshot

     The same snapshot and the same number of points give the same texts.

    Args:
        snapshot (str):
        points (int):

    Raises:
        errors.UnexpectedStatus: If the server returns an undocumented status code and Client.raise_on_unexpected_status is True.
        httpx2.TimeoutException: If the request takes longer than Client.timeout.

    Returns:
        Problem | list[Entry]
    """

    return sync_detailed(
        snapshot=snapshot,
        client=client,
        points=points,
    ).parsed


async def asyncio_detailed(
    snapshot: str,
    *,
    client: AuthenticatedClient | Client,
    points: int,
) -> Response[Problem | list[Entry]]:
    """A few whole texts spread over a snapshot

     The same snapshot and the same number of points give the same texts.

    Args:
        snapshot (str):
        points (int):

    Raises:
        errors.UnexpectedStatus: If the server returns an undocumented status code and Client.raise_on_unexpected_status is True.
        httpx2.TimeoutException: If the request takes longer than Client.timeout.

    Returns:
        Response[Problem | list[Entry]]
    """

    kwargs = _get_kwargs(
        snapshot=snapshot,
        points=points,
    )

    response = await client.get_async_httpx_client().request(**kwargs)

    return _build_response(client=client, response=response)


async def asyncio(
    snapshot: str,
    *,
    client: AuthenticatedClient | Client,
    points: int,
) -> Problem | list[Entry] | None:
    """A few whole texts spread over a snapshot

     The same snapshot and the same number of points give the same texts.

    Args:
        snapshot (str):
        points (int):

    Raises:
        errors.UnexpectedStatus: If the server returns an undocumented status code and Client.raise_on_unexpected_status is True.
        httpx2.TimeoutException: If the request takes longer than Client.timeout.

    Returns:
        Problem | list[Entry]
    """

    return (
        await asyncio_detailed(
            snapshot=snapshot,
            client=client,
            points=points,
        )
    ).parsed
