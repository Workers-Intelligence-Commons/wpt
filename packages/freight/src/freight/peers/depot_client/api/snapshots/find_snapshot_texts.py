from http import HTTPStatus
from typing import Any
from urllib.parse import quote

import httpx2

from ...client import AuthenticatedClient, Client
from ...models.find_snapshot_texts_body import FindSnapshotTextsBody
from ...models.find_snapshot_texts_response_200 import FindSnapshotTextsResponse200
from ...models.problem import Problem
from ...types import Response


def _get_kwargs(
    snapshot: str,
    *,
    body: FindSnapshotTextsBody,
) -> dict[str, Any]:
    headers: dict[str, Any] = {}

    _kwargs: dict[str, Any] = {
        "method": "post",
        "url": "/v1/snapshots/{snapshot}/texts".format(
            snapshot=quote(str(snapshot), safe=""),
        ),
    }

    _kwargs["json"] = body.to_dict()

    headers["Content-Type"] = "application/json"

    _kwargs["headers"] = headers
    return _kwargs


def _parse_response(
    *, client: AuthenticatedClient | Client, response: httpx2.Response
) -> FindSnapshotTextsResponse200 | Problem:
    if response.status_code == 200:
        response_200 = FindSnapshotTextsResponse200.from_dict(response.json())

        return response_200

    response_default = Problem.from_dict(response.json())

    return response_default


def _build_response(
    *, client: AuthenticatedClient | Client, response: httpx2.Response
) -> Response[FindSnapshotTextsResponse200 | Problem]:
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
    body: FindSnapshotTextsBody,
) -> Response[FindSnapshotTextsResponse200 | Problem]:
    """What a snapshot reads of the texts named

    Args:
        snapshot (str):
        body (FindSnapshotTextsBody):

    Raises:
        errors.UnexpectedStatus: If the server returns an undocumented status code and Client.raise_on_unexpected_status is True.
        httpx2.TimeoutException: If the request takes longer than Client.timeout.

    Returns:
        Response[FindSnapshotTextsResponse200 | Problem]
    """

    kwargs = _get_kwargs(
        snapshot=snapshot,
        body=body,
    )

    response = client.get_httpx_client().request(
        **kwargs,
    )

    return _build_response(client=client, response=response)


def sync(
    snapshot: str,
    *,
    client: AuthenticatedClient | Client,
    body: FindSnapshotTextsBody,
) -> FindSnapshotTextsResponse200 | Problem | None:
    """What a snapshot reads of the texts named

    Args:
        snapshot (str):
        body (FindSnapshotTextsBody):

    Raises:
        errors.UnexpectedStatus: If the server returns an undocumented status code and Client.raise_on_unexpected_status is True.
        httpx2.TimeoutException: If the request takes longer than Client.timeout.

    Returns:
        FindSnapshotTextsResponse200 | Problem
    """

    return sync_detailed(
        snapshot=snapshot,
        client=client,
        body=body,
    ).parsed


async def asyncio_detailed(
    snapshot: str,
    *,
    client: AuthenticatedClient | Client,
    body: FindSnapshotTextsBody,
) -> Response[FindSnapshotTextsResponse200 | Problem]:
    """What a snapshot reads of the texts named

    Args:
        snapshot (str):
        body (FindSnapshotTextsBody):

    Raises:
        errors.UnexpectedStatus: If the server returns an undocumented status code and Client.raise_on_unexpected_status is True.
        httpx2.TimeoutException: If the request takes longer than Client.timeout.

    Returns:
        Response[FindSnapshotTextsResponse200 | Problem]
    """

    kwargs = _get_kwargs(
        snapshot=snapshot,
        body=body,
    )

    response = await client.get_async_httpx_client().request(**kwargs)

    return _build_response(client=client, response=response)


async def asyncio(
    snapshot: str,
    *,
    client: AuthenticatedClient | Client,
    body: FindSnapshotTextsBody,
) -> FindSnapshotTextsResponse200 | Problem | None:
    """What a snapshot reads of the texts named

    Args:
        snapshot (str):
        body (FindSnapshotTextsBody):

    Raises:
        errors.UnexpectedStatus: If the server returns an undocumented status code and Client.raise_on_unexpected_status is True.
        httpx2.TimeoutException: If the request takes longer than Client.timeout.

    Returns:
        FindSnapshotTextsResponse200 | Problem
    """

    return (
        await asyncio_detailed(
            snapshot=snapshot,
            client=client,
            body=body,
        )
    ).parsed
