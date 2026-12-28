from http import HTTPStatus
from typing import Any
from urllib.parse import quote

import httpx2

from ...client import AuthenticatedClient, Client
from ...models.problem import Problem
from ...models.read_listing_body import ReadListingBody
from ...models.read_listing_response_200 import ReadListingResponse200
from ...types import Response


def _get_kwargs(
    snapshot: str,
    *,
    body: ReadListingBody,
) -> dict[str, Any]:
    headers: dict[str, Any] = {}

    _kwargs: dict[str, Any] = {
        "method": "post",
        "url": "/v1/snapshots/{snapshot}/listing".format(
            snapshot=quote(str(snapshot), safe=""),
        ),
    }

    _kwargs["json"] = body.to_dict()

    headers["Content-Type"] = "application/json"

    _kwargs["headers"] = headers
    return _kwargs


def _parse_response(
    *, client: AuthenticatedClient | Client, response: httpx2.Response
) -> Problem | ReadListingResponse200:
    if response.status_code == 200:
        response_200 = ReadListingResponse200.from_dict(response.json())

        return response_200

    response_default = Problem.from_dict(response.json())

    return response_default


def _build_response(
    *, client: AuthenticatedClient | Client, response: httpx2.Response
) -> Response[Problem | ReadListingResponse200]:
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
    body: ReadListingBody,
) -> Response[Problem | ReadListingResponse200]:
    """The next entries of a snapshot's listing

     The listing holds every text of the snapshot, without content, in an order the depot fixes: the same
    snapshot always gives the same listing. A long plain text comes as its pieces. A text an erasure
    removed
    whole is passed by.

    Args:
        snapshot (str):
        body (ReadListingBody):

    Raises:
        errors.UnexpectedStatus: If the server returns an undocumented status code and Client.raise_on_unexpected_status is True.
        httpx2.TimeoutException: If the request takes longer than Client.timeout.

    Returns:
        Response[Problem | ReadListingResponse200]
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
    body: ReadListingBody,
) -> Problem | ReadListingResponse200 | None:
    """The next entries of a snapshot's listing

     The listing holds every text of the snapshot, without content, in an order the depot fixes: the same
    snapshot always gives the same listing. A long plain text comes as its pieces. A text an erasure
    removed
    whole is passed by.

    Args:
        snapshot (str):
        body (ReadListingBody):

    Raises:
        errors.UnexpectedStatus: If the server returns an undocumented status code and Client.raise_on_unexpected_status is True.
        httpx2.TimeoutException: If the request takes longer than Client.timeout.

    Returns:
        Problem | ReadListingResponse200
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
    body: ReadListingBody,
) -> Response[Problem | ReadListingResponse200]:
    """The next entries of a snapshot's listing

     The listing holds every text of the snapshot, without content, in an order the depot fixes: the same
    snapshot always gives the same listing. A long plain text comes as its pieces. A text an erasure
    removed
    whole is passed by.

    Args:
        snapshot (str):
        body (ReadListingBody):

    Raises:
        errors.UnexpectedStatus: If the server returns an undocumented status code and Client.raise_on_unexpected_status is True.
        httpx2.TimeoutException: If the request takes longer than Client.timeout.

    Returns:
        Response[Problem | ReadListingResponse200]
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
    body: ReadListingBody,
) -> Problem | ReadListingResponse200 | None:
    """The next entries of a snapshot's listing

     The listing holds every text of the snapshot, without content, in an order the depot fixes: the same
    snapshot always gives the same listing. A long plain text comes as its pieces. A text an erasure
    removed
    whole is passed by.

    Args:
        snapshot (str):
        body (ReadListingBody):

    Raises:
        errors.UnexpectedStatus: If the server returns an undocumented status code and Client.raise_on_unexpected_status is True.
        httpx2.TimeoutException: If the request takes longer than Client.timeout.

    Returns:
        Problem | ReadListingResponse200
    """

    return (
        await asyncio_detailed(
            snapshot=snapshot,
            client=client,
            body=body,
        )
    ).parsed
