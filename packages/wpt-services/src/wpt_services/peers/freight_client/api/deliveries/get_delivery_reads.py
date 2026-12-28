from http import HTTPStatus
from typing import Any
from urllib.parse import quote

import httpx2

from ...client import AuthenticatedClient, Client
from ...models.get_delivery_reads_response_200 import GetDeliveryReadsResponse200
from ...models.problem import Problem
from ...types import UNSET, Response, Unset


def _get_kwargs(
    key: str,
    *,
    after: str | Unset = UNSET,
    limit: int | Unset = 4096,
) -> dict[str, Any]:

    params: dict[str, Any] = {}

    params["after"] = after

    params["limit"] = limit

    params = {k: v for k, v in params.items() if v is not UNSET and v is not None}

    _kwargs: dict[str, Any] = {
        "method": "get",
        "url": "/v1/deliveries/{key}/reads".format(
            key=quote(str(key), safe=""),
        ),
        "params": params,
    }

    return _kwargs


def _parse_response(
    *, client: AuthenticatedClient | Client, response: httpx2.Response
) -> GetDeliveryReadsResponse200 | Problem:
    if response.status_code == 200:
        response_200 = GetDeliveryReadsResponse200.from_dict(response.json())

        return response_200

    response_default = Problem.from_dict(response.json())

    return response_default


def _build_response(
    *, client: AuthenticatedClient | Client, response: httpx2.Response
) -> Response[GetDeliveryReadsResponse200 | Problem]:
    return Response(
        status_code=HTTPStatus(response.status_code),
        content=response.content,
        headers=response.headers,
        parsed=_parse_response(client=client, response=response),
    )


def sync_detailed(
    key: str,
    *,
    client: AuthenticatedClient | Client,
    after: str | Unset = UNSET,
    limit: int | Unset = 4096,
) -> Response[GetDeliveryReadsResponse200 | Problem]:
    """Every text the delivery's code read

     Refused with `refused` for a delivery made before the freight kept this log.

    Args:
        key (str):
        after (str | Unset):
        limit (int | Unset):  Default: 4096.

    Raises:
        errors.UnexpectedStatus: If the server returns an undocumented status code and Client.raise_on_unexpected_status is True.
        httpx2.TimeoutException: If the request takes longer than Client.timeout.

    Returns:
        Response[GetDeliveryReadsResponse200 | Problem]
    """

    kwargs = _get_kwargs(
        key=key,
        after=after,
        limit=limit,
    )

    response = client.get_httpx_client().request(
        **kwargs,
    )

    return _build_response(client=client, response=response)


def sync(
    key: str,
    *,
    client: AuthenticatedClient | Client,
    after: str | Unset = UNSET,
    limit: int | Unset = 4096,
) -> GetDeliveryReadsResponse200 | Problem | None:
    """Every text the delivery's code read

     Refused with `refused` for a delivery made before the freight kept this log.

    Args:
        key (str):
        after (str | Unset):
        limit (int | Unset):  Default: 4096.

    Raises:
        errors.UnexpectedStatus: If the server returns an undocumented status code and Client.raise_on_unexpected_status is True.
        httpx2.TimeoutException: If the request takes longer than Client.timeout.

    Returns:
        GetDeliveryReadsResponse200 | Problem
    """

    return sync_detailed(
        key=key,
        client=client,
        after=after,
        limit=limit,
    ).parsed


async def asyncio_detailed(
    key: str,
    *,
    client: AuthenticatedClient | Client,
    after: str | Unset = UNSET,
    limit: int | Unset = 4096,
) -> Response[GetDeliveryReadsResponse200 | Problem]:
    """Every text the delivery's code read

     Refused with `refused` for a delivery made before the freight kept this log.

    Args:
        key (str):
        after (str | Unset):
        limit (int | Unset):  Default: 4096.

    Raises:
        errors.UnexpectedStatus: If the server returns an undocumented status code and Client.raise_on_unexpected_status is True.
        httpx2.TimeoutException: If the request takes longer than Client.timeout.

    Returns:
        Response[GetDeliveryReadsResponse200 | Problem]
    """

    kwargs = _get_kwargs(
        key=key,
        after=after,
        limit=limit,
    )

    response = await client.get_async_httpx_client().request(**kwargs)

    return _build_response(client=client, response=response)


async def asyncio(
    key: str,
    *,
    client: AuthenticatedClient | Client,
    after: str | Unset = UNSET,
    limit: int | Unset = 4096,
) -> GetDeliveryReadsResponse200 | Problem | None:
    """Every text the delivery's code read

     Refused with `refused` for a delivery made before the freight kept this log.

    Args:
        key (str):
        after (str | Unset):
        limit (int | Unset):  Default: 4096.

    Raises:
        errors.UnexpectedStatus: If the server returns an undocumented status code and Client.raise_on_unexpected_status is True.
        httpx2.TimeoutException: If the request takes longer than Client.timeout.

    Returns:
        GetDeliveryReadsResponse200 | Problem
    """

    return (
        await asyncio_detailed(
            key=key,
            client=client,
            after=after,
            limit=limit,
        )
    ).parsed
