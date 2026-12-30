from http import HTTPStatus
from typing import Any

import httpx2

from ...client import AuthenticatedClient, Client
from ...models.check_erasures_response_200 import CheckErasuresResponse200
from ...models.problem import Problem
from ...types import Response


def _get_kwargs() -> dict[str, Any]:

    _kwargs: dict[str, Any] = {
        "method": "post",
        "url": "/v1/erasure-checks",
    }

    return _kwargs


def _parse_response(
    *, client: AuthenticatedClient | Client, response: httpx2.Response
) -> CheckErasuresResponse200 | Problem:
    if response.status_code == 200:
        response_200 = CheckErasuresResponse200.from_dict(response.json())

        return response_200

    response_default = Problem.from_dict(response.json())

    return response_default


def _build_response(
    *, client: AuthenticatedClient | Client, response: httpx2.Response
) -> Response[CheckErasuresResponse200 | Problem]:
    return Response(
        status_code=HTTPStatus(response.status_code),
        content=response.content,
        headers=response.headers,
        parsed=_parse_response(client=client, response=response),
    )


def sync_detailed(
    *,
    client: AuthenticatedClient | Client,
) -> Response[CheckErasuresResponse200 | Problem]:
    """Apply the erasures the depot carried out since the last check

     The freight deletes the files of every delivery whose code read the content of an erased text, and
    writes the
    erasure into its note. It also checks by itself before every job. A delivery whose note or read log
    cannot be
    read, or whose files or note the dock refuses to change, is named in `unreadable`; the freight looks
    at it
    again at each check, for all the erasures it missed.

    Raises:
        errors.UnexpectedStatus: If the server returns an undocumented status code and Client.raise_on_unexpected_status is True.
        httpx2.TimeoutException: If the request takes longer than Client.timeout.

    Returns:
        Response[CheckErasuresResponse200 | Problem]
    """

    kwargs = _get_kwargs()

    response = client.get_httpx_client().request(
        **kwargs,
    )

    return _build_response(client=client, response=response)


def sync(
    *,
    client: AuthenticatedClient | Client,
) -> CheckErasuresResponse200 | Problem | None:
    """Apply the erasures the depot carried out since the last check

     The freight deletes the files of every delivery whose code read the content of an erased text, and
    writes the
    erasure into its note. It also checks by itself before every job. A delivery whose note or read log
    cannot be
    read, or whose files or note the dock refuses to change, is named in `unreadable`; the freight looks
    at it
    again at each check, for all the erasures it missed.

    Raises:
        errors.UnexpectedStatus: If the server returns an undocumented status code and Client.raise_on_unexpected_status is True.
        httpx2.TimeoutException: If the request takes longer than Client.timeout.

    Returns:
        CheckErasuresResponse200 | Problem
    """

    return sync_detailed(
        client=client,
    ).parsed


async def asyncio_detailed(
    *,
    client: AuthenticatedClient | Client,
) -> Response[CheckErasuresResponse200 | Problem]:
    """Apply the erasures the depot carried out since the last check

     The freight deletes the files of every delivery whose code read the content of an erased text, and
    writes the
    erasure into its note. It also checks by itself before every job. A delivery whose note or read log
    cannot be
    read, or whose files or note the dock refuses to change, is named in `unreadable`; the freight looks
    at it
    again at each check, for all the erasures it missed.

    Raises:
        errors.UnexpectedStatus: If the server returns an undocumented status code and Client.raise_on_unexpected_status is True.
        httpx2.TimeoutException: If the request takes longer than Client.timeout.

    Returns:
        Response[CheckErasuresResponse200 | Problem]
    """

    kwargs = _get_kwargs()

    response = await client.get_async_httpx_client().request(**kwargs)

    return _build_response(client=client, response=response)


async def asyncio(
    *,
    client: AuthenticatedClient | Client,
) -> CheckErasuresResponse200 | Problem | None:
    """Apply the erasures the depot carried out since the last check

     The freight deletes the files of every delivery whose code read the content of an erased text, and
    writes the
    erasure into its note. It also checks by itself before every job. A delivery whose note or read log
    cannot be
    read, or whose files or note the dock refuses to change, is named in `unreadable`; the freight looks
    at it
    again at each check, for all the erasures it missed.

    Raises:
        errors.UnexpectedStatus: If the server returns an undocumented status code and Client.raise_on_unexpected_status is True.
        httpx2.TimeoutException: If the request takes longer than Client.timeout.

    Returns:
        CheckErasuresResponse200 | Problem
    """

    return (
        await asyncio_detailed(
            client=client,
        )
    ).parsed
