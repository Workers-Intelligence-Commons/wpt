from http import HTTPStatus
from typing import Any
from urllib.parse import quote

import httpx2

from ...client import AuthenticatedClient, Client
from ...models.problem import Problem
from ...models.stored import Stored
from ...types import UNSET, File, Response, Unset


def _get_kwargs(
    stage: str,
    fingerprint: str,
    *,
    body: File,
    made_by: str | Unset = UNSET,
) -> dict[str, Any]:
    headers: dict[str, Any] = {}

    params: dict[str, Any] = {}

    params["made_by"] = made_by

    params = {k: v for k, v in params.items() if v is not UNSET and v is not None}

    _kwargs: dict[str, Any] = {
        "method": "put",
        "url": "/v1/results/{stage}/{fingerprint}".format(
            stage=quote(str(stage), safe=""),
            fingerprint=quote(str(fingerprint), safe=""),
        ),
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
    stage: str,
    fingerprint: str,
    *,
    client: AuthenticatedClient | Client,
    body: File,
    made_by: str | Unset = UNSET,
) -> Response[Problem | Stored]:
    """Keep a result, in place of any earlier one

    Args:
        stage (str):
        fingerprint (str):
        made_by (str | Unset):
        body (File):

    Raises:
        errors.UnexpectedStatus: If the server returns an undocumented status code and Client.raise_on_unexpected_status is True.
        httpx2.TimeoutException: If the request takes longer than Client.timeout.

    Returns:
        Response[Problem | Stored]
    """

    kwargs = _get_kwargs(
        stage=stage,
        fingerprint=fingerprint,
        body=body,
        made_by=made_by,
    )

    response = client.get_httpx_client().request(
        **kwargs,
    )

    return _build_response(client=client, response=response)


def sync(
    stage: str,
    fingerprint: str,
    *,
    client: AuthenticatedClient | Client,
    body: File,
    made_by: str | Unset = UNSET,
) -> Problem | Stored | None:
    """Keep a result, in place of any earlier one

    Args:
        stage (str):
        fingerprint (str):
        made_by (str | Unset):
        body (File):

    Raises:
        errors.UnexpectedStatus: If the server returns an undocumented status code and Client.raise_on_unexpected_status is True.
        httpx2.TimeoutException: If the request takes longer than Client.timeout.

    Returns:
        Problem | Stored
    """

    return sync_detailed(
        stage=stage,
        fingerprint=fingerprint,
        client=client,
        body=body,
        made_by=made_by,
    ).parsed


async def asyncio_detailed(
    stage: str,
    fingerprint: str,
    *,
    client: AuthenticatedClient | Client,
    body: File,
    made_by: str | Unset = UNSET,
) -> Response[Problem | Stored]:
    """Keep a result, in place of any earlier one

    Args:
        stage (str):
        fingerprint (str):
        made_by (str | Unset):
        body (File):

    Raises:
        errors.UnexpectedStatus: If the server returns an undocumented status code and Client.raise_on_unexpected_status is True.
        httpx2.TimeoutException: If the request takes longer than Client.timeout.

    Returns:
        Response[Problem | Stored]
    """

    kwargs = _get_kwargs(
        stage=stage,
        fingerprint=fingerprint,
        body=body,
        made_by=made_by,
    )

    response = await client.get_async_httpx_client().request(**kwargs)

    return _build_response(client=client, response=response)


async def asyncio(
    stage: str,
    fingerprint: str,
    *,
    client: AuthenticatedClient | Client,
    body: File,
    made_by: str | Unset = UNSET,
) -> Problem | Stored | None:
    """Keep a result, in place of any earlier one

    Args:
        stage (str):
        fingerprint (str):
        made_by (str | Unset):
        body (File):

    Raises:
        errors.UnexpectedStatus: If the server returns an undocumented status code and Client.raise_on_unexpected_status is True.
        httpx2.TimeoutException: If the request takes longer than Client.timeout.

    Returns:
        Problem | Stored
    """

    return (
        await asyncio_detailed(
            stage=stage,
            fingerprint=fingerprint,
            client=client,
            body=body,
            made_by=made_by,
        )
    ).parsed
