from http import HTTPStatus
from io import BytesIO
from typing import Any

import httpx2

from ...client import AuthenticatedClient, Client
from ...models.problem import Problem
from ...models.read_contents_body import ReadContentsBody
from ...types import File, Response


def _get_kwargs(
    *,
    body: ReadContentsBody,
) -> dict[str, Any]:
    headers: dict[str, Any] = {}

    _kwargs: dict[str, Any] = {
        "method": "post",
        "url": "/v1/contents",
    }

    _kwargs["json"] = body.to_dict()

    headers["Content-Type"] = "application/json"

    _kwargs["headers"] = headers
    return _kwargs


def _parse_response(
    *, client: AuthenticatedClient | Client, response: httpx2.Response
) -> File | Problem:
    if response.status_code == 200:
        response_200 = File(payload=BytesIO(response.content))

        return response_200

    response_default = Problem.from_dict(response.json())

    return response_default


def _build_response(
    *, client: AuthenticatedClient | Client, response: httpx2.Response
) -> Response[File | Problem]:
    return Response(
        status_code=HTTPStatus(response.status_code),
        content=response.content,
        headers=response.headers,
        parsed=_parse_response(client=client, response=response),
    )


def sync_detailed(
    *,
    client: AuthenticatedClient | Client,
    body: ReadContentsBody,
) -> Response[File | Problem]:
    """The contents of many texts

     For each text or piece asked, in order: a line that gives the length of its content in bytes, in
    decimal,
    then exactly that many bytes of UTF-8. The depot checks that it holds every one before it sends the
    first.
    An answer cut short was not read whole: the caller asks again.

    Args:
        body (ReadContentsBody):

    Raises:
        errors.UnexpectedStatus: If the server returns an undocumented status code and Client.raise_on_unexpected_status is True.
        httpx2.TimeoutException: If the request takes longer than Client.timeout.

    Returns:
        Response[File | Problem]
    """

    kwargs = _get_kwargs(
        body=body,
    )

    response = client.get_httpx_client().request(
        **kwargs,
    )

    return _build_response(client=client, response=response)


def sync(
    *,
    client: AuthenticatedClient | Client,
    body: ReadContentsBody,
) -> File | Problem | None:
    """The contents of many texts

     For each text or piece asked, in order: a line that gives the length of its content in bytes, in
    decimal,
    then exactly that many bytes of UTF-8. The depot checks that it holds every one before it sends the
    first.
    An answer cut short was not read whole: the caller asks again.

    Args:
        body (ReadContentsBody):

    Raises:
        errors.UnexpectedStatus: If the server returns an undocumented status code and Client.raise_on_unexpected_status is True.
        httpx2.TimeoutException: If the request takes longer than Client.timeout.

    Returns:
        File | Problem
    """

    return sync_detailed(
        client=client,
        body=body,
    ).parsed


async def asyncio_detailed(
    *,
    client: AuthenticatedClient | Client,
    body: ReadContentsBody,
) -> Response[File | Problem]:
    """The contents of many texts

     For each text or piece asked, in order: a line that gives the length of its content in bytes, in
    decimal,
    then exactly that many bytes of UTF-8. The depot checks that it holds every one before it sends the
    first.
    An answer cut short was not read whole: the caller asks again.

    Args:
        body (ReadContentsBody):

    Raises:
        errors.UnexpectedStatus: If the server returns an undocumented status code and Client.raise_on_unexpected_status is True.
        httpx2.TimeoutException: If the request takes longer than Client.timeout.

    Returns:
        Response[File | Problem]
    """

    kwargs = _get_kwargs(
        body=body,
    )

    response = await client.get_async_httpx_client().request(**kwargs)

    return _build_response(client=client, response=response)


async def asyncio(
    *,
    client: AuthenticatedClient | Client,
    body: ReadContentsBody,
) -> File | Problem | None:
    """The contents of many texts

     For each text or piece asked, in order: a line that gives the length of its content in bytes, in
    decimal,
    then exactly that many bytes of UTF-8. The depot checks that it holds every one before it sends the
    first.
    An answer cut short was not read whole: the caller asks again.

    Args:
        body (ReadContentsBody):

    Raises:
        errors.UnexpectedStatus: If the server returns an undocumented status code and Client.raise_on_unexpected_status is True.
        httpx2.TimeoutException: If the request takes longer than Client.timeout.

    Returns:
        File | Problem
    """

    return (
        await asyncio_detailed(
            client=client,
            body=body,
        )
    ).parsed
