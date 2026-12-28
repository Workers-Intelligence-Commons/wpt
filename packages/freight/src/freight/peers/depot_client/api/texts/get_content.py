from http import HTTPStatus
from io import BytesIO
from typing import Any
from urllib.parse import quote

import httpx2

from ...client import AuthenticatedClient, Client
from ...models.problem import Problem
from ...types import UNSET, File, Response, Unset


def _get_kwargs(
    text: str,
    revision: int,
    *,
    piece: int | Unset = UNSET,
    start: int | Unset = UNSET,
    end: int | Unset = UNSET,
) -> dict[str, Any]:

    params: dict[str, Any] = {}

    params["piece"] = piece

    params["start"] = start

    params["end"] = end

    params = {k: v for k, v in params.items() if v is not UNSET and v is not None}

    _kwargs: dict[str, Any] = {
        "method": "get",
        "url": "/v1/texts/{text}/revisions/{revision}/content".format(
            text=quote(str(text), safe=""),
            revision=quote(str(revision), safe=""),
        ),
        "params": params,
    }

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
    text: str,
    revision: int,
    *,
    client: AuthenticatedClient | Client,
    piece: int | Unset = UNSET,
    start: int | Unset = UNSET,
    end: int | Unset = UNSET,
) -> Response[File | Problem]:
    """The content of one text

     A plain text's characters, or an item's JSON. The depot sends it as it reads it, so a text of any
    length
    never sits whole in memory. `piece` and the span `start`, `end` cannot be given together.

    Args:
        text (str): The name of the depot that numbers the text, a hyphen and its number
        revision (int):
        piece (int | Unset):
        start (int | Unset):
        end (int | Unset):

    Raises:
        errors.UnexpectedStatus: If the server returns an undocumented status code and Client.raise_on_unexpected_status is True.
        httpx2.TimeoutException: If the request takes longer than Client.timeout.

    Returns:
        Response[File | Problem]
    """

    kwargs = _get_kwargs(
        text=text,
        revision=revision,
        piece=piece,
        start=start,
        end=end,
    )

    response = client.get_httpx_client().request(
        **kwargs,
    )

    return _build_response(client=client, response=response)


def sync(
    text: str,
    revision: int,
    *,
    client: AuthenticatedClient | Client,
    piece: int | Unset = UNSET,
    start: int | Unset = UNSET,
    end: int | Unset = UNSET,
) -> File | Problem | None:
    """The content of one text

     A plain text's characters, or an item's JSON. The depot sends it as it reads it, so a text of any
    length
    never sits whole in memory. `piece` and the span `start`, `end` cannot be given together.

    Args:
        text (str): The name of the depot that numbers the text, a hyphen and its number
        revision (int):
        piece (int | Unset):
        start (int | Unset):
        end (int | Unset):

    Raises:
        errors.UnexpectedStatus: If the server returns an undocumented status code and Client.raise_on_unexpected_status is True.
        httpx2.TimeoutException: If the request takes longer than Client.timeout.

    Returns:
        File | Problem
    """

    return sync_detailed(
        text=text,
        revision=revision,
        client=client,
        piece=piece,
        start=start,
        end=end,
    ).parsed


async def asyncio_detailed(
    text: str,
    revision: int,
    *,
    client: AuthenticatedClient | Client,
    piece: int | Unset = UNSET,
    start: int | Unset = UNSET,
    end: int | Unset = UNSET,
) -> Response[File | Problem]:
    """The content of one text

     A plain text's characters, or an item's JSON. The depot sends it as it reads it, so a text of any
    length
    never sits whole in memory. `piece` and the span `start`, `end` cannot be given together.

    Args:
        text (str): The name of the depot that numbers the text, a hyphen and its number
        revision (int):
        piece (int | Unset):
        start (int | Unset):
        end (int | Unset):

    Raises:
        errors.UnexpectedStatus: If the server returns an undocumented status code and Client.raise_on_unexpected_status is True.
        httpx2.TimeoutException: If the request takes longer than Client.timeout.

    Returns:
        Response[File | Problem]
    """

    kwargs = _get_kwargs(
        text=text,
        revision=revision,
        piece=piece,
        start=start,
        end=end,
    )

    response = await client.get_async_httpx_client().request(**kwargs)

    return _build_response(client=client, response=response)


async def asyncio(
    text: str,
    revision: int,
    *,
    client: AuthenticatedClient | Client,
    piece: int | Unset = UNSET,
    start: int | Unset = UNSET,
    end: int | Unset = UNSET,
) -> File | Problem | None:
    """The content of one text

     A plain text's characters, or an item's JSON. The depot sends it as it reads it, so a text of any
    length
    never sits whole in memory. `piece` and the span `start`, `end` cannot be given together.

    Args:
        text (str): The name of the depot that numbers the text, a hyphen and its number
        revision (int):
        piece (int | Unset):
        start (int | Unset):
        end (int | Unset):

    Raises:
        errors.UnexpectedStatus: If the server returns an undocumented status code and Client.raise_on_unexpected_status is True.
        httpx2.TimeoutException: If the request takes longer than Client.timeout.

    Returns:
        File | Problem
    """

    return (
        await asyncio_detailed(
            text=text,
            revision=revision,
            client=client,
            piece=piece,
            start=start,
            end=end,
        )
    ).parsed
