from http import HTTPStatus
from typing import Any, cast

import httpx2

from ...client import AuthenticatedClient, Client
from ...models.find_matches_body import FindMatchesBody
from ...models.problem import Problem
from ...types import Response


def _get_kwargs(
    *,
    body: FindMatchesBody,
) -> dict[str, Any]:
    headers: dict[str, Any] = {}

    _kwargs: dict[str, Any] = {
        "method": "post",
        "url": "/v1/matches",
    }

    _kwargs["json"] = body.to_dict()

    headers["Content-Type"] = "application/json"

    _kwargs["headers"] = headers
    return _kwargs


def _parse_response(
    *, client: AuthenticatedClient | Client, response: httpx2.Response
) -> Problem | list[list[list[int] | None]]:
    if response.status_code == 200:
        response_200 = []
        _response_200 = response.json()
        for response_200_item_data in _response_200:
            response_200_item = []
            _response_200_item = response_200_item_data
            for response_200_item_item_data in _response_200_item:

                def _parse_response_200_item_item(data: object) -> list[int] | None:
                    if data is None:
                        return data
                    try:
                        if not isinstance(data, list):
                            raise TypeError()
                        response_200_item_item_type_0 = cast(list[int], data)

                        return response_200_item_item_type_0
                    except TypeError, ValueError, AttributeError, KeyError:
                        pass
                    return cast(list[int] | None, data)

                response_200_item_item = _parse_response_200_item_item(
                    response_200_item_item_data
                )

                response_200_item.append(response_200_item_item)

            response_200.append(response_200_item)

        return response_200

    response_default = Problem.from_dict(response.json())

    return response_default


def _build_response(
    *, client: AuthenticatedClient | Client, response: httpx2.Response
) -> Response[Problem | list[list[list[int] | None]]]:
    return Response(
        status_code=HTTPStatus(response.status_code),
        content=response.content,
        headers=response.headers,
        parsed=_parse_response(client=client, response=response),
    )


def sync_detailed(
    *,
    client: AuthenticatedClient | Client,
    body: FindMatchesBody,
) -> Response[Problem | list[list[list[int] | None]]]:
    """Where quoted passages lie in texts

    Args:
        body (FindMatchesBody):

    Raises:
        errors.UnexpectedStatus: If the server returns an undocumented status code and Client.raise_on_unexpected_status is True.
        httpx2.TimeoutException: If the request takes longer than Client.timeout.

    Returns:
        Response[Problem | list[list[list[int] | None]]]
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
    body: FindMatchesBody,
) -> Problem | list[list[list[int] | None]] | None:
    """Where quoted passages lie in texts

    Args:
        body (FindMatchesBody):

    Raises:
        errors.UnexpectedStatus: If the server returns an undocumented status code and Client.raise_on_unexpected_status is True.
        httpx2.TimeoutException: If the request takes longer than Client.timeout.

    Returns:
        Problem | list[list[list[int] | None]]
    """

    return sync_detailed(
        client=client,
        body=body,
    ).parsed


async def asyncio_detailed(
    *,
    client: AuthenticatedClient | Client,
    body: FindMatchesBody,
) -> Response[Problem | list[list[list[int] | None]]]:
    """Where quoted passages lie in texts

    Args:
        body (FindMatchesBody):

    Raises:
        errors.UnexpectedStatus: If the server returns an undocumented status code and Client.raise_on_unexpected_status is True.
        httpx2.TimeoutException: If the request takes longer than Client.timeout.

    Returns:
        Response[Problem | list[list[list[int] | None]]]
    """

    kwargs = _get_kwargs(
        body=body,
    )

    response = await client.get_async_httpx_client().request(**kwargs)

    return _build_response(client=client, response=response)


async def asyncio(
    *,
    client: AuthenticatedClient | Client,
    body: FindMatchesBody,
) -> Problem | list[list[list[int] | None]] | None:
    """Where quoted passages lie in texts

    Args:
        body (FindMatchesBody):

    Raises:
        errors.UnexpectedStatus: If the server returns an undocumented status code and Client.raise_on_unexpected_status is True.
        httpx2.TimeoutException: If the request takes longer than Client.timeout.

    Returns:
        Problem | list[list[list[int] | None]]
    """

    return (
        await asyncio_detailed(
            client=client,
            body=body,
        )
    ).parsed
