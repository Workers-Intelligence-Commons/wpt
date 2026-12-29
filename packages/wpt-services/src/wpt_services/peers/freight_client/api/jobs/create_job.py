from http import HTTPStatus
from typing import Any

import httpx2

from ...client import AuthenticatedClient, Client
from ...models.job import Job
from ...models.problem import Problem
from ...models.request import Request
from ...types import Response


def _get_kwargs(
    *,
    body: Request,
) -> dict[str, Any]:
    headers: dict[str, Any] = {}

    _kwargs: dict[str, Any] = {
        "method": "post",
        "url": "/v1/jobs",
    }

    _kwargs["json"] = body.to_dict()

    headers["Content-Type"] = "application/json"

    _kwargs["headers"] = headers
    return _kwargs


def _parse_response(
    *, client: AuthenticatedClient | Client, response: httpx2.Response
) -> Job | Problem:
    if response.status_code == 201:
        response_201 = Job.from_dict(response.json())

        return response_201

    response_default = Problem.from_dict(response.json())

    return response_default


def _build_response(
    *, client: AuthenticatedClient | Client, response: httpx2.Response
) -> Response[Job | Problem]:
    return Response(
        status_code=HTTPStatus(response.status_code),
        content=response.content,
        headers=response.headers,
        parsed=_parse_response(client=client, response=response),
    )


def sync_detailed(
    *,
    client: AuthenticatedClient | Client,
    body: Request,
) -> Response[Job | Problem]:
    """Ask for work

     A request whose delivery exists already is a job done at once. Refused with `busy` when the same
    work is
    queued or running, the answer naming that job: a caller that got no answer sends its request again
    and finds
    its job. Refused with `refused` when an erasure reached its delivery or one of its inputs. Refused
    with
    `queue_full` when as many jobs wait as the freight's administrator allows, 10,000 by default.

    Args:
        body (Request):

    Raises:
        errors.UnexpectedStatus: If the server returns an undocumented status code and Client.raise_on_unexpected_status is True.
        httpx2.TimeoutException: If the request takes longer than Client.timeout.

    Returns:
        Response[Job | Problem]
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
    body: Request,
) -> Job | Problem | None:
    """Ask for work

     A request whose delivery exists already is a job done at once. Refused with `busy` when the same
    work is
    queued or running, the answer naming that job: a caller that got no answer sends its request again
    and finds
    its job. Refused with `refused` when an erasure reached its delivery or one of its inputs. Refused
    with
    `queue_full` when as many jobs wait as the freight's administrator allows, 10,000 by default.

    Args:
        body (Request):

    Raises:
        errors.UnexpectedStatus: If the server returns an undocumented status code and Client.raise_on_unexpected_status is True.
        httpx2.TimeoutException: If the request takes longer than Client.timeout.

    Returns:
        Job | Problem
    """

    return sync_detailed(
        client=client,
        body=body,
    ).parsed


async def asyncio_detailed(
    *,
    client: AuthenticatedClient | Client,
    body: Request,
) -> Response[Job | Problem]:
    """Ask for work

     A request whose delivery exists already is a job done at once. Refused with `busy` when the same
    work is
    queued or running, the answer naming that job: a caller that got no answer sends its request again
    and finds
    its job. Refused with `refused` when an erasure reached its delivery or one of its inputs. Refused
    with
    `queue_full` when as many jobs wait as the freight's administrator allows, 10,000 by default.

    Args:
        body (Request):

    Raises:
        errors.UnexpectedStatus: If the server returns an undocumented status code and Client.raise_on_unexpected_status is True.
        httpx2.TimeoutException: If the request takes longer than Client.timeout.

    Returns:
        Response[Job | Problem]
    """

    kwargs = _get_kwargs(
        body=body,
    )

    response = await client.get_async_httpx_client().request(**kwargs)

    return _build_response(client=client, response=response)


async def asyncio(
    *,
    client: AuthenticatedClient | Client,
    body: Request,
) -> Job | Problem | None:
    """Ask for work

     A request whose delivery exists already is a job done at once. Refused with `busy` when the same
    work is
    queued or running, the answer naming that job: a caller that got no answer sends its request again
    and finds
    its job. Refused with `refused` when an erasure reached its delivery or one of its inputs. Refused
    with
    `queue_full` when as many jobs wait as the freight's administrator allows, 10,000 by default.

    Args:
        body (Request):

    Raises:
        errors.UnexpectedStatus: If the server returns an undocumented status code and Client.raise_on_unexpected_status is True.
        httpx2.TimeoutException: If the request takes longer than Client.timeout.

    Returns:
        Job | Problem
    """

    return (
        await asyncio_detailed(
            client=client,
            body=body,
        )
    ).parsed
