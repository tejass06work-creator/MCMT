"""HTTPX client for the provisional synthetic association batch API."""

from __future__ import annotations

import math
from typing import Any

import httpx

from .schemas import (
    AssociationBatchRequest,
    AssociationBatchResponse,
    SchemaValidationError,
)


ENDPOINT = "/v1/synthetic/association-batches"


class ApiError(RuntimeError):
    """Base class for API transmission and response failures."""


class ApiHTTPError(ApiError):
    """Raised when the server responds with a non-success HTTP status."""

    def __init__(self, status_code: int, response_text: str) -> None:
        self.status_code = status_code
        self.response_text = response_text
        super().__init__(f"API returned HTTP {status_code}: {response_text[:300]}")


class ApiTimeoutError(ApiError):
    """Raised when the API request exceeds its configured timeout."""


class ApiTransportError(ApiError):
    """Raised for connection and other HTTP transport failures."""


class ApiResponseError(ApiError):
    """Raised when a successful HTTP response is not valid JSON."""


class ApiResponseValidationError(ApiError):
    """Raised when response JSON fails schema or request-consistency checks."""


class AssociationApiClient:
    """Send validated synthetic batches through an injectable HTTPX transport."""

    def __init__(
        self,
        base_url: str,
        *,
        timeout: float = 5.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        if not isinstance(base_url, str) or not base_url.strip():
            raise ValueError("base_url must be a non-empty URL string.")
        if not isinstance(timeout, (int, float)) or isinstance(timeout, bool):
            raise TypeError("timeout must be a positive finite number of seconds.")
        if not math.isfinite(float(timeout)) or timeout <= 0:
            raise ValueError("timeout must be a positive finite number of seconds.")
        self.base_url = base_url.rstrip("/")
        self.timeout = float(timeout)
        self._client = httpx.Client(
            base_url=self.base_url,
            timeout=self.timeout,
            transport=transport,
        )

    def post_batch(
        self, request: AssociationBatchRequest
    ) -> AssociationBatchResponse:
        """POST one validated batch and validate the matching API response."""
        if not isinstance(request, AssociationBatchRequest):
            raise TypeError("request must be an AssociationBatchRequest.")
        try:
            response = self._client.post(ENDPOINT, json=request.to_dict())
        except httpx.TimeoutException as exc:
            raise ApiTimeoutError(
                f"API request timed out after {self.timeout:g} seconds."
            ) from exc
        except httpx.TransportError as exc:
            raise ApiTransportError(f"API transport failed: {exc}") from exc

        if not 200 <= response.status_code < 300:
            raise ApiHTTPError(response.status_code, response.text)
        try:
            payload: Any = response.json()
        except ValueError as exc:
            raise ApiResponseError("API returned malformed JSON.") from exc
        try:
            result = AssociationBatchResponse.from_dict(payload)
            result.validate_for_request(request)
        except SchemaValidationError as exc:
            raise ApiResponseValidationError(str(exc)) from exc
        return result

    def close(self) -> None:
        """Close the underlying HTTPX client and its transport."""
        self._client.close()

    def __enter__(self) -> AssociationApiClient:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()
