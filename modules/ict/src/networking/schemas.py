"""Validated JSON structures for the provisional synthetic sync API."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Mapping


SCHEMA_VERSION = 1


class SchemaValidationError(ValueError):
    """Raised when an API request or response violates its JSON schema."""


def _require_object(value: object, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise SchemaValidationError(f"{label} must be a JSON object.")
    return value


def _require_exact_fields(
    value: Mapping[str, Any], expected: set[str], label: str
) -> None:
    missing = expected - set(value)
    extra = set(value) - expected
    if missing or extra:
        details = []
        if missing:
            details.append(f"missing fields: {sorted(missing)}")
        if extra:
            details.append(f"unexpected fields: {sorted(extra)}")
        raise SchemaValidationError(f"{label} has " + "; ".join(details) + ".")


def _require_non_empty_string(value: object, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise SchemaValidationError(f"{label} must be a non-empty string.")
    return value


def _require_prefixed_string(value: object, prefix: str, label: str) -> str:
    text = _require_non_empty_string(value, label)
    if not text.startswith(prefix) or len(text) == len(prefix):
        raise SchemaValidationError(f"{label} must use the {prefix!r} prefix.")
    return text


def _require_version(value: object, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise SchemaValidationError(f"{label} must be a non-negative integer.")
    return value


def _require_schema_version(value: object) -> int:
    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or value != SCHEMA_VERSION
    ):
        raise SchemaValidationError(
            f"schema_version must be {SCHEMA_VERSION}."
        )
    return SCHEMA_VERSION


@dataclass(frozen=True)
class AssignmentRecord:
    """One synthetic tracklet assignment to a simulated global ID."""

    tracklet_id: str
    simulated_global_id: str
    match_cost: float | None
    mock_label: str

    def __post_init__(self) -> None:
        _require_prefixed_string(self.tracklet_id, "SYNTH_", "tracklet_id")
        _require_prefixed_string(
            self.simulated_global_id, "GID_", "simulated_global_id"
        )
        _require_prefixed_string(self.mock_label, "mock-", "mock_label")
        if self.match_cost is not None:
            if (
                isinstance(self.match_cost, bool)
                or not isinstance(self.match_cost, (int, float))
                or not math.isfinite(float(self.match_cost))
                or self.match_cost < 0
            ):
                raise SchemaValidationError(
                    "match_cost must be null or a finite, non-negative number."
                )

    @classmethod
    def from_dict(cls, value: object) -> AssignmentRecord:
        """Parse and validate one assignment object."""
        obj = _require_object(value, "assignment")
        _require_exact_fields(
            obj,
            {"tracklet_id", "simulated_global_id", "match_cost", "mock_label"},
            "assignment",
        )
        return cls(
            tracklet_id=obj["tracklet_id"],
            simulated_global_id=obj["simulated_global_id"],
            match_cost=obj["match_cost"],
            mock_label=obj["mock_label"],
        )

    def to_dict(self) -> dict[str, object]:
        """Serialize this assignment using the provisional field names."""
        return {
            "tracklet_id": self.tracklet_id,
            "simulated_global_id": self.simulated_global_id,
            "match_cost": self.match_cost,
            "mock_label": self.mock_label,
        }


@dataclass(frozen=True)
class AssociationBatchRequest:
    """A versioned batch containing only synthetic association outputs."""

    batch_id: str
    expected_state_version: int
    assignments: tuple[AssignmentRecord, ...]
    unmatched_global_ids: tuple[str, ...] = ()
    schema_version: int = SCHEMA_VERSION

    def __post_init__(self) -> None:
        _require_schema_version(self.schema_version)
        _require_non_empty_string(self.batch_id, "batch_id")
        if not self.batch_id.startswith("synthetic-"):
            raise SchemaValidationError("batch_id must use the 'synthetic-' prefix.")
        _require_version(self.expected_state_version, "expected_state_version")
        if not isinstance(self.assignments, tuple) or any(
            not isinstance(item, AssignmentRecord) for item in self.assignments
        ):
            raise SchemaValidationError(
                "assignments must be a tuple of AssignmentRecord values."
            )
        tracklet_ids = [item.tracklet_id for item in self.assignments]
        if len(tracklet_ids) != len(set(tracklet_ids)):
            raise SchemaValidationError("assignment tracklet_id values must be unique.")
        if not isinstance(self.unmatched_global_ids, tuple):
            raise SchemaValidationError("unmatched_global_ids must be a tuple.")
        for global_id in self.unmatched_global_ids:
            _require_prefixed_string(global_id, "GID_", "unmatched_global_ids entry")
        if len(self.unmatched_global_ids) != len(set(self.unmatched_global_ids)):
            raise SchemaValidationError("unmatched_global_ids must be unique.")

    @classmethod
    def from_dict(cls, value: object) -> AssociationBatchRequest:
        """Parse and validate a request payload."""
        obj = _require_object(value, "request")
        _require_exact_fields(
            obj,
            {
                "schema_version",
                "batch_id",
                "expected_state_version",
                "assignments",
                "unmatched_global_ids",
            },
            "request",
        )
        assignments = obj["assignments"]
        unmatched_ids = obj["unmatched_global_ids"]
        if not isinstance(assignments, list):
            raise SchemaValidationError("assignments must be a JSON array.")
        if not isinstance(unmatched_ids, list):
            raise SchemaValidationError("unmatched_global_ids must be a JSON array.")
        return cls(
            schema_version=_require_schema_version(obj["schema_version"]),
            batch_id=_require_non_empty_string(obj["batch_id"], "batch_id"),
            expected_state_version=_require_version(
                obj["expected_state_version"], "expected_state_version"
            ),
            assignments=tuple(AssignmentRecord.from_dict(item) for item in assignments),
            unmatched_global_ids=tuple(
                _require_non_empty_string(item, "unmatched_global_ids entry")
                for item in unmatched_ids
            ),
        )

    def to_dict(self) -> dict[str, object]:
        """Serialize to a JSON-compatible dictionary."""
        return {
            "schema_version": self.schema_version,
            "batch_id": self.batch_id,
            "expected_state_version": self.expected_state_version,
            "assignments": [item.to_dict() for item in self.assignments],
            "unmatched_global_ids": list(self.unmatched_global_ids),
        }


@dataclass(frozen=True)
class AssociationBatchResponse:
    """Validated acceptance or rejection response from the mock API."""

    batch_id: str
    status: str
    state_version: int
    accepted_tracklet_ids: tuple[str, ...]
    rejected_tracklet_ids: tuple[str, ...]
    error_code: str | None = None
    schema_version: int = SCHEMA_VERSION

    def __post_init__(self) -> None:
        _require_schema_version(self.schema_version)
        _require_non_empty_string(self.batch_id, "batch_id")
        if not isinstance(self.status, str) or self.status not in {"accepted", "rejected"}:
            raise SchemaValidationError("status must be 'accepted' or 'rejected'.")
        _require_version(self.state_version, "state_version")
        for label, values in (
            ("accepted_tracklet_ids", self.accepted_tracklet_ids),
            ("rejected_tracklet_ids", self.rejected_tracklet_ids),
        ):
            if not isinstance(values, tuple):
                raise SchemaValidationError(f"{label} must be a tuple.")
            for value in values:
                _require_non_empty_string(value, f"{label} entry")
            if len(values) != len(set(values)):
                raise SchemaValidationError(f"{label} must contain unique values.")
        if set(self.accepted_tracklet_ids) & set(self.rejected_tracklet_ids):
            raise SchemaValidationError(
                "a tracklet cannot appear in both accepted and rejected lists."
            )
        if self.status == "accepted":
            if self.error_code is not None or self.rejected_tracklet_ids:
                raise SchemaValidationError(
                    "accepted responses cannot include an error or rejected tracklets."
                )
        else:
            if not isinstance(self.error_code, str) or self.error_code not in {
                "duplicate_batch",
                "stale_state_version",
            }:
                raise SchemaValidationError(
                    "rejected response error_code must identify a supported mock rejection."
                )
            if self.accepted_tracklet_ids:
                raise SchemaValidationError(
                    "rejected responses cannot include accepted tracklets."
                )

    @classmethod
    def from_dict(cls, value: object) -> AssociationBatchResponse:
        """Parse and validate a response JSON object."""
        obj = _require_object(value, "response")
        _require_exact_fields(
            obj,
            {
                "schema_version",
                "batch_id",
                "status",
                "state_version",
                "accepted_tracklet_ids",
                "rejected_tracklet_ids",
                "error_code",
            },
            "response",
        )
        accepted = obj["accepted_tracklet_ids"]
        rejected = obj["rejected_tracklet_ids"]
        if not isinstance(accepted, list) or not isinstance(rejected, list):
            raise SchemaValidationError("tracklet ID fields must be JSON arrays.")
        return cls(
            schema_version=_require_schema_version(obj["schema_version"]),
            batch_id=_require_non_empty_string(obj["batch_id"], "batch_id"),
            status=obj["status"],
            state_version=_require_version(obj["state_version"], "state_version"),
            accepted_tracklet_ids=tuple(
                _require_non_empty_string(item, "accepted_tracklet_ids entry")
                for item in accepted
            ),
            rejected_tracklet_ids=tuple(
                _require_non_empty_string(item, "rejected_tracklet_ids entry")
                for item in rejected
            ),
            error_code=obj["error_code"],
        )

    def validate_for_request(self, request: AssociationBatchRequest) -> None:
        """Check that response contents are consistent with its request."""
        if self.batch_id != request.batch_id:
            raise SchemaValidationError(
                f"response batch_id {self.batch_id!r} does not match "
                f"request batch_id {request.batch_id!r}."
            )
        submitted_ids = {item.tracklet_id for item in request.assignments}
        reported_ids = set(self.accepted_tracklet_ids) | set(self.rejected_tracklet_ids)
        if reported_ids != submitted_ids:
            raise SchemaValidationError(
                "response tracklet IDs must account for every submitted assignment exactly once."
            )
        if self.status == "accepted":
            expected_version = request.expected_state_version + 1
            if self.state_version != expected_version:
                raise SchemaValidationError(
                    f"accepted response state_version must be {expected_version}."
                )

    def to_dict(self) -> dict[str, object]:
        """Serialize to a JSON-compatible dictionary."""
        return {
            "schema_version": self.schema_version,
            "batch_id": self.batch_id,
            "status": self.status,
            "state_version": self.state_version,
            "accepted_tracklet_ids": list(self.accepted_tracklet_ids),
            "rejected_tracklet_ids": list(self.rejected_tracklet_ids),
            "error_code": self.error_code,
        }
