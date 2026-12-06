"""Shared API exceptions that can be imported without loading recognition dependencies."""

from dataclasses import dataclass


@dataclass
class InputValidationError(Exception):
    code: str
    message: str
    status_code: int = 400
