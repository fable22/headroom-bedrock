from __future__ import annotations

import hashlib
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum, unique
from typing import Final

ALGORITHM: Final = "AWS4-HMAC-SHA256"
SIGNATURE_HEX: Final = frozenset("0123456789abcdef")
SIGNATURE_LENGTH: Final = 64
DATE_STAMP_LENGTH: Final = 8
CREDENTIAL_SCOPE_PARTS: Final = 5
REQUIRED_AUTHORIZATION_PARAMETERS: Final = frozenset({"Credential", "SignedHeaders", "Signature"})
ACCEPTED_SERVICES: Final = frozenset({"bedrock", "bedrock-runtime"})


@unique
class SigV4RejectionReason(StrEnum):
    MISSING_AUTHORIZATION = "missing_authorization"
    INVALID_ALGORITHM = "invalid_algorithm"
    INVALID_AUTHORIZATION = "invalid_authorization"
    INVALID_SCOPE = "invalid_scope"
    INVALID_REGION = "invalid_region"
    INVALID_SERVICE = "invalid_service"
    INVALID_SIGNED_HEADERS = "invalid_signed_headers"
    MISSING_SIGNED_HEADER = "missing_signed_header"
    UNSIGNED_SESSION_CREDENTIAL = "unsigned_session_token"
    UNSIGNED_STREAM_ACCEPT = "unsigned_stream_accept"
    INVALID_PAYLOAD_HASH = "invalid_payload_hash"
    PAYLOAD_HASH_MISMATCH = "payload_hash_mismatch"


@dataclass(frozen=True, slots=True)
class SigV4Inspection:
    region: str
    service: str
    signed_headers: tuple[str, ...]
    payload_hash_checked: bool


@dataclass(frozen=True, slots=True)
class SigV4Rejection:
    reason: SigV4RejectionReason


@dataclass(frozen=True, slots=True)
class _AuthorizationParts:
    credential: str
    signed_headers: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class _AuthorizationParameters:
    credential: str
    signed_headers: str
    signature: str


@dataclass(frozen=True, slots=True)
class _ParsedSigV4Request:
    service: str
    signed_headers: tuple[str, ...]


type SigV4Result = SigV4Inspection | SigV4Rejection
type AuthorizationResult = _AuthorizationParts | SigV4Rejection
type ParsedSigV4RequestResult = _ParsedSigV4Request | SigV4Rejection


def inspect_sigv4(
    headers: Mapping[str, str],
    body: bytes,
    *,
    region: str,
    requires_stream_accept: bool,
) -> SigV4Result:
    normalized = {name.casefold(): value.strip() for name, value in headers.items()}
    parsed_request = _parse_request(normalized, region, requires_stream_accept)
    match parsed_request:
        case SigV4Rejection():
            return parsed_request
        case _ParsedSigV4Request():
            return _inspect_payload(parsed_request, normalized, body, region)


def _parse_request(
    headers: Mapping[str, str], expected_region: str, requires_stream_accept: bool
) -> ParsedSigV4RequestResult:
    authorization = headers.get("authorization")
    if authorization is None:
        return SigV4Rejection(reason=SigV4RejectionReason.MISSING_AUTHORIZATION)
    authorization_result = _parse_authorization(authorization)
    match authorization_result:
        case SigV4Rejection():
            return authorization_result
        case _AuthorizationParts():
            return _validate_parsed_request(
                authorization_result,
                headers,
                expected_region,
                requires_stream_accept,
            )


def _validate_parsed_request(
    authorization: _AuthorizationParts,
    headers: Mapping[str, str],
    expected_region: str,
    requires_stream_accept: bool,
) -> ParsedSigV4RequestResult:
    scope_result = _inspect_scope(authorization.credential, expected_region)
    match scope_result:
        case SigV4Rejection():
            return scope_result
        case str() as service:
            header_validation = _validate_signed_headers(
                authorization.signed_headers,
                headers,
                requires_stream_accept,
            )
            match header_validation:
                case SigV4Rejection():
                    return header_validation
                case None:
                    return _ParsedSigV4Request(
                        service=service,
                        signed_headers=authorization.signed_headers,
                    )


def _validate_signed_headers(
    signed_headers: tuple[str, ...], headers: Mapping[str, str], requires_stream_accept: bool
) -> SigV4Rejection | None:
    if _missing_signed_header(signed_headers, headers) is not None:
        return SigV4Rejection(reason=SigV4RejectionReason.MISSING_SIGNED_HEADER)
    if "x-amz-security-token" in headers and "x-amz-security-token" not in signed_headers:
        return SigV4Rejection(reason=SigV4RejectionReason.UNSIGNED_SESSION_CREDENTIAL)
    if (
        requires_stream_accept
        and "x-amzn-bedrock-accept" in headers
        and "x-amzn-bedrock-accept" not in signed_headers
    ):
        return SigV4Rejection(reason=SigV4RejectionReason.UNSIGNED_STREAM_ACCEPT)
    return None


def _inspect_payload(
    request: _ParsedSigV4Request,
    headers: Mapping[str, str],
    body: bytes,
    region: str,
) -> SigV4Result:
    payload_result = _inspect_payload_hash(headers, request.signed_headers, body)
    match payload_result:
        case SigV4Rejection():
            return payload_result
        case bool() as payload_hash_checked:
            return SigV4Inspection(
                region=region,
                service=request.service,
                signed_headers=request.signed_headers,
                payload_hash_checked=payload_hash_checked,
            )


def _parse_authorization(value: str) -> AuthorizationResult:
    algorithm, separator, parameters = value.partition(" ")
    if algorithm != ALGORITHM:
        return SigV4Rejection(reason=SigV4RejectionReason.INVALID_ALGORITHM)
    if separator == "" or parameters == "":
        return SigV4Rejection(reason=SigV4RejectionReason.INVALID_AUTHORIZATION)
    parsed_parameters = _authorization_parameters(parameters)
    match parsed_parameters:
        case SigV4Rejection():
            return parsed_parameters
        case _AuthorizationParameters():
            pass
    if len(parsed_parameters.signature) != SIGNATURE_LENGTH or not all(
        character in SIGNATURE_HEX for character in parsed_parameters.signature
    ):
        return SigV4Rejection(reason=SigV4RejectionReason.INVALID_AUTHORIZATION)
    headers = tuple(parsed_parameters.signed_headers.split(";"))
    if (
        not headers
        or any(header == "" or header != header.casefold() for header in headers)
        or len(headers) != len(set(headers))
        or "host" not in headers
        or "x-amz-date" not in headers
    ):
        return SigV4Rejection(reason=SigV4RejectionReason.INVALID_SIGNED_HEADERS)
    return _AuthorizationParts(credential=parsed_parameters.credential, signed_headers=headers)


def _authorization_parameters(value: str) -> _AuthorizationParameters | SigV4Rejection:
    parameters: dict[str, str] = {}
    for item in value.split(","):
        name, separator, parameter_value = item.strip().partition("=")
        if separator == "" or name == "" or parameter_value == "" or name in parameters:
            return SigV4Rejection(reason=SigV4RejectionReason.INVALID_AUTHORIZATION)
        parameters[name] = parameter_value
    if frozenset(parameters) != REQUIRED_AUTHORIZATION_PARAMETERS:
        return SigV4Rejection(reason=SigV4RejectionReason.INVALID_AUTHORIZATION)
    return _AuthorizationParameters(
        credential=parameters["Credential"],
        signed_headers=parameters["SignedHeaders"],
        signature=parameters["Signature"],
    )


def _inspect_scope(credential: str, expected_region: str) -> str | SigV4Rejection:
    parts = credential.split("/")
    if len(parts) != CREDENTIAL_SCOPE_PARTS:
        return SigV4Rejection(reason=SigV4RejectionReason.INVALID_SCOPE)
    access_key, date_stamp, region, service, terminal = parts
    if access_key == "" or len(date_stamp) != DATE_STAMP_LENGTH or not date_stamp.isdecimal():
        return SigV4Rejection(reason=SigV4RejectionReason.INVALID_SCOPE)
    if terminal != "aws4_request":
        return SigV4Rejection(reason=SigV4RejectionReason.INVALID_SCOPE)
    if region != expected_region:
        return SigV4Rejection(reason=SigV4RejectionReason.INVALID_REGION)
    if service not in ACCEPTED_SERVICES:
        return SigV4Rejection(reason=SigV4RejectionReason.INVALID_SERVICE)
    return service


def _missing_signed_header(
    signed_headers: tuple[str, ...], headers: Mapping[str, str]
) -> str | None:
    return next((header for header in signed_headers if header not in headers), None)


def _inspect_payload_hash(
    headers: Mapping[str, str], signed_headers: tuple[str, ...], body: bytes
) -> bool | SigV4Rejection:
    payload_hash = headers.get("x-amz-content-sha256")
    if payload_hash is None:
        return False
    if "x-amz-content-sha256" not in signed_headers or len(payload_hash) != SIGNATURE_LENGTH:
        return SigV4Rejection(reason=SigV4RejectionReason.INVALID_PAYLOAD_HASH)
    if not all(character in SIGNATURE_HEX for character in payload_hash):
        return SigV4Rejection(reason=SigV4RejectionReason.INVALID_PAYLOAD_HASH)
    if hashlib.sha256(body).hexdigest() != payload_hash:
        return SigV4Rejection(reason=SigV4RejectionReason.PAYLOAD_HASH_MISMATCH)
    return True


def redacted_sigv4_metadata(result: SigV4Result) -> SigV4Inspection | None:
    match result:
        case SigV4Inspection():
            return result
        case SigV4Rejection():
            return None
