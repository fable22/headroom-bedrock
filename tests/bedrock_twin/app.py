from __future__ import annotations

import base64
import json
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Final, override

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from pydantic import ValidationError

from tests.bedrock_twin.cache_ledger import CacheLedger
from tests.bedrock_twin.cache_ledger_serialization import LedgerDocument
from tests.bedrock_twin.cache_policy import CACHE_POLICY
from tests.bedrock_twin.clock import FrozenClock, Timestamp
from tests.bedrock_twin.control_plane import ControlPlaneError, list_inference_profiles
from tests.bedrock_twin.converse_adapter import (
    ConverseExecution,
    complete_converse,
    parse_converse_request,
)
from tests.bedrock_twin.converse_models import (
    ConverseCompletion,
    ConverseFixture,
    ValidationException,
)
from tests.bedrock_twin.converse_stream import ConverseStreamEvent, build_converse_stream
from tests.bedrock_twin.eventstream import (
    EventMessage,
    Header,
    HeaderType,
    decode_messages,
    encode_message,
)
from tests.bedrock_twin.faults import FaultKind, FaultSelectionError, http_fault, select_fault
from tests.bedrock_twin.invoke_adapter import (
    InvokeContext,
    InvokeErrorResponse,
    InvokeJsonResponse,
    InvokeResponse,
    InvokeState,
    InvokeStreamResponse,
    execute_invoke,
)
from tests.bedrock_twin.invoke_models import (
    InvokeFixture,
    InvokeHeaders,
    InvokeRequest,
    InvokeRoute,
    load_invoke_fixture,
)
from tests.bedrock_twin.reporting import LedgerSnapshot, RequestReport, redact_headers, report_sigv4
from tests.bedrock_twin.sigv4 import SigV4Inspection, SigV4Rejection, inspect_sigv4

if TYPE_CHECKING:
    from tests.bedrock_twin.usage import UsageLedger

FIXTURE_ROOT: Final = Path(__file__).parents[1] / "parity" / "fixtures" / "bedrock_contracts"
RUNTIME_OPERATIONS: Final = frozenset(
    {"InvokeModel", "InvokeModelWithResponseStream", "Converse", "ConverseStream"}
)


@dataclass(frozen=True, slots=True)
class TwinConfig:
    fixture_root: Path = FIXTURE_ROOT
    region: str = "us-east-1"
    profile: str = "twin-profile"
    allow_unsigned: bool = False


@dataclass(frozen=True, slots=True)
class ScenarioSelectionError(Exception):
    reason: str

    @override
    def __str__(self) -> str:
        return f"twin scenario rejected request: {self.reason}"


@dataclass(frozen=True, slots=True)
class RequestRecord:
    headers: Mapping[str, str]
    operation: str
    model_id: str | None
    status_code: int
    fault: FaultKind
    inspection: SigV4Inspection | None


@dataclass(frozen=True, slots=True)
class RequestEnvelope:
    request: Request
    body: bytes
    operation: str
    model_id: str | None
    requires_stream_accept: bool

    def record(
        self,
        status_code: int,
        fault: FaultKind,
        inspection: SigV4Inspection | None,
    ) -> RequestRecord:
        return RequestRecord(
            headers=self.request.headers,
            operation=self.operation,
            model_id=self.model_id,
            status_code=status_code,
            fault=fault,
            inspection=inspection,
        )


@dataclass(frozen=True, slots=True)
class SignatureRejected:
    envelope: RequestEnvelope

    def record(self, status_code: int, fault: FaultKind) -> RequestRecord:
        return self.envelope.record(status_code, fault, inspection=None)


@dataclass(frozen=True, slots=True)
class InspectedRequest:
    envelope: RequestEnvelope
    inspection: SigV4Inspection | None

    def record(self, status_code: int, fault: FaultKind) -> RequestRecord:
        return self.envelope.record(status_code, fault, inspection=self.inspection)


type RequestInspection = InspectedRequest | SignatureRejected


@dataclass(frozen=True, slots=True)
class InvalidSyntheticRequest:
    request: InspectedRequest


@dataclass(frozen=True, slots=True)
class PreparedInvokeRequest:
    request: InspectedRequest
    fault: FaultKind
    fixture: InvokeFixture
    invoke_request: InvokeRequest


type InvokePreparation = InvalidSyntheticRequest | PreparedInvokeRequest


@dataclass(frozen=True, slots=True)
class PreparedConverseRequest:
    request: InspectedRequest
    fault: FaultKind
    fixture: ConverseFixture
    stream: bool


type ConversePreparation = InvalidSyntheticRequest | PreparedConverseRequest


@dataclass(frozen=True, slots=True)
class FixtureCatalog:
    invokes: tuple[InvokeFixture, ...]
    converses: tuple[ConverseFixture, ...]

    @classmethod
    def load(cls, root: Path) -> FixtureCatalog:
        native_root = root / "claude_native_invoke_model"
        converse_root = root / "litellm_converse"
        invokes = tuple(
            load_invoke_fixture(native_root / name)
            for name in (
                "IM-01.json",
                "IM-02-cache.json",
                "IM-03-under-min.json",
                "IMS-01.json",
                "IM-04-error.json",
            )
        )
        converses = tuple(
            ConverseFixture.model_validate_json((converse_root / name).read_text(encoding="utf-8"))
            for name in (
                "CV-01.json",
                "CV-cache.json",
                "CV-02.json",
                "CV-03.json",
                "CV-invalid-role.json",
                "CV-invalid-tool-pair.json",
                "CV-malformed-pointer.json",
                "CVS-01.json",
                "CVS-02.json",
                "CVS-error.json",
            )
        )
        return cls(invokes=invokes, converses=converses)

    def invoke(self, scenario: str | None, route: InvokeRoute) -> InvokeFixture:
        selected = scenario if scenario is not None else _default_invoke_scenario(route)
        fixture = next(
            (fixture for fixture in self.invokes if fixture.fixture_id == selected),
            None,
        )
        if fixture is None or fixture.route is not route:
            raise ScenarioSelectionError(reason="unknown_invoke_scenario")
        return fixture

    def converse(self, scenario: str | None, stream: bool) -> ConverseFixture:
        selected = scenario if scenario is not None else ("CVS-01" if stream else "CV-01")
        fixture = next(
            (fixture for fixture in self.converses if fixture.fixture_id == selected),
            None,
        )
        expected_route = "converse_stream" if stream else "converse"
        if fixture is None or fixture.route != expected_route:
            raise ScenarioSelectionError(reason="unknown_converse_scenario")
        return fixture


class TwinState:
    config: TwinConfig
    catalog: FixtureCatalog
    _ledger: CacheLedger
    _reports: tuple[RequestReport, ...]
    _last_usage: UsageLedger | None

    def __init__(self, config: TwinConfig, catalog: FixtureCatalog) -> None:
        self.config = config
        self.catalog = catalog
        self._ledger = CacheLedger.empty(CACHE_POLICY)
        self._reports = ()
        self._last_usage = None

    def invoke(self, fixture: InvokeFixture, request: InvokeRequest) -> InvokeResponse:
        state = InvokeState(
            cache_ledger=self._ledger,
            clock=self._clock(),
            context=InvokeContext(
                region=self.config.region,
                profile=self.config.profile,
                synthetic_tokens_before_marker=fixture.synthetic_tokens_before_marker,
                cache_minimum_tokens=fixture.cache_minimum_tokens,
            ),
        )
        transition = execute_invoke(state, request)
        self._ledger = transition.state.cache_ledger
        match transition.response:
            case InvokeJsonResponse(usage=usage):
                self._last_usage = usage
            case InvokeStreamResponse(usage=usage):
                self._last_usage = usage
            case InvokeErrorResponse():
                self._last_usage = None
        return transition.response

    def converse(self, fixture: ConverseFixture, payload: bytes) -> ConverseCompletion:
        execution = ConverseExecution(
            fixture=fixture,
            request=parse_converse_request(payload),
            ledger=self._ledger,
            clock=self._clock(),
        )
        result = complete_converse(execution)
        self._ledger = result.cache_ledger
        self._last_usage = result.usage_ledger
        return result.completion

    def record(self, record: RequestRecord) -> None:
        self._reports = (
            *self._reports,
            RequestReport(
                operation=record.operation,
                model_id=record.model_id,
                status_code=record.status_code,
                fault=None if record.fault is FaultKind.NONE else record.fault.value,
                headers=redact_headers(record.headers),
                sigv4=report_sigv4(record.inspection),
                usage=self._last_usage,
            ),
        )
        self._last_usage = None

    def snapshot(self) -> LedgerSnapshot:
        return LedgerSnapshot(
            request_count=sum(report.operation in RUNTIME_OPERATIONS for report in self._reports),
            ledger=LedgerDocument(
                policy_version=str(self._ledger.policy.version),
                entries=self._ledger.entries,
                events=self._ledger.events,
            ),
            reports=self._reports,
        )

    def reset(self) -> LedgerSnapshot:
        self._ledger = CacheLedger.empty(CACHE_POLICY)
        self._reports = ()
        self._last_usage = None
        return self.snapshot()

    def _clock(self) -> FrozenClock:
        return FrozenClock(Timestamp(100 + len(self._ledger.events)))


class TwinRoutes:
    _twin: TwinState

    def __init__(self, twin: TwinState) -> None:
        self._twin = twin

    def register(self, app: FastAPI) -> None:
        app.add_api_route("/inference-profiles", self.profiles, methods=["GET"])
        app.add_api_route("/model/{model_id:path}/invoke", self.invoke_model, methods=["POST"])
        app.add_api_route(
            "/model/{model_id:path}/invoke-with-response-stream",
            self.invoke_model_stream,
            methods=["POST"],
        )
        app.add_api_route("/model/{model_id:path}/converse", self.converse, methods=["POST"])
        app.add_api_route(
            "/model/{model_id:path}/converse-stream",
            self.converse_stream,
            methods=["POST"],
        )
        app.add_api_route("/__twin/ledger", self.ledger, methods=["GET"])
        app.add_api_route("/__twin/reset", self.reset, methods=["POST"])

    async def profiles(self, request: Request) -> Response:
        envelope = RequestEnvelope(
            request=request,
            body=b"",
            operation="ListInferenceProfiles",
            model_id=None,
            requires_stream_accept=False,
        )
        match self._inspect(envelope):
            case SignatureRejected() as rejected:
                self._record(rejected, 403, FaultKind.NONE)
                return _sigv4_rejection()
            case InspectedRequest() as inspected:
                return self._profiles_response(inspected)

    async def invoke_model(self, model_id: str, request: Request) -> Response:
        return await self._invoke(request, model_id, InvokeRoute.INVOKE_MODEL)

    async def invoke_model_stream(self, model_id: str, request: Request) -> Response:
        return await self._invoke(
            request,
            model_id,
            InvokeRoute.INVOKE_MODEL_WITH_RESPONSE_STREAM,
        )

    async def converse(self, model_id: str, request: Request) -> Response:
        return await self._converse(request, model_id, stream=False)

    async def converse_stream(self, model_id: str, request: Request) -> Response:
        return await self._converse(request, model_id, stream=True)

    async def ledger(self) -> Response:
        return JSONResponse(content=self._twin.snapshot().model_dump(mode="json"))

    async def reset(self) -> Response:
        return JSONResponse(content=self._twin.reset().model_dump(mode="json"))

    def _inspect(self, envelope: RequestEnvelope) -> RequestInspection:
        inspection = _inspect(
            self._twin.config,
            envelope.request.headers,
            envelope.body,
            requires_stream_accept=envelope.requires_stream_accept,
        )
        match inspection:
            case SigV4Rejection():
                return SignatureRejected(envelope)
            case SigV4Inspection() | None:
                return InspectedRequest(envelope, inspection)

    def _profiles_response(self, request: InspectedRequest) -> Response:
        profile_type = _profile_type(request.envelope.request)
        query_params = request.envelope.request.query_params
        if profile_type is None and "type" in query_params and "typeEquals" in query_params:
            self._record(request, 400, FaultKind.VALIDATION)
            return _error_response(400, "ValidationException", "conflicting profile type")
        try:
            page = list_inference_profiles(
                profile_type,
                _optional_positive_integer(query_params.get("maxResults")),
                query_params.get("nextToken"),
            )
        except ControlPlaneError:
            self._record(request, 400, FaultKind.VALIDATION)
            return _error_response(400, "ValidationException", "invalid profile query")
        self._record(request, 200, FaultKind.NONE)
        return JSONResponse(content=page.model_dump(by_alias=True, mode="json"))

    async def _invoke(self, request: Request, model_id: str, route: InvokeRoute) -> Response:
        match route:
            case InvokeRoute.INVOKE_MODEL:
                operation = "InvokeModel"
                requires_stream_accept = False
            case InvokeRoute.INVOKE_MODEL_WITH_RESPONSE_STREAM:
                operation = "InvokeModelWithResponseStream"
                requires_stream_accept = True
        envelope = RequestEnvelope(
            request=request,
            body=await request.body(),
            operation=operation,
            model_id=model_id,
            requires_stream_accept=requires_stream_accept,
        )
        match self._inspect(envelope):
            case SignatureRejected() as rejected:
                self._record(rejected, 403, FaultKind.NONE)
                return _sigv4_rejection()
            case InspectedRequest() as inspected:
                return self._prepare_and_execute_invoke(inspected, model_id, route)

    def _prepare_and_execute_invoke(
        self,
        request: InspectedRequest,
        model_id: str,
        route: InvokeRoute,
    ) -> Response:
        match self._prepare_invoke(request, model_id, route):
            case InvalidSyntheticRequest() as invalid:
                self._record(invalid.request, 400, FaultKind.VALIDATION)
                return _error_response(400, "ValidationException", "invalid synthetic request")
            case PreparedInvokeRequest() as prepared:
                return self._execute_invoke(prepared)

    def _prepare_invoke(
        self,
        request: InspectedRequest,
        model_id: str,
        route: InvokeRoute,
    ) -> InvokePreparation:
        try:
            fault = select_fault(request.envelope.request.headers.get("x-twin-fault"))
            fixture = self._twin.catalog.invoke(
                request.envelope.request.headers.get("x-twin-scenario"),
                route,
            )
            headers = _invoke_headers(request.envelope.request.headers, route)
            invoke_request = InvokeRequest(
                route=route,
                model_path=model_id,
                headers=headers,
                body=request.envelope.body,
            )
        except (FaultSelectionError, ScenarioSelectionError, ValidationError):
            return InvalidSyntheticRequest(request)
        return PreparedInvokeRequest(request, fault, fixture, invoke_request)

    def _execute_invoke(self, prepared: PreparedInvokeRequest) -> Response:
        direct_fault = http_fault(prepared.fault)
        if direct_fault is not None:
            self._record(prepared.request, direct_fault.status_code, prepared.fault)
            return _error_response(
                direct_fault.status_code,
                direct_fault.code,
                direct_fault.message,
            )
        response = self._twin.invoke(prepared.fixture, prepared.invoke_request)
        return self._render_invoke(prepared, response)

    def _render_invoke(self, prepared: PreparedInvokeRequest, response: InvokeResponse) -> Response:
        match response:
            case InvokeJsonResponse(body=payload):
                return self._render_invoke_json(prepared, payload)
            case InvokeStreamResponse(stream=wire):
                return self._render_invoke_stream(prepared, wire)
            case InvokeErrorResponse(status_code=status_code, body=payload):
                self._record(prepared.request, status_code, prepared.fault)
                return Response(
                    content=payload,
                    status_code=status_code,
                    media_type="application/json",
                )

    def _render_invoke_json(self, prepared: PreparedInvokeRequest, payload: bytes) -> Response:
        self._record(prepared.request, 200, prepared.fault)
        if prepared.fault is FaultKind.MALFORMED_SUCCESS:
            return Response(content=b'{"TWIN_OK"', media_type="application/json")
        return _json_response(payload)

    def _render_invoke_stream(self, prepared: PreparedInvokeRequest, wire: bytes) -> Response:
        self._record(prepared.request, 200, prepared.fault)
        if prepared.fault is FaultKind.MIDSTREAM_DISCONNECT:
            return StreamingResponse(
                _truncated_stream(wire),
                media_type="application/vnd.amazon.eventstream",
                headers={"x-amzn-bedrock-content-type": "application/json"},
            )
        if prepared.fault is FaultKind.MODELED_STREAM_EXCEPTION:
            wire = _invoke_stream_exception()
        else:
            wire = _botocore_invoke_stream(wire)
        return Response(
            content=wire,
            media_type="application/vnd.amazon.eventstream",
            headers={"x-amzn-bedrock-content-type": "application/json"},
        )

    async def _converse(self, request: Request, model_id: str, *, stream: bool) -> Response:
        envelope = RequestEnvelope(
            request=request,
            body=await request.body(),
            operation="ConverseStream" if stream else "Converse",
            model_id=model_id,
            requires_stream_accept=False,
        )
        match self._inspect(envelope):
            case SignatureRejected() as rejected:
                self._record(rejected, 403, FaultKind.NONE)
                return _sigv4_rejection()
            case InspectedRequest() as inspected:
                return self._prepare_and_execute_converse(inspected, stream)

    def _prepare_and_execute_converse(self, request: InspectedRequest, stream: bool) -> Response:
        match self._prepare_converse(request, stream):
            case InvalidSyntheticRequest() as invalid:
                self._record(invalid.request, 400, FaultKind.VALIDATION)
                return _error_response(400, "ValidationException", "invalid synthetic request")
            case PreparedConverseRequest() as prepared:
                return self._execute_converse(prepared)

    def _prepare_converse(self, request: InspectedRequest, stream: bool) -> ConversePreparation:
        try:
            fault = select_fault(request.envelope.request.headers.get("x-twin-fault"))
            fixture = self._twin.catalog.converse(
                request.envelope.request.headers.get("x-twin-scenario"),
                stream,
            )
        except (FaultSelectionError, ScenarioSelectionError):
            return InvalidSyntheticRequest(request)
        return PreparedConverseRequest(request, fault, fixture, stream)

    def _execute_converse(self, prepared: PreparedConverseRequest) -> Response:
        direct_fault = http_fault(prepared.fault)
        if direct_fault is not None:
            self._record(prepared.request, direct_fault.status_code, prepared.fault)
            return _error_response(
                direct_fault.status_code,
                direct_fault.code,
                direct_fault.message,
            )
        try:
            completion = self._twin.converse(prepared.fixture, prepared.request.envelope.body)
        except ValidationException:
            self._record(prepared.request, 400, prepared.fault)
            return _error_response(400, "ValidationException", "synthetic validation failure")
        return self._render_converse(prepared, completion)

    def _render_converse(
        self,
        prepared: PreparedConverseRequest,
        completion: ConverseCompletion,
    ) -> Response:
        if prepared.stream:
            return self._render_converse_stream(prepared, completion)
        return self._render_converse_json(prepared, completion)

    def _render_converse_json(
        self,
        prepared: PreparedConverseRequest,
        completion: ConverseCompletion,
    ) -> Response:
        self._record(prepared.request, 200, prepared.fault)
        if prepared.fault is FaultKind.MALFORMED_SUCCESS:
            return Response(content=b'{"TWIN_OK"', media_type="application/json")
        return Response(
            content=completion.model_dump_json(by_alias=True, exclude_none=True),
            media_type="application/json",
        )

    def _render_converse_stream(
        self,
        prepared: PreparedConverseRequest,
        completion: ConverseCompletion,
    ) -> Response:
        wire = _converse_wire(build_converse_stream(completion))
        self._record(prepared.request, 200, prepared.fault)
        if prepared.fault is FaultKind.MIDSTREAM_DISCONNECT:
            return StreamingResponse(_truncated_stream(wire), media_type="application/json")
        if prepared.fault is FaultKind.MODELED_STREAM_EXCEPTION:
            wire = _converse_stream_exception()
        return Response(content=wire, media_type="application/json")

    def _record(
        self,
        request: InspectedRequest | SignatureRejected,
        status_code: int,
        fault: FaultKind,
    ) -> None:
        self._twin.record(request.record(status_code, fault))


def create_app(config: TwinConfig | None = None) -> FastAPI:
    twin_config = config if config is not None else TwinConfig()
    twin = TwinState(twin_config, FixtureCatalog.load(twin_config.fixture_root))
    app = FastAPI(title="Bedrock Contract Twin", docs_url=None, redoc_url=None, openapi_url=None)
    TwinRoutes(twin).register(app)
    return app


def _default_invoke_scenario(route: InvokeRoute) -> str:
    match route:
        case InvokeRoute.INVOKE_MODEL:
            return "IM-01"
        case InvokeRoute.INVOKE_MODEL_WITH_RESPONSE_STREAM:
            return "IMS-01"


def _inspect(
    config: TwinConfig,
    headers: Mapping[str, str],
    body: bytes,
    *,
    requires_stream_accept: bool,
) -> SigV4Inspection | SigV4Rejection | None:
    if config.allow_unsigned:
        return None
    return inspect_sigv4(
        headers,
        body,
        region=config.region,
        requires_stream_accept=requires_stream_accept,
    )


def _profile_type(request: Request) -> str | None:
    profile_type = request.query_params.get("type")
    type_equals = request.query_params.get("typeEquals")
    if profile_type is not None and type_equals is not None and profile_type != type_equals:
        return None
    return profile_type if profile_type is not None else type_equals


def _optional_positive_integer(value: str | None) -> int | None:
    if value is None:
        return None
    if not value.isdecimal():
        raise ControlPlaneError(reason="invalid_max_results")
    return int(value)


def _invoke_headers(headers: Mapping[str, str], route: InvokeRoute) -> InvokeHeaders:
    content_type = headers.get("content-type")
    match route:
        case InvokeRoute.INVOKE_MODEL:
            accept = headers.get("accept")
        case InvokeRoute.INVOKE_MODEL_WITH_RESPONSE_STREAM:
            accept = headers.get("x-amzn-bedrock-accept")
    return InvokeHeaders.model_validate({"content-type": content_type, "accept": accept})


def _json_response(payload: bytes) -> Response:
    return Response(
        content=payload,
        media_type="application/json",
        headers={"x-amzn-bedrock-content-type": "application/json"},
    )


def _error_response(status_code: int, code: str, message: str) -> JSONResponse:
    return JSONResponse(status_code=status_code, content={"__type": code, "message": message})


def _sigv4_rejection() -> JSONResponse:
    return _error_response(403, "UnrecognizedClientException", "synthetic static SigV4 rejection")


def _invoke_stream_exception() -> bytes:
    return encode_message(
        EventMessage(
            headers=(
                Header(name=":message-type", kind=HeaderType.STRING, value="exception"),
                Header(
                    name=":exception-type",
                    kind=HeaderType.STRING,
                    value="internalServerException",
                ),
                Header(name=":content-type", kind=HeaderType.STRING, value="application/json"),
            ),
            payload=b'{"message":"synthetic stream failure"}',
        )
    )


def _botocore_invoke_stream(wire: bytes) -> bytes:
    return b"".join(
        encode_message(
            EventMessage(
                headers=message.headers,
                payload=json.dumps(
                    {"bytes": base64.b64encode(message.payload).decode("ascii")},
                    ensure_ascii=True,
                    separators=(",", ":"),
                ).encode(),
            )
        )
        for message in decode_messages(wire)
    )


def _converse_wire(events: tuple[ConverseStreamEvent, ...]) -> bytes:
    return b"".join(
        encode_message(
            EventMessage(
                headers=(
                    Header(name=":message-type", kind=HeaderType.STRING, value="event"),
                    Header(name=":event-type", kind=HeaderType.STRING, value=event.name),
                    Header(name=":content-type", kind=HeaderType.STRING, value="application/json"),
                ),
                payload=json.dumps(
                    event.payload,
                    ensure_ascii=True,
                    separators=(",", ":"),
                    sort_keys=True,
                ).encode(),
            )
        )
        for event in events
    )


def _converse_stream_exception() -> bytes:
    return _converse_wire(
        (
            ConverseStreamEvent(
                name="validationException",
                payload={"message": "synthetic validation failure"},
            ),
        )
    )


def _truncated_stream(wire: bytes) -> Iterator[bytes]:
    yield wire[: max(1, len(wire) // 2)]
