from typing import Literal, overload

from botocore.config import Config
from mypy_boto3_bedrock.client import BedrockClient
from mypy_boto3_bedrock_runtime.client import BedrockRuntimeClient

class Session:
    def __init__(
        self,
        *,
        aws_access_key_id: str,
        aws_secret_access_key: str,
        aws_session_token: str,
        region_name: str,
    ) -> None: ...
    @overload
    def client(
        self,
        service_name: Literal["bedrock"],
        *,
        endpoint_url: str,
        region_name: str,
        config: Config,
    ) -> BedrockClient: ...
    @overload
    def client(
        self,
        service_name: Literal["bedrock-runtime"],
        *,
        endpoint_url: str,
        region_name: str,
        config: Config,
    ) -> BedrockRuntimeClient: ...
