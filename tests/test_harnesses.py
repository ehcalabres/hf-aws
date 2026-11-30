import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from subprocess import CompletedProcess
from unittest.mock import Mock

import boto3
import pytest
from botocore.stub import Stubber

from hf_aws import cli, harnesses

REGION = "us-west-2"
ACCOUNT = "123456789012"
ENDPOINT = "example-endpoint"
MODEL = "org/chat-model"
PROVIDER = f"sagemaker-{REGION}-{ACCOUNT}"
BASE_URL = f"https://runtime.sagemaker.{REGION}.amazonaws.com/endpoints/{ENDPOINT}/openai/v1"


def stub_endpoint(stubber: Stubber, status: str):
    now = datetime(2026, 1, 1, tzinfo=timezone.utc)
    stubber.add_response(
        "describe_endpoint",
        {
            "EndpointName": ENDPOINT,
            "EndpointArn": f"arn:aws:sagemaker:{REGION}:{ACCOUNT}:endpoint/{ENDPOINT}",
            "EndpointStatus": status,
            "EndpointConfigName": ENDPOINT,
            "CreationTime": now,
            "LastModifiedTime": now,
        },
        {"EndpointName": ENDPOINT},
    )
    stubber.add_response(
        "describe_endpoint_config",
        {
            "EndpointConfigName": ENDPOINT,
            "EndpointConfigArn": f"arn:aws:sagemaker:{REGION}:{ACCOUNT}:endpoint-config/{ENDPOINT}",
            "ProductionVariants": [{"VariantName": "AllTraffic", "ModelName": ENDPOINT}],
            "CreationTime": now,
        },
        {"EndpointConfigName": ENDPOINT},
    )
    stubber.add_response(
        "describe_model",
        {
            "ModelName": ENDPOINT,
            "ModelArn": f"arn:aws:sagemaker:{REGION}:{ACCOUNT}:model/{ENDPOINT}",
            "ExecutionRoleArn": f"arn:aws:iam::{ACCOUNT}:role/sagemaker",
            "CreationTime": now,
            "PrimaryContainer": {
                "Environment": {
                    "SM_VLLM_MODEL": "org/source-model",
                    "SM_VLLM_SERVED_MODEL_NAME": f"{MODEL} second-name",
                    "SM_VLLM_MAX_MODEL_LEN": "16384",
                }
            },
        },
        {"ModelName": ENDPOINT},
    )


@pytest.fixture
def launcher(monkeypatch, tmp_path):
    monkeypatch.setenv("HF_AWS_DISABLE_TELEMETRY", "1")
    session = boto3.Session(aws_access_key_id="fake", aws_secret_access_key="fake", region_name=REGION)
    client = session.client("sagemaker")
    monkeypatch.setattr(
        cli.boto3,
        "Session",
        Mock(
            return_value=Mock(
                region_name=REGION,
                client=Mock(
                    side_effect={
                        "sagemaker": client,
                        "sagemaker-runtime": session.client("sagemaker-runtime"),
                    }.__getitem__
                ),
                get_credentials=session.get_credentials,
            )
        ),
    )
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    monkeypatch.setattr(harnesses.shutil, "which", lambda name: f"/example/bin/{name}")
    child = Mock(return_value=CompletedProcess([], 7))
    monkeypatch.setattr(harnesses.subprocess, "run", child)
    return Stubber(client), child


@pytest.mark.parametrize(
    ("harness", "arguments"),
    [("pi", ["--continue", "-p", "Explain this repo"]), ("opencode", ["run", "Explain this repo"])],
)
def test_launcher_configures_endpoint_and_forwards_args(launcher, harness, arguments, monkeypatch):
    stubber, child = launcher
    stub_endpoint(stubber, "InService")
    monkeypatch.setattr(
        sys, "argv", ["hf-aws", harness, ENDPOINT, "--region", REGION, "--profile", "work", "--", *arguments]
    )
    with stubber:
        assert cli.main() == 7
    stubber.assert_no_pending_responses()
    cli.boto3.Session.assert_called_once_with(profile_name="work", region_name=REGION)
    command = child.call_args.args[0]
    env = child.call_args.kwargs["env"]
    token = env[harnesses.TOKEN_ENV]
    assert token.startswith("sagemaker-api-key-")
    assert token not in command
    assert command[0] == f"/example/bin/{harness}"
    assert command[-len(arguments) :] == arguments

    if harness == "pi":
        assert command[1:3] == ["--model", f"{PROVIDER}/{MODEL}"]
        profile = Path(env["PI_CODING_AGENT_DIR"])
        assert profile.parts[-3:] == (ACCOUNT, REGION, ENDPOINT)
        raw = (profile / "models.json").read_text()
        provider = json.loads(raw)["providers"][PROVIDER]
        assert provider["baseUrl"] == BASE_URL
        assert provider["headers"]["Authorization"] == f"Bearer ${harnesses.TOKEN_ENV}"
        assert provider["models"][0]["id"] == MODEL
        assert provider["models"][0]["contextWindow"] == 16384
    else:
        assert command[1] == "--standalone"
        raw = env["OPENCODE_CONFIG_CONTENT"]
        config = json.loads(raw)
        assert config["model"] == f"{PROVIDER}/{ENDPOINT}"
        provider = config["providers"][PROVIDER]
        assert provider["settings"]["baseURL"] == BASE_URL
        assert provider["models"][ENDPOINT]["modelID"] == MODEL
        assert provider["models"][ENDPOINT]["limit"] == {"context": 16384, "output": 4096}
    assert token not in raw


def test_launcher_rejects_unready_endpoint(launcher, monkeypatch, capsys):
    stubber, child = launcher
    stub_endpoint(stubber, "Creating")
    monkeypatch.setattr(sys, "argv", ["hf-aws", "pi", ENDPOINT, "--json"])
    with stubber:
        assert cli.main() == 1
    assert "Creating" in json.loads(capsys.readouterr().err)["error"]
    child.assert_not_called()
