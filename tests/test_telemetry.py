import json
import sys
from threading import Event
from unittest.mock import Mock

import pytest
from botocore.exceptions import WaiterError
from huggingface_hub import constants
from huggingface_hub.utils import _headers, _telemetry

from hf_aws import _telemetry as telemetry
from hf_aws import cli, planning


def invoke(monkeypatch, *args):
    monkeypatch.setattr(sys, "argv", ["hf-aws", *args])
    return cli.main()


@pytest.fixture
def sender(monkeypatch):
    for flag in ("HF_AWS_DISABLE_TELEMETRY", "HF_HUB_DISABLE_TELEMETRY", "HF_HUB_OFFLINE", "DO_NOT_TRACK"):
        monkeypatch.delenv(flag, raising=False)
    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", False)
    monkeypatch.setattr(constants, "HF_HUB_DISABLE_TELEMETRY", False)
    monkeypatch.setattr(constants, "HF_HUB_USER_AGENT_ORIGIN", None)
    monkeypatch.setattr(constants, "ENDPOINT", "https://huggingface.co")
    mock = Mock()
    monkeypatch.setattr(telemetry, "send_telemetry", mock)
    return mock


@pytest.fixture
def model_info(monkeypatch):
    info = Mock(id="example/public-model", pipeline_tag="text-generation", private=False, gated=False)
    monkeypatch.setattr(planning, "HfApi", Mock(return_value=Mock(model_info=Mock(return_value=info))))
    monkeypatch.setattr(planning, "load_recipes", Mock(return_value={}))
    monkeypatch.setattr(planning, "default_image", Mock(return_value=("vllm", "example/image:1")))
    monkeypatch.setattr(cli, "hub_token", lambda explicit: explicit)
    return info


@pytest.mark.parametrize(
    ("flags", "private", "gated", "expected"),
    [
        ((), False, False, {"deployment_outcome": "ready", "model_id": "example/public-model"}),
        (("--no-wait",), False, False, {"deployment_outcome": "submitted", "model_id": "example/public-model"}),
        ((), True, False, {"deployment_outcome": "ready"}),
        ((), False, "auto", {"deployment_outcome": "ready"}),
        ((), None, None, {"deployment_outcome": "ready"}),
    ],
)
def test_deployment_result_reports_only_confirmed_public_model_ids(
    monkeypatch, sender, model_info, flags, private, gated, expected
):
    model_info.private, model_info.gated = private, gated
    aws = Mock(return_value={"name": "secret-endpoint", "status": "InService"})
    monkeypatch.setattr(cli, "apply_plan", aws)
    assert (
        invoke(
            monkeypatch,
            "deploy",
            "example/input-model",
            "--json",
            "--region",
            "us-east-1",
            "-i",
            "ml.g6.2xlarge",
            "--name",
            "secret-endpoint",
            "--token",
            "secret-token",
            "--env",
            "API_KEY=secret-key",
            *flags,
        )
        == 0
    )
    assert "public_model_id" not in aws.call_args.args[0]
    sender.assert_called_once()
    assert sender.call_args.args == ("hf-aws/cli/deploy/succeeded",)
    assert sender.call_args.kwargs["user_agent"] == {
        "model_task": "text-generation",
        "model_server": "vllm",
        **expected,
    }


@pytest.mark.parametrize("stage", ["planning", "apply", "readiness"])
def test_deployment_failure_stage_excludes_error_details(monkeypatch, sender, model_info, stage, capsys):
    def fail(*args, **kwargs):
        error = ValueError("sensitive AWS error details")
        if stage == "readiness":
            raise error from WaiterError(name="endpoint_in_service", reason="sensitive reason", last_response={})
        raise error

    monkeypatch.setattr(cli, "resolve_deployment" if stage == "planning" else "apply_plan", fail)
    assert (
        invoke(monkeypatch, "deploy", "example/model", "-i", "ml.g6.2xlarge", "--region", "us-east-1", "--json") == 1
    )
    assert json.loads(capsys.readouterr().err)["error"] == "sensitive AWS error details"
    sender.assert_called_once()
    assert sender.call_args.args == ("hf-aws/cli/deploy/failed",)
    expected = {"failure_stage": stage}
    if stage != "planning":
        expected.update(model_task="text-generation", model_server="vllm", model_id="example/public-model")
    assert sender.call_args.kwargs["user_agent"] == expected


def test_deploy_preview_counts_only_as_preview(monkeypatch, sender, model_info, capsys):
    monkeypatch.setattr(cli, "apply_plan", Mock(side_effect=AssertionError("Preview must skip deployment")))
    assert (
        invoke(monkeypatch, "deploy", "example/model", "-i", "ml.g6.2xlarge", "--region", "us-east-1", "--dry-run")
        == 0
    )
    assert "public_model_id" not in json.loads(capsys.readouterr().out)
    sender.assert_called_once()
    assert sender.call_args.args == ("hf-aws/cli/deploy/dry-run/succeeded",)
    assert sender.call_args.kwargs["user_agent"] is None


def test_deployment_uses_only_known_task_labels(monkeypatch, sender, model_info):
    monkeypatch.setattr(cli, "apply_plan", Mock(return_value={}))
    assert (
        invoke(
            monkeypatch,
            "deploy",
            "example/model",
            "-i",
            "ml.g6.2xlarge",
            "--region",
            "us-east-1",
            "--json",
            "--env",
            "HF_TASK=private-task",
            "--token",
            "sample-token",
        )
        == 0
    )
    planning.HfApi.assert_not_called()
    assert sender.call_args.kwargs["user_agent"] == {
        "model_task": "other",
        "model_server": "vllm",
        "deployment_outcome": "ready",
    }


@pytest.mark.parametrize(
    "flag", ["HF_AWS_DISABLE_TELEMETRY", "HF_HUB_DISABLE_TELEMETRY", "DO_NOT_TRACK", "HF_HUB_OFFLINE"]
)
def test_telemetry_opt_out(monkeypatch, sender, flag):
    monkeypatch.setenv(flag, "1")
    assert invoke(monkeypatch, "instances", "ml.g6.2xlarge", "--json") == 0
    sender.assert_not_called()


@pytest.mark.parametrize(
    ("setting", "value"), [("ENDPOINT", "https://mirror.example"), ("HF_HUB_USER_AGENT_ORIGIN", "custom-origin")]
)
def test_telemetry_uses_only_standard_hub_transport(monkeypatch, sender, setting, value):
    monkeypatch.setattr(constants, setting, value)
    assert invoke(monkeypatch, "instances", "ml.g6.2xlarge", "--json") == 0
    sender.assert_not_called()


def test_telemetry_error_preserves_output_and_exit_code(monkeypatch, sender, capsys):
    sender.side_effect = RuntimeError("telemetry unavailable")
    assert invoke(monkeypatch, "instances", "ml.g6.2xlarge", "--json") == 0
    result = capsys.readouterr()
    assert json.loads(result.out)["matches"][0]["instance_type"] == "ml.g6.2xlarge"
    assert result.err == ""


def test_endpoint_command_uses_only_the_subcommand_name(monkeypatch, sender):
    invoke_endpoint = Mock(return_value={})
    monkeypatch.setattr(cli, "Deployments", Mock(return_value=Mock(invoke=invoke_endpoint)))
    assert (
        invoke(monkeypatch, "deployments", "invoke", "secret-name", "--payload", '{"prompt": "secret text"}', "--json")
        == 0
    )
    sender.assert_called_once()
    assert sender.call_args.args == ("hf-aws/cli/deployments/invoke/succeeded",)
    assert sender.call_args.kwargs["user_agent"] is None


@pytest.mark.parametrize(
    ("harness", "exit_code", "outcome"),
    [("pi", 0, "succeeded"), ("opencode", 7, "process-failed"), ("pi", 130, "interrupted")],
)
def test_harness_telemetry_preserves_process_exit_code(monkeypatch, sender, harness, exit_code, outcome):
    launch = Mock(return_value=exit_code)
    monkeypatch.setattr(cli, "launch", launch)
    assert (
        invoke(monkeypatch, harness, "private-endpoint", "--model", "private/model", "--", "private prompt")
        == exit_code
    )
    assert launch.call_args.args[3] == ["private prompt"]
    sender.assert_called_once()
    assert sender.call_args.args == (f"hf-aws/cli/{harness}/{outcome}",)
    assert sender.call_args.kwargs["user_agent"] is None


def test_harness_launcher_error_is_distinct_from_process_failure(monkeypatch, sender, capsys):
    monkeypatch.setattr(cli, "launch", Mock(side_effect=cli.AwsError("Cannot access private-endpoint")))
    assert invoke(monkeypatch, "opencode", "private-endpoint", "--json") == 1
    assert json.loads(capsys.readouterr().err)["error"] == "Cannot access private-endpoint"
    sender.assert_called_once()
    assert sender.call_args.args == ("hf-aws/cli/opencode/failed",)
    assert sender.call_args.kwargs["user_agent"] is None


def test_skill_install_telemetry_omits_local_path(monkeypatch, sender, tmp_path, capsys):
    monkeypatch.chdir(tmp_path)
    assert invoke(monkeypatch, "skills", "install", "--json") == 0
    target = tmp_path / ".agents" / "skills" / "hf-aws" / "SKILL.md"
    assert json.loads(capsys.readouterr().out) == {"path": str(target)}
    assert target.is_file()
    sender.assert_called_once()
    assert sender.call_args.args == ("hf-aws/cli/skills/install/succeeded",)
    assert sender.call_args.kwargs["user_agent"] is None


def test_sdk_worker_sends_unauthenticated_telemetry_before_exit(monkeypatch, sender):
    monkeypatch.setattr(telemetry, "send_telemetry", _telemetry.send_telemetry)
    monkeypatch.setattr(_headers, "detect_agent", lambda: None, raising=False)
    monkeypatch.setenv("HF_TOKEN", "secret-token")
    finished = Event()

    def complete_request(*args, **kwargs):
        finished.set()
        return Mock(status_code=200)

    head = Mock(side_effect=complete_request)
    monkeypatch.setattr(_telemetry, "get_session", Mock(return_value=Mock(head=head)))
    assert invoke(monkeypatch, "instances", "ml.g6.2xlarge", "--json") == 0
    assert finished.is_set()
    head.assert_called_once()
    assert head.call_args.args == ("https://huggingface.co/api/telemetry/hf-aws/cli/instances/succeeded",)
    assert set(head.call_args.kwargs["headers"]) == {"user-agent"}
    assert "hf-aws/" in head.call_args.kwargs["headers"]["user-agent"]


def test_cli_returns_while_telemetry_transport_is_slow(monkeypatch, sender):
    monkeypatch.setattr(telemetry, "send_telemetry", _telemetry.send_telemetry)
    monkeypatch.setattr(_headers, "detect_agent", lambda: None, raising=False)
    release_request = Event()
    finished = Event()

    def slow_request(*args, **kwargs):
        release_request.wait(timeout=2)
        finished.set()
        return Mock(status_code=200)

    monkeypatch.setattr(_telemetry, "get_session", Mock(return_value=Mock(head=slow_request)))
    try:
        assert invoke(monkeypatch, "instances", "ml.g6.2xlarge", "--json") == 0
        assert not finished.is_set()
    finally:
        release_request.set()
        _telemetry._TELEMETRY_QUEUE.join()
