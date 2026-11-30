"""Best-effort, unauthenticated usage events for the CLI."""

import os
import re
from argparse import Namespace
from contextlib import suppress
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version
from typing import TYPE_CHECKING

from botocore.exceptions import WaiterError
from huggingface_hub import constants
from huggingface_hub.utils import send_telemetry

if TYPE_CHECKING:
    from hf_aws.planning import DeploymentPlan

_FLUSH_TIMEOUT = 0.3
_OPT_OUT_FLAGS = ("HF_AWS_DISABLE_TELEMETRY", "HF_HUB_DISABLE_TELEMETRY", "HF_HUB_OFFLINE", "DO_NOT_TRACK")
_TRUTHY = {"1", "on", "yes", "true"}
_MODEL_ID = re.compile(r"[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)?")
_MODEL_TASKS = {
    "text-generation",
    "image-text-to-text",
    "audio-text-to-text",
    "any-to-any",
    "feature-extraction",
    "sentence-similarity",
    "text-ranking",
    "text-classification",
    "image-classification",
    "automatic-speech-recognition",
}
_MODEL_SERVERS = {"vllm", "tei", "transformers", "custom"}


def command_topic(args: Namespace) -> str:
    if args.command == "deploy":
        for mode in ("list_recipes", "inspect", "dry_run", "print_code"):
            if getattr(args, mode):
                return f"deploy/{mode.replace('_', '-')}"
    if args.command in {"deployments", "recipes", "skills"}:
        return f"{args.command}/{args.action}"
    return args.command


@dataclass
class CommandTelemetry:
    command: str
    plan: "DeploymentPlan | None" = None
    deployment_outcome: str | None = None

    def finish(self, outcome: str, error: Exception | None = None) -> None:
        with suppress(Exception, KeyboardInterrupt):
            if (
                constants.HF_HUB_DISABLE_TELEMETRY
                or constants.HF_HUB_OFFLINE
                or any(os.getenv(flag, "").strip().lower() in _TRUTHY for flag in _OPT_OUT_FLAGS)
                or constants.ENDPOINT != "https://huggingface.co"
                or constants.HF_HUB_USER_AGENT_ORIGIN is not None
            ):
                return

            fields = {}
            if self.plan is not None:
                fields["model_task"] = self.plan.task if self.plan.task in _MODEL_TASKS else "other"
                fields["model_server"] = (
                    self.plan.model_server if self.plan.model_server in _MODEL_SERVERS else "other"
                )
                if (model_id := self.plan.public_model_id) and _MODEL_ID.fullmatch(model_id):
                    fields["model_id"] = model_id
            if self.deployment_outcome is not None:
                fields["deployment_outcome"] = self.deployment_outcome
            elif self.command == "deploy" and outcome == "failed":
                if self.plan is None:
                    fields["failure_stage"] = "planning"
                elif isinstance(error, WaiterError) or isinstance(getattr(error, "__cause__", None), WaiterError):
                    fields["failure_stage"] = "readiness"
                else:
                    fields["failure_stage"] = "apply"

            library_version = None
            with suppress(PackageNotFoundError):
                library_version = version("hf-aws")
            send_telemetry(
                f"hf-aws/cli/{self.command}/{outcome}",
                library_name="hf-aws",
                library_version=library_version,
                user_agent=fields or None,
            )

            # The SDK sends from a daemon thread and has no public flush API.
            # Give short-lived commands a bounded chance to deliver their event.
            from huggingface_hub.utils._telemetry import _TELEMETRY_QUEUE

            with _TELEMETRY_QUEUE.all_tasks_done:
                _TELEMETRY_QUEUE.all_tasks_done.wait_for(lambda: not _TELEMETRY_QUEUE.unfinished_tasks, _FLUSH_TIMEOUT)
