"""Launch coding agents against SageMaker's OpenAI-compatible API."""

import json
import os
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import quote

import boto3

from hf_aws.deployments import Deployments
from hf_aws.errors import AwsError

HARNESSES = {"pi": "https://docs.pi.dev/latest/quickstart", "opencode": "https://opencode.ai/download"}
TOKEN_ENV = "HF_AWS_SAGEMAKER_TOKEN"


def pi_profile(account: str, region: str, endpoint: str, config: dict) -> Path:
    data_home = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share")
    profile = data_home / "hf-aws" / "pi" / account / region / endpoint
    profile.mkdir(mode=0o700, parents=True, exist_ok=True)
    with TemporaryDirectory(dir=profile) as directory:
        pending = Path(directory) / "models.json"
        pending.write_text(json.dumps(config), encoding="utf-8")
        pending.replace(profile / "models.json")
    return profile


def launch(
    session: boto3.Session,
    harness: str,
    name: str,
    arguments: list[str],
    *,
    model: str | None,
    context_window: int | None,
    max_tokens: int | None,
) -> int:
    executable = shutil.which(harness)
    if not executable:
        raise AwsError(f"'{harness}' is missing from PATH. Install it from {HARNESSES[harness]}.")

    endpoint = Deployments(session).describe(name)
    if endpoint["status"] != "InService":
        raise AwsError(f"Endpoint '{name}' is {endpoint['status']}. Wait for it to reach InService.")
    variants = endpoint["variants"]
    if len(variants) != 1 or len(variants[0].get("containers", [])) != 1:
        raise AwsError("Coding harnesses require a SageMaker endpoint with one production variant and one container.")

    container = variants[0]["containers"][0]
    model = model or container.get("served_model_name") or container.get("model_id")
    if not model:
        raise AwsError(f"Endpoint '{name}' does not expose a model ID. Pass the served ID with --model.")

    configured_context = container.get("max_model_len", "")
    if context_window is None:
        context_window = int(configured_context) if configured_context.isdecimal() else 8192
    if context_window < 2:
        raise AwsError("The context window must be at least two tokens. Set it with --context-window.")
    max_tokens = max_tokens or min(4096, max(1, context_window // 4))
    if max_tokens >= context_window:
        raise AwsError("--max-tokens must be smaller than the context window.")

    region = session.region_name
    account = endpoint["arn"].split(":")[4]
    runtime = session.client("sagemaker-runtime").meta.endpoint_url.rstrip("/")
    base_url = f"{runtime}/endpoints/{quote(name, safe='')}/openai/v1"
    provider = f"sagemaker-{region}-{account}"
    label = "Hugging Face on Amazon SageMaker"

    from sagemaker.core.token_generator import SageMakerTokenGenerator

    credentials = session.get_credentials()
    if credentials is None:
        raise AwsError("No AWS credentials found for the selected profile.")
    env = os.environ.copy()
    env[TOKEN_ENV] = SageMakerTokenGenerator().get_token(credentials, region)
    env["PWD"] = os.getcwd()

    if harness == "pi":
        config = {
            "providers": {
                provider: {
                    "name": label,
                    "baseUrl": base_url,
                    "api": "openai-completions",
                    "apiKey": f"${TOKEN_ENV}",
                    "headers": {"Authorization": f"Bearer ${TOKEN_ENV}"},
                    "compat": {
                        "maxTokensField": "max_tokens",
                        "supportsDeveloperRole": False,
                        "supportsReasoningEffort": False,
                    },
                    "models": [
                        {
                            "id": model,
                            "name": name,
                            "input": ["text"],
                            "contextWindow": context_window,
                            "maxTokens": max_tokens,
                        }
                    ],
                }
            }
        }
        env["PI_CODING_AGENT_DIR"] = str(pi_profile(account, region, name, config))
        command = [executable, "--model", f"{provider}/{model}", *arguments]
    else:
        model_ref = f"{provider}/{name}"
        config = {
            "model": model_ref,
            "agents": {"title": {"model": model_ref}},
            "providers": {
                provider: {
                    "name": label,
                    "env": [TOKEN_ENV],
                    "package": "@opencode/ai/providers/openai-compatible",
                    "settings": {"baseURL": base_url},
                    "models": {
                        name: {
                            "modelID": model,
                            "name": name,
                            "capabilities": {"tools": True, "input": ["text"], "output": ["text"]},
                            "limit": {"context": context_window, "output": max_tokens},
                        }
                    },
                }
            },
        }
        env["OPENCODE_CONFIG_CONTENT"] = json.dumps(config)
        command = [executable, "--standalone", *arguments]

    status = subprocess.run(command, env=env, check=False).returncode
    return status if status >= 0 else 128 - status
