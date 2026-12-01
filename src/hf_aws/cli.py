"""Command-line entry point for hf aws and hf-aws."""

import argparse
import json
import os
import re
import shlex
import sys
from datetime import date
from pathlib import Path
from urllib.parse import urlsplit

import boto3
from botocore.exceptions import BotoCoreError, ClientError
from huggingface_hub import HfApi
from huggingface_hub.errors import HfHubHTTPError
from huggingface_hub.utils import validate_repo_id
from rich.text import Text
from rich_argparse import RichHelpFormatter

from hf_aws import display
from hf_aws._serve import apply_plan, deployment_image
from hf_aws._telemetry import CommandTelemetry, command_topic
from hf_aws.deploy_code import deployment_code
from hf_aws.deployments import Deployments, quotas
from hf_aws.environment import load_environment
from hf_aws.errors import AwsError, redact
from hf_aws.harnesses import HARNESSES, launch
from hf_aws.hf_mem import EstimateOptions
from hf_aws.planning import DeploymentPlan, deployment_plan, estimate, hub_token, load_catalog, projection
from hf_aws.recipes import (
    BENCHMARK_METRICS,
    DEFAULT_BENCHMARK_SUITE,
    DEFAULT_RECIPE_SOURCE,
    RecipeOption,
    benchmark_for_suite,
    catalog_number,
    load_recipes,
    read_recipe_catalog,
    select_recipe,
)
from hf_aws.skills import install_skill

ANSI = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")


def json_default(value: object) -> str:
    if isinstance(value, date):
        return value.isoformat()
    raise TypeError(f"Cannot serialize {type(value).__name__}")


def emit(args: argparse.Namespace, data: object) -> None:
    if isinstance(data, str) and args.output != "json":
        print(data)
    else:
        print(json.dumps(data, indent=2, ensure_ascii=False, default=json_default))


def emit_endpoint(args: argparse.Namespace, title: str, data: dict) -> None:
    if args.output == "json":
        emit(args, data)
    else:
        display.endpoint(title, data)


def emit_listing(
    args: argparse.Namespace,
    title: str,
    headers: dict[str, str],
    rows: list[dict],
    *,
    empty: str,
    numeric: tuple[str, ...] = (),
) -> None:
    if args.output == "json":
        emit(args, rows)
    else:
        display.listing(title, headers, rows, empty=empty, numeric=numeric)


def positive(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def log_tail(value: str) -> int:
    number = positive(value)
    if number > 10000:
        raise argparse.ArgumentTypeError("expected between 1 and 10000 lines")
    return number


class ArgumentParser(argparse.ArgumentParser):
    forward_harness_args = False

    def __init__(self, *args, **kwargs):
        kwargs.setdefault("formatter_class", RichHelpFormatter)
        super().__init__(*args, **kwargs)

    def parse_known_args(self, args=None, namespace=None):
        if self.forward_harness_args and args is not None and "--" in args:
            separator = args.index("--")
            parsed, remaining = super().parse_known_args(args[:separator], namespace)
            parsed.harness_args = args[separator + 1 :]
            return parsed, remaining
        return super().parse_known_args(args, namespace)

    def error(self, message: str) -> None:
        print_error(message, output_format(sys.argv[1:]), code=2)
        raise SystemExit(2)


def shared_options(parser: argparse.ArgumentParser) -> None:
    # Suppress defaults so options can be passed at any command level.
    parser.add_argument(
        "-o",
        "--output",
        choices=("table", "json"),
        default=argparse.SUPPRESS,
        help="Output format (default: table)",
    )
    parser.add_argument(
        "-j",
        "--json",
        action="store_const",
        const="json",
        dest="output",
        default=argparse.SUPPRESS,
        help="Output machine-readable JSON",
    )
    parser.add_argument("-r", "--region", default=argparse.SUPPRESS, help="AWS region")
    parser.add_argument("--profile", default=argparse.SUPPRESS, help="AWS shared config profile")


def recipe_source_option(command) -> None:
    command.add_argument(
        "--recipe-source", help="Hub dataset URI containing recipes.jsonl (or set HF_AWS_RECIPE_SOURCE)"
    )


def sagemaker_deploy_options(deploy: argparse.ArgumentParser) -> None:
    deploy.usage = "%(prog)s [OPTIONS] [MODEL_ID]"
    deploy.add_argument("model_id", nargs="?", metavar="MODEL_ID", help="Hub model ID")
    deploy.add_argument("--instance-type", "-i", help="SageMaker SKU (recipe default or cheapest catalog fit)")
    deploy.add_argument("--tensor-parallel-size", type=positive, metavar="GPUS", help="vLLM GPUs used per replica")
    auth = deploy.add_argument_group("Authentication")
    role = auth.add_mutually_exclusive_group()
    role.add_argument("--role", help="IAM execution role ARN or name")
    role.add_argument("--role-name", help="IAM execution role name")
    auth.add_argument("--token", help="Hugging Face token for private or gated repositories")
    runtime = deploy.add_argument_group("Serving runtime")
    runtime.add_argument("--recipe", metavar="NAME", help="Select an optimized recipe by name")
    recipe_source_option(runtime)
    runtime.add_argument(
        "--env", action="append", metavar="KEY=VALUE", help="Set a runtime variable. Repeat as needed."
    )
    runtime.add_argument(
        "--env-file", action="append", type=Path, metavar="PATH", help="Load runtime variables from a file."
    )
    deploy.add_argument("--name", "-n", help="Endpoint name (generated by default)")
    deploy.add_argument("--instances", "--instance-count", "-c", type=positive, default=1, help="Endpoint replicas")
    execution = deploy.add_argument_group("Execution")
    execution.add_argument("--no-wait", action="store_true", help="Return after submission")
    preview = execution.add_mutually_exclusive_group()
    preview.add_argument(
        "--list-recipes",
        action="store_true",
        help="List recipes for MODEL_ID or browse all models. Use --instance-type to filter by SageMaker SKU.",
    )
    preview.add_argument("--inspect", action="store_true", help="Preview the role, instance, images, and environment")
    preview.add_argument("--dry-run", action="store_true", help="Print the resolved plan as JSON")
    preview.add_argument("--print-code", action="store_true", help="Export standalone Python deployment code")
    recipe_comparison_options(execution)


def recipe_comparison_options(command) -> None:
    command.add_argument(
        "--order-by",
        choices=("name", "context", "hourly-cost", *BENCHMARK_METRICS),
        help=(
            "Sort model recipes by name or best metric first. Cost is USD per million output tokens. "
            "Default: catalog order. Missing values go last."
        ),
    )
    command.add_argument(
        "--benchmark-suite",
        metavar="SUITE",
        help=(
            "Benchmark workload. The default catalog includes concurrency, single-request, sharegpt, prefix, "
            f"long-prefill, and long-decode. Uses {DEFAULT_BENCHMARK_SUITE} by default. "
            "Custom catalogs can provide other suites."
        ),
    )


def parser() -> argparse.ArgumentParser:
    root = ArgumentParser(
        prog="hf aws",
        usage="%(prog)s [OPTIONS] COMMAND [ARGS]...",
        description="Plan and deploy Hub models on Amazon SageMaker AI.",
    )
    shared_options(root)
    commands = root.add_subparsers(prog=root.prog, dest="command", required=True, title="Commands", metavar="")

    def command(name: str, description: str) -> ArgumentParser:
        child = commands.add_parser(name, help=description, description=description)
        shared_options(child)
        return child

    models = command("models", "Search the Hugging Face Hub or inspect a model.")
    models.add_argument("model_id", nargs="?", metavar="MODEL_ID", help="Hub model ID, or list to browse the Hub")
    models.add_argument("--search", help="Search Hub model names")
    models.add_argument("--task", help="Hub pipeline tag filter for model search")
    models.add_argument("--limit", type=positive, default=20)

    instances = command("instances", "List or inspect GPU instances in the bundled SageMaker catalog.")
    instances.add_argument(
        "instance_type", nargs="?", metavar="INSTANCE_TYPE", help="Inspect a SageMaker SKU such as ml.g6.2xlarge"
    )
    add_cost_options(instances)

    estimation = command("estimate", "Rank SageMaker GPU instances by memory fit and projected cost.")
    estimation.usage = "%(prog)s [OPTIONS] MODEL"
    estimation.add_argument("model_id", metavar="MODEL", help="Hub model ID, URL, or local model path")
    comparison = estimation.add_argument_group("Comparison")
    comparison.add_argument("--instance-type", "-i", help="Estimate one bundled instance type")
    comparison.add_argument("--tensor-parallel-size", type=positive, metavar="GPUS", help="GPUs used per replica")
    comparison.add_argument(
        "--safety-margin", type=float, metavar="FRACTION", help="Fraction of GPU memory to reserve"
    )
    comparison.add_argument("--limit", type=positive, metavar="ROWS", help="Maximum number of matching rows to show")
    workload = estimation.add_argument_group("Workload")
    workload.add_argument("--max-model-len", type=positive, metavar="TOKENS", help="Context length in tokens")
    workload.add_argument("--batch-size", type=positive, metavar="SEQUENCES", default=1, help="Concurrent sequences")
    workload.add_argument(
        "--kv-cache-dtype", default="auto", metavar="DTYPE", help="KV cache dtype, such as auto or fp8"
    )
    workload.add_argument("--max-num-batched-tokens", type=positive, metavar="TOKENS", help="Engine tokens per batch")
    weights = estimation.add_argument_group("Model selection")
    weights.add_argument("--revision", help="Hub branch, tag, or commit")
    weights.add_argument("--file", help="Specific model weights file")
    weights.add_argument("--format", choices=("safetensors", "gguf", "onnx"), help="Model weights format")
    weights.add_argument("--token", help="Hugging Face token for private or gated repositories")
    add_cost_options(estimation)

    sagemaker_deploy_options(command("deploy", "Deploy on SageMaker (alias for sagemaker deploy)."))

    sagemaker = command("sagemaker", "Work with Amazon SageMaker AI.")
    sagemaker.usage = "%(prog)s [OPTIONS] COMMAND [ARGS]..."
    sagemaker_commands = sagemaker.add_subparsers(
        prog=sagemaker.prog, required=True, title="Commands", metavar="COMMAND"
    )
    description = "Deploy a Hub model on SageMaker, list its recipes, or preview the deployment."
    deploy = sagemaker_commands.add_parser("deploy", help=description, description=description)
    shared_options(deploy)
    sagemaker_deploy_options(deploy)
    deploy.set_defaults(command="deploy")

    recipes = command("recipes", "Browse models with optimized SageMaker recipes.")
    recipes.usage = "%(prog)s [OPTIONS] COMMAND [ARGS]..."
    recipe_actions = recipes.add_subparsers(
        prog=recipes.prog, dest="action", required=True, title="Commands", metavar=""
    )
    recipe_list = recipe_actions.add_parser("list", help="Browse the catalog or compare recipes for one model.")
    shared_options(recipe_list)
    recipe_source_option(recipe_list)
    recipe_list.add_argument("--model-id", metavar="MODEL_ID", help="List recipes for this exact Hub model ID")
    recipe_list.add_argument("--token", help="Hugging Face token for the recipe source")
    recipe_comparison_options(recipe_list)

    quota = command("quota", "Show applied AWS quotas for real-time SageMaker endpoint instances.")
    quota.add_argument("--instance-type", "-i", help="Show quota for one SageMaker instance type")

    endpoints = command("deployments", "Manage real-time SageMaker endpoints.")
    endpoints.usage = "%(prog)s [OPTIONS] COMMAND [ARGS]..."
    actions = endpoints.add_subparsers(prog=endpoints.prog, dest="action", required=True, title="Commands", metavar="")
    for action, description in {
        "list": "List SageMaker endpoints in the selected region.",
        "status": "Check endpoint status and see any failure reason.",
        "describe": "Inspect the endpoint, production variants, and models.",
        "wait": "Wait until an endpoint is ready or has been deleted.",
        "logs": "Read recent CloudWatch endpoint logs.",
        "invoke": "Send an inference request to an endpoint.",
        "scale": "Set the desired instance count for a production variant.",
        "delete": "Delete a SageMaker endpoint.",
    }.items():
        child = actions.add_parser(action, help=description, description=description)
        shared_options(child)
        if action != "list":
            child.add_argument("name", metavar="ENDPOINT", help="SageMaker endpoint name")
    actions.choices["list"].add_argument("--status", help="AWS endpoint status, such as InService")
    actions.choices["wait"].add_argument(
        "--deleted", action="store_true", help="Wait for deletion instead of readiness"
    )
    actions.choices["logs"].add_argument(
        "--tail", type=log_tail, metavar="LINES", default=100, help="Recent lines to show (1–10000, default: 100)"
    )
    actions.choices["logs"].add_argument("--raw", action="store_true", help="Preserve ANSI escapes")
    scale = actions.choices["scale"]
    scale.add_argument("--instances", type=positive, required=True)
    scale.add_argument("--variant", help="Production variant when the endpoint has more than one")
    delete = actions.choices["delete"]
    delete.add_argument("--yes", "--force", action="store_true", help="Skip confirmation")
    delete.add_argument("--wait", action="store_true", help="Wait until the endpoint is deleted")
    invoke = actions.choices["invoke"]
    request = invoke.add_mutually_exclusive_group(required=True)
    request.add_argument("--input", help="Text input")
    request.add_argument("--payload", help="JSON body, @FILE, or - to read stdin")
    invoke.add_argument("--api", choices=("auto", "vllm", "huggingface"), default="auto")
    invoke.add_argument("--model", help="Served model name for vLLM")
    invoke.add_argument("--max-tokens", type=positive, default=100)
    invoke.add_argument("--variant", help="Target one production variant")

    skills = command("skills", "Manage the bundled hf-aws agent skill.")
    skill_actions = skills.add_subparsers(dest="action", required=True, metavar="COMMAND")
    install = skill_actions.add_parser("install", help="Install the skill for agents in the current project.")
    shared_options(install)
    install.add_argument(
        "--global", dest="user_scope", action="store_true", help="Install to ~/.agents/skills instead"
    )
    install.add_argument("--force", action="store_true", help="Replace an existing modified copy")

    for harness in HARNESSES:
        child = command(harness, f"Launch {harness} with a SageMaker endpoint.")
        child.forward_harness_args = True
        child.usage = "%(prog)s [OPTIONS] ENDPOINT [-- HARNESS_ARGS...]"
        child.set_defaults(harness_args=[])
        child.add_argument("name", metavar="ENDPOINT", help="InService SageMaker endpoint name")
        child.add_argument("--model", help="Override the model ID sent to SageMaker")
        child.add_argument(
            "--context-window", type=positive, metavar="TOKENS", help="Override the model context limit"
        )
        child.add_argument("--max-tokens", type=positive, metavar="TOKENS", help="Override the output token limit")
    return root


def add_cost_options(command: argparse.ArgumentParser) -> None:
    cost = command.add_argument_group("Cost projection")
    cost.add_argument(
        "--instances",
        "--instance-count",
        type=positive,
        default=1,
        metavar="COUNT",
        help="Number of endpoint replicas",
    )
    cost.add_argument("--hours", type=float, default=1, metavar="HOURS", help="Continuous running time in hours")


def run_models(args: argparse.Namespace) -> None:
    api = HfApi()
    if args.model_id and args.model_id != "list":
        if args.search or args.task:
            raise AwsError("--search and --task apply to model listing")
        models = [api.model_info(args.model_id)]
    else:
        models = api.list_models(search=args.search, pipeline_tag=args.task, limit=args.limit)
    rows = [
        {"model_id": model.id, "task": model.pipeline_tag, "library": model.library_name, "gated": model.gated}
        for model in models
    ]
    emit_listing(
        args,
        "Hugging Face Hub Models",
        {"model_id": "Model", "task": "Task", "library": "Library", "gated": "Gated"},
        rows,
        empty="No Hub models matched the search.",
    )


def catalog_output(args: argparse.Namespace) -> None:
    if args.command == "instances":
        catalog = load_catalog()
        rows = [
            {
                "instance_type": item["instanceType"],
                "accelerator": item["acceleratorType"],
                "gpus": item["numGpu"],
                "gib_per_gpu": item["gpuMemGbPerGpu"],
                "startup_timeout_seconds": item.get("startupTimeoutSeconds"),
                **projection(item, args.instances, args.hours),
            }
            for item in catalog.instances
            if args.instance_type is None or args.instance_type == item["instanceType"]
        ]
        if args.instance_type and not rows:
            raise AwsError(f"{args.instance_type} is absent from the bundled SageMaker catalog")
        result = {
            "catalog_date": catalog.last_updated,
            "pricing_region": catalog.pricing_region,
            "currency": "USD",
            "hours": args.hours,
            "instances": args.instances,
            "matches": rows,
        }
    else:
        options = EstimateOptions(
            revision=args.revision,
            file=args.file,
            format=args.format,
            max_model_len=args.max_model_len,
            batch_size=args.batch_size,
            kv_cache_dtype=args.kv_cache_dtype,
            max_num_batched_tokens=args.max_num_batched_tokens,
        )
        token = hub_token(args.token)
        with display.activity(f"Estimating GPU memory for {args.model_id}…", enabled=args.output != "json"):
            result = estimate(
                args.model_id,
                options,
                instance_type=args.instance_type,
                tensor_parallel_size=args.tensor_parallel_size,
                safety_margin=args.safety_margin,
                count=args.instances,
                hours=args.hours,
                token=token,
            )
            result["total_matches"] = len(result["matches"])
            result["matches"] = result["matches"][: args.limit]
            if result["matches"]:
                optimized = optimized_instance_types(args.model_id, configured_recipe_source(args), token)
                for row in result["matches"]:
                    row["optimized"] = None if optimized is None else row["instance_type"] in optimized
    if args.output == "json":
        emit(args, result)
    else:
        display.catalog(result, region=args.region, profile=args.profile)


def configured_recipe_source(args: argparse.Namespace) -> str | None:
    return getattr(args, "recipe_source", None) or os.environ.get("HF_AWS_RECIPE_SOURCE") or None


def optimized_instance_types(model: str, source: str | None, token: str | None) -> set[str] | None:
    try:
        if Path(os.path.expanduser(model)).exists():
            return None
        if model.startswith(("http://", "https://")):
            model_id = "/".join(urlsplit(model).path.strip("/").split("/")[:2])
        else:
            model_id = re.split(r"[@:]", model, maxsplit=1)[0]
        validate_repo_id(model_id)
        options = load_recipes(model_id, source or DEFAULT_RECIPE_SOURCE, token)
    except (AwsError, HfHubHTTPError, OSError, ValueError):
        # Recipe availability is advisory, so an unavailable catalog leaves the estimate usable.
        return None
    return {instance_type for option in options.values() for instance_type in option.instance_types}


def resolve_deployment(
    args: argparse.Namespace,
    session: boto3.Session,
) -> tuple[DeploymentPlan, str | None]:
    if args.role_name and (args.role_name.startswith("arn:") or "/" in args.role_name):
        raise AwsError("--role-name accepts a plain IAM role name. Use --role for an ARN")
    environment = load_environment(args.env, args.env_file)
    environment_token = environment.pop("HF_TOKEN", None)
    explicit_token = args.token or environment_token
    plan = deployment_plan(
        args.model_id,
        name=args.name,
        region=session.region_name,
        profile=args.profile,
        role=args.role or args.role_name or os.environ.get("SAGEMAKER_ROLE_ARN"),
        instance_type=args.instance_type,
        count=args.instances,
        tensor_parallel_size=args.tensor_parallel_size,
        environment=environment,
        token=explicit_token,
        wait=not args.no_wait,
        recipe_source=configured_recipe_source(args),
        recipe_name=args.recipe,
        use_default_recipe_source=True,
    )
    return plan, explicit_token


def run_deploy(args: argparse.Namespace, session: boto3.Session, *, telemetry: CommandTelemetry | None = None) -> None:
    show_progress = args.output != "json" and not (args.dry_run or args.print_code)
    with display.activity(f"Resolving SageMaker deployment for {args.model_id}…", enabled=show_progress):
        plan, explicit_token = resolve_deployment(args, session)
    if args.dry_run:
        print(json.dumps(plan.public(), indent=2))
    elif args.print_code:
        print(deployment_code(plan), end="")
    elif args.inspect:
        emit_recipe_inspection(args, plan)
    else:
        if telemetry is not None:
            telemetry.plan = plan
        if args.output != "json":
            display.using_recipe(plan.recipe_name, plan.available_recipes)
        with display.activity(
            f"Deploying {plan.model_id} to {plan.name} in {plan.region}…", enabled=args.output != "json"
        ):
            result = apply_plan(plan.request(), token=hub_token(explicit_token))
        if telemetry is not None:
            telemetry.deployment_outcome = "ready" if plan.wait else "submitted"
        emit_endpoint(args, "SageMaker deployment", result)


def run_recipe_list(args: argparse.Namespace, *, instance_type: str | None = None) -> None:
    source = configured_recipe_source(args) or DEFAULT_RECIPE_SOURCE
    catalog = read_recipe_catalog(source, args.token)
    if args.model_id is not None:
        emit_model_recipes(args, source, catalog.get(args.model_id, {}), instance_type=instance_type)
        return
    rows = []
    for model_id, options in sorted(catalog.items()):
        if instance_type is None:
            count = len(options)
        else:
            count = sum(instance_type in option.instance_types for option in options.values())
        if count:
            rows.append({"model_id": model_id, "recipe_count": count})
    empty = f"No recipes found in {source}."
    if instance_type is not None:
        empty = f"No recipes found for {instance_type} in {source}."
    emit_listing(
        args,
        f"SageMaker recipes · {source}",
        {"model_id": "Model", "recipe_count": "Recipes"},
        rows,
        empty=empty,
        numeric=("Recipes",),
    )
    if args.output != "json":
        command = "hf aws deploy MODEL_ID --list-recipes"
        if instance_type is not None:
            command += f" --instance-type {shlex.quote(instance_type)}"
        if args.recipe_source:
            command += f" --recipe-source {shlex.quote(args.recipe_source)}"
        display.terminal().print(Text(f"List and inspect a model's recipes\n  {command}", style="dim"))


def recipe_sort_key(row: dict, order_by: str) -> tuple[bool, int | float]:
    if order_by == "context":
        metric = row["context_tokens"]
        if isinstance(metric, str):
            try:
                metric = int(metric)
            except ValueError:
                metric = None
    elif order_by == "hourly-cost":
        metric = row.get("recipe_metadata", {}).get("instance", {}).get("price_per_hour_usd")
    else:
        metric = (row["benchmark"] or {}).get(BENCHMARK_METRICS[order_by])
    number = catalog_number(metric)
    if number is None:
        return (True, 0)
    return (False, -number if order_by in {"context", "throughput"} else number)


def run_model_recipe_list(args: argparse.Namespace) -> None:
    validate_repo_id(args.model_id)
    environment = load_environment(args.env, args.env_file)
    source = configured_recipe_source(args)
    options = load_recipes(
        args.model_id,
        source,
        args.token or environment.get("HF_TOKEN"),
        use_default_source=True,
    )
    emit_model_recipes(args, source or DEFAULT_RECIPE_SOURCE, options, instance_type=args.instance_type)


def emit_model_recipes(
    args: argparse.Namespace, source: str, options: dict[str, RecipeOption], *, instance_type: str | None = None
) -> None:
    rows = []
    default = select_recipe(options, None, None, args.model_id) if options else None
    benchmark_suite = args.benchmark_suite or DEFAULT_BENCHMARK_SUITE
    for name, option in options.items():
        if instance_type is not None and instance_type not in option.instance_types:
            continue
        env = option.environment
        metadata = option.metadata
        rows.append(
            {
                "name": name,
                "primary": name == default,
                "recipe_source": option.source,
                "instances": option.instance_types,
                "context_tokens": metadata.get("context_length", env.get("SM_VLLM_MAX_MODEL_LEN")),
                "benchmark": benchmark_for_suite(metadata, benchmark_suite),
                "features": [
                    label
                    for enabled, label in (
                        (env.get("SM_VLLM_SPECULATIVE_CONFIG"), "Speculative decoding"),
                        (env.get("SM_VLLM_ENABLE_EXPERT_PARALLEL", "").lower() == "true", "Expert parallel"),
                        (env.get("VLLM_USE_RUST_FRONTEND") == "1", "Rust frontend"),
                    )
                    if enabled
                ],
                **({"recipe_metadata": metadata} if metadata else {}),
            }
        )
    if args.order_by == "name":
        rows.sort(key=lambda row: row["name"])
    elif args.order_by is not None:
        rows.sort(key=lambda row: recipe_sort_key(row, args.order_by))
    if args.output == "json":
        emit(args, rows)
    else:
        display.model_recipes(args.model_id, source, benchmark_suite, rows, instance_type=instance_type)


def emit_recipe_inspection(args: argparse.Namespace, plan: DeploymentPlan) -> None:
    public = plan.public()
    containers = []
    for spec, secrets in zip(
        public["model_package"]["InferenceSpecification"]["Containers"],
        public["container_secret_environment"],
        strict=True,
    ):
        environment = {**spec.get("Environment", {}), **dict.fromkeys(secrets, "[redacted]")}
        containers.append({"image_uri": deployment_image(spec), "environment": environment})
    if plan.use_hf_token:
        containers[0]["environment"]["HF_TOKEN"] = "[redacted]"
        containers[0]["environment"].setdefault("HUGGING_FACE_HUB_TOKEN", "[redacted]")
    result = {
        "recipe_source": plan.recipe_source,
        "recipe_name": plan.recipe_name,
        "available_recipes": plan.available_recipes,
        "role": plan.role,
        "instance_type": plan.instance_type,
        "containers": containers,
    }
    if plan.recipe_metadata:
        result["recipe_metadata"] = plan.recipe_metadata
    if args.output == "json":
        emit(args, result)
    else:
        display.recipe(result)


def run_deployments(args: argparse.Namespace, session: boto3.Session) -> None:
    endpoints = Deployments(session)
    if args.action == "list":
        emit_listing(
            args,
            f"SageMaker Deployments · {session.region_name}",
            {"name": "Endpoint", "status": "Status", "created_at": "Created", "updated_at": "Updated"},
            endpoints.list(args.status),
            empty=f"No SageMaker deployments found in {session.region_name}.",
        )
    elif args.action == "status":
        emit_endpoint(args, "Endpoint status", endpoints.status(args.name))
    elif args.action == "describe":
        emit_endpoint(args, "SageMaker endpoint", endpoints.describe(args.name))
    elif args.action == "wait":
        with display.activity(f"Waiting for {args.name}…", enabled=args.output != "json"):
            result = endpoints.wait(args.name, deleted=args.deleted)
        emit_endpoint(args, "Endpoint status", result)
    elif args.action == "scale":
        emit_endpoint(args, "Endpoint capacity", endpoints.scale(args.name, args.instances, variant=args.variant))
    elif args.action == "delete":
        if not args.yes:
            if not sys.stdin.isatty():
                raise AwsError("Pass --yes to confirm endpoint deletion in a non-interactive session")
            print(f"Delete endpoint {args.name} in {session.region_name}? [y/N] ", end="", file=sys.stderr, flush=True)
            if sys.stdin.readline().strip().lower() not in ("y", "yes"):
                raise AwsError("Deletion cancelled")
        with display.activity(f"Deleting {args.name}…", enabled=args.output != "json"):
            result = endpoints.delete(args.name, wait=args.wait)
        emit_endpoint(args, "Endpoint deletion", result)
    elif args.action == "logs":
        logs = endpoints.logs(args.name, args.tail)
        if not args.raw:
            logs = [ANSI.sub("", line) for line in logs]
        emit(args, logs if args.output == "json" else "\n".join(logs) or "No logs available.")
    elif args.action == "invoke":
        if args.payload is not None:
            data = args.payload
            if data.startswith("@"):
                data = Path(data[1:]).read_text(encoding="utf-8")
            elif data == "-":
                data = sys.stdin.read()
            payload = json.loads(data)
        else:
            payload = endpoints.input_payload(
                args.name, args.input, args.api, args.model, args.max_tokens, args.variant
            )
        with display.activity(f"Invoking {args.name}…", enabled=args.output != "json"):
            result = endpoints.invoke(args.name, payload, variant=args.variant)
        emit(args, result)


def run(args: argparse.Namespace, *, telemetry: CommandTelemetry | None = None) -> int | None:
    if args.command == "models":
        run_models(args)
    elif args.command in {"estimate", "instances"}:
        catalog_output(args)
    elif args.command == "recipes":
        run_recipe_list(args)
    elif args.command == "skills":
        path = install_skill(user_scope=args.user_scope, force=args.force)
        emit(args, {"path": str(path)} if args.output == "json" else f"hf-aws skill available at {path}")
    elif args.command == "deploy" and args.list_recipes:
        if args.model_id:
            run_model_recipe_list(args)
        else:
            run_recipe_list(args, instance_type=args.instance_type)
    else:
        session = boto3.Session(profile_name=args.profile, region_name=args.region)
        if session.region_name is None:
            session = boto3.Session(profile_name=args.profile, region_name="us-east-1")
        if args.command == "deploy":
            run_deploy(args, session, telemetry=telemetry)
        elif args.command == "quota":
            emit_listing(
                args,
                f"SageMaker Endpoint Quotas · {session.region_name}",
                {
                    "instance_type": "Instance",
                    "quota": "Quota",
                    "adjustable": "Adjustable",
                    "quota_code": "Quota code",
                },
                quotas(session, args.instance_type),
                empty=f"No matching endpoint quota found in {session.region_name}.",
                numeric=("Quota",),
            )
        elif args.command in HARNESSES:
            return launch(
                session,
                args.command,
                args.name,
                args.harness_args,
                model=args.model,
                context_window=args.context_window,
                max_tokens=args.max_tokens,
            )
        else:
            run_deployments(args, session)
    return None


def output_format(argv: list[str]) -> str:
    selected = "table"
    for index, token in enumerate(argv):
        if token == "--":
            break
        if token in {"-j", "--json"}:
            selected = "json"
        elif token in {"-o", "--output"} and index + 1 < len(argv):
            selected = argv[index + 1]
        elif token.startswith("--output="):
            selected = token.split("=", 1)[1]
        elif token.startswith("-o") and len(token) > 2:
            selected = token[2:].removeprefix("=")
    return selected


def print_error(message: str, output: str, *, code: int = 1) -> None:
    if output == "json":
        print(json.dumps({"error": message, "exit_code": code}), file=sys.stderr)
    else:
        display.terminal(stderr=True).print(Text.assemble(("Error: ", "bold red"), message))


def main() -> int:
    root = parser()
    if len(sys.argv) == 1:
        root.print_help()
        return 0
    args = root.parse_args(namespace=argparse.Namespace(output="table", profile=None, region=None))
    if args.command == "deploy" and not (args.model_id or args.list_recipes):
        root.error("deploy requires MODEL_ID unless --list-recipes is used")
    if getattr(args, "order_by", None) is not None or getattr(args, "benchmark_suite", None) is not None:
        if not args.model_id or (args.command == "deploy" and not args.list_recipes):
            root.error("--order-by and --benchmark-suite require listing recipes for a MODEL_ID")
    telemetry = CommandTelemetry(command_topic(args))
    try:
        exit_code = run(args, telemetry=telemetry) or 0
    except (AwsError, BotoCoreError, ClientError, HfHubHTTPError, OSError, RuntimeError, ValueError) as error:
        print_error(redact(str(error), getattr(args, "token", None), os.environ.get("HF_TOKEN")), args.output)
        telemetry.finish("failed", error)
        return 1
    except KeyboardInterrupt:
        print_error("Interrupted", args.output, code=130)
        telemetry.finish("interrupted")
        return 130
    except Exception as error:
        telemetry.finish("failed", error)
        raise
    outcome = {0: "succeeded", 130: "interrupted"}.get(exit_code, "process-failed")
    telemetry.finish(outcome)
    return exit_code
