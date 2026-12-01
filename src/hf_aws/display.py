"""Rich terminal output for SageMaker planning and endpoint commands."""

import json
import shlex
from collections.abc import Iterable
from contextlib import nullcontext
from datetime import datetime
from pathlib import Path
from typing import Any

from huggingface_hub.utils import HFValidationError, validate_repo_id
from rich import box
from rich.console import Console, RenderableType
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from hf_aws.recipes import catalog_number

STATUS_STYLES = {
    "InService": "bold green",
    "Deleted": "bold green",
    "Failed": "bold red",
    "OutOfService": "bold red",
    "Deleting": "yellow",
    "Creating": "yellow",
    "Updating": "yellow",
    "RollingBack": "yellow",
    "SystemUpdating": "yellow",
    "Submitted": "yellow",
}


def terminal(*, stderr: bool = False) -> Console:
    return Console(stderr=stderr, markup=False, highlight=False)


def activity(message: str, *, enabled: bool = True):
    console = terminal(stderr=True)
    return (
        console.status(Text(message, style="cyan"), spinner="dots")
        if enabled and console.is_terminal
        else nullcontext()
    )


def value(item: Any) -> Text:
    if item is None:
        return Text("—", style="dim")
    if isinstance(item, bool):
        return Text("Yes" if item else "No")
    if isinstance(item, datetime):
        return Text(item.isoformat(sep=" ", timespec="seconds"))
    return Text(str(item))


def status_text(status: str) -> Text:
    return Text(status, style=STATUS_STYLES.get(status, ""))


def usd(amount: float | None) -> str:
    return f"${amount:,.2f}" if amount is not None else "—"


def metric(item: Any, digits: int) -> Text:
    number = catalog_number(item)
    return value(f"{number:,.{digits}f}" if number is not None else None)


def table(
    console: Console,
    title: str,
    headers: tuple[str, ...],
    rows: Iterable[tuple[RenderableType, ...]],
    *,
    numeric: tuple[str, ...] = (),
    empty: str = "No results.",
    collapse_padding: bool = False,
) -> None:
    result = Table(
        title=Text(title, style="bold") if title else None,
        title_justify="left",
        box=box.SIMPLE_HEAD,
        header_style="bold",
        collapse_padding=collapse_padding,
    )
    for index, header in enumerate(headers):
        result.add_column(header, style="cyan" if index == 0 else "", justify="right" if header in numeric else "left")
    for row in rows:
        result.add_row(*row)
    if result.row_count:
        console.print(result)
    else:
        console.print(empty, style="dim")


def fields(rows: Iterable[tuple[str, RenderableType]]) -> Table:
    grid = Table.grid(padding=(0, 2))
    grid.add_column(style="bold")
    grid.add_column()
    for label, item in rows:
        grid.add_row(label, item)
    return grid


def listing(
    title: str, headers: dict[str, str], rows: list[dict], *, empty: str, numeric: tuple[str, ...] = ()
) -> None:
    table(
        terminal(),
        title,
        tuple(headers.values()),
        (tuple(status_text(row[key]) if key == "status" else value(row.get(key)) for key in headers) for row in rows),
        numeric=numeric,
        empty=empty,
    )


def recipe(data: dict) -> None:
    console = terminal()
    source = "Generated default" if data["recipe_source"] == "default" else data["recipe_source"]
    title = f"{data['recipe_name']} · {source}" if data["recipe_name"] else source
    console.print(Text(title, style="bold"))
    console.print(
        fields(
            [
                ("Role", value(data["role"] or "Resolved at deployment")),
                ("Instance", value(data["instance_type"])),
            ]
        )
    )
    for index, container in enumerate(data["containers"], 1):
        if len(data["containers"]) > 1:
            console.print(Text(f"Container {index}", style="bold"))
        console.print(Text.assemble(("Image URI", "bold"), "    ", container["image_uri"]), soft_wrap=True)
        env = "\n".join(
            f"{key}={json.dumps(item, ensure_ascii=False)}" for key, item in container["environment"].items()
        )
        console.print(fields([("Environment", Text(env, overflow="fold") if env else value(None))]))
    metadata = data.get("recipe_metadata", {})
    if "metrics" in metadata:
        recipe_benchmarks(console, metadata)
    if len(data["available_recipes"]) > 1:
        console.print("Use --list-recipes to compare the available recipes.", style="dim")


def recipe_benchmarks(console: Console, metadata: dict) -> None:
    measured = metadata.get("measured") or {}
    title = ["Benchmarks"]
    title.extend(str(measured[key]) for key in ("region", "date") if measured.get(key))
    if (maximum := measured.get("max_concurrency")) is not None:
        title.append(f"Max concurrency {maximum}")

    headers = ("Suite", "Concurrency", "Out tok/s", "Req/s", "TTFT ms", "TPOT ms", "$/1M out")
    table(
        console,
        " · ".join(title),
        headers,
        (
            (
                Text(row.get("suite") or "—", overflow="fold"),
                value(row.get("concurrency")),
                metric(row.get("output_throughput"), 1),
                metric(row.get("request_throughput"), 3),
                metric(row.get("median_ttft_ms"), 1),
                metric(row.get("median_tpot_ms"), 1),
                metric(row.get("cost_per_million_output_tokens_usd"), 2),
            )
            for row in metadata["metrics"] or []
        ),
        numeric=headers[1:],
        empty="No benchmark results available.",
        collapse_padding=True,
    )


def model_recipes(
    model_id: str, source: str, suite: str, rows: list[dict], *, instance_type: str | None = None
) -> None:
    console = terminal()
    options = [(row, row.get("recipe_metadata", {}).get("instance", {})) for row in rows]
    price_regions = {
        str(instance.get("price_region") or "")
        for _, instance in options
        if catalog_number(instance.get("price_per_hour_usd")) is not None
    }
    benchmarks = [row["benchmark"] for row in rows if row["benchmark"] is not None]
    concurrencies = {catalog_number(benchmark.get("concurrency")) for benchmark in benchmarks}

    def details(row: dict, instance: dict) -> tuple[Text, ...]:
        metadata = row.get("recipe_metadata", {})
        preferred = instance.get("type")
        instances = row["instances"]
        if preferred and len(instances) > 1:
            types = f"{preferred} (+{len(instances) - 1})"
        else:
            types = ", ".join(instances)
        features = [
            key.replace("_", " ").capitalize()
            for key, passed in metadata.get("capabilities", {}).items()
            if passed is True
        ] or row["features"]
        name = Text(row["name"], overflow="fold")
        if row["primary"]:
            name.append(" (default)", style="bold")
        if types:
            name.append(f"\n{types}", style="dim")
        context = row["context_tokens"]
        capabilities = Text("\n".join(features), overflow="fold") if features else value(None)
        cells = (name, value(f"{context:,}" if type(context) is int else context), capabilities)
        if price_regions:
            rate = catalog_number(instance.get("price_per_hour_usd"))
            price = Text(usd(rate)) if rate is not None else value(None)
            if rate is not None and len(price_regions) > 1 and (region := instance.get("price_region")):
                price.append(f"\n{region}", style="dim")
            cells += (price,)
        if benchmarks:
            benchmark = row["benchmark"] or {}
            cost = catalog_number(benchmark.get("cost_per_million_output_tokens_usd"))
            cells += (
                Text(usd(cost)) if cost is not None else value(None),
                recipe_benchmark_summary(benchmark, show_concurrency=len(concurrencies) > 1),
            )
        return cells

    headers = ("Recipe / instance", "Context", "Capabilities")
    if price_regions:
        headers += ("$/h",)
    if benchmarks:
        headers += ("$/1M out", "Performance")
    empty = f"No optimized recipes found for {model_id}. Deployment will use generated settings."
    if instance_type is not None:
        empty = f"No optimized recipes found for {model_id} on {instance_type}."
    table(
        console,
        f"SageMaker recipes for {model_id} · {source}",
        headers,
        (details(row, instance) for row, instance in options),
        numeric=("Context", "$/h", "$/1M out"),
        empty=empty,
        collapse_padding=True,
    )
    if benchmarks:
        label = f"Benchmark suite · {suite}"
        if len(concurrencies) == 1 and (concurrency := next(iter(concurrencies))) is not None:
            label += f" · {concurrency} concurrent request{'s' if concurrency != 1 else ''}"
        console.print(Text(label), style="dim")
    elif rows:
        console.print(Text(f"No benchmark results for suite '{suite}'."), style="dim")
    if price_regions:
        region = next(iter(price_regions)) if len(price_regions) == 1 else None
        console.print(Text(f"Hourly catalog price per instance{f' · {region}' if region else ''}"), style="dim")
    if rows:
        console.print(Text(f"Preview an option with hf aws deploy {model_id} --recipe NAME --inspect", style="dim"))


def recipe_benchmark_summary(benchmark: dict, *, show_concurrency: bool) -> Text:
    lines = []
    for key, suffix in (
        ("output_throughput", " out tok/s"),
        ("median_ttft_ms", " ms TTFT"),
        ("median_tpot_ms", " ms TPOT"),
    ):
        if (number := catalog_number(benchmark.get(key))) is not None:
            lines.append(f"{number:,.1f}{suffix}")
    if show_concurrency and (concurrency := catalog_number(benchmark.get("concurrency"))) is not None:
        lines.append(f"Concurrency {concurrency}")
    return Text("\n".join(lines), overflow="fold") if lines else value(None)


def using_recipe(name: str | None, available: list[str]) -> None:
    message = f"Using SageMaker recipe {name}." if name else "Using generated deployment settings."
    if len(available) > 1:
        message += " Use --list-recipes to see alternatives."
    terminal(stderr=True).print(Text(message, style="dim"))


def accelerator(row: dict) -> str:
    name = row["accelerator"].removeprefix("NVIDIA_").removeprefix("TESLA_")
    name = name.removesuffix(f"_{row['gib_per_gpu']:g}GB").replace("_", " ")
    return f"{row['gpus']} × {row['gib_per_gpu']:g} GiB {name}"


def _preview_command(result: dict, row: dict, region: str | None, profile: str | None) -> str | None:
    model = result["model_id"]
    workload = result["workload"]
    if workload["revision"] or workload["file"] or workload["format"] not in (None, "safetensors"):
        return None
    try:
        validate_repo_id(model)
    except HFValidationError:
        return None
    if Path(model).exists():
        return None

    args = ["hf", "aws", "deploy", model, "--instance-type", row["instance_type"], "--dry-run"]
    if result["instances"] != 1:
        args.extend(["--instances", str(result["instances"])])
    if row["tensor_parallel_size"] != row["gpus"]:
        args.extend(["--tensor-parallel-size", str(row["tensor_parallel_size"])])
    if region:
        args.extend(["--region", region])
    if profile:
        args.extend(["--profile", profile])
    return shlex.join(args)


def catalog(result: dict, *, region: str | None, profile: str | None) -> None:
    console = terminal()
    is_estimate = "workload" in result
    instance_count, hours = result["instances"], result["hours"]
    catalog_region = result["pricing_region"] or "region unspecified"
    replicas = f"{instance_count} {'replica' if instance_count == 1 else 'replicas'}"
    matches = result["matches"]
    headers = ["Instance", "GPU layout"]
    show_memory = is_estimate and console.width >= 76
    separate_tp = is_estimate and any(row["tensor_parallel_size"] != row["gpus"] for row in matches)
    if is_estimate:
        console.print(Text(f"SageMaker estimate for {result['model_id']}", style="bold"))
        workload = result["workload"]
        context = workload["max_model_len"]
        context_label = f"{context:,} tokens" if context else "model default"
        console.print(
            f"Context {context_label} · Batch {workload['batch_size']} · KV {workload['kv_cache_dtype']} "
            f"· Reserve {result['safety_margin'] * 100:g}%",
            style="dim",
        )
        if show_memory:
            headers.append("VRAM used / total")
        if separate_tp:
            headers.append("TP")
        headers.append("Optimized")
    else:
        headers.append("Startup timeout")
    rate_header = "Est. $/h" if hours == 1 else f"Est. {hours:g}h"
    headers.append(rate_header)
    price_key = "deployment_price_per_hour" if hours == 1 else "estimated_cost"

    rows = []
    for row in matches:
        cells = [row["instance_type"], accelerator(row)]
        if is_estimate:
            if show_memory:
                fit = row["fit"]
                required = fit["required_bytes"] / 1024**3
                total = fit["memory_per_gpu_bytes"] * fit["gpu_count"] / 1024**3
                cells.append(f"{required:,.2f} / {total:g}")
            if separate_tp:
                cells.append(str(row["tensor_parallel_size"]))
            cells.append(value(row["optimized"]))
        else:
            timeout = row["startup_timeout_seconds"]
            cells.append(f"{timeout:g}s" if timeout is not None else "—")
        rows.append((*cells, usd(row[price_key])))
    table(
        console,
        "" if is_estimate else "SageMaker GPU Instances",
        tuple(headers),
        rows,
        numeric=("VRAM used / total", "TP", "Startup timeout", rate_header),
        empty="No compatible SageMaker GPU instances found.",
        collapse_padding=is_estimate,
    )

    if is_estimate:
        if matches:
            memory_units = " · VRAM in GiB" if show_memory else ""
            console.print(
                f"{len(matches)} of {result['total_matches']} compatible instances · cheapest first{memory_units}",
                style="dim",
            )
            best = matches[0]
            if best["deployment_price_per_hour"] is not None:
                detail = Text(f"{usd(best['deployment_price_per_hour'])}/h · {best['instance_type']}")
                if hours != 1 or instance_count != 1:
                    detail.append(f"\n{usd(best['estimated_cost'])} for {hours:g}h × {replicas}")
                console.print(
                    Panel.fit(detail, title="Cheapest compatible instance", title_align="left", border_style="green")
                )
                if command := _preview_command(result, best, region, profile):
                    console.print("Preview deployment", style="bold")
                    console.print(Text(command, style="cyan"), soft_wrap=True)
            else:
                console.print("Catalog prices are unavailable for the compatible instances.", style="yellow")
        console.print("Runtime support, AWS quota, and capacity are unverified.", style="dim")
        if result["warnings"]:
            stderr = terminal(stderr=True)
            stderr.print("Notes", style="bold yellow")
            for warning in result["warnings"]:
                stderr.print(Text(f"• {warning}", style="dim"))
    elif instance_count != 1 or hours != 1:
        console.print(f"Projected compute for {hours:g}h × {replicas}", style="dim")
    console.print(f"Price snapshot · {result['catalog_date']} · {catalog_region} · USD", style="dim")


def endpoint(title: str, info: dict) -> None:
    console = terminal()
    labels = {
        "name": "Endpoint",
        "status": "Status",
        "model_id": "Model",
        "region": "Region",
        "endpoint_config": "Configuration",
        "arn": "ARN",
        "created_at": "Created",
        "updated_at": "Updated",
        "failure_reason": "Failure reason",
        "variant": "Variant",
        "desired_instances": "Desired instances",
    }
    rows = (
        (label, status_text(info[key]) if key == "status" else value(info[key]))
        for key, label in labels.items()
        if info.get(key) is not None
    )
    border = STATUS_STYLES.get(info.get("status"), "cyan")
    console.print(Panel(fields(rows), title=title, title_align="left", border_style=border))
    variants = info.get("variants", [])
    if variants:
        listing(
            "Production variants",
            {
                "name": "Variant",
                "instance_type": "Instance",
                "model_name": "AWS model",
                "current_instances": "Current",
                "desired_instances": "Desired",
            },
            variants,
            empty="No production variants.",
            numeric=("Current", "Desired"),
        )
    containers = [
        {
            "variant": variant["name"],
            "model_id": container.get("model_id"),
            "runtime": container.get("model_server"),
            "served_model_name": container.get("served_model_name"),
            "image": container.get("image"),
        }
        for variant in variants
        for container in variant.get("containers", [])
    ]
    if containers:
        listing(
            "Model containers",
            {
                "variant": "Variant",
                "model_id": "Hub model",
                "runtime": "Runtime",
                "served_model_name": "Served as",
                "image": "Image",
            },
            containers,
            empty="No model containers.",
        )
