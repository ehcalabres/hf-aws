"""Load SageMaker recipes from the Hub catalog and build deployment specifications."""

import json
import re
from dataclasses import dataclass
from math import isfinite
from pathlib import Path

from huggingface_hub import hf_hub_download
from huggingface_hub.errors import (
    HfHubHTTPError,
    LocalEntryNotFoundError,
    OfflineModeIsEnabled,
    RemoteEntryNotFoundError,
)
from huggingface_hub.utils import validate_repo_id

from hf_aws.environment import validate_environment
from hf_aws.errors import AwsError

INSTANCE_TYPE = re.compile(r"ml\.[a-z0-9]+(?:-[a-z0-9]+)*\.[a-z0-9]+")
RECIPE_NAME = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?")
DEFAULT_RECIPE_SOURCE = "hf://datasets/hf-rev/sagemaker-recipes"
DEFAULT_BENCHMARK_SUITE = "concurrency"
BENCHMARK_METRICS = {
    "throughput": "output_throughput",
    "cost": "cost_per_million_output_tokens_usd",
    "ttft": "median_ttft_ms",
    "tpot": "median_tpot_ms",
}
IMAGE_CATALOG_REPO = "hf-rev/sagemaker-dlcs-uris"
IMAGE_CATALOG_FILE = "data/images.jsonl"
IMAGE_CATALOG_SOURCE = f"hf://datasets/{IMAGE_CATALOG_REPO}/{IMAGE_CATALOG_FILE}"
ECR_REGISTRY = re.compile(
    r"(?P<account>\d{12})\.dkr\.ecr(?:-fips)?\.(?P<region>[\w-]+)\."
    r"(?:amazonaws\.com(?:\.cn)?|amazonaws\.eu|c2s\.ic\.gov|sc2s\.sgov\.gov|cloud\.adc-e\.uk|csp\.hci\.ic\.gov)/"
)
SECRET_NAME = re.compile(
    r"(?:^|_)TOKEN(?:_|$)|PASSWORD|SECRET|CREDENTIAL|API_?KEY|ACCESS_?KEY|PRIVATE_?KEY", re.IGNORECASE
)
INDEX_METADATA = (
    "recipe",
    "instance",
    "engine",
    "model_revision",
    "context_length",
    "deployment",
    "capabilities",
    "failed_checks",
    "measured",
    "metrics",
    "cloudformation_template_url",
)


@dataclass(frozen=True)
class RecipeOption:
    source: str
    image: str
    environment: dict[str, str]
    instance_types: list[str]
    primary: bool
    metadata: dict


def benchmark_for_suite(metadata: dict, suite: str) -> dict | None:
    metrics = metadata.get("metrics")
    if isinstance(metrics, list):
        return next((row for row in metrics if isinstance(row, dict) and row.get("suite") == suite), None)
    return None


def catalog_number(value: object) -> int | float | None:
    if type(value) is int or (type(value) is float and isfinite(value)):
        return value
    return None


def _source_unavailable(error: HfHubHTTPError) -> bool:
    return error.response is not None and error.response.status_code in {401, 403, 404}


def read_recipe_catalog(source: str, token: str | None) -> dict[str, dict[str, RecipeOption]]:
    try:
        return _dataset_index(source, token)
    except RemoteEntryNotFoundError as error:
        raise AwsError(f"No recipes.jsonl found in {source}") from error
    except HfHubHTTPError as error:
        if _source_unavailable(error):
            raise AwsError(f"Cannot read {source}. Check the source and sign in with hf auth login") from error
        raise


def _dataset_index(source: str, token: str | None) -> dict[str, dict[str, RecipeOption]]:
    match = re.fullmatch(r"hf://datasets/([^/]+/[^/?#]+)(?:/([^?#]*))?", source)
    if not match:
        raise AwsError("Use hf://datasets/NAMESPACE/REPO for --recipe-source")
    repo_id, prefix = match.groups()
    validate_repo_id(repo_id)
    prefix = (prefix or "").rstrip("/")
    if prefix and any(part in {"", ".", ".."} for part in prefix.split("/")):
        raise AwsError("Use a relative directory prefix in --recipe-source")
    filename = f"{prefix}/recipes.jsonl" if prefix else "recipes.jsonl"
    location = f"hf://datasets/{repo_id}/{filename}"
    path = hf_hub_download(repo_id, filename, repo_type="dataset", token=token)
    groups: dict[str, dict[str, RecipeOption]] = {}
    with Path(path).open(encoding="utf-8") as index:
        for number, line in enumerate(index, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                _validate_index_row(row)
            except (KeyError, TypeError, ValueError, AwsError) as error:
                raise AwsError(f"Invalid recipe index record at {location}, line {number}") from error
            model_id, name = row["model_id"], row["recipe"]
            options = groups.setdefault(model_id, {})
            if name in options:
                raise AwsError(f"Duplicate recipe ID '{name}' for {model_id} in {location}, line {number}")
            options[name] = RecipeOption(
                location,
                row["image"],
                row["environment"],
                row["instance_types"],
                row["primary"],
                {key: row[key] for key in INDEX_METADATA if key in row},
            )
    return groups


def _validate_index_row(row: dict) -> None:
    validate_repo_id(row["model_id"])
    if not RECIPE_NAME.fullmatch(row["recipe"]):
        raise ValueError("Invalid recipe name")
    if not isinstance(row["primary"], bool):
        raise ValueError("Invalid primary flag")
    if not isinstance(row["image"], str) or "/" not in row["image"] or any(c.isspace() for c in row["image"]):
        raise ValueError("Invalid container image")
    environment = row["environment"]
    row["environment"] = validate_environment(json.loads(environment) if isinstance(environment, str) else environment)
    instances = row["instance_types"]
    if not isinstance(instances, list) or any(not INSTANCE_TYPE.fullmatch(item) for item in instances):
        raise ValueError("Invalid instance types")
    for key in ("instance", "engine", "deployment", "capabilities"):
        if key in row and not isinstance(row[key], dict):
            raise ValueError(f"Invalid {key}")
    preferred = row.get("instance", {}).get("type")
    if preferred is not None and preferred not in instances:
        raise ValueError("Preferred instance is outside the supported types")
    timeout = row.get("deployment", {}).get("startup_health_check_timeout_s")
    if timeout is not None and (type(timeout) is not int or not 60 <= timeout <= 3600):
        raise ValueError("Invalid startup health check timeout")
    ami = row.get("deployment", {}).get("inference_ami_version")
    if ami is not None and (not isinstance(ami, str) or not ami):
        raise ValueError("Invalid inference AMI")


def load_recipes(
    model_id: str, source: str | None, token: str | None, *, use_default_source: bool = False
) -> dict[str, RecipeOption]:
    implicit = source is None and use_default_source
    if implicit:
        source = DEFAULT_RECIPE_SOURCE
    if not source:
        return {}
    try:
        return _dataset_index(source, token).get(model_id, {})
    except RemoteEntryNotFoundError as error:
        if implicit:
            return {}
        raise AwsError(f"No recipes.jsonl found in {source}") from error
    except (LocalEntryNotFoundError, OfflineModeIsEnabled):
        if implicit:
            return {}
        raise
    except HfHubHTTPError as error:
        if implicit and _source_unavailable(error):
            return {}
        raise


def select_recipe(options: dict[str, RecipeOption], name: str | None, instance_type: str | None, model_id: str) -> str:
    hint = f"Run hf aws deploy {model_id} --list-recipes"
    if name is not None:
        if name in options:
            return name
        raise AwsError(f"Unknown recipe '{name}' for {model_id}. {hint}")

    primary = next((name for name, recipe in options.items() if recipe.primary), next(iter(options)))
    primary_instances = options[primary].instance_types
    if instance_type is None or not primary_instances or instance_type in primary_instances:
        return primary
    matches = [name for name, recipe in options.items() if instance_type in recipe.instance_types]
    if len(matches) == 1:
        return matches[0]
    if matches:
        raise AwsError(f"Multiple recipes match {instance_type}: {', '.join(matches)}. Choose one with --recipe")
    raise AwsError(f"No recipe for {model_id} lists {instance_type}. {hint}")


def image_for_region(image: str, region: str, location: str, *, token: str | None = None) -> str:
    registry = ECR_REGISTRY.match(image)
    if registry is None or registry["region"] == region:
        return image

    image_path = image[registry.end() :]
    regional_registry = _catalog_registry_for_region(image_path, registry, region, token)
    if regional_registry is not None:
        return f"{regional_registry}/{image_path}"
    raise AwsError(
        f"Recipe {location} uses an ECR image in {registry['region']} with no matching catalog image in {region}. "
        f"Provide the image URI for {region} in the recipe or deploy with --region {registry['region']}"
    )


def _catalog_registry_for_region(
    image_path: str, registry: re.Match[str], region: str, token: str | None
) -> str | None:
    try:
        path = hf_hub_download(IMAGE_CATALOG_REPO, IMAGE_CATALOG_FILE, repo_type="dataset", token=token)
    except (LocalEntryNotFoundError, OfflineModeIsEnabled) as error:
        raise AwsError(f"Cannot load {IMAGE_CATALOG_SOURCE}. Check your Hub connection or cached copy") from error
    except HfHubHTTPError as error:
        if _source_unavailable(error):
            raise AwsError(f"Cannot read {IMAGE_CATALOG_SOURCE}. Check access with hf auth login") from error
        raise

    recipe_path, _, digest = image_path.partition("@")
    digest_only = bool(digest and ":" not in recipe_path)
    source_region = registry["region"]
    source_found = False
    destinations = set()
    with Path(path).open(encoding="utf-8") as catalog:
        for number, line in enumerate(catalog, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                if row["scope"] != "inference" or row["region"] not in {source_region, region}:
                    continue
                uri = row["image_uri"]
                candidate = ECR_REGISTRY.match(uri)
            except (KeyError, TypeError, ValueError) as error:
                raise AwsError(f"Invalid image catalog record at {IMAGE_CATALOG_SOURCE}, line {number}") from error
            if candidate is None or candidate["region"] != row["region"]:
                continue
            catalog_path, _, catalog_digest = uri[candidate.end() :].partition("@")
            lookup_path = catalog_path.partition(":")[0] if digest_only else catalog_path
            if lookup_path != recipe_path or (digest and digest != (catalog_digest or row.get("image_digest"))):
                continue
            if row["region"] == region:
                destinations.add(uri.partition("/")[0])
            elif candidate["account"] == registry["account"]:
                source_found = True

    return next(iter(destinations)) if source_found and len(destinations) == 1 else None


def model_package(name: str, model_id: str, specification: dict) -> dict:
    return {
        "ModelPackageName": name,
        "ModelPackageDescription": f"Hugging Face Hub model {model_id}",
        "InferenceSpecification": {
            "SupportedContentTypes": ["application/json"],
            "SupportedResponseMIMETypes": ["application/json"],
            **specification,
        },
    }


def default_package(name: str, model_id: str, image: str, instance_type: str, environment: dict[str, str]) -> dict:
    specification = {
        "Containers": [{"Image": image, "Environment": environment}],
        "SupportedRealtimeInferenceInstanceTypes": [instance_type],
    }
    return {**model_package(name, model_id, specification), "ModelApprovalStatus": "Approved"}
