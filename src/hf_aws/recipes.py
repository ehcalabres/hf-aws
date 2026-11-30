"""Load SageMaker recipes from the Hub catalog and build deployment specifications."""

import json
import re
from dataclasses import dataclass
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
ECR_REGISTRY = re.compile(r"(?P<account>\d{12})\.dkr\.ecr(?:-fips)?\.(?P<region>[\w-]+)\.amazonaws\.com(?:\.cn)?/")
SECRET_NAME = re.compile(
    r"(?:^|_)TOKEN(?:_|$)|PASSWORD|SECRET|CREDENTIAL|API_?KEY|ACCESS_?KEY|PRIVATE_?KEY", re.IGNORECASE
)
IMAGE_FRAMEWORKS = {
    "huggingface-pytorch-inference": "huggingface",
    "huggingface-tensorflow-inference": "huggingface",
    "tei": "huggingface-tei",
    "tei-cpu": "huggingface-tei-cpu",
}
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


def _source_unavailable(error: HfHubHTTPError) -> bool:
    return error.response is not None and error.response.status_code in {401, 403, 404}


def list_recipes(source: str, token: str | None) -> list[dict]:
    try:
        index = _dataset_index(source, token)
    except RemoteEntryNotFoundError as error:
        raise AwsError(f"No recipes.jsonl found in {source}") from error
    except HfHubHTTPError as error:
        if _source_unavailable(error):
            raise AwsError(f"Cannot read {source}. Check the source and sign in with hf auth login") from error
        raise
    return [{"model_id": model_id, "recipe_count": len(recipes)} for model_id, recipes in sorted(index.items())]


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


def image_for_region(image: str, region: str, instance_type: str, location: str) -> str:
    registry = ECR_REGISTRY.match(image)
    if registry is None or registry["region"] == region:
        return image

    from sagemaker.core import image_uris

    source_region = registry["region"]
    image_path, digest_separator, digest = image[registry.end() :].partition("@")
    repository, _, tag = image_path.partition(":")
    framework = IMAGE_FRAMEWORKS.get(repository, repository)
    version = tag.partition("-")[0]
    options = {"image_scope": "inference", "instance_type": instance_type}
    if py_version := re.search(r"(?:^|-)(py\d+)(?:-|$)", tag):
        options["py_version"] = py_version[1]
    if framework == "huggingface":
        base = "tensorflow" if "tensorflow" in repository else "pytorch"
        options["base_framework_version"] = f"{base}{version}"
        version = tag.partition("-transformers")[2].partition("-")[0]
    elif framework in {"huggingface-tei", "huggingface-tei-cpu"}:
        version = tag.partition("-tei")[2].partition("-")[0]

    if (version or digest_separator) and framework in image_uris.list_frameworks():
        try:
            # The Hugging Face vLLM DLC publishes new tags to its regional registries before SDK catalog updates.
            known_version = version or None
            if framework == "huggingface-vllm" and version not in image_uris.list_versions(framework, "inference"):
                known_version = None
            original = image_uris.retrieve(framework, region=source_region, version=known_version, **options)
            if known_version is None:
                regional = image_uris.retrieve(framework, region=region, **options)
                original_host, _, original_path = original.partition("/")
                regional_host, _, regional_path = regional.partition("/")
                if (
                    original_host.split(".", 1)[0] == regional_host.split(".", 1)[0] == registry["account"]
                    and original_path.partition(":")[0] == regional_path.partition(":")[0] == repository
                ):
                    return f"{regional_host}/{image_path}{digest_separator}{digest}"
            # Confirm catalog ownership and the exact repository and tag before switching registries.
            if original.split(".", 1)[0] == registry["account"] and original.partition("/")[2] == image_path:
                regional = image_uris.retrieve(framework, region=region, version=version, **options)
                if regional.partition("/")[2] == image_path:
                    return f"{regional}{digest_separator}{digest}"
        except ValueError:
            pass
    raise AwsError(
        f"Recipe {location} uses an ECR image in {source_region} with no matching catalog image in {region}. "
        f"Provide the image URI for {region} in the recipe or deploy with --region {source_region}"
    )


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
