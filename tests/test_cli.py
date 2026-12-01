import json
import sys
from unittest.mock import AsyncMock, Mock

import pytest
from hf_mem import _safetensors
from hf_mem import estimate as mem_estimate
from huggingface_hub.errors import OfflineModeIsEnabled, RemoteEntryNotFoundError

from hf_aws import cli, planning, recipes
from hf_aws._serve import deployment_environment
from hf_aws.hf_mem import GpuFit, HfMemEstimate


def invoke(monkeypatch, *args):
    monkeypatch.setattr(sys, "argv", ["hf-aws", *args])
    return cli.main()


def test_install_bundled_skill(monkeypatch, tmp_path, capsys):
    monkeypatch.chdir(tmp_path)
    assert invoke(monkeypatch, "skills", "install", "--json") == 0
    target = tmp_path / ".agents" / "skills" / "hf-aws" / "SKILL.md"
    assert json.loads(capsys.readouterr().out) == {"path": str(target)}
    bundled = target.read_text()
    assert "name: hf-aws" in bundled
    assert invoke(monkeypatch, "skills", "install") == 0

    target.write_text("local instructions")
    assert invoke(monkeypatch, "skills", "install") == 1
    assert target.read_text() == "local instructions"
    assert invoke(monkeypatch, "skills", "install", "--force") == 0
    assert target.read_text() == bundled


@pytest.fixture(autouse=True)
def offline_recipe_source(monkeypatch):
    monkeypatch.setenv("HF_AWS_DISABLE_TELEMETRY", "1")
    monkeypatch.delenv("HF_AWS_RECIPE_SOURCE", raising=False)
    monkeypatch.setattr(recipes, "hf_hub_download", Mock(side_effect=OfflineModeIsEnabled("Offline test")))


def mock_recipe_index(monkeypatch, tmp_path, *rows):
    path = tmp_path / "recipes.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    download = Mock(return_value=path)
    monkeypatch.setattr(recipes, "hf_hub_download", download)
    return download


def mock_image_catalog(monkeypatch, tmp_path, *entries):
    rows = [
        {"scope": "inference", "region": uri.split(".")[3], "image_uri": uri, "image_digest": digest}
        for uri, digest in entries
    ]
    path = tmp_path / "images.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    download_recipes = recipes.hf_hub_download
    download_catalog = Mock(return_value=path)

    def download(repo_id, *args, **kwargs):
        download_file = download_catalog if repo_id == recipes.IMAGE_CATALOG_REPO else download_recipes
        return download_file(repo_id, *args, **kwargs)

    monkeypatch.setattr(recipes, "hf_hub_download", download)
    return download_catalog


def test_catalog_projected_cost(monkeypatch, capsys):
    assert invoke(monkeypatch, "-o", "json", "instances", "ml.g6.2xlarge", "--instances", "2", "--hours", "24") == 0
    data = json.loads(capsys.readouterr().out)
    assert data["currency"] == "USD"
    assert data["matches"][0]["deployment_price_per_hour"] == pytest.approx(2.444)
    assert data["matches"][0]["estimated_cost"] == pytest.approx(58.656)
    assert "optimized" not in data["matches"][0]


@pytest.mark.parametrize("command", [("deploy",), ("sagemaker", "deploy")])
def test_export_and_dry_run_match_and_exclude_credentials(monkeypatch, capsys, tmp_path, command):
    monkeypatch.setenv("SAGEMAKER_ROLE_ARN", "arn:aws:iam::123456789012:role/sagemaker")
    aws = Mock(side_effect=AssertionError("previews must not call AWS"))
    monkeypatch.setattr(cli, "apply_plan", aws)
    dotenv = tmp_path / "deploy.env"
    dotenv.write_text("HF_TOKEN=sample-file-token\nMODE=from-file\nAPI_KEY=sample-key\n")
    options = (
        "--region",
        "eu-west-1",
        *command,
        "openai-community/gpt2",
        "--name",
        "gpt2-preview",
        "--instance-type",
        "ml.g5.12xlarge",
        "--env",
        "HF_TASK=text-generation",
        "--env-file",
        str(dotenv),
        "--env",
        "MODE=override",
        "--token",
        "sample-explicit-token",
        "--no-wait",
    )
    assert invoke(monkeypatch, *options, "--dry-run") == 0
    preview = capsys.readouterr().out
    assert invoke(monkeypatch, *options, "--print-code") == 0
    script = capsys.readouterr().out
    for value in ("sample-file-token", "sample-key", "sample-explicit-token"):
        assert value not in preview
        assert value not in script
    scope = {"__name__": "generated"}
    exec(compile(script, "deploy.py", "exec"), scope)
    plan = json.loads(preview)
    assert scope["PLAN"] == plan
    assert plan["environment"]["SM_VLLM_TENSOR_PARALLEL_SIZE"] == "4"
    assert plan["environment"]["MODE"] == "override"
    assert plan["secret_environment"] == ["API_KEY"]
    assert plan["model_package"]["InferenceSpecification"]["Containers"][0]["Environment"] == plan["environment"]
    assert plan["recipe_source"] == "default"
    assert plan["use_hf_token"] is True
    assert plan["wait"] is False
    assert plan["region"] == "eu-west-1"
    assert plan["role"].endswith(":role/sagemaker")
    monkeypatch.setenv("API_KEY", "replace-at-execution")
    assert scope["deployment_environment"](plan, "new-token") == deployment_environment(plan, "new-token")
    aws.assert_not_called()


def test_deploy_loads_hub_recipe_and_exports_resolved_settings(monkeypatch, capsys, tmp_path):
    model_id = "example/model"
    source = "hf://datasets/example/recipes/configs"
    filename = "configs/recipes.jsonl"
    download = mock_recipe_index(
        monkeypatch,
        tmp_path,
        {
            "model_id": model_id,
            "recipe": "default-context",
            "primary": True,
            "image": "123456789012.dkr.ecr.us-west-2.amazonaws.com/custom:1",
            "instance_types": ["ml.g6.2xlarge"],
            "environment": {"SM_VLLM_MODEL": model_id, "SM_VLLM_MAX_MODEL_LEN": "1024", "API_KEY": "recipe-secret"},
        },
    )
    monkeypatch.setenv("HF_AWS_RECIPE_SOURCE", source)
    estimate = Mock(side_effect=AssertionError("recipes select their own hardware"))
    monkeypatch.setattr(planning, "estimate", estimate)
    options = (
        "deploy",
        model_id,
        "--region",
        "us-west-2",
        "--name",
        "recipe-test",
        "--env",
        "SM_VLLM_MAX_MODEL_LEN=2048",
    )
    assert invoke(monkeypatch, *options, "--dry-run") == 0
    preview = capsys.readouterr().out
    assert "recipe-secret" not in preview
    plan = json.loads(preview)
    assert plan["recipe_source"] == f"{source}/recipes.jsonl"
    assert plan["instance_type"] == "ml.g6.2xlarge"
    assert plan["environment"]["SM_VLLM_MAX_MODEL_LEN"] == "2048"
    assert invoke(monkeypatch, *options, "--print-code") == 0
    script = capsys.readouterr().out
    assert "recipe-secret" not in script
    scope = {"__name__": "generated"}
    exec(compile(script, "deploy.py", "exec"), scope)
    assert scope["PLAN"] == plan
    assert download.call_count == 2
    download.assert_called_with("example/recipes", filename, repo_type="dataset", token=None)
    estimate.assert_not_called()


def test_missing_model_uses_generated_defaults_and_missing_explicit_index_fails(monkeypatch, capsys, tmp_path):
    download = mock_recipe_index(monkeypatch, tmp_path)
    options = (
        "deploy",
        "deepseek-ai/DeepSeek-V3.2",
        "--name",
        "fallback-preview",
        "--region",
        "us-west-2",
        "--instance-type",
        "ml.p5e.48xlarge",
        "--env",
        "HF_TASK=text-generation",
        "--dry-run",
        "--json",
    )
    assert invoke(monkeypatch, *options) == 0
    default = json.loads(capsys.readouterr().out)
    assert default["recipe_source"] == "default"
    assert default["model_package"]["ModelPackageName"] == "fallback-preview"
    download.assert_called_once_with("hf-rev/sagemaker-recipes", "recipes.jsonl", repo_type="dataset", token=None)

    source = ("--recipe-source", "hf://datasets/example/recipes")
    assert invoke(monkeypatch, *options, *source) == 0
    assert json.loads(capsys.readouterr().out) == default

    response = Mock(status_code=404, headers={}, text="", request=None)
    download.side_effect = RemoteEntryNotFoundError("Index missing", response=response)
    download.reset_mock()
    assert invoke(monkeypatch, *options, *source) == 1
    assert "No recipes.jsonl found" in json.loads(capsys.readouterr().err)["error"]
    download.assert_called_once_with("example/recipes", "recipes.jsonl", repo_type="dataset", token=None)

    mock_recipe_index(monkeypatch, tmp_path, {})
    assert invoke(monkeypatch, *options, *source) == 1
    result = capsys.readouterr()
    assert result.out == ""
    assert "Invalid recipe index record" in json.loads(result.err)["error"]


def test_recipe_list_browses_catalog_and_lists_recipes_for_exact_model(monkeypatch, capsys, tmp_path):
    recipe = {
        "recipe": "catalog-id",
        "primary": True,
        "image": "123456789012.dkr.ecr.us-west-2.amazonaws.com/custom:1",
        "instance_types": ["ml.g6.2xlarge"],
        "environment": {},
    }
    source = ("--recipe-source", "hf://datasets/org/recipes/configs")
    download = mock_recipe_index(
        monkeypatch,
        tmp_path,
        {**recipe, "model_id": "org/z-model"},
        {**recipe, "model_id": "org/a-model"},
        {**recipe, "model_id": "org/a-model", "recipe": "another-id", "primary": False},
    )
    monkeypatch.setattr(cli.boto3, "Session", Mock(side_effect=AssertionError("Listing needs no AWS session")))
    assert invoke(monkeypatch, "recipes", "list", *source, "--json") == 0
    assert json.loads(capsys.readouterr().out) == [
        {"model_id": "org/a-model", "recipe_count": 2},
        {"model_id": "org/z-model", "recipe_count": 1},
    ]
    download.assert_called_once_with("org/recipes", "configs/recipes.jsonl", repo_type="dataset", token=None)

    filtered = ("recipes", "list", *source, "--model-id", "org/a-model")
    deploy = ("deploy", "org/a-model", "--list-recipes", *source)
    assert invoke(monkeypatch, *filtered, "--token", "fake-token", "--json") == 0
    download.assert_called_with("org/recipes", "configs/recipes.jsonl", repo_type="dataset", token="fake-token")
    rows = json.loads(capsys.readouterr().out)
    assert [row["name"] for row in rows] == ["catalog-id", "another-id"]
    assert [row["primary"] for row in rows] == [True, False]
    assert invoke(monkeypatch, *deploy, "--json") == 0
    assert json.loads(capsys.readouterr().out) == rows
    assert invoke(monkeypatch, "recipes", "list", *source, "--model-id", "z-model", "--json") == 0
    assert json.loads(capsys.readouterr().out) == []

    monkeypatch.setenv("COLUMNS", "140")
    assert invoke(monkeypatch, "recipes", "list") == 0
    assert capsys.readouterr().out.strip().endswith("hf aws deploy MODEL_ID --list-recipes")
    assert invoke(monkeypatch, *filtered) == 0
    output = capsys.readouterr().out
    assert "catalog-id (default)" in output
    assert "another-id" in output
    assert "org/z-model" not in output
    assert invoke(monkeypatch, *deploy) == 0
    assert capsys.readouterr().out == output
    assert invoke(monkeypatch, "recipes", "list", *source, "--model-id", "org/missing") == 0
    assert "No optimized recipes found for org/missing" in capsys.readouterr().out

    mock_recipe_index(
        monkeypatch, tmp_path, {**recipe, "model_id": "org/a-model"}, {**recipe, "model_id": "org/a-model"}
    )
    assert invoke(monkeypatch, "deploy", "--list-recipes", "--json") == 1
    assert "Duplicate recipe ID 'catalog-id'" in json.loads(capsys.readouterr().err)["error"]


@pytest.mark.parametrize("command", [("deploy",), ("sagemaker", "deploy")])
def test_list_recipes_filters_by_instance_type(monkeypatch, capsys, tmp_path, command):
    model_id = "org/a-model"
    sku = "ml.g6.2xlarge"
    recipe = {"image": "org/image:1", "environment": {}, "primary": False}
    mock_recipe_index(
        monkeypatch,
        tmp_path,
        dict(recipe, model_id=model_id, recipe="default", primary=True, instance_types=["ml.g6.12xlarge"]),
        dict(recipe, model_id=model_id, recipe="multi-instance", instance_types=["ml.g5.2xlarge", sku]),
        dict(recipe, model_id=model_id, recipe="exact", instance_types=[sku]),
        dict(recipe, model_id=model_id, recipe="unspecified", instance_types=[]),
        dict(recipe, model_id="org/z-model", recipe="other", instance_types=["ml.g6.4xlarge"]),
    )
    monkeypatch.setattr(cli.boto3, "Session", Mock(side_effect=AssertionError("Listing needs no AWS session")))
    comparison = (*command, model_id, "--list-recipes")
    browse = (*command, "--list-recipes")

    assert invoke(monkeypatch, *comparison, "--instance-type", sku, "--order-by", "name", "--json") == 0
    rows = json.loads(capsys.readouterr().out)
    assert [row["name"] for row in rows] == ["exact", "multi-instance"]
    assert [row["primary"] for row in rows] == [False, False]
    assert rows[1]["instances"] == ["ml.g5.2xlarge", sku]

    assert invoke(monkeypatch, *browse, "--instance-type", sku, "--json") == 0
    assert json.loads(capsys.readouterr().out) == [{"model_id": model_id, "recipe_count": 2}]

    missing = "ml.g6.8xlarge"
    for listing in (comparison, browse):
        assert invoke(monkeypatch, *listing, "--instance-type", missing, "--json") == 0
        assert json.loads(capsys.readouterr().out) == []
    assert invoke(monkeypatch, *comparison, "--instance-type", missing) == 0
    assert f"No optimized recipes found for {model_id} on {missing}" in capsys.readouterr().out


def test_recipe_index_supplies_settings_for_planning(monkeypatch, capsys, tmp_path):
    model = "example/model"
    digest = "sha256:" + "a" * 64
    image = f"763104351884.dkr.ecr.us-west-2.amazonaws.com/huggingface-vllm@{digest}"
    env = {"SM_VLLM_MODEL": model, "API_KEY": "recipe-secret"}
    record = {
        "model_id": model,
        "recipe": "long-context",
        "package_name": "example-model",
        "primary": True,
        "image": image,
        "environment": json.dumps(env),
        "instance_types": ["ml.g6.2xlarge", "ml.g6.4xlarge"],
        "instance": {"type": "ml.g6.4xlarge"},
        "context_length": 4096,
        "deployment": {
            "inference_ami_version": "al2-ami-sagemaker-inference-gpu-3-1",
            "startup_health_check_timeout_s": 1200,
        },
        "capabilities": {"chat": True, "vision": False},
        "measured": {"region": "us-east-2", "date": "2026-11-28", "max_concurrency": 64},
        "metrics": [
            {
                "suite": "single-request",
                "concurrency": 1,
                "output_throughput": 18.482,
                "request_throughput": 0.009,
                "median_ttft_ms": 274.016,
                "median_tpot_ms": 54.011,
                "cost_per_million_output_tokens_usd": 63.182,
            },
            {"suite": "concurrency", "concurrency": 64, "output_throughput": 369.386},
        ],
        "cloudformation_template_url": "https://example.invalid/template.json",
    }
    fetched = mock_recipe_index(
        monkeypatch,
        tmp_path,
        {**record, "file": f"{model}-part-2.json", "recipe": "short-context"},
        {**record, "file": f"{model}-part-1.json"},
    )
    mock_image_catalog(
        monkeypatch,
        tmp_path,
        ("763104351884.dkr.ecr.us-west-2.amazonaws.com/huggingface-vllm:build-1", digest),
        ("763104351884.dkr.ecr.us-east-1.amazonaws.com/huggingface-vllm:build-1", digest),
        ("692866216735.dkr.ecr.eu-south-1.amazonaws.com/huggingface-vllm:build-1", digest),
    )
    assert invoke(monkeypatch, "deploy", "--list-recipes", "--json") == 0
    assert json.loads(capsys.readouterr().out) == [{"model_id": model, "recipe_count": 2}]
    assert invoke(monkeypatch, "deploy", model, "--list-recipes", "--json") == 0
    listing = capsys.readouterr().out
    rows = json.loads(listing)
    assert [row["name"] for row in rows] == ["short-context", "long-context"]
    assert [row["primary"] for row in rows] == [True, False]
    assert rows[1]["context_tokens"] == 4096
    assert rows[1]["recipe_metadata"]["metrics"] == record["metrics"]
    assert "recipe-secret" not in listing
    assert fetched.call_count == 2

    command = ("deploy", model, "--recipe", "long-context", "--region", "eu-south-1", "--name", "index-preview")
    assert invoke(monkeypatch, *command, "--dry-run") == 0
    plan = json.loads(capsys.readouterr().out)
    assert fetched.call_count == 3
    assert plan["recipe_name"] == "long-context"
    assert plan["available_recipes"] == ["short-context", "long-context"]
    assert plan["instance_type"] == "ml.g6.4xlarge"
    assert plan["startup_timeout_seconds"] == 1200
    assert plan["inference_ami_version"] == record["deployment"]["inference_ami_version"]
    assert plan["recipe_source"] == "hf://datasets/hf-rev/sagemaker-recipes/recipes.jsonl"
    assert plan["recipe_metadata"].keys().isdisjoint({"file", "package_name"})
    assert plan["model_package"]["ModelPackageName"] == "index-preview"
    container = plan["model_package"]["InferenceSpecification"]["Containers"][0]
    assert container["Image"] == image.replace("763104351884.dkr.ecr.us-west-2", "692866216735.dkr.ecr.eu-south-1")
    assert container["Environment"] == {"SM_VLLM_MODEL": model, "SM_VLLM_HOST": "0.0.0.0"}

    assert invoke(monkeypatch, *command, "--print-code") == 0
    scope = {"__name__": "generated"}
    exec(compile(capsys.readouterr().out, "deploy.py", "exec"), scope)
    assert scope["PLAN"] == plan

    monkeypatch.setenv("COLUMNS", "80")
    assert invoke(monkeypatch, "deploy", model, "--recipe", "primary-part-2", "--region", "us-east-1", "--json") == 1
    assert "Unknown recipe 'primary-part-2'" in json.loads(capsys.readouterr().err)["error"]
    options = ("deploy", model, "--recipe", "long-context", "--region", "us-east-1", "--inspect")
    assert invoke(monkeypatch, *options) == 0
    output = capsys.readouterr().out
    assert output.startswith("long-context · ")
    assert fetched.call_count == 6
    fetched.assert_called_with("hf-rev/sagemaker-recipes", "recipes.jsonl", repo_type="dataset", token=None)
    benchmarks = output.partition("Benchmarks")[2]
    for detail in (
        "us-east-2",
        "2026-11-28",
        "Max concurrency 64",
        "single-request",
        "18.5",
        "0.009",
        "274.0",
        "54.0",
        "63.18",
        "369.4",
    ):
        assert detail in benchmarks


def test_model_recipe_comparison_uses_selected_benchmark(monkeypatch, capsys, tmp_path):
    model = "example/model"
    base = {
        "model_id": model,
        "image": "example/custom:1",
        "instance_types": ["ml.g6.2xlarge"],
        "environment": {"SM_VLLM_MAX_MODEL_LEN": "65536", "VLLM_USE_RUST_FRONTEND": "1"},
        "primary": False,
    }
    mock_recipe_index(
        monkeypatch,
        tmp_path,
        {**base, "recipe": "legacy", "primary": True},
        {
            **base,
            "recipe": "fast",
            "context_length": 4096,
            "capabilities": {"chat": True, "tool_calling": True, "vision": False},
            "instance": {"price_per_hour_usd": 6.5, "price_region": "us-east-1"},
            "metrics": [
                {"suite": "single-request", "output_throughput": 12.5},
                {
                    "suite": "concurrency",
                    "concurrency": 64,
                    "output_throughput": 1250.4,
                    "cost_per_million_output_tokens_usd": 5.5,
                    "median_ttft_ms": 190.2,
                    "median_tpot_ms": 24.2,
                },
            ],
        },
        {
            **base,
            "recipe": "economy",
            "context_length": 16384,
            "instance": {"price_per_hour_usd": 1.1, "price_region": "us-east-1"},
            "metrics": [
                {"suite": "single-request", "output_throughput": 20.0},
                {
                    "suite": "concurrency",
                    "concurrency": 64,
                    "output_throughput": 200.0,
                    "cost_per_million_output_tokens_usd": 2.22,
                },
            ],
        },
    )
    monkeypatch.setattr(cli.boto3, "Session", Mock(side_effect=AssertionError("Listing needs no AWS session")))

    for sort, expected in {
        "throughput": ["fast", "economy", "legacy"],
        "cost": ["economy", "fast", "legacy"],
        "ttft": ["fast", "legacy", "economy"],
        "tpot": ["fast", "legacy", "economy"],
        "hourly-cost": ["economy", "fast", "legacy"],
        "context": ["legacy", "economy", "fast"],
        "name": ["economy", "fast", "legacy"],
    }.items():
        assert invoke(monkeypatch, "deploy", model, "--list-recipes", "--order-by", sort, "--json") == 0
        rows = json.loads(capsys.readouterr().out)
        assert [row["name"] for row in rows] == expected
        assert [row["name"] for row in rows if row["primary"]] == ["legacy"]
        assert {row["name"]: (row["benchmark"] or {}).get("suite") for row in rows} == {
            "fast": "concurrency",
            "economy": "concurrency",
            "legacy": None,
        }

    command = ("recipes", "list", "--model-id", model)
    suite_options = ("--benchmark-suite", "single-request", "--order-by", "throughput", "--json")
    for comparison in (command, ("sagemaker", "deploy", model, "--list-recipes")):
        assert invoke(monkeypatch, *comparison, *suite_options) == 0
        rows = json.loads(capsys.readouterr().out)
        assert [row["name"] for row in rows] == ["economy", "fast", "legacy"]
        assert rows[0]["benchmark"] == {"suite": "single-request", "output_throughput": 20.0}

    monkeypatch.setenv("COLUMNS", "80")
    assert invoke(monkeypatch, *command, "--order-by", "throughput") == 0
    output = capsys.readouterr().out
    for detail in (
        "1,250.4 out tok/s",
        "$/1M out",
        "$5.50",
        "190.2 ms TTFT",
        "24.2 ms TPOT",
        "$/h",
        "$6.50",
        "us-east-1",
        "concurrency · 64 concurrent requests",
        "Tool calling",
        "Rust frontend",
        "legacy (default)",
    ):
        assert detail in output
    assert "Vision" not in output

    assert invoke(monkeypatch, *command, "--benchmark-suite", "long-prefill") == 0
    output = capsys.readouterr().out
    assert "No benchmark results for suite 'long-prefill'" in output
    assert "$/h" in output
    assert "$/1M out" not in output


@pytest.mark.parametrize("command", [("deploy", "org/model"), ("deploy", "--list-recipes"), ("recipes", "list")])
def test_recipe_sorting_requires_model_comparison(monkeypatch, capsys, command):
    with pytest.raises(SystemExit) as error:
        invoke(monkeypatch, *command, "--order-by", "cost", "--json")
    assert error.value.code == 2
    assert "require listing recipes for a MODEL_ID" in json.loads(capsys.readouterr().err)["error"]


def test_default_recipe_and_inspect_resolve_image_in_the_session_region(monkeypatch, capsys, tmp_path):
    config = tmp_path / "aws-config"
    config.write_text("[profile recipe-test]\nregion = eu-south-1\n", encoding="utf-8")
    monkeypatch.setenv("AWS_CONFIG_FILE", str(config))
    monkeypatch.delenv("AWS_DEFAULT_REGION", raising=False)
    model_id = "example/model"
    image_path = "huggingface-vllm:0.33.0-transformers5.19.0-gpu-py312-cu130-ubuntu24.04"
    record = {
        "model_id": model_id,
        "recipe": "session-test",
        "primary": True,
        "image": f"763104351884.dkr.ecr.us-west-2.amazonaws.com/{image_path}",
        "instance_types": ["ml.p5e.48xlarge"],
        "environment": {"SM_VLLM_MODEL": model_id, "SM_VLLM_TENSOR_PARALLEL_SIZE": "8", "API_KEY": "recipe-secret"},
    }
    download = mock_recipe_index(monkeypatch, tmp_path, record)
    catalog_download = mock_image_catalog(
        monkeypatch,
        tmp_path,
        (record["image"], None),
        (f"692866216735.dkr.ecr.eu-south-1.amazonaws.com/{image_path}", None),
    )
    settings = ("--profile", "recipe-test", "--role-name", "SageMakerExecutionRole", "--env", "MODE=preview")
    options = ("deploy", model_id, "--name", "recipe-preview", *settings)
    assert invoke(monkeypatch, *options, "--dry-run") == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["region"] == "eu-south-1"
    assert plan["recipe_source"] == "hf://datasets/hf-rev/sagemaker-recipes/recipes.jsonl"
    download.assert_called_once_with("hf-rev/sagemaker-recipes", "recipes.jsonl", repo_type="dataset", token=None)
    catalog_download.assert_called_once_with(
        "hf-rev/sagemaker-dlcs-uris", "data/images.jsonl", repo_type="dataset", token=None
    )
    container = plan["model_package"]["InferenceSpecification"]["Containers"][0]
    assert container["Image"] == f"692866216735.dkr.ecr.eu-south-1.amazonaws.com/{image_path}"
    assert container["Environment"]["SM_VLLM_TENSOR_PARALLEL_SIZE"] == "8"

    assert invoke(monkeypatch, *options, "--inspect", "--json") == 0
    inspect = capsys.readouterr().out
    assert "recipe-secret" not in inspect
    assert json.loads(inspect) == {
        "recipe_source": plan["recipe_source"],
        "recipe_name": "session-test",
        "available_recipes": ["session-test"],
        "recipe_metadata": {"recipe": "session-test"},
        "role": "SageMakerExecutionRole",
        "instance_type": "ml.p5e.48xlarge",
        "containers": [
            {"image_uri": container["Image"], "environment": {**container["Environment"], "API_KEY": "[redacted]"}}
        ],
    }
    monkeypatch.setenv("COLUMNS", "72")
    assert invoke(monkeypatch, *options, "--inspect") == 0
    output = capsys.readouterr().out
    assert container["Image"] in output
    assert "recipe-secret" not in output

    assert invoke(monkeypatch, *options, "--print-code") == 0
    scope = {"__name__": "generated"}
    exec(compile(capsys.readouterr().out, "deploy.py", "exec"), scope)
    assert scope["PLAN"] == plan

    assert invoke(monkeypatch, *options, "--region", "us-west-2", "--dry-run") == 0
    override = json.loads(capsys.readouterr().out)
    assert override["region"] == "us-west-2"
    assert override["model_package"]["InferenceSpecification"]["Containers"][0]["Image"] == (
        f"763104351884.dkr.ecr.us-west-2.amazonaws.com/{image_path}"
    )

    apply_plan = Mock(return_value={"name": "recipe-preview", "status": "Creating", "region": "eu-south-1"})
    monkeypatch.setattr(cli, "apply_plan", apply_plan)
    assert invoke(monkeypatch, *options, "--no-wait", "--json") == 0
    request = apply_plan.call_args.args[0]
    assert request["model_package"]["InferenceSpecification"]["Containers"][0]["Image"] == container["Image"]


@pytest.mark.parametrize(
    ("account", "tag", "region"),
    [
        ("763104351884", "9.99.0-transformers4.57.5-gpu-py312-cu129-ubuntu22.04", "us-east-1"),
        ("763104351884", "0.17.0-transformers4.57.3-gpu-py312-cu129-ubuntu22.04", "eu-south-1"),
        ("123456789012", "0.17.0-transformers4.57.5-gpu-py312-cu129-ubuntu22.04", "eu-south-1"),
        ("763104351884", "0.17.0-transformers4.57.5-gpu-py312-cu129-ubuntu22.04", "us-west-3"),
    ],
)
def test_cross_region_vllm_recipe_requires_catalog_match(monkeypatch, tmp_path, account, tag, region):
    path = "huggingface-vllm:0.17.0-transformers4.57.5-gpu-py312-cu129-ubuntu22.04"
    mock_image_catalog(
        monkeypatch,
        tmp_path,
        (f"763104351884.dkr.ecr.us-west-2.amazonaws.com/{path}", None),
        (f"692866216735.dkr.ecr.eu-south-1.amazonaws.com/{path}", None),
    )
    image = f"{account}.dkr.ecr.us-west-2.amazonaws.com/huggingface-vllm:{tag}"
    with pytest.raises(recipes.AwsError, match=f"no matching catalog image in {region}"):
        recipes.image_for_region(image, region, "test catalog")


def test_cross_region_vllm_recipe_preserves_container_build_and_digest(monkeypatch, tmp_path):
    digest = "sha256:" + "a" * 64
    path = "huggingface-vllm:0.31.0-transformers5.15.0-gpu-py312-cu130-ubuntu24.04-v1.0"
    source = f"763104351884.dkr.ecr.us-west-2.amazonaws.com/{path}"
    destination = f"727897471807.dkr.ecr.cn-north-1.amazonaws.com.cn/{path}"
    download = mock_image_catalog(
        monkeypatch,
        tmp_path,
        (source, digest),
        (destination, digest),
        (f"692866216735.dkr.ecr.eu-south-1.amazonaws.com/{path}", "sha256:" + "b" * 64),
    )
    image = f"{source}@{digest}"
    assert recipes.image_for_region(image, "cn-north-1", "test catalog", token="test-token") == (
        f"{destination}@{digest}"
    )
    download.assert_called_once_with(
        "hf-rev/sagemaker-dlcs-uris", "data/images.jsonl", repo_type="dataset", token="test-token"
    )
    with pytest.raises(recipes.AwsError, match="no matching catalog image in eu-south-1"):
        recipes.image_for_region(image, "eu-south-1", "test catalog")


def test_cross_region_vllm_digest_requires_consistent_registry(monkeypatch, tmp_path):
    digest = "sha256:" + "a" * 64
    mock_image_catalog(
        monkeypatch,
        tmp_path,
        ("763104351884.dkr.ecr.us-west-2.amazonaws.com/huggingface-vllm:build-1", digest),
        ("692866216735.dkr.ecr.eu-south-1.amazonaws.com/huggingface-vllm:build-1", digest),
        ("123456789012.dkr.ecr.eu-south-1.amazonaws.com/huggingface-vllm:build-2", digest),
    )
    image = f"763104351884.dkr.ecr.us-west-2.amazonaws.com/huggingface-vllm@{digest}"
    with pytest.raises(recipes.AwsError, match="no matching catalog image in eu-south-1"):
        recipes.image_for_region(image, "eu-south-1", "test catalog")


def test_deploy_lists_and_selects_named_recipes(monkeypatch, capsys, tmp_path):
    model_id = "example/model"
    image = "123456789012.dkr.ecr.us-west-2.amazonaws.com/custom:1"
    rows = [
        {
            "model_id": model_id,
            "recipe": name,
            "primary": name == "standard",
            "instance_types": [instance],
            "image": image,
            "environment": {
                "SM_VLLM_MODEL": model_id,
                "SM_VLLM_MAX_MODEL_LEN": context,
                "SM_VLLM_ENABLE_EXPERT_PARALLEL": "true",
            },
        }
        for name, instance, context in (
            ("expert", "ml.g6.2xlarge", "4096"),
            ("standard", "ml.g6.2xlarge", "1024"),
            ("medium", "ml.g5.12xlarge", "8192"),
            ("long", "ml.g5.12xlarge", "16384"),
            ("largest", "ml.p5en.48xlarge", "65536"),
        )
    ]
    mock_recipe_index(monkeypatch, tmp_path, *rows)
    options = ("deploy", model_id, "--region", "us-west-2")
    with monkeypatch.context() as listing:
        listing.setattr(cli.boto3, "Session", Mock(side_effect=AssertionError("Listing needs no AWS session")))
        assert invoke(listing, *options, "--list-recipes", "--json") == 0
    rows = json.loads(capsys.readouterr().out)
    assert [row["name"] for row in rows] == ["expert", "standard", "medium", "long", "largest"]
    assert [row["name"] for row in rows if row["primary"]] == ["standard"]
    assert rows[0]["context_tokens"] == "4096"
    assert rows[0]["features"] == ["Expert parallel"]

    assert invoke(monkeypatch, *options, "--inspect", "--json", "--instance-type", "ml.g6.2xlarge") == 0
    assert json.loads(capsys.readouterr().out)["recipe_name"] == "standard"
    assert invoke(monkeypatch, *options, "--inspect", "--json", "--instance-type", "ml.p5en.48xlarge") == 0
    assert json.loads(capsys.readouterr().out)["recipe_name"] == "largest"
    assert invoke(monkeypatch, *options, "--inspect", "--json", "--instance-type", "ml.g5.12xlarge") == 1
    assert "Multiple recipes match" in json.loads(capsys.readouterr().err)["error"]

    assert invoke(monkeypatch, *options, "--recipe", "expert", "--dry-run") == 0
    selected = json.loads(capsys.readouterr().out)
    spec = selected["model_package"]["InferenceSpecification"]
    assert selected["recipe_name"] == "expert"
    assert spec["Containers"][0]["Environment"]["SM_VLLM_MAX_MODEL_LEN"] == "4096"
    assert "Name" not in spec
    assert "AdditionalInferenceSpecifications" not in selected["model_package"]


def test_json_errors_are_on_stderr(monkeypatch, capsys):
    assert invoke(monkeypatch, "instances", "ml.g6.2xlarge", "--hours", "nan", "-o", "json") == 1
    result = capsys.readouterr()
    assert result.out == ""
    assert "finite and positive" in json.loads(result.err)["error"]


def test_estimate_uses_installed_binding_without_uv(monkeypatch, tmp_path, capsys):
    header = json.dumps({"weight": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}}).encode()
    (tmp_path / "model.safetensors").write_bytes(len(header).to_bytes(8, "little") + header + bytes(4))
    monkeypatch.setenv("PATH", "")
    opener = AsyncMock(wraps=mem_estimate.open_source)
    reader = AsyncMock(wraps=_safetensors.read_components)
    monkeypatch.setattr(mem_estimate, "open_source", opener)
    monkeypatch.setattr(_safetensors, "read_components", reader)

    assert invoke(monkeypatch, "estimate", str(tmp_path), "--token", "test-token", "--json") == 0

    result = json.loads(capsys.readouterr().out)
    assert result["estimator"] == "hf-mem@1.1.2"
    fits = [row["fit"] for row in result["matches"]]
    assert len({(fit["gpu_count"], fit["memory_per_gpu_bytes"]) for fit in fits}) > 1
    assert {fit["required_bytes"] for fit in fits} == {4}
    opener.assert_awaited_once_with(str(tmp_path), None, "test-token", None)
    reader.assert_awaited_once()
    assert mem_estimate.open_source is opener
    assert _safetensors.read_components is reader


def test_estimate_reuses_layouts_and_auto_deploy_selects_same_price_order(monkeypatch, capsys):
    fits = Mock(
        side_effect=lambda model, layouts, **kwargs: [
            HfMemEstimate(GpuFit(True, 1, count, int(gib * 1024**3), 1, 1024), ("estimate note",))
            for count, gib in layouts
        ]
    )
    monkeypatch.setattr(planning, "run_hf_mem_batch", fits)
    assert (
        invoke(
            monkeypatch,
            "estimate",
            "openai-community/gpt2",
            "--tensor-parallel-size",
            "1",
            "--limit",
            "1",
            "-o",
            "json",
        )
        == 0
    )
    output = json.loads(capsys.readouterr().out)
    assert output["total_matches"] > 1
    assert output["warnings"] == ["estimate note"]
    assert not output["runtime_verified"]
    assert len(output["matches"]) == 1
    assert output["matches"][0]["optimized"] is None
    _, layouts = fits.call_args.args
    assert len(layouts) == len(set(layouts))
    assert all(count == 1 for count, _ in layouts)
    assert (
        invoke(
            monkeypatch,
            "deploy",
            "openai-community/gpt2",
            "--tensor-parallel-size",
            "1",
            "--env",
            "HF_TASK=text-generation",
            "--dry-run",
        )
        == 0
    )
    assert json.loads(capsys.readouterr().out)["instance_type"] == output["matches"][0]["instance_type"]


def test_deployment_rejects_invalid_gpu_topology(monkeypatch, capsys):
    assert (
        invoke(
            monkeypatch,
            "deploy",
            "openai-community/gpt2",
            "-i",
            "ml.g6.2xlarge",
            "--tensor-parallel-size",
            "2",
            "--env",
            "HF_TASK=text-generation",
            "--dry-run",
            "-o",
            "json",
        )
        == 1
    )
    assert "exceeds the 1 GPUs" in json.loads(capsys.readouterr().err)["error"]


def test_estimate_terminal_summary_and_json_alias(monkeypatch, tmp_path, capsys):
    fits = Mock(
        side_effect=lambda model, layouts, **kwargs: [
            HfMemEstimate(GpuFit(True, 2 * 1024**3, count, int(gib * 1024**3), 1, 1024), ()) for count, gib in layouts
        ]
    )
    monkeypatch.setattr(planning, "run_hf_mem_batch", fits)
    model_id = "openai-community/gpt2"
    recipe = {"recipe": "default", "primary": True, "image": "example/vllm:1", "environment": {}}
    download = mock_recipe_index(
        monkeypatch,
        tmp_path,
        dict(recipe, model_id=model_id, instance_types=["ml.g6.2xlarge"]),
        dict(recipe, model_id="example/other-model", instance_types=["ml.g5.2xlarge"]),
    )
    monkeypatch.setenv("HF_AWS_RECIPE_SOURCE", "hf://datasets/example/recipes")
    monkeypatch.setenv("COLUMNS", "80")
    options = ("--instances", "2", "--hours", "24", "--limit", "2")
    assert invoke(monkeypatch, "estimate", model_id, *options, "--token", "recipe-token") == 0
    output = capsys.readouterr().out
    heading = next(line for line in output.splitlines() if "Cheapest compatible instance" in line)
    assert heading.startswith("╭") and heading.endswith("╮")
    assert len(heading) < 80
    assert "VRAM used / total" in output
    assert "Optimized" in output
    assert any("ml.g6.2xlarge" in line and "Yes" in line for line in output.splitlines())
    assert any("ml.g5.2xlarge" in line and "No" in line for line in output.splitlines())
    assert "$58.66 for 24h × 2 replicas" in output
    assert "hf aws deploy openai-community/gpt2 --instance-type ml.g6.2xlarge --dry-run" in output
    download.assert_called_once_with("example/recipes", "recipes.jsonl", repo_type="dataset", token="recipe-token")
    assert invoke(monkeypatch, "--json", "estimate", f"https://huggingface.co/{model_id}/tree/main", *options) == 0
    output = capsys.readouterr()
    rows = json.loads(output.out)["matches"]
    assert rows[0]["estimated_cost"] == pytest.approx(58.656)
    assert {row["instance_type"]: row["optimized"] for row in rows} == {"ml.g6.2xlarge": True, "ml.g5.2xlarge": False}
    assert output.err == ""


def test_endpoint_failure_details_are_rendered_as_plain_text(monkeypatch, capsys):
    data = {"name": "test", "status": "Failed", "failure_reason": "Container [app] failed", "region": "us-east-1"}
    monkeypatch.setattr(cli, "Deployments", lambda session: Mock(status=Mock(return_value=data)))
    options = ("deployments", "status", "test", "--region", "us-east-1")
    assert invoke(monkeypatch, *options) == 0
    output = capsys.readouterr().out
    assert "Endpoint status" in output
    assert "Failure reason" in output
    assert "Container [app] failed" in output
    assert invoke(monkeypatch, *options, "-j") == 0
    assert json.loads(capsys.readouterr().out) == data


def test_json_alias_applies_to_nested_argument_errors(monkeypatch, capsys):
    with pytest.raises(SystemExit) as error:
        invoke(monkeypatch, "deployments", "logs", "test", "--tail", "10001", "--json")
    assert error.value.code == 2
    output = capsys.readouterr()
    assert output.out == ""
    assert json.loads(output.err)["error"].endswith("expected between 1 and 10000 lines")
