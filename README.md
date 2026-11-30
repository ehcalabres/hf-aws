# hf-aws

Plan, deploy, and invoke Hugging Face Hub models on Amazon SageMaker AI real-time endpoints from the `hf` CLI.

## Quickstart

Install the extension with the Hugging Face CLI. Python 3.10+ is required.

```bash
hf extensions install ehcalabres/hf-aws
hf aws --help
```

Use AWS credentials from your shell or pass `--profile NAME`. Replace `SageMakerExecutionRole` with your SageMaker execution role name.

```bash
export AWS_DEFAULT_REGION=us-east-1
MODEL_ID=openai-community/gpt2
ENDPOINT=gpt2-demo
ROLE_NAME=SageMakerExecutionRole
INSTANCE_TYPE=ml.g6.2xlarge

hf aws deploy "$MODEL_ID" --name "$ENDPOINT" \
  --instance-type "$INSTANCE_TYPE" --role-name "$ROLE_NAME" --dry-run
```

Deploy when the plan looks right. The command waits for the endpoint to reach `InService`.

```bash
hf aws deploy "$MODEL_ID" --name "$ENDPOINT" \
  --instance-type "$INSTANCE_TYPE" --role-name "$ROLE_NAME"
hf aws deployments invoke "$ENDPOINT" --input "Hello world"
```

Delete the endpoint when you're done to stop serving compute charges.

```bash
hf aws deployments delete "$ENDPOINT" --wait
```

<details>
<summary>Local install, AWS credentials, and model access</summary>

```bash
# Run from a checkout or install the standalone CLI
uv run hf-aws --help
uv tool install .
hf-aws --help

# Sign in for private recipes or private and gated models
hf auth login
```

- Boto3 reads shared profiles, SSO, and environment credentials. `--region` overrides the session region, which falls back to `us-east-1`.
- Set the execution role with `--role ARN`, `--role-name NAME`, or `SAGEMAKER_ROLE_ARN`, or let the SDK discover it. The caller needs `iam:GetRole` and `iam:PassRole`. The role must trust SageMaker and have access to the container image and model artifacts. [SageMaker execution roles](https://docs.aws.amazon.com/sagemaker/latest/dg/sagemaker-roles.html)
- Accept model access terms on the Hub for gated models. Use a read-scoped token via `hf auth login`, `HF_TOKEN`, or `--token`. The serving container receives the token when needed.

</details>

## Find a model and size its endpoint

```bash
hf aws models list --search gpt2
hf aws models openai-community/gpt2
hf aws instances
hf aws instances ml.g6.2xlarge --instances 2 --hours 24
hf aws estimate openai-community/gpt2 --max-model-len 1024 --instances 2 --hours 24
hf aws quota --instance-type ml.g6.2xlarge
```

<details>
<summary>Memory estimates, pricing, and quotas</summary>

- [Install uv](https://docs.astral.sh/uv/getting-started/installation/) to run the pinned hf-mem worker. `estimate` accepts a Hub ID, URL, or local model path, with optional `--revision`, `--file`, and `--format` weight selectors. Deployments that specify an instance type skip memory estimation.
- `instances` shows GPU topology, startup timeout, and catalog prices in USD per instance-hour. Projected compute cost is the hourly instance price × instances × hours. [Current SageMaker pricing](https://aws.amazon.com/sagemaker/ai/pricing/)
- `estimate` ranks compatible GPU layouts by catalog price. `quota` shows applied endpoint service limits where available. Regional capacity at deployment time is a separate check.

</details>

## Browse optimized recipes

Sign in with read access to the [SageMaker recipe catalog](https://huggingface.co/datasets/hf-rev/sagemaker-recipes).

```bash
hf auth login
RECIPE_MODEL=deepseek-ai/DeepSeek-V4-Flash-0731

hf aws recipes list
hf aws recipes list --model-id "$RECIPE_MODEL"
hf aws deploy "$RECIPE_MODEL" --list-recipes
```

Choose a recipe ID from the list to preview its role, hardware, container images, environment, and available benchmarks.

```bash
RECIPE=your-recipe-id
hf aws deploy "$RECIPE_MODEL" --recipe "$RECIPE" --inspect
```

<details>
<summary>Recipe selection, overrides, and custom catalogs</summary>

```bash
hf aws recipes list --recipe-source hf://datasets/ORG/DATASET
hf aws deploy "$RECIPE_MODEL" --recipe "$RECIPE" --inspect \
  --env-file serving.env --env SM_VLLM_MAX_MODEL_LEN=4096
```

- Deployment uses the first recipe marked primary or the first listed recipe. With `--instance-type`, it uses the default if compatible or the sole matching alternative. Choose with `--recipe` when several match. Specify an instance type when the recipe supplies none.
- Override vLLM parallelism with `--tensor-parallel-size`. Repeat `--env KEY=VALUE` as needed. Inline values override env files.
- Use `--recipe-source` or `HF_AWS_RECIPE_SOURCE` to point to a Hub dataset or directory containing `recipes.jsonl`. Each row identifies a model and recipe and supplies its image, environment, supported instances, and optional benchmark metadata.
- If a model has no recipe or the default catalog is inaccessible, deployment generates a default ModelPackage. Text generation uses vLLM with one tensor-parallel shard per GPU. Omit `--instance-type` to select the cheapest catalog fit. Invalid recipes or inaccessible explicit catalogs produce errors.
- Deploy custom ECR images and S3 artifacts in their own region. Cross-region recipe images use a matching URI from the [SageMaker DLC catalog](https://huggingface.co/datasets/hf-rev/sagemaker-dlcs-uris). If no match exists for the tag or pinned digest, supply a regional image in the recipe or use the source region.

</details>

<details>
<summary>Preview and export a deployment</summary>

```bash
hf aws deploy "$MODEL_ID" --name "$ENDPOINT" \
  --instance-type "$INSTANCE_TYPE" --role-name "$ROLE_NAME" --dry-run
hf aws deploy "$MODEL_ID" --name "$ENDPOINT" \
  --instance-type "$INSTANCE_TYPE" --role-name "$ROLE_NAME" --print-code > deploy.py
```

Both use the same ModelPackage as deployment and make no AWS service calls. For an offline preview of generated settings, pass an instance type and `--env HF_TASK=text-generation`.

The JSON plan includes the CloudFormation template URL when available. The Python export uses the AWS SDK directly to create the model, endpoint configuration, and endpoint. Previews redact credential-like values. Supply credentials through your environment when running the script.

</details>

## Manage endpoints

```bash
hf aws deployments list
hf aws deployments status "$ENDPOINT"
hf aws deployments describe "$ENDPOINT"
hf aws deployments logs "$ENDPOINT" --tail 20
```

<details>
<summary>Wait, send a custom payload, or scale</summary>

```bash
hf aws deploy "$MODEL_ID" --name "$ENDPOINT" \
  --instance-type "$INSTANCE_TYPE" --role-name "$ROLE_NAME" --no-wait
hf aws deployments wait "$ENDPOINT"
hf aws deployments invoke "$ENDPOINT" --payload @request.json
hf aws deployments scale "$ENDPOINT" --instances 2
```

Pass `--variant NAME` to scale an endpoint with several production variants. Use `--yes` for noninteractive deletion and `deployments wait --deleted "$ENDPOINT"` to track a deletion separately. Model records, endpoint configurations, logs, and S3 artifacts have their own lifecycles.

Use `--json` or `-o json` for automation. Errors go to stderr. Command help lists the available flags.

</details>

## Coding agents

Use an existing endpoint that serves a coding model with streaming OpenAI Chat Completions.

```bash
CODING_ENDPOINT=my-coder
hf aws pi "$CODING_ENDPOINT" -- -p "Explain this repository"
hf aws opencode "$CODING_ENDPOINT" -- run "Explain this repository"
hf aws skills install
```

<details>
<summary>Agent prerequisites, permissions, and options</summary>

- Install [Pi 1.x](https://docs.pi.dev/latest/quickstart) or [OpenCode 2.x](https://opencode.ai/download) on `PATH` and launch it from your project directory. Use an `InService` endpoint with one production variant, one container, and streaming OpenAI Chat Completions. Enable tool calling to use file and shell tools.
- Use `--model` to override the served ID. The context window comes from `SM_VLLM_MAX_MODEL_LEN` and defaults to 8,192 tokens. Override it with `--context-window` and set the output limit with `--max-tokens`. Put harness arguments after `--`.
- The AWS identity needs `sagemaker:DescribeEndpoint`, `sagemaker:DescribeEndpointConfig`, `sagemaker:DescribeModel`, `sagemaker:CallWithBearerToken`, and `sagemaker:InvokeEndpoint`. Relaunch to refresh expired credentials or bearer tokens. [SageMaker OpenAI-compatible API guide](https://docs.aws.amazon.com/sagemaker/latest/dg/realtime-endpoints-openai-compatible.html)
- Pi keeps sessions per AWS account, region, and endpoint. OpenCode launches a standalone server and uses its usual session storage.
- The [bundled agent skill](skills/hf-aws/SKILL.md) installs to `.agents/skills/hf-aws/SKILL.md`. Use `--global` for a home-directory install or `--force` to replace a modified copy.

</details>

<details>
<summary>Telemetry and how to turn it off</summary>

```bash
export HF_AWS_DISABLE_TELEMETRY=1
```

- The CLI sends best-effort, unauthenticated events with the command, outcome, CLI version, and standard SDK user agent. Deployment events can include the task, runtime, outcome or failure stage, and the model ID if a Hub lookup already confirmed it is public and ungated. [Hugging Face Hub telemetry](https://huggingface.co/docs/huggingface_hub/v2.5.0/en/package_reference/utilities#huggingface_hub.utils.send_telemetry)
- Pi and OpenCode events distinguish launcher errors, unsuccessful process exits, and interruptions. Skill installation records the outcome. Events omit tokens, AWS account details, endpoint names, raw arguments, prompts, installation paths, logs, and error messages.
- The CLI also respects `HF_HUB_DISABLE_TELEMETRY=1`, `DO_NOT_TRACK=1`, and `HF_HUB_OFFLINE=1`. It skips events for a custom Hub endpoint or user-agent origin.

</details>

<details>
<summary>Development</summary>

```bash
uv sync --locked
uv run ruff check
uv run ruff format --check
uv run pytest
```

The tests stub AWS and Hub API calls.

</details>
