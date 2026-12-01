# hf-aws

Plan, deploy, and invoke Hugging Face Hub models on Amazon SageMaker AI real-time endpoints from the `hf` CLI.

`hf aws deploy` is shorthand for `hf aws sagemaker deploy`. Both commands target Amazon SageMaker AI and accept the same options.

## Quickstart

Install the extension with the Hugging Face CLI. Python 3.10+ is required.

```bash
hf extensions install huggingface/hf-aws
hf aws --help
```

Use AWS credentials from your shell or pass `--profile NAME`.

Sign in with a Hub account that can read the recipe catalog. The example recipe uses an `ml.p5.48xlarge` instance in `us-west-2`. [SageMaker recipe catalog](https://huggingface.co/datasets/hf-rev/sagemaker-recipes)

```bash
hf auth login

# Replace YOUR_SAGEMAKER_EXECUTION_ROLE or omit --role-name to use the configured or discovered role.
hf aws deploy deepseek-ai/DeepSeek-V4-Flash-0731 \
  --name deepseek-v4-flash-demo \
  --region us-west-2 \
  --recipe p5-48xlarge-vllm-tp8-a1018c8c10 \
  --role-name YOUR_SAGEMAKER_EXECUTION_ROLE \
  --dry-run
```

Deploy when the plan looks right. The command waits for the endpoint to reach `InService`.

```bash
hf aws deploy deepseek-ai/DeepSeek-V4-Flash-0731 \
  --name deepseek-v4-flash-demo \
  --region us-west-2 \
  --recipe p5-48xlarge-vllm-tp8-a1018c8c10 \
  --role-name YOUR_SAGEMAKER_EXECUTION_ROLE

hf aws deployments invoke deepseek-v4-flash-demo \
  --region us-west-2 \
  --input "Hello world"
```

Delete the endpoint when you're done to stop serving compute charges.

```bash
hf aws deployments delete deepseek-v4-flash-demo \
  --region us-west-2 \
  --wait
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
hf aws models list --search DeepSeek-V4-Flash-0731
hf aws models deepseek-ai/DeepSeek-V4-Flash-0731
hf aws instances

hf aws instances ml.p5.48xlarge \
  --instances 2 \
  --hours 24

hf aws estimate deepseek-ai/DeepSeek-V4-Flash-0731 \
  --max-model-len 4096 \
  --instances 2 \
  --hours 24

hf aws quota \
  --instance-type ml.p5.48xlarge \
  --region us-west-2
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

# Browse models with recipes
hf aws recipes list

# Compare the recipes for one model using either command
hf aws recipes list --model-id openai/gpt-oss-20b --order-by cost
hf aws deploy openai/gpt-oss-20b --list-recipes \
  --benchmark-suite single-request --order-by ttft
```

The comparison shows instance type, context length, capabilities, and, where available, hourly catalog rates (`$/h`), cost per million output tokens (`$/1M out`), throughput, and median latency. It uses the `concurrency` benchmark suite by default. See `--help` for the supported `--benchmark-suite` values.

Use `--order-by throughput` for highest output tokens per second, `cost` for lowest cost per million output tokens, `ttft` or `tpot` for lowest median time to first token or time per output token, `hourly-cost` for lowest catalog instance rate, `context` for longest context, or `name` for alphabetical order. Missing values sort last. With `--json`, each recipe's `benchmark` field contains the selected suite result or `null`.

Preview the quickstart recipe's role, hardware, container images, environment, and available benchmarks. Use another recipe ID from the list to preview that recipe.

```bash
hf aws deploy deepseek-ai/DeepSeek-V4-Flash-0731 \
  --region us-west-2 \
  --recipe p5-48xlarge-vllm-tp8-a1018c8c10 \
  --inspect
```

<details>
<summary>Recipe selection, overrides, and custom catalogs</summary>

```bash
hf aws recipes list --recipe-source hf://datasets/ORG/DATASET

hf aws deploy deepseek-ai/DeepSeek-V4-Flash-0731 \
  --region us-west-2 \
  --recipe p5-48xlarge-vllm-tp8-a1018c8c10 \
  --inspect \
  --env-file serving.env \
  --env SM_VLLM_MAX_MODEL_LEN=4096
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
hf aws deploy deepseek-ai/DeepSeek-V4-Flash-0731 \
  --name deepseek-v4-flash-demo \
  --region us-west-2 \
  --recipe p5-48xlarge-vllm-tp8-a1018c8c10 \
  --role-name YOUR_SAGEMAKER_EXECUTION_ROLE \
  --dry-run

hf aws deploy deepseek-ai/DeepSeek-V4-Flash-0731 \
  --name deepseek-v4-flash-demo \
  --region us-west-2 \
  --recipe p5-48xlarge-vllm-tp8-a1018c8c10 \
  --role-name YOUR_SAGEMAKER_EXECUTION_ROLE \
  --print-code > deploy.py
```

Both use the same ModelPackage as deployment and make no AWS service calls. For an offline preview of generated settings, pass an instance type and `--env HF_TASK=text-generation`.

The JSON plan includes the CloudFormation template URL when available. The Python export uses the AWS SDK directly to create the model, endpoint configuration, and endpoint. Previews redact credential-like values. Supply credentials through your environment when running the script.

</details>

## Manage endpoints

```bash
hf aws deployments list --region us-west-2

hf aws deployments status deepseek-v4-flash-demo \
  --region us-west-2

hf aws deployments describe deepseek-v4-flash-demo \
  --region us-west-2

hf aws deployments logs deepseek-v4-flash-demo \
  --region us-west-2 \
  --tail 20
```

<details>
<summary>Wait, send a custom payload, or scale</summary>

```bash
hf aws deploy deepseek-ai/DeepSeek-V4-Flash-0731 \
  --name deepseek-v4-flash-demo \
  --region us-west-2 \
  --recipe p5-48xlarge-vllm-tp8-a1018c8c10 \
  --role-name YOUR_SAGEMAKER_EXECUTION_ROLE \
  --no-wait

hf aws deployments wait deepseek-v4-flash-demo \
  --region us-west-2

hf aws deployments invoke deepseek-v4-flash-demo \
  --region us-west-2 \
  --payload @request.json

hf aws deployments scale deepseek-v4-flash-demo \
  --region us-west-2 \
  --instances 2
```

Pass `--variant NAME` to scale an endpoint with several production variants. Use `--yes` for noninteractive deletion and `deployments wait` with `--deleted` to track a deletion separately. Model records, endpoint configurations, logs, and S3 artifacts have their own lifecycles.

Use `--json` or `-o json` for automation. Errors go to stderr. Command help lists the available flags.

</details>

## Coding agents

Run these commands while the quickstart endpoint is `InService`.

```bash
hf aws pi deepseek-v4-flash-demo \
  --region us-west-2 \
  -- \
  -p "Explain this repository"

hf aws opencode deepseek-v4-flash-demo \
  --region us-west-2 \
  -- \
  run \
  "Explain this repository"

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
