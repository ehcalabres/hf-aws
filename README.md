# hf-aws

`hf-aws` is a Hugging Face CLI extension for planning and deploying Hub
models on Amazon SageMaker AI real-time endpoints in your AWS account. You can
also run it directly as the `hf-aws` command.

## Installation

From the public repository:

```bash
hf extensions install ehcalabres/hf-aws
hf aws --help
```

From a local checkout, run `uv run hf-aws --help` or install it with
`uv tool install .` and run `hf-aws`. The package requires Python 3.10 or newer.
Memory estimates need [uv](https://docs.astral.sh/uv/getting-started/installation/)
to run the pinned hf-mem worker. Commands with an explicit deployment SKU
can run without the worker.

## Authentication

The CLI uses the standard Boto3 credential chain, including AWS CLI profiles,
SSO, and environment credentials. Pass `--profile NAME` and `--region REGION`
as needed. Region defaults to the Boto3 session region, then `us-east-1`.

For deployment, pass `--role ARN`, `--role-name NAME`, or set
`SAGEMAKER_ROLE_ARN`. The SDK can also discover a role, with
`sagemaker_execution_role` as a fallback. The AWS caller needs permission to
read the role with `iam:GetRole` and pass it with `iam:PassRole`. The role needs
trust for `sagemaker.amazonaws.com` and permissions for the image and model
artifacts. See [SageMaker execution roles](https://docs.aws.amazon.com/sagemaker/latest/dg/sagemaker-roles.html).

For gated or private models, accept the model's access terms on the Hub and
run `hf auth login`, set `HF_TOKEN`, or pass `--token` for the current command.
The token is passed to the serving container when needed. Limit access to
SageMaker model details and use a token scoped to read the required models.

## Plan a deployment

```bash
hf aws models list --search gpt2
hf aws models openai-community/gpt2
hf aws instances ml.g6.2xlarge --instances 2 --hours 24
hf aws estimate openai-community/gpt2 --max-model-len 1024 --instances 2 --hours 24
hf aws quota --region us-east-1 --instance-type ml.g6.2xlarge
```

`instances` inspects the bundled GPU catalog, including accelerator topology,
startup timeout, and compute cost. `estimate` runs hf-mem across distinct GPU
layouts and ranks compatible instances by catalog price. It accepts Hub IDs,
URLs, local model paths, and weight selectors supported by hf-mem. Deployment
takes a Hub model ID and resolves a SageMaker ModelPackage specification.

The catalog contains snapshot prices in USD per instance-hour. Prices already
cover every GPU on an instance. The projected compute cost is the price per
instance-hour multiplied by instance count and hours. Check current
[Amazon SageMaker AI pricing](https://aws.amazon.com/sagemaker/ai/pricing/)
for your region. GPU fit, the AWS service quota, and available regional
capacity are separate checks. The quota command shows applied limits returned
by AWS Service Quotas, where available.

```bash
hf aws deploy openai-community/gpt2 --name gpt2-demo --region us-east-1 \
  --instance-type ml.g6.2xlarge --role-name SageMakerExecutionRole --dry-run

hf aws deploy openai-community/gpt2 --name gpt2-demo --region us-east-1 \
  --instance-type ml.g6.2xlarge --role-name SageMakerExecutionRole --print-code > deploy.py
```

Both previews resolve the same ModelPackage specification as deployment. They
make no AWS service calls. When a recipe is unavailable, the CLI builds a default
specification and uses the cheapest priced catalog fit if you omit the instance
type. Text generation uses vLLM and defaults tensor parallelism to the selected
instance's GPU count. The CLI resolves the default image from the SageMaker SDK
catalog. For offline default previews with explicit hardware, provide the task
as `--env HF_TASK=text-generation`.

### Optimized recipes

The CLI looks for recipes in the private
[hf-rev/sagemaker-recipes](https://huggingface.co/datasets/hf-rev/sagemaker-recipes)
dataset. Sign in with `hf auth login` using an account with read access.

```bash
hf aws deploy --list-recipes
hf aws deploy deepseek-ai/DeepSeek-V4-Flash-0731 --list-recipes
hf aws deploy deepseek-ai/DeepSeek-V4-Flash-0731 --recipe p5-48xlarge-vllm-tp8-a1018c8c10 --inspect
```

`deploy MODEL_ID` automatically uses the primary optimized recipe when one is
available. `--list-recipes` lists all models with recipes when used on its own.
With a model ID, it compares the available recipes. `--recipe NAME` selects a
specific recipe for deployment or preview.
`--inspect` shows the configured IAM role, instance type, image URI, and
environment for each container after applying overrides. Credential values are
redacted, and automatic IAM role discovery runs during deployment. Use `--json`
for machine-readable list or inspection output. The `recipes list` and
`recipes inspect` commands are also available.

To use another catalog, set `HF_AWS_RECIPE_SOURCE` or pass `--recipe-source`
with a URI such as `hf://datasets/ORG/DATASET`. The URI can include a directory
prefix that contains `recipes.jsonl`.

The CLI uses `recipes.jsonl` for browsing, inspection, and deployment. Each
row supplies a recipe ID, image, environment, supported instance types, and
optional deployment settings and benchmark metadata. Recipe IDs must be unique
within a model. `--list-recipes` shows the IDs in catalog order and marks the
first recipe flagged `primary` as the default. If none are flagged, the first
recipe is the default. Use the displayed ID with `--recipe`.

Dry runs and Python exports build their ModelPackage configuration from the
selected row. `--inspect` shows benchmark metrics when available. JSON previews
also include the CloudFormation template URL.

Deployment planning generates a default ModelPackage when the model has no
recipe or the default dataset is unavailable to the caller. An inaccessible
explicit source or an invalid recipe produces an error.

For cross-region ECR recipe images, the CLI looks up the image in the
[SageMaker DLC image dataset](https://huggingface.co/datasets/hf-rev/sagemaker-dlcs-uris).
It matches the repository and any tag or digest in the recipe URI, then
replaces the ECR host with the one listed for the AWS session's region or the
region supplied with `--region`. A digest pin requires a matching digest in
both regions. If the dataset has no match, supply an image URI for the
deployment region or deploy in the image's source region. Custom ECR images
and S3 artifacts referenced by the recipe need to be in the deployment region.

The selected recipe uses its preferred instance, or the first supported instance
if no preference is recorded. With `--instance-type`, the CLI uses the default
recipe if compatible or chooses the sole alternative that lists that type. When
multiple alternatives match, select one with `--recipe`. `--instance-type` is
required for a selected recipe that omits the list. `--tensor-parallel-size`
overrides recipe tensor parallelism for vLLM. Pass repeatable `--env KEY=VALUE`
or `--env-file PATH` to override the container's environment. Inline
values override files. Use `--token` for a private or gated model loaded by a
recipe container.

The generated Python script embeds the selected inference specification and
uses the AWS SDK independently of this extension. The CLI and script use that
specification to create a SageMaker model, endpoint configuration, and endpoint.
Hugging Face tokens and credential-like environment values are omitted from
previews. Supply them through your environment when running the script. Review
ordinary environment values before sharing a plan or script.

## Deploy and manage an endpoint

```bash
hf aws deploy openai-community/gpt2 --name gpt2-demo --region us-east-1 \
  --instance-type ml.g6.2xlarge --role-name SageMakerExecutionRole
hf aws deployments list --region us-east-1
hf aws deployments status gpt2-demo --region us-east-1
hf aws deployments describe gpt2-demo --region us-east-1
hf aws deployments invoke gpt2-demo --input "Hello world" --region us-east-1
hf aws deployments logs gpt2-demo --tail 20 --region us-east-1
hf aws deployments delete gpt2-demo --yes --wait --region us-east-1
```

Deployment waits for `InService` by default. Use `--no-wait` to submit and
`deployments wait ENDPOINT` to wait separately. For custom inference payloads,
use `deployments invoke ENDPOINT --payload @request.json`. Use
`deployments describe` to inspect the endpoint configuration and model names.
Change a production variant's desired instance count with
`deployments scale ENDPOINT --instances COUNT`. For a multi-variant endpoint,
also pass `--variant NAME`.
AWS deletes the endpoint's serving compute when deletion completes. AWS model
records, endpoint configurations, logs, and S3 artifacts have independent
lifecycles and can be managed separately.

The terminal view highlights endpoint status, compares GPU memory and prices,
and summarizes the cheapest compatible instance. Pass `--json` or `-o json`
at any command level for machine-readable results. Errors go to stderr in
the selected format. Dry runs always emit JSON and code export emits Python.

## Coding agents

Run [Pi 1.x](https://docs.pi.dev/latest/quickstart) or [OpenCode 2.x](https://opencode.ai/download)
from your project directory. The executable must be on `PATH`. Use an
`InService` real-time endpoint with a single production variant and container
that supports streaming OpenAI Chat Completions. For file and shell tools,
choose a model with tool calling enabled in the container.

```bash
hf aws pi my-coder --region us-west-2 --profile work
hf aws opencode my-coder --region us-west-2 -- run "Explain this repository"
hf aws pi my-coder --region us-west-2 -- --continue -p "Summarize the last change"
```

The launchers resolve the served model ID from the SageMaker model settings.
Use `--model` if the container serves a different ID. The context limit comes
from `SM_VLLM_MAX_MODEL_LEN` when it is set to a token count, and defaults to
8,192 tokens otherwise. Use `--context-window` and `--max-tokens` to match
your deployment. Put Pi or OpenCode arguments after `--`.

The CLI generates a short-lived bearer token from the selected AWS profile and
passes it to the harness through its environment. The AWS identity needs
`sagemaker:DescribeEndpoint`, `sagemaker:DescribeEndpointConfig`, and
`sagemaker:DescribeModel` to discover the deployment and
`sagemaker:CallWithBearerToken` and `sagemaker:InvokeEndpoint` to use it.
Relaunch after the token or its underlying AWS credentials expire. See the
[SageMaker OpenAI-compatible API guide](https://docs.aws.amazon.com/sagemaker/latest/dg/realtime-endpoints-openai-compatible.html).

Pi saves sessions in a separate profile for each AWS account, Region, and
endpoint. OpenCode uses a standalone server for the launch and retains its
usual session storage.

## Agent skill

Install the bundled [hf-aws skill](skills/hf-aws/SKILL.md) from your project
directory so agents can discover the CLI's planning, deployment, and inference
workflows.

```bash
hf aws skills install
```

The command installs the skill to `.agents/skills/hf-aws/SKILL.md`. Pass
`--global` to install it under your home directory, or `--force` to replace a
locally modified copy. Use `hf-aws skills install` with the standalone CLI.

## Telemetry

The CLI sends best-effort, unauthenticated usage events through the
[Hugging Face Hub SDK](https://huggingface.co/docs/huggingface_hub/v2.5.0/en/package_reference/utilities#huggingface_hub.utils.send_telemetry).
Events include the command, its outcome, and the CLI version. Deployment
events can also include the model task, serving runtime, and whether the
endpoint was submitted, became ready, or failed during planning, application,
or readiness checks. A model ID is included only when the deployment already
looked it up on the public Hub and confirmed it is public and ungated. Other
deployments are counted without a model ID.

Pi and OpenCode events distinguish launcher errors, unsuccessful process exits,
and interruptions. Skill installation events record the command outcome. The
SDK adds its standard runtime user agent. CLI events omit tokens, AWS account
details, endpoint names, raw arguments, prompts, installation paths, logs, and
error messages.

To turn off CLI telemetry, set `HF_AWS_DISABLE_TELEMETRY=1`. The CLI also
respects `HF_HUB_DISABLE_TELEMETRY=1`, `DO_NOT_TRACK=1`, and `HF_HUB_OFFLINE=1`.
Events are skipped when the SDK uses a custom Hub endpoint or user-agent origin.

## Development

```bash
uv sync --locked
uv run ruff check
uv run ruff format --check
uv run pytest
```

The tests use stubs for AWS and Hub API calls.
