# Sampling reference

A sampler, the requests it serves and the answers it returns.

Generated from the docstrings of goaly-looper 0.1.0b6. Import every name from `looper_sdk`. The reference has [an overview](api-reference.md) and a page per area: [session](api-session.md), [training](api-training.md), [sampling](api-sampling.md), [checkpoints](api-checkpoints.md) and [errors](api-errors.md).

## SamplingClient

One sampler of the program's session, made by
`ServiceClient.create_sampling_client` or, for a run's own sampler,
`TrainingClient.create_sampling_client`.

| Attribute | Description |
|---|---|
| `sampler_id` | The service's name for it. |
| `config` | What it was created with: its source and sizes. |
| `checkpoint_name` | What it serves, as it was created. |

### SamplingClient.status

```python
async def status() -> SamplerStatus
```

What the service last observed: not proof the sampler is alive now.

### SamplingClient.wait_until_ready

```python
async def wait_until_ready(*, timeout_s: float | None = None) -> None
```

Return once the sampler is ready: its model converted, loaded and
serving. `SamplerFailed` if it ended instead; TimeoutError once
`timeout_s` passed, which leaves it starting. While it waits for its
organization's GPU limit or for its turn for GPUs, it logs a warning
each time the reason appears or changes.

### SamplingClient.sample

```python
async def sample(
    prompt: Sequence[int],
    *,
    params: SamplingParams,
    n: int = 1,
    key: str | None = None,
    max_attempts: int = 3,
) -> SamplingOperation
```

Queue `n` completions of `prompt` and return the operation once
the service has accepted it. A request this sampler could never serve
is refused here, before anything is sent. `result()` replaces terminal
retryable failures up to `max_attempts` including this acceptance;
1 disables replacement. Each replacement can sample newer weights.

### SamplingClient.stop

```python
async def stop() -> None
```

Stop the sampler: its unfinished requests are cancelled and its
GPUs released. Completed results stay readable.

## SamplingOperation

Sampling that may replace a retryable failed operation.

| Attribute | Description |
|---|---|
| `id` | The latest accepted server operation; can change during result(). |
| `key` | Its acceptance key, which changes with its operation ID. |

### SamplingOperation.state

```python
async def state() -> OperationState
```

The latest known operation's state; initiates no replacement.

### SamplingOperation.usage

```python
async def usage() -> SamplingUsage | None
```

The latest known operation's tokens, read now: None until it
succeeded, or for one recorded before Looper counted tokens. Kept
after its result's bytes expire.

### SamplingOperation.result

```python
async def result(*, timeout_s: float | None = None) -> SampleResult
```

Wait, replacing terminal retryable failures within the attempt cap.

The timeout covers lock acquisition, backoff, submissions and all
attempts for this wait. Timeout or cancellation leaves remote work
intact; a later wait resumes without resetting the cap. Other errors
propagate unchanged. Replacements may produce different samples.

## SamplerStatus

What the service last observed of a sampler: not proof that it is
alive now.

```python
SamplerStatus(
    *,
    id: str,
    config: SamplerConfig,
    state: SamplerState,
    model: str,
    version: Version | None,
    created_at: datetime,
    error: LooperError | None = None,
    usage: SamplingUsage | None = None,
    waiting_reason: Literal['org_gpu_limit', 'queue'] | None = None,
)
```

| Field | Type | Default | Description |
|---|---|---|---|
| `id` | `str` | required | The service's name for it. |
| `config` | `SamplerConfig` | required | What it was created with. |
| `state` | `SamplerState` | required | Where it is. |
| `model` | `str` | required | The catalog model it serves, a checkpoint's base included. |
| `version` | `Version \| None` | required | The trained weights it serves, as its checkpoint recorded them when the sampler was created; None for a base reference. A run's sampler: the version its run last published to it, and None before the first. |
| `created_at` | `datetime` | required | When the service accepted it. |
| `error` | `LooperError \| None` | `None` | Why it failed, once it has; None otherwise. |
| `usage` | `SamplingUsage \| None` | `None` | Its succeeded requests' usage, summed when the status was read; None when one of them was recorded before Looper counted tokens. |
| `waiting_reason` | `Literal['org_gpu_limit', 'queue'] \| None` | `None` | Why a starting sampler has not started: "org_gpu_limit" while its organization's GPUs in use leave no room for it, "queue" while it waits its turn for GPUs, or None. A run's sampler shows None while it waits for its trainer and "queue" if it then waits for GPUs. |

## SamplerState

Where a sampler is. `failed` and `stopped` are
final: a failed sampler is never relaunched; create another.

| Member | Value |
|---|---|
| `STARTING` | `'starting'` |
| `READY` | `'ready'` |
| `FAILED` | `'failed'` |
| `STOPPING` | `'stopping'` |
| `STOPPED` | `'stopped'` |

## SamplerConfig

What a sampler serves, and how much.

```python
SamplerConfig(*, checkpoint_name: str, max_seq_len: int, max_concurrent_sequences: int)
```

| Field | Type | Default | Description |
|---|---|---|---|
| `checkpoint_name` | `str` | required | A published checkpoint of the session's project, by its name, or `base:<model>` for a catalog model's base weights. Resolved once, when the sampler is created: a later publication under the same name does not change what it serves. Or `run:<run_id>` for a run of the session, as `TrainingClient.create_sampling_client` writes it: the sampler serves each version the run publishes to it. |
| `max_seq_len` | `int` | required | The longest prompt plus completion one sample takes, in tokens. |
| `max_concurrent_sequences` | `int` | required | The sequences the sampler generates at once; a request for `n` completions takes `n` of them. |

### SamplerConfig.base_model

Property: `str \| None`.

The catalog model a `base:` reference names; None for a checkpoint.

### SamplerConfig.run_id

Property: `str \| None`.

The run a `run:` reference names; None for any other source.

## SamplingParams

How each completion is drawn.

```python
SamplingParams(
    *,
    max_tokens: int,
    temperature: float = 1.0,
    top_p: float = 1.0,
    stop_token_ids: Sequence[int] = (),
)
```

| Field | Type | Default | Description |
|---|---|---|---|
| `max_tokens` | `int` | required | The most tokens each completion generates. |
| `temperature` | `float` | `1.0` | 0 is greedy. |
| `top_p` | `float` | `1.0` | Nucleus sampling's mass, in (0, 1]. |
| `stop_token_ids` | `Sequence[int]` | `()` | Token ids that end a completion. |

## SampleRequest

`n` completions of one prompt: what `SamplingClient.sample` sends.

```python
SampleRequest(*, prompt: Sequence[int], params: SamplingParams, n: int = 1)
```

| Field | Type | Default | Description |
|---|---|---|---|
| `prompt` | `Sequence[int]` | required | Token ids, never text; at least one. |
| `params` | `SamplingParams` | required | How each completion is drawn. |
| `n` | `int` | `1` | Completions wanted; each takes one of the sampler's `max_concurrent_sequences` while it generates. |

### SampleRequest.check

```python
def check(config: SamplerConfig) -> None
```

InvalidArgument unless the sampler `config` describes can serve
it: an `n` it could never fit would wait forever.

## SampleResult

A request's completions, `n` of them, and what generated them.

```python
SampleResult(
    *,
    sequences: Sequence[SampleSequence],
    model: str,
    checkpoint_name: str,
    version: Version | None = None,
)
```

| Field | Type | Default | Description |
|---|---|---|---|
| `sequences` | `Sequence[SampleSequence]` | required | The completions, one per `n`. |
| `model` | `str` | required | The catalog model the sampler serves. |
| `checkpoint_name` | `str` | required | As the sampler was created with it. |
| `version` | `Version \| None` | `None` | The trained weights it serves; None for a base reference, and for a run's sampler, whose sequences each name their own. |

## SampleSequence

One completion.

```python
SampleSequence(
    *,
    token_ids: Sequence[int],
    logprobs: Sequence[float],
    finish_reason: FinishReason,
    cached_tokens: int = 0,
    version: Version | None = None,
)
```

| Field | Type | Default | Description |
|---|---|---|---|
| `token_ids` | `Sequence[int]` | required | The tokens generated. |
| `logprobs` | `Sequence[float]` | required | The engine's log probability of each chosen token, one per token; not a normalized distribution over candidates. |
| `finish_reason` | `FinishReason` | required | Why it ended. |
| `cached_tokens` | `int` | `0` | Prompt tokens the engine's prefix cache served. |
| `version` | `Version \| None` | `None` | The trained weights that generated it. From a run's sampler, the oldest version that generated one of its tokens: a publish during the generation lands under it. None for a base reference. |

## SamplingUsage

The tokens of a request's engine work, or of a sampler's requests
summed.

```python
SamplingUsage(
    *,
    num_prompt_tokens: int,
    num_generated_tokens: int,
    num_cached_tokens: int,
)
```

| Field | Type | Default | Description |
|---|---|---|---|
| `num_prompt_tokens` | `int` | required | The prompt's tokens, counted once per request whatever its `n`: the engine computes a prompt once and its `n` sequences share it. |
| `num_generated_tokens` | `int` | required | Every token generated, over all `n` sequences. |
| `num_cached_tokens` | `int` | required | The prompt tokens the engine's prefix cache served, the most any of the request's sequences reported; at most `num_prompt_tokens`. For `n` above 1 the engine first computes the prompt once, then reports it cached for each copy, so this can count prompt tokens that request computed. |

## FinishReason

Why a completion ended: `STOP` at a stop token or the model's end
of text, `LENGTH` at `max_tokens`.

| Member | Value |
|---|---|
| `STOP` | `'stop'` |
| `LENGTH` | `'length'` |
