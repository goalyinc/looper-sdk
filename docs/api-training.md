# Training reference

A training run, the operations it runs, and the values a program trains with: the run's config, its optimizer, the data and loss of each `forward_backward`, and what each step returns.

Generated from the docstrings of goaly-looper 0.1.0b8. Import every name from `looper_sdk`. The reference has [an overview](api-reference.md) and a page per area: [session](api-session.md), [training](api-training.md), [sampling](api-sampling.md), [checkpoints](api-checkpoints.md) and [errors](api-errors.md).

## TrainingClient

A run's writer, made by `ServiceClient.create_training_client`.

Every submit (`forward_backward`, `optim_step`, `save_state`,
`save_weights`, `publish_weights`) returns an `Operation` once the
service has accepted it, in the order the program submitted it; its
`result()` waits for what it computed. Each submit carries a `key`, a
new UUID unless the caller names one: a resend under the same key, in
the same epoch, returns the operation already accepted instead of a
second one, and `find_operation` finds it after a lost answer.
`after` names operations this one runs only after; if one of them
fails, this one fails with `DependencyFailed` without running. A
`RunRolledBack` moves the client to the run's new epoch, whose keys
are new.

| Attribute | Description |
|---|---|
| `run_id` | The run's id. |
| `epoch` | The run's epoch as this client last saw it, which its submits carry. |

### TrainingClient.forward_backward

```python
async def forward_backward(
    data: Sequence[Datum],
    loss: Loss,
    *,
    key: str | None = None,
    after: Sequence[Operation[Any]] = (),
) -> Operation[ForwardBackwardResult]
```

Accepts a forward and backward pass over the data, whose gradients
accumulate until the next `optim_step`.

### TrainingClient.optim_step

```python
async def optim_step(
    *,
    learning_rate: float | None = None,
    key: str | None = None,
    after: Sequence[Operation[Any]] = (),
) -> Operation[StepResult]
```

Accepts an optimizer step over the accumulated gradients: the run's
optimizer, dividing by the targets, at `learning_rate` if named,
for this step alone, else at its own.

### TrainingClient.save_state

```python
async def save_state(
    name: str,
    *,
    ttl_s: int | None = None,
    key: str | None = None,
    after: Sequence[Operation[Any]] = (),
) -> Operation[StateCheckpoint]
```

Accept a save of the run's training state, its weights with its
optimizer's, at its current step; a sampler converts it at launch.
Await `result()` separately: it answers once the step is saved,
while its upload may still be going on (`wait_checkpoint`).

The name belongs to the project and replaces its previous target only
on successful completion. A wait timeout never cancels this operation.

### TrainingClient.publish_weights

```python
async def publish_weights(
    *,
    key: str | None = None,
    after: Sequence[Operation[Any]] = (),
) -> Operation[PublishResult]
```

Accepts a publish of the run's current step into the run's
sampler, which serves it from then on. It sits at a
step boundary, as a save does: `GradientsPending` with gradients
accumulated and not applied. A loop submits it with its step and
need not await it; its result names the version now served.
`SamplerFailed` if the run's sampler failed, or did not take it.

### TrainingClient.create_sampling_client

```python
async def create_sampling_client(
    *,
    max_seq_len: int,
    max_concurrent_sequences: int,
    key: str | None = None,
    timeout_s: float | None = None,
) -> SamplingClient
```

Create this run's sampler and wait until it is linked to the
run's trainer: a sampler of the session, as
`ServiceClient.create_sampling_client` makes, whose source is this
run. It serves nothing until the run's first `publish_weights`,
and then each version the run publishes. A run has one at a time;
a failed or stopped one is replaced by creating another. The
deadline and the key work as the service client's do.

### TrainingClient.save_weights

```python
async def save_weights(
    name: str,
    *,
    ttl_s: int | None = None,
    key: str | None = None,
    after: Sequence[Operation[Any]] = (),
) -> Operation[WeightsCheckpoint]
```

Accept an export of the weights alone, for sampling:
Hugging Face safetensors, or PEFT's layout for LoRA, which a sampler
loads as they are. It holds no optimizer state.

The name belongs to the project and replaces its previous target only
on successful completion. A wait timeout never cancels this operation.

### TrainingClient.find_operation

```python
async def find_operation(key: str, *, epoch: int | None = None) -> Operation[Any] | None
```

The operation the key names in the epoch, the run's current one by
default; how a submit whose answer was lost is found.

### TrainingClient.wait_until_ready

```python
async def wait_until_ready(*, timeout_s: float | None = None) -> None
```

Wait for an active run. A failed run raises its recorded error or
`RunStateLost`. A deleted run raises `Cancelled`, and a suspended
run raises `RunSuspended`. Waiting starts and resumes nothing.
Log a warning each time the organization's GPU limit or the queue
starts holding the run back, including when the reason changes.

### TrainingClient.status

```python
async def status() -> RunStatus
```

The run as the service holds it now: its state, epoch and steps.

### TrainingClient.delete

```python
async def delete() -> None
```

Deletes the run: its queued operations are cancelled, a running one
finishes, and its GPUs are released.

## RunStatus

A run, as the service holds it now.

```python
RunStatus(
    *,
    state: RunState,
    epoch: int,
    step: int,
    durable_step: int,
    waiting_reason: Literal['org_gpu_limit', 'queue'] | None = None,
)
```

| Field | Type | Default | Description |
|---|---|---|---|
| `state` | `RunState` | required | Where the run is. |
| `epoch` | `int` | required | The run's epoch; a rollback starts the next one. |
| `step` | `int` | required | Completed optimizer steps. |
| `durable_step` | `int` | required | The newest step a restore point or a state checkpoint covers. |
| `waiting_reason` | `Literal['org_gpu_limit', 'queue'] \| None` | `None` | Why a queued, recovering or resuming run has no trainer yet: "org_gpu_limit" while its organization's GPUs in use leave no room for it, "queue" while it waits its turn for GPUs, or None. |

## RunState

Where a run is.

| Member | Value |
|---|---|
| `QUEUED` | `'queued'` |
| `STARTING` | `'starting'` |
| `ACTIVE` | `'active'` |
| `RECOVERING` | `'recovering'` |
| `SUSPENDED` | `'suspended'` |
| `RESUMING` | `'resuming'` |
| `FAILED` | `'failed'` |
| `DELETED` | `'deleted'` |

## Operation

An accepted operation of a run, made by its run's client.

| Attribute | Description |
|---|---|
| `id` | The service's name for it. |
| `seq` | Its place in its run's order. |
| `key` | Its idempotency key, unique in its epoch of the run. |
| `epoch` | The run's epoch it was accepted in. |
| `kind` | `forward_backward`, `optim_step`, `save_checkpoint` (`save_state`'s), `save_weights` or `publish_weights`. |

### Operation.result

```python
async def result(*, timeout_s: float | None = None) -> T
```

What it computed, once it has run; TimeoutError once `timeout_s`
has passed, resends to an unreachable API included. `state()` reads
where it is without waiting.

### Operation.state

```python
async def state() -> OperationState
```

Where the operation is now, read without waiting.

## OperationState

Where an operation is.

| Member | Value |
|---|---|
| `QUEUED` | `'queued'` |
| `RUNNING` | `'running'` |
| `OUTCOME_UNKNOWN` | `'outcome_unknown'` |
| `SUCCEEDED` | `'succeeded'` |
| `FAILED` | `'failed'` |
| `CANCELLED` | `'cancelled'` |

## TrainingConfig

What a run trains, and how much. Looper sizes the run's
GPUs from the three sizing fields, which are fixed for its life.

```python
TrainingConfig(
    *,
    model: str | None = None,
    kind: Lora | Full,
    tokens_per_step: int,
    max_seq_len: int,
    sampled_tokens_per_step: int = 0,
    optimizer: Optimizer | None = None,
    init_checkpoint_id: str | None = None,
)
```

| Field | Type | Default | Description |
|---|---|---|---|
| `model` | `str \| None` | `None` | A catalog model by its Hugging Face name. Give exactly one of this and `init_checkpoint_id`. |
| `kind` | `Lora \| Full` | required | LoRA factors over the frozen base, or every parameter. |
| `tokens_per_step` | `int` | required | The tokens one optimizer step trains, over its forward_backward calls. A larger batch still runs, through gradient accumulation; this sets only the step time. |
| `max_seq_len` | `int` | required | The longest sequence the run trains or samples. |
| `sampled_tokens_per_step` | `int` | `0` | Unused, and 0 by default: a run's sampler is sized when `TrainingClient.create_sampling_client` creates it. |
| `optimizer` | `Optimizer \| None` | `None` | The optimizer and clipping for `optim_step`. None uses the model default or inherits the checkpoint's settings. Resuming requires the source optimizer type. |
| `init_checkpoint_id` | `str \| None` | `None` | A published state checkpoint's UUID in the session's project. Match its training kind, maximum sequence length and GPU layout. |

## Lora

Low-rank factors over the frozen base.

```python
Lora(
    *,
    rank: int = 32,
    train_attn: bool = True,
    train_mlp: bool = True,
    train_unembed: bool = True,
)
```

| Field | Type | Default | Description |
|---|---|---|---|
| `rank` | `int` | `32` | The factors' rank; their product is scaled by 32 / rank. |
| `train_attn` | `bool` | `True` | Factors on the attention projections, linear attention's included. |
| `train_mlp` | `bool` | `True` | Factors on the MLPs, and an MoE layer's experts. |
| `train_unembed` | `bool` | `True` | Factors on the LM head. |

## Full

Every parameter trains.

```python
Full()
```

## ModelSpec

A saved model's identity and trainable parameters.

```python
ModelSpec(*, model: str, kind: Lora | Full)
```

| Field | Type | Default | Description |
|---|---|---|---|
| `model` | `str` | required | The source run's catalog model name, not a resolved revision. |
| `kind` | `Lora \| Full` | required | Full parameters or the exact LoRA rank and target switches. |

## AdamW

AdamW over every trainable parameter: fp32 moments, bias correction
counted over the run's own steps.

```python
AdamW(
    *,
    learning_rate: float,
    betas: tuple[float, float] = (0.9, 0.999),
    eps: float = 1e-08,
    weight_decay: float = 0.0,
    max_grad_norm: float | None = None,
)
```

| Field | Type | Default | Description |
|---|---|---|---|
| `learning_rate` | `float` | required | The rate every step trains at, above 0. |
| `betas` | `tuple[float, float]` | `(0.9, 0.999)` | The first and second moments' decay rates, each in [0, 1). |
| `eps` | `float` | `1e-08` | Added to the second moment's root, above 0. |
| `weight_decay` | `float` | `0.0` | Decoupled weight decay, at least 0. |
| `max_grad_norm` | `float \| None` | `None` | The global gradient norm a step clips to before the update, above 0. None measures the norm without clipping. |

## Muon

Muon over the model's matrices, and AdamW over every other parameter,
at one learning rate and one weight decay: each matrix's update is
orthogonalized and scaled to AdamW's update size. Its profile names the
matrices; one that names none refuses Muon when the run is created.

```python
Muon(
    *,
    learning_rate: float,
    weight_decay: float = 0.1,
    momentum: float = 0.95,
    nesterov: bool = True,
    ns_steps: int = 5,
    betas: tuple[float, float] = (0.9, 0.95),
    eps: float = 1e-08,
    max_grad_norm: float | None = None,
)
```

| Field | Type | Default | Description |
|---|---|---|---|
| `learning_rate` | `float` | required | Both halves' rate, above 0, every step trains at. |
| `weight_decay` | `float` | `0.1` | Both halves' decoupled weight decay, at least 0. |
| `momentum` | `float` | `0.95` | The decay rate of Muon's momentum, in [0, 1). |
| `nesterov` | `bool` | `True` | Whether Muon steps along its momentum's Nesterov look-ahead rather than the momentum itself. |
| `ns_steps` | `int` | `5` | Newton–Schulz iterations orthogonalizing each update, at least 1. |
| `betas` | `tuple[float, float]` | `(0.9, 0.95)` | The AdamW half's moment decay rates, each in [0, 1). |
| `eps` | `float` | `1e-08` | Added to the AdamW half's second-moment root, above 0. |
| `max_grad_norm` | `float \| None` | `None` | The global gradient norm a step clips to before the update, above 0. None measures the norm without clipping. |

## Optimizer

Any optimizer a run may name in `TrainingConfig.optimizer`.

```python
Optimizer = looper_sdk.optimizers.AdamW | looper_sdk.optimizers.Muon
```

## Datum

One sequence: each token after the first is a target,
predicted from the tokens before it.

```python
Datum(
    *,
    tokens: Sequence[int],
    weights: Sequence[float],
    columns: Mapping[str, Sequence[float]] = {},
    datum_id: str | None = None,
    reward: float | None = None,
    group_id: str | None = None,
    group_size: int | None = None,
    temperature: float = 1.0,
)
```

| Field | Type | Default | Description |
|---|---|---|---|
| `tokens` | `Sequence[int]` | required | Token ids, `N` of them. |
| `weights` | `Sequence[float]` | required | One per token, 0 or 1: whether the term for predicting `tokens[i]` counts. `weights[0]` is 0, since nothing predicts the first token, and at least one other is 1. A weight of 0 masks its token, which is still attended as context. No loss weighs its targets, so no other weight is taken. |
| `columns` | `Mapping[str, Sequence[float]]` | `{}` | Per-token floats by name, aligned to `tokens` as `weights` is: `logprobs`, the sampler's record of each token, for `Grpo` and `Dapo`. Finite wherever the weight is 1; float32 on the wire. |
| `datum_id` | `str \| None` | `None` | Echoed in this datum's results; unique within a call. |
| `reward` | `float \| None` | `None` | The datum's score: finite, float64 on the wire. `reward`, `group_id` and `group_size` come together or not at all, on exactly the datums of a loss that compares groups, which forms their advantages from the group's rewards. |
| `group_id` | `str \| None` | `None` | The group of samples the datum is compared within. |
| `group_size` | `int \| None` | `None` | How many datums the group has, 1 or more. A group is sent whole within one call. |
| `temperature` | `float` | `1.0` | The finite, strictly positive temperature used to sample `tokens`. Omitting it uses 1.0. The trainer scores log_softmax(logits / temperature), and all datums in a single forward_backward call must use the same temperature. |

## CrossEntropy

SFT: −Σ log π_θ(y), the targets imitated. Reads no column and compares
no groups.

```python
CrossEntropy()
```

| Class attribute | Value | Description |
|---|---|---|
| `reads` | `frozenset()` | The columns its datums carry. |
| `min_group_size` | `None` | None: it compares no groups, so its datums carry no reward and no group. |

## Grpo

GRPO: each datum's reward normalized within its group, trained with
PPO's clipped surrogate, and with `kl_weight` above 0 a penalty on the
policy drifting from the sampler. `clip_high > clip_low` is DAPO's
clip-higher.

```python
Grpo(
    *,
    clip_low: float = 0.2,
    clip_high: float = 0.2,
    kl_weight: float = 0.0,
    scale_by_std: bool = True,
)
```

| Field | Type | Default | Description |
|---|---|---|---|
| `clip_low` | `float` | `0.2` | The ratio's floor, as an offset below 1: in (0, 1). |
| `clip_high` | `float` | `0.2` | The ratio's ceiling, as an offset above 1: above 0. |
| `kl_weight` | `float` | `0.0` | The penalty's weight, 0 or above: the k3 estimate of KL(π_sampler ‖ π_θ), Σ(r − 1 − log r), added to the surrogate. 0, the default, adds none. |
| `scale_by_std` | `bool` | `True` | Whether a datum's advantage, its reward less its group's mean, is divided by the group's standard deviation. False leaves it undivided, as Dr. GRPO does. |

| Class attribute | Value | Description |
|---|---|---|
| `reads` | `frozenset({'logprobs'})` | The columns its datums carry: the sampler's `logprobs`. The trainer forms the advantages, so a datum never carries them. |
| `min_group_size` | `2` | The fewest datums a group may have: a mean needs something to compare against. |

## Dapo

DAPO: GRPO's advantages and loss with the clip's upper bound at 0.28.

```python
Dapo(
    *,
    clip_low: float = 0.2,
    clip_high: float = 0.28,
    kl_weight: float = 0.0,
    scale_by_std: bool = True,
)
```

| Field | Type | Default | Description |
|---|---|---|---|
| `clip_low` | `float` | `0.2` | The ratio's floor, as an offset below 1: in (0, 1). |
| `clip_high` | `float` | `0.28` | The ratio's ceiling, as an offset above 1: above 0. |
| `kl_weight` | `float` | `0.0` | The penalty's weight, 0 or above: the k3 estimate of KL(π_sampler ‖ π_θ), Σ(r − 1 − log r), added to the surrogate. 0, the default, adds none. |
| `scale_by_std` | `bool` | `True` | Whether a datum's advantage, its reward less its group's mean, is divided by the group's standard deviation. False leaves it undivided, as Dr. GRPO does. |

| Class attribute | Value | Description |
|---|---|---|
| `reads` | `frozenset({'logprobs'})` | The columns its datums carry: the sampler's `logprobs`. The trainer forms the advantages, so a datum never carries them. |
| `min_group_size` | `2` | The fewest datums a group may have: a mean needs something to compare against. |

## Loss

Any loss a `forward_backward` call may name.

```python
Loss = looper_sdk.losses.CrossEntropy | looper_sdk.losses.Grpo | looper_sdk.losses.Dapo
```

## ForwardBackwardResult

What a forward_backward counted from its request. The loss and its
metrics come with the step.

```python
ForwardBackwardResult(
    *,
    weighted_targets: int,
    data: Sequence[DatumResult],
    num_tokens: int | None,
)
```

| Field | Type | Default | Description |
|---|---|---|---|
| `weighted_targets` | `int` | required | The targets, the tokens of weight 1. |
| `data` | `Sequence[DatumResult]` | required | One entry per datum. |
| `num_tokens` | `int \| None` | required | Every token of every datum, the work billed as trained; None in a result recorded before Looper counted it. |

## DatumResult

One datum's results, in the order of the call's data.

```python
DatumResult(*, datum_id: str | None)
```

| Field | Type | Default | Description |
|---|---|---|---|
| `datum_id` | `str \| None` | required | The datum's own, echoed. |

## StepResult

Both halves of an optim_step's reduction.

```python
StepResult(
    *,
    step: int,
    version: Version,
    loss_sum: float,
    denominator: float,
    weighted_targets: int,
    weight_sum: float,
    metrics: Mapping[str, float],
    grad_norm: float,
    clipped: bool,
    lr: float,
    num_tokens: int | None,
)
```

| Field | Type | Default | Description |
|---|---|---|---|
| `step` | `int` | required | Completed optimizer steps, this one included. |
| `version` | `Version` | required | The weights it made. |
| `loss_sum` | `float` | required | The losses accumulated since the last step, summed. |
| `denominator` | `float` | required | What the gradients were divided by. |
| `weighted_targets` | `int` | required | The targets with nonzero weight accumulated. |
| `weight_sum` | `float` | required | The targets' weights accumulated, summed; with weights of 0 or 1, the same count as `weighted_targets`. |
| `metrics` | `Mapping[str, float]` | required | The trainer's loss diagnostics and the applied RL rewards. `reward_mean` counts each rewarded datum once. `reward_group_std_mean` averages the sample standard deviations of the applied groups, and `reward_group_nonzero_std_fraction` is the share of those groups whose rewards differ. Both group metrics give each group equal weight, including groups with zero spread. A reward key is absent if its inputs are absent or incomplete. |
| `grad_norm` | `float` | required | The global gradient norm before clipping. |
| `clipped` | `bool` | required | Whether clipping scaled the gradients. |
| `lr` | `float` | required | The learning rate the step applied. |
| `num_tokens` | `int \| None` | required | The `num_tokens` of the forward_backwards whose gradients the step applied, summed; None when one of them has none. |

## PublishResult

What a publish_weights moved.

```python
PublishResult(*, version: Version, sampler_id: str)
```

| Field | Type | Default | Description |
|---|---|---|---|
| `version` | `Version` | required | The version the run's sampler now serves. |
| `sampler_id` | `str` | required | The sampler it reached. |

## Version

A run's weights after some optimizer steps.

```python
Version(*, run_id: str, epoch: int, step: int)
```

| Field | Type | Default | Description |
|---|---|---|---|
| `run_id` | `str` | required | The run that trained them. |
| `epoch` | `int` | required | The run's epoch they were made in; it counts the run's rollbacks. |
| `step` | `int` | required | The optimizer steps the run had completed. |
