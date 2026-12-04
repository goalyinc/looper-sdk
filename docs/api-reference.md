# Looper SDK reference

New to Looper, or haven't set it up yet? Start with [Introduction to Looper](../../server/docs/overview.md) and the [Quickstart](../../server/docs/quickstart.md).

Every name a program imports from `looper_sdk`, by the area it works in, each with what it is. Each value is frozen and checks itself when it is made: an invalid one raises `InvalidArgument`, before anything is sent.

Generated from the docstrings of goaly-looper 0.1.0b8. Import every name from `looper_sdk`. The reference has [an overview](api-reference.md) and a page per area: [session](api-session.md), [training](api-training.md), [sampling](api-sampling.md), [checkpoints](api-checkpoints.md) and [errors](api-errors.md).

## Session

| Name | What it is |
|---|---|
| [`ServiceClient`](api-session.md#serviceclient) | A program's session with Looper, built from `ServiceClient.Config`. |
| [`DEFAULT_BASE_URL`](api-session.md#default_base_url) | The API root a `ServiceClient.Config` uses unless it names another. |

## Training

| Name | What it is |
|---|---|
| [`TrainingClient`](api-training.md#trainingclient) | A run's writer, made by `ServiceClient.create_training_client`. |
| [`RunStatus`](api-training.md#runstatus) | A run, as the service holds it now. |
| [`RunState`](api-training.md#runstate) | Where a run is. |
| [`Operation`](api-training.md#operation) | An accepted operation of a run, made by its run's client. |
| [`OperationState`](api-training.md#operationstate) | Where an operation is. |
| [`TrainingConfig`](api-training.md#trainingconfig) | What a run trains, and how much. |
| [`Lora`](api-training.md#lora) | Low-rank factors over the frozen base. |
| [`Full`](api-training.md#full) | Every parameter trains. |
| [`ModelSpec`](api-training.md#modelspec) | A saved model's identity and trainable parameters. |
| [`AdamW`](api-training.md#adamw) | AdamW over every trainable parameter: fp32 moments, bias correction counted over the run's own steps. |
| [`Muon`](api-training.md#muon) | Muon over the model's matrices, and AdamW over every other parameter, at one learning rate and one weight decay: each matrix's update is orthogonalized and scaled to AdamW's update size. |
| [`Optimizer`](api-training.md#optimizer) | Any optimizer a run may name in `TrainingConfig.optimizer`. |
| [`Datum`](api-training.md#datum) | One sequence: each token after the first is a target, predicted from the tokens before it. |
| [`CrossEntropy`](api-training.md#crossentropy) | SFT: −Σ log π_θ(y), the targets imitated. |
| [`Grpo`](api-training.md#grpo) | GRPO: each datum's reward normalized within its group, trained with PPO's clipped surrogate, and with `kl_weight` above 0 a penalty on the policy drifting from the sampler. |
| [`Dapo`](api-training.md#dapo) | DAPO: GRPO's advantages and loss with the clip's upper bound at 0.28. |
| [`Loss`](api-training.md#loss) | Any loss a `forward_backward` call may name. |
| [`ForwardBackwardResult`](api-training.md#forwardbackwardresult) | What a forward_backward counted from its request. |
| [`DatumResult`](api-training.md#datumresult) | One datum's results, in the order of the call's data. |
| [`StepResult`](api-training.md#stepresult) | Both halves of an optim_step's reduction. |
| [`PublishResult`](api-training.md#publishresult) | What a publish_weights moved. |
| [`Version`](api-training.md#version) | A run's weights after some optimizer steps. |

## Sampling

| Name | What it is |
|---|---|
| [`SamplingClient`](api-sampling.md#samplingclient) | One sampler of the program's session, made by `ServiceClient.create_sampling_client` or, for a run's own sampler, `TrainingClient.create_sampling_client`. |
| [`SamplingOperation`](api-sampling.md#samplingoperation) | Sampling that may replace a retryable failed operation. |
| [`SamplerStatus`](api-sampling.md#samplerstatus) | What the service last observed of a sampler: not proof that it is alive now. |
| [`SamplerState`](api-sampling.md#samplerstate) | Where a sampler is. |
| [`SamplerConfig`](api-sampling.md#samplerconfig) | What a sampler serves, and how much. |
| [`SamplingParams`](api-sampling.md#samplingparams) | How each completion is drawn. |
| [`SampleRequest`](api-sampling.md#samplerequest) | `n` completions of one prompt: what `SamplingClient.sample` sends. |
| [`SampleResult`](api-sampling.md#sampleresult) | A request's completions, `n` of them, and what generated them. |
| [`SampleSequence`](api-sampling.md#samplesequence) | One completion. |
| [`SamplingUsage`](api-sampling.md#samplingusage) | The tokens of a request's engine work, or of a sampler's requests summed. |
| [`FinishReason`](api-sampling.md#finishreason) | Why a completion ended: `STOP` at a stop token or the model's end of text, `LENGTH` at `max_tokens`. |

## Checkpoints

| Name | What it is |
|---|---|
| [`Checkpoint`](api-checkpoints.md#checkpoint) | A checkpoint observed at save or registry lookup time: a `StateCheckpoint` or a `WeightsCheckpoint`, which `kind` names. |
| [`StateCheckpoint`](api-checkpoints.md#statecheckpoint) | Training state, from `save_state`: the weights with the optimizer's state, which a sampler converts at launch. |
| [`WeightsCheckpoint`](api-checkpoints.md#weightscheckpoint) | The weights alone, from `save_weights` or exported from a full-parameter `StateCheckpoint`: Hugging Face safetensors, or PEFT's layout for LoRA, which a sampler loads as they are. |
| [`CheckpointState`](api-checkpoints.md#checkpointstate) | Where a checkpoint is. |
| [`DownloadResult`](api-checkpoints.md#downloadresult) | A finished download: every file complete and correct. |
| [`DownloadPlan`](api-checkpoints.md#downloadplan) | What a download found on disk before its first byte. |
| [`DownloadObserver`](api-checkpoints.md#downloadobserver) | What a download tells its caller as it goes, such as a progress bar. |

## Errors

| Name | What it is |
|---|---|
| [`ErrorCode`](api-errors.md#errorcode) | The registered codes, named as on the wire. |
| [`Category`](api-errors.md#category) | Whose failure it is: the caller's request, or the service. |
| [`LooperError`](api-errors.md#loopererror) | A failure of a `looper.v1` call. |
| [`InvalidArgument`](api-errors.md#errors-at-a-glance) | A refused value or request: a datum, an option, or a call the run cannot take. |
| [`Unauthenticated`](api-errors.md#errors-at-a-glance) | No credential, one that is not an API key, or a key the service does not know, has revoked or let expire. |
| [`SpendRefused`](api-errors.md#errors-at-a-glance) | Billing refuses resource creation or compute; retry after restoring eligibility. |
| [`PermissionDenied`](api-errors.md#errors-at-a-glance) | The caller may not make this call, such as a submit to a run another session writes. |
| [`QuotaExceeded`](api-errors.md#errors-at-a-glance) | A save over the project's stored bytes, or a run or sampler that needs more GPUs than its organization may use. |
| [`NotFound`](api-errors.md#errors-at-a-glance) | No such session, run, operation, sampler or checkpoint in the caller's organization. |
| [`IdempotencyConflict`](api-errors.md#errors-at-a-glance) | A key reused, in the same epoch of the run, with another payload. |
| [`WriterSuperseded`](api-errors.md#errors-at-a-glance) | Another session took the run over. |
| [`SessionExpired`](api-errors.md#errors-at-a-glance) | The submitting session missed its heartbeats. |
| [`DependencyFailed`](api-errors.md#errors-at-a-glance) | An operation named in `after` failed or was cancelled, so this one failed at its turn, without running. |
| [`RunRolledBack`](api-errors.md#runrolledback) | The run was restored to an earlier step. |
| [`GradientsPending`](api-errors.md#errors-at-a-glance) | A save, export or publish after a forward_backward that no optim_step follows yet: each sits at a step boundary. |
| [`VersionSuperseded`](api-errors.md#errors-at-a-glance) | A pinned version of a run's weights is no longer served. |
| [`RunSuspended`](api-errors.md#errors-at-a-glance) | The run is suspended, so it takes no work until it resumes. |
| [`Cancelled`](api-errors.md#errors-at-a-glance) | The operation's run was deleted before it ran. |
| [`RunStateLost`](api-errors.md#errors-at-a-glance) | The run's state is gone: no restore point loads. |
| [`PayloadTooLarge`](api-errors.md#errors-at-a-glance) | Over a bound of the service; a retry cannot fix it. |
| [`IncompleteAccumulation`](api-errors.md#errors-at-a-glance) | An optim_step over gradients that include a failed forward_backward. |
| [`EmptyStep`](api-errors.md#errors-at-a-glance) | An optim_step with no target of nonzero weight accumulated. |
| [`CapacityExhausted`](api-errors.md#errors-at-a-glance) | An admission limit of the service: no capacity now. |
| [`RunNotReady`](api-errors.md#errors-at-a-glance) | A call the run cannot take while it is queued, starting, resuming or recovering. |
| [`Unavailable`](api-errors.md#errors-at-a-glance) | The service cannot answer now, as during a restart or a failover. |
| [`Internal`](api-errors.md#errors-at-a-glance) | Our fault. |
| [`CheckpointNotReady`](api-errors.md#errors-at-a-glance) | A sampler's checkpoint name binds no ready checkpoint yet, only one still uploading or being exported, or a checkpoint to delete is still being exported. |
| [`QueueTimeout`](api-errors.md#errors-at-a-glance) | A sampling request waited in its sampler's queue past the service's queue deadline and was never sent to the engine. |
| [`SamplerFailed`](api-errors.md#errors-at-a-glance) | The sampler ended for good: it failed or stopped answering, the service restarted, or its run lost its trainer. |
| [`ResultExpired`](api-errors.md#errors-at-a-glance) | The computation succeeded, but its original raw result was reclaimed. |
| [`CheckpointNameTaken`](api-errors.md#errors-at-a-glance) | An export's name, `<source>-hf`, is held by a live checkpoint that is not an export of its source, or reserved by another source's export in flight. |
| [`DownloadError`](api-errors.md#errors-at-a-glance) | A download that cannot go on without the user: the directory holds something else, or a file is wrong again and again. |
| [`InsufficientSpace`](api-errors.md#errors-at-a-glance) | The disk lacks the room for the bytes still to come. |
| [`CheckpointFailed`](api-errors.md#checkpointfailed) | A save succeeded, but its checkpoint's upload did not finish, or an export did not, so it is not usable. |
| [`CreationError`](api-errors.md#creationerror) | A creation's service failure, with its recovery context. |
| [`CreationTimeout`](api-errors.md#creationtimeout) | Creation stopped waiting; the backend run may still exist. |
| [`SessionClosed`](api-errors.md#errors-at-a-glance) | A local handle is closed; retrying on that service cannot succeed. |
| [`SessionCloseTimeout`](api-errors.md#errors-at-a-glance) | Cleanup continues; another close wait on the same service may finish. |

## Where to go next

- [Session](../../server/docs/session.md): opening a session, timeouts and retries.
- [Training](../../server/docs/training.md) and [Sampling](../../server/docs/sampling.md): every call, explained with examples.
- [Checkpoint](../../server/docs/checkpoint.md): saving, sampling and downloading.
