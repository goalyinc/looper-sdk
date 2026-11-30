# Checkpoints reference

The checkpoints a run saves, and downloading their files. `ServiceClient` looks them up, lists, waits on and deletes them.

Generated from the docstrings of goaly-looper 0.1.0b7. Import every name from `looper_sdk`. The reference has [an overview](api-reference.md) and a page per area: [session](api-session.md), [training](api-training.md), [sampling](api-sampling.md), [checkpoints](api-checkpoints.md) and [errors](api-errors.md).

## Checkpoint

A checkpoint observed at save or registry lookup time: a
`StateCheckpoint` or a `WeightsCheckpoint`, which `kind` names.

```python
Checkpoint(
    *,
    name: str,
    expires_at: datetime | None,
    id: str,
    operation_id: str | None,
    project: str,
    principal: str,
    source_run_id: str,
    version: Version,
    model_spec: ModelSpec,
    size_bytes: int,
    created_at: datetime,
    state: CheckpointState,
    failure: str | None = None,
)
```

| Field | Type | Default | Description |
|---|---|---|---|
| `name` | `str` | required | The name it binds once `READY_TO_USE`; until then, the name its save or export asked for, which still resolves to its previous target. |
| `expires_at` | `datetime \| None` | required | Set once `READY_TO_USE`, when its TTL starts. An export takes no TTL of its own but its source's `expires_at`, copied at its first request; a retry after it failed keeps that copy. |
| `id` | `str` | required | The service's name for it, which `get_checkpoint` and `wait_checkpoint` take. |
| `operation_id` | `str \| None` | required | The save operation that made it; None for a checkpoint no save made, such as an exported one. |
| `project` | `str` | required | The project it belongs to. |
| `principal` | `str` | required | Creating session's user or service identity; an export's is its source's. |
| `source_run_id` | `str` | required | The run it was saved from. |
| `version` | `Version` | required | Exact source run, epoch and committed optimizer step. |
| `model_spec` | `ModelSpec` | required | Source run model name and exact trainable parameters. |
| `size_bytes` | `int` | required | Physical directory size, known once `READY_TO_USE`, and 0 before; aliases do not duplicate bytes. |
| `created_at` | `datetime` | required | Time of registry publication once `READY_TO_USE`; before, the time its save succeeded or, for an export, the time it was requested, or last requested again after it failed. With timezone. |
| `state` | `CheckpointState` | required | Where it is; see `CheckpointState`. |
| `failure` | `str \| None` | `None` | Why a `FAILED` checkpoint failed, for people; None otherwise. |

## StateCheckpoint

Training state, from `save_state`: the weights with the optimizer's
state, which a sampler converts at launch.

Its fields are `Checkpoint`'s.

| Class attribute | Value | Description |
|---|---|---|
| `kind` | `'state'` | `state` or `weights`: which save made it, or `weights` for an export of a state checkpoint. |

## WeightsCheckpoint

The weights alone, from `save_weights` or exported from a
full-parameter `StateCheckpoint`: Hugging Face safetensors, or PEFT's
layout for LoRA, which a sampler loads as they are. It holds no
optimizer state.

Its fields are `Checkpoint`'s.

| Class attribute | Value | Description |
|---|---|---|
| `kind` | `'weights'` | `state` or `weights`: which save made it, or `weights` for an export of a state checkpoint. |

## CheckpointState

Where a checkpoint is. A save succeeds once its step is
on the run's disk, and its checkpoint is `UPLOADING`; only a
`READY_TO_USE` one is uploaded, named and loadable.

| Member | Value |
|---|---|
| `UPLOADING` | `'uploading'` |
| `READY_TO_USE` | `'ready_to_use'` |
| `FAILED` | `'failed'` |

## DownloadResult

A finished download: every file complete and correct.

```python
DownloadResult(*, directory: Path, files: int, size_bytes: int)
```

| Field | Type | Default | Description |
|---|---|---|---|
| `directory` | `Path` | required | Where the files are, as a model directory. |
| `files` | `int` | required | How many files the checkpoint has. |
| `size_bytes` | `int` | required | The checkpoint's bytes, all on disk. |

## DownloadPlan

What a download found on disk before its first byte.

```python
DownloadPlan(*, files: int, size_bytes: int, on_disk_bytes: int)
```

| Field | Type | Default | Description |
|---|---|---|---|
| `files` | `int` | required | The checkpoint's files. |
| `size_bytes` | `int` | required | The checkpoint's bytes. |
| `on_disk_bytes` | `int` | required | Bytes already on disk, finished or partial, which the download keeps. |

## DownloadObserver

What a download tells its caller as it goes, such as a progress bar.
None of its methods ever receives a URL.

### DownloadObserver.started

```python
def started(plan: DownloadPlan) -> None
```

Once, before the first byte: what is to come and what is on disk.

### DownloadObserver.advanced

```python
def advanced(size_bytes: int) -> None
```

Bytes written; negative when a file starts again from byte 0.

### DownloadObserver.finished

```python
def finished(path: str) -> None
```

A file is complete and correct, with its final name.

### DownloadObserver.notice

```python
def notice(message: str) -> None
```

A message for people: a lost connection, a file downloaded again.
