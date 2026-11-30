# Session reference

The session a program opens with Looper: where it connects, as whom, and how long it waits. Every run and sampler belongs to a session.

Generated from the docstrings of goaly-looper 0.1.0b7. Import every name from `looper_sdk`. The reference has [an overview](api-reference.md) and a page per area: [session](api-session.md), [training](api-training.md), [sampling](api-sampling.md), [checkpoints](api-checkpoints.md) and [errors](api-errors.md).

## ServiceClient

A program's session with Looper, built from `ServiceClient.Config`.

It creates the runs a program trains, each with a `TrainingClient`,
and the samplers it samples, each with a `SamplingClient`, and reads
the project's checkpoints. Everything it creates belongs to its session:
closing it, with `close()` or by leaving `async with`, retires the
session's runs and samplers, while their checkpoints stay.

### ServiceClient.Config

Where the service is, who calls it, and how long a call may take.

```python
ServiceClient.Config(
    *,
    base_url: str = 'https://api.looper.goaly.ai',
    project: str,
    display_name: str | None = None,
    api_key: str | None = None,
    request_timeout_s: float = 60.0,
    retry_timeout_s: float = 300.0,
)
```

| Field | Type | Default | Description |
|---|---|---|---|
| `base_url` | `str` | `'https://api.looper.goaly.ai'` | The API root without `/v1`: production by default, `https://dev.api.looper.goaly.ai` for dev. |
| `project` | `str` | required | The project the session opens in; its runs belong to it. |
| `display_name` | `str \| None` | `None` | A label for the session on the console: 1 to 255 ASCII letters, digits, `_` or `-`. Not unique, and fixed once the session opens. None for no label. |
| `api_key` | `str \| None` | `None` | The API key every request sends as `Authorization: Bearer`. None reads `$LOOPER_API_KEY` when the client is built; with neither, no credential is sent and `build()` raises `Unauthenticated`. Kept out of the config's repr, so a logged config never shows it. |
| `request_timeout_s` | `float` | `60.0` | One HTTP request's deadline. It must exceed the 30 s an await waits at the API. |
| `retry_timeout_s` | `float` | `300.0` | How long a call keeps resending a retryable failure, such as the API's restart, before raising it. |

### ServiceClient.Config.build

```python
async def build(runtime: ServiceClient.Runtime | None = None) -> ServiceClient
```

Opens the program's session.

### ServiceClient.Runtime

What a client is built over, besides its config.

```python
ServiceClient.Runtime(
    *,
    transport: httpx.AsyncBaseTransport | None = None,
    storage_transport: httpx.AsyncBaseTransport | None = None,
)
```

| Field | Type | Default | Description |
|---|---|---|---|
| `transport` | `httpx.AsyncBaseTransport \| None` | `None` | The HTTP transport, such as one in front of an API in the caller's process; None for httpx's own. |
| `storage_transport` | `httpx.AsyncBaseTransport \| None` | `None` | The transport that downloads take to storage's signed URLs, such as a test's storage; None for httpx's own. |

### ServiceClient.create_training_client

```python
async def create_training_client(
    config: TrainingConfig,
    *,
    key: str | None = None,
    timeout_s: float | None = None,
) -> TrainingClient
```

Create a run and wait until its training node is ready.

The optional deadline covers submission, retries and readiness. A timeout
leaves accepted backend work intact; its error identifies the creation.

### ServiceClient.create_sampling_client

```python
async def create_sampling_client(
    config: SamplerConfig,
    *,
    key: str | None = None,
    timeout_s: float | None = None,
) -> SamplingClient
```

Create a sampler and wait until it serves: its
source resolved and pinned, its GPUs started, a checkpoint converted
and its model loaded. As `create_training_client`: the deadline
covers submission, retries and readiness, and a timeout leaves the
accepted sampler starting, its error naming it; resending under the
same key answers the same sampler. A refusal, such as
`CheckpointNotReady` for a name still uploading or still being
exported, raises at once.

### ServiceClient.get_checkpoint

```python
async def get_checkpoint(checkpoint_id: str) -> Checkpoint
```

The project's checkpoint of that id, in whatever stage it is.
`NotFound` if the project has none.

### ServiceClient.wait_checkpoint

```python
async def wait_checkpoint(
    checkpoint_id: str,
    *,
    timeout_s: float | None = None,
) -> Checkpoint
```

The checkpoint once it is `READY_TO_USE`: uploaded, named and
loadable. `CheckpointFailed` once it failed, and
TimeoutError once `timeout_s` has passed; the upload goes on.

### ServiceClient.get_checkpoint_by_name

```python
async def get_checkpoint_by_name(name: str) -> Checkpoint
```

The checkpoint the project's `name` binds: the last one that
reached `READY_TO_USE` under it. `NotFound` if the
name binds none, as before the first one is ready.

### ServiceClient.list_checkpoints

```python
async def list_checkpoints(
    *,
    limit: int = 100,
    after_name: str | None = None,
) -> tuple[Checkpoint, ...]
```

The project's named checkpoints, in name order: up to `limit`,
1 to 1000, of those named after `after_name`, or from the first.
Pass the last name returned as `after_name` to read the next page.

### ServiceClient.delete_checkpoint

```python
async def delete_checkpoint(checkpoint_id: str) -> None
```

Deletes the checkpoint's name; its files are reclaimed later. An id
the project does not name deletes nothing: a `FAILED` checkpoint
holds no name, so `get_checkpoint` still reads it. A checkpoint still
being exported raises `CheckpointNotReady`: delete it once it is
`READY_TO_USE`.

### ServiceClient.download_checkpoint

```python
async def download_checkpoint(
    checkpoint_id: str,
    directory: str | os.PathLike[str],
    *,
    verify: bool = False,
    parallel: int = 8,
    observer: DownloadObserver | None = None,
) -> DownloadResult
```

Downloads a ready weights checkpoint's files into `directory`.
Run it again after a stop: it continues from the bytes on disk.
`verify` checks finished files again; `observer` follows
progress. `DownloadError` means the directory or a file needs the
user.

### ServiceClient.close

```python
async def close(*, timeout_s: float | None = 70.0) -> None
```

Closes the session. Its backend runs and samplers are retired
asynchronously.

## DEFAULT_BASE_URL

The API root a `ServiceClient.Config` uses unless it names another.

```python
DEFAULT_BASE_URL = 'https://api.looper.goaly.ai'
```
