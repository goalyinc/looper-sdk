# docs/

The SDK's API reference, the reference pages of
<https://looper.goaly.ai/wiki/api-reference.html>. The pages are generated
from `looper_sdk`'s docstrings, so a change belongs in a docstring, never in
a page.

| File | What it holds |
|---|---|
| `api-reference.md` | The overview: every exported name by area, with its first sentence, linked to its entry |
| `api-session.md` | `ServiceClient`: where a program connects, as whom, and how long it waits |
| `api-training.md` | `TrainingClient`, `Operation` and the states they report, and the values a program trains with: `TrainingConfig`, optimizers, `Datum`, losses and each step's results |
| `api-sampling.md` | `SamplingClient`, `SamplingOperation` and the states they report, and the values a sampler takes and returns |
| `api-checkpoints.md` | The checkpoints a run saves, and downloading their files |
| `api-errors.md` | Every exported error, at a glance and with its attributes |
