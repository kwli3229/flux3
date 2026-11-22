# Shot source packages

Comfy video jobs persist an immutable `source_id` alongside `checkpoint_id` in
successful results. Source packages are stored outside Git at
`$FLUX3_SOURCE_DIR` (default `~/.cache/flux3/sources`). Each package records the
exact generated workflow, uploaded input bytes with SHA-256 hashes, runtime
metadata, and a hash/link to the original MP4. Shared model weights and custom
nodes are referenced by stack/runtime identity and are never copied per render.

Replay is deliberately validation-first:

```python
from flux3.source import replay_source
manifest = replay_source("src_<32 hex characters>")
```

This restores and validates every recorded input and raises a missing/mismatch
error rather than substituting another file. Reproducible inputs do not imply
bit-identical output: hardware, runtime and video encoding can differ.
