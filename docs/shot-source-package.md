# Shot source packages

Successful Comfy video jobs return a `source_id` alongside `checkpoint_id`.
Packages live under `$FLUX3_SOURCE_DIR` (default `~/.cache/flux3/sources`). They
contain the generated workflow with resolved seeds, the exact PNG bytes sent to
Comfy, the checkpoint ID when available, and the original render MP4 with its
SHA-256 digest. The job video download can add export metadata to the MP4.
Model weights remain in shared storage.

## Replay a shot

Start a local Comfy worker using the same stack and runtime as the original
shot. Set `FLUX3_COMFY_ROOT` and, if applicable, `FLUX3_COMFY_PYTHON` to match
that worker. Set `FLUX3_SOURCE_DIR` to the directory containing the package.
Use the Comfy worker port in the following example.

```bash
export COMFY_URL=http://127.0.0.1:8188
export SOURCE_ID=src_REPLACE_WITH_THE_JOB_SOURCE_ID
python - <<'PY'
import os

import httpx
from flux3.comfy_client import ComfyClient
from flux3.stack import load_stack

url = os.environ["COMFY_URL"]
stack = load_stack("10eros-max-turbo-beta7")
with httpx.Client(base_url=url, timeout=30, trust_env=False) as http:
    client = ComfyClient(url, stack, http=http)
    prompt_id = client.replay_submission(os.environ["SOURCE_ID"])
    print(f"{url}/history/{prompt_id}")
PY
```

The returned prompt ID identifies the queued replay. Poll the printed history
URL until execution finishes, then read the MP4 from the final video output in
that history entry. Replay restores the packaged inputs even after the original
Comfy uploads have been deleted. It rewrites only string-valued `LoadImage`
input filenames and preserves graph links.

Before uploading, replay verifies the saved workflow, inputs, and original MP4
hashes. It compares the stack ID and SHA-256 identities of files resolved by
local Comfy for the generated 10Eros graph, including selected LoRAs and the
adjacent diffusion quantization sidecar when present. It also compares Comfy and
selected Python package versions and fingerprints the installed Comfy and
custom-node Python source. A process caches file digests by file identity and
stat metadata to avoid repeatedly hashing unchanged weights. Replay rejects
older packages that lack verifiable dependency records. Use
`flux3.source.replay_source(source_id)` to inspect or restore those packages.

Replay assumes a locally managed worker using the inspected installation and
stable files throughout the run. It fingerprints selected runtime packages and
Python code rather than the entire environment. Reproducible inputs do not
guarantee byte-identical video.
