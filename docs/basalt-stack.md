# Qwen4 on Basalt RTX40

The Qwen4 stack is now `qwen4-35b-a3b-uncensored-nvfp4-basalt` (`text-basalt`), replacing the old Q4 llama.cpp stack. Update API clients using the old model ID. Studio Ask and prop generation use the new ID.

It uses Basalt-RTX40-v0.3.2, the Shockem Qwen4-35B-A3B-Uncensored NVFP4 pack, INT8 KV, CPU vision and a 786,432-token context. The pack includes the vision projector. Flux3 supervises the backend on a private localhost port, waits for loaded health, and stops it when switching stacks. Explicit chat requests auto-switch when idle.

Required local assets:

- `vendor/basalt-rtx40`: checkout of FahadAlAlawi/basalt-RTX40 at `Basalt-RTX40-v0.3.2`, including its Python server environment at `.venv/bin/python`.
- `vendor/basalt-rtx40-dist/basalt-rtx40-v0.3.2-linux-x64`: upstream Linux binary distribution including `bin/basalt`, `bin/basalt-vision` and `data/profiles/qwen4exp-40x256.prof`.
- `models/qwen4-uncensored/Qwen4-35B-A3B-Uncensored-NVFP4.basalt` from `Shockem/Qwen4-35B-A3B-Uncensored-NVFP4-Basalt`.

`FLUX3_BASALT_ROOT` and `FLUX3_BASALT_DIST` override the engine directories. Assets are local and are not downloaded automatically. Configuration is generated in the engine checkout's `.flux3-logs/flux3-basalt.json`. Keep the old GGUF files if rollback is needed.

Start with:

```sh
FLUX3_STACK=qwen4-35b-a3b-uncensored-nvfp4-basalt ./start.sh start
```

Capacity check on this RTX 4090: a 785,962-token repetitive prompt completed without OOM in 95.5 seconds, with ~23,007 MiB GPU usage and ~54 GiB total system RAM usage. This verifies one request with short output, not retrieval quality, long output, or concurrent capacity. The elastic KV pool trades GPU expert residency for longer contexts.
