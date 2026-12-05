# Qwen4 uncensored Q4 on llama.cpp

Stack ID: `qwen4-35b-a3b-uncensored-q4-llama`.

Uses DealignAI's Q4_K_M and BF16 projector from https://huggingface.co/dealignai/Qwen4-35B-A3B-UNCENSORED-GGUF at revision `7c2572d988d949e4e448cf981c156600eef85b43`. Both files are downloaded under `models/qwen4-uncensored`. Model credit: DealignAI; see its community license before redistributing.

Seppia cannot read the embedded Q5_1 Engram tensor (GGML type 7). This stack instead uses upstream llama.cpp revision `0570c970176489f4e89d9168822e1b0516a349d0` with Qwen4 support. No upstream source patches.

Build:

```sh
cmake -S vendor/llama.cpp -B vendor/llama.cpp/build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89 -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF
cmake --build vendor/llama.cpp/build --target llama-server -j 6
```

Defaults: context 262144, one slot, GPU layers 99, mmap loading, lazy mode on, CPU vision projector. Uses Q4_0 key/value cache and Flash Attention. A live synthetic test with two images and 258,571 input tokens passed in 48.81 seconds; generation was about 69 tokens/sec. GPU usage reached 24,124 MiB with only 6 MiB free. Other workloads may need more memory. No speculative decoder. Override binary with `FLUX3_CHAT_LLAMA_BIN`.

After restarting Flux3, POST `/v1/stacks/load` with `{"id":"qwen4-35b-a3b-uncensored-q4-llama"}`. Requests use `/v1/chat/completions` with the same model ID. Loading allows up to 300 seconds. Quick Ask now checks for this stack, loads it when needed, and streams responses with current-turn image support.
