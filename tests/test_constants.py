from flux3.constants import (
    HF_DIT_ID,
    HF_PUP_ID,
    HF_TE_ID,
    JPEG_QUALITY,
    LLAMA_COMMIT,
    PUP_GGUF,
    SD_COMMIT,
    TE_GGUF,
)


def test_gguf_repos_and_pins():
    assert HF_PUP_ID == "AtomicChat/FLUX-3-Image-Klein-pup-Uncensored-GGUF"
    assert HF_TE_ID == "AtomicChat/FLUX-3-Image-Klein-TE-Uncensored-GGUF"
    assert HF_DIT_ID == "AtomicChat/FLUX-3-Image-Klein-GGUF"
    assert PUP_GGUF == "FLUX-3-Image-Klein-pup-Uncensored-AD-Q5_K_M.gguf"
    assert TE_GGUF == "Qwen3-VL-4B-Instruct-Uncensored-Q8_0.gguf"
    assert LLAMA_COMMIT == "d4c345d6c4c0396be18b5878fbf78359124a68bf"
    assert SD_COMMIT == "58bb3c1b1cd4749e94e39f537e9adfce295dcaee"
    assert JPEG_QUALITY == 85
