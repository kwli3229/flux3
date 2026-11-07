MODEL_ID = "flux-3-klein"
DEFAULT_PORT = 3333
DEFAULT_SIZE = "1024x1024"
DEFAULT_STEPS = 16
MIN_STEPS = 4
MAX_STEPS = 16
MIN_DIM = 64
DIM_MULTIPLE = 16
MAX_EDIT_IMAGES = 10
MAX_LORAS = 8
MAX_QUEUED_JOBS = 8
JOB_TTL_SECONDS = 3600
JOB_POLL_INTERVAL_S = 1.0
JOB_WAIT_SECONDS = 1800
HEALTH_POLL_SEC = 2.0
HEALTH_WAIT_SEC = 600.0
JPEG_QUALITY = 85

HF_PUP_ID = "AtomicChat/FLUX-3-Image-Klein-pup-Uncensored-GGUF"
HF_TE_ID = "AtomicChat/FLUX-3-Image-Klein-TE-Uncensored-GGUF"
HF_DIT_ID = "AtomicChat/FLUX-3-Image-Klein-GGUF"
HF_KLEIN_ID = "black-forest-labs/flux-3-image-klein"

PUP_GGUF = "FLUX-3-Image-Klein-pup-Uncensored-AD-Q5_K_M.gguf"
PUP_MMPROJ = "mmproj-FLUX-3-Image-Klein-pup-Uncensored-F16.gguf"
PUP_PROMPTS = "system_prompts.json"
TE_GGUF = "Qwen3-VL-4B-Instruct-Uncensored-Q8_0.gguf"
DIT_GGUF = "FLUX-3-Image-Klein-AD-Q5_K.gguf"
VAE_NAME = "ae.safetensors"
VAE_REPO_PATH = "vae/ae.safetensors"

LLAMA_REPO = "https://github.com/ggml-org/llama.cpp"
LLAMA_COMMIT = "d4c345d6c4c0396be18b5878fbf78359124a68bf"
SD_REPO = "https://github.com/leejet/stable-diffusion.cpp"
SD_COMMIT = "58bb3c1b1cd4749e94e39f537e9adfce295dcaee"

PUP_MAX_TOKENS = 3584
PUP_PRESENCE_PENALTY = 1.5
I2I_USER_SCAFFOLD = (
    "Reference images follow in order (the first image, the second image, ...).\n"
    "User request: {instruction}\n"
    "Output the caption."
)
