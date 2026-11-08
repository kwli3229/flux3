from flux3.constants import HF_KLEIN_ID, JPEG_QUALITY, LLAMA_COMMIT, MODEL_ID, SD_COMMIT


def test_app_pins_and_default_stack_id():
    assert MODEL_ID == "flux-3-klein"
    assert HF_KLEIN_ID == "black-forest-labs/flux-3-image-klein"
    assert LLAMA_COMMIT == "d4c345d6c4c0396be18b5878fbf78359124a68bf"
    assert SD_COMMIT == "58bb3c1b1cd4749e94e39f537e9adfce295dcaee"
    assert JPEG_QUALITY == 85


def test_gguf_names_live_in_stack_toml():
    import flux3.constants as constants

    assert not hasattr(constants, "HF_PUP_ID")
    assert not hasattr(constants, "PUP_GGUF")
    assert not hasattr(constants, "I2I_USER_SCAFFOLD")
    assert not hasattr(constants, "PUP_MAX_TOKENS")
