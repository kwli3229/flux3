# Video and audio in chat

`POST /v1/chat/completions` accepts video on `qwen4-35b-a3b-uncensored-nvfp4-basalt` and speech audio on both that stack and `inkling-2-mini-uncensored-nvfp4-basalt`. Both work with streaming or normal replies. `/health` and `/v1/models` advertise the modalities.

User message content parts:

```json
{"type":"video_url","video_url":{"url":"data:video/mp4;base64,BASE64_DATA","max_frames":8}}
```

```json
{"type":"input_audio","input_audio":{"data":"BASE64_DATA","format":"wav"}}
```

Combine either with `{"type":"text","text":"Describe this recording."}` in the message's `content` array.

Video supports inline MP4, WebM and QuickTime. Optional `fps` is greater than zero and at most 10; `max_frames` is 4–768. Basalt samples frames and analyzes their visual content. Video soundtracks are not transcribed automatically; send audio separately when needed.

Audio supports WAV, MP3, FLAC, OGG, M4A and WebM. Flux3 transcribes speech locally with faster-whisper large-v3 on CPU (INT8), then passes the transcript to the selected chat model. This is speech understanding through text, not native acoustic/music understanding or audio generation. Recognition can make mistakes.

Limits: 40 MiB total JSON body, 24 MiB decoded per media part, at most four audio/video parts per request, and ten minutes per audio part. Only user messages accept these parts. Remote URLs and server filesystem paths are rejected.

Install speech dependencies and weights:

```sh
uv pip install --python .venv/bin/python '.[audio]'
hf download Systran/faster-whisper-large-v3 config.json model.bin preprocessor_config.json tokenizer.json vocabulary.json --revision edaa852ec7e145841d8ffdb056a99866b5f0a478 --local-dir models/whisper-large-v3
```

The official checkpoint uses approximately 3 GB on disk and is converted to INT8 at load time. CPU inference uses four threads. English, Mandarin and Cantonese are supported with automatic language detection.

`FLUX3_AUDIO_MODEL` overrides the local model path. Missing dependencies or weights return HTTP 503. Invalid media returns HTTP 400. The speech model loads lazily and CPU transcriptions are serialized. Backend reservations remain held during transcription and the ensuing response.
