"""One-worker turnaround from an image to a first-pass Forge asset."""
from __future__ import annotations

import base64
import fcntl
import json
import os
import subprocess
import sys
from io import BytesIO
from pathlib import Path

import httpx
from PIL import Image, ImageOps

from flux3.errors import ServerError
from flux3.stack import repo_root

STACK = "3d-prop"
CHAT = "qwen4-35b-a3b-uncensored-nvfp4-basalt"
EDIT = "flux-3-klein"
ARTIFACTS = {"reference.png", "support.png", "plan.json", "spec.json", "model.ts", "forge-blocked.json"}
_SPEC_FIELDS = (
    "suitability", "scores", "silhouette", "materials", "componentTree", "assumptions",
    "preSpecAssessment", "qualityContract", "lightingFromPhoto",
)


def forge_root() -> Path:
    root = Path(os.environ.get("FLUX3_PROP_FORGE", repo_root() / "vendor/img2threejs")).resolve()
    for script in ("stage2_spec/new_sculpt_spec.py", "stage3_build/generate_threejs_factory.py"):
        if not (root / "forge" / script).is_file():
            raise ServerError("Set FLUX3_PROP_FORGE to an img2threejs checkout", status_code=503)
    return root


def artifact_root() -> Path:
    return Path(os.environ.get("FLUX3_PROP_DIR", Path.home() / ".cache/flux3/props"))


def valid_job_id(job_id: str) -> bool:
    return (job_id.startswith("job_") and len(job_id) == 36
            and all(c in "0123456789abcdef" for c in job_id[4:]))


def _write_checkpoint(path: Path, content: bytes) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_bytes(content)
    temporary.replace(path)


def _save_image(path: Path, image: Image.Image) -> None:
    buffer = BytesIO()
    image.save(buffer, "PNG")
    _write_checkpoint(path, buffer.getvalue())


def _save_json(path: Path, data: dict) -> None:
    _write_checkpoint(path, json.dumps(data, indent=2).encode("utf-8"))


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _load_image(path: Path) -> Image.Image:
    with Image.open(path) as image:
        return image.convert("RGB")


def read_checkpoint(job_id: str) -> tuple[Image.Image, dict]:
    directory = artifact_root() / job_id
    try:
        return _load_image(directory / "reference.png"), _load_json(directory / "request.json")
    except FileNotFoundError as exc:
        raise ServerError("prop checkpoint not found", status_code=404) from exc


def _json_object(text: str) -> dict:
    text = text.rsplit("</think>", 1)[-1].strip()
    if text.startswith("```") and text.endswith("```") and "\n" in text:
        text = text.split("\n", 1)[1][:-3].strip()
    try:
        result = json.loads(text, parse_constant=lambda value: None)
    except (ValueError, RecursionError) as exc:
        raise ServerError("Qwen4 did not return a JSON object") from exc
    if not isinstance(result, dict):
        raise ServerError("Qwen4 did not return a JSON object")
    return result


def _vision(engine, instructions: str, *images: Image.Image, tokens: int) -> dict:
    stack, url = engine.chat_backend()
    if stack.id != CHAT:
        raise ServerError("3D Prop requires Qwen4")
    content = [{"type": "text", "text": instructions}]
    for image in images:
        preview = image.convert("RGB")
        preview.thumbnail((1024, 1024))
        buf = BytesIO()
        preview.save(buf, "JPEG", quality=90)
        content.append({"type": "image_url", "image_url": {
            "url": "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii"),
        }})
    with httpx.Client(timeout=httpx.Timeout(300, connect=3), trust_env=False) as client:
        response = client.post(f"{url}/v1/chat/completions", json={
            "model": CHAT, "stream": False, "max_tokens": tokens, "temperature": 0.3,
            "reasoning_effort": "none", "response_format": {"type": "json_object"},
            "messages": [{"role": "user", "content": content}],
        })
        response.raise_for_status()
    choice = response.json()["choices"][0]
    if choice.get("finish_reason") == "length":
        raise ServerError(f"Qwen4 output exceeded the {tokens:,}-token limit")
    return _json_object(choice["message"]["content"] or "")


def _switch(engine, stack: str) -> None:
    if engine.stack_id != stack or not engine.is_ready():
        engine.switch(stack)


def _forge(root: Path, output: Path, script: str, *args: str) -> None:
    run = subprocess.run(
        [sys.executable, str(root / "forge" / script), *args], cwd=output,
        capture_output=True, text=True, timeout=90, check=False,
    )
    if run.returncode:
        raise ServerError(f"Forge rejected the first pass: {(run.stderr or run.stdout)[-1400:].strip()}")


def build_prop(engine, job_id: str, image: Image.Image, note: str, *, steps: int, seed: int | None,
               stage, resume_from: str | None = None) -> dict:
    lock_path = Path(os.environ.get("FLUX3_SOURCE_GPU_LOCK", "/tmp/flux3-source-gpu.lock"))
    with lock_path.open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ServerError("GPU lock is held by another process", status_code=409) from exc
        return _build_prop(engine, job_id, image, note, steps=steps, seed=seed, stage=stage,
                           resume_from=resume_from)


def _build_prop(engine, job_id: str, image: Image.Image, note: str, *, steps: int, seed: int | None,
                stage, resume_from: str | None) -> dict:
    root = forge_root()
    output = artifact_root() / job_id
    output.mkdir(parents=True, mode=0o700, exist_ok=False)
    image = ImageOps.contain(image.convert("RGB"), (1536, 1536))
    _save_image(output / "reference.png", image)
    _save_json(output / "request.json", {"prompt": note, "steps": steps, "seed": seed})
    feedback = None
    if resume_from:
        previous = artifact_root() / resume_from
        for name in ("plan.json", "support.png", "spec.json", "model.ts"):
            if not (previous / name).is_file():
                break
            _write_checkpoint(output / name, (previous / name).read_bytes())
        blocked = previous / "forge-blocked.json"
        if blocked.is_file() and (output / "spec.json").is_file():
            feedback = _load_json(blocked)
            _save_json(output / "forge-blocked.json", feedback)

    plan_path = output / "plan.json"
    if not plan_path.is_file():
        stage("analyzing reference")
        _switch(engine, CHAT)
        _save_json(plan_path, _plan_view(engine, image, note))
    plan = _load_json(plan_path)

    support_path = output / "support.png"
    if not support_path.is_file():
        stage("rendering complementary view")
        _switch(engine, EDIT)
        edit = engine.edit(plan["edit_prompt"], [image], width=1024, height=1024, seed=seed, steps=steps)
        with Image.open(BytesIO(edit.png)) as decoded:
            _save_image(support_path, decoded.convert("RGB"))

    if not (output / "spec.json").is_file() or feedback is not None:
        stage("authoring 3D spec")
        _switch(engine, CHAT)
        _author_spec(root, output, engine, image, _load_image(support_path), plan, note, feedback)
        (output / "forge-blocked.json").unlink(missing_ok=True)

    if not (output / "model.ts").is_file():
        stage("validating Forge blockout")
        _forge(root, output, "stage3_build/generate_threejs_factory.py", "spec.json", "--out", "building.ts",
               "--blocked-report", "forge-blocked.json")
        if not (output / "building.ts").is_file():
            raise ServerError("Forge did not emit a model")
        (output / "building.ts").replace(output / "model.ts")
    return {"view": plan["view"], "output_format": "threejs", "review_status": "unreviewed_blockout",
            "artifacts": [f"/v1/jobs/{job_id}/prop/{name}" for name in sorted(ARTIFACTS) if (output / name).is_file()]}


def _plan_view(engine, image: Image.Image, note: str) -> dict:
    plan = _vision(engine, (
        'For a procedural 3D prop, plan one complementary camera view of the same object. '
        'Return JSON with string fields name, view, and edit_prompt. In edit_prompt specify the '
        'camera change and preserve shape, proportions, parts, colors and materials. Prefer the '
        'view that resolves the most uncertainty. User notes: ' + note
    ), image, tokens=700)
    if any(not isinstance(plan.get(key), str) or not plan[key].strip() for key in ("name", "view", "edit_prompt")):
        raise ServerError("Qwen4 returned an incomplete view plan")
    return {key: plan[key].strip()[:limit] for key, limit in (("name", 100), ("view", 100), ("edit_prompt", 4000))}


def _author_spec(root: Path, output: Path, engine, image: Image.Image, support: Image.Image,
                 plan: dict, note: str, feedback: dict | None = None) -> None:
    if feedback is None:
        _forge(root, output, "stage2_spec/new_sculpt_spec.py", "--image", "reference.png", "--out", "scaffold.json", "--", plan["name"])
        scaffold = _load_json(output / "scaffold.json")
    else:
        scaffold = _load_json(output / "spec.json")
        note += "\nAddress these Forge validation findings: " + json.dumps(feedback.get("cause", []))[:4000]
    scaffold["lookDevTargets"]["qualityPriority"] = "balanced"
    editable = {key: scaffold[key] for key in _SPEC_FIELDS}
    if feedback is None:
        editable["qualityContract"] = {
            key: editable["qualityContract"][key]
            for key in ("qualityBar", "definitionOfDone", "minimumSpecDepth", "visualDeltaChecks")
            if key in editable["qualityContract"]
        }
    authored = _vision(engine, (
        'Image 1 is the real reference. Image 2 is a synthetic complementary view (' + plan['view'] + '). '
        'Use it only for plausible hidden geometry. Reject contradictions with image 1 and label uncertainty. '
        'Return one compact ObjectSculptSpec JSON object. Include only fields you change. '
        'Keep notes to one sentence per field. For qualityContract, replace only subject-specific entries; '
        'do not repeat the generic pass catalog. Complete the pre-spec assessment and lighting entries. '
        'Use at most 18 components for the first blockout, merging small details into their parent. Replace the placeholder '
        'component tree with connected primitives with stable IDs, parent-relative transforms, and attachment '
        'contracts for child parts. Use full-object for reference evidence links. Give every component a '
        'colorMaterialRecipe with dominantAlbedo and secondaryAlbedo as rgba strings, materialClass, '
        'materialClassConfidence (0–1), and evidence. Use role, direction, colorTemp, intensity, and evidence '
        'for lighting entries. Describe secondary albedo, roughness and local material variation where supported. '
        'Set only scores supported by the images. Do not invent evidence, '
        'external assets, paths, custom code, or review results. User notes: ' + note + '\nEditable scaffold:\n' +
        json.dumps(editable, separators=(",", ":"))
    ), image, support, tokens=24576)
    components = authored.get("componentTree")
    if not isinstance(components, list) or not components or any(not isinstance(part, dict) for part in components):
        raise ServerError("Qwen4 did not return a component tree")
    for key in _SPEC_FIELDS:
        if key in authored and type(authored[key]) is type(scaffold[key]):
            if key == "qualityContract":
                scaffold[key] = {**scaffold[key], **authored[key]}
            else:
                scaffold[key] = authored[key]
    _save_json(output / "spec.json", scaffold)
