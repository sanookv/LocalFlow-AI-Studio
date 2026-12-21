"""Local Gemma 4 FP8 prompt enhancement; embedded into the Colab notebook."""
import importlib.metadata
import json
from pathlib import Path
import re
import secrets
import shutil
import subprocess
import sys
import tempfile
import threading
from time import monotonic as prompt_monotonic, sleep as prompt_sleep
from uuid import uuid4
from flask import jsonify, request, session

GEMMA_MODEL_NAME = "gemma4_e4b_it_fp8_scaled.safetensors"
GEMMA_COMFY_TAG = "v0.49.0"
GEMMA_COMFY_COMMIT = "81ede5430d11d1b4020e8bf0d84fbf990896696e"


def find_gemma_model(source, models):
    for root in (Path(source), Path(models)):
        candidate = root / "text_encoders" / GEMMA_MODEL_NAME
        if candidate.is_file() and candidate.stat().st_size > 8:
            return candidate
    raise FileNotFoundError(f"ไม่พบ text_encoders/{GEMMA_MODEL_NAME} ในโฟลเดอร์โมเดลที่เลือก")


def cache_gemma_model(source, models, status):
    target = Path(models) / "text_encoders" / GEMMA_MODEL_NAME
    if source.resolve() == target.resolve():
        return target
    if target.is_file() and (target.stat().st_size, target.stat().st_mtime_ns) == (source.stat().st_size, source.stat().st_mtime_ns):
        return target
    if shutil.disk_usage(models).free < source.stat().st_size + 512 * 1024**2:
        raise RuntimeError("พื้นที่ Colab ไม่พอสำหรับสำเนา Gemma กรุณาเพิ่มพื้นที่หรือเริ่มรันไทม์ใหม่")
    status(f"คัดลอก Gemma จาก Drive ({source.stat().st_size/1e9:.1f} GB) · ครั้งต่อไปใช้สำเนาเดิม")
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(".part")
    try:
        shutil.copy2(source, partial)
        if partial.stat().st_size != source.stat().st_size:
            raise RuntimeError("คัดลอกไฟล์ Gemma ไม่ครบ กรุณาลองใหม่")
        partial.replace(target)
    finally:
        partial.unlink(missing_ok=True)
    return target


def install_gemma_runtime(root, status):
    """Install loader software in its own venv; reuse Colab's CUDA PyTorch."""
    base = Path(root) / ("prompt-gemma-" + GEMMA_COMFY_COMMIT[:12])
    base.mkdir(parents=True, exist_ok=True)
    repo, venv = base / "ComfyUI", base / "venv"
    python = venv / "bin/python"
    versions = {}
    for package in ("torch", "torchvision", "torchaudio"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            if package == "torch":
                raise RuntimeError("ไม่พบ PyTorch ในรันไทม์ กรุณาเลือก Colab GPU") from None
    signature = {"comfy": GEMMA_COMFY_COMMIT, "python": sys.version.split()[0], "torch": versions}
    ready = base / ".ready.json"
    if python.is_file() and ready.is_file():
        try:
            if json.loads(ready.read_text()) == signature:
                return repo, python, base
        except (OSError, ValueError):
            pass
    status("ติดตั้งตัวโหลด Gemma สำหรับ FP8 · เฉพาะครั้งแรก ไม่ดาวน์โหลดน้ำหนักโมเดล")
    with (base / "setup.log").open("ab") as log:
        def command(*args):
            try:
                subprocess.run([str(arg) for arg in args], check=True, stdout=log, stderr=subprocess.STDOUT, timeout=1200)
            except (subprocess.SubprocessError, OSError) as error:
                raise RuntimeError(f"ติดตั้งตัวโหลด Gemma ไม่สำเร็จ ดูรายละเอียดที่ {base / 'setup.log'}") from error
        if not (repo / ".git").is_dir():
            with tempfile.TemporaryDirectory(prefix="clone-", dir=base) as staging:
                temporary = Path(staging) / "ComfyUI"
                command("git", "clone", "--depth", "1", "--branch", GEMMA_COMFY_TAG,
                        "https://github.com/Comfy-Org/ComfyUI.git", temporary)
                temporary.rename(repo)
        revision = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
        if revision != GEMMA_COMFY_COMMIT:
            raise RuntimeError("รุ่นตัวโหลด Gemma ไม่ตรงกับ revision ที่กำหนด")
        if not python.is_file():
            command(sys.executable, "-m", "venv", "--system-site-packages", venv)
        constraints = base / "constraints.txt"
        constraints.write_text("\n".join(f"{name}=={version}" for name, version in versions.items()), encoding="utf-8")
        omit = {"torch", "torchvision", "torchaudio", "comfyui-frontend-package",
                "comfyui-workflow-templates", "comfyui-embedded-docs"}
        requirements = []
        for line in (repo / "requirements.txt").read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and re.split(r"[<>=!~\s\[]", line)[0].lower() not in omit:
                requirements.append(line)
        runtime_requirements = base / "requirements.txt"
        runtime_requirements.write_text("\n".join(requirements), encoding="utf-8")
        command(python, "-m", "pip", "install", "--disable-pip-version-check", "-c", constraints, "-r", runtime_requirements)
        command(python, "-c", f"import sys; sys.path.insert(0, {str(repo)!r}); import comfy.sd")
    ready.write_text(json.dumps(signature), encoding="utf-8")
    return repo, python, base


def prompt_enhance_instruction(mode):
    general = (
        "Rewrite the user's idea as a production-ready prompt for MiniMax-H3 via tela. "
        "Accept Thai or English. Write the visual description in English, but preserve verbatim "
        "dialogue, its language and <d>...</d> blocks exactly. Preserve subject identities, number "
        "of subjects, actions, setting and intent. Preserve every existing <Picture N>, <Video N> "
        "and <Subject N> token exactly. Only text is supplied: do not claim to inspect images or "
        "audio, invent their contents, or add spoken lines. Add specific camera and lighting "
        "details consistent with the idea. No pixel dimensions or aspect ratios. Output ONLY "
        "the final prompt, no reasoning, commentary, headings or markdown fences. "
    )
    guidance = {
        "Image": "Write a 2-4 sentence still-photography brief with composition, lens, light and texture. No camera motion or sound.",
        "T2VA": "Write 2-4 sentences for one continuous shot, with subject motion, camera movement and relevant ambience.",
        "FL2VA": "Write 2-4 sentences for motion between supplied first/last frames. Do not invent unseen frame details or introduce new reference tags.",
        "Ref2VA": "Write a concise reference-to-video prompt. Keep reference tags attached to their subjects and describe motion, continuity and ambience.",
        "Talking Avatar": "Describe a talking portrait with natural lip movements, subtle expressions and a stable background. Uploaded audio controls speech; do not invent or expand spoken content.",
    }
    return general + guidance[mode]


def validate_gemma_prompt(text, original):
    if not isinstance(text, str):
        raise RuntimeError("Gemma ไม่ได้ส่งข้อความกลับมา ข้อความเดิมยังอยู่")
    text = text.strip()
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[1].strip()
    if "<think>" in text:
        raise RuntimeError("Gemma ส่งเฉพาะส่วนคิด กรุณาปรับข้อความให้กระชับแล้วลองใหม่")
    fence = re.fullmatch(r"```[^\n]*\n([\s\S]*?)\n```", text)
    if fence:
        text = fence[1].strip()
    if not text or len(text) > 12000:
        raise RuntimeError("ข้อความจาก Gemma ว่างหรือยาวเกินที่รองรับ ข้อความเดิมยังอยู่")
    protected = re.findall(r"<(?:Picture|Video|Subject)\s+\d+>|<d>[\s\S]*?</d>", original)
    if any(token not in text for token in protected):
        raise RuntimeError("Gemma ไม่คงแท็กอ้างอิงหรือบทพูดเดิมครบ กรุณาลองใหม่")
    return text


def generate_local_prompt(source, models, root, prompt, mode, status):
    model = cache_gemma_model(find_gemma_model(source, models), models, status)
    repo, python, base = install_gemma_runtime(root, status)
    script = base / "gemma_prompt_worker.py"
    script.write_text(GEMMA_PROMPT_WORKER, encoding="utf-8")
    status("กำลังโหลด Gemma 4 E4B FP8 เข้า GPU")
    with tempfile.TemporaryDirectory(prefix="request-", dir=base) as temporary:
        temporary = Path(temporary)
        result_file, phase_file = temporary / "result.json", temporary / "phase.txt"
        config = dict(comfy=str(repo), model=str(model), prompt=prompt,
                      system=prompt_enhance_instruction(mode), result=str(result_file), phase=str(phase_file))
        log_path = base / "last-generation.log"
        with log_path.open("wb") as log:
            process = subprocess.Popen([str(python), str(script)], stdin=subprocess.PIPE,
                                       stdout=log, stderr=subprocess.STDOUT, text=True, encoding="utf-8")
            try:
                process.stdin.write(json.dumps(config, ensure_ascii=False))
                process.stdin.close()
                deadline = prompt_monotonic() + 1800
                while process.poll() is None:
                    if prompt_monotonic() > deadline:
                        raise TimeoutError("Gemma ใช้เวลานานเกิน 30 นาที กรุณาตรวจ log หรือเริ่มรันไทม์ใหม่")
                    if phase_file.is_file() and phase_file.read_text() == "generating":
                        status("Gemma กำลังปรับ Prompt บน GPU ของ Colab")
                    prompt_sleep(.5)
            finally:
                if process.poll() is None:
                    process.kill()
                process.wait()
        if process.returncode or not result_file.is_file():
            tail = log_path.read_bytes()[-6000:].decode(errors="replace")
            if "out of memory" in tail.lower() or "OutOfMemoryError" in tail:
                raise RuntimeError("หน่วยความจำ GPU ไม่พอสำหรับ Gemma กรุณาใช้ L4 หรือรันไทม์ที่มีหน่วยความจำเพิ่ม")
            raise RuntimeError(f"โหลดหรือรัน Gemma ไม่สำเร็จ ดูรายละเอียดที่ {log_path}")
        result = json.loads(result_file.read_text(encoding="utf-8"))
    return validate_gemma_prompt(result.get("text"), prompt)


def register_prompt_enhancer(app, modes, gpu_lock, source, models, root):
    tasks = {}

    @app.get("/prompt-model")
    def prompt_model():
        try:
            model = find_gemma_model(source, models)
            available, size = True, round(model.stat().st_size/1e9, 2)
        except (FileNotFoundError, OSError):
            available, size = False, None
        return jsonify(model=GEMMA_MODEL_NAME, available=available, gb=size,
                       path=str(Path(source) / "text_encoders" / GEMMA_MODEL_NAME), busy=gpu_lock.locked())

    def enhance_work(task_id, prompt, mode):
        def status(message):
            tasks[task_id] = {"state": "working", "message": message}
        try:
            text = generate_local_prompt(source, models, root, prompt, mode, status)
            tasks[task_id] = {"state": "done", "message": "ปรับ Prompt แล้ว · คืน GPU พร้อมเรนเดอร์",
                              "prompt": text, "model": GEMMA_MODEL_NAME}
        except Exception as error:
            tasks[task_id] = {"state": "error", "message": str(error)}
        finally:
            gpu_lock.release()

    @app.post("/enhance-prompt")
    def enhance_prompt():
        csrf = request.headers.get("X-CSRF-Token", "")
        if not secrets.compare_digest(csrf.encode(), session["csrf"].encode()):
            return jsonify(message="เซสชันไม่ถูกต้อง กรุณารีเฟรชหน้าแล้วลองใหม่"), 403
        if request.content_length and request.content_length > 64 * 1024:
            return jsonify(message="ข้อมูล Enhance Prompt มีขนาดเกินที่รองรับ"), 413
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return jsonify(message="กรุณาส่งข้อมูล Enhance Prompt เป็น JSON"), 400
        prompt, mode = data.get("prompt"), data.get("mode")
        if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > 12000:
            return jsonify(message="กรุณาใส่ Prompt ความยาว 1–12,000 ตัวอักษร"), 400
        if not isinstance(mode, str) or mode not in modes or mode == "Upscale":
            return jsonify(message="โหมดนี้ไม่รองรับ Enhance Prompt"), 400
        try:
            find_gemma_model(source, models)
        except (FileNotFoundError, OSError) as error:
            return jsonify(message=str(error)), 404
        if not gpu_lock.acquire(blocking=False):
            return jsonify(message="GPU กำลังสร้างผลงานหรือปรับ Prompt กรุณารอให้งานปัจจุบันเสร็จ"), 409
        task_id = uuid4().hex
        for old_id in list(tasks)[:-19]:
            if tasks[old_id]["state"] != "working":
                tasks.pop(old_id, None)
        tasks[task_id] = {"state": "working", "message": "กำลังเตรียม Gemma จาก text_encoders"}
        try:
            threading.Thread(target=enhance_work, args=(task_id, prompt, mode), daemon=True).start()
        except Exception:
            tasks.pop(task_id, None)
            gpu_lock.release()
            raise
        return jsonify(id=task_id), 202

    @app.get("/enhance-prompt/<task_id>")
    def enhance_status(task_id):
        entry = tasks.get(task_id)
        if entry is None:
            return jsonify(message="ไม่พบงานปรับ Prompt นี้ อาจเริ่มรันไทม์ใหม่แล้ว"), 404
        return jsonify(entry)
