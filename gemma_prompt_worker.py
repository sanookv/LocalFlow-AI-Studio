"""Short-lived ComfyUI core worker; exit releases CUDA memory before tela."""
import json
import os
from pathlib import Path
import sys


def main():
    config = json.load(sys.stdin)
    sys.path.insert(0, config["comfy"])
    sys.argv = [sys.argv[0]]
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    import torch
    import comfy.sd
    if not torch.cuda.is_available():
        raise RuntimeError("Gemma prompt enhancement requires the Colab CUDA GPU")
    with torch.inference_mode():
        clip = comfy.sd.load_clip([config["model"]], disable_dynamic=True)
        tokens = clip.tokenize(config["prompt"], min_length=1, skip_template=False,
                               thinking=False, system_prompt=config["system"])
        Path(config["phase"]).write_text("generating", encoding="utf-8")
        ids = clip.generate(tokens, do_sample=True, max_length=1024, temperature=.6,
                            top_k=64, top_p=.95, min_p=.05, repetition_penalty=1.05,
                            seed=42, mtp=False)
        if len(ids) >= 1024:
            raise RuntimeError("Gemma reached the output limit; shorten the input prompt and retry")
        text = clip.decode(ids)
        Path(config["result"]).write_text(json.dumps({"text": text}, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
