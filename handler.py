import os
import subprocess
import time
from typing import Any

import requests
import runpod


MODEL_ID = os.getenv("MODEL_ID", "TheBloke/Qwen-7B-Chat-GPTQ")
PORT = int(os.getenv("TGI_PORT", "3000"))
BASE_URL = f"http://127.0.0.1:{PORT}"
STARTUP_TIMEOUT = int(os.getenv("TGI_STARTUP_TIMEOUT", "1800"))


def start_tgi() -> subprocess.Popen:
    command = [
        "text-generation-launcher",
        "--model-id",
        MODEL_ID,
        "--port",
        str(PORT),
        "--quantize",
        "gptq",
        "--trust-remote-code",
        "--max-input-length",
        os.getenv("TGI_MAX_INPUT_LENGTH", "3696"),
        "--max-total-tokens",
        os.getenv("TGI_MAX_TOTAL_TOKENS", "4096"),
        "--max-batch-prefill-tokens",
        os.getenv("TGI_MAX_BATCH_PREFILL_TOKENS", "4096"),
    ]
    process = subprocess.Popen(command)
    deadline = time.monotonic() + STARTUP_TIMEOUT

    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"TGI exited during startup with code {process.returncode}")
        try:
            response = requests.get(f"{BASE_URL}/health", timeout=2)
            if response.ok:
                return process
        except requests.RequestException:
            pass
        time.sleep(2)

    process.terminate()
    raise TimeoutError(f"TGI did not become healthy within {STARTUP_TIMEOUT} seconds")


def format_prompt(data: dict[str, Any]) -> str:
    newline = chr(10)
    if "prompt" in data:
        prompt = str(data["prompt"])
        if prompt.startswith("<|im_start|>"):
            return prompt
        system = data.get("system")
        prefix = f"<|im_start|>system{newline}{system}<|im_end|>{newline}" if system else ""
        return f"{prefix}<|im_start|>user{newline}{prompt}<|im_end|>{newline}<|im_start|>assistant{newline}"

    messages = data.get("messages")
    if isinstance(messages, list):
        chunks = []
        for message in messages:
            role = str(message.get("role", "user"))
            content = str(message.get("content", ""))
            chunks.append(f"<|im_start|>{role}{newline}{content}<|im_end|>")
        chunks.append(f"<|im_start|>assistant{newline}")
        return newline.join(chunks)

    raise ValueError("Input must include either 'prompt' or a 'messages' array")


def handler(job: dict[str, Any]) -> dict[str, Any]:
    data = job.get("input") or {}
    parameters = {
        "max_new_tokens": int(data.get("max_new_tokens", 256)),
        "temperature": float(data.get("temperature", 0.7)),
        "top_p": float(data.get("top_p", 0.95)),
        "top_k": int(data.get("top_k", 40)),
        "repetition_penalty": float(data.get("repetition_penalty", 1.1)),
        "do_sample": float(data.get("temperature", 0.7)) > 0,
        "return_full_text": False,
    }
    response = requests.post(
        f"{BASE_URL}/generate",
        json={"inputs": format_prompt(data), "parameters": parameters},
        timeout=1700,
    )
    response.raise_for_status()
    result = response.json()
    return {"text": result["generated_text"]}


start_tgi()
runpod.serverless.start({"handler": handler})
