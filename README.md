# Qwen-7B-Chat-GPTQ on Runpod Serverless

This worker uses Hugging Face Text Generation Inference (TGI) because the current vLLM serverless image in the Runpod account rejects this checkpoint's legacy `QWenLMHeadModel` architecture. The Hugging Face model card documents TGI 1.1.0+ as a compatible GPTQ route.

## Build and publish

Build and push this folder to a container registry available to Runpod:

```powershell
docker build -t <registry>/<account>/qwen-7b-chat-gptq:1.0 .
docker push <registry>/<account>/qwen-7b-chat-gptq:1.0
```

Then set the existing endpoint's container image to that image. Keep it as a queue endpoint with one GPU, `min workers = 0`, `max workers = 1`, and a short idle timeout. The model weights are about 5.9 GB, so allow a long initialization timeout. The current endpoint has no network volume; without one, a fresh worker may download the model again.

## Request format

Send either a prompt:

```json
{
  "input": {
    "prompt": "Explain how a transformer works.",
    "max_new_tokens": 160,
    "temperature": 0.7
  }
}
```

Or a chat-style message list:

```json
{
  "input": {
    "messages": [
      {"role": "system", "content": "Be concise."},
      {"role": "user", "content": "Explain how a transformer works."}
    ],
    "max_new_tokens": 160
  }
}
```

The worker returns `{ "text": "..." }`. Generation uses the ChatML format listed by the model card.
