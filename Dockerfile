FROM ghcr.io/huggingface/text-generation-inference:1.1.0

WORKDIR /worker
RUN pip install --no-cache-dir runpod requests transformers_stream_generator==0.0.4 tiktoken einops scipy
COPY handler.py /worker/handler.py

ENV MODEL_ID=TheBloke/Qwen-7B-Chat-GPTQ \
    HF_HOME=/runpod-volume/huggingface \
    HF_HUB_ENABLE_HF_TRANSFER=0 \
    TGI_PORT=3000 \
    TGI_MAX_INPUT_LENGTH=3696 \
    TGI_MAX_TOTAL_TOKENS=4096 \
    TGI_MAX_BATCH_PREFILL_TOKENS=4096

ENTRYPOINT ["python", "/worker/handler.py"]
