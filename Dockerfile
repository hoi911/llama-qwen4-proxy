FROM ghcr.io/ggml-org/llama.cpp:server-cuda

# The base image entrypoint is llama-server; replace it with the proxy,
# which launches llama-server itself on LLAMA_PORT.
COPY proxy.py /app/proxy.py
ENTRYPOINT ["python3", "/app/proxy.py"]
CMD []
