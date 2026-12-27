# Run it against Ollama on your own computer:
#   docker run --rm --add-host=host.docker.internal:host-gateway \
#     -e LLM_BASE_URL=http://host.docker.internal:11434/v1 <image>
# On Linux, start Ollama with OLLAMA_HOST=0.0.0.0 so the container can reach it.
FROM python:3.13-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY agent.py .
# The agent runs code written by a model, so don't run it as root
RUN useradd --create-home agent && chown agent /app
USER agent
CMD ["sh", "-c", "python agent.py --setup && python agent.py"]
