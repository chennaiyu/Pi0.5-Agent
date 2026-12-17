FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MUJOCO_GL=osmesa \
    PYTHONPATH=/app/src/pi05_agent_application:/app/src/pi05_agent_benchmarks:/app/src/pi05_agent_runtime:/app/src/pi05_agent_sim

RUN apt-get update && apt-get install -y --no-install-recommends \
    libosmesa6 \
    libgl1 \
    libglib2.0-0 \
    curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir \
    mujoco \
    numpy \
    PyYAML \
    imageio \
    imageio-ffmpeg \
    Pillow

COPY pyproject.toml README.md ./
COPY src ./src
COPY scripts ./scripts
COPY configs ./configs

EXPOSE 8090

HEALTHCHECK --interval=15s --timeout=5s --start-period=5s --retries=3 \
    CMD curl -sf http://127.0.0.1:8090/health || exit 1

CMD ["python", "scripts/run_runtime_server.py", "--host", "0.0.0.0", "--port", "8090", "--backend", "stub"]
