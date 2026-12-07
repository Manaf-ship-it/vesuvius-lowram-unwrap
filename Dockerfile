# vesuvius-lowram-unwrap: CUDA runtime image (also runs on CPU, slowly).
FROM python:3.12-slim
RUN apt-get update -qq && apt-get install -y -qq --no-install-recommends git fonts-dejavu-core procps \
    && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cu124 torch==2.6.0
COPY pyproject.toml README.md LICENSE /opt/vlu/
COPY src /opt/vlu/src
RUN pip install --no-cache-dir /opt/vlu
ENV PYTHONUNBUFFERED=1 VLU_WEIGHTS=/weights HF_HOME=/weights/hf
WORKDIR /work
ENTRYPOINT ["vlu"]
