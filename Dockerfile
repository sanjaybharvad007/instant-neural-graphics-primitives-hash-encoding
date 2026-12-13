# Reproduces every number in the README from scratch on CPU.
#   docker build -t ingp .
#   docker run --rm -v "$PWD/results:/work/results" ingp
FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends gcc libc6-dev libgomp1 && rm -rf /var/lib/apt/lists/*
WORKDIR /work
COPY requirements.txt .
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch \
 && pip install --no-cache-dir -r requirements.txt
COPY ingp ingp
COPY kernel kernel
COPY tests tests
COPY pytest.ini .
CMD ["python", "-m", "ingp", "all"]
