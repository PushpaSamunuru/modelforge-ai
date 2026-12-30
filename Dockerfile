FROM python:3.11-slim
WORKDIR /app
COPY pyproject.toml ./
COPY modelforge ./modelforge
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.5.1 && \
    pip install --no-cache-dir .
COPY configs ./configs
ENTRYPOINT ["python", "-m", "modelforge"]
CMD ["--help"]
