FROM python:3.13-slim
WORKDIR /app
ENV OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
COPY pyproject.toml requirements-reference.txt ./
COPY src ./src
COPY configs ./configs
COPY data ./data
RUN pip install --no-cache-dir -r requirements-reference.txt && pip install --no-cache-dir --no-deps -e '.[api]'
RUN useradd -m -u 10001 lab && mkdir -p /app/reports && chown lab /app/reports
USER lab
CMD ["decision-lab", "run", "--smoke", "--out", "reports/smoke"]
