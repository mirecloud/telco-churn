FROM ghcr.io/astral-sh/uv:0.13.3-python3.12-trixie-slim

WORKDIR /app

# 1) Dépendances seules : cette couche reste en cache tant que uv.lock ne change pas
COPY pyproject.toml uv.lock ./

RUN 
RUN uv sync --no-dev --locked --no-install-project

# 2) Notre package : seule cette couche est reconstruite quand le code change
COPY README.md ./
COPY src/ ./src/
RUN uv sync --no-dev --locked --no-editable

COPY artifacts/ ./artifacts/

ENV PATH="/app/.venv/bin:$PATH"
USER 1000:1000

CMD ["uvicorn", "telco_churn.api:app", "--host", "0.0.0.0"]