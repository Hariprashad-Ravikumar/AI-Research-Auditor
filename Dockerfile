FROM python:3.12-slim
COPY --from=ghcr.io/astral-sh/uv:0.9 /uv /bin/uv
WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --all-extras --no-install-project
COPY src src
COPY data data
RUN uv sync --frozen --no-dev --all-extras && useradd -m auditor && mkdir -p /home/auditor/.cache && chown -R auditor /home/auditor
USER auditor
EXPOSE 8765
CMD ["/app/.venv/bin/research-auditor", "serve", "--host", "0.0.0.0"]
