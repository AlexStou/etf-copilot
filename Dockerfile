# ETF Copilot: one image for the website and for the daily data refresh job.
#
#   docker build -t etf-copilot .
#   docker run --env-file .env -p 8000:8000 etf-copilot            # website
#   docker run --env-file .env etf-copilot etf-copilot refresh     # data refresh

FROM python:3.13-slim

# uv installs exactly the versions in uv.lock, the ones the tests passed with.
COPY --from=ghcr.io/astral-sh/uv:0.11 /uv /bin/uv

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_NO_CACHE=1 \
    UV_PYTHON_DOWNLOADS=never \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    PATH="/opt/venv/bin:$PATH" \
    ETF_COPILOT_HOME=/app

WORKDIR /app

# Dependencies first, so code changes don't reinstall everything.
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --locked --no-dev --extra cloud --no-install-project

COPY src ./src
RUN uv sync --locked --no-dev --extra cloud --no-editable

COPY web ./web
COPY docker/entrypoint.sh /usr/local/bin/entrypoint.sh

# Static files (CSS/JS) are collected at build time; the key here is only for this step.
# (sed: removes Windows line endings from the start script, in case git added them.)
RUN DJANGO_DEBUG=false DJANGO_SECRET_KEY=build-only-not-secret \
    python web/manage.py collectstatic --noinput \
 && sed -i 's/\r$//' /usr/local/bin/entrypoint.sh \
 && chmod +x /usr/local/bin/entrypoint.sh \
 && useradd --create-home --uid 1000 app \
 && mkdir -p /app/data && chown -R app /app/data

USER app
EXPOSE 8000
ENTRYPOINT ["entrypoint.sh"]
CMD ["web"]
