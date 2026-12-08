#!/bin/sh
# "web" (default): apply database migrations, then start the website.
# Anything else is run as a command, e.g. `etf-copilot refresh` for the scheduled job.
set -e

if [ "$1" = "web" ]; then
    python /app/web/manage.py migrate --noinput
    # Answers can take ~30-60 s (several model calls), hence the long timeout.
    # Threads let one small container serve a few visitors while others wait for Azure.
    exec gunicorn etf_web.wsgi:application \
        --chdir /app/web \
        --bind "0.0.0.0:${PORT:-8000}" \
        --workers "${WEB_WORKERS:-2}" \
        --threads "${WEB_THREADS:-4}" \
        --timeout "${WEB_TIMEOUT:-180}" \
        --access-logfile - \
        --forwarded-allow-ips "*"
fi

exec "$@"
