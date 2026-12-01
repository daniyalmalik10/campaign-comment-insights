FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# Dependencies first, so code changes do not reinstall them.
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .
RUN mkdir -p /app/output /app/data

# Runs as root on purpose: ./output is a bind mount, and a fixed non-root UID could not write to it
# on Linux hosts where the folder belongs to another user.
CMD ["python", "scripts/watch.py"]
