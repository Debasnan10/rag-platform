# =============================================================================
# RAG Platform — Dockerfile
# =============================================================================
# Multi-stage reasoning:
#   We use python:3.11-slim (minimal Debian) to keep the image small.
#   We copy requirements.txt first so Docker can cache the pip install layer —
#   if only your Python code changes (not requirements), the pip install step
#   is skipped on rebuild, making rebuilds much faster.
# =============================================================================

FROM python:3.11-slim

# Set working directory inside the container
WORKDIR /app

# Install system-level dependencies (curl for healthchecks)
RUN apt-get update \
    && apt-get install -y --no-install-recommends curl \
    && rm -rf /var/lib/apt/lists/*

# ── Layer 1: install Python dependencies (cached unless requirements.txt changes)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# ── Layer 2: copy application source code
COPY . .

# Create a non-root user for security best practice
RUN useradd -m -u 1000 appuser && chown -R appuser:appuser /app
USER appuser

# Port the FastAPI app listens on (must match docker-compose.yml and settings)
EXPOSE 8000

# Default command: start the FastAPI app with Uvicorn
# --reload is fine for development; remove for production
CMD ["uvicorn", "app.api.main:app", "--host", "0.0.0.0", "--port", "8000", "--reload"]
