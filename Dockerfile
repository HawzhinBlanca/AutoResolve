# AutoResolve v4.0 - Production Dockerfile
# CRITICAL FIX: Use Python 3.12 to match project requirements
FROM python:3.12-slim as base


# Install system dependencies
RUN apt-get update && apt-get install -y \
    ffmpeg \
    curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Development target
FROM base as development
COPY . .
CMD ["uvicorn", "backend_service_final:app", "--host", "0.0.0.0", "--port", "8000", "--reload"]

# Production target
FROM base as production

# Create non-root user
RUN useradd --create-home --shell /bin/bash app
USER app

# Copy application code
COPY --chown=app:app . .

# Create necessary directories
RUN mkdir -p logs exports temp artifacts/cache

# Set Python path
ENV PYTHONPATH=/app/src

# CRITICAL FIX: Validate environment variables before startup
# HIGH PRIORITY FIX: Run database migrations before starting server
COPY scripts/validate_env.py /app/scripts/validate_env.py
COPY scripts/start_production.sh /app/scripts/start_production.sh
RUN chmod +x /app/scripts/validate_env.py /app/scripts/start_production.sh

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=40s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

EXPOSE 8000

# Production server with startup script
CMD ["/app/scripts/start_production.sh"]

