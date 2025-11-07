#!/bin/bash
# Production Startup Script
# CRITICAL FIX: Validates environment and runs migrations before starting

set -e  # Exit on error

echo "🚀 Starting AutoResolve Production Server..."

# Validate environment variables
echo "📋 Validating environment variables..."
python3 /app/scripts/validate_env.py
if [ $? -ne 0 ]; then
    echo "❌ Environment validation failed. Exiting."
    exit 1
fi

# Run database migrations
echo "🗄️  Running database migrations..."
cd /app
python3 -m alembic upgrade head
if [ $? -ne 0 ]; then
    echo "⚠️  Database migration failed. Continuing anyway (may be first run)..."
fi

# Start the server
echo "✅ Starting uvicorn server..."
exec uvicorn backend_service_final:app \
     --host 0.0.0.0 \
     --port 8000 \
     --workers 4 \
     --log-level info \
     --access-log
