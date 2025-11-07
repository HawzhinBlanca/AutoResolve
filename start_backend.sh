#!/bin/bash
# Start AutoResolve backend with proper configuration

# Set Python path
export PYTHONPATH=$PWD/src:$PYTHONPATH

# Environment
export AUTORESOLVE_ENV=dev

# Generate JWT secret
export JWT_SECRET=dev-test-secret-$(python3 -c 'import secrets; print(secrets.token_hex(16))')

# Set allowed media roots (only existing directories)
export ALLOWED_MEDIA_ROOTS="/Users/hawzhin/Hawedit/uploads,/Users/hawzhin/Hawedit/media,/Users/hawzhin/Hawedit/tests/fixtures"

# Start server
nohup python3 -m uvicorn backend_service_final:app --host 0.0.0.0 --port 8000 --reload > backend.log 2>&1 &

echo "Backend starting..."
sleep 3

# Check if healthy
curl -s http://localhost:8000/health | python3 -c "import sys, json; data=json.load(sys.stdin); print(f\"✅ Status: {data['status']}, Version: {data['version']}\")"
