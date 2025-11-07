# AutoResolve Production Deployment Guide

**Version:** 3.2
**Last Updated:** 2025-01-27
**Status:** ✅ Production Ready

---

## Pre-Deployment Checklist

### ✅ Critical Requirements

- [ ] **Python 3.12+** installed
- [ ] **Docker** and **docker-compose** installed
- [ ] **PostgreSQL** database available (for production)
- [ ] **FFmpeg** installed (included in Docker image)
- [ ] **DaVinci Resolve 20.2.2** installed (optional, for Resolve API features)

### 🔐 Security Configuration

#### 1. Generate Secrets

```bash
# Generate API Key (32+ characters recommended)
export API_KEY=$(python3 -c 'import secrets; print(secrets.token_urlsafe(32))')
echo "API_KEY=$API_KEY" >> .env.production

# Generate JWT Secret (48+ characters recommended)
export JWT_SECRET=$(python3 -c 'import secrets; print(secrets.token_urlsafe(48))')
echo "JWT_SECRET=$JWT_SECRET" >> .env.production
```

#### 2. Configure Environment Variables

Create `.env.production` file:

```bash
# Required in Production
AUTORESOLVE_ENV=production
API_KEY=<your-generated-api-key>
JWT_SECRET=<your-generated-jwt-secret>
DATABASE_URL=postgresql://user:password@host:5432/dbname

# Security
PYTECTOR_STRICT=true
ALLOWED_ORIGINS=https://yourdomain.com,https://www.yourdomain.com
ALLOWED_MEDIA_ROOTS=/var/media/videos,/var/media/uploads

# Application Settings
BACKEND_PORT=8000
LOG_LEVEL=INFO
EXPORT_DIR=/app/exports
TEMP_DIR=/app/temp

# Optional: Monitoring
SENTRY_DSN=https://your-sentry-dsn
METRICS_ENABLED=true
```

---

## Deployment Steps

### Option 1: Docker Compose (Recommended)

```bash
# 1. Build and start services
docker-compose -f docker-compose.production.yml --env-file .env.production up -d

# 2. Check logs
docker-compose -f docker-compose.production.yml logs -f autoresolve-backend

# 3. Verify health
curl http://localhost:8000/health
```

### Option 2: Manual Docker

```bash
# 1. Build image
docker build -t autoresolve:v3.2 --target production .

# 2. Run container
docker run -d \
  --name autoresolve-backend \
  -p 8000:8000 \
  --env-file .env.production \
  -v $(pwd)/exports:/app/exports \
  -v $(pwd)/logs:/app/logs \
  autoresolve:v3.2

# 3. Check logs
docker logs -f autoresolve-backend
```

### Option 3: Direct Python (Development/Testing)

```bash
# 1. Create virtual environment
python3.12 -m venv venv
source venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Set environment variables
export $(cat .env.production | xargs)

# 4. Run database migrations
alembic upgrade head

# 5. Start server
uvicorn backend_service_final:app --host 0.0.0.0 --port 8000
```

---

## Post-Deployment Verification

### 1. Health Check

```bash
curl http://localhost:8000/health
```

Expected response:
```json
{
  "ok": true,
  "ver": "3.2.0",
  "timestamp": "2025-01-27T...",
  "database": "healthy",
  "resolve_api": "available"
}
```

### 2. Authentication Test

```bash
# Test API key authentication
curl -H "x-api-key: YOUR_API_KEY" http://localhost:8000/api/health

# Test JWT authentication
curl -X POST http://localhost:8000/auth/login \
  -H "Content-Type: application/json" \
  -d '{"username":"admin","password":"your-password"}'
```

### 3. Database Migration Verification

```bash
# Check migration status
docker exec autoresolve-backend python3 -m alembic current

# Should show: 26609d722922 (head)
```

### 4. Frontend Configuration

The frontend needs the API key. Configure it via:

**Option A: Server-side template** (Recommended for production)
- Inject API key via server-side rendering
- Never expose in client-side JavaScript

**Option B: Environment variable** (Development only)
```bash
# Set in browser console or localStorage
localStorage.setItem('api_key', 'YOUR_API_KEY');
```

**Option C: Configuration endpoint** (Current implementation)
- Frontend checks `/api/config` on startup
- Prompts user if API key missing

---

## Monitoring & Maintenance

### Logs

```bash
# Application logs
docker logs autoresolve-backend

# Follow logs
docker logs -f autoresolve-backend

# Export logs
docker logs autoresolve-backend > logs/app.log 2>&1
```

### Database Backups

```bash
# PostgreSQL backup
pg_dump $DATABASE_URL > backup_$(date +%Y%m%d).sql

# SQLite backup (if using SQLite)
cp timeline_db/timeline.db timeline_db/backup_$(date +%Y%m%d).db
```

### Performance Monitoring

- Health endpoint: `GET /health/metrics`
- Prometheus metrics: `GET /metrics` (if enabled)
- Grafana dashboards: `http://localhost:3000` (if deployed)

---

## Troubleshooting

### Issue: "API_KEY must be set in production"

**Solution:** Set `API_KEY` environment variable before starting:
```bash
export API_KEY=$(python3 -c 'import secrets; print(secrets.token_urlsafe(32))')
```

### Issue: "Database initialization failed"

**Solution:**
1. Check `DATABASE_URL` is correct
2. Verify database is accessible
3. Check database user has CREATE TABLE permissions
4. Review logs: `docker logs autoresolve-backend`

### Issue: "Migration failed"

**Solution:**
```bash
# Check current migration state
docker exec autoresolve-backend python3 -m alembic current

# Run migrations manually
docker exec autoresolve-backend python3 -m alembic upgrade head

# If stuck, check migration file exists
docker exec autoresolve-backend ls -la alembic/versions/
```

### Issue: Frontend can't authenticate

**Solution:**
1. Check browser console for errors
2. Verify API key is set: `localStorage.getItem('api_key')`
3. Test API directly: `curl -H "x-api-key: YOUR_KEY" http://localhost:8000/api/health`
4. Check CORS settings if accessing from different domain

### Issue: WebSocket connection fails

**Solution:**
1. Verify WebSocket URL: `ws://localhost:8000/ws/status?api_key=YOUR_KEY`
2. Check authentication is working (WebSocket requires auth)
3. Review browser console for connection errors
4. Verify CORS allows WebSocket connections

---

## Rollback Procedure

### If Deployment Fails

```bash
# 1. Stop current deployment
docker-compose -f docker-compose.production.yml down

# 2. Restore previous version
docker tag autoresolve:v3.1 autoresolve:latest
docker-compose -f docker-compose.production.yml up -d

# 3. Rollback database migration (if needed)
docker exec autoresolve-backend python3 -m alembic downgrade -1
```

### Database Rollback

```bash
# Rollback last migration
alembic downgrade -1

# Rollback to specific revision
alembic downgrade <revision_id>

# Rollback all migrations (⚠️ DANGEROUS)
alembic downgrade base
```

---

## Security Best Practices

### ✅ Implemented

- ✅ Authentication required on all endpoints
- ✅ API_KEY enforced in production
- ✅ JWT token validation
- ✅ Input sanitization (Pytector)
- ✅ Path traversal prevention
- ✅ File upload validation
- ✅ Error message sanitization
- ✅ CORS protection
- ✅ Rate limiting

### 🔒 Additional Recommendations

1. **Use HTTPS in production**
   - Configure reverse proxy (Nginx/Traefik)
   - Set up SSL certificates (Let's Encrypt)

2. **Regular Security Updates**
   - Update dependencies: `pip install --upgrade -r requirements.txt`
   - Review security advisories
   - Run security scans

3. **Monitor Access Logs**
   - Review authentication failures
   - Track API usage patterns
   - Set up alerts for suspicious activity

4. **Backup Strategy**
   - Daily database backups
   - Export directory backups
   - Configuration backups

---

## Performance Tuning

### Memory Settings

For systems with <16GB RAM:
```bash
export VJEPA_MEMORY_SAFE=true
```

For systems with 32GB+ RAM:
```bash
export VJEPA_MEMORY_SAFE=false
# Increase batch sizes in conf/embeddings.ini
```

### Worker Configuration

Adjust workers in `docker-compose.production.yml`:
```yaml
command: ["uvicorn", "backend_service_final:app", "--workers", "4"]
```

Recommended: 1 worker per CPU core

---

## Support & Resources

- **Documentation:** `docs/API.md`
- **Resolve API Reference:** `RESOLVE_API_COMPLETE_VERIFIED.md`
- **Production Audit:** `PRODUCTION_READINESS_AUDIT_REPORT.md`
- **Fixes Summary:** `PRODUCTION_FIXES_COMPLETE.md`

---

**Deployment Status:** ✅ Ready for Production
**Last Verified:** 2025-01-27
