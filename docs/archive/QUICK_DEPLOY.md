# Quick Deployment Guide

**For:** AutoResolve v3.2 Production Deployment
**Time:** 15-30 minutes

---

## 🚀 Quick Start (3 Steps)

### Step 1: Generate Secrets

```bash
# Generate API Key
export API_KEY=$(python3 -c 'import secrets; print(secrets.token_urlsafe(32))')

# Generate JWT Secret
export JWT_SECRET=$(python3 -c 'import secrets; print(secrets.token_urlsafe(48))')

# Save to .env file
cat > .env.production << EOF
AUTORESOLVE_ENV=production
API_KEY=$API_KEY
JWT_SECRET=$JWT_SECRET
DATABASE_URL=postgresql://user:pass@host:5432/dbname
PYTECTOR_STRICT=true
ALLOWED_ORIGINS=https://yourdomain.com
ALLOWED_MEDIA_ROOTS=/var/media/videos,/var/media/uploads
EOF
```

### Step 2: Deploy

```bash
docker-compose -f docker-compose.production.yml --env-file .env.production up -d
```

### Step 3: Verify

```bash
# Check health
curl http://localhost:8000/health

# Test authentication
curl -H "x-api-key: $API_KEY" http://localhost:8000/api/health
```

---

## ✅ Verification Checklist

- [ ] Health endpoint returns `{"ok": true}`
- [ ] Database migrations ran (check logs)
- [ ] Authentication works (test with API key)
- [ ] Frontend loads and shows server status
- [ ] WebSocket connects (check browser console)

---

## 🔧 Frontend Configuration

After deployment, configure the frontend API key:

**Option 1: Browser Console**
```javascript
localStorage.setItem('api_key', 'YOUR_API_KEY');
location.reload();
```

**Option 2: Server-Side Template** (Recommended)
Inject API key via server-side rendering (not exposed in client JS)

---

## 📚 Full Documentation

- **Complete Guide:** `DEPLOYMENT_GUIDE.md`
- **Audit Report:** `PRODUCTION_READINESS_AUDIT_REPORT.md`
- **Fixes Summary:** `PRODUCTION_FIXES_COMPLETE.md`

---

**Status:** ✅ Ready to Deploy
