# DeepGuard AI: Production Deployment & Security Guide

This guide details the security configurations, HTTPS setup, reverse proxy specifications, and environment variables for deploying DeepGuard AI into production.

---

## 1. HTTPS & TLS Termination

DeepGuard AI should always run behind an HTTPS-terminating reverse proxy (e.g. **Caddy**, **Nginx**, or **Cloudflare**).

### A. Caddy Configuration (Recommended for Automatic TLS)
Caddy automatically provisions and renews Let's Encrypt / ZeroSSL certificates:

```caddy
yourdomain.com {
    # Automatic HTTP -> HTTPS redirection enabled by default
    encode gzip zstd

    # Proxy to FastAPI Uvicorn backend
    reverse_proxy 127.0.0.1:8000 {
        # Allow large media file uploads (500MB max)
        request_body {
            max_size 520MB
        }
        # Long timeout for multi-pass video temporal analysis
        transport http {
            response_header_timeout 180s
            read_timeout 180s
        }
    }

    # HSTS & Security Headers
    header {
        Strict-Transport-Security "max-age=31536000; includeSubDomains; preload"
        X-Content-Type-Options "nosniff"
        X-Frame-Options "SAMEORIGIN"
        Referrer-Policy "strict-origin-when-cross-origin"
        Permissions-Policy "camera=(), microphone=(), geolocation=()"
    }
}
```

### B. Nginx Configuration
If deploying via Nginx:

```nginx
server {
    listen 80;
    server_name yourdomain.com;
    return 301 https://$host$request_uri;
}

server {
    listen 443 ssl http2;
    server_name yourdomain.com;

    ssl_certificate /etc/letsencrypt/live/yourdomain.com/fullchain.pem;
    ssl_certificate_key /etc/letsencrypt/live/yourdomain.com/privkey.pem;
    ssl_protocols TLSv1.2 TLSv1.3;
    ssl_ciphers HIGH:!aNULL:!MD5;

    # Security Headers
    add_header Strict-Transport-Security "max-age=31536000; includeSubDomains" always;
    add_header X-Content-Type-Options "nosniff" always;
    add_header X-Frame-Options "SAMEORIGIN" always;
    add_header Referrer-Policy "strict-origin-when-cross-origin" always;

    # Media upload size limit (matching backend MAX_VIDEO_SIZE_BYTES)
    client_max_body_size 520M;
    client_body_timeout 120s;
    proxy_read_timeout 180s;
    proxy_send_timeout 180s;

    location / {
        proxy_pass http://127.0.0.1:8000;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto $scheme;
    }
}
```

---

## 2. Environment Variables & Secret Management

DeepGuard AI does not require proprietary third-party vision API keys because its ResNet18, BiGRU, and FFT models run locally. The following environment variables configure application behavior:

| Variable | Type | Default | Description |
|:---|:---:|:---:|:---|
| `CLEANUP_TEMP_UPLOADS` | Boolean | `false` | When set to `true`, uploads in `uploads/` are automatically unlinked from disk immediately following analysis completion. Recommended for multi-tenant production. |
| `DEEPGUARD_ANALYTICS_ID` | String | `null` | Optional tracking identifier for privacy-conscious analytics (e.g. Plausible or Google Analytics 4). Requires user consent before loading. |
| `DEEPGUARD_SENTRY_DSN` | String | `null` | Optional Sentry DSN for frontend and backend production error monitoring. Raw media bytes and biometric tensors are filtered prior to transmission. |
| `AUTHENTIC_THRESHOLD` | Float | `0.380` | Composite score threshold below which media is classified as *Likely Real*. |
| `FAKE_THRESHOLD` | Float | `0.550` | Composite score threshold above which media is classified as *Possibly Fake*. |

---

## 3. Data Retention & Ephemeral Storage Strategy

In compliance with GDPR and data protection best practices:
1. **To enable zero-retention ephemeral processing:**
   Set `CLEANUP_TEMP_UPLOADS=true` in your deployment environment or update `backend/config.py`.
2. **Periodic Disk Pruning Cron:**
   For enterprise servers, configure a daily maintenance cron job to purge temporary files older than 24 hours:
   ```bash
   find /path/to/Ai-deep-fake-detection/uploads -type f -mtime +1 -delete
   ```
3. **Database Maintenance:**
   History records in `data/deepguard.db` store job IDs, filenames, and scores. Purge records older than 30 days if required:
   ```sql
   DELETE FROM jobs WHERE created_at < datetime('now', '-30 days');
   VACUUM;
   ```

---

## 4. Rate Limiting & Abuse Prevention

To prevent denial-of-service from large video uploads:
- **Nginx `limit_req_zone`:**
  ```nginx
  limit_req_zone $binary_remote_addr zone=upload_limit:10m rate=5r/m;
  location /api/v1/media {
      limit_req zone=upload_limit burst=2 nodelay;
      proxy_pass http://127.0.0.1:8000;
  }
  ```
- **Backend Enforcements:**
  - File size validation: 50MB (images), 500MB (videos).
  - Header inspection before complete processing to discard corrupted or deceptive payloads early.
  - Path traversal neutralization: Filenames are stripped to base names (`os.path.basename`) and prefixed with UUIDs.
