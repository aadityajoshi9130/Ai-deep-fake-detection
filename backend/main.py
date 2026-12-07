import os
import sys
import logging
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)

# Add project root to sys.path
PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from backend.api.upload import router as upload_router
from backend.api.analysis import router as analysis_router
from backend.api.reports import router as reports_router
from backend.api.history import router as history_router
from backend.api.status import router as status_router

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import Response, JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException
import uvicorn

app = FastAPI(
    title="DeepGuard AI - Deepfake Detection Platform",
    description=(
        "Production-ready application API featuring Tri-View Evidence Fusion "
        "(Spatial, Temporal, Frequency), Explainability, and Prediction Stability Testing."
    ),
    version="1.0.0",
)

# Security Headers Middleware
class SecurityHeadersMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        response: Response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "SAMEORIGIN"
        response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
        response.headers["Permissions-Policy"] = "camera=(), microphone=(), geolocation=()"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; "
            "script-src 'self' 'unsafe-inline' https://fonts.googleapis.com; "
            "style-src 'self' 'unsafe-inline' https://fonts.googleapis.com; "
            "font-src 'self' https://fonts.gstatic.com; "
            "img-src 'self' data: blob:; "
            "media-src 'self' data: blob:; "
            "connect-src 'self' http://127.0.0.1:8000 http://localhost:8000 ws:; "
            "frame-ancestors 'self'; "
            "base-uri 'self'; "
            "form-action 'self';"
        )
        if request.url.scheme == "https" or request.headers.get("x-forwarded-proto") == "https":
            response.headers["Strict-Transport-Security"] = "max-age=31536000; includeSubDomains"
        return response

app.add_middleware(SecurityHeadersMiddleware)

# CORS setup
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Custom 404 Exception Handler
@app.exception_handler(404)
async def custom_404_handler(request: Request, exc: StarletteHTTPException):
    if request.url.path.startswith("/api/"):
        return JSONResponse(status_code=404, content={"detail": "Not Found"})
    not_found_file = os.path.join(FRONTEND_DIR, "404.html")
    if os.path.exists(not_found_file):
        return FileResponse(not_found_file, status_code=404)
    return JSONResponse(status_code=404, content={"detail": "Page Not Found"})

# Mount API routers
API_V1_PREFIX = "/api/v1"
app.include_router(upload_router, prefix=API_V1_PREFIX, tags=["Media Upload"])
app.include_router(analysis_router, prefix=API_V1_PREFIX, tags=["Analysis"])
app.include_router(reports_router, prefix=API_V1_PREFIX, tags=["Reports"])
app.include_router(history_router, prefix=API_V1_PREFIX, tags=["History"])
app.include_router(status_router, prefix=API_V1_PREFIX, tags=["Dataset and Model Status"])

# Static directory
FRONTEND_DIR = os.path.join(PROJECT_ROOT, "frontend")
if os.path.exists(FRONTEND_DIR):
    app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")
    app.mount("/frontend", StaticFiles(directory=FRONTEND_DIR), name="frontend")


@app.get("/", tags=["Frontend"])
async def root():
    """Serve the primary HTML5 Cyber-Forensics Web Interface."""
    index_file = os.path.join(FRONTEND_DIR, "index.html")
    if os.path.exists(index_file):
        return FileResponse(index_file)
    return {
        "platform": "DeepGuard AI",
        "status": "online",
        "version": "1.0.0",
        "documentation": "/docs",
    }


@app.get("/privacy-policy", tags=["Frontend"])
@app.get("/privacy-policy.html", include_in_schema=False)
async def privacy_policy():
    """Serve the Privacy Policy page."""
    policy_file = os.path.join(FRONTEND_DIR, "privacy-policy.html")
    if os.path.exists(policy_file):
        return FileResponse(policy_file)
    return JSONResponse(status_code=404, content={"detail": "Privacy Policy Not Found"})


@app.get("/terms", tags=["Frontend"])
@app.get("/terms.html", include_in_schema=False)
async def terms_page():
    """Serve the Terms and Conditions page."""
    terms_file = os.path.join(FRONTEND_DIR, "terms.html")
    if os.path.exists(terms_file):
        return FileResponse(terms_file)
    return JSONResponse(status_code=404, content={"detail": "Terms Not Found"})


@app.get("/404", tags=["Frontend"])
@app.get("/404.html", include_in_schema=False)
async def not_found_page():
    """Serve the custom 404 page."""
    nf_file = os.path.join(FRONTEND_DIR, "404.html")
    if os.path.exists(nf_file):
        return FileResponse(nf_file, status_code=404)
    return JSONResponse(status_code=404, content={"detail": "Page Not Found"})


@app.get("/robots.txt", include_in_schema=False)
async def get_robots_txt():
    """Serve robots.txt for search engines."""
    return FileResponse(os.path.join(FRONTEND_DIR, "robots.txt"), media_type="text/plain")


@app.get("/sitemap.xml", include_in_schema=False)
async def get_sitemap_xml():
    """Serve sitemap.xml for search engines."""
    return FileResponse(os.path.join(FRONTEND_DIR, "sitemap.xml"), media_type="application/xml")


@app.get("/favicon.ico", include_in_schema=False)
async def get_favicon_ico():
    """Serve favicon.ico."""
    fav_file = os.path.join(FRONTEND_DIR, "favicon.ico")
    if os.path.exists(fav_file):
        return FileResponse(fav_file, media_type="image/x-icon")
    return JSONResponse(status_code=404, content={"detail": "Favicon Not Found"})


@app.get("/favicon.png", include_in_schema=False)
async def get_favicon_png():
    """Serve favicon.png."""
    fav_file = os.path.join(FRONTEND_DIR, "favicon.png")
    if os.path.exists(fav_file):
        return FileResponse(fav_file, media_type="image/png")
    return JSONResponse(status_code=404, content={"detail": "Favicon Not Found"})


@app.get("/apple-touch-icon.png", include_in_schema=False)
async def get_apple_touch_icon():
    """Serve apple-touch-icon.png."""
    icon_file = os.path.join(FRONTEND_DIR, "apple-touch-icon.png")
    if os.path.exists(icon_file):
        return FileResponse(icon_file, media_type="image/png")
    return JSONResponse(status_code=404, content={"detail": "Apple Touch Icon Not Found"})


@app.get("/og-preview.png", include_in_schema=False)
async def get_og_preview():
    """Serve og-preview.png."""
    img_file = os.path.join(FRONTEND_DIR, "og-preview.png")
    if os.path.exists(img_file):
        return FileResponse(img_file, media_type="image/png")
    return JSONResponse(status_code=404, content={"detail": "OG Preview Image Not Found"})


@app.get("/style.css", include_in_schema=False)
async def get_root_style():
    """Serve style.css when requested from root."""
    return FileResponse(os.path.join(FRONTEND_DIR, "style.css"), media_type="text/css")


@app.get("/app.js", include_in_schema=False)
async def get_root_script():
    """Serve app.js when requested from root."""
    return FileResponse(os.path.join(FRONTEND_DIR, "app.js"), media_type="application/javascript")


@app.get("/telemetry.js", include_in_schema=False)
async def get_root_telemetry():
    """Serve telemetry.js when requested from root."""
    return FileResponse(os.path.join(FRONTEND_DIR, "telemetry.js"), media_type="application/javascript")


@app.get("/api", tags=["General"])
async def api_info():
    return {
        "platform": "DeepGuard AI",
        "status": "online",
        "version": "1.0.0",
        "documentation": "/docs",
        "capabilities": [
            "Spatial Boundary & Texture Analysis",
            "Temporal Optical Flow & Consistency Modeling",
            "Frequency 2D FFT & Azimuthal Radial Integration",
            "Tri-View Evidence Fusion",
            "Explainability Heatmaps & Suspicious Frame Ranking",
            "Perturbation Prediction Stability Verification",
        ],
    }


@app.get("/health", tags=["General"])
async def health_check():
    return {"status": "healthy"}


if __name__ == "__main__":
    uvicorn.run(
        "backend.main:app",
        host="127.0.0.1",
        port=8000,
        reload=True,
        reload_dirs=["backend"],
        reload_excludes=["data/*", "uploads/*", "models/*", "reports/*", "*.db*", "*.pt", "*.csv", "*.mp4"],
    )
