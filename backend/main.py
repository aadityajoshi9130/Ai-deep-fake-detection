import os
import sys
from pathlib import Path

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

app = FastAPI(
    title="DeepGuard AI - Deepfake Detection Platform",
    description=(
        "Production-ready MVP API featuring Tri-View Evidence Fusion "
        "(Spatial, Temporal, Frequency), Explainability, and Prediction Stability Testing."
    ),
    version="1.0.0",
)

# CORS setup
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount API routers
app.include_router(upload_router, prefix="/api/v1", tags=["Media Upload"])
app.include_router(analysis_router, prefix="/api/v1", tags=["Analysis"])
app.include_router(reports_router, prefix="/api/v1", tags=["Reports"])

# Static frontend directory
FRONTEND_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "frontend")
if os.path.exists(FRONTEND_DIR):
    app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")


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
    import uvicorn
    uvicorn.run("backend.main:app", host="127.0.0.1", port=8000, reload=True)
