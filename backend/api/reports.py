import json
from datetime import datetime, timezone
from fastapi import APIRouter, HTTPException
from fastapi.responses import HTMLResponse, Response
from backend.job_store import job_store
from backend.schemas.analysis import JobStatus

router = APIRouter()


@router.get("/reports/{job_id}/download")
async def download_report_json(job_id: str):
    """Download full forensic audit report in JSON format."""
    job = job_store.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")

    if job["status"] != JobStatus.COMPLETED and job["status"] != "completed":
        raise HTTPException(status_code=400, detail="Cannot export report: Job not completed yet.")

    result_data = job.get("result", {})
    # Omit large base64 visual assets from standard JSON export
    clean_export = {k: v for k, v in result_data.items() if k not in ["visualizations", "vis_assets"]}
    report_json = json.dumps(clean_export, indent=2)

    headers = {
        "Content-Disposition": f'attachment; filename="DeepGuard_Report_{job_id}.json"'
    }
    return Response(content=report_json, media_type="application/json", headers=headers)


@router.get("/reports/{job_id}/html", response_class=HTMLResponse)
async def generate_printable_report_html(job_id: str):
    """Generate a clean, printable HTML forensic report suitable for saving as PDF."""
    job = job_store.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")

    if job["status"] != JobStatus.COMPLETED and job["status"] != "completed":
        raise HTTPException(status_code=400, detail="Cannot export report: Job not completed yet.")

    result = job.get("result", {})
    filename = job.get("filename", "media_file")
    media_type = job.get("media_type", "image").capitalize()
    verdict = result.get("prediction", "Inconclusive")
    confidence_str = result.get("confidence_percentage", "N/A")
    raw_score = result.get("raw_score", "N/A")
    summary = result.get("summary_explanation", "No summary available.")
    what_this_means = result.get("what_this_means", "Estimated forensic cues.")
    checks = result.get("checks", {})
    stability = result.get("stability", {})
    stability_status = stability.get("status", "Not evaluated")
    stability_expl = stability.get("explanation", "")
    date_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    # Format checks table rows
    checks_rows_html = ""
    for key, check in checks.items():
        score_display = f"{check['score']:.2f}" if check.get("score") is not None else "N/A"
        checks_rows_html += f"""
        <tr>
            <td style="padding: 10px 14px; border-bottom: 1px solid #e2e8f0; font-weight: 600;">{check.get('name', key.capitalize())}</td>
            <td style="padding: 10px 14px; border-bottom: 1px solid #e2e8f0;">{check.get('status', 'Nominal')}</td>
            <td style="padding: 10px 14px; border-bottom: 1px solid #e2e8f0; font-family: monospace;">{score_display}</td>
            <td style="padding: 10px 14px; border-bottom: 1px solid #e2e8f0; color: #475569; font-size: 13px;">{check.get('summary', '')}</td>
        </tr>
        """

    html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <title>DeepGuard AI — Forensic Report ({job_id})</title>
    <style>
        body {{
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
            color: #0f172a;
            line-height: 1.6;
            margin: 40px auto;
            max-width: 800px;
            padding: 0 20px;
        }}
        .header {{
            border-bottom: 2px solid #0f172a;
            padding-bottom: 16px;
            margin-bottom: 24px;
            display: flex;
            justify-content: space-between;
            align-items: flex-end;
        }}
        .brand-title {{
            font-size: 24px;
            font-weight: 800;
            letter-spacing: -0.02em;
        }}
        .brand-sub {{
            font-size: 12px;
            color: #64748b;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            margin-top: 2px;
        }}
        .meta-table, .checks-table {{
            width: 100%;
            border-collapse: collapse;
            margin-bottom: 24px;
        }}
        .meta-table td {{
            padding: 6px 12px;
            font-size: 14px;
        }}
        .meta-label {{
            color: #64748b;
            font-weight: 600;
            width: 28%;
        }}
        .meta-val {{
            font-weight: 500;
        }}
        .section-title {{
            font-size: 16px;
            font-weight: 700;
            color: #0f172a;
            border-bottom: 1px solid #cbd5e1;
            padding-bottom: 6px;
            margin-top: 28px;
            margin-bottom: 14px;
            text-transform: uppercase;
            letter-spacing: 0.05em;
        }}
        .verdict-box {{
            background: #f8fafc;
            border: 1px solid #cbd5e1;
            border-radius: 8px;
            padding: 18px 24px;
            margin-bottom: 24px;
        }}
        .verdict-val {{
            font-size: 26px;
            font-weight: 800;
            color: #0f172a;
        }}
        .verdict-sub {{
            font-size: 14px;
            color: #475569;
            margin-top: 4px;
        }}
        .disclaimer-box {{
            background: #fffbeb;
            border: 1px solid #fde68a;
            color: #92400e;
            padding: 12px 18px;
            border-radius: 6px;
            font-size: 13px;
            margin-top: 32px;
        }}
        @media print {{
            body {{ margin: 0; padding: 0; }}
            .no-print {{ display: none; }}
        }}
    </style>
</head>
<body>
    <div class="no-print" style="margin-bottom: 20px; text-align: right;">
        <button onclick="window.print()" style="background:#0f172a; color:#fff; border:none; padding:8px 18px; border-radius:6px; font-weight:600; cursor:pointer;">
            Print / Save as PDF
        </button>
    </div>

    <div class="header">
        <div>
            <div class="brand-title">DEEPGUARD AI</div>
            <div class="brand-sub">Forensic Analysis Report</div>
        </div>
        <div style="text-align: right; font-size: 13px; color: #64748b;">
            Report ID: <strong>{job_id}</strong><br>
            Generated: {date_str}
        </div>
    </div>

    <div class="section-title">File Information</div>
    <table class="meta-table">
        <tr>
            <td class="meta-label">File Name:</td>
            <td class="meta-val">{filename}</td>
            <td class="meta-label">Media Type:</td>
            <td class="meta-val">{media_type}</td>
        </tr>
    </table>

    <div class="section-title">Result</div>
    <div class="verdict-box">
        <div class="verdict-val">{verdict}</div>
        <div class="verdict-sub">Model Confidence: <strong>{confidence_str}</strong> (Raw Score: {raw_score})</div>
        <p style="margin-top: 10px; font-size: 14px; color: #334155;">{summary}</p>
    </div>

    <div class="section-title">Checks Performed</div>
    <table class="checks-table">
        <thead>
            <tr style="background: #f1f5f9; text-align: left; font-size: 12px; text-transform: uppercase;">
                <th style="padding: 8px 14px;">Check</th>
                <th style="padding: 8px 14px;">Assessment</th>
                <th style="padding: 8px 14px;">Score</th>
                <th style="padding: 8px 14px;">Details</th>
            </tr>
        </thead>
        <tbody>
            {checks_rows_html}
        </tbody>
    </table>

    <div class="section-title">Result Stability</div>
    <p style="font-size: 14px;">
        Status: <strong>{stability_status}</strong><br>
        <span style="color: #475569;">{stability_expl}</span>
    </p>

    <div class="section-title">What This Means</div>
    <p style="font-size: 14px; color: #334155;">
        {what_this_means}
    </p>

    <div class="disclaimer-box">
        <strong>Important Forensic Notice:</strong> DeepGuard AI provides statistical estimates based on digital image/video forensics.
        A result should not be treated as absolute proof of authenticity or manipulation without corroborated chain-of-custody verification.
        No benchmark accuracy claim is certified until evaluated against an untouched, labeled benchmark dataset.
    </div>
</body>
</html>"""

    return HTMLResponse(content=html_content)
