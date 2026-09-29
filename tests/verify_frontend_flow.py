import urllib.request
import json
import time

base = 'http://127.0.0.1:8000'

# 1. HTML Frontend
with urllib.request.urlopen(f'{base}/') as r:
    html = r.read().decode('utf-8')
    assert '<title>DeepGuard AI' in html
    print(f"[OK] HTML Page Loaded Successfully (length: {len(html)})")

# 2. CSS & JS
with urllib.request.urlopen(f'{base}/static/style.css') as r:
    css = r.read().decode('utf-8')
    assert ':root' in css and 'radar-scanner' in css
    print(f"[OK] CSS Loaded Successfully (length: {len(css)})")

with urllib.request.urlopen(f'{base}/static/app.js') as r:
    js = r.read().decode('utf-8')
    assert 'DeepGuard AI' in js and 'fetchFinalResults' in js
    print(f"[OK] JS Loaded Successfully (length: {len(js)})")

# 3. Test Sample Preset Run (Synthetic Image)
req = urllib.request.Request(f'{base}/api/v1/samples/run/synthetic', data=b'', headers={'Content-Type': 'application/json'})
with urllib.request.urlopen(req) as r:
    upload_data = json.loads(r.read().decode('utf-8'))
    job_id = upload_data['job_id']
    print(f"[OK] Synthetic Preset Job Dispatched: {job_id}")

# 4. Poll until completed
for _ in range(25):
    time.sleep(0.5)
    with urllib.request.urlopen(f'{base}/api/v1/analysis/{job_id}') as r:
        st = json.loads(r.read().decode('utf-8'))
        status = st['status']
        prog = st['progress']
        step = st.get('current_step', '')
        print(f"   Telemetry: {status} ({prog}%) - {step}")
        if status == 'completed':
            break

# 5. Fetch Result
with urllib.request.urlopen(f'{base}/api/v1/analysis/{job_id}/result') as r:
    res = json.loads(r.read().decode('utf-8'))
    print("[OK] Full Forensic Result Payload:")
    print(f"   Prediction: {res['prediction']}")
    print(f"   Confidence: {res['confidence_percentage']}")
    print(f"   Spatial Score: {res['analysis']['spatial']}")
    print(f"   Frequency Score: {res['analysis']['frequency']}")
    print(f"   Stability Status: {res['stability']['status']}")
    print(f"   Visualizations Available: {list(res.get('visualizations', {}).keys())}")
    assert 'heatmap_crop' in res['visualizations']
    assert 'magnitude_spectrum' in res['visualizations']
    print("[OK] All visual explainability assets verified successfully!")
