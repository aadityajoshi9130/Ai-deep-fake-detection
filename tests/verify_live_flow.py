"""Live flow verification script querying the running backend server."""

import json
import time
import urllib.request

url = 'http://127.0.0.1:8000/api/v1/media'
filename = 'sample_synthetic.jpg'
filepath = 'samples/' + filename
boundary = '----WebKitFormBoundary7MA4YWxkTrZu0gW'

with open(filepath, 'rb') as f:
    file_bytes = f.read()

body = (
    f'--{boundary}\r\n'
    f'Content-Disposition: form-data; name="file"; filename="{filename}"\r\n'
    f'Content-Type: image/jpeg\r\n\r\n'
).encode('utf-8') + file_bytes + f'\r\n--{boundary}--\r\n'.encode('utf-8')

req = urllib.request.Request(
    url,
    data=body,
    headers={
        'Content-Type': f'multipart/form-data; boundary={boundary}',
        'Content-Length': str(len(body)),
    },
)

with urllib.request.urlopen(req) as resp:
    upload_data = json.loads(resp.read().decode())
    job_id = upload_data['job_id']
    print('1. Uploaded successfully! Job ID:', job_id)

# Poll until completed
for _ in range(40):
    time.sleep(0.3)
    with urllib.request.urlopen(f'http://127.0.0.1:8000/api/v1/analysis/{job_id}') as s_resp:
        st = json.loads(s_resp.read().decode())
        if st['status'] == 'completed':
            print('2. Analysis completed successfully!')
            break

# Retrieve results
with urllib.request.urlopen(f'http://127.0.0.1:8000/api/v1/analysis/{job_id}/result') as r_resp:
    res = json.loads(r_resp.read().decode())
    print('3. Real Result Received:')
    print('   - Verdict:', res['prediction'])
    print('   - Model Confidence:', res['confidence_percentage'])
    print('   - Visual Check:', res['checks']['visual']['status'], f"({res['checks']['visual']['score']})")
    print('   - Image Pattern Check:', res['checks']['pattern']['status'], f"({res['checks']['pattern']['score']})")
    print('   - Movement Check:', res['checks']['movement']['status'])
    print('   - Stability Status:', res['stability']['status'])

# Check HTML Report
with urllib.request.urlopen(f'http://127.0.0.1:8000/api/v1/reports/{job_id}/html') as rep_resp:
    html_rep = rep_resp.read().decode('utf-8')
    assert 'DEEPGUARD AI' in html_rep
    assert filename in html_rep
    print('4. HTML Printable Report Verified!')

# Check History API
with urllib.request.urlopen('http://127.0.0.1:8000/api/v1/history?limit=5') as h_resp:
    hist = json.loads(h_resp.read().decode())
    assert hist['count'] > 0
    print('5. History API Verified! Stored records count:', hist['count'])

print('ALL LIVE SERVER VERIFICATIONS PASSED!')
