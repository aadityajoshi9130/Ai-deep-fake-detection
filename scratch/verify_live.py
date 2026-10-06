import json
import time
import urllib.request

img1_path = r'C:\Users\aadit\.gemini\antigravity-ide\brain\f3ecc4c4-9aa6-4a1b-b00e-24236b000d35\.user_uploaded\media_1790965132703.jpg'
img2_path = r'C:\Users\aadit\.gemini\antigravity-ide\brain\f3ecc4c4-9aa6-4a1b-b00e-24236b000d35\.user_uploaded\media_1790965143383.jpg'

def upload_and_check(path, label):
    boundary = '----WebKitFormBoundary7MA4YWxkTrZu0gW'
    with open(path, 'rb') as f:
        file_bytes = f.read()

    header = (
        f'--{boundary}\r\n'
        f'Content-Disposition: form-data; name="file"; filename="test.jpg"\r\n'
        f'Content-Type: image/jpeg\r\n\r\n'
    ).encode('utf-8')
    footer = f'\r\n--{boundary}--\r\n'.encode('utf-8')
    body = header + file_bytes + footer

    req = urllib.request.Request(
        'http://127.0.0.1:8000/api/v1/media',
        data=body,
        headers={'Content-Type': f'multipart/form-data; boundary={boundary}'},
        method='POST'
    )
    with urllib.request.urlopen(req) as resp:
        data = json.loads(resp.read().decode())
    job_id = data['job_id']
    print(f'Uploaded {label} -> job_id: {job_id}')

    # Wait for job completion
    for _ in range(30):
        time.sleep(1)
        with urllib.request.urlopen(f'http://127.0.0.1:8000/api/v1/analysis/{job_id}') as s_resp:
            s_data = json.loads(s_resp.read().decode())
        if s_data['status'] in ('COMPLETED', 'FAILED'):
            break

    with urllib.request.urlopen(f'http://127.0.0.1:8000/api/v1/analysis/{job_id}/result') as r_resp:
        r_data = json.loads(r_resp.read().decode())

    print(f'=== LIVE SERVER RESULT FOR {label} ===')
    print('Prediction:', r_data['prediction'])
    print('Confidence:', r_data['confidence'])
    print('Status message:', r_data['confidence_status'])
    print('Composite raw score:', r_data['raw_score'])
    print('Visual check:', r_data['checks']['visual']['status'], f"(score: {r_data['checks']['visual']['score']})")
    print('Pattern check:', r_data['checks']['pattern']['status'], f"(score: {r_data['checks']['pattern']['score']})")
    print('Movement check:', r_data['checks']['movement']['status'])
    print()

upload_and_check(img1_path, 'IMAGE 1 (REAL)')
upload_and_check(img2_path, 'IMAGE 2 (AI)')
