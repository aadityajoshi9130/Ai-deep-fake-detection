import urllib.request
import json
import time

sample_path = 'data/raw/ai_generated/id_syn_01_StyleGAN_var1.jpg'
boundary = '----WebKitFormBoundary7MA4YWxkTrZu0gW'
with open(sample_path, 'rb') as f:
    content = f.read()

header = (
    f'--{boundary}\r\n'
    f'Content-Disposition: form-data; name="file"; filename="id_syn_01_StyleGAN_var1.jpg"\r\n'
    f'Content-Type: image/jpeg\r\n\r\n'
).encode('utf-8')

footer = f'\r\n--{boundary}--\r\n'.encode('utf-8')
body = header + content + footer

req = urllib.request.Request(
    'http://127.0.0.1:8000/api/v1/media',
    data=body,
    headers={'Content-Type': f'multipart/form-data; boundary={boundary}'},
    method='POST'
)

with urllib.request.urlopen(req) as resp:
    data = json.loads(resp.read().decode('utf-8'))
    print('Upload success:', data)
    job_id = data['job_id']

for _ in range(30):
    time.sleep(0.5)
    r = urllib.request.urlopen(f'http://127.0.0.1:8000/api/v1/analysis/{job_id}')
    st = json.loads(r.read().decode('utf-8'))
    print('Polling status:', st['status'], st.get('progress'), st.get('current_step'))
    if st['status'] in ('completed', 'failed'):
        break

res_req = urllib.request.urlopen(f'http://127.0.0.1:8000/api/v1/analysis/{job_id}/result')
res_data = json.loads(res_req.read().decode('utf-8'))
print('Final verdict:', res_data['prediction'], 'confidence:', res_data.get('confidence'))
