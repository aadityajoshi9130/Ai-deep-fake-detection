import cv2
import json
import os
import sys
sys.path.insert(0, os.path.abspath("."))
from backend.services.image_service import ImageAnalysisService
from backend.config import settings

img1_path = r'C:\Users\aadit\.gemini\antigravity-ide\brain\f3ecc4c4-9aa6-4a1b-b00e-24236b000d35\.user_uploaded\media_1790965132703.jpg'
img2_path = r'C:\Users\aadit\.gemini\antigravity-ide\brain\f3ecc4c4-9aa6-4a1b-b00e-24236b000d35\.user_uploaded\media_1790965143383.jpg'

service = ImageAnalysisService()

for p, label in [(img1_path, 'IMAGE 1 (REAL)'), (img2_path, 'IMAGE 2 (AI)')]:
    img = cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB)
    res = service.analyze_image(img, job_id='diag', media_name=os.path.basename(p))
    print(f'=== {label} ===')
    print('Prediction:', res['prediction'])
    print('Label:', res['label'])
    print('Raw score (composite):', res['raw_score'])
    print('Confidence:', res['confidence'], '%')
    for k, v in res['checks'].items():
        print(f"  {k}: {v['status']} (score: {v['score']})")
    print('Face detector used:', res['technical_details']['face_detector_used'])
    print('Face bbox:', res['evidence']['bounding_box'])
    print('Stability:', res['stability']['status'], 'variance:', res['stability']['score_variance'])
    print()
