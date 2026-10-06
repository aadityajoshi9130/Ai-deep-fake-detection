import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import json
from ml.fusion.fusion import TriViewFusionEngine
from backend.config import settings

engine = TriViewFusionEngine()
with open('scratch/video_diagnostics_report.json', 'r', encoding='utf-8') as f:
    data = json.load(f)

print(f"| {'Video':<42} | {'Ground Truth':<12} | {'Prediction':<14} | {'Score':<8} | {'Spatial':<8} | {'Temporal':<8} | {'Frequency':<9} | {'Correct?':<8} |")
print("|" + "-"*44 + "|" + "-"*14 + "|" + "-"*16 + "|" + "-"*10 + "|" + "-"*10 + "|" + "-"*10 + "|" + "-"*11 + "|" + "-"*10 + "|")

tp, tn, fp, fn, inc = 0, 0, 0, 0, 0
for d in data:
    s = d['streams']['spatial'] if 'streams' in d else d['spatial']
    t = d['streams']['final_temporal'] if 'streams' in d else d['temporal']
    f = d['streams']['frequency'] if 'streams' in d else d['frequency']
    gt = d['ground_truth']
    fuse = engine.fuse(spatial_score=s, frequency_score=f, temporal_score=t, is_video=True)
    c_score = fuse.composite_score
    if c_score <= settings.AUTHENTIC_THRESHOLD:
        pred = 'Likely Real'
    elif c_score >= settings.FAKE_THRESHOLD:
        pred = 'Possibly Fake'
    else:
        pred = 'Inconclusive'
    
    if gt == 'REAL':
        if pred == 'Likely Real':
            correct = 'YES'
            tn += 1
        elif pred == 'Possibly Fake':
            correct = 'NO'
            fp += 1
        else:
            correct = 'INCONCL'
            inc += 1
    else:
        if pred == 'Possibly Fake':
            correct = 'YES'
            tp += 1
        elif pred == 'Likely Real':
            correct = 'NO'
            fn += 1
        else:
            correct = 'INCONCL'
            inc += 1
            
    vname = d['name'][:42]
    print(f"| {vname:<42} | {gt:<12} | {pred:<14} | {c_score:<8.4f} | {s:<8.4f} | {t:<8.4f} | {f:<9.4f} | {correct:<8} |")

print("\n=== CONFUSION MATRIX ===")
print(f"REAL correctly classified (TN): {tn}/20 ({tn/20*100:.1f}%)")
print(f"REAL falsely classified as FAKE (FP): {fp}/20 ({fp/20*100:.1f}%)")
print(f"FAKE correctly classified (TP): {tp}/20 ({tp/20*100:.1f}%)")
print(f"FAKE falsely classified as REAL (FN): {fn}/20 ({fn/20*100:.1f}%)")
print(f"Inconclusive / Borderline: {inc}/40 ({inc/40*100:.1f}%)")
acc = (tp + tn) / 40
prec = tp / max(1, tp + fp)
rec = tp / max(1, tp + fn)
f1 = 2 * prec * rec / max(1e-6, prec + rec)
print(f"Overall Accuracy: {acc:.4f} ({acc*100:.1f}%)")
print(f"Precision: {prec:.4f} | Recall: {rec:.4f} | F1-Score: {f1:.4f}")
