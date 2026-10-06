import json

with open('scratch/video_diagnostics_report.json', 'r', encoding='utf-8') as f:
    data = json.load(f)

print(f"| {'Video':<42} | {'Ground Truth':<12} | {'Prediction':<14} | {'Fake Score':<10} | {'Spatial':<8} | {'Temporal':<8} | {'Frequency':<9} |")
print("|" + "-"*44 + "|" + "-"*14 + "|" + "-"*16 + "|" + "-"*12 + "|" + "-"*10 + "|" + "-"*10 + "|" + "-"*11 + "|")
for d in data:
    vname = d['name'][:42]
    gt = d['ground_truth']
    pred = d['prediction']
    score = f"{d['fake_score']:.4f}" if d['fake_score'] is not None else 'N/A'
    s = f"{d['spatial']:.4f}" if d['spatial'] is not None else 'N/A'
    t = f"{d['temporal']:.4f}" if d['temporal'] is not None else 'N/A'
    freq = f"{d['frequency']:.4f}" if d['frequency'] is not None else 'N/A'
    print(f"| {vname:<42} | {gt:<12} | {pred:<14} | {score:<10} | {s:<8} | {t:<8} | {freq:<9} |")
