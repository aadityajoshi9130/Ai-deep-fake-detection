import re

with open("frontend/app.js", "r", encoding="utf-8") as f:
    js = f.read()

with open("frontend/index.html", "r", encoding="utf-8") as f:
    html = f.read()

ids_js = set(re.findall(r"getElementById\(['\"]([^'\"]+)['\"]\)", js))
ids_html = set(re.findall(r'id=["\']([^"\']+)["\']', html))

missing = ids_js - ids_html
print("Missing IDs:", missing)
print("Total IDs in JS:", len(ids_js))
print("Total IDs in HTML:", len(ids_html))
