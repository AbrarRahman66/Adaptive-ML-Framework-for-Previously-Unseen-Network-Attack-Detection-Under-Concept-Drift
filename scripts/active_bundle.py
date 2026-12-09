import json, os
repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
orig = os.path.join(repo, "backend", "IDS_Project")
try:
    v = json.load(open(os.path.join(repo, "registry", "active.json")))["version"]
    d = os.path.join(repo, "registry", v)
    print(d if os.path.isdir(d) else orig)
except Exception:
    print(orig)