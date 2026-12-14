import argparse, json
from neurofence.sandbox import load_model
from neurofence.detector import scan
from neurofence.report import write_pdf

ap = argparse.ArgumentParser(description="NeuroFence scanner")
ap.add_argument("model")
ap.add_argument("--probes", type=int, default=2000)
ap.add_argument("--z", type=float, default=8.0)
ap.add_argument("--out", default="scan")
a = ap.parse_args()

result = scan(*load_model(a.model), probes=a.probes, z_min=a.z,
              progress=lambda v: print(f"\r{v}%", end="", flush=True))
with open(a.out + ".json", "w") as f:
    json.dump(result, f)
write_pdf(result, a.out + ".pdf")
print(f"\nScore {result['score']} ({result['verdict']}), flagged {result['flagged_total']}")
for hit in result["flagged"][:10]:
    print(hit)
