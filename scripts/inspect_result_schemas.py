import json
from pathlib import Path

root = Path(r"E:\AI-Research\experiment-results")

files = [
    root / "drift_experiments/swin/swin_test_embedding_ap_pa.json",
    root / "drift_experiments/swin/swin_test_output_probability_ap_pa.json",
    root / "drift_experiments/swin/swin_test_attribution_ap_pa.json",
    root / "drift_experiments/xcit/xcit_test_embedding_ap_pa.json",
    root / "drift_experiments/xcit/xcit_test_output_probability_ap_pa.json",
    root / "drift_experiments/xcit/xcit_test_attribution_ap_pa.json",
    root / "confounding_analysis/disease_stratified_holm_results.json",
    root / "confounding_analysis/age_sex_only_c2st.json",
]

for path in files:
    print("\n" + "=" * 70)
    print(path.name)

    if not path.exists():
        print("MISSING")
        continue

    data = json.loads(path.read_text(encoding="utf-8"))

    if isinstance(data, dict):
        print("Top-level keys:", list(data.keys()))
        for key, value in data.items():
            if isinstance(value, (dict, list)):
                print(f"{key}:")
                print(str(value[:1] if isinstance(value, list) else value)[:1200])
    elif isinstance(data, list):
        print("Records:", len(data))
        if data:
            print("First record:", data[0])

