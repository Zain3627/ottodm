"""Train (and submit to Kaggle) one model family in its own process.

Runs the '# SETUP' cell and the '# FAMILY: <name>' cell of
notebooks/03_single_models.ipynb, so the notebook code is the code that runs.
Usage: uv run python scripts/run_family.py XGBoost [--no-submit]
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

fam = sys.argv[1]
nb = json.loads((Path(__file__).resolve().parents[1] / "notebooks" / "03_single_models.ipynb").read_text())
cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
g = {}
exec(next(s for s in cells if s.startswith("# SETUP")), g)
g["SUBMIT"] = "--no-submit" not in sys.argv
body = [s for s in cells if s.startswith(f"# FAMILY: {fam}\n")]
assert body, f"no cell for family {fam}"
exec(body[0], g)
print(f"family {fam} done", flush=True)
