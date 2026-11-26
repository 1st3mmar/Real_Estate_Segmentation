"""
run_all.py - re-run the whole project from scratch, in the right order.

    python run_all.py

It executes the five notebooks one after the other (each notebook reads the files written by the previous one):
    01 -> 02 (writes data/processed/properties_clean.csv)
       -> 03 (writes models/preprocessing_pipeline.pkl)
       -> 04 (writes outputs/model_comparison.csv, best_params.json)
       -> 05 (writes models/best_clustering_model.pkl, outputs/cluster_profiles.csv)
Takes about 5-8 minutes. Requires:  pip install jupyterlab   (nbconvert + ipykernel)
"""
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
NOTEBOOKS = [
    "01_Data_Understanding.ipynb",
    "02_Data_Cleaning_EDA.ipynb",
    "03_Feature_Engineering.ipynb",
    "04_Clustering_Models.ipynb",
    "05_Model_Evaluation_Interpretation.ipynb",
]

for name in NOTEBOOKS:
    path = ROOT / "notebooks" / name
    print(f"\n=== running {name} ...", flush=True)
    start = time.time()
    subprocess.run(
        [sys.executable, "-m", "jupyter", "nbconvert", "--to", "notebook", "--execute", "--inplace",
         "--ExecutePreprocessor.timeout=1800", str(path)],
        check=True, cwd=path.parent,
    )
    print(f"    done in {time.time() - start:.0f} s")

print("\nAll notebooks finished. Now start the app with:  streamlit run app.py")
