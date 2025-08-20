import os
import numpy as np
import pandas as pd

def run_checks(output_dir, csv_paths=None, embedding_dirs=None):
    if csv_paths is None:
        csv_paths = []
    if embedding_dirs is None:
        embedding_dirs = []

    os.makedirs(output_dir, exist_ok=True)
    output_file = os.path.join(output_dir, "checks_output.txt")

    with open(output_file, "w") as f:
        for csv_path in csv_paths:
            if os.path.exists(csv_path):
                df = pd.read_csv(csv_path)
                f.write(f"\nCSV SAMPLE FROM {csv_path}:\n{df.head(5)}\n")
            else:
                f.write(f"\nMISSING CSV: {csv_path}\n")

        for d in embedding_dirs:
            if not os.path.isdir(d):
                f.write(f"\nEMBEDDING DIR NOT FOUND: {d}\n")
                continue
            files = [x for x in os.listdir(d) if x.endswith(".npy")]
            if not files:
                f.write(f"\nNO .npy FILES IN {d}\n")
                continue
            sample_path = os.path.join(d, files[0])
            arr = np.load(sample_path)
            norm = np.linalg.norm(arr) if arr.size else 0
            f.write(f"\n{d} SAMPLE FILE: {files[0]}, SHAPE={arr.shape}, NORM={norm:.4f}\n")

    print(f"Checks report saved in '{output_file}'")


if __name__ == "__main__":
    run_checks("/app/output")
