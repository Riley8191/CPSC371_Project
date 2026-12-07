import json
import os
import numpy as np


def weights_equal(w1, w2, atol: float = 1e-6, rtol: float = 1e-6) -> bool:
    a = np.asarray(w1, dtype=np.float64).ravel()
    b = np.asarray(w2, dtype=np.float64).ravel()
    if a.shape != b.shape:
        return False
    return bool(np.allclose(a, b, rtol=rtol, atol=atol))


def merge_pool_files(
    prefix: str = "pvp_bot_pool_run",
    start: int = 1,
    end: int = 8,
    output_path: str = "pvp_bot_pool.json",
    atol: float = 1e-6,
):
    merged = []
    seen_names = set()
    files_loaded = 0
    raw_count = 0

    for run_idx in range(start, end + 1):
        path = f"{prefix}{run_idx}.json"
        if not os.path.exists(path):
            print(path)
            continue

        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)

        if not isinstance(data, list):
            continue

        files_loaded += 1
        for i, entry in enumerate(data):
            if not isinstance(entry, dict) or "weights" not in entry:
                continue

            raw_count += 1
            weights = [float(x) for x in np.asarray(entry["weights"], dtype=np.float32).ravel()]

            duplicate = any(weights_equal(existing["weights"], weights, atol=atol) for existing in merged)
            if duplicate:
                continue

            base_name = str(entry.get("name") or f"run{run_idx}_bot_{i:02d}")
            name = base_name
            suffix = 2
            while name in seen_names:
                name = f"{base_name}_r{run_idx}_{suffix}"
                suffix += 1
            seen_names.add(name)

            cleaned = dict(entry)
            cleaned["name"] = name
            cleaned["weights"] = weights
            merged.append(cleaned)

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(merged, f, indent=2)

    print(f"Saved merged pool to {output_path}")
    return merged


if __name__ == "__main__":
    merge_pool_files()