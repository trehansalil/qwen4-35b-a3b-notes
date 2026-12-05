"""E0: count parameters per block from safetensors headers (no weights downloaded)."""

import json
import re
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import common

OUT = Path(__file__).parent / "results"


def main():
    rev = common.revision()
    shards = common.shard_names(rev)
    with ThreadPoolExecutor(8) as pool:
        headers = list(pool.map(lambda s: common.safetensors_header(s, rev), shards))

    tensors = {}
    for h in headers:
        tensors.update(h)

    # One row per name pattern: layer and shard indices replaced by N.
    patterns = defaultdict(lambda: {"tensors": 0, "params": 0, "dtypes": set(), "shape": None})
    for name, t in tensors.items():
        p = patterns[re.sub(r"(?<=\.)\d+(?=\.|$)", "N", name)]
        p["tensors"] += 1
        p["params"] += common.numel(t["shape"])
        p["dtypes"].add(t["dtype"])
        p["shape"] = t["shape"]

    total = sum(p["params"] for p in patterns.values())
    OUT.mkdir(exist_ok=True)
    result = {
        "repo": common.REPO,
        "revision": rev,
        "shards": len(shards),
        "tensors": len(tensors),
        "total_params": total,
        "env": common.env(),
        "patterns": {
            k: {**v, "dtypes": sorted(v["dtypes"])} for k, v in sorted(patterns.items())
        },
    }
    (OUT / "e0_patterns.json").write_text(json.dumps(result, indent=1))
    print(f"revision {rev} shards {len(shards)} tensors {len(tensors)} total {total:,}")
    for k, v in sorted(patterns.items()):
        print(f"{v['params']:>15,} x{v['tensors']:<4} {v['shape']} {k}")


if __name__ == "__main__":
    main()
