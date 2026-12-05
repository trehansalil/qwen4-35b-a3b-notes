"""Shared helpers for the qwen4 experiments (stdlib only)."""

import json
import platform
import struct
import sys
import time
import urllib.request

REPO = "Qwen/Qwen4-35B-A3B"
UA = "qwen4-notes/1.0"


def _get(url, byte_range=None, tries=3):
    headers = {"User-Agent": UA}
    if byte_range:
        headers["Range"] = "bytes=%d-%d" % byte_range
    req = urllib.request.Request(url, headers=headers)
    for attempt in range(tries):
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.read()
        except OSError:
            if attempt == tries - 1:
                raise
            time.sleep(2 ** attempt)


def revision(repo=REPO):
    return json.loads(_get(f"https://huggingface.co/api/models/{repo}"))["sha"]


def shard_names(rev, repo=REPO):
    url = f"https://huggingface.co/{repo}/resolve/{rev}/model.safetensors.index.json"
    return sorted(set(json.loads(_get(url))["weight_map"].values()))


def safetensors_header(shard, rev, repo=REPO):
    """Read only the JSON header of one shard with two range requests."""
    url = f"https://huggingface.co/{repo}/resolve/{rev}/{shard}"
    (n,) = struct.unpack("<Q", _get(url, (0, 7)))
    header = json.loads(_get(url, (8, 8 + n - 1)))
    header.pop("__metadata__", None)
    return header


def numel(shape):
    total = 1
    for d in shape:
        total *= d
    return total


def env():
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
