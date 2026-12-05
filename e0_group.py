"""E0 (part 2): group the header patterns into blocks, with the checks the post relies on."""

import json
from pathlib import Path

RESULTS = Path(__file__).parent / "results"

# First match wins, so ".ple.ple_embedding.ngram" must come before ".ple.".
RULES = [
    ("mtp", lambda n: n.startswith("mtp.")),
    ("vision", lambda n: n.startswith("model.visual.")),
    ("ngram_table", lambda n: ".ngram_embedding." in n),
    ("ple_dense", lambda n: ".ple." in n),
    ("token_embedding", lambda n: n.endswith("embed_tokens.weight")),
    ("lm_head", lambda n: n == "lm_head.weight"),
    ("routed_experts", lambda n: ".mlp.experts." in n),
    ("shared_expert", lambda n: ".mlp.shared_expert" in n),
    ("router", lambda n: ".mlp.gate." in n),
    ("gated_delta_net", lambda n: ".linear_attn." in n),
    ("sparse_attention", lambda n: ".self_attn." in n),
    ("gated_residual", lambda n: "hyper_connection" in n),
]
NOT_MAIN = {"mtp", "vision", "ngram_table"}
ACTIVE_EXPERTS, TOTAL_EXPERTS = 8, 256


def group_of(name):
    for group, match in RULES:
        if match(name):
            return group
    raise ValueError(f"unmapped tensor pattern: {name}")


def summarise(patterns):
    groups = {}
    for name, p in patterns.items():
        g = group_of(name)
        groups[g] = groups.get(g, 0) + p["params"]
    total = sum(groups.values())
    main = sum(v for g, v in groups.items() if g not in NOT_MAIN)
    # Per token: 8 of 256 routed experts; every other main-model weight is used.
    routed = groups["routed_experts"]
    active_all = main - routed + routed * ACTIVE_EXPERTS // TOTAL_EXPERTS
    active_dense = active_all - groups["token_embedding"] - groups["lm_head"]
    return {
        "groups": groups,
        "total": total,
        "main_model": main,
        "active_with_embedding_and_head": active_all,
        "active_without_embedding_and_head": active_dense,
    }


def main():
    data = json.loads((RESULTS / "e0_patterns.json").read_text())
    out = summarise(data["patterns"])
    assert out["total"] == data["total_params"]
    out.update(repo=data["repo"], revision=data["revision"], env=data["env"])
    (RESULTS / "e0_groups.json").write_text(json.dumps(out, indent=1))
    for g, v in sorted(out["groups"].items(), key=lambda kv: -kv[1]):
        print(f"{g:<18}{v:>16,}  {100 * v / out['total']:5.1f}%")
    for k in ("total", "main_model", "active_with_embedding_and_head",
              "active_without_embedding_and_head"):
        print(f"{k:<36}{out[k]:>16,}")


if __name__ == "__main__":
    main()
