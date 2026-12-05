# Qwen4-35B-A3B notes

Where are the parameters in [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)?
These scripts count them from the safetensors headers. Each header lists every
tensor's name and shape, so no weights are downloaded and the model is not run.

Code for the blog series on [saliltrehan.com](https://www.saliltrehan.com).
Part 1: [benchmarks](https://www.saliltrehan.com/post/qwen4-35b-a3b-benchmarks).
Part 2: [architecture](https://www.saliltrehan.com/post/qwen4-35b-a3b-architecture), which uses the count below.

## Run

Python 3.9+, standard library only.

```
python3 e0_params.py    # reads the headers -> results/e0_patterns.json
python3 e0_group.py     # groups them into blocks -> results/e0_groups.json
python3 -m unittest     # checks on the grouping
```

`e0_params.py` reads the repository's current revision. The committed results are
for revision `849378c8db0d4537b7c6731738147378729d8920`, read on 2026-12-05.

## Result

| Group | Parameters |
|---|---|
| Total in the checkpoint | 56,823,261,843 |
| Main model (no n-gram table, vision or MTP) | 35,037,607,075 |
| N-gram table | 20,480,458,752 |
| Used per text token, without embedding and LM head | 2,814,866,595 |
| Used per text token, both counted whole | 3,831,985,315 |

"Used per token" is a counting convention (8 of 256 routed experts per layer, no
drafting, n-gram table values excluded), not a measurement of compute. The
grouping into blocks is mine, not Qwen's.
