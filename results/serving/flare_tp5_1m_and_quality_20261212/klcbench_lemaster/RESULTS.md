# Lemaster appellate-brief benchmark

One prompt, `prompt/lemaster_prompt.txt`, unmodified. Scored 0-100 on the rubric in `rubric.py`: 40 points computed objectively (citation existence against the legal graph, authority recall, burden of proof, structure) and 60 points judged against the Supreme Court's actual opinion with anchored descriptors.

| Arm | Model | Mode | Score | Band | Obj /40 | Judged /60 | Words | Fabricated |
|---|---|---|---:|---|---:|---:|---:|---:|
| kimi31_klc | Kimi-K3.1-Pro-E8-1.15bpw (Flare v0 | klc | **90.2** | Excellent | 36.5 | 53.8 | 9,730 | 0 |

## What the pipeline contributes

| Model | raw | klc | delta |
|---|---:|---:|---:|

## What the model contributes

| Mode | kimi31 |
|---|---|
| raw | - |
| klc | 90.2 |

## Caveats

- The judge model may have produced one of these briefs. Blinding and anchoring reduce self-preference but do not eliminate it.
- The objective block depends on the legal-graph corpus. A real case absent from the corpus reads as unverifiable, not fabricated, and is listed separately.
- One prompt, one case, one area of law. These numbers rank these arms on this task. They are not a general capability measure.
