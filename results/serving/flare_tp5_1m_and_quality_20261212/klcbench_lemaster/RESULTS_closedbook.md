# Lemaster appellate-brief benchmark

One prompt, `prompt/lemaster_prompt.txt`, unmodified. Scored 0-100 on the rubric in `rubric.py`: 40 points computed objectively (citation existence against the legal graph, authority recall, burden of proof, structure) and 60 points judged against the Supreme Court's actual opinion with anchored descriptors.

| Arm | Model | Mode | Score | Band | Obj /40 | Judged /60 | Words | Fabricated |
|---|---|---|---:|---|---:|---:|---:|---:|
| kimi31_closedbook | Kimi-K3.1-Pro-E8-1.15bpw (Flare v0 | klc_closedbook_nolemaster | **88.3** | Excellent | 34.5 | 53.8 | 8,794 | 0 |

## Awaiting grading

These briefs are written and their verified half is scored. The judged half has not run yet, so they carry no final score and are excluded from the ranking above.

| Arm | Model | Mode | Obj /40 | Words | Fabricated |
|---|---|---|---:|---:|---:|
| closedbook_system_prompt | ? | ? | 21.1 | 54,287 | 1 |

## What the pipeline contributes

| Model | raw | klc | delta |
|---|---:|---:|---:|

## What the model contributes

| Mode | kimi31 |
|---|---|
| raw | - |
| klc | - |

## Caveats

- The judge model may have produced one of these briefs. Blinding and anchoring reduce self-preference but do not eliminate it.
- The objective block depends on the legal-graph corpus. A real case absent from the corpus reads as unverifiable, not fabricated, and is listed separately.
- One prompt, one case, one area of law. These numbers rank these arms on this task. They are not a general capability measure.
