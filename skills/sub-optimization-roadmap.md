---
name: ai-model-quantization-pruning__sub-optimization-roadmap
description: Sub-skill of ai-model-quantization-pruning — sequence experiments by expected gain/risk and integration effort.
---

## Purpose
Convert the top-scored compression strategy into an actionable, prioritized roadmap that orders experiments by return on effort and clearly states prerequisites and risks.

## Inputs
- Top `ScoredCandidate` from `sub-tradeoff-scoring`.
- `ModelProfile` for dataset/hardware context.

## Roadmap item schema
| Field | Type | Description |
|-------|------|-------------|
| `phase` | int | Logical phase (0 = prep, 1 = quick win, 2 = structure-level compression, 3 = architecture-level compression, 4 = validation). |
| `action` | string | Concrete action description. |
| `technique` | string | Technique ID (e.g. `int8_ptq`, `structured_pruning`, `distillation`, `validation`). |
| `effort` | int | 1–5 (1 = hours, 5 = weeks). |
| `impact` | int | 1–5 (5 = largest expected gain). |
| `risk` | int | 1–5 (5 = high uncertainty). |
| `prerequisites` | list[str] | What must exist before this action can start. |
| `priority_score` | float | `impact / effort`, rounded to two decimals. |
| `rationale` | string | Why this action is ranked here. |

## Priority formula
```
priority_score = impact / effort
```
Sort the roadmap by descending `priority_score`. Ties are broken by lower `risk`, then by earlier `phase`.

## Default phase mapping for top candidate techniques
| Technique | Default phase | Typical effort | Typical impact | Typical risk |
|-----------|---------------|----------------|----------------|--------------|
| `intake` (prep) | 0 | 1 | 5 | 1 |
| `int8_ptq` | 1 | candidate effort | 4 | 2 |
| `int4_gptq` | 2 | 2 | 5 | 3 |
| `structured_pruning` | 2 | 3 | 4 | 3 |
| `int8_qat` | 2 | 4 | 5 | 2 |
| `distillation` | 3 | 5 | 5 | 4 |
| `validation` | 4 | 2 | 5 | 1 |

## Procedure
1. Always add phase 0 (intake lock) and phase 4 (validation gate).
2. Add a roadmap item for each technique in the selected candidate.
3. Assign effort, impact and risk using the table above, adjusted by profile specifics (e.g., increase risk if calibration data is missing).
4. Compute `priority_score = impact / effort` for every item.
5. Sort descending by `priority_score`, then by `risk`, then by `phase`.
6. Ensure every item has at least one prerequisite.

## Outputs
```json
[
  {
    "phase": 0,
    "action": "Lock intake, gather calibration/eval datasets, and confirm hardware capabilities.",
    "technique": "intake",
    "effort": 1,
    "impact": 5,
    "risk": 1,
    "prerequisites": ["Completed model profile"],
    "priority_score": 5.0,
    "rationale": "Garbage-in-garbage-out guard; cheap and high leverage."
  }
]
```

## Quality Gate
- [ ] Roadmap is non-empty and sorted by descending `priority_score`.
- [ ] Every item has prerequisites and a rationale.
- [ ] Effort, impact and risk are bounded to 1–5.
- [ ] Phase 0 (prep) and phase 4 (validation) are present.
