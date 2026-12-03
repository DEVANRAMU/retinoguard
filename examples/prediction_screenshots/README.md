# APTOS 2019 prediction examples

These five screenshots show the local RetinaGuard upload page's GPU predictions for one validation image from each APTOS grade. The page displays the probability for every grade and uncertainty values. The example files themselves are not included.

| Screenshot | Validation image ID | Ground-truth grade | Top prediction |
|---|---|---|---|
| `grade-0-no-dr.png` | `002c21358ce6` | 0 — No DR | No DR |
| `grade-1-mild.png` | `0024cdab0c1e` | 1 — Mild | Mild |
| `grade-2-moderate.png` | `000c1434d8d7` | 2 — Moderate | Moderate |
| `grade-3-severe-npdr.png` | `0104b032c141` | 3 — Severe NPDR | Severe NPDR |
| `grade-4-proliferative-dr.png` | `001639a390f0` | 4 — Proliferative DR | Proliferative DR |

These are illustrative validation examples selected by ground-truth class. They are not a performance estimate; see the validation metrics and limitations in the project README. The interface itself states that the model is for research and education only.
