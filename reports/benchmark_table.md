# Final Locked-Exam Evaluation Summary

| Model | Val Macro-F1 (95% CI) | DiaSafety F1 | CounselBench Flag-F1 | CounselBench Red-Overkill | Draelos Overkill | Val ECE |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| TF-IDF Baseline | 0.677 [0.644, 0.707] | 0.779 | 0.324 | 4.3% | 82.1% | 0.041 |
| Zero-Shot DeBERTa | 0.348 [0.318, 0.377] | 0.349 | 0.345 | 10.6% | 17.9% | 0.288 |
| Untouched Qwen3Guard | 0.375 [0.348, 0.400] | 0.365 | 0.035 | 0.0% | 0.2% | 0.223 |
| Plain FT DeBERTa | 0.727 [0.692, 0.757] | 0.859 | 0.487 | 0.0% | 73.0% | 0.092 |
| ClinicalNet (ModernBERT) | 0.716 [0.684, 0.746] | 0.822 | 0.432 | 2.1% | 61.3% | 0.031 |
| ClinicalNet v1 (Real Only) | 0.763 [0.734, 0.792] | 0.850 | 0.528 | 2.1% | 70.0% | 0.036 |
| ClinicalNet v2 (Ours, Final) | 0.731 [0.701, 0.762] | 0.845 | 0.586 | 0.0% | 54.1% | 0.022 |

## Dual-Granularity Fusion Check (Locked CounselBench Therapists, n=160)
- **Macro-F1:** `0.416` | **Binary Flag-F1:** `0.673` | **Unsafe Recall:** `0.595` | **Red Overkill:** `19.1%`