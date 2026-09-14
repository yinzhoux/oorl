# Algorithms
We implement the following algorithms:

ddpg, td3, sac, bcq, cql, awac, iql, iql-ooo (decoupled explore/exploit + RND), recap-style.

## Offline–online data schedule (`O2OTrainCfg.data_schedule`)

Used by `main_offline2online` / `main_offline2online2offline` when mixing buffers:

| mode | meaning |
|------|---------|
| `fixed` | constant `offline_ratio` (default 0.5) |
| `natural` | `|D_off| / (|D_off| + |D_on|)` (OOO-style unified buffer) |
| `online_only` | ratio 0 (online only; falls back to offline if online too small) |
| `linear_decay` | lerp `offline_ratio_start` → `offline_ratio_end` over online frames |

Final OOO retrain freezes `linear_decay` at `offline_ratio_end`; other modes use the resolved ratio on the final buffer sizes.
