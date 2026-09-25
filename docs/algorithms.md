# Algorithms
We implement the following algorithms:

ddpg, td3, sac, bcq, cql, awac, iql, iql-ooo (decoupled explore/exploit; bonus `rnd` | `ioe` | `ioe_rnd` | `ioe_hold`), recap-style.

`iql-ooo` exploration bonus (explore head only; exploit / retrain stay task-reward):

| `algo.explore_bonus` | meaning |
|----------------------|---------|
| `rnd` | OOO paper RND novelty (default) |
| `ioe` | first-order influence of a transition on exploit \(J\) (see [research/ioe_method.md](research/ioe_method.md)) |
| `ioe_rnd` | IOE \(\times\) RND\(^{\texttt{ioe\_coverage\_power}}\) (influence with coverage diminishing returns) |
| `ioe_hold` | IOE + kitchen kettle-hold (additive; \(\min(\tau,8)/8\); kitchen D_off reconstructs \(\tau\); else gate; \(\mathcal{A}_{\mathrm{ext}}\) unchanged) |

## Offline–online data schedule (`O2OTrainCfg.data_schedule`)

Used by `main_offline2online` / `main_offline2online2offline` when mixing buffers:

| mode | meaning |
|------|---------|
| `fixed` | constant `offline_ratio` (default 0.5) |
| `natural` | `|D_off| / (|D_off| + |D_on|)` (OOO-style unified buffer) |
| `online_only` | ratio 0 (online only; falls back to offline if online too small) |
| `linear_decay` | lerp `offline_ratio_start` → `offline_ratio_end` over online frames |

Final OOO retrain freezes `linear_decay` at `offline_ratio_end`; other modes use the resolved ratio on the final buffer sizes.

`--train.save-online-buffer PATH.npz` dumps raw \(D_{\mathrm{on}}\) after the online phase. `python main_ooo_retrain.py --train.online-buffer-path PATH.npz` retrains a fresh IQL exploit on \(D_{\mathrm{off}}\cup D_{\mathrm{on}}\) (same mix rule). Use this for the H3 buffer-swap check.
