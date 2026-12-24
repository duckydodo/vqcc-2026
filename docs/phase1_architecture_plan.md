# Phase-1 Architecture Plan (Target: >15× Geometric Mean → 33.7×–37×)

Current verified v1 baseline on Kaggle: **`3.37×`** geometric mean (`dfthcsos = 1.08×`, `invsqrt = 5.09×`, `dqi = 6.93×`).

---

## 1. `dfthcsos` (1.08× → 8×–15×)
- **Prototype**: `src/dfthcsos/selectswap_proto.py`
- **Core observation**: With `L = 3,976` rows, `brot = 11`, and `J = 9`, a `k = 2` SelectSwap (`4` blocks) needs `4 * 99 = 396` block qubits (`>> 128Q` cap). Therefore `k = 2` SelectSwap only fits inside `QUBIT_CAP = 128` when **batch size `J` is reduced to `J = 2`** (so `5 * J * brot <= ~110Q`).
- **Residual refit guardrails**: `error_1 <= 0.020 Ha`, `error_2 <= 0.020 Ha`, `Lambda > 49.0`, `E_gap > 3.914898 Ha`.
- **Feasibility blockers**:
  - Shrinking `(R, B, C)` from `(65, 60, 60)` to `(25–32, 20–32, 20–32)` is the biggest multiplier (`T_ang_u` drops `71,550 → 8,050–17,584`), followed by pushing `lambda_eff` from `49.98` toward the `19.19` floor.
  - Implementing full `k2 = 32` HMR `del_lookup` requires verifying exact phase-fixup symmetry across all `3,976` addresses.

## 2. `invsqrt` (5.09× → 18×–30×)
- **Prototype**: `src/invsqrt/proto_sqrt_div.py` (hard `46Q` ceiling, `36Q` stretch, full-domain `3,133,452`-input verifier).
- **Architecture**: In-place `sqrt(x)` on `x` (`22Q`) + `4`-qubit `s` + `64`-row initial lookup + phase-per-quotient-bit divider (emitting `Z_POW` directly on each quotient bit as it is produced, avoiding any `28Q` accumulator or `10Q` barrel-shift buffer).
- **Feasibility blockers**:
  - Replacing the `build_poly.py` (`108Q`) / `build_2stage.py` (`91Q`) Horner pipeline with an in-place restoring/non-restoring `sqrt(x)` + streaming divider requires careful borrow/sign uncomputation with `<= 20Q` workspace (within `46Q` total).

## 3. `dqi` (6.93× → 20×–35×)
- **Gate helper**: `src/dqi/cp_gate.py` (exact Clopper-Pearson `N = 102,400`, `delta = 2^-128` multi-salt gate).
- **`864Q` `reg_a` lifetime audit** (from `src/dqi/build_eea.py`):
  - `reg_a` (`72 × 12 = 864Q`) is allocated at `build_dqi_circuit:1209`, populated during `_eea_forward` (`35` rounds), aligned in `_extract_winner_and_align`, evaluated by Chien/Forney (`4,095` positions), un-aligned, uncomputed in `_eea_reverse`, and freed at line `1240`.
  - Peak qubits: `840 (S) + 24 (pad) + 864 (reg_a) + 12 (meta) + 56 (EEA scratch) = 1,796Q`.
- **`<= 900Q` narrow-scratch key-solver spec**:
  - Eliminate the second `864Q` `reg_a` register completely by operating **in-place** on `S[0..69]` (`840Q`) with `<= 60Q` scratch (e.g., diagonal-frontier Rutishauser `q-d` transform + Pascal-shift anchors prototyped in `src/dqi/inplace_900q_proto.py`, `909Q`), reducing `Q^2` by **~3.8×–4.0×**.
- **Feasibility blockers**:
  - Re-sweeping the in-place `q-d` transform `4,095×` for Chien/Forney inflates `T` (`~1.58e9` naive); a viable `<= 900Q` decoder must recover `(sigma, omega)` in place (or amortize the sweep) with `T <= ~1.5M`.
  - Short-term win on `dqi_eea_v3`: fixing `t = 35 + srcz` (`2.25e-4` → `0`) drops `R(eps_+)` from `~1.25` → `~1.00` (~`3.52e12` → `~2.89e12`).
