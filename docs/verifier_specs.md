# VQCC 2026 Verifier Specifications

## 1. `dfthcsos` (Double-Factorized THC Sum-of-Squares)
- **Verifier**: `data/raw/verifiers/dfthcsos/verify.py`
- **Inputs**: Directory containing `submission.npz` and `angle_k_0.kmb` .. `angle_k_9.kmb`.
- **Cost & Constraints**:
  - Measures T-gate / Toffoli / rotation cost via `scoreinfra/costs_prepare.py` and `circuits.py` against `FeMoCo76o113e.fcidump` and `FeMoCo76o113e.fixed_shifts.npz`.
  - Exact mathematical equivalence / precision checks in `scoreinfra/dfthc_math.py`.

## 2. `dqi` (Decoded Quantum Interferometry)
- **Verifier**: `data/raw/verifiers/dqi/verify_submission_dqi.py`
- **Inputs**: Single `.kmb` circuit file (`S0..S{n-1}`, `E0..E{m-1}` registers of `degree` qubits each).
- **Default Parameters**: `m=4095`, `n=70` (`max_errors = l = n // 2 = 35`), `degree=12`, `r=2016`, `log2_delta=-128`.
- **Salt Injection Mechanics**:
  - Initial RNG seed is derived from the SHA-256 of the circuit's `.kmb` binary representation merged with `--salt` when provided.
- **Hard Constraints & Cost**:
  - `k = value_errors + phase_errors` failed shots out of `N = num_shots`.
  - Clopper-Pearson upper bound on effective error rate `eps` must satisfy `eps < 1/16`, with repetition overhead `repetition_overhead(eps)`.

## 3. `invsqrt` (Inverse Square Root)
- **Verifier**: `data/raw/verifiers/invsqrt/verify_submission_invsqrt.py`
- **Inputs**: Single `.kmb` circuit file with `x` register (`width` qubits).
- **Hard Constraints & Cost**:
  - Phase tolerance: `tol(x) = 2^-24 * beta / sqrt(x)` of `beta / sqrt(x)` (mod 1), compared in 64-bit fixed-point turns.
  - Gate cost: `Z_POW` Clifford angles are free; T angles cost `1` T; other angles cost `rotation_t_count(eps)` (arXiv:2203.10064), where `n_rot * 2 * eps` must fit within `2 * pi * min_x (tol(x) - |error(x)|)`.
  - Seed derived from `_initial_seed(_circuit_sha256(circuit), salt)`.
