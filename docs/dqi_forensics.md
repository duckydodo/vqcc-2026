# DQI (`dqi.kmb`) Forensic Breakdown & Architectural Roadmap

Complete structural, gate-level, and qubit-lifetime forensic analysis of the Benchmark II reference submission [`dqi.kmb`](file:///home/chitta/Projects/vqcc-2026/data/raw/sample_submission/dqi.kmb), compiled from [`dqi_reference_circuit.py`](file:///home/chitta/Projects/vqcc-2026/data/raw/verifiers/dqi/dqi_reference_circuit.py) and verified by [`verify_submission_dqi.py`](file:///home/chitta/Projects/vqcc-2026/data/raw/verifiers/dqi/verify_submission_dqi.py).

---

## 1. Finite Field, Register Contract, and Verifier Specification

### 1.1 Finite Field ($\mathbb{F}_{2^{12}}$)
Inspected directly from `kickmix.GF2Field(12)` (`km.GF2Field(12)`):
- **Degree**: $b = 12$ ($q = 2^{12} = 4096$, codeword length $m = 4095 = q - 1$).
- **Primitive element**: $\alpha = 2$ (polynomial $x$).
- **Irreducible primitive polynomial modulus**: `4179` (`0b1000001010011`), i.e.
  $$P(x) = x^{12} + x^6 + x^4 + x + 1.$$

### 1.2 Exact I/O Registers & Classical Bits
Inspected from [`verify_submission_dqi.py`](file:///home/chitta/Projects/vqcc-2026/data/raw/verifiers/dqi/verify_submission_dqi.py) (`validate_registers`) and [`dqi.kmb`](file:///home/chitta/Projects/vqcc-2026/data/raw/sample_submission/dqi.kmb) via [`KickmixIR`](file:///home/chitta/Projects/vqcc-2026/src/compiler/ir.py#L94):
- **Quantum registers** (exact match required, no extra registers):
  - `S0` .. `S69`: $n = 70$ quantum registers of width $b = 12$ qubits each = **840 qubits** (`q0..q839`).
  - Maximum correctable error weight: $t = l = \lfloor n / 2 \rfloor = 35$.
  - Remaining **1,053 qubits** (`q840..q1892`) are unlabeled ancillas; total circuit width is **1,893 qubits**.
- **Classical registers & internal bits**:
  - `E0` .. `E4094`: $m = 4095$ classical bit registers (`km.b`) of width $12$ bits each = **49,140 bits**, holding the X-basis measurement outcomes $M_j \in \mathbb{F}_{2^{12}}$.
  - `dqi.kmb` allocates **49,154 total classical bits**: `49,140` (`E0..E4094`) + `1` (`is_error`) + `13` internal `HMR` / scratch measurement bits.
- **Disallowed gates**: `Z_POW` is strictly forbidden.

### 1.3 Phase Contract & Acceptance Formula
On every shot (drawn from $N = 102{,}400$ shots with $r = 2016$, $\log_2 \delta = -128$, random error weight $k \in \{0,\dots,35\}$ sampled from the principal eigenvector of the $(l+1) \times (l+1)$ DQI tridiagonal matrix, and uniform $M_j \in \mathbb{F}_{2^{12}}$):
1. `S0..S69` must be restored to their input syndrome state $S(x)$.
2. All `1,053` ancilla qubits must return cleanly to $|0\rangle$.
3. The global shot phase must be multiplied by $(-1)^{\sum_{j=0}^{4094} \operatorname{popcount}(e_j \,\&\, M_j)}$, where $e = \operatorname{decode}(S)$.
4. Let $k_{\text{err}} = \text{value\_errors} + \text{phase\_errors}$ over $N = 102{,}400$ shots and let $\epsilon_+$ be the Clopper-Pearson upper confidence bound at confidence $1 - 2^{-128}$. The circuit passes iff $\epsilon_+ < 1/16$, with:
   $$R(\epsilon_+) = \frac{\ln 2}{-\ln\!\left(\frac{1}{2} + 2\sqrt{\epsilon_+}\right)}, \qquad \text{score} = R(\epsilon_+) \cdot Q^2 \cdot T,$$
   where $Q = \text{num\_qubits}$ (`1,893`) and $T$ is the mean Toffoli-like gate count (`CCX + CCZ + CSWAP`) per shot.
   - At $k_{\text{err}} = 0$, $\epsilon_+ \approx 8.7 \times 10^{-4}$, $R(\epsilon_+) \approx 1.1913$, and with $Q = 1893$, $T \approx 5{,}725{,}110.09$, baseline $\text{score} \approx 2.44 \times 10^{13}$.

---

## 2. Global Gate Statistics (`dqi.kmb`)

Parsed directly from [`dqi.kmb`](file:///home/chitta/Projects/vqcc-2026/data/raw/sample_submission/dqi.kmb):
- **Total qubits**: `1,893` (peak live qubits = `1,893`)
- **Total classical bits**: `49,154` (`4,165` registers: `70` `S*` + `4,095` `E*`)
- **Total instructions**: `86,051,014` (reaction depth = `170,757`)
- **Static Toffoli-like gates**: **`5,725,461`** (`4,552,845 CCX` + `1,172,616 CSWAP` + `0 CCZ`)
- **Uniform-shot mean Toffoli-like gates**: **`5,725,110.09`** (because `forney_step` is wrapped in `PUSH_CONDITION(is_error[0])`, skipping all `1,437,345` `CCX`s at the `1/4096` fraction of positions where $M_j = 0$)
- **Non-Toffoli gate breakdown**: `53,871,594 CX`, `9,440,886 CZ`, `3,134,247 SWAP`, `828,388 X`, `33,744 Z`, `1,302 NEG`, `1,227,624 HMR`, `1,227,624 R`, `3,257,126 INFO_TAG`, `42,297 PUSH_CONDITION` / `POP_CONDITION`, `6,479,824 BIT_INVERT`, `689,460 BIT_STORE0`, `49,140 BIT_STORE1`.

---

## 3. Per-Stage & Per-Subroutine Breakdown

All counts below were aggregated from `INFO_TAG` (`@enter:` / `@exit:`) spans in [`dqi.kmb`](file:///home/chitta/Projects/vqcc-2026/data/raw/sample_submission/dqi.kmb) and cross-checked against [`ProosAndZalkaDecoder`](file:///home/chitta/Projects/vqcc-2026/data/raw/verifiers/dqi/dqi_reference_circuit.py#L64-L611).

### 3.1 Top-Level 5-Stage Partition (Exact Sum = `5,725,461` Toffolis)

| Stage | Calls | Total Toffoli (`CCX + CSWAP`) | `CCX` | `CSWAP` | `HMR` | Share of $T$ | Touched Qubit Range (`peak_q`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| Init / Uncompute constants (`gf_iadd`) | 4 | 0 | 0 | 0 | 0 | 0.00% | `q1753..q1766` (1,767) |
| `initial_shift` (69 `shift_step`s) | 1 | 30,912 | 1,932 | 28,980 | 1,794 | 0.54% | `q0..q1815` (1,816) |
| `forward_eea` (222 `eea_step`s) | 1 | 2,109,450 | 1,555,818 | 553,632 | 390,888 | 36.84% | `q0..q1892` (**1,893**) |
| `chien_forney_mbuc` (4,095 `forney_step`s + align) | 1 | 1,444,737 | 1,437,345 | 7,392 | 442,260 | 25.23% | `q876..q1875` (1,876) |
| `reverse_eea` (222 adjoint `eea_step`s) | 1 | 2,109,450 | 1,555,818 | 553,632 | 390,888 | 36.84% | `q0..q1892` (**1,893**) |
| `uncompute_initial_shift` (69 `shift_step`s) | 1 | 30,912 | 1,932 | 28,980 | 1,794 | 0.54% | `q0..q1827` (1,828) |
| **Total** | — | **5,725,461** | **4,552,845** | **1,172,616** | **1,227,624** | **100.00%** | **1,893** |

Notice that `forward_eea` + `reverse_eea` + `initial_shift` + `uncompute_initial_shift` account for **`4,280,724` Toffolis (`74.77%` of total)** purely to compute and uncompute $(\sigma, \omega)$ via 222 synchronized Extended Euclidean Algorithm steps.

### 3.2 Subroutine Breakdown Inside `forward_eea` (Identical Totals in `reverse_eea`)

Each EEA pass executes `n_iters = 3 * (n + 1) + 9 = 222` calls to `eea_step`:

| Subroutine (under `forward_eea`) | Calls | Inclusive Toffoli | `CCX` | `CSWAP` | Exclusive Toffoli | `HMR` | Peak Qubit (`max+1`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `multiply_and_add_or_sub` | 222 | **1,613,222** | 1,449,422 | 163,800 | 3,108 (`iadd`/`isub` on `n_q`) | 292,262 | `1,893` (`q0..q1892`) |
| ↳ `sweep_positions` | 222 | 1,436,954 | 1,273,154 | 163,800 | 163,800 (`cswap`) | 252,302 | `1,893` (`q0..q1892`) |
| &nbsp;&nbsp;↳ `c_gf_mul` (calls `gf_mul` + `c_gf_iadd`) | 16,204 | 1,215,300 | 1,215,300 | 0 | 0 | 194,448 | `1,873` |
| &nbsp;&nbsp;&nbsp;&nbsp;↳ `gf_mul` (`63 CCX` each) | 16,204 | 1,020,852 | 1,020,852 | 0 | 1,020,852 | 0 | `1,873` |
| &nbsp;&nbsp;&nbsp;&nbsp;↳ `c_gf_iadd` (`12 CCX` each) | 16,204 | 194,448 | 194,448 | 0 | 194,448 | 0 | `1,873` |
| &nbsp;&nbsp;↳ `unary_iteration` (4 cursors + endpoints) | 54,670 | 57,854 | 57,854 | 0 | 57,854 | 57,854 | `1,893` |
| ↳ `quotient_div` (2 divisions / `eea_step`) | 444 | 173,160 | 173,160 | 0 | 5,328 (`c_gf_iadd`) | 37,296 | `1,893` (`q828..q1892`) |
| &nbsp;&nbsp;↳ `gf_div` (`gf_inverse_chain` 315 + `gf_mul` 63) | 444 | 167,832 | 167,832 | 0 | 0 | 0 | `1,893` |
| `shift_b_array_right` | 222 | **237,376** | 45,568 | 191,808 | 192,252 (`cswap` + `nf`) | 45,568 | `1,837` |
| ↳ `unary_iteration` | 43,648 | 45,124 | 45,124 | 0 | 45,124 | 45,124 | `1,836` |
| `swap_a_and_b` (`892 CSWAP` + `1 CCX` / step) | 222 | **198,246** | 222 | 198,024 | 198,246 | 222 | `1,821` |
| `update_flag` | 222 | **32,856** | 32,856 | 0 | 25,752 | 29,748 | `1,822` |
| `update_metadata` (`c_iadd_classical`, `nf`) | 222 | **12,432** | 12,432 | 0 | 444 | 9,768 | `1,821` |
| `update_halting_counter` (`flip_if_lt`, `iadd`, `ctrl`) | 222 | **10,656** | 10,656 | 0 | 4,218 | 8,880 | `1,821` |
| `eea_step` FSM overhead (`counter_controls`, `is_c3`, `is_hc_zero`, `update_counter`) | 222 | **4,662** | 4,662 | 0 | 4,662 | 4,440 | `1,809` |
| **Total `forward_eea`** | **1** | **2,109,450** | **1,555,818** | **553,632** | — | **390,888** | **1,893** |

*(Note: in `d=5 gf_mul` under `forward_eea` in the raw trace, `16,648` calls = `16,204` from `c_gf_mul` + `444` from `gf_div`'s outer `gf_mul`, totaling `16,648 * 63 = 1,048,824 CCX`.)*

### 3.3 Subroutine Breakdown Inside `chien_forney_mbuc` and `initial_shift`

| Stage / Subroutine | Calls | Total Toffoli | `CCX` | `CSWAP` | `HMR` | Touched Qubits (`peak_q`) |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **`chien_forney_mbuc`** | **1** | **1,444,737** | **1,437,345** | **7,392** | **442,260** | `q876..q1875` (**1,876**; `953` distinct) |
| ↳ `pre_align_reg_b` (`right_rotate` `n_b`, `left_rotate` `n_B`) | 1 | 3,696 | 0 | 3,696 | 0 | `q1320..q1783` (1,784) |
| ↳ `unalign_reg_b` (adjoint rotation) | 1 | 3,696 | 0 | 3,696 | 0 | `q1320..q1783` (1,784) |
| ↳ `gf_idiv_classical` (unscale Chien regs at end) | 69 | 0 | 0 | 0 | 0 | `q888..q1727` (1,728) |
| ↳ `forney_step` (`351 CCX` / step, gated by `PUSH_CONDITION(is_error[0])`) | 4,095 | **1,437,345** | 1,437,345 | 0 | 442,260 | `q876..q1875` (1,876; `925` distinct) |
| &nbsp;&nbsp;↳ `gf_inverse_chain` (`5 * gf_mul = 315 CCX` / step) | 4,095 | 1,289,925 | 1,289,925 | 0 | 0 | `q888..q1875` (1,876) |
| &nbsp;&nbsp;↳ `gf_uninverse_chain` (HMR uncompute) | 4,095 | 0 | 0 | 0 | 294,840 | `q888..q1875` (1,876) |
| &nbsp;&nbsp;↳ `init_and` (`12`) + `2 * flip_if_equal(12,0)` (`24`) = `36 CCX` / step (+ `del_and` HMR, `gf_phase_by_product` CZ, `gf_imul_classical` CX/SWAP) | 4,095 | 147,420 | 147,420 | 0 | 147,420 | `q876..q1827` (1,828) |
| **`initial_shift`** (69 `shift_step`s; `uncompute_initial_shift` identical) | **1** | **30,912** | **1,932** | **28,980** | **1,794** | `q0..q1815` (1,816) |
| ↳ `left_rotate` / `right_rotate` (12 bit-lanes per step) | 828 | 28,980 | 0 | 28,980 | 0 | `q0..q1803` (1,804) |
| ↳ `c_isub_classical` (`9`) + `flip_if_lt` (`7`) + `flip_if_equal` (`12`) = `28 CCX` / step | 69 | 1,932 | 1,932 | 0 | 1,794 | `q1752..q1815` (1,816) |

---

## 4. Exact Anatomy of the 1,893-Qubit Footprint

Why does `dqi.kmb` use **1,893 qubits** when the input syndrome register `S0..S69` is only **840 qubits**?

From [`ProosAndZalkaDecoder.build_syndrome_decoding_mbuc`](file:///home/chitta/Projects/vqcc-2026/data/raw/verifiers/dqi/dqi_reference_circuit.py#L101-L139) and the exact qubit ID spans in `dqi.kmb`:

| Qubit IDs | Count | Lifetime / Role | Allocation Source |
| :--- | ---: | :--- | :--- |
| `q0..q839` | **840** | Persistent I/O (`S0..S69`, aliased as `reg_a[3..72]`) | Public syndrome registers |
| `q840..q875` | **36** | Persistent EEA padding (`reg_a[0..2]`) | `m = n + 3 = 73` words |
| `q876..q1751` | **876** | Persistent duplicate polynomial array (`reg_b[0..72]`) | Full `73 x 12` second array |
| `q1752..q1791` | **40** | Persistent degree/index counters (`n_A, n_B, n_a, n_b, n_q`, `5 x 8` bits) | `logm = m.bit_length() + 1 = 8` |
| `q1792..q1802` | **11** | Persistent EEA FSM (`flag`: 1, `counter`: 2, `halting_counter`: 8) | Fixed-iteration EEA control |
| **Subtotal Persistent** | **1,803** | **Held live across the entire circuit** | **`963` ancillas + `840` input** |
| `q1803..q1820` | **18** | Per-`eea_step` controls & quotient (`is_c3`: 1, `is_hc_zero`: 1, `ctrl`: 4, `q_i`: 12) | Reused per iteration |
| `q1821..q1892` | **72** | Peak GF($2^{12}$) division scratch in `quotient_div` (`ratio`: 12 + `scaffold`: 60) **or** 4 concurrent `unary_iteration` cursors + `gf_mul` scratch in `sweep_positions` | `init_gf2_div_with_scaffold` (`len(r)=12, len(sc)=60`) |
| *(During Chien/Forney)* `q1803..q1875` | *(73)* | `sigma_prime_inv` (`12`), `located` (`12`), `is_sigma_zero` (`1`), `inverse_chain` scaffold (`48`) | Peak `q` = `1,876` (`q0..q875` untouched!) |
| **Peak Physical Qubits** | **1,893** | `1,803 + 18 + 72 = 1,893` | Verified `max_q + 1 = 1,893` |

Three root causes drive this `2.25x` qubit bloat over `S` (`840` qubits):
1. **Unfolded twin 73-word polynomial arrays (`reg_a` + `reg_b`)**: The synchronized EEA stores both polynomials $A(x), \Lambda_a(x)$ and $B(x), \Lambda_b(x)$ in two separate `73`-coefficient arrays (`1,752` qubits), even though at every step $\deg(r_k) + \deg(\Lambda_k) \le n + 1$ fits inside essentially one array of $n + O(1)$ words (`~852..888` qubits) rather than two.
2. **Storing all 70 syndromes live during `chien_forney_mbuc` for `reverse_eea`**: `chien_forney_mbuc` never touches `q0..q875` (`S0..S69` + `reg_a[0..2]`), yet `963` ancilla qubits remain simultaneously live alongside `840` syndrome qubits because `reverse_eea` must invert `forward_eea` cleanly afterward.
3. **Eager wide scratch (`quotient_div` `72`q + `4` simultaneous `unary_iteration` cursors + `51`q EEA FSM)**: Adds `141` qubits (`51 + 90`) purely for out-of-place division chains and unary tree decoding.

---

## 5. Top 3 Architectural Levers to Target $Q < 900$ and $T < 500{,}000$

Because [`verify_submission_dqi.py`](file:///home/chitta/Projects/vqcc-2026/data/raw/verifiers/dqi/verify_submission_dqi.py) enforces a hard `840`-qubit I/O register `S0..S69`, hitting **`Q < 900`** requires keeping **total concurrent ancillas strictly below 60 qubits** (out of a baseline `1,053` ancillas — a `>17.5x` ancilla reduction), while **`T < 500k`** requires a `>11.5x` Toffoli cut from `5,725,461`. Since score scales as $R(\epsilon_+) \cdot Q^2 \cdot T$, reaching `(Q < 900, T < 500k)` represents a **`>50x` score improvement** (`~2.44e13` $\to$ `< 4.8e11`).

### Lever 1: In-Place Berlekamp–Massey / Syndrome-Folding Inside `S0..S69` (Eliminates `reg_b` `876`q + `forward_eea`/`reverse_eea` `4.22M` $T$)
- **Why baseline fails**: Synchronized EEA uses two `73`-word arrays (`1,752`q), `222` iterations, `444` full $\mathbb{F}_{2^{12}}$ inversions (`quotient_div` = `346k` CCX across forward+reverse), and `444` whole-array `CSWAP`s (`swap_a_and_b` + `shift_b_array_right` = `780k` CSWAP + `91k` CCX).
- **Architectural fix**:
  1. **Fold polynomial workspace into `S0..S69` (or exploit $\deg(r) + \deg(\Lambda) \le n$)**: Notice that in reversible Reed-Solomon decoding, syndromes are processed sequentially/horner-folded in-place so the decoded error-locator coefficients and remainder share the `70`-word `S0..S69` budget rather than allocating a second `876`-qubit `reg_b`, keeping peak live qubits in `840 + <60 < 900`!
  2. **Inversionless Berlekamp–Massey (`n = 70` steps vs `222` EEA steps)**: Eliminates all `quotient_div` chains (`315 + 63 = 378` CCX per division) and `swap_a_and_b` / `initial_shift` rotations, replacing degree-indexed array sweeps with fixed `k = 0..69` discrepancy scalar updates (`delta * B_i`) where degree bounds are statically `min(k//2 + 1, 35)` (less than half of `73` coefficients!).

### Lever 2: Eliminating `chien_forney_mbuc` Division Chains & Exploiting Classical `E_j` Gating (`1.44M` $T$ $\to$ `< 150k` $T$)
- **Why baseline costs `1.445M` $T$ (`89.3%` in `gf_inverse_chain`)**: Inside `forney_step`, `4,095` positions each compute a full Itoh-Tsujii `gf_inverse_chain` on `sigma'(alpha^-j)` (`315` CCX) + `12` CCX `init_and` + `24` CCX `flip_if_equal(12)` = `351` CCX (`1,437,345` total) while allocating `73` scratch qubits (`sigma_prime_inv(12) + located(12) + is_sigma_zero(1) + inverse_chain(48)`).
- **Architectural fix**:
  1. **Direct / MBUC-assisted scalar inversion or phase-kickback without 48-qubit scaffold**: Notice `init_gf2_inverse_with_scaffold` holds `48` scaffold qubits simultaneously across 5 sequential `gf_mul`s purely to uncompute cleanly with `294,840` `HMR`s afterward; decomposing or reusing `gf_mul` workspace in-place with immediate `HMR` per multiplication stage cuts scratch ancillas from `73` down toward `~24` qubits (fitting inside `840 + 60`).
  2. **Evaluate Forney without 4,095 blind full-field inversions (or shared/merged root-test + evaluation)**: Checking `sigma(alpha^j) == 0` takes only `12` CCX (and evaluating `sigma`, `sigma'`, `omega` via `gf_imul_classical` uses `0` Toffolis!). Any formulation that avoids computing `5` `gf_mul`s unless needed — or replaces direct division with a batched/compressed root-location or `gf_mul` with fewer Toffolis (e.g. Karatsuba/composite-tower $\mathbb{F}_{((2^3)^2)^2}$ or $\mathbb{F}_{(2^6)^2}$ instead of generic $63$-CCX schoolbook+reduce, cutting `gf_mul` from `63` CCX to `~36..45` CCX!) — directly slices both the remaining `1.29M` Forney `CCX`s and every EEA/BM multiplication by `~30–43%`.
  3. **Classical `PUSH_CONDITION` batching / precomputed syndrome-free skip**: Notice `error_mbuc[j]` is purely classical! In `dqi_reference_circuit.py`, `forney_step` already skips the `1/4096` zero bytes via `is_error[0]`, and `gf_imul_classical` is classically free (`0` Toffolis) — folding the linear map `M_j` directly into the final parity/Forney projection saves `12` `CCX` per position (`49,140` CCX) if `omega * sigma'^-1` is dotted directly with `E_j` via `CZ`/classical condition rather than computing all 12 bits of `located = is_sigma_zero & omega` first.

### Lever 3: Soft-Failure Pruning & `HMR`/MBUC Uncomputation Discipline (Safe Under $\epsilon_+ < 1/16$)
- **Important mathematical constraint from `verify_submission_dqi.py`**:
  Evaluating the exact tridiagonal DQI error-weight distribution $p_k = w_k^2$ ($m = 4095, l = 35, q = 4096, r = 2016$) shows probability mass is heavily concentrated near $k = 32$:
  - $p_{32} = 0.1839$, $p_{33} = 0.1539$, $p_{34} = 0.0920$, $p_{35} = 0.0277$.
  - Therefore, **truncating decoder radius $t \le 33$ is mathematically invalid** ($p_{34} + p_{35} = 11.97\% > \epsilon_{\max} = 6.25\%$), and even dropping $k = 35$ increases $R(\epsilon_+)$ by $>3.29\times$ (`1.19` $\to$ `> 3.92`), which is rarely net-positive on $R \cdot Q^2 \cdot T$.
- **Where soft-failure pruning *does* pay off**:
  1. **Tight iteration & worst-case guard pruning**: The `222`-step EEA loop (and `69`-step `initial_shift`) is dimensioned for adversarial worst-case zero-leading-coefficient degeneracies across $\mathbb{F}_{2^{12}}$. For random weight-$k \le 35$ errors over $\mathbb{F}_{2^{12}}$, non-trivial degree jumps ($>1$ consecutive zeros in $\mathbb{F}_{2^{12}}$) occur with probability $1/4096 \approx 2.4 \times 10^{-4}$ per event. Pruning adversarial corner-case checks, `halting_counter` overflows, or upper-tail iteration padding whose combined failure probability is $\epsilon_{\text{soft}} \lesssim 10^{-3}$ keeps $R(\epsilon_+)$ near $\sim 1.25$ while cutting loop depth and auxiliary state (`halting_counter` `8`q + `update_halting_counter` `21k` CCX + `initial_shift` `62k` Toffolis).
  2. **Aggressive `HMR` uncomputation of forward intermediate ancillas**: Whenever ancillas represent nonlinear intermediate scalars (discrepancies, inverse chains, threshold bits) rather than the `S` input itself, `HMR` + classically controlled Clifford phase fixups (`CZ` / `Z` `if b`) uncompute them at **0 Toffoli cost**, eliminating much of the mirrored `reverse_eea` overhead (`2.11M` Toffolis).
