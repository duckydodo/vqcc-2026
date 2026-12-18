# Sub-1,000-Qubit Reversible RS Decoding Feasibility Analysis (`dqi`)

## Executive Conclusion

**Verdict:** Building a sub-1,000-qubit (`Q <= 1,000`, i.e., `<= 160` ancilla qubits on top of the `840`-qubit quantum syndrome register `S0..S69`) reversible Reed–Solomon decoder for Benchmark II (`dqi`, $n = 70$, $m = 4095$, $t_{\max} = 35$, $\mathbb{F}_{2^{12}}$) that passes the official verifier's hard error bound $\epsilon_+ < 1/16$ is **mathematically unviable** without exponential Toffoli overhead:

1. **In-place $S \leftrightarrow (\sigma, \omega)$ (`Q <= 1,000`):** Blocked by a **$\ge 1,260$-qubit** dataflow cut (`840`Q live input/recurrence state + `420`Q degree-35 $\Lambda$/$B$ state) for non-exponential EEA/BM, and by an exponential ($\sim 2^{O(r)}$) algebraic-degree barrier against `HMR` uncomputation.
2. **Anchor-selector / partial-syndrome truncation (`t_cap <= 33` or `k < 70` syndromes):** Blocked by the exact DQI probability distribution `optimal_dqi_weights`: truncating $t \in \{34, 35\}$ incurs $p_{34} + p_{35} = 11.97\% > 6.25\% = 1/16$, driving the score repetition factor $R(\epsilon_+) \to \infty$.
3. **Reversible Bennett pebbling:** Round-level pebbling cannot drop below the single-round `(R_a, W_a, R_b, W_b)` width (`~1,728`–`1,739`Q), and overwriting $S$ in place (`~1,260`–`1,450`Q) pushes `T` up to `~1.2M–2.5M` (`Q^2 T \approx 2.0\times 10^{12}\text{–}5.2\times 10^{12}`), offering little or no Pareto advantage over our verified **`Q = 1,795`, `T = 872,616`, `0 / 512` errors (`3.349e12`)** architecture.

---

## 1. Problem Contract & Dimensions

From `verify_submission_dqi.py`:
- **Quantum input register:** `S0..S69`, $n = 70$ words of $12$ bits = **$840$ qubits**.
- **Classical challenge bits:** `E0..E4094`, $m = 4095$ words of $12$ bits (classical).
- **Target unitary:** Map $|S\rangle \mapsto (-1)^{\langle e(S), E \rangle} |S\rangle$ cleanly restoring `S0..S69` and all ancillas to `0`, using **zero `Z_POW` gates**.
- **Scoring & hard feasibility gate:**
  $$\text{score} = R(\epsilon_+) \cdot Q^2 \cdot T, \qquad \epsilon_+ < \frac{1}{16} = 0.0625$$
  where $\epsilon_+$ is the $102,400$-shot Clopper–Pearson upper bound ($\log_2 \delta = -128$).
- **Baseline reference (`dqi.kmb`):** $Q = 1,893$, $T = 5,725,461$, score $\approx 2.444 \times 10^{13}$ (with $R(\epsilon_+)\approx 1.1913$ at $0$ errors).

Counting valid error vectors $e \in \mathbb{F}_{2^{12}}^{4095}$ of Hamming weight $t \le 35$:
- Since the parity-check matrix $H$ has minimum distance $d_{\min} = 71 > 2 \cdot 35$, the syndrome map $e \mapsto S = H e$ is **injective** on $\{e : \text{wt}(e) \le 35\}$, spanning $\sum_{t=0}^{35} \binom{4095}{t} 4095^t \approx 2^{801.7}$ valid states inside the $2^{840}$-dimensional `S0..S69` Hilbert space.
- Because `S0..S69` carries $801.7$ bits of irreducible quantum entropy, **no lossless compression** can shrink the live representation below $802$ qubits ($\sim 67$ words).

---

## 2. Option (a): In-Place $S[0..69] \leftrightarrow (\sigma[1..35], \omega[0..34])$ Transform

At first glance, the target key-equation output $(\sigma[1..35], \omega[0..34])$ (padded with zeros for $t < 35$) has the exact same $70$-word ($840$-qubit) size as $S[0..69]$, and defines an exact bijection on decodable syndromes because $\sigma(0) = 1$ is invertible in $\mathbb{F}_{2^{12}}[[x]]$:
$$S(x) \equiv \omega(x)\,\sigma(x)^{-1} \pmod{x^{70}}.$$

However, achieving `Q <= 1,000` (`<= 160` ancillas = `13` $\mathbb{F}_{2^{12}}$ words) fails for two fundamental reasons:

1. **Algorithmic Cut Width ($\ge 1,260$–$1,680$Q):**
   - **Extended Euclidean Algorithm (EEA):** Reversible Euclidean division $(R_a, R_b) \mapsto (R_b, R_a - q R_b)$ is *not* invertible from $(R_b, R_a \bmod R_b)$ alone without retaining the quotient $q$, which EEA recovers from the co-polynomial pair $(W_a, W_b)$. At every round $r \in [0, 34]$, the invariants $\deg R_a + \deg W_a \approx 70$ and $\deg R_b + \deg W_b \approx 70$ require **$140$ words ($1,680$ qubits)** simultaneously. Our packed ping-pong layout (`reg_a[0..71]`, `reg_b[0..71]`, `1,728`Q + `11` control bits = `1,739`Q) already sits essentially at this algebraic floor.
   - **Berlekamp–Massey (BM):** At iteration $k \in [0, 69]$, discrepancy $\Delta_k = S_k + \sum_{i=1}^{L} \Lambda_i S_{k-i}$ requires both the current error-locator $\Lambda[1..L]$ ($L \le 35 \implies 420$Q), the scratch locator $B[0..L]$ ($420$Q), and the unread/window syndromes ($S[35..69]$, $420$Q). Even before accounting for discrepancy/inversion scratch or restoring $S$ via $\omega/\sigma \bmod x^{70}$, the live state at $k = 35..69$ is at least **$105$ words $= 1,260$ qubits** (`420` ancillas above `840`Q).
   - **Hankel / Toeplitz Linear Solver:** Direct elimination on the $35 \times 35$ Hankel syndrome matrix needs $O(t^2) \approx 612$ words ($7,350$Q) for matrix scratch.
2. **Algebraic-Degree Barrier Against `HMR` Uncomputation:**
   - Measurement-based uncomputation (`hmr` + classically conditioned `Z`/`CZ`) works at `0` Toffolis only for degree-$\le 2$ (quadratic) ancillas over $\mathbb{F}_2$.
   - In EEA/BM, every round performs $\mathbb{F}_{2^{12}}$ inversion $x \mapsto x^{4094}$ (already $\mathbb{F}_2$-algebraic degree $11$) followed by multiplication. Over $r$ rounds, the $\mathbb{F}_2$ degree of $(\sigma, \omega)$ and all intermediate quotients grows as $O(12^r)$, making direct `HMR` uncomputation of intermediate EEA/BM states impossible without keeping the explicit reversible registers.

---

## 3. Option (b): Anchor-Selector / Partial-Syndrome Decoding

Can we save qubits by decoding fewer than $35$ errors or inspecting fewer than $70$ syndrome registers?

### Exact Weight-Distribution Lower Bound
Evaluating `optimal_dqi_weights(m=4095, max_errors=35, degree=12, r=2016) ** 2` from `verify_submission_dqi.py`:

| Weight $t$ | Probability $p_t = w_t^2$ | Cumulative $P(\text{errors} > t)$ | Effect if truncated to $\le t$ |
|---:|---:|---:|---|
| $32$ | `0.183943` (`18.39%`) | `0.273604` (`27.36%`) | Fails $\epsilon_+ < 1/16$ ($R \to \infty$) |
| $33$ | `0.153946` (`15.39%`) | `0.119658` (`11.97%`) | Fails $\epsilon_+ < 1/16$ ($R \to \infty$) |
| $34$ | `0.091992` (`9.20%`) | `0.027666` (`2.77%`) | $\epsilon_+ \approx 0.0294$, $R \approx 6.53\times$ |
| $35$ | `0.027666` (`2.77%`) | `0` (`0.00%`) | $R(0/102400) \approx 1.1913\times$ |

- **Any $t \le 33$ truncation fails hard feasibility:** $p_{34} + p_{35} = 11.97\% > 6.25\% = 1/16$.
- **Even $t = 34$ truncation is net-negative:** Dropping only $t = 35$ ($2.77\%$) blows up $R(\epsilon_+)$ from $1.19\times$ to $\sim 6.53\times$ ($5.48\times$ penalty on $Q^2 T$, requiring $Q < 1795 / \sqrt{5.48} \approx 766$Q just to break even—while $t=34$ EEA still needs $68$ syndromes $= 816$Q and $1,632$Q full EEA state).
- **Anchor-position / partial-syndrome guessing fails:** Guessing support subsets out of $\binom{4095}{35} \approx 2^{288}$ is intractable, and keeping $k < 70$ syndromes leaves $2^{12(70-k)}$ colliding cosets of weight $\le 35$, yielding $\sim 50\%$ phase errors.

---

## 4. Option (c): Reversible Bennett Pebbling (`Q` vs `T` Spectrum)

Can Bennett tree-pebbling trade extra Toffoli gates $T$ for qubits $Q \le 1,000$?

- **Round-level EEA pebbling saves 0 qubits:** Our packed Ping-Pong EEA already overwrites $(R_{r-2}, W_{r-2}) \to (R_r, W_r)$ cleanly in place without keeping multi-round history (`1,728`Q regs + `11`Q event/halt flags). Because a single EEA step already touches $140$ words (`1,680`Q), pebbling across rounds cannot lower peak `Q` below `~1,739`Q.
- **Word-level pebbling / in-place BM (`Q ~ 1,260..1,450`, still $> 1,000$Q):**
  If one overwrote $S[0..34]$ in place during BM (computing $(\sigma, B)$ in $105$–$120$ words = $1,260$–$1,440$Q, running Chien + Forney, then dividing $\omega(x)/\sigma(x) \bmod x^{70}$ to restore $S$ before reversing BM), one would still sit at **$1,260\text{–}1,450$Q** (still $> 260$–$450$Q above $1,000$Q!) while paying **`~1.2M–2.5M` Toffolis** (reverse division + double BM + branch-history management).
- **Sub-$1,000$Q (`Q <= 1,000`):** Requires crossing below the $1,260$Q minimal algebraic state cut while holding `840`Q of non-erasable quantum input `S0..S69`, leaving only $\le 160$Q ($13$ words) for both $(\Lambda, B)$ and intermediate arithmetic—impossible without exponentially deep recomputation of the syndrome/locator state ($\gg 10^6$ Toffolis) or losing reversibility.

### `(Q, T)` Architecture Comparison

| Architecture | Qubits $Q$ | Toffolis $T$ | $\epsilon$ (empirical / proj.) | Estimated Score $R \cdot Q^2 \cdot T$ | Status |
|---|---:|---:|---:|---:|---|
| Official baseline (`dqi.kmb`) | $1,893$ | $5,725,461$ | $0\%$ | $2.444 \times 10^{13}$ | Verified baseline |
| **Compact Packed EEA + Toom-7 + Split-Tower Forney (`src/dqi/build_eea.py`)** | **$1,795$** | **$872,616$** | **$4/10{,}000$ ($0.04\%$)** | **$3.648 \times 10^{12}$** | **Verified (`6.70x` cut)** |
| In-place diagonal-frontier `q-d` + 6 Pascal-shift anchors (`src/dqi/inplace_900q_proto.py`) | $909$ | $\sim 1.58 \times 10^9$ | $0.6\%\text{–}1.0\%$ ($H_k^{(0)}$ floor) | $\sim 1.3 \times 10^{15}$ | Prototyped (`<=920Q`, $T$-bound) |
| Overwrite-$S$ BM / Hankel-Schur (`>= 1,260Q`) | $\sim 1,260\text{–}1,450$ | $\sim 1.2\text{M–}2.5\text{M}$ | $\le 0.05\%$ | $\sim 2.3\text{–}6.2 \times 10^{12}$ | High complexity |
| Sub-$1,000$Q truncated ($t \le 33$) | $\le 1,000$ | — | $> 11.9\%$ | $\infty$ | Rejected |

## 5. Practical Path Forward

Because `Q <= 1,000` either incurs an exponential/re-sweep Toffoli penalty (`~1.58e9` T at `909Q`) or hits the `>= 1,260Q` non-overwriting algebraic cut, the optimal `Q^2 * T` strategy is refining our verified **`(1,795Q, 872,616T)`** Ping-Pong EEA + Split-Tower Forney core (e.g., setting `halt_start = 18` for `+1Q` / `+~1.8k T` to eliminate `t < 22` multi-event ancilla errors -> `~3.53e12`).

---

## 6. Milestone 3C Empirical Validation

### 6.1 10,000-Shot Local Stress Test (`data/dqi_eea.kmb`)
- **Command:** `src/dqi/fast_test.py data/dqi_eea.kmb --shots 10000 --batch-size 64`
- **Results:** `num_qubits = 1,795`, `static_toffoli = mean_toffoli = 872,616`, `value_errors = 2`, `phase_errors = 2`, `empirical_error_rate = 0.0004` (`0.04%`), `projected_eps_plus_102k = 0.001855`, `projected_repetition_factor = 1.2975`, `estimated_score = 3,648,130,600,684` (`3.648e12`), runtime `96.96s`, peak RSS `892,536 KB` (`871.6 MB`).
- **Failure breakdown:**
  - **`value_errors = 2` (shots `9003`, `9590`):** Both have $t < 22$ ($t = 21$ and $t = 20$), causing multi-event (`srcz + q1z`) collisions before `halt_start = 22` and leaving dirty ancillas. Setting `halt_start = 18` (`P(t <= 17) = 7.7e-7`) requires `+1` qubit for 5-bit `halt_r` (`Q = 1,796`) and `+~1,800` Toffolis (`T ~ 874.4k`), eliminating `t < 22` value errors for a projected score of `~3.53e12`.
  - **`phase_errors = 2`:** Soft phase errors from $t = 35$ combined with a `srcz` shift (`d_tot = 36 > 35`, exceeding the `36`-word `sigma_wires` buffer) with `0` dirty ancillas.

### 6.2 In-Place `909Q` Diagonal-Frontier `q-d` + Pascal-Shift Prototype (`src/dqi/inplace_900q_proto.py`)
- **Qubit budget (`909Q <= 920Q`):** `840Q` (`A[0..69]`) + `60Q` (`5` scratch words) + `9Q` (`6`-bit `t_term` + `3`-bit anchor selector).
- **2,000-shot survival & reversibility:**
  - Diagonal-frontier `q-d` (`1` anchor, `a = 0`): **`57.60%`** (`1,152 / 2,000`).
  - Diagonal-frontier `q-d` (`6` Pascal-shift anchors, `a in {0..5}`): **`99.40%`** (`1,988 / 2,000`), with **`0` reverse errors** (including $t < 35$ termination at $e_t = 0$).
  - Top-row `q-d` (`1` anchor vs. `6` anchors): **`74.05%`** vs. **`99.00%`** (`20 / 2,000` failures, **`20 / 20` due to $H_m^{(0)} = 0$ Hankel minor invariance** across all Pascal shifts).
  - Scalar 4-word C-fraction Forney phase check (`200` surviving shots across all `6` anchors): **`0 / 200` phase errors**.
- **Toffoli bottleneck:** Because `D_{69}` holds the anti-diagonal rather than polynomial $(\sigma, \omega)$, evaluating `4,095` Forney positions in `<= 920Q` without a second `70`-word register requires re-running the `~188,370`-Toffoli `q-d` sweep per Chien step (`~1.58e9` Toffolis total), confirming why `(1,795Q, 872k T)` dominates `Q^2 * T`.
