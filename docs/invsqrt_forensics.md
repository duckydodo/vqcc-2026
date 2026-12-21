# Benchmark I (`invsqrt`) Verifier & Baseline Forensics

## 1. Exact Problem Contract (`verify_submission_invsqrt.py`)

- **Register schema:** Single quantum register `x` of width `2 * n_p + 2 = 22` qubits (little-endian), distinct qubits only (no classical bits, no other named registers). All other qubits are scratch and must return to `|0>`.
- **Domain:** $1 \le x \le \text{max\_x} = 3(2^{n_p} - 2)^2 = 3{,}133{,}452$ (for $n_p = 10$, $\eta = 218$).
- **Target unitary:**
  $$|x\rangle |0\ldots 0\rangle \longmapsto \exp\!\left(2\pi i\,\theta(x)\right) |x\rangle |0\ldots 0\rangle, \qquad \theta(x) = \frac{\beta}{\sqrt{x}} \pmod 1, \quad \beta = 1.$$
- **Phase tolerance:**
  $$\text{tol}(x) = 2^{-24} \cdot \frac{\beta}{\sqrt{x}} \quad \text{(turns)}.$$
  Compared in 64-bit fixed point (units of $2^{-64}$ turns) via:
  - $r = \lfloor 2^{65} |\beta| / \sqrt{x} \rfloor = \operatorname{isqrt}(\lfloor 2^{130} \beta^2 / x \rfloor)$,
  - $\text{target}(x) = \operatorname{sgn}(\beta)\,((r + 1) \gg 1) \bmod 2^{64}$,
  - $\text{tol}(x) = \min(r \gg 25,\; 2^{63})$.
- **Verification sweep:** Every $x \in [1, 3{,}133{,}452]$ is run `shots_per_x = 64` times (`200,540,928` shots total), seeded with `SHA-256(kmb_bytes || salt)`.

## 2. Exact Cost Formula & `Z_POW` Pricing

- **Toffoli count ($T_{\text{CCX/CSWAP}}$):** Mean `CCX` + `CCZ` + `CSWAP` gates executed per shot.
- **`Z_POW` classification (`z_pow_class(half_turns)`):**
  - **Clifford** (`half_turns % 1/2 == 0`): free (`0` T).
  - **T gate** (`half_turns % 1/4 == 0`): `1` T (`num_t_like`).
  - **Rotation** (Clifford hierarchy level $\ge 4$): priced via mixed fallback synthesis (`arXiv:2203.10064`),
    $$T_{\text{rot}}(\epsilon) = 0.56 \log_2(1/\epsilon) + 5.3 \text{ T per rotation},$$
    where the worst-case synthesis error $n_{\text{rot}} \cdot 2\epsilon$ must fit in the remaining phase margin:
    $$\epsilon = \frac{\pi \cdot \min_x (\text{tol}(x) - |\text{error}(x)|)}{2^{64} \cdot n_{\text{rot}}}.$$
- **Toffoli equivalent ($T_{\text{eq}}$):**
  $$T_{\text{eq}} = T_{\text{CCX/CSWAP}} + \frac{T_{\text{T}} + n_{\text{rot}} \cdot T_{\text{rot}}(\epsilon)}{4}.$$
- **Final score:**
  $$\text{score} = Q \times T_{\text{eq}}, \qquad Q = \text{circuit.num\_qubits}.$$

## 3. Baseline Breakdown (`data/raw/sample_submission/invsqrt.kmb` / `nr_reference_circuit.py`)

### 3.1 Proxy & Reference Metrics
| Metric | Baseline `invsqrt.kmb` (`fast_proxy.py`, 10,240 shots) | Full-domain ref |
|---|---:|---:|
| `num_qubits` ($Q$) | **`260`** | `260` |
| `toffoli_count` (`CCX`/`CSWAP`) | **`7,735.0`** | `7,735` |
| `t_count` / `rotation_count` | **`1.0`** / **`37.0`** | `1` / `37` |
| `rotation_eps` | `1.645e-12` | — |
| `toffoli_equivalent` ($T_{\text{eq}}$) | **`7,987.04`** | `7,987.59` |
| `worst_error_over_tolerance` (`worst_x`) | **`0.4769`** (`2,588,411`) | `0.4769` (`2,588,411`) |
| `score` ($Q \times T_{\text{eq}}$) | **`2,076,631.51`** | `2,076,774` |
| `reaction_depth` / `num_ops` | `4,005` / `62,160` | — |

### 3.2 Qubit Allocation (`nr_reference_circuit.py`)
| Register | Width (qubits) | Role |
|---|---:|---|
| `x` | `22` | Input (normalized in-place to $x_{\text{norm}} = x \cdot 2^{2s}$) |
| `y1` | `40` | Output `p * 2^s` (`wp=29 + n_p=10 + 1`) |
| `flags` | `10` | Unary count $s$ of leading zero pairs |
| `selectors` | `3` | Interval bits `(t_a, t_b, half)` |
| `c0..c3` | `68` | Four 17-bit cubic Horner coefficients/intermediates |
| `square` | `28` | $T(y_0^2)$ |
| `z` | `30` | $T(M \cdot y_0^2)$ and $3 - z$ |
| `scratch` | `30` | Multiplier partial-product buffer |
| Carry / ripple temp | `29` | Internal adder temporaries inside `iadd`/`isub` |
| **Total $Q$** | **`260`** | |

### 3.3 Forward Toffoli Breakdown (`nr_reference_circuit.py`)
| Stage | Forward CCX/CSWAP | Note |
|---|---:|---|
| `normalize` | `120` | 10-step leading-zero-pair detector + lane rotates |
| `select_interval` | `3` | Top 3 bits into `(t_a, t_b, half)` |
| `load_coefficients` | `0` | Pure Clifford XOR network |
| `horner` | `1,071` | 3 column-truncated 14×17 multiplies (`r1, r2, y0`) |
| `square` | `442` | Diagonal CNOT + cross-term multiply |
| `multiply_m` | `1,043` | 22×28 multiply $M \cdot y_0^2$ |
| `correct` | `28` | $z \leftarrow 3 - z$ |
| `multiply_y0` | `867` | 17×30 multiply $y_0 \cdot (3 - z)$ |
| `denormalize` | `300` | Unary-controlled shift of `y1` |
| `phase_by_bits` | `0` (`1` T, `37` rot) | One `Z_POW` per bit of `y1` |
| **Total (fwd / 2×)** | **`3,874` / `7,748`** | Baseline `.kmb` has `7,735` (minor optimizations) |

## 4. Architectural Plan: Pushing Below `50Q` and `2,000T` (`score < 100,000`, `>20x` cut)

Why is the baseline **`260Q × 7,987T = 2.08M`** so wasteful? It stores **four** full-width polynomial registers (`68Q`), **three** full-width NR intermediates (`square=28Q, z=30Q, y1=40Q`), and a `30Q` scratch buffer simultaneously, and runs **both** a cubic Horner evaluation *and* a full Newton–Raphson step in both directions!

Key levers to drop below **`50Q`** and **`2,000T`**:
1. **In-place normalization ($x = 2^{2s} m$, $m \in [1, 4)$) with binary $s$ (`4Q` instead of `10Q` unary):**
   - Replace the 10-bit unary `flags` register (`10Q`) and `300`-CCX `denormalize` with a **4-bit binary exponent `s`** (`0..10`) and a logarithmic barrel shift (`<= 4` stages).
2. **Eliminate the Newton–Raphson step via a single direct piecewise quadratic/cubic Remez polynomial on $m \in [1, 4)$:**
   - A small QROM lookup table (e.g., `K = 64`–`256` segments on the top 6–8 mantissa bits of $m$) gives a degree-2 (quadratic) Remez approximation accurate to **`< 2^-26`** directly in one pass!
   - **Zero** `square` (`-28Q`, `-884T`), **zero** `multiply_m` (`-30Q`, `-2,086T`), **zero** `multiply_y0` (`-1,734T`), and **zero** `correct` (`-56T`).
   - Only need to evaluate $c_0 + c_1 \delta + c_2 \delta^2$ where $\delta$ is only **12–14 bits** wide!
3. **Direct phase-kickback accumulation (no `y1` 40-bit output register!):**
   - Instead of computing and storing `y1` (`40Q`) and then uncomputing it, accumulate each partial product bit $c_j \cdot \delta^j$ directly into **`Z_POW` phase rotations** (conditioned on the shift exponent $s$ or a single shared accumulator), or stream a single small (`<= 16Q`) accumulator.
   - Eliminates `y1` (`-40Q`), `c0..c3` (`-68Q`), and `scratch` (`-30Q`), targeting peak width **`Q ~ 40–48`** (`22` `x` + `4` `s` + `~16–22` streaming arithmetic/phase workspace).
4. **Target budget:** `Q <= 50`, `T_eq <= 2,000` (QROM ~`300–500T` + quadratic evaluation ~`800–1,100T` + phase rotations ~`250T`), giving **`score <= 100,000`** (`>20x` reduction vs. `2,076,774`).
