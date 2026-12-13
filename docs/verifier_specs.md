# VQCC 2026 Verifier Specifications

Complete technical specification of the three competition verifiers and the `kickmix` binary/text IR format, verified line-by-line against `data/raw/verifiers/` and `data/raw/kickmix/kickmix.so`.

---

## 1. `kickmix` `.kmb` / `.kmx` Circuit Format & Semantics

### 1.1 Text Format (`.kmx`)
Line-oriented assembly with optional `# ...` comment lines:
- Register declarations:
  - `APPEND_TO_REGISTER q<id> r<reg_id>` / `APPEND_TO_REGISTER b<id> r<reg_id>`
  - `REGISTER r<reg_id> "<name>"`
- Unconditional quantum gates:
  - 1-qubit: `X q<i>`, `Z q<i>`, `R q<i>` (reset / dephase to `|0>`), `Z_POW q<i> <half_turns>`
  - 2-qubit: `CX q<c> q<t>`, `CZ q<a> q<b>`, `SWAP q<a> q<b>`
  - 3-qubit: `CCX q<c1> q<c2> q<t>`, `CCZ q<a> q<b> q<c>`, `CSWAP q<c> q<a> q<b>`
  - Phase: `NEG` (global $-1$ phase flip)
  - Measurement-based uncomputation: `HMR q<i> b<j>` (X-basis measurement: flips shot phase if outcome is 1 and qubit was `|1>`, stores outcome in `b<j>`, resets `q<i>` to `|0>`)
- Classical bit ops & control flow:
  - `BIT_STORE0 b<j>`, `BIT_STORE1 b<j>`, `BIT_INVERT b<j>`
  - `PUSH_CONDITION if b<j>`, `POP_CONDITION`
  - Inline conditioned form: `<GATE> ... if b<j>` (e.g. `CZ q<a> q<b> if b<j>`, `Z q<i> if b<j>`, `NEG if b<j>`, `BIT_INVERT b<k> if b<j>`)
- Metadata:
  - `INFO_TAG "<label>"`

### 1.2 Binary Format (`.kmb` v2, Structure-of-Arrays)
Little-endian binary layout:
1. **Header (104 bytes)**:
   - `0..16`: Magic `d750c7d5c329d326e3cc9f6834f2b8bf`
   - `16..32`: `uint32 version (2)`, `uint32 num_qubits`, `uint32 num_bits`, `uint32 num_registers`
   - `32..104`: 9 `uint64` counts: `(n_opcodes, n_3q, n_2q, n_1q, n_bit_target, n_bit_cond, n_zpow, n_info_tags, n_info_bytes)`
2. **Register Chunks** (`num_registers` records):
   - Each chunk: `uint64 chunk_id (0)`, `uint64 rec_len`, followed by `uint32 name_len`, `uint32 nelem`, `name` (UTF-8), `uint32[nelem]` element IDs (`id | 0x80000000` for `km.q(id)`, `id` for `km.b(id)`).
3. **Data Sections** (`uint64 section_id`, `uint64 byte_len`, `bytes[byte_len]`):
   - `sid=1`: `uint8[n_opcodes]` opcodes (bit `0x80` indicates conditioned `if b<j>`):
     - `0x00`: `NEG` (`0x80`: `NEG if b`)
     - `0x01`: `POP_CONDITION`, `0x81`: `PUSH_CONDITION if b`
     - `0x06`: `INFO_TAG`
     - `0x10`: `Z`, `0x11`: `X`, `0x12`: `R`, `0x13`: `Z_POW` (`| 0x80` for `if b`)
     - `0x20`: `CZ`, `0x21`: `CX`, `0x22`: `SWAP` (`| 0x80` for `if b`)
     - `0x30`: `CCZ`, `0x31`: `CCX`, `0x32`: `CSWAP` (`| 0x80` for `if b`)
     - `0x40`: `BIT_STORE0`, `0x41`: `BIT_STORE1`, `0x42`: `BIT_INVERT` (`| 0x80` for `if b`)
     - `0x50`: `HMR` (`0xd0`: `HMR if b`)
   - `sid=2, 3, 4`: `uint32[n_3q]` qubit indices for 3-qubit gates (`arg0, arg1, arg2`)
   - `sid=5, 6`: `uint32[n_2q]` qubit indices for 2-qubit gates (`arg0, arg1`)
   - `sid=7`: `uint32[n_1q]` qubit indices for 1-qubit gates (`arg0`)
   - `sid=8`: `uint32[n_bit_target]` target classical bit indices
   - `sid=9`: `uint32[n_bit_cond]` condition classical bit indices (for all opcodes with `opcode & 0x80`)
   - `sid=10`: `uint128[n_zpow]` phase angles in units of $2^{-127}$ half-turns ($2^{-128}$ full turns, mod 2 half-turns)
   - `sid=11`: `INFO_TAG` table: `uint64 n_tags`, `uint64[n_tags] end_offsets`, `utf8[n_info_bytes]`

### 1.3 Simulator & Cost Conventions
- `OperationStatistics.num_toffoli_like` = `CCX + CCZ + CSWAP`.
- `Simulator(counting_operations=True)` counts a classically conditioned gate only on shots where its condition bit is 1.
- `reaction_depth()`: longest sequential chain of measurement-conditioned feedback (`HMR`/`BIT_*` -> `if b` / `PUSH_CONDITION`) plus gate dependencies across measurements.

---

## 2. `dfthcsos` (Double-Factorized THC Sum-of-Squares)

- **Entrypoint**: `data/raw/verifiers/dfthcsos/verify.py` (`verify(circuits, factorization=None, tree_edges=None, ...)`).
- **CLI**: `python dfthcsos/verify.py RUN_DIR/ [--salt STR] [--seed N] [--shots-per-address 64] [--format auto|kmb|kmx]`
- **File Contract**:
  - Directory containing `angle_k_0.kmb` .. `angle_k_<K-1>.kmb` (or `.kmx`), where $K = \lceil 75 / J \rceil$, and `submission.npz` (`allow_pickle=False`) with:
    - `U`: `(R, B, 76)`, `W`: `(R, B, C)`, `H2_I`: `(R, C)`, `H1_I`: `()`, `Hsym_lower`: `(2926,)`, `tree_edges`: `(75, 2)` int64 spanning tree rooted at `0` (parent before child).
    - Note: Submitted `H1_I` and `Hsym_lower` are **overwritten** by `FeMoCo76o113e.fixed_shifts.npz`; reference integrals are always `FeMoCo76o113e.fcidump` ($N=76$ orbitals, $\eta=113$ electrons, $E_{\text{upper}} = -22140.27335\text{ Ha}$).
  - Register contract (little-endian `km.q` registers, identical across all `angle_k_k`):
    - `"selection"`: exact width $\lceil \log_2(N + R \cdot B) \rceil$ qubits (12 qubits for baseline $76 + 65 \cdot 60 = 3976$).
    - `"word_0"` .. `"word_{J-1}"`: $J = \text{batch\_size}$ registers of equal width $\beta = \text{brot}$ qubits ($1 \le \text{brot} \le 63$).
    - Remaining qubits are workspace (must start and end in `|0>`, no leftover phase).
    - **No `Z_POW` gates** allowed (phases must be multiples of $\pi$).
- **Oracle Contract**:
  - `ANGLE_k: |a>|z> -> |a>|z XOR delta[k, a]>` with $\delta[0, a] = \text{batch}[0, a]$, $\delta[k, a] = \text{batch}[k, a] \oplus \text{batch}[k-1, a]$.
  - Padding words beyond column $74$ ($N - 1 = 75$) must be zero.
  - Reverse traversal `ANGLE_{K-1} ... ANGLE_0` must restore all previous batches and clear `word_0..word_{J-1}` to `0`.
  - Simulated with `SHOTS_PER_ADDRESS = 64` shots per address ($3976 \times 64 = 254{,}464$ total shots for baseline).
- **Seed & Salt Injection**:
  - `submission_sha256`: SHA-256 of canonical `.kmb` bytes of `angle_k_0..K-1` in order, concatenated with raw `.npy` bytes of `("U", "W", "H2_I", "H1_I", "Hsym_lower", "tree_edges")`.
  - `seed = int(digest_hex, 16)` if `salt == ""` else `int(sha256(f"{digest_hex}{salt}".encode("utf-8")).hexdigest(), 16)`.

### 2.1 Closed-Form Mathematical & Cost Formulas (`dfthcsos`)
1. **Decoded Unit Vectors & Tensors**:
   $$\theta_{a,t} = \pi \cdot \frac{\text{word}_{a,t}}{2^{\text{brot}-1}}, \quad v \leftarrow e_0,\quad (v_p, v_c) \leftarrow (\cos\theta\, v_p - \sin\theta\, v_c,\; \sin\theta\, v_p + \cos\theta\, v_c)$$
   - Rows $0..N-1$: one-body vectors $v_j$. Rows $N..N+RB-1$: two-body vectors $u_b^{(\rho)}$.
   - $X^{(\rho c)}_{pq} = \sum_b w_b^{(\rho c)} u_{b,p}^{(\rho)} u_{b,q}^{(\rho)}$ (symmetrized from lower triangle).
   - $H_{1,\text{THC}} = h^{(1)} - \frac{1}{2}\sum_r (\cdot\, r | r\,\cdot)$ (`tei` stored as `float32`, `oei` as `float64`; `S` rounded to `float32`).
   - $h_1' = H_{1,\text{THC}} - \frac{\eta}{2} S + \beta_1 I - \sum_{\rho c} W^{(\rho c)} X^{(\rho c)}$, eigenvalues $\lambda_j = \text{eigvalsh}(h_1')$.

2. **Accuracy & Acceptance Gates**:
   - `error_1`: $\| \sum_j \lambda_{\pi(j)} v_j v_j^T - h_1' \|_F \le 0.020\text{ Ha}$ (optimal 1-to-1 Hungarian matching on $|\langle v_j, \psi_i \rangle|$).
   - `error_2`: $\| \sum_{\rho c} X^{(\rho c)} \otimes X^{(\rho c)} - \frac{1}{2}(S \otimes I + I \otimes S) - \text{tei} \|_F \le 0.020\text{ Ha}$.
   - $\Lambda = \sum_j |\lambda_j| + \frac{1}{4}\sum_{\rho c} \left(|w_B^{(\rho c)}| + \sum_b |w_b^{(\rho c)}|\right)^2$, where $w_B^{(\rho c)} = W^{(\rho c)} + \sum_b w_b^{(\rho c)}$.
   - $E_{\text{SOS}} = E_{\text{core}} - \eta \beta_1 - \left(\sum_j |\lambda_j| - \sum_j \lambda_j\right) - \frac{1}{2}\sum_{\rho c} (W^{(\rho c)})^2$.
   - $E_{\text{gap}} = E_{\text{upper}} - E_{\text{SOS}}$.
   - $\lambda_{\text{eff}} = \sqrt{E_{\text{gap}} (2\Lambda - E_{\text{gap}})}$ (verified with 100-digit `Decimal` precision).
   - **Hard Constraints** (strict floors — equality fails):
     - $\text{error}_1 \le 0.020\text{ Ha}$, $\text{error}_2 \le 0.020\text{ Ha}$
     - $0 < E_{\text{gap}} < 2\Lambda$
     - $\Lambda > 49.0$ and $E_{\text{gap}} > 3.914898\text{ Ha}$
     - $\max_k \text{ANGLE}_k.\text{num\_qubits} \le 128$ (`QUBIT_CAP`)

3. **Toffoli & Qubit Cost Model (`SpinFreeData_V1`, $\chi = \text{KEEP\_BITS} = 10$, $\beta = \text{brot}$)**:
   - QROM / inverse QROM helpers:
     $$\text{QR}(L, M_1) = \min_{k \in \{\lfloor k^* \rfloor, \lceil k^* \rceil\}} \left\lceil \frac{L}{2^k} + M_1(2^k - 1) \right\rceil, \quad k^* = \max\left(0, \tfrac{1}{2}\log_2\tfrac{L}{M_1}\right)$$
     $$\text{QI}(L) = \min_{k \in \{\lfloor k^* \rfloor, \lceil k^* \rceil\}} \left\lceil \frac{L}{2^k} + 2^k - 1 \right\rceil, \quad k^* = \max\left(0, \tfrac{1}{2}\log_2 L\right)$$
   - **Outer state prep** ($X_o = N + R C$, $b_1 = \lceil \log_2 X_o \rceil + \chi$):
     $$T_{\text{outer}} = 8\lceil \log_2 X_o \rceil + (\text{QR}(X_o, b_1) + b_1) + (\text{QI}(X_o) + b_1 + 1)$$
     $$Q_{\text{outer,pers}} = b_1 + \chi + \lceil \log_2 X_o \rceil + 2, \quad Q_{\text{outer,temp}} = \max(0, \lceil \log_2 X_o \rceil - 2) + \lceil \log_2(X_o / 2^{k_1}) \rceil + 2^{k_1} b_1$$
   - **Inner state prep** ($b_2 = \lceil \log_2 B \rceil + \chi + 1$, $k_2$ reduced from $\text{QR}(RCB, b_2)[0]$ so temp fits below $\beta(N-1)$ and $B \ge 2^{k_2}$):
     $$T_{\text{inner}} = RC\left\lceil \frac{B+1}{2^{k_2}} \right\rceil + 2^{k_2} b_2 + \text{QR}(RC, B+1) + (B+1) + N + b_2 + 8\lceil \log_2(B+1) \rceil$$
     $$Q_{\text{inner,pers}} = b_2 + \chi + \lceil \log_2 R \rceil + 2 + \lceil \log_2(B+1) \rceil + 2$$
     $$Q_{\text{inner,temp}} = \max(0, \lceil \log_2(B+1) \rceil - 2) + \left\lceil \log_2\left(RC \left\lceil \frac{B+1}{2^{k_2}} \right\rceil\right) \right\rceil + (2^{k_2} - 1) b_2$$
   - **Givens rotations**:
     $$T_{\text{givens}} = 2(N - 1)(2\beta - 1)$$
   - **Total Cost & Score**:
     $$T_{\text{total}} = T_{\text{ANGLES}} + T_{\text{outer}} + T_{\text{inner}} + T_{\text{givens}}$$
     $$Q_{\text{total}} = Q_{\text{outer,pers}} + Q_{\text{inner,pers}} + J \cdot \beta + \max(Q_{\text{outer,temp}}, Q_{\text{inner,temp}}, Q_{\text{ANGLES,temp}})$$
     $$\text{score} = \lambda_{\text{eff}} \cdot T_{\text{total}} \cdot Q_{\text{total}}$$
   - **Official Baseline (`R=65, B=60, C=60, brot=12, J=8, K=10`)**:
     - `lambda_eff = 49.30136925057438` (`Lambda = 308.45594`, `E_gap = 3.965477 Ha`, `error_1 = 0.003185 Ha`, `error_2 = 0.018640 Ha`)
     - `T_total = 79480 + 846 + 9461 + 3450 = 93237`
     - `Q_total = (46 + 44) + (8 * 12) + max(370, 544, 11) = 186 + 544 = 730` (`angles_qubits = 119 <= 128`)
     - `score = 3,355,599,588.3155365`

---

## 3. `dqi` (Decoded Quantum Interferometry)

- **Entrypoint**: `data/raw/verifiers/dqi/verify_submission_dqi.py` (`verify(circuit, spec, ...)`).
- **CLI**: `python dqi/verify_submission_dqi.py submission.kmb [--m 4095] [--n 70] [--degree 12] [--r 2016] [--num-shots 102400] [--batch-size 256] [--log2-delta -128] [--salt STR] [--max-workers 4]`
- **File & Register Contract**:
  - Single `.kmb` or `.kmx` circuit file.
  - Exact registers (no extra registers): `S0..S{n-1}` (`km.q`, width `b=12`, total $70 \times 12 = 840$ qubits) and `E0..E{m-1}` (`km.b`, width `b=12`, total $4095 \times 12 = 49{,}140$ bits).
  - Remaining qubits are ancilla (must return to `|0>`). **No `Z_POW` gates allowed**.
  - On each shot: `S0..S{n-1}` restored, ancillas `|0>`, global phase multiplied by $(-1)^{\sum_j \text{popcount}(e_j \& M_j)}$.
- **Salt Injection & Seed Mechanism**:
  - `circuit_hash = sha256(canonical .kmb bytes)`
  - `base_seed = int(circuit_hash, 16)` if `salt == ""` else `int(sha256(f"{circuit_hash}{salt}".encode("utf-8")).hexdigest(), 16)`
  - `SeedSequence(base_seed, pool_size=8)` derives per-batch `(rng_seed, sim_seed)` pairs. Multi-salt sweeps pass `--salt "0"`, `"1"`, ..., `"19"` without modifying verifier code.
- **Cost & Acceptance**:
  - $k = \text{value\_errors} + \text{phase\_errors}$ over $N = 102{,}400$ shots.
  - Clopper-Pearson upper bound $\epsilon_+$ at confidence $1 - 2^{-128}$ must satisfy $\epsilon_+ < 1/16$.
  - $R(\epsilon_+) = \frac{\ln 2}{-\ln(1/2 + 2\sqrt{\epsilon_+})}$.
  - $\text{score} = R(\epsilon_+) \cdot Q^2 \cdot T$, where $Q = \text{num\_qubits}$ and $T = \text{mean Toffoli-like gates per shot}$.

---

## 4. `invsqrt` (Inverse Square Root Phasing)

- **Entrypoint**: `data/raw/verifiers/invsqrt/verify_submission_invsqrt.py` (`verify(circuit, spec, ...)`).
- **CLI**: `python invsqrt/verify_submission_invsqrt.py submission.kmb [--n-p 10] [--shots-per-x 64] [--salt STR] [--seed N]`
- **File & Register Contract**:
  - Single `.kmb` or `.kmx` circuit implementing $|x\rangle|0\rangle \mapsto e^{2\pi i \beta / \sqrt{x}} |x\rangle|0\rangle$ for all $x \in [1, \max_x]$ ($\max_x = 3(2^{10}-2)^2 = 3{,}133{,}452$, `width = 22`, $\beta = 1$, $200{,}540{,}928$ total shots).
  - Exact single register `'x'` of 22 distinct `km.q` qubits; all other qubits are scratch (must return to `|0>`).
- **Salt Injection**:
  - `base_seed = int(circuit_hash, 16)` if `salt == ""` else `int(sha256(f"{circuit_hash}{salt}".encode("utf-8")).hexdigest(), 16)`.
- **Cost & Acceptance**:
  - $|\text{error}(x)| \le \text{tol}(x) = 2^{-24} \beta / \sqrt{x}$ (64-bit fixed-point turns).
  - `Z_POW` classification: half-turns $\equiv 0 \pmod{1/2}$ free (Clifford); $\equiv 0 \pmod{1/4}$ cost $1$ T; others cost $0.56 \log_2(1/\epsilon) + 5.3$ T each, with $\epsilon = \frac{\pi \cdot \text{min\_margin}}{2^{64} \cdot n_{\text{rot}}} > 0$.
  - $C = T_{\text{toffoli}} + (T_{\text{base}} + n_{\text{rot}} (0.56 \log_2(1/\epsilon) + 5.3)) / 4$.
  - $\text{score} = Q \cdot C$, where $Q = \text{circuit.num\_qubits}$.
