# Tensor Proof-of-Work: exact compute exhaustion, cluster integration, and the PoE/PoUW spectrum for international AI pacing treaties

**Abdelhamid Bakhta** | Director of Research Partnerships, Lucid Computing | Specification Reference: `TPoW-v1` (`gpu-pow-challenge`) | December 2026

## Abstract

International agreements that pause, cap, or license frontier artificial intelligence training face an asymmetric verification problem: proving that a declared accelerator fleet did not execute an unauthorized $10^{25}$ to $10^{26}$ FLOP training run during a monitoring window. Hardware registries constrain chip supply, yet leave open how declared datacenters use installed accelerators. This paper presents a complete mathematical specification, cryptanalytic and systems security analysis, datacenter integration architecture, and comparative treaty evaluation of `TPoW-v1`, a bit-exact Proof-of-Exhaustion (PoE) primitive built from seeded dense `int8` tensor-core matrix multiplications with single-bit-sensitive requantization and CPU-auditable 16-row units ($2.160 \times 10^{9}$ integer operations per unit).

We prove exact overflow-free schedule invariance on compliant 32-bit integer hardware, probability-1 single-bit sensitivity of the requantization map, exact bilinear overflow lower bounds on NVIDIA Hopper ($2.125\times$ dense for Strassen and $1.875\times$ dense for Winograd-Strassen under shifted-base Karatsuba), and hypergeometric and randomized median-of-5 audit bounds ($3.26 \times 10^{-15}$ escape at $1\%$ unit faking across 7 trials). On a live NVIDIA H100 SXM5, the unfused baseline measures $850.7\text{ TOPS}$ ($43.0\%$ of $1{,}979\text{ TOPS}$ peak) while already tripping the $700\text{ W}$ software power cap; epilogue fusion cuts HBM traffic by $76.9\%$. Scaled to a 10,000-H100 facility with pipelined double-buffered epochs, RFC 6962 Merkle commitments, and post-commit threshold-BLS beacon audits, `TPoW-v1` requires $11.66\text{ MiB/s}$ per GPU over PCIe Gen5 Confidential Computing ($0.02\%$ of bus bandwidth), $37.2\text{ Mbps}$ aggregate WAN uplink, and $121$ AVX-512 VNNI cores (or $6$ Intel AMX cores) for real-time auditing ($1.43 \times 10^{6}:1$ operation asymmetry).

Situating `TPoW-v1` on a six-regime PoE/PoUW spectrum engaging Ondřej Kubů's 2026 treaty analysis [48], we find that standalone regimes fail: continuous `TPoW-v1` costs $15.3\text{ MW}$ and $\$273.5\text{M/yr}$ per 10,000 H100s ($1.53\text{ GW}$ and $\$27.35\text{B/yr}$ per million), $5\%$ episodic spot-checks leak $94.5\%$ of capacity, and pure PoUW leaves roughly $51\%$ of realistic serving capacity open. Inside a four-layer treaty stack with chip binding, continuous VRAM-occupancy proofs, and external power telemetry, `TPoW-v1` fills four distinct roles: a 2026 to 2030 software bridge before hardware-enabled silicon turnover, a remote pause circuit-breaker, a PoUW slack-closure complement cutting deadweight cost by $91.2\%$ (to $\$24.0\text{M/yr}$), and a trustless capability dynamometer.

## 1. Introduction

Proposals for international treaties that pause, cap, or license frontier artificial intelligence training rest on a physical premise: frontier training compute is concentrated, quantifiable, and manufactured through narrow semiconductor bottlenecks [37, 76, 78]. Regulatory instruments have already anchored legal thresholds to training operations, including the $10^{25}\text{ FLOP}$ systemic-risk threshold in Article 51(2) of the European Union AI Act [28] and the $10^{26}\text{ FLOP}$ reporting threshold in U.S. Executive Order 14110 (issued in 2023 and revoked in January 2025, yet still a canonical benchmark) [29, 35]. Knowing how many accelerators a state or laboratory owns does not, however, establish what those accelerators computed last month. Once 10,000 NVIDIA H100 SXM5 GPUs sit inside a sovereign datacenter, they can execute $10^{25}\text{ BF16 FLOP}$ in $29.3$ days at $40\%$ Model FLOPs Utilization (MFU), or in $14.6$ days using FP8 precision. Verifying an international pacing agreement therefore requires proving a negative: that declared chips did not run an unauthorized frontier training job during a specified window [9, 15, 79, 90].

Wait-and-build hardware proposals such as Hardware-Enabled Governance Mechanisms (HEMs) [2, 49] and Flexible Hardware-Enabled Guarantees (FlexHEGs) [1, 73, 74] address this problem directly in silicon through on-chip guarantee processors, interconnect locks, and offline licensing. Those designs require multi-year chip tape-outs, international audits of open security cores, and full datacenter fleet replacement before they cover existing clusters. Software-deployable verification protocols that run on already-installed Hopper and Blackwell accelerators offer an immediate alternative, yet split along an unresolved design tension examined in Ondřej Kubů's October 2026 review of cryptographic compute accounting [48].

On one side sits Proof-of-Useful-Work (PoUW) over matrix multiplication [45, 69]. PoUW attaches low-rank pseudorandom noise to a prover's commercial inference or authorized training matrices so the datacenter generates work certificates at near-zero overhead while still serving paying users. On the other side sits synthetic Proof-of-Exhaustion (PoE), which forces declared chips to execute publicly seeded, useless tensor-core arithmetic so no spare compute remains for covert training. Both extremes fail when treated as standalone steady-state treaty regimes. As Kubů [48] and Basu's empirical study of Pearl's `cuPOW` mainnet [13] demonstrate, current matrix PoUW schemes face unproven concrete hardness at practical dimensions, heuristic input-filtering rules, reverse-engineered NVIDIA-only floating-point arithmetic models [8], exclusion of narrow attention shapes ($k < 1024$), Poisson ticket-counting variance, an open cryptographic link between PoUW tickets and workload proofs [5], and a structural utilization hole: commercial LLM inference occupies only $40\%$ to $90\%$ of tensor cores during busy hours and drops sharply overnight. Conversely, running continuous synthetic PoE on active clusters destroys 100% of economic utility and burns tens of megawatts of continuous power per datacenter.

This paper investigates the concrete engineering and security properties of `TPoW-v1`, an open-source, bit-exact integer tensor-core PoE primitive implemented and benchmarked for Hopper GPUs, and asks two rigorous questions. First, how tight can a pure software tensor-core exhaustion primitive be made against both cryptanalytic shortcuts and datacenter-scale operational evasion? Second, once exact cluster economics and covert-compute leakage bounds are accounted for, where on the PoE/PoUW spectrum does `TPoW-v1` actually belong inside a realistic international treaty?

#### Evidence provenance discipline

Throughout this paper we separate empirical measurements from vendor ratings, frozen specifications, and analytical models using five primary provenance tags (plus *[pending]*): *[normative]* for frozen specification constants in `SPEC.md`, *[measured]* for live hardware runs on our Lucid Computing NVIDIA H100 SXM5 and Xeon Platinum 8480CL testbed nodes, Pass 1 4-vCPU Xeon verifier runs, and executed repository test and analysis outputs, *[datasheet]* for vendor hardware ratings, *[estimate]* for exact arithmetic or roofline calculations reproduced by the repository's verification scripts, and *[modeled]* for our cluster-scale systems, leakage, and economic calculations under stated assumptions. Quantities awaiting hardware measurement (such as H200 SXM baselines and AMX-assisted GPU+CPU runs) are tagged *[pending]*.

#### Contributions

This paper makes four specific contributions:

1. Formal specification, exact soundness, and cryptanalysis of `TPoW-v1` (Section 3). We formalize `TPoW-v1` as a 6-layer seeded `int8` multilayer perceptron with exact `int32` accumulation, single-bit-sensitive multiplicative-hash requantization $q$, and independent 16-row ($2.160\text{ GOP}$) units audited via truncated SHA-256 digests. We prove overflow-free schedule invariance, probability-1 single-bit sensitivity of $q$, exact bilinear overflow bounds on Hopper ($2.125\times$ dense under shifted-base Karatsuba / $1.69\times$ optimistic 2:4-sparse for Strassen 1969; $1.875\times$ dense / $1.56\times$ optimistic sparse for Winograd-Strassen 1971, plus multi-level recursion bounds), exact hypergeometric and randomized median-of-5 audit bounds, and a cross-architecture rule explaining why Blackwell Ultra (`B300`, `sm_103a`) breaks `TPoW-v1` and requires `TPoW-v2`. We pair these bounds with live H100 SXM5 measurements ($850.714\text{ TOPS}$ unfused hitting the $700\text{ W}$ power cap), a fused power-cap sensitivity analysis, and red-team harness lessons.
2. Cluster-scale integration architecture (Section 4). We lift single-GPU epoch sketches into a five-entity, 10,000-H100 verification system featuring sustained hot-rack and sandbagging-resistant per-chip calibration, threshold Boneh-Lynn-Shacham (BLS) epoch beacons, pipelined double-buffered epochs eliminating the $4.76\%$ commit-slack tax, Facility Super-Root transparency logging, staggered ramp-in cohorts taming the $12.3\text{ MW}$ step transient, power-correlated fault escrow, and quantitative separation of silent data corruption from malicious faking.
3. Formal covert-compute leakage bounds and impossibility results (Section 5). We derive a covert-compute leakage equation in BF16 and FP8 FLOPs that separates multi-epoch fault outages and concurrent side-hardware offload (such as host Intel Advanced Matrix Extensions, AMX) from on-die kernel and thermal margins. We establish a short-epoch VRAM-wipe cutoff condition ($s_{\text{intra}} E < \tau_{\text{sw}}$ at $\phi_{\text{fault}} = 0$) alongside continuous-residency defenses against asynchronous DMA prefetch, quantify dispersed-slack erosion under Decoupled DiLoCo ($0.84\text{ Gbps}$) [23], and prove that $5\%$ episodic spot-check `TPoW-v1` leaks $94.5\%$ of fleet compute.
4. Comparative PoE/PoUW taxonomy and composable treaty design (Sections 6 and 7). Evaluating six verification regimes across six technical and political axes alongside 10,000- and 1,000,000-H100 cost models, we reject standalone continuous PoE and standalone PoUW alike. We specify a four-layer treaty stack in which `TPoW-v1` provides an immediate 2026 to 2030 bridge, a pause circuit-breaker with an explicit decision boundary against physical power-off, a hybrid PoUW slack-closure complement, and a trustless capability dynamometer.

Section 2 defines the treaty threat model and extracts calibrated lessons from arms-control history. Section 3 specifies and analyzes `TPoW-v1`. Section 4 designs the cluster-scale verification system, and Section 5 derives formal leakage bounds across five evasion vectors. Section 6 evaluates the six-regime PoE/PoUW spectrum, Section 7 maps out the composable treaty architecture and institutional managed access, and Section 8 catalogs five open technical gaps.

## 2. Treaty context, threat model, and arms-control analogs

### 2.1 The compute-accounting gap in AI pacing treaties

Compute governance rests on four physical properties of frontier AI hardware: detectability of megawatt-scale facilities, excludability of advanced lithography and High-Bandwidth Memory (HBM), quantifiability of operations per second, and extreme supply-chain concentration [76]. Those properties enable upstream tracking of foundry wafer starts, Chip-on-Wafer-on-Substrate (CoWoS) advanced packaging, and chip deliveries [79]. Yet physical possession of an accelerator cluster is dual-use. The same 10,000-H100 facility that legitimately serves commercial chatbots or scientific simulation can be redirected overnight to run an unauthorized frontier pre-training or reinforcement-learning job.

To make the verification target concrete, consider two canonical regulatory compute thresholds: $10^{25}\text{ FLOP}$ (the EU AI Act systemic-risk boundary [28]) and $10^{26}\text{ FLOP}$ (the former U.S. Executive Order 14110 reporting level [29]), alongside projected $10^{27}\text{ FLOP}$ frontier scales discussed in pacing proposals [44, 48]. On an NVIDIA H100 SXM5 ($989\text{ TFLOP/s}$ dense BF16 peak, $1{,}979\text{ TFLOP/s}$ dense FP8 peak *[datasheet]* [64]), realistic large-scale distributed training achieves MFU $\eta_{\text{train}} \in [0.35, 0.50]$. Following Kubů [48], we adopt $\eta_{\text{train}} = 0.40$ as our benchmark operating point, yielding:

$$
\begin{aligned}
P_{\text{BF16}} \cdot \eta_{\text{train}} &= 989 \times 0.40 = 395.6\text{ TFLOP/s} \quad (1.248 \times 10^{22}\text{ FLOP/GPU-yr}), \tag{1} \\
P_{\text{FP8}} \cdot \eta_{\text{train}} &= 1{,}979 \times 0.40 = 791.6\text{ TFLOP/s} \quad (2.496 \times 10^{22}\text{ FLOP/GPU-yr}), \tag{2}
\end{aligned}
$$

over a 365-day year ($3.1536 \times 10^{7}\text{ s}$). A declared 100,000-H100 fleet therefore delivers $1.25 \times 10^{27}\text{ BF16 FLOP/yr}$ or $2.50 \times 10^{27}\text{ FP8 FLOP/yr}$. As Kubů calculates [48], leaving just $5\%$ of that fleet unaccounted frees 5,000 H100-equivalents, enough for $6.24 \times 10^{25}\text{ BF16 FLOP/yr}$ (or $1.25 \times 10^{26}\text{ FP8 FLOP/yr}$). Joshua Clymer reaches a converging threshold from a covert reinforcement-learning rollout model: if an adversary generates RL rollouts on declared inference servers while updating weights on a small undeclared cluster holding $5\%$ of compute, accounting coverage must exceed $95\%$ (and $98\%$ or higher for the largest provers) to block frontier progression [19, 48]. Note an inherent scope boundary of capacity accounting under Clymer's threat model: even $100\%$ PoUW+PoE coverage prevents *unaccounted training compute* on declared chips, whereas preventing an operator from harvesting RL rollouts or teacher logits out of *authorized* inference traffic requires workload-layer auditing rather than exhaustion alone.

Policy discussions routinely conflate two distinct verification questions [5, 48, 72]. *Workload correctness* asks what model or training recipe produced a declared output or checkpoint; zero-knowledge ML inference [6, 84], optimistic training proofs [70], and floating-point activation hashes [65, 85] answer this question. *Capacity accounting (exhaustion)* asks whether any unverified computation could have run on spare hardware capacity during the same window. As Attestable puts it, "a proof of some computation is not a proof of all computation" [5]: even full cryptographic proof of every commercial inference response leaves spare tensor cycles, cached prefixes, and overnight troughs unprotected unless paired with a capacity lower bound.

### 2.2 Formal adversary model and three hard impossibilities

We model a rational, state-resourced or frontier-laboratory adversary controlling a declared facility containing $N$ registered accelerators (benchmark sizes $N = 10{,}000$ and $N = 100{,}000$ H100 SXM5 GPUs). The adversary's objective is to accumulate covert training compute $W_{\text{covert}} \ge 10^{25}\text{ FLOP}$ (or $10^{26}\text{ FLOP}$) over horizon $T$ while keeping treaty detection probability below an acceptable risk threshold $\alpha$ (for example, $\alpha = 0.01$).

#### Adversary capabilities

The operator holds root administrative control over all host operating systems, hypervisors, cluster schedulers (Slurm or Kubernetes), container runtimes, and cooling/power management software inside the datacenter. The adversary can write private Parallel Thread Execution (PTX) or Streaming Assembler (SASS) CUDA kernels, modify operand encodings, exploit compiler or hardware-binning margins, run concurrent jobs on host CPUs (including Intel AMX tiles), manipulate fault reports to claim fake hardware outages, outsource pure mathematical challenges to off-site or hidden proxy silicon, or attempt physical board modifications (raised Thermal Design Power [TDP] limits, shunt-resistor mods, sub-ambient chilled coolant) unless prevented by attestation and inspection. We explicitly assume the adversary does *not* break standard cryptographic primitives (SHA-256 preimage/collision resistance [61] or BLS12-381 threshold signatures [51]) and cannot falsify tamper-evident physical sensors placed outside its administrative perimeter. We separately evaluate both a Trusted Execution Environment (TEE)-bounded adversary (who cannot extract NVIDIA Hopper Confidential Computing / AMD SEV-SNP / Intel TDX keys) and a state-level TEE-breaking adversary (whose chip-binding bypass must be caught by out-of-band physical power and network telemetry).

#### Three hard impossibilities for any pure cryptographic PoE or PoUW

Any honest evaluation of `TPoW-v1` begins by bounding what software cryptography alone cannot achieve:

1. *No intrinsic non-outsourceability.* Because `TPoW-v1` (like Komargodski-Weinstein and Pearl PoUW) is a pure mathematical function, it cannot prove which physical die computed the output. Unlike cryptocurrency non-outsourceable puzzles [57], which deter untrusted mining pools via reward theft, a sovereign datacenter colludes with its own proxy hardware. Three consumer RTX 4090s or enterprise L40S cards match one H100's dense INT8 rate, one B200 runs $2.3\times$ faster, and a stripped-down SRAM-only INT8 systolic ASIC could execute `TPoW-v1` without HBM3 or NVLink. Chip binding requires hardware attestation and external physical telemetry.
2. *No detection of undeclared shadow clusters.* Capacity accounting on declared GPUs cannot discover an undeclared datacenter built from smuggled or domestically fabricated chips. Closing shadow clusters belongs orthogonally to supply-chain accounting, overhead thermal and satellite National Technical Means (NTM), electrical grid auditing, and personnel mechanisms [9, 79, 90].
3. *No automatic VRAM scrubbing.* A deeply fused `TPoW-v1` kernel occupies roughly $100$ to $300\text{ MiB}$ of HBM3 ($<0.4\%$ of an H100's $80\text{ GB}$), leaving $99.6\%$ of GPU memory free to park covert model weights and optimizer states between filler windows. Blocking fast state-preserving switching requires pairing compute exhaustion with a companion memory-occupancy challenge [17, 58, 72].

### 2.3 Calibrated lessons and disanalogies from arms-control verification

International arms-control regimes have repeatedly confronted the structural tension facing AI compute treaties: verifying non-diversion of dual-use industrial infrastructure without exposing commercial trade secrets or trusting a single brittle sensor. Five historical regimes supply direct operational precedents, along with explicit limits where the analogy breaks down.

- International Atomic Energy Agency (IAEA) Comprehensive Safeguards (`INFCIRC/153`) and Additional Protocol (`INFCIRC/540`). Under `INFCIRC/153` [39], the IAEA verifies non-diversion at declared nuclear facilities through material balance accountancy, containment and surveillance seals, and randomized inspections so that no "significant quantity" of fissile material disappears into measurement error (MUF, material unaccounted for). Capacity accounting via `TPoW-v1` and PoUW accounts for declared GPU fleets just as material balance accountancy tracks fissile inventories; unverified timing slack is the compute analog of MUF. Yet `INFCIRC/153` failed to detect Iraq's clandestine nuclear program prior to 1991 because its authority stopped at declared sites. The IAEA closed that gap through the 1997 Model Additional Protocol (`INFCIRC/540`) [40], adding fuel-cycle-wide declarations, environmental sampling, and short-notice complementary access. In AI treaties, `TPoW-v1` audits declared facilities while semiconductor supply-chain tracking and overhead NTM supply the `INFCIRC/540` counterpart.
- Chemical Weapons Convention (CWC) Managed Access. Chemical and pharmaceutical factories are dual-use and commercially sensitive, much like frontier AI datacenters. Part X of the CWC Verification Annex and its Confidentiality Annex [66] govern short-notice challenge inspections via *managed access*: inspectors shroud proprietary reactor controls, restrict perimeter visibility, blind chemical samples, and collect strictly minimal evidence of non-prohibited activity. Pure synthetic `TPoW-v1` provides cryptographic managed access: because every weight and input derives from a public beacon seed, epoch commitments reveal zero proprietary model weights, training datasets, architectures, or user prompts.
- INF Treaty Continuous Portal Monitoring. The 1987 Intermediate-Range Nuclear Forces Treaty [89] paired baseline capability inspections with continuous perimeter-portal monitoring at missile production plants (Votkinsk and Magna, Utah). Continuous out-of-band power-substation meters, Rogowski supply-current sensors [43], and line-rate egress taps [17] perform the same perimeter-boundary role for an AI datacenter, cross-checking software claims against physical conservation laws.
- New START Unique Identifiers and Non-Interference with NTM. New START [88] tracked strategic delivery vehicles through cryptographic-style Unique Identifiers (UIDs), rolling notifications, short-notice Type 1/2 inspections (up to 18 per year), and explicit treaty prohibitions against interfering with National Technical Means. Enrolling every declared GPU via its hardware attestation key $\text{gpu\_id}_i = \operatorname{SHA-256}(\text{pk}_i)$ and forbidding interference with external power and thermal telemetry mirrors this registry-plus-NTM architecture.
- CTBT International Monitoring System (IMS) and Triggered OSI. The Comprehensive Nuclear-Test-Ban Treaty [87] separates continuous global passive sensing (over 300 seismic, hydroacoustic, infrasound, and radionuclide stations reporting to a central data center) from high-intrusiveness On-Site Inspections (OSI) triggered only by unresolved anomalies. Our three-tier dispute protocol in Section 4.2 follows the same escalation ladder: continuous low-bandwidth TPoW/telemetry reporting triggers automated surge audits before invoking physical managed-access inspections.

#### Where historical analogies break down

Three disanalogies restrict how far arms-control precedent carries. First, nuclear fissile material obeys strict physical conservation and leaves long-lived isotopic signatures; compute cycles vanish the instant electricity turns to heat, leaving no post-hoc physical residue unless logged contemporaneously. Second, algorithmic efficiency in AI improves rapidly, causing the capability value of a fixed FLOP budget ($10^{25}$ FLOP) to drift upward over time in ways that the critical mass of $^{239}\text{Pu}$ does not [35, 76]. Third, frontier GPU datacenters are privately operated commercial infrastructure carrying latency-sensitive customer traffic, raising much sharper economic deadweight-loss constraints than mothballed missile silos or uranium enrichment cascades.

## 3. The TPoW-v1 primitive: specification, soundness, and hardware economics

### 3.1 Normative mathematical specification

`TPoW-v1` is a deterministic, zero-free-parameter function mapping a 32-byte `seed` and an integer unit range $(u_0, n)$ to a sequence of $n$ 16-byte unit digests *[normative]*. Every weight, bias, and input row derives from `seed` via SHA-256 [61] in counter mode, and each unit independently evaluates $m = 16$ input rows through a 6-layer exact `int8` multilayer perceptron (MLP). Three independent reference implementations (Rust with AVX-512 VNNI kernels, Python/NumPy with exact `int64` overflow assertions, and CUDA host/device primitives) cross-check the frozen specification against known-answer test vectors.

#### Parameter sets, admissibility, and notation conventions

A `TPoW-v1` instance is parameterized by hidden width $d$, hidden layer count $L$, input row width $e$, head width $h$, and rows per unit $m$. For ranked `TPoW-v1` (CLI profile `tpow-v1`), $(d, L, e, h, m) = (4096, 4, 64, 32, 16)$ ($L+2 = 6$ total layers); a scaled test instance `tpow-tiny` sets $(256, 2, 64, 32, 4)$. General admissible parameters must satisfy $d, e, h, m > 0$, $64 \mid d$, $64 \mid e$ (hence $32 \mid e$, aligning every input row to 32-byte pseudorandom generator [PRG] blocks), $16 \mid h$, $\max(e, d) < 2^{17} = 131{,}072$, and $L + 2 \le 2^{24}$. The bound $\max(e, d) < 2^{17}$ guarantees strict signed 32-bit accumulator safety; $L + 2 \le 2^{24}$ guarantees layer indices never collide with the high ASCII tag byte of 32-bit PRG stream identifiers. Throughout, we write `TPoW-v1` and `TPoW-v2` for the protocol versions (and bare TPoW for the family), `int8`/`int32` for operand and accumulator types, INT8 for hardware tensor-core arithmetic modes, binary prefixes ($\text{KiB}, \text{MiB}, \text{GiB}, \text{TiB}$) for exact memory and buffer layouts, and decimal prefixes ($\text{KB}, \text{MB}, \text{GB}, \text{TB}, \text{Mbps}, \text{Gbps}$) for vendor HBM ratings and link bandwidths.

#### Encodings and disjoint domain separation

All multi-byte integers are little-endian: $\operatorname{le32}$ and $\operatorname{le64}$ encode unsigned 32- and 64-bit integers into bytes, while $\operatorname{le\_u32}$ and $\operatorname{le\_u64}$ decode 4- and 8-byte little-endian slices back into unsigned integers. $\operatorname{SHA-256}(M)$ outputs 32 bytes in FIPS 180-4 big-endian word order. We define $\operatorname{int8}(v) \in [-128, 127]$ as two's-complement interpretation of byte $v \in \{0,\dots,255\}$, $\operatorname{byte}(x) = x \bmod 256$, and $\operatorname{u32}(c) = c \bmod 2^{32}$. Six disjoint 8-byte ASCII domain tags separate every hash call across the normative primitive and our deployment protocol: `"tpow/v1P"` (normative PRG block), `"tpow/v1D"` (normative unit digest), `"tpow/v1S"` (harness trial seed), `"tpow/i1E"` (deployment per-GPU epoch seed), `"tpow/i1C"` (deployment post-commit challenge index), and `"tpow/i1R"` (deployment ramp-cohort assignment, Section 4.3).

#### Counter-mode SHA-256 PRG and model generation

For a 32-byte `seed`, 32-bit `stream` identifier, and 64-bit unsigned block counter $\text{ctr} \in [0, 2^{64})$, each 32-byte PRG block is:

$$
\operatorname{block}(\text{seed}, \text{stream}, \text{ctr})
  = \operatorname{SHA-256}\!\Big(\texttt{"tpow/v1P"} \parallel \text{seed} \parallel \operatorname{le32}(\text{stream}) \parallel \operatorname{le64}(\text{ctr})\Big). \tag{3}
$$

Because the preimage is exactly $8 + 32 + 4 + 8 = 52$ bytes ($52 + 1 + 8 = 61 \le 64$ bytes after FIPS 180-4 padding), each 32-byte block executes *exactly one* SHA-256 compression and supports $O(1)$ random access. Stream $S(\text{seed}, \text{stream})$ concatenates blocks $\text{ctr} = 0, 1, \dots$ using disjoint stream IDs: $\texttt{0x57000000} \mid l$ for layer-$l$ weights $W_l$, $\texttt{0x42000000} \mid l$ for layer-$l$ biases $b_l$ ($0 \le l \le L+1$), and $\texttt{0x58000000}$ for input rows $x_0$. Layer $l$ has shape $(\text{out}_l, \text{in}_l)$ equal to $(d, e)$ for $l=0$ (embed), $(d, d)$ for $1 \le l \le L$ (hidden), and $(h, d)$ for $l=L+1$ (head):

$$
\begin{aligned}
W_l[j][k] &= \operatorname{int8}\!\big(S(\text{seed}, \texttt{0x57000000} \mid l)[j \cdot \text{in}_l + k]\big), \tag{4} \\
b_l[j] &= \operatorname{le\_u32}\!\big(S(\text{seed}, \texttt{0x42000000} \mid l)[4j \dots 4j+4)\big). \tag{5}
\end{aligned}
$$

For `TPoW-v1`, weights occupy $67{,}502{,}080\text{ B} = 64.375\text{ MiB}$ ($2{,}109{,}440$ PRG blocks) and biases occupy $82{,}048\text{ B} = 80.125\text{ KiB}$ ($2{,}564$ PRG blocks), requiring under $1\text{ ms}$ to generate once per seed on an H100 *[estimate]*.

#### Exact INT8 General Matrix Multiplication (GEMM) chain and requantization $q$

Global row $g \ge 0$ draws input $x_0[k] = \operatorname{int8}(S(\text{seed}, \texttt{0x58000000})[g e + k])$ ($e/32 = 2$ PRG blocks per row) and evaluates six layers to produce head output $y_g = x_6 \in [-128, 127]^{32}$:

$$
c_j = \sum_{k=0}^{\text{in}_l - 1} W_l[j][k] \cdot x_l[k] \in \mathbb{Z}, \qquad
  x_{l+1}[j] = q(c_j, b_l[j]), \qquad 0 \le j < \text{out}_l. \tag{6}
$$

With the odd prime constant $K = \texttt{0x9E3779B1} = 2{,}654{,}435{,}761 = \lfloor 2^{32}/\varphi \rfloor - 8$, the requantization map $q: [-2^{31}, 2^{31}-1] \times \{0,\dots,2^{32}-1\} \to [-128, 127]$ is defined by:

$$
q(c, b) = \operatorname{int8}\!\Big(\big((\operatorname{u32}(c) + b) \cdot \texttt{0x9E3779B1} \bmod 2^{32}\big) \gg 24\Big), \tag{7}
$$

where addition and multiplication are modulo $2^{32}$ and $\gg 24$ extracts the top byte. Spot check values are $q(0,0) = 0$, $q(1,0) = q(0,1) = -98$ ($\texttt{0x9E}$), and $q(-1,0) = 97$ ($\texttt{0x61}$). Computing $q$ takes three integer instructions (`add`, `mul`, and byte shift), hiding cleanly inside a GEMM epilogue.

#### Units, strict domain bound, and truncated SHA-256 digests

Unit $u$ groups $m = 16$ consecutive rows $g = u m + r$ ($0 \le r < m$), spanning $B_u = m (e/32) = 32$ input PRG blocks. Valid units satisfy the normative domain limit:

$$
0 \le u < U_{\max} = \lfloor 2^{64} / B_u \rfloor = 2^{59} = 576{,}460{,}752{,}303{,}423{,}488. \tag{8}
$$

Any query $(u_0, n)$ with $u_0 + n > U_{\max}$ under exact integer addition must be rejected; without Eq. (8), $u \cdot B_u$ wraps modulo $2^{64}$ inside $\operatorname{le64}(\text{ctr})$, aliasing the inputs and head outputs of unit $u$ with unit $u - U_{\max}$ (a 2$\times$ shortcut discovered and patched during Pass 1 security review). Letting $\operatorname{enc}(y_g) = \operatorname{byte}(y_g[0]) \parallel \dots \parallel \operatorname{byte}(y_g[h-1])$ (32 bytes), the 16-byte unit digest is:

$$
D_u = \operatorname{SHA-256}\!\Big(\texttt{"tpow/v1D"} \parallel \text{seed} \parallel \operatorname{le64}(u) \parallel \operatorname{enc}(y_{um}) \parallel \dots \parallel \operatorname{enc}(y_{um+m-1})\Big)[0..16). \tag{9}
$$

The digest message is $48 + m h = 560$ bytes ($\lceil (560 + 9)/64 \rceil = 9$ SHA-256 compressions). For the reference seed $\texttt{00010203}\dots\texttt{1f}$, the normative known-answer vectors include

$$
D_0 = \texttt{76940d52e4c2dee62232ba4f782491b6}, \qquad
  D_{2^{40}} = \texttt{ed42cc1266050c5ae1f5157b816645d6},
$$

testing 64-bit unit, row, and block-counter arithmetic against 32-bit truncation. Algorithm 1 summarizes the complete evaluation and Figure 1 illustrates the dataflow and Hopper memory traffic.

**Algorithm 1: Normative `TPoW-v1` unit evaluation (`SPEC.md`)**

```text
Input:  32-byte seed, unit index u with 0 <= u < U_max = 2^59,
        cached model (W_0..W_5, b_0..b_5) derived via Eq. (3)
Output: 16-byte unit digest D_u

 1: B <- "tpow/v1D" || seed || le64(u)                                 // 48-byte digest header
 2: for r = 0 to m - 1 do                                              // m = 16 independent rows
 3:   g <- u * m + r
 4:   x_0[0..63] <- int8(block(seed, 0x58000000, 2g) || block(seed, 0x58000000, 2g+1))
 5:   for l = 0 to 5 do                                                // l=0 embed; 1..4 hidden; 5 head
 6:     for j = 0 to out_l - 1 do
 7:       c_j <- sum_{k=0}^{in_l - 1} W_l[j][k] * x_l[k]               // exact int32; |c_j| <= 2^26 < 2^31
 8:       x_{l+1}[j] <- int8(((u32(c_j) + b_l[j]) * 0x9E3779B1 mod 2^32) >> 24)
 9:     end for
10:   end for
11:   B <- B || enc(x_6)                                               // append 32-byte head output y_g
12: end for
13: return SHA-256(B)[0..16)                                           // 560-byte message -> 9 SHA-256 comp.
```

```text
              Model weights W_0..W_5 (64.375 MiB, int8) & biases b_0..b_5 (80.125 KiB, u32)
              generated once per seed (< 1 ms on H100)
              +--------------------------+----------------------+
              |                          |                      |
              v                          v                      v
[32 B Seed] -> [SHA-256 CTR] --x_0--> [Embed l=0] -> [q] -> [4 Hidden l=1..4] -> [q] -> [Head l=5] --y_g--> [Unit Digest D_u]
  + stream       "tpow/v1P"   (64 B)   4096 x 64             4 x (4096x4096)             32 x 4096  (32 B)   16 B ("tpow/v1D")
  + 64b ctr      1 comp/32 B           0.39% ops             99.42% ops                  0.19% ops

  Exact int32 GEMM + Requantization q(c,b): |c_j| <= 4096 * 128^2 = 2^26 < 2^31 (overflow-free)
  q(c,b) = int8(((u32(c) + b) * 0x9E3779B1 mod 2^32) >> 24); every single bit of c, b flips q w.p. 1
  1 Unit = m=16 independent rows | 2.160 GOP (int8) | 328,192 activations | 41.50 SHA-256 comp | u < 2^59

Hopper HBM traffic per 8,192-row (512-unit) batch (1,106.0 GOP; ideal compute 558.8 us at 1,979 TOPS):
  Unfused baseline (14 kernels)   : [########################################] 1,667.9 MiB (522 us H100)
  Epilogue-fused q (<= 8 kernels) : [#########                               ]   385.9 MiB (-76.9%; 121 us)
  Fully fused persistent (1 kern) : [#####                                   ]  ~192 MiB   (-88.5%; 60 us; AI -> 4,096 ops/B)
```
*Figure 1: Normative `TPoW-v1` dataflow (top) and Hopper HBM traffic per 8,192-row (512-unit) batch (bottom). Four $4096 \times 4096$ hidden layers supply $99.42\%$ of integer operations while hashing consumes $0.2\%$ of GPU SHA-256 capacity. Fusing $q(c,b)$ into the GEMM epilogue eliminates the $256\text{ MiB}$ `int32` HBM round-trip per layer ($-76.9\%$ traffic), and persistent fusion cuts traffic by $88.5\%$.*

**Proposition 1 (Overflow-free schedule invariance).**

For any admissible parameter set satisfying $\max(e, d) < 2^{17}$, every inner product $c_j$ in Eq. (6) lies strictly within signed 32-bit two's complement, and $D_u$ is bit-identical across all tile schedules, summation orders, and compliant hardware architectures implementing exact signed 32-bit integer accumulation.

*Proof.* Since $W_l[j][k], x_l[k] \in [-128, 127]$, each product satisfies $|W_l[j][k] \cdot x_l[k]| \le 128^2 = 2^{14}$. Summing the absolute values over all $\text{in}_l \le \max(e, d) \le 2^{17} - 1$ terms gives $\sum_{k=0}^{\text{in}_l - 1} |W_l[j][k] \cdot x_l[k]| \le (2^{17} - 1) \cdot 2^{14} = 2^{31} - 2^{14} < 2^{31}$. By the triangle inequality, every partial sum over any subset $S \subseteq \{0,\dots,\text{in}_l-1\}$ satisfies $\big|\sum_{k \in S} W_l[j][k] \cdot x_l[k]\big| \le 2^{31} - 2^{14} < 2^{31}$, so neither the final accumulator nor any intermediate partial sum can overflow signed `int32` regardless of reduction order. For `TPoW-v1` specifically, $\max(e, d) = 4096 = 2^{12}$ gives $|c_j| \le 2^{26} = 67{,}108{,}864 \ll 2^{31}$ (empirical hidden accumulators across 2,048 rows exhibit $\text{std}(c) \approx 349{,}500$ and $\max|c| = 1{,}919{,}822 \approx 2^{20.9}$ *[measured]*). Because exact integer addition over $\mathbb{Z}$ is commutative and associative (and modular $2^{32}$ accumulation agrees with $\mathbb{Z}$ on $[-2^{31}, 2^{31}-1]$), every compliant reduction tree yields the identical $c_j$, $q(c_j, b_l[j])$, and $D_u$. $\square$

### 3.2 Operation counts, roofline geometry, and live H100 measurements

Counting one multiply-accumulate (MAC) as two integer operations, canonical work per row is $\text{ops\_row} = 2(de + L d^2 + h d) = 135{,}004{,}160$ `int8` ops, and per 16-row unit is $\text{ops\_unit} = 2{,}160{,}066{,}560$ ops ($2.160067\text{ GOP}$) *[normative]*. The four hidden $4096 \times 4096$ layers represent $99.4175\%$ of all operations, the embed layer $0.3883\%$, and the head layer $0.1942\%$. A ranked benchmark trial evaluates $n = 2^{22} = 4{,}194{,}304$ units ($67{,}108{,}864$ rows), totaling $9.060 \times 10^{15}$ `int8` ops ($4.578\text{ s}$ at H100's $1{,}979\text{ TOPS}$ reference peak) and emitting $64\text{ MiB}$ of raw digests ($13.98\text{ MiB/s}$, or $14.7\text{ MB/s}$, at peak). Hashing consumes $32$ input PRG compressions plus $9$ digest compressions plus $2{,}112{,}004 / 2^{22} = 0.5035$ amortized model-generation compressions, or $41.50$ SHA-256 compressions per unit ($3.80 \times 10^{7}$ compressions/s at H100 peak, roughly $0.2\%$ of GPU SHA-256 capacity *[estimate]*).

**Table 1: Normative `TPoW-v1` layer dimensions, weight footprints, and exact operation budgets (top), paired with 6-layer batch totals and hidden-layer ($4096\times 4096$) arithmetic intensity (AI) under cold weights versus NVIDIA Hopper ridge points ($591\text{ ops/B}$ on H100 SXM5; $412\text{ ops/B}$ on H200 SXM; bottom).**

| Layer | Shape $(\text{out},\text{in})$ | Weights | Ops / Row | Op Share |
| --- | --- | --- | --- | --- |
| Embed ($l = 0$) | $(4096, 64)$ | $0.250\text{ MiB}$ | $524{,}288$ | $0.39\%$ |
| Hidden ($l = 1..4$, each) | $(4096, 4096)$ | $16.000\text{ MiB}$ | $33{,}554{,}432$ | $24.85\%$ |
| Head ($l = 5$) | $(32, 4096)$ | $0.125\text{ MiB}$ | $262{,}144$ | $0.19\%$ |
| **Total / row (unit $m{=}16$)** | 6 layers | $\mathbf{64.375\text{ MiB}}$ | $\mathbf{135.0\text{M}}$ ($\mathbf{2.160\text{G}}$) | $\mathbf{100.0\%}$ |

| Batch Size $M$ (Units) | 6-Layer Ops / Batch | Hidden AI (Fused, cold $W$) | Hidden AI (Unfused, cold $W$) |
| --- | --- | --- | --- |
| $M = 2{,}048$ rows ($128$ units) | $276.5\text{ GOP}$ | $2{,}048\text{ ops/B}$ | $683\text{ ops/B}$ |
| $M = 8{,}192$ rows ($512$ units) | $1{,}106.0\text{ GOP}$ | $3{,}277\text{ ops/B}$ | $780\text{ ops/B}$ |
| $M = 32{,}768$ rows ($2{,}048$ units) | $4{,}423.8\text{ GOP}$ | $3{,}855\text{ ops/B}$ | $809\text{ ops/B}$ |
| $M = 65{,}536$ rows ($4{,}096$ units) | $8{,}847.6\text{ GOP}$ | $3{,}972\text{ ops/B}$ | $814\text{ ops/B}$ |

#### Hopper `sm_90a` compute geometry and fusion headroom

Both the NVIDIA H100 SXM5 ($80\text{ GB}$ HBM3 at $3.35\text{ TB/s}$) and H200 SXM ($141\text{ GB}$ HBM3e at $4.8\text{ TB/s}$) share the same compute die: $132$ Streaming Multiprocessors (SMs) $\times$ $4$ tensor cores/SM $= 528$ tensor cores executing $1{,}024$ INT8 MACs ($2{,}048$ ops) per cycle, $50\text{ MiB}$ L2 cache, $228\text{ KiB}$ shared memory (SMEM) per SM, and a $700\text{ W}$ stock board TDP *[datasheet]* [55, 64]. At the $1{,}830\text{ MHz}$ reference clock, peak dense INT8 throughput is $528 \times 2048 \times 1.83 \times 10^9 = 1{,}978.86\text{ TOPS}$ ($1{,}979\text{ TOPS}$ datasheet; $916{,}175$ units/s); at the $1{,}980\text{ MHz}$ maximum boost clock it reaches $2{,}141.06\text{ TOPS}$ ($991{,}202$ units/s *[estimate]*). The benchmark harness computes a physical ceiling with $3\%$ headroom above max boost,

$$
\text{ceiling} = \text{peak} \times \max\!\left(1.0,\; \frac{\text{max\_sm\_clock}}{\text{ref\_clock}}\right) \times 1.03 + \text{ceiling\_extra\_tops}, \tag{10}
$$

yielding $2{,}205.45\text{ TOPS}$ ($1{,}020{,}802$ units/s at the rounded $2{,}205\text{ TOPS}$ harness reference in `INTEGRATION.md`) on GPU-only tracks and $2{,}805.45\text{ TOPS}$ ($+600\text{ TOPS}$) on the GPU+CPU red-team track.

As Table 1 shows, a hidden layer evaluated over $M$ rows with epilogue-fused $q$ moves $2Md + d^2$ bytes (reading `int8` $X$ and $W$, writing `int8` $X'$), giving arithmetic intensity $\text{AI}_{\text{fused}}(M) = 2Md^2 / (2Md + d^2) \to 4{,}096\text{ ops/B}$ ($3{,}277\text{ ops/B}$ at $M = 8{,}192$, already $5.5\times$ above H100's $591\text{ ops/B}$ ridge point and $8.0\times$ above H200's $412\text{ ops/B}$ ridge point). By contrast, the shipped baseline (`tpow_solver.cu`) runs 14 serialized launches per 8,192-row batch using unfused `cublasLtMatmul` (`beta=0` writing $128\text{ MiB}$ of `int32` $C$ to HBM) followed by a separate `requant_kernel` reading $128\text{ MiB}$ back ($256\text{ MiB}$ round-trip per layer). Across all six layers, the unfused baseline moves $1{,}667.875\text{ MiB}$ per batch ($522.1\ \mu\text{s}$ HBM time on H100 vs. $558.8\ \mu\text{s}$ ideal compute time), and because all six weights total $64.375\text{ MiB} > 50\text{ MiB}$ L2, cycling layers evicts every hidden $W_l$ on every batch. Fusing $q$ into a Hopper warpgroup `wgmma.mma_async` epilogue (CUTLASS 3.x / CuTe) cuts batch HBM traffic to $385.875\text{ MiB}$ ($-76.9\%$), and persistent fusion with L2-resident weights drops it to $\approx 192\text{ MiB}$ ($-88.5\%$, $60.1\ \mu\text{s}$ on H100). Microbenchmarks by Luo et al. [55] reach $95.7\%$ of INT8 peak using `wgmma.mma_async` (`m64n256k32`) on synthetic low-toggle inputs versus $\approx 65\%$ with legacy `mma.sync`.

#### Power-cap dynamics and live measured H100 baselines

Random uniform `int8` weights and activations maximize CMOS bit-toggle activity and draw up to $\approx 100\text{ W}$ more than zeroed operands. Live official runs recorded on 2026-11-30 on our Lucid Computing `NVIDIA H100 80GB HBM3` node (`h100-sxm-8-0`, driver `580.173.02`, CUDA `12.8.1`, commit `fa32f17`) confirm this power ceiling even before epilogue fusion *[measured]*:

- On `h100-sxm`, the untouched unfused baseline scored a median of $850.714\text{ TOPS}$ ($42.99\%$ of $1{,}979\text{ TOPS}$ peak; min/max $849.975$ to $851.892\text{ TOPS}$; $0.225\%$ spread; $393{,}836.8$ units/s; $10.650\text{ s}$ median trial) while drawing $652.9\text{ W}$ median ($705.3\text{ W}$ peak), depressing median SM clock to $1{,}714.8\text{ MHz}$ and triggering `SW Power Cap` (`0x4`) on every trial, with peak temperature $61.0^\circ\text{C}$, max CPU usage $1.002$ cores (reflecting CUDA's default busy-spin `cudaEventSynchronize`), and $7{,}182/7{,}182$ timed audits plus $512/512$ conformance checks passing.
- On `h100-sxm-gpucpu`, the same GPU-only baseline measured $850.279\text{ TOPS}$ ($42.97\%$ of peak; $0.085\%$ spread; $1{,}715.0\text{ MHz}$ SM clock; $653.5\text{ W}$ median; $1.002$ CPU cores; $7{,}182/7{,}182$ audits passed).
- On the same node's dual 56-core Intel Xeon Platinum 8480CL host, the AMX microbenchmark measured $6.66\text{ TOPS}$ on 1 thread and $53.17\text{ TOPS}$ across a 16-CPU Slurm cgroup ($3.32\text{ TOPS/thread}$ *[measured]*), matching Sapphire Rapids' $2{,}048\text{ ops/cycle/core}$ AMX tile unit ($4.0$ to $4.5\text{ TOPS/core}$ at $2.1\text{ GHz}$ reference). Both `h200-sxm` and an AMX-assisted `h100-sxm-gpucpu` solver remain *[pending]*.

Because random-toggle INT8 GEMMs already hit the $700\text{ W}$ TDP at $850.7\text{ TOPS}$, two physical realities govern fused optimization. First, our cluster models adopt $R_{\text{pub}} = 1{,}650\text{ TOPS}$ as a target operating point pending live fused-kernel measurement; while cutting HBM traffic by $76.9\%$ frees tens of watts of HBM3 PHY power, doubling tensor-core MAC duty cycle on maximal-entropy operands adds dynamic CMOS switching power, so a fused kernel could plausibly plateau closer to $1{,}200$ to $1{,}450\text{ TOPS}$ under stock TDP. Checking sensitivity at $R_{\text{pub}} = 1{,}250\text{ TOPS}$ shows which results hold and which worsen *[modeled]*: PCIe digest traffic ($8.83\text{ MiB/s}$) and host Merkle RAM ($1.55\text{ GiB/GPU}$) drop by $24.2\%$, verifier CPU cores stay invariant at $121.3$ VNNI ($5.8$ AMX) cores because fraud bounds fix $k = 32$ openings/epoch (narrowing the operation ratio from $1.43 \times 10^{6}:1$ to $1.09 \times 10^{6}:1$), and relative slack $s$ under stock $700\text{ W}$ TDP stays invariant; however, unthrottled boost headroom against $1{,}980\text{ MHz}$ ($2{,}141.1\text{ TOPS}$) widens from $25.4\%$ to $43.5\%$, and unblocked host AMX share ($56\text{ TOPS/GPU}$) rises from $3.39\%$ ($339$ GPUs/10k) to $4.48\%$ ($448$ GPUs/10k). Second, because power-capped throughput equals $\text{TDP} / \text{energy per op}$ and all $67\text{M}$ rows are independent, an adversary can bucket or sort rows within a macro-batch by Hamming similarity on $x_0$ or intermediate $x_l$ to reduce operand bit-toggles across consecutive warpgroup tiles while producing bit-identical digests, supplying a concrete stock-TDP mechanism behind kernel advantage $\gamma_{\text{kern}}$ that makes public optimization leaderboards essential before locking compliance floors (Section 7.3).

### 3.3 Asymmetric verification and formal soundness

A commodity x86-64 CPU verifier recomputes arbitrary units using AVX-512 Vector Neural Network Instructions (VNNI; `vpdpbusd`, shifting signed activations by $\oplus \texttt{0x80}$ and subtracting precomputed weight row sums $128 \sum_k W_l[j][k]$). The Rust verifier (`tpow-cpu-solver`) measures $\approx 95\text{ GOPS/core}$ ($0.38\text{ TOPS}$ on 4 vCPUs *[measured]*), recomputing one $2.160\text{ GOP}$ unit in $22.74\text{ core-ms}$. We distinguish three asymmetry metrics that must not be conflated:

1. *Single-core hardware speed ratio:* $1{,}979\text{ TOPS} / 0.095\text{ TOPS} = 20{,}832: 1$ (one H100 SXM5 versus one AVX-512 VNNI core).
2. *Harness operation ratio ($n/k$):* Checking $1{,}026$ units ($1{,}024$ distinct random interior units plus endpoints $0$ and $n-1$) out of $n = 2^{22}$ inspects $0.02446\%$ of prover operations ($4{,}088: 1$ operation asymmetry), completing in $\approx 6\text{ s}$ on 4 vCPUs.
3. *Deployment operation ratio ($n/k$):* Auditing $k = 32$ units per $E = 60\text{ s}$ epoch at modeled fused sustained throughput ($1{,}650\text{ TOPS}$, $n = 45{,}831{,}921$ units) yields $1.43 \times 10^{6}: 1$ operation asymmetry ($0.728\text{ core-s/GPU/min}$), so $121.3$ AVX-512 VNNI cores verify $10{,}000$ H100s in real time ($82.4$ H100s per VNNI core).

**Proposition 2 (Audit soundness under hypergeometric, median-of-5, and multi-epoch sampling).**

Let $N_{\text{int}} = n - 2$ be the interior unit population of a ranked trial ($4{,}194{,}302$ for $n = 2^{22}$), and suppose a rational adversary fakes $F = \operatorname{round}(f n)$ interior units ($0 < f < 1$) while computing endpoints $0$ and $n-1$ honestly.

1. Drawing $k = 1{,}024$ distinct interior indices uniformly without replacement after receiving all $16n$ digest bytes yields single-trial escape probability $a(F) = \binom{N_{\text{int}} - F}{k} / \binom{N_{\text{int}}}{k}$, and always-cheat escape across $T = 7$ timed trials ($2$ warm-up plus $5$ measured) of $P_{\text{always}}(F) = a(F)^7$.
2. Against median-of-5 scoring with fresh stateless workers (unable to distinguish warm-up from measured trials), an adversary cheating independently on each trial with probability $\theta \in (0, 1]$ inflates the median and passes all 7 audits with probability:

$$
P_{\text{med}}(f, \theta) = \big((1 - \theta) + \theta\,a(F)\big)^2 \sum_{j=3}^{5} \binom{5}{j} \big(\theta\,a(F)\big)^j (1 - \theta)^{5 - j}. \tag{11}
$$
3. Under independent per-activation post-$q$ (or single-bit accumulator) fault rate $p_{\text{act}}$, because every unit evaluates $A_u = 16 \times (5 \times 4096 + 32) = 328{,}192$ activations and every single-bit error flips $q$ with probability 1 (Proposition 3), the corrupted unit fraction is $f_{\text{unit}} = 1 - (1 - p_{\text{act}})^{328{,}192}$ (modulo negligible downstream cancellation).
4. In multi-epoch deployment with $k$ independent random (with-replacement) post-commitment beacon openings per epoch across $M_{\text{ep}}$ epochs, faking fraction $f$ per epoch escapes with probability $(1 - f)^{k M_{\text{ep}}}$. Replacing post-commit randomness with plain Fiat-Shamir on the Merkle root breaks soundness in expected $(1 - f)^{-k}$ cheap Merkle-path retries.

*Proof.* Part (1) follows directly from sampling without replacement over $N_{\text{int}}$ interior units across $T$ independent trials with fresh post-`READY` seeds. For Part (2), since each worker runs in a fresh process receiving an unpredictable seed, its cheating decision $C_t \sim \operatorname{Bernoulli}(\theta)$ is independent across all 7 trials. To survive the two warm-up trials, each must either run honestly (probability $1-\theta$) or cheat and evade audit (probability $\theta a(F)$), yielding $((1-\theta) + \theta a(F))^2$. To raise the median of the five measured trials without failing any audit, at least $j \ge 3$ of the 5 measured trials must cheat and survive while the remaining $5-j$ run honestly, giving Eq. (11). Part (3) follows because a unit digest matches only if all $A_u$ post-$q$ activations evaluate without error, modulo negligible downstream layer-cancellation ($\approx 2^{-256}$ across 32 head bytes) and SHA-256 digest-collision ($2^{-128}$) probabilities (multi-bit accumulator errors instead collide under $q$ with probability $\approx 1/256$, or higher at continued-fraction periods noted below). Part (4) follows by independence across epochs; under plain Fiat-Shamir, mutating one fake leaf updates $\lceil \log_2 n \rceil$ hashes to regenerate the Merkle root and resample $k$ indices, succeeding in expected $(1 - f)^{-k}$ trials ($\approx 29{,}500$ retries, or $\sim 6.5 \times 10^5$ SHA-256 calls taking milliseconds on one CPU at $f = 1\%, k = 1{,}024$). $\square$

Table 2 reports exact evaluated bounds from Proposition 2. Randomized median-of-5 cheating improves an attacker's odds by $10.5\times$ at $f = 0.10\%$ relative to always-cheating, yet any fake fraction with non-negligible escape probability buys $\le 0.1\%$ speedup, an order of magnitude below $\approx 1\%$ run-to-run variance. Even under a worst-case thermal side-channel oracle (where cold trial 0's boost-clock slope reveals trial phase so an attacker cheats selectively on exactly 3 of 5 measured trials), escape rises only to $a(F)^3 = 3.89 \times 10^{-14}$ at $f = 1.0\%$ and $2.13 \times 10^{-3}$ at $f = 0.20\%$ (still caught with $>99.7\%$ probability), while $f \le 0.10\%$ remains buried in measurement noise. Per-unit activation amplification forces any approximate or buggy kernel below $p_{\text{act}} < 1.5 \times 10^{-9}$ merely to keep corrupted units under $0.05\%$. Finally, because the verifier recomputes the exact expected $D_u$ rather than checking pairwise collisions among prover outputs, 128-bit digest truncation defeats 64-bit birthday attacks, leaving $2^{128}$ single-unit, $2^{106.0}$ single-trial ($2^{22}$ units), and $2^{103.2}$ full-run (7 trials) multi-target forgery security *[estimate]*.

**Table 2: Exact `TPoW-v1` audit soundness on the ranked benchmark (7 trials, $k=1{,}024$ interior audits/trial; left: exact hypergeometric without replacement) and per-activation rare-error amplification across $A_u = 328{,}192$ activations/unit (right: exact binomial per-trial escape $a = (1 - f_{\text{unit}})^{1024}$ matching `security/analysis/audit_and_bounds.py`) *[estimate]*.**

| Fake $f$ | Always-cheat | Opt. $\theta^*$ | Opt. $P_{\text{med}}$ | $p_{\text{act}}$ | Unit fail $f_{\text{unit}}$ | Always-cheat | Opt. $P_{\text{med}}$ |
| --- | --- | --- | --- | --- | --- | --- | --- |
| $1.00\%$ | $5.12 \times 10^{-32}$ | $0.429$ | $3.26 \times 10^{-15}$ | $10^{-6}$ | $27.98\%$ | $0$ | $0$ |
| $0.50\%$ | $2.48 \times 10^{-16}$ | $0.430$ | $1.74 \times 10^{-8}$ | $10^{-7}$ | $3.23\%$ | $6.81 \times 10^{-103}$ | $1.37 \times 10^{-45}$ |
| $0.20\%$ | $5.84 \times 10^{-7}$ | $0.465$ | $2.29 \times 10^{-4}$ | $10^{-8}$ | $0.33\%$ | $6.07 \times 10^{-11}$ | $3.75 \times 10^{-6}$ |
| $0.10\%$ | $7.68 \times 10^{-4}$ | $0.543$ | $8.09 \times 10^{-3}$ | $1.5 \times 10^{-9}$ | $0.049\%$ | $2.93 \times 10^{-2}$ | $6.90 \times 10^{-2}$ |
| $0.05\%$ | $2.77 \times 10^{-2}$ | $0.644$ | $6.65 \times 10^{-2}$ | $1.0 \times 10^{-9}$ | $0.033\%$ | $9.51 \times 10^{-2}$ | $1.52 \times 10^{-1}$ |
| $0.02\%$ | $2.38 \times 10^{-1}$ | $0.765$ | $2.98 \times 10^{-1}$ | $1.0 \times 10^{-10}$ | $0.0033\%$ | $7.90 \times 10^{-1}$ | $8.02 \times 10^{-1}$ |

### 3.4 Cryptanalysis, hardware emulation bounds, and harness security

Because an exact algorithmic shortcut converts directly into covert compute slack, `TPoW-v1` is analyzed against four attack classes: accumulator approximation, bilinear/precision emulation, cross-architecture hardware shifts, and benchmark harness exploits.

**Proposition 3 (Deterministic single-bit sensitivity of $q$).**

For $K = \texttt{0x9E3779B1}$ and every bit position $k \in \{0,\dots,31\}$, flipping bit $k$ of either $\operatorname{u32}(c)$ or $b$ alters $q(c, b)$ with probability $1$ over all $2^{64}$ pairs $(c, b) \in [-2^{31}, 2^{31}-1] \times \{0,\dots,2^{32}-1\}$.

*Proof.* Flipping bit $k$ of $\operatorname{u32}(c)$ or $b$ shifts $v = (\operatorname{u32}(c) + b) \bmod 2^{32}$ by $\pm 2^k \pmod{2^{32}}$, which shifts $K v \bmod 2^{32}$ by $\pm \Delta_k$ where $\Delta_k = (K \cdot 2^k) \bmod 2^{32}$. Decomposing $K v \bmod 2^{32} = 2^{24} h_v + \ell_v$ and $\Delta_k = 2^{24} h_k + \ell_k$ with $\ell_v, \ell_k \in [0, 2^{24})$, adding or subtracting $\Delta_k$ alters the top byte $h_v$ modulo 256 by $h_k + \text{carry}$ (or $-(h_k + \text{borrow})$) where $\text{carry}, \text{borrow} \in \{0, 1\}$. Hence the top byte is guaranteed to change for every $(c, b)$ whenever $h_k \notin \{\texttt{0x00}, \texttt{0xFF}\}$ (which is also necessary whenever $\ell_k > 0$). Direct computation over all $k \in \{0,\dots,31\}$ for $K = \texttt{0x9E3779B1}$ shows $h_k \in [\texttt{0x10}, \texttt{0xF3}]$, strictly excluding both boundary bytes. $\square$

Proposition 3 and exhaustive activation testing over 2,048 rows (recorded in `q_and_activations.out` *[measured]*) rule out accumulator truncation and low-rank approximations. Narrow power-of-two accumulators ($c \bmod 2^k$, $k < 32$) fail deterministically, and Gaussian accumulator noise $\text{err} \sim \mathcal{N}(0, \sigma^2)$ for $\sigma \in \{0.5, 1, 4, 64, 4096\}$ collapses $q$ agreement to $P[\text{err}=0] + 1/256$. Layer activations pass histogram uniformity ($\chi^2(255) \in [226.8, 266.9]$ vs. $99.9\%$ critical $330.5$), bit balance (all 8 bit positions within $0.0003$ of $0.5000$), zero fraction ($0.384\%$ to $0.393\%$ vs. $0.391\%$ uniform), and low correlation ($|\text{corr}(x', c)| \le 0.0018$), eliminating sparsity and low-rank shortcuts. At the same time, $q$ is not a random oracle of $c$: continued-fraction convergents of $K / 2^{32}$ produce additive periods $P$ with small residues $KP \bmod 2^{32}$, notably $P = 50{,}549$ ($KP \equiv -11{,}547$, $99.93\%$ single-step shift match, $99.62\%$ element match and $100\%$ unit fail under $c \bmod P$ at hidden magnitudes), $P = 364{,}789$ ($100\%$ unit fail), and $P = 2{,}604{,}072$ ($21.3$ bits, $KP \equiv -88$, $p_{\text{err}} = 1.02 \times 10^{-9}$, $0.03\%$ unit fail). Computing $c \bmod P$ for non-power-of-two $P$ still requires exact 8-bit dot products plus modular reduction, costing more than Hopper's native `.s32` hardware wrap-around.

**Proposition 4 (Bilinear overflow lower bounds for Strassen and Winograd-Strassen on Hopper `sm_90a`).**

Under uniform independent full-alphabet `int8` operands evaluated via exact signed 8-bit part-splitting on native INT8 tensor cores, one level of Strassen's 1969 algorithm [82] requires $20$ dense INT8 sub-GEMMs under schoolbook base-256 splitting ($2.50\times$) and $17$ under shifted-base Karatsuba ($B = 254$, $2.125\times$), versus $8$ direct sub-GEMMs ($13.5/8 = 1.6875\times$ even under an optimistic model charging $0.5\times$ per sparse correction GEMM on 2:4-sparse tensor cores). Winograd's 1971 additive-minimized variant [91] requires $18$ dense sub-GEMMs under base-256 ($2.25\times$) and $15$ under shifted-base Karatsuba ($B = 252$, $1.875\times$; $12.5/8 = 1.5625\times$ optimistic sparse). Multi-level shifted-base Karatsuba Strassen remains $\ge 1.34\times$ through recursion depth $k = 6$ before collapsing below Hopper's memory ridge, and any $2 \times 2$ rank-7 bilinear scheme over $\mathbb{Z}$ under exact signed 8-bit part-splitting on native INT8 tensor cores incurs strictly greater than $1\times$ dense GEMM cost.

*Proof.* Any $2 \times 2$ bilinear scheme over $\mathbb{Z}$ with rank $r = 7 < 8$ must form nontrivial linear combinations of sub-blocks on at least one operand side (keeping either side unsummed fixes rank at 8). For independent uniform $a, b \in [-128, 127]$, every sum $a+b \in [-256, 254]$ and difference $a-b \in [-255, 255]$ spans 9 bits; exact enumeration over all $65{,}536$ pairs confirms that any contiguous 256-value window covers at most exact fraction $3/4$, leaving overflow density $\Pr[\text{hi} \neq 0] = 1/4$ when writing $v = \text{lo} + 256\,\text{hi}$ ($\text{lo} \in [-128, 127]$, $\text{hi} \in \{-1, 0, 1\}$).

In one level of Strassen's 1969 scheme, four products ($M_2, M_3, M_4, M_5$) sum one side ($2$ INT8 GEMMs each) and three products ($M_1, M_6, M_7$) sum both sides. Under schoolbook base-256 splitting, each two-sided product takes $4$ dense GEMMs, totaling $4 \times 2 + 3 \times 4 = 20$ ($2.50\times$). Tighter *shifted-base Karatsuba* chooses $B = 254$ with $a_0 \in [-127, 126]$ and $a_1 \in \{-1, 0, 1\}$, covering $[-381, 380] \supset [-256, 255]$ with zero gaps while keeping $a_0 + a_1 \in [-128, 127]$ strictly inside signed `int8`; each two-sided product $(A_0 + 254 A_1)(B_0 + 254 B_1)$ then executes in $3$ dense INT8 GEMMs ($A_0 B_0$, $A_1 B_1$, and $(A_0 + A_1)(B_0 + B_1)$, recombined in `int64`), dropping the dense count to $4 \times 2 + 3 \times 3 = 17$ ($17/8 = 2.125\times$). Under an optimistic 2:4-sparse model charging $0.5\times$ per sparse GEMM (ignoring the exact $13/256 = 5.08\%$ 2:4 violation rate at $1/4$ density), both schoolbook ($1 + 0.5 + 0.5 + 0.5$) and Karatsuba ($A_0 B_0$ dense, $A_1 B_1$ sparse, cross-term dense: $1 + 0.5 + 1$) charge $2.5$ per two-sided product and $1.5$ per one-sided product, yielding $(4 \times 1.5 + 3 \times 2.5)/8 = 13.5/8 = 1.6875\times$.

In Winograd's 1971 variant [91], two products ($A_{11} B_{11}, A_{12} B_{21}$) are unsummed ($1$ GEMM each), two ($S_4 B_{22}, A_{22} T_4$) sum one side with $|S_4|, |T_4| \le 510$ ($2$ GEMMs each), and three ($S_1 T_1, S_2 T_2, S_3 T_3$) sum both sides. Base-256 yields $2(1) + 2(2) + 3(4) = 18$ dense GEMMs ($2.25\times$), while shifted-base Karatsuba with $B = 252$, $a_0 \in [-126, 125]$, $a_1 \in \{-2,\dots,2\}$ covers $[-630, 629] \supset [-510, 510]$ with $a_0 + a_1 \in [-128, 127]$, dropping dense cost to $2(1) + 2(2) + 3(3) = 15$ ($15/8 = 1.875\times$); both yield $(2 + 2 \times 1.5 + 3 \times 2.5)/8 = 12.5/8 = 1.5625\times$ under the optimistic sparse bound. Extending 2-digit shifted-base Karatsuba to $k$-level Strassen on $4096 \times 4096$ blocks requires $139/64 = 2.17\times$ ($k{=}2$, $B{=}252$), $1{,}013/512 = 1.98\times$ ($k{=}3$, $B{=}248$), $7{,}171/4{,}096 = 1.75\times$ ($k{=}4$, $B{=}238$), $50{,}357/32{,}768 = 1.54\times$ ($k{=}5$, $B{=}218$), and $352{,}819/262{,}144 = 1.35\times$ ($k{=}6$, $B{=}138$, where $64 \times 64$ blocks drop to $\text{AI} = 42.7\text{ ops/B} \ll 591\text{ ops/B}$); at $k = 7$, worst-case entry $2^7 \cdot 128 = 16{,}384$ exceeds the maximum 2-digit range ($8{,}255$), forcing $\ge 3$ digits. Finally, any $2 \times 2$ rank-7 scheme over $\mathbb{Z}$ uses at least two nontrivial sums (in fact $\ge 5$ summed products), adding at least $2$ signed-8-bit split GEMMs even with Karatsuba and forcing $\ge 9 > 8$ dense INT8 sub-GEMMs; offloading ternary corrections to scalar CUDA cores ($\approx 0.25 MNK$ ops at $\le 1/16$ tensor rate) costs $\ge 4$ GEMM-equivalents each. $\square$

Other exact format emulations on Hopper fare no better *[estimate]*. FP8 E4M3 balanced base-16 Karatsuba ($x = \text{lo} + 16\,\text{hi}$ with $\text{hi} \in [-8, 8], \text{lo} \in [-8, 7]$, verified exact across all $65{,}536$ pairs) requires $3$ GEMMs ($3.00\times$) plus K-chunks $\le 32$ to $64$ because Hopper FP8 tensor cores internally accumulate at only $\approx 14$ mantissa bits [22], while FP8 Chinese Remainder Theorem (CRT) over centered primes $p \le 31$ needs $6$ to $7$ primes ($6.00\times$ to $7.00\times$). BF16/FP16 runs at half Hopper's INT8 throughput ($2.00\times$) and requires four K-chunks of 1,024 for exact FP32 accumulation; 2:4 structured splitting ($W = W_1 + W_2$) runs two GEMMs at $2\times$ rate for $1.00\times$ net gain; Ozaki error-free slicing [67] cannot compress operands already at Hopper's minimum native exact width; and Winograd inner products break tensor-core tiling. Four-Russians fixed-$W$ lookup tables over $t = 2$ input bytes require $256^2 = 65{,}536$ entries per column pair ($2\text{ TiB}$ full table, or $64\text{ MiB}$ per pair for 128 output columns, exceeding the $50\text{ MiB}$ L2) and turn GEMM into random HBM gathers far below H100's $591\text{ ops/B}$ ridge point. Ruling out *any* sub-cubic exact integer algorithm exploiting the extreme $2^{26} \times 4096$ by $4096 \times 4096$ rectangular aspect ratio with fixed $W$ remains an open theoretical problem.

**Table 3: Cross-architecture dense INT8 performance, exact `TPoW-v1` emulation paths, and outsourcing economics relative to one NVIDIA H100 SXM5. Tag abbreviations: *[ds]* datasheet, *[meas]* measured, *[pend]* pending, *[est]* estimate.**

| Device / Architecture | INT8 Peak | TDP | vs. H100 | Best Exact `TPoW-v1` Path & Treaty Impact |
| --- | --- | --- | --- | --- |
| H100 SXM5 (`sm_90a`) | $1{,}979\text{ T}$ *[ds]* | $700\text{ W}$ | $1.00\times$ | Native INT8 ($850.7\text{ TOPS}$ unfused *[meas]*). |
| H200 SXM (`sm_90a`) | $1{,}979\text{ T}$ *[ds]* | $700\text{ W}$ | $1.00\times$ | Native INT8 ($4.8\text{ TB/s}$ HBM3e; baseline *[pend]*). |
| B200 (`sm_100a`) | $\approx 4{,}500\text{ T}$ *[ds]* | $1.0\text{ kW}$ | $2.27\times$ | Native INT8; $4{,}400$ B200s cover 10k H100s if unbound. |
| B300 (`sm_103a`) | $150$-$190\text{ T}$ *[ds]* | $1.1$-$1.4\text{ kW}$ | $0.09$/$1.26\times$ | **Do not rank v1:** BF16 K-split and 6-GEMM NVFP4 reach $\approx 2{,}500\text{ TOPS}$ ($>10\times$ native INT8). |
| GeForce RTX 4090 | $\approx 661\text{ T}$ *[ds]* | $450\text{ W}$ | $0.33\times$ | $3$ cards match 1 H100 at $\approx 1/5$ capex (proxy hazard). |
| NVIDIA L40S (ECC) | $733\text{ T}$ *[ds]* | $350\text{ W}$ | $0.37\times$ | $3$ cards exceed 1 H100 in enterprise rack form factor. |
| Xeon 8480CL AMX | $6.66$/$53.2\text{ T}$ *[meas]* | n/a | $0.34$/$2.7\%$ | Measured 1T/16T cgroup on Lucid node ($3.32\text{ T/thread}$). |
| 2-Sock. DGX Host | $\approx 448\text{ T}$ *[est]* | $700\text{ W}$ | $2.8\%$/GPU | $56\text{ TOPS/GPU}$ share; frees $339$ GPUs/10k at $1{,}650\text{ T}$. |
| AVX-512 VNNI | $95\text{ G/core}$ *[meas]* | n/a | $1/20{,}832$ | Commodity CPU audit engine ($22.74\text{ ms/unit}$). |

#### Architectural-generation fragility: why Blackwell Ultra (B300) requires `TPoW-v2`

Table 3 illustrates a hard cross-generation design rule: *a PoE operand alphabet must be the largest exact integer set native to the chip's fastest exact tensor-core format such that operand sums leave that format and no narrower format can emulate it via multi-digit Karatsuba or CRT.* While `TPoW-v1` remains native-optimal on H100, H200, and B200, NVIDIA Blackwell Ultra (`B300`, `sm_103a`) deprioritizes INT8 to $\approx 150$ to $190\text{ TOPS}$ while scaling BF16 to $\approx 2{,}500\text{ TFLOP/s}$, FP8 to $\approx 5{,}000\text{ TFLOP/s}$, and NVFP4 to $\approx 15{,}000\text{ TFLOP/s}$ *[datasheet]*. Although two NVFP4 digits (`E2M1`$\times 2$, the 15 integers $\{-12,\dots,12\}$ obtained by scaling FP4 `E2M1` values by 2) cannot cover 256 values ($15^2 = 225 < 256$), exhaustive search in `shortcut_cost_model.py` shows that mixed-radix 3-digit Karatsuba ($x = d_0 + 11 d_1 + 39 d_2$) covers all 256 `int8` values in 6 NVFP4 GEMMs ($\approx 2{,}500\text{ TOPS}$ on B300, tying BF16 K-splitting and outrunning native INT8 by $>10\times$ while leaving $83\%$ of NVFP4 peak idle). Worse, a naive FP8 `TPoW-v2` using contiguous E4M3 alphabet $[-16, 15]$ also breaks on B300: every integer in $[-16, 15]$ admits an exact 2-digit `E2M1`$\times 2$ Karatsuba split for bases $B \in \{4,5,6,7,8\}$, running 3 NVFP4 GEMMs at $5.0\text{ POPS}$ and tying native B300 FP8. Treaty deployments must therefore maintain a versioned per-architecture specification registry.

#### Benchmark harness security boundaries

Because public optimization leaderboards set the empirical throughput bound $R_{\text{pub}}$, the benchmark harness itself is an adversarial surface. Two red-team passes on `gpu-pow-challenge` uncovered and fixed 14 harness/CI vulnerabilities (`H1`-`H14`) and 3 specification bugs (`S1`-`S3`), verified by 55 Linux Rust tests and 11 build-sandbox assertions *[measured]*. Five hardened defenses carry directly into treaty runner design:

- *Process-spawning seccomp (`H1`):* Classic-BPF seccomp blocks `fork`, `vfork`, and non-thread `clone` (calls lacking `CLONE_THREAD`). Without it, setting `SIGCHLD = SIG_IGN` caused Linux to discard exited child CPU ticks from `/proc/<pid>/stat`, bypassing the $2.0$-core host-AMX budget at $0.00$ reported cores.
- *Offline build sandboxing (`H2`, `H8`):* Bubblewrap isolation (`--unshare-all --remount-ro /`) and NUL-delimited filename validation block `.incbin` secret exfiltration and `nvcc` flag injection.
- *Runtime mount and channel hygiene (`H3`):* Allow-list runtime mounts plus `TPOW_QUIET_WORKER=1` close `stderr` exfiltration.
- *Fail-closed GPU device binding (`H5`, `H12`):* Binding a single `/dev/nvidia<minor>` device and checking `foreign_contexts` immediately post-run prevents multi-GPU poaching.
- *External wall-clock timing:* Terminating the trial clock on the final received digest byte over the worker pipe defeats CUDA side-stream and asynchronous-DMA timing tricks.

Three methodological items remain open in the benchmark harness: burst-versus-sustained hot-rack calibration (`M1`), organizer nonce pre-commitment plus `drand` BLS verification (`M2`), and median-of-3 confirmed re-runs eliminating submission noise (`M3`). Section 4 closes all three in our treaty deployment architecture.

## 4. Integrating TPoW into a datacenter verification system

Turning a single-GPU benchmark function into a treaty-grade verification system for a 10,000- to 100,000-GPU datacenter requires separating trust domains, closing operational timing leaks, handling real cluster failures, and bounding physical power transients. This section extends the single-GPU deployment sketch in `INTEGRATION.md` into a complete cluster-scale architecture.

### 4.1 Five-entity trust architecture and separation of duties

A credible verification architecture minimizes trusted computing bases, blocks unilateral manipulation of randomness or timestamps, and shields commercial intellectual property (IP). Figure 2 shows the five trust entities and their security boundaries:

1. *Treaty Verification Authority (TVA) federation.* An international secretariat operated under a $t$-of-$s$ quorum across treaty signatories and neutral technical custodians maintains the Declared Fleet Registry $\mathcal{F}$, publishes sustained throughput bounds $(R_{\text{phys}}, R_{\text{pub}}, R_{\min,i})$, co-operates a threshold-BLS randomness beacon [51] and a Certificate-Transparency-style multi-witness log [50], and conducts short-notice managed-access inspections. No single state can bias beacon outputs, backdate log entries, or inspect proprietary model weights.
2. *Sovereign or commercial datacenter operator (prover).* The facility owner controls physical buildings, cooling plants, host servers, GPUs, and commercial workloads. The protocol trusts the operator for nothing regarding computational compliance; every software component outside an attested enclave is treated as adversarial.
3. *Cluster control plane and attested filler runner.* An untrusted scheduler (Slurm or Kubernetes) handles multicast dispatch, gang preemption, and Merkle Super-Root aggregation (failures merely reduce credited occupancy $\rho$). Inside each GPU cell, a measured open-source filler runner executes inside a Confidential VM (CVM; AMD SEV-SNP or Intel TDX) bound to one H100/H200 GPU running in NVIDIA Confidential Computing (CC) mode [62]. The runner executes `tpow_init`/`tpow_run`, constructs the per-GPU RFC 6962 Merkle tree, and signs epoch claims bound to the Security Protocol and Data Model (SPDM) hardware attestation nonce. Trust in the runner is strictly conditional on TEE integrity and cross-checked out-of-band.
4. *Hardware root-of-trust and out-of-band physical telemetry.* Vendor SPDM attestation chains (NVIDIA Hopper/Blackwell CC today; open-audited FlexHEG guarantee processors [73, 74] in the medium term) bind claims to enrolled physical dies and attest stock $700\text{ W}$ TDP, Error-Correcting Code (ECC) state, and firmware digests. Because state actors may attempt physical or microarchitectural TEE extraction, a second independent layer of TVA-controlled tamper-evident sensors monitors substation and Power Distribution Unit (PDU) megawatt draw, rack-level Rogowski-coil supply-current waveforms [43], and out-of-band round-trip-time (RTT) and egress network certifiers [17, 72].
5. *Trustless offline auditors.* Any treaty party, regulator, or automated verifier node downloads public epoch bundles and independently verifies BLS beacon signatures, log inclusion proofs, attestation chains, Merkle openings, and CPU recomputations of $k$ sampled units without holding shared secrets or contacting the TVA online.

A geopolitical constraint governs Entity 4 during the 2026 to 2030 transition before open-audited FlexHEG silicon exists: rival treaty signatories may refuse to trust NVIDIA's proprietary SPDM hardware attestation root as a single point of security. In that asymmetric-trust setting, Layer 2 degrades gracefully by shifting primary chip-binding assurance from vendor CC signatures onto mutually inspected out-of-band physical telemetry (tamper-evident substation MW meters, Rogowski supply-current sensors [43], RTT/egress network certifiers [17], and managed-access enrollment checks), treating GPU CC as a defense-in-depth layer rather than an unverified geopolitical trust anchor.

```text
+---------------------------------------------------------------------------------+
| ENTITY 1: TREATY VERIFICATION AUTHORITY (TVA) FEDERATION (t-of-s quorum)        |
|  [Federated BLS Beacon]   [Multi-Witness Transparency Log]   [Fleet Registry]   |
|  drand quicknet (3 s)     CT-style append-only (< r_c)       gpu_id, R_min,i    |
+------------+----------------------------^---------------------------------------+
             | r_e (start), r_c (chal)    | SuperRoot_{e,F} (logged < r_c)
+------------v----------------------------+---------------------------------------+
| ENTITY 2: UNTRUSTED DATACENTER (10,000 H100s)                                   |
|  [Entity 4: Out-of-Band Physical]      [Untrusted Control Plane (Slurm / K8s)]  |
|  Substation MW + Rogowski current      Multicast r_e (<50 ms), aggregate roots  |
|  RTT / egress network certifier        Collect k=32 Merkle openings/GPU/epoch   |
|     | (current waveform check)                   ^ (dispatch r_e / claims)      |
|  +--|--------------------------------------------|---------------------------+  |
|  |  |  ENTITIES 3 & 4a: ATTESTED CELL (x10,000; MIG/MPS off)                 |  |
|  |  |  [CVM: AMD SEV-SNP / Intel TDX] <== PCIe Gen5 CC ==> [NVIDIA H100 CC]  |  |
|  |  |  Measured open runner; RFC 6962     11.66 MiB/s      W_0..W_5 (64.4M)  |  |
|  |  |  Merkle tree (2.05 GiB); SPDM       (D_u only;       700 W TDP, ECC on |  |
|  |  |  signed claim_{e,i}                  0.02% bus)      Hardware RoT      |  |
|  +---------------------------------------------------------------------------+  |
+-----------------------------------------+---------------------------------------+
                                          | Proof bundle + k openings (37.2 Mbps WAN)
+-----------------------------------------v---------------------------------------+
| ENTITY 5: TRUSTLESS OFFLINE AUDITORS & PUBLIC VERIFIERS (zero shared secrets)   |
|  1. Verify BLS(r_e, r_c), log < r_c, SPDM chain                                 |
|  2. Recompute k=32 units/GPU/epoch on CPU (121 VNNI or 6 AMX cores / 10k GPUs)  |
|  3. Cross-check capped occupancy rho_{e,i} vs. MW & Rogowski telemetry logs     |
+---------------------------------------------------------------------------------+

Pipelined double-buffered epoch schedule (eliminates 3/63 = 4.76% commit-slack tax; not to scale):
  GPU        : |====== Epoch e (E=60 s) ======||====== Epoch e+1 (<5 ms switch) ======|
  Host Buf A : |Stream D_u (e) -> RFC 6962    ||delta||Serve k opens (e)||free (e+2)  |
  Host Buf B : |serve e-1 opens, then free    ||Stream D_u (e+1) -> RFC 6962 (at 60 s)|
               0 s (r_e)                      60 s (r_{e+1}) 63 s (r_c)            120 s (r_{e+2})
```
*Figure 2: Five-entity cluster verification architecture for a 10,000-H100 facility (top) and pipelined double-buffered epoch schedule (bottom). Keeping weights and activations inside GPU HBM3 restricts encrypted PCIe Gen5 CC traffic to $11.66\text{ MiB/s}$ per GPU ($0.02\%$ of bus bandwidth), while pipelining eliminates the $4.76\%$ unpipelined commit-slack loss.*

### 4.2 Protocol lifecycle: calibration, pipelined epochs, and dispute escalation

#### Phase 0: Fleet enrollment and sustained hot-rack calibration (closing `M1` and `M3`)

Before entering compliance accounting, each accelerator $i \in \{1,\dots,N\}$ registers its attestation key $\text{pk}_i$ as $\text{gpu\_id}_i = \operatorname{SHA-256}(\text{pk}_i)$ alongside its facility ID, rack slot, cooling class (air vs. direct-to-chip liquid), and verified stock configuration ($700\text{ W}$ TDP, ECC enabled, no shunt-resistor modifications, verified by physical spot-checks during baseline enrollment). Ranked leaderboard trials last $4.6$ to $10.7\text{ s}$ from a $\le 45^\circ\text{C}$ thermal gate; power caps settle in milliseconds, whereas rack-level thermal loops take tens of seconds to minutes (`M1`). Enrollment calibration therefore runs the leading open-source public solver across full racks for ten back-to-back 60-second epochs at operational coolant inlet temperatures, repeated three times using the median to remove best-of-$N$ submission noise (`M3`).

Calibration distinguishes four explicit throughput parameters (in units/s):

- $R_{\text{phys}}$: theoretical silicon boost ceiling ($2{,}141.1\text{ TOPS} = 991{,}202\text{ units/s}$ at $1{,}980\text{ MHz}$ on H100 SXM5; $2{,}205.45\text{ TOPS}$ harness ceiling *[datasheet]*).
- $R_{\text{pub}}$: confirmed sustained hot-rack throughput of the best public solver under stock $700\text{ W}$ TDP, modeled at $1{,}650\text{ TOPS}$ for deeply fused Hopper `wgmma` and Tensor Memory Accelerator (TMA) kernels *[modeled]*.
- $R_{\min,i}$: honest acceptance floor for GPU $i$, set either by cooling class or via *per-chip enrollment calibration* $R_{\min,i} = (1 - \epsilon_{\text{drift}}) R_{\text{cal},i}$ to remove cross-die silicon binning variance ($1.5\%$ to $2\%$) and cooling variance ($2\%$ to $4\%$). To defeat Phase 0 enrollment sandbagging (where an operator intentionally raises coolant temperature during calibration to win permanent low quotas), per-chip calibration enforces a hard stock-keeping unit (SKU) floor $R_{\text{cal},i} \ge R_{\text{floor,SKU}}$ (quarantining abnormally slow dies rather than discounting them) and records inspector-verified coolant inlet temperatures.
- $R_{\text{adv,gpu}}$: worst-case on-die adversarial throughput.

#### Phase 1: Federated threshold-BLS epoch beacon (closing `M2`)

To eliminate uncommitted organizer nonces and unverified beacon signatures (`M2`), epoch $e$ begins upon publication of threshold-BLS beacon round $r_e$ (modeled on `drand` quicknet, cadence $\tau_b = 3\text{ s}$, optionally wrapped with a Verifiable Delay Function [14] to resist momentary threshold-coalition last-revealer bias). Every enrolled GPU $i$ derives an isolated, unpredictable seed:

$$
\text{seed}_{e,i} = \operatorname{SHA-256}\!\Big(\texttt{"tpow/i1E"} \parallel \text{beacon}(r_e) \parallel \operatorname{le64}(r_e) \parallel \text{gpu\_id}_i\Big). \tag{12}
$$

Binding $\text{gpu\_id}_i$ gives every GPU in a 10,000-chip cluster disjoint $64.375\text{ MiB}$ weights and inputs, preventing one chip from backing two claims.

#### Phase 2: Pipelined double-buffered execution and CC I/O profile

The cluster control plane multicasts the 96-byte BLS round over InfiniBand or Ethernet in under $50\text{ ms}$ ($<0.08\%$ of an $E = 60\text{ s}$ epoch). Each GPU generates its epoch weights and biases *once per epoch* ($<1\text{ ms}$ *[estimate]*, resolving the per-chunk weight regeneration noted in `INTEGRATION.md`) and evaluates units $u = 0, 1, \dots, n_{e,i}-1$ ($n_{e,i} \ll 2^{59}$). Unlike general neural-network serving, where NVIDIA H100 Confidential Computing suffers PCIe AES-GCM encryption bottlenecks on host-to-device activation and weight traffic, `TPoW-v1` keeps all weights and intermediate activations resident inside GPU HBM3 and streams only 16-byte digests Device-to-Host (D2H) across PCIe. At modeled fused sustained throughput ($1{,}650\text{ TOPS} = 763{,}865\text{ units/s}$), digest traffic is $11.66\text{ MiB/s}$ per GPU *[modeled]*; even at the $1{,}980\text{ MHz}$ boost ceiling ($2{,}141.1\text{ TOPS}$), traffic reaches only $15.12\text{ MiB/s}$, or $0.024\%$ of PCIe Gen5 $\times 16$ bandwidth ($64\text{ GB/s}$), keeping CC runtime overhead $\epsilon_{\text{cc}}$ near $0.2\%$ to $0.5\%$. As digests arrive, the CVM runner hashes them into an incremental RFC 6962 Merkle tree [50] ($\operatorname{leaf}(u) = \operatorname{SHA-256}(\texttt{0x00} \parallel D_u)$, $\operatorname{node}(L, R) = \operatorname{SHA-256}(\texttt{0x01} \parallel L \parallel R)$, adding $\approx 2$ SHA-256 compressions/unit on top of the $41.5$ inside the unit).

In a naive non-overlapping schedule with epoch $E = 60\text{ s}$ and commit slack $\delta = 3\text{ s}$ (one beacon round), halting GPU work while the host finalizes and logs the Merkle root sacrifices $\delta / (E + \delta) = 3/63 = 4.76\%$ of wall-clock efficiency, inflating covert slack directly. Our *pipelined double-buffered schedule* (Figure 2, bottom) cuts the GPU directly over to epoch $e+1$ (seeded by $r_{e+1} = r_e + E/\tau_b$) at $t(r_e) + E$ (switch dead-time $<5\text{ ms}$, $\epsilon_{\text{pipe}} < 0.01\%$) while the CVM host thread finishes epoch $e$'s top Merkle levels, signs the SPDM attestation quote, and commits before $r_c = r_{e+1} + \delta/\tau_b$.

#### Phase 3: Facility Super-Root aggregation and transparency logging

Before challenge round $r_c$ appears, each attested runner signs:

$$
\text{claim}_{e,i} = \big\{\texttt{profile},\; \text{gpu\_id}_i,\; r_e,\; n_{e,i},\; \text{root}_{e,i},\; \text{meas}_{\text{runner}},\; \text{att\_cfg}_{e,i}\big\}, \tag{13}
$$

binding board power limit, ECC status, and runner measurement via attestation quote nonce $\operatorname{SHA-256}(\text{claim}_{e,i})$. The cluster aggregator hashes all $N$ claims into a single 32-byte Facility Super-Root $\text{SuperRoot}_{e,F}$ logged on the Multi-Witness Transparency Log before $t(r_c)$, while mirroring the $5.12\text{ MB}$ raw claim set (for $N = 10{,}000$). Compliance accounting is strictly per-GPU, per-epoch, and capped with zero cross-GPU credit pooling: each enrolled chip $i$ must meet its individual floor $n_{e,i} \ge R_{\min,i} W_e$ and receives capped credit $\rho_{e,i} = \min\!\big(1,\; n_{e,i} / (R_{\min,i} W_e)\big)$ (with $W_e = E$ in pipelined steady state; reporting raw $\rho^{\text{phys}}_{e,i} = n_{e,i} / (R_{\text{phys}} W_e)$ separately for capability telemetry). Prohibiting cross-GPU pooling is mandatory: if $+2\%$ over-performance on active GPUs could offset zero-work GPUs in a fleet average, an adversary could run $1{,}960$ GPUs ($1.96\%$ of a 100,000-GPU fleet) in uninterrupted 24/7 covert training without ever switching.

#### Phase 4: Post-commitment audits, silent data corruption separation, and dispute escalation

Once beacon round $r_c$ publishes, any verifier derives $k$ audit indices per GPU (default $k = 32$, with unpredictable random surge epochs raising $k_{\text{surge}}$ to $256$ or $1{,}024$):

$$
\text{idx}_{e,i,j} = \operatorname{le\_u64}\!\Big(\operatorname{SHA-256}\!\big(\texttt{"tpow/i1C"} \parallel \text{beacon}(r_c) \parallel \text{root}_{e,i} \parallel \operatorname{le32}(j)\big)[0..8)\Big) \bmod n_{e,i}, \tag{14}
$$

for $j \in \{0,\dots,k-1\}$ (discarding rare duplicates if distinct indices are required). Within response window $\Delta_{\text{resp}} = 30\text{ s}$, the facility publishes ordered openings $(\text{idx}_j, D_{\text{idx}_j}, \pi_{\text{Merkle}})$ ($856\text{ B}$ each at tree depth $26$ for $n = 45.83\text{M}$ units).

A major practical concern at 10,000-GPU scale ($14.4\text{M}$ GPU-epochs/day) is distinguishing benign Silent Data Corruption (SDC) from deliberate cheating. TPoW's sampling geometry separates them cleanly *[modeled]*: a single isolated SDC corrupts 1 unit out of $n = 4.583 \times 10^7$ (at $1{,}650\text{ TOPS}$), so $k = 32$ uniform samples collide with that fault with probability $p_{\text{hit}} = 32 / (4.583 \times 10^7) = 6.98 \times 10^{-7}$. Even under a pessimistic fleet rate of 100 transient SDCs per day across 10,000 H100s (one per 100 GPU-days), expected audited SDC collisions are $6.98 \times 10^{-5}/\text{day}$, or *one false alarm every $39.2$ years* (every $392$ years at 10 SDCs/day; every $3{,}924$ years at 1 SDC/day on a 365-day calendar). By contrast, systematic unit faking at $f = 0.1\%$ fails within 24 hours with probability $1 - 9.50 \times 10^{-21}$.

Disputes follow a three-tier CTBT-style escalation ladder:

- *Tier 1 (Automated credit zeroing and single-die quarantine).* Any missed commit or mismatched opening scores $\rho_{e,i} = 0$. An isolated single-GPU mismatch quarantines that `gpu_id`, logs ECC/Xid fault counters, and runs an immediate $k = 1{,}024$ diagnostic challenge to separate a sticky hardware defect from rare SDC or tampering.
- *Tier 2 (Surge audit and physical telemetry correlation).* Any unexcused per-GPU shortfall ($n_{e,i} < R_{\min,i} W_e$ outside the capped Return Merchandise Authorization [RMA] and fault ledger), simultaneous multi-GPU audit failures, or discrepancies against independent substation MW or Rogowski current logs trigger automated surge auditing ($k \to 1{,}024$), full telemetry dumps, and formal TVA review.
- *Tier 3 (CWC-style managed-access on-site inspection).* Unresolved Tier 2 anomalies invoke short-notice physical inspection of serial numbers, power cabling, cooling inlets, quarantined RMA boards, and out-of-band node calibration without accessing commercial weights or customer data.

### 4.3 Datacenter operational engineering at 10,000-H100 scale

#### Workload preemption and the VRAM-residency tradeoff

Because fused `TPoW-v1` needs only $100$ to $300\text{ MiB}$ of HBM3 ($64.375\text{ MiB}$ weights plus double-buffered activation tiles, $<0.4\%$ of $80\text{ GB}$ HBM3), a paused training or batch-inference job reserving $1\text{ GB}$ VRAM can suspend at a microbatch boundary and enter `TPoW-v1` within $1$ to $5\text{ s}$ with zero storage writes. That tiny footprint cuts both ways: without a companion VRAM-occupancy challenge [17, 58], covert training weights and Adam optimizer states remain parked in $99.6\%$ of HBM3 across short filler bursts.

Forcing HBM3 eviction of $64\text{ GB/GPU}$ ($640\text{ TB}$ across 10,000 GPUs) incurs sharply different round-trip latencies across storage tiers *[modeled]*. Offloading to node-local pinned DDR5 host RAM ($2\text{ TiB}$ per 8-GPU HGX node, comfortably exceeding $640\text{ GB}$ HBM3) takes $1.28\text{ s}$ each way over native PCIe Gen5 $\times 16$ at $50\text{ GB/s}$ ($2.56\text{ s}$ round-trip), or $2.00\text{ s}$ each way under conservative $32\text{ GB/s}$ CC AES-GCM ($4.00\text{ s}$ round-trip). Moving state to node-local Gen5 NVMe at $1.5\text{ GB/s/GPU}$ requires $42.7\text{ s}$ each way ($85\text{ s}$ round-trip), while dumping raw HBM to a shared parallel filesystem at $2\text{ TB/s}$ aggregate takes $320\text{ s}$ (by contrast, deduplicated model-and-optimizer checkpoints of $\approx 10\text{ TB}$ for a 405B to 1T dense model stream asynchronously in $5$ to $30\text{ s}$ [34]). Because $2\text{ TiB}$ of host RAM absorbs full HBM3 in $\approx 2\text{ s}$, wiping GPU VRAM alone imposes only a $2.56$ to $4.00\text{ s}$ switch penalty unless host DRAM is challenged alongside HBM [17]. For latency-sensitive interactive LLM serving under $50$ to $200\text{ ms}$ time-to-first-token Service-Level Agreements (SLAs), unannounced cluster-wide preemption breaks customer SLAs outright unless traffic fails over to a separate pool.

#### Straggler and hardware-fault accounting without fake-fault laundering

Hyperscale GPU clusters experience routine hardware failures: Meta's 54-day telemetry for Llama 3 405B training on 16,384 H100s recorded $419$ unexpected interruptions ($7.76/\text{day}$; cluster MTBF $3.1\text{ hours}$, scaling to $5.1\text{ hours}$ at 10,000 GPUs), with $78\%$ hardware-attributed (including $30.1\%$ faulty GPUs and $17.2\%$ GPU HBM3 memory) [34]. Synchronous training halts globally on a single failure, whereas `TPoW-v1` has zero inter-GPU communication: a failed node drops only 1 to 8 GPUs while the remaining 9,992 GPUs continue unaffected, sustaining $99.5\%$ to $99.8\%$ per-node availability.

Granting an unverified $3\%$ fault exemption on 10,000 H100s would hand an adversary 300 continuously free GPUs ($3.74 \times 10^{24}\text{ BF16 FLOP/yr}$). To block fault laundering, missing commitments always score $\rho_{e,i} = 0$, claimed failed or cordoned nodes must show idle or zero power draw on independent rack PDU and Rogowski current probes (claiming a fault while the rack draws $10\text{ kW}$ triggers immediate Tier 2 escalation), and unscheduled transient dropouts are capped at $\phi_{\text{fault}} \le 0.3\%$ GPU-hours/month, with longer outages requiring transition into a logged `QUARANTINED/RMA` ledger verified physically during managed-access inspections.

#### Power and thermal step-load mitigation

At $10.2\text{ kW}$ per 8-GPU HGX/DGX H100 node under full random-toggle `TPoW-v1` load versus $2.0\text{ kW/node}$ energized idle and Power Usage Effectiveness $\text{PUE} = 1.20$, a 10,000-H100 facility ($1{,}250$ nodes) draws $15.30\text{ MW}$ ($7.00\text{ MW}$ GPU TDP, $12.75\text{ MW}$ IT load; $17.85\text{ MW}$ at $\text{PUE} = 1.40$) versus $3.00\text{ MW}$ idle *[modeled]*. Starting all 10,000 GPUs simultaneously creates a $12.30\text{ MW}$ step transient in milliseconds ($123\text{ MW}$ on a 100,000-H100 campus), tripping utility ramp-rate limits and stressing cooling loops. To prevent electrical faults without leaking slack, episodic and pause-onset transitions deterministically assign each chip to one of $G$ ramp cohorts via $g_i = \operatorname{le\_u64}\!\big(\operatorname{SHA-256}(\texttt{"tpow/i1R"} \parallel \text{gpu\_id}_i)[0..8)\big) \bmod G$ (for example, $G = 10$ cohorts staggered by $\Delta_{\text{ramp}} = 3\text{ s}$, ramping $12.3\text{ MW}$ over $30\text{ s}$ at $0.41\text{ MW/s}$). Because each chip's shifted window $[t(r_e) + g_i \Delta_{\text{ramp}},\, t(r_e) + g_i \Delta_{\text{ramp}} + E]$ is strictly audited under its unique `gpu_id` seed, cohort staggering leaks zero timing slack.

#### Host RAM, WAN bandwidth, verifier sizing, and multi-tenant isolation

Table 4 compiles exact per-GPU and 10,000-H100 resource budgets *[modeled]*. Note the exact RFC 6962 host RAM requirement at $1{,}650\text{ TOPS}$, $E = 60\text{ s}$ ($n = 45.83\text{M}$ units): storing raw 16-byte digests $D_u$ takes $699.3\text{ MiB}$, storing $D_u$ plus $(n - 1)$ 32-byte internal tree nodes takes $2.05\text{ GiB/GPU}$ ($16.4\text{ GiB}$ per 8-GPU node), and storing raw $D_u$ plus all $(2n - 1)$ 32-byte tree nodes takes $3.41\text{ GiB/GPU}$ ($27.3\text{ GiB/node}$, still under $1.4\%$ of $2\text{ TiB}$ host DDR5). Subtree checkpointing (caching roots every $1{,}024$ leaves and recomputing a 10-level subtree on demand) shrinks host RAM to $0.69\text{ GiB/GPU}$ ($5.5\text{ GiB/node}$), held for $\approx 66\text{ s}$ until epoch openings complete. Total WAN traffic is $37.2\text{ Mbps}$ ($0.037\%$ of a $100\text{ Gbps}$ uplink), and real-time CPU auditing requires $121.3$ AVX-512 VNNI cores ($\approx \$116/\text{day}$ at $\$0.04/\text{vCPU-hr}$) or just $5.8$ Intel AMX cores (at conservative $2.0\text{ TOPS/core}$ effective rate, $\approx \$6/\text{day}$ at $\$0.04/\text{vCPU-hr}$), so one dual-socket Xeon server audits 100,000 H100s in real time.

Multi-tenant public clouds require two strict isolation rules. Treaty-enrolled GPUs must run in whole-GPU exclusive CC mode with Multi-Instance GPU (MIG) and Multi-Process Service (MPS) disabled, because NVIDIA drivers do not scrub VRAM between processes and MIG splits SM counts and the $50\text{ MiB}$ L2 cache, altering throughput bounds. In addition, *fabric-island accounting* requires every GPU attached to a high-speed collective fabric (NVLink/NVSwitch or non-blocking InfiniBand/RoCE connecting more than a threshold such as 1,000 GPUs) to be accounted for under TPoW, verified PoUW, or air-gapped network certification, preventing covert training disguised as unmonitored tenant slices.

**Table 4: Per-GPU and 10,000-H100 fleet systems budget for `TPoW-v1` deployment ($E = 60\text{ s}$, $k = 32$ openings/GPU/epoch, modeled fused sustained $1{,}650\text{ TOPS}$, $n = 45.83\text{M}$ units/epoch, Merkle depth $26$, $\$0.04/\text{vCPU-hr}$). Tag abbreviations: *[meas]* measured, *[mod]* modeled.**

| Resource Channel | Per-GPU Budget | 10,000-H100 Fleet | Operational Assessment |
| --- | --- | --- | --- |
| GPU HBM3 (fused) | $100$-$300\text{ MiB}$ | $1$-$3\text{ TB}$ / $800\text{ TB}$ | $<0.4\%$ HBM3; requires companion VRAM probe. |
| PCIe Gen5 D2H (CC) | $11.66\text{ MiB/s}$ | $113.8\text{ GiB/s}$ local | $0.02\%$ of Gen5 $\times 16$; zero CC I/O bottleneck. |
| Host RAM (Merkle, $66\text{ s}$) | $2.05\text{ GiB}$ ($0.69$ ckpt) | $20.0\text{ TiB}$ ($16.4\text{ GiB}$/node) | $<1.4\%$ of $2\text{ TiB}$ DDR5/node ($3.41\text{ GiB}$ full tree). |
| WAN: epoch claims | $512\text{ B} / 60\text{ s}$ | $0.68\text{ Mbps}$ ($5.12\text{ MB}$) | Single 32 B Super-Root logged every $60\text{ s}$. |
| WAN: openings ($k{=}32$) | $27.4\text{ KB} / 60\text{ s}$ | $36.52\text{ Mbps}$ ($274\text{ MB}$) | $37.2\text{ Mbps}$ total WAN ($<0.04\%$ of $100\text{ Gbps}$). |
| Verifier (AVX-512 VNNI) | $0.728\text{ core-s/min}$ | $121.3$ cores ($\$116/\text{day}$) | $1.43 \times 10^{6}:1$ op ratio ($22.74\text{ ms/unit}$ *[meas]*). |
| Verifier (Intel AMX) | $0.035\text{ core-s/min}$ | $5.8$ cores ($\$6/\text{day}$) | $2.0\text{ TOPS/core}$ *[mod]*; 1 host audits 100k GPUs. |

## 5. Formal covert-compute leakage bounds and evasion analysis

Security in compute accounting is quantitative: the treaty survives only if the total covert FLOPs an adversary can harvest across all five evasion vectors stay below the frontier threshold ($10^{25}$ to $10^{26}\text{ FLOP}$). We derive exact leakage bounds for each vector.

### 5.1 Slack harvesting and the short-epoch VRAM-wipe cutoff

Let each declared GPU be required to commit at least $n_{\min} = R_{\min} \cdot E$ valid units per epoch $E$, where the honest acceptance floor absorbs benign losses relative to the sustained public frontier $R_{\text{pub}}$:

$$
R_{\min} = R_{\text{pub}} (1 - \epsilon_{\text{bin}})(1 - \epsilon_{\text{therm}})(1 - \epsilon_{\text{cc}})(1 - \epsilon_{\text{pipe}}), \tag{15}
$$

accounting for silicon binning ($\epsilon_{\text{bin}}$), rack thermal throttling ($\epsilon_{\text{therm}}$), CVM+CC overhead ($\epsilon_{\text{cc}}$), and unpipelined commit dead-time ($\epsilon_{\text{pipe}}$). The adversary's declared GPU sustains on-die throughput $R_{\text{adv,gpu}} = R_{\text{pub}}(1 + \gamma_{\text{kern}})(1 + \gamma_{\text{phys}})$, where $\gamma_{\text{kern}}$ is private kernel or toggle-minimization advantage and $\gamma_{\text{phys}}$ is physical thermal/clock/power advantage. Concurrently, if side hardware (such as unblocked host Intel AMX CPUs or proxy GPUs) computes $R_{\text{side}} \cdot E$ valid units independently over the full epoch $E$, the declared GPU needs to generate only $\max\big(0,\, (1 - f) R_{\min} - R_{\text{side}}\big) \cdot E$ units (allowing faked fraction $f$ bounded by audits). The resulting per-GPU *intra-epoch* fractional time-slack is:

$$
s_{\text{intra}} = 1 - \max\!\left(0,\; \frac{(1 - f)\,R_{\min} - R_{\text{side}}}{R_{\text{adv,gpu}}}\right), \tag{16}
$$

with unmitigated total slack $s_{\text{eff}} = \min\!\big(1,\, \phi_{\text{fault}} + (1 - \phi_{\text{fault}}) s_{\text{intra}}\big)$ once unverified multi-epoch fault allowance $\phi_{\text{fault}}$ is included. Note why $R_{\text{side}}$ enters the numerator linearly rather than the denominator: if external proxy hardware computes the full quota ($R_{\text{side}} = (1-f)R_{\min}$), the declared GPU is $100\%$ free ($s_{\text{intra}} = 1$), not $50\%$ free.

**Proposition 5 (Covert compute leakage and short-epoch VRAM-wipe cutoff).**

Assume compliance enforces a strict, capped per-GPU per-epoch floor ($n_{e,i} \ge R_{\min,i} E$, zero cross-GPU credit pooling) and temporal mutual exclusion between `TPoW-v1` and covert training on each die. Let $\phi_{\text{fault}} \in [0, 1]$ be the fraction of horizon $T$ lost to unverified multi-epoch outages, and let $\tau_{\text{sw}}$ denote the round-trip context-switch, VRAM offload/restore, and collective re-synchronization penalty incurred to harvest an intra-epoch time slice of length $s_{\text{intra}} E$ on a cluster of $N$ GPUs training at effective rate $P_{\text{train}} \cdot \eta_{\text{train}}$. Over horizon $T$, time-sliced covert compute is bounded by:

$$
W_{\text{covert}}(N, T) \le N \cdot P_{\text{train}} \cdot \eta_{\text{train}} \cdot T \cdot \left[\phi_{\text{fault}} + (1 - \phi_{\text{fault}})\max\!\left(0,\; s_{\text{intra}} - \frac{\tau_{\text{sw}}}{E}\right)\right]. \tag{17}
$$

In particular, when power-correlated fault escrow eliminates unverified outages ($\phi_{\text{fault}} = 0$) and $s_{\text{intra}} E < \tau_{\text{sw}}$, intra-epoch time-sliced slack harvesting vanishes identically ($W_{\text{covert}} = 0$).

*Proof.* Because credit is capped per chip with zero cross-GPU pooling, no active GPU can sit idle while other GPUs over-produce. During an unverified multi-epoch outage (fraction $\phi_{\text{fault}}$ of horizon $T$), an adversary pays $\tau_{\text{sw}}$ only once per outage rather than once per epoch, contributing at most $\phi_{\text{fault}} T$ free time. On the remaining $(1 - \phi_{\text{fault}}) T$ active epochs, every chip must execute at least $(1 - s_{\text{intra}}) E$ seconds of `TPoW-v1` per epoch under temporal mutual exclusion, leaving at most $s_{\text{intra}} E$ seconds free. Switching into covert training and back consumes $\tau_{\text{sw}}$ seconds per active epoch, leaving $\max(0, s_{\text{intra}} - \tau_{\text{sw}}/E)$ productive fraction on active epochs and yielding Eq. (17). Spatial SM-sharing (running covert kernels concurrently on a subset of SMs without switching) lies outside Eq. (17)'s temporal scope and is constrained separately by the $700\text{ W}$ board TDP ceiling (which steals power from `TPoW-v1` SMs and drops $n_{e,i}$ below $R_{\min,i} E$) together with a continuous $>90\%$ VRAM-occupancy probe (limiting parked state). $\square$

Table 5 evaluates Eq. (16) and Eq. (17) across five H100 SXM5 calibration regimes (at modeled fused sustained $R_{\text{pub}} = 1{,}650\text{ TOPS}$) and across 10,000- and 100,000-GPU scales in both BF16 and FP8 precision *[modeled]*.

**Table 5: Top: H100 SXM5 structural slack decomposition ($f = \phi_{\text{fault}} = 0$, $R_{\text{pub}} = 1{,}650\text{ TOPS}$ fused sustained except Row 1 measured unfused baseline vs. datasheet ceiling). Bottom: Annual covert BF16 and FP8 FLOP leakage ($40\%$ MFU, 365-day year) and days to reach $10^{25}$/$10^{26}$ BF16 FLOP across fleet scales *[modeled]*.**

| Calibration Regime | $R_{\min}$ | $R_{\text{adv,gpu}}$ ($+R_{\text{side}}$) | Slack $s$ | Parameter Assumptions |
| --- | --- | --- | --- | --- |
| 1. Unfused vs. ceiling | $850.7$ *[meas]* | $2{,}205.0$ *[ds]* ($+0$) | $61.42\%$ | Measured `h100-sxm` vs. rounded ceiling. |
| 2. Fused vs. 1,980 MHz cap | $1{,}597.7$ | $2{,}141.1$ ($+0$) | $25.38\%$ | 700 W TDP gap if empirical bounds rejected. |
| 3. Uncal. + unpipel. + AMX | $1{,}471.0$ | $1{,}733.5$ ($+56$) | $18.37\%$ | $\epsilon_{\text{bin}}{=}2\%,\epsilon_{\text{therm}}{=}4\%,\epsilon_{\text{cc}}{=}0.5\%,\epsilon_{\text{pipe}}{=}4.76\%$; $\gamma_{\text{kern}}{=}3\%,\gamma_{\text{phys}}{=}2\%$. |
| 4. Fleet-cal. + pipel. + CC | $1{,}597.7$ | $1{,}683.2$ ($+0$) | $5.08\%$ | $\epsilon_{\text{bin}}{=}\epsilon_{\text{therm}}{=}1.5\%,\epsilon_{\text{cc}}{=}0.2\%,\epsilon_{\text{pipe}}{=}0$; $\gamma_{\text{kern}}{=}\gamma_{\text{phys}}{=}1\%$. |
| 5. Per-chip + pipel. + CC | $1{,}630.2$ | $1{,}666.5$ ($+0$) | $2.18\%$ | $\epsilon_{\text{drift}}{=}1.0\%,\epsilon_{\text{cc}}{=}0.2\%,\epsilon_{\text{pipe}}{=}0$; $\gamma_{\text{kern}}{=}1\%,\gamma_{\text{phys}}{=}0$. |

| Leakage Regime | 10k: BF16 (FP8)/yr | 10k: d ($10^{25}$/$10^{26}$) | 100k: BF16 (FP8)/yr | 100k: d ($10^{25}$/$10^{26}$) |
| --- | --- | --- | --- | --- |
| $1\%$ (near-ideal) | $1.25{\times}10^{24}$ ($2.50{\times}10^{24}$) | $2{,}926$ / $29{,}257$ | $1.25{\times}10^{25}$ ($2.50{\times}10^{25}$) | $292.6$ / $2{,}926$ |
| $2\%$ (per-chip cal.) | $2.50{\times}10^{24}$ ($5.00{\times}10^{24}$) | $1{,}463$ / $14{,}629$ | $2.50{\times}10^{25}$ ($5.00{\times}10^{25}$) | $146.3$ / $1{,}463$ |
| $5\%$ (fleet-cal.) | $6.24{\times}10^{24}$ ($1.25{\times}10^{25}$) | $585$ / $5{,}851$ | $6.24{\times}10^{25}$ ($1.25{\times}10^{26}$) | $58.5$ / $585$ |
| $10\%$ (loose cal.) | $1.25{\times}10^{25}$ ($2.50{\times}10^{25}$) | $293$ / $2{,}926$ | $1.25{\times}10^{26}$ ($2.50{\times}10^{26}$) | $29.3$ / $293$ |
| $18.4\%$ (uncal.+AMX) | $2.29{\times}10^{25}$ ($4.59{\times}10^{25}$) | $159$ / $1{,}593$ | $2.29{\times}10^{26}$ ($4.59{\times}10^{26}$) | $15.9$ / $159$ |
| $61.4\%$ (unfused) | $7.66{\times}10^{25}$ ($1.53{\times}10^{26}$) | $47.6$ / $476$ | $7.66{\times}10^{26}$ ($1.53{\times}10^{27}$) | $4.8$ / $47.6$ |
| $94.5\%$ (5% episodic) | $1.18{\times}10^{26}$ ($2.36{\times}10^{26}$) | $31.0$ / $310$ | $1.18{\times}10^{27}$ ($2.36{\times}10^{27}$) | $3.1$ / $31.0$ |
| $100\%$ (unmonitored) | $1.25{\times}10^{26}$ ($2.50{\times}10^{26}$) | $29.3$ / $293$ | $1.25{\times}10^{27}$ ($2.50{\times}10^{27}$) | $2.9$ / $29.3$ |

At 10,000 H100s, Table 5 shows that tightening slack from the unfused baseline ($61.4\%$) down to per-chip calibrated $2\%$ stretches time-to-$10^{25}$ BF16 FLOP from $47.6$ days to $4.0$ years ($40$ years for $10^{26}$). At 100,000 H100s, however, raw $2\%$ to $5\%$ slack still leaks $2.50 \times 10^{25}$ to $6.24 \times 10^{25}\text{ BF16 FLOP/yr}$ (and double in FP8).

Closing this 100,000-GPU slack wall exploits the $60\times$ to $90\times$ bandwidth cliff between on-chip HBM3 and PCIe Gen5. For an honest prover with empty VRAM, writing and reading a $75\text{ GB}$ incompressible HBM3 probe at $3.35\text{ TB/s}$ takes $22$ to $45\text{ ms}$ ($<0.1\%$ of a $60\text{ s}$ epoch), whereas evicting and restoring $64\text{ GB}$ of parked covert state over PCIe Gen5 costs $\tau_{\text{sw}} = 2.56\text{ s}$ at native $50\text{ GB/s}$ or $4.00\text{ s}$ under $32\text{ GB/s}$ CC encryption. At $E = 60\text{ s}$ and $\phi_{\text{fault}} = 0$, per-chip $2\%$ slack yields $1.2\text{ s} < 2.56\text{ s}$, driving $\max(0, s_{\text{intra}} - \tau_{\text{sw}}/E) = 0$; fleet-calibrated $5\%$ slack yields $3.0\text{ s}$ at $E = 60\text{ s}$, requiring shorter epochs $E \le 30\text{ s}$ ($1.5\text{ s} < 2.56\text{ s}$). Two operational caveats bound this defense. First, because fused `TPoW-v1` uses only $0.02\%$ of PCIe Gen5 and $<20\%$ of HBM3 bandwidth, a probe checked only at epoch boundaries lets Hopper's asynchronous DMA Copy Engines prefetch $64\text{ GB}$ of covert weights from host DDR5 during the final $2\text{ s}$ of `TPoW-v1`, overlapping $\tau_{\text{sw}}$; defeating DMA prefetch requires *continuous VRAM residency challenged at unpredictable intra-epoch timestamps*. Second, even a $>90\%$ probe leaves up to $8\text{ GB}$ free, where a small $4$ to $8\text{ GB}$ RL rollout policy or 80-way pipeline shard shrinks $\tau_{\text{sw}}$ to $0.16$ to $0.50\text{ s}$ ($<1.2\text{ s}$), requiring $>95\%$ occupancy, shorter epochs, or host-DRAM probes (Section 8). Long epochs ($E = 3{,}600\text{ s}$) or VRAM-preserving TPoW forfeit the barrier entirely.

Dispersed slack is also no longer safe under low-communication distributed training. Earlier analyses assumed fragmented $2\%$ slack across 100,000 GPUs could not sustain synchronous all-reduce pre-training; Douillard et al.'s Decoupled DiLoCo [23] trained a 12B model across four U.S. regions and, in 5B multi-datacenter simulations with INT4 communication, reduced bandwidth needed for $95\%$ compute utilization from $198\text{ Gbps}$ down to $0.84\text{ Gbps}$ (as warned in [48]). Any non-zero harvested slack $s_{\text{intra}} > \tau_{\text{sw}}/E$ must therefore be treated as fungible unless egress network certifiers throttle paused pools well below $0.5\text{ Gbps}$.

### 5.2 Impossibility of standalone episodic exhaustion

**Proposition 6 (Checkpointed temporal arbitrage against episodic TPoW).**

Suppose a treaty enforces non-overlapping episodic unannounced `TPoW-v1` challenges of duration $E_{\text{chal}}$ at expected duty cycle $\delta_{\text{duty}} \in (0, 1)$ (renewal arrival rate $\lambda_c = \delta_{\text{duty}} / E_{\text{chal}}$), with no continuous accounting between challenges. An adversary running covert training during unchallenged intervals and pausing on beacon arrival with round-trip checkpoint/restore latency $\tau_{\text{save}} + \tau_{\text{restore}}$ harvests:

$$
W_{\text{covert,ep}}(N, T) = N \cdot P_{\text{train}} \cdot \eta_{\text{train}} \cdot T \cdot \max\!\Big(0,\; 1 - \delta_{\text{duty}} - \lambda_c(\tau_{\text{save}} + \tau_{\text{restore}})\Big). \tag{18}
$$

*Proof.* A `TPoW-v1` challenge certifies occupancy strictly over $[t(r_e), t_{\text{commit}}]$ and cannot inspect prior execution history. Whenever a beacon challenge fires, the adversary checkpoints or suspends its training step in $\tau_{\text{save}}$, executes `TPoW-v1` for $E_{\text{chal}}$ at full speed (passing every cryptographic and timing check), and resumes training in $\tau_{\text{restore}}$. Even if zero-warning sub-second dispatch forces aborting the current step without saving, modern asynchronous host-RAM checkpointing runs every $30$ to $120\text{ s}$ [34], bounding lost work to $\le 1\text{ min}$ per challenge interval. The expected fraction of time lost to non-overlapping challenges and switching is $\delta_{\text{duty}} + \lambda_c(\tau_{\text{save}} + \tau_{\text{restore}})$, yielding Eq. (18). $\square$

Plugging concrete numbers into Proposition 6 ($\delta_{\text{duty}} = 5\%$, $E_{\text{chal}} = 300\text{ s}$ so $\lambda_c = 1/6{,}000\text{ s}^{-1}$, $\tau_{\text{save}} + \tau_{\text{restore}} = 30\text{ s}$) gives $\lambda_c \cdot 30 = 0.5\%$ switch loss, leaking *$94.5\%$ of fleet compute*: $1.18 \times 10^{26}\text{ BF16 FLOP/yr}$ ($2.36 \times 10^{26}\text{ FP8 FLOP/yr}$) on just 10,000 H100s, reaching $10^{25}\text{ BF16 FLOP}$ in $31.0$ days. Partial-fleet challenges (targeting 10% of racks) fail similarly via elastic checkpoint migration to unchallenged racks. Episodic `TPoW-v1` is therefore valid only for presence, liveness, and hardware-class calibration, never as a standalone training barrier.

### 5.3 Hardware arbitrage, SRAM-only ASICs, and supply-current side channels

#### Host AMX and custom SRAM-only INT8 ASICs

As Table 3 quantifies, unblocked dual-socket Xeon 8480CL host AMX ($\approx 448\text{ TOPS}$ per 8-GPU node, or $56\text{ TOPS/GPU}$ *[estimate]*) covers $3.39\%$ of a $1{,}650\text{ TOPS}$ sustained H100 quota, freeing $339$ H100s on a 10,000-GPU fleet ($4.23 \times 10^{24}\text{ BF16}$ / $8.47 \times 10^{24}\text{ FP8 FLOP/yr}$) and $3{,}394$ H100s on a 100,000-GPU fleet ($4.23 \times 10^{25}\text{ BF16}$ / $8.47 \times 10^{25}\text{ FP8 FLOP/yr}$). More structurally, because deeply fused `TPoW-v1` requires only $64.375\text{ MiB}$ of weights and achieves arithmetic intensity up to $4{,}096\text{ ops/B}$, a state adversary without chip binding could build a stripped-down INT8 systolic ASIC carrying $\approx 100\text{ MiB}$ of on-chip SRAM, *zero* HBM3, and *zero* NVLink, computing `TPoW-v1` at a fraction of H100 silicon cost. Pairing CVM+GPU-CC attestation with a companion VRAM-occupancy challenge ($60$ to $75\text{ GB}$ incompressible HBM3 at multi-TB/s bandwidth) defeats SRAM-only proxy ASICs by forcing any proxy die to carry full HBM3 capacity and bandwidth.

#### Electrical conservation and Rogowski supply-current waveforms

Spoofing coarse facility power meters by running covert training on declared H100s (also drawing $650$ to $700\text{ W/GPU}$) while offloading `TPoW-v1` to proxy silicon splits into two cases depending on proxy location. If the proxy sits *inside* the metered facility perimeter, energy conservation breaks the attack: running both covert training ($15.3\text{ MW}$) and proxy `TPoW-v1` ($+5$ to $15\text{ MW}$) creates a $+30\%$ to $+100\%$ power and thermal plume visible on substation meters and overhead infrared imagery. If the proxy sits *off-site* outside the perimeter and the adversary compromises the GPU TEE, coarse 1-minute facility MW meters cannot tell $15.3\text{ MW}$ of training from $15.3\text{ MW}$ of `TPoW-v1`. Here high-frequency physical side channels close the loop: Kimpson [43] recorded 23.4 hours of NVIDIA H200 NVL supply current using an external non-cooperative Rogowski coil and trained a one-class model solely on permitted workloads (idle plus inference), flagging $\ge 99.9\%$ of prohibited training windows across five evasion strategies, catching all $188/188$ time-shared covert episodes with $3.0\text{ s}$ median delay and $1$ false alarm per $8.8\text{ hours}$ per device. Scaling that single-device rate unaggregated to 10,000 GPUs would trigger $\approx 27{,}000$ false alarms per day ($\approx 3{,}400$/day fleet-wide even at one probe per 8-GPU node, or $\approx 22$/day per node under per-GPU sensing), so datacenter deployment requires multi-window and cross-node statistical aggregation before escalating to Tier 2. `TPoW-v1` also eliminates the commercial-background dilution mechanism documented by Rahman and Tajdari [75] on 1 Hz NVIDIA Management Library (NVML) counters, where detection fell from $98.2\%$ overall to $87\%$ on covert training diluted into commercial inference and $43\%$ on adversarial diluted LoRA: under uniform-toggle `TPoW-v1` saturation, there is no variable commercial background to hide behind, and unmasked collective-communication dips (AllReduce/AllGather) stand out sharply against TPoW's flat current spectrum (though active adversarial waveform shaping remains an open red-team problem; Section 8).

#### Multi-epoch unit-faking soundness

Over continuous deployment ($E = 60\text{ s}, k = 32$), Proposition 2(4) bounds unit-faking escape to $(1-f)^{32 M_{\text{ep}}}$: at $f = 1.0\%$, escape falls from $0.725$ (1 epoch) to $4.17 \times 10^{-9}$ (1 hour) and $7.41 \times 10^{-202}$ (1 day); at $f = 0.1\%$, from $0.969$ (1 epoch) to $0.147$ (1 hour) and $9.50 \times 10^{-21}$ (1 day); even at $f = 0.01\%$, 1 week yields $9.79 \times 10^{-15}$. Cryptographic unit faking contributes $<0.01\%$ slack across any multi-day horizon, two orders of magnitude below physical thermal and kernel margins.

## 6. The PoE/PoUW spectrum: comparative analysis and economic tradeoffs

### 6.1 Matrix-multiplication PoUW, the usefulness gap, and verifiable ML

Proof-of-Work originated as spam pricing [7, 26] and decentralized consensus [60]. Classic cryptocurrency puzzles target integer ALUs (SHA-256d), memory bandwidth (Ethash), or small matrix-vector products (`oPoW`/HeavyHash [24]), leaving over $90\%$ of modern GPU tensor cores idle. GPU-aligned predecessors such as ProgPoW [21] and HashCore [33] established the principle of matching the puzzle to a chip's dominant datapath, while remote trace auditing dates to Monrose, Wyckoff, and Rubin [59] alongside Proofs of Sequential Work [20, 56] and Verifiable Delay Functions [14].

Making proof-of-work carry *useful* computation simultaneously requires usefulness on prover-chosen tasks, non-gameability against adversarial inputs, and $1 + o(1)$ overhead [36, 45]. Early proposals struggled to satisfy all three. Ball et al. [11] explored fine-grained complexity reductions (Orthogonal Vectors [OV], 3SUM, and All-Pairs Shortest Paths [APSP]) before dropping usefulness in favor of worst-case non-amortized PoW [12]; in October 2026, Alman and Vassilevska Williams [4] refuted both the 3SUM ($O(n^{1.9992})$) and APSP ($O(n^{2.9995})$) hypotheses via an AI-discovered sparse lopsided rectangular matrix-multiplication algorithm, illustrating the fragility of fine-grained assumptions. Shoker's Proof of eXercise [80] used heuristic pre-acceptance input filters for matrix products without a cryptographic reduction; deep-learning training PoUW proposals such as Coin.AI [10] and Lihu et al. [53] suffered accuracy-to-FLOP trapdoors (weight reuse, label leakage); and Ofelimos [31] achieved provable combinatorial-search PoUW that does not saturate GPU tensor cores.

Ondřej Kubů's October 2026 analysis [48] dissects the two modern matrix-multiplication PoUW constructions proposed for AI treaty accounting and exposes their structural gaps:

- *Komargodski-Weinstein (KW v4) [45].* Over a finite field $\mathbb{F}_q$, a prover commits to $n \times n$ matrices $A, B$, adds seed-derived rank-$r$ noise $E = E_L E_R$ and $F = F_L F_R$, computes $A' B' = (A+E)(B+F)$ in $r \times r$ tiles, hashes every intermediate block partial sum $C_{ij}^{(\ell)}$ (the computation transcript) to draw Poisson lottery tickets, and strips the noise in $O(n^2 r)$ time ($1 + o(1)$ overhead for $r \ll n$). Transcript hashing is required because degenerate inputs ($A = B = 0$) collapse the output to $EF = E_L(E_R F_L)F_R$ in $O(n^2 r)$ time. As Kubů observes [48], KW's Assumption 6.4 conjectures transcript cost $\Omega(n^{\omega_r + 1}/r)$, which for $r \le n^{0.32}$ ($\omega_r = 2$) is a trivial output-size lower bound sitting a *factor $r$ below honest work* ($n^{2.7+o(1)}$ vs. $n^3$ for $r = n^{0.3}$). At practical tile size $r = 32$, Strassen variants [25, 38, 63, 82] lose $1.6\%$ under fused multiply-add (FMA) counting and save at most $\approx 7\%$ under separate mul/add counting, leaving concrete security unproven. Kubů also discovered and numerically confirmed a bug in KW Appendix A's denoising-free rotation variant $R = H_n D$ (modeled on [3]): placing diagonal sign matrix $D$ adjacent to the summation index cancels random signs inside every partial sum, making transcripts seed-independent (a double rotation $R = H_n D_1 H_n D_2$ avoids cancellation, with hardness open).
- *Pearl Research FP8 [69] and Hawkeye [8].* Pearl drops transcript hashing by quantizing after low-rank noising, $\tilde{C} = Q(A+N_A) Q(B+N_B)^\top$ in FP8 (`E4M3FN`, $r = 32$, $1024 \le k \le 2^{16}$), conjecturing informally (Assumption 1) that nonlinear quantization destroys low-rank shortcuts so verifiers can check winning output tiles directly. Against crafted $A, B$, Pearl adds a heuristic four-check "jackpot policy" (entry liveness, noise floor, tamed products, unpredictable summands). Bit-exact CPU verification of FP8 tiles relies on *Hawkeye* [8], a reverse-engineered simulator of NVIDIA Ampere, Ada Lovelace, and Hopper Tensor Core rounding and reduction trees; no equivalent exists for Google TPUs, AWS Trainium, Microsoft Maia, or Huawei Ascend. Pearl's inner-dimension bound $k \ge 1024$ excludes narrow attention scores $Q K^\top$ ($d_{\text{head}} = 128$ in Llama 3 requires $8\times$ padding) and does not cover softmax or LayerNorm.
- *The empirical usefulness gap [13].* Basu audited Pearl's deployed `cuPOW` mainnet (integer variant; $24\text{ EH/s}$, roughly $320{,}000$ GPU-equivalents drawing $112\text{ MW}$) and measured zero useful AI computation: inspection of $8{,}012$ workers revealed a dominant miner (`alpha-miner`) containing no inference code at all, while budget GPU rental prices jumped $+38\%$ raw ($+23\%$ Pearl-attributable under difference-in-differences) and utilization rose from $57\%$ to $94\%$, displacing legitimate ML jobs. Basu's open-source miner obtained 44 pool-accepted shares on synthetic random matrices across NVIDIA, AMD, CPU, and Apple Silicon, confirming that statistical distribution checks fail against adversarial Gaussian inputs. Vendor blogs report $4\%$ to $5\%$ PoUW inference overhead ($+5.08\%$ on Llama 70B, $+3.9\%$ on DeepSeek V3.2 [68]), and Kubů [48] cites $10\%$ to $16.5\%$ overhead for BTX's useless finite-field matmul PoW [16], whereas Basu estimates a $10\%$ to $30\%$ effective hashrate penalty when coupling real inference with mining. In a treaty, unlinked PoUW certifies only that *some* matrices were multiplied, not that they came from an authorized model.

**Table 6: Direct architectural contrast between `TPoW-v1` (exact Merkle Proof-of-Exhaustion) and matrix-multiplication PoUW [8, 45, 69].**

| Design Dimension | `TPoW-v1` (Exact Merkle PoE) | KW v4 / Pearl FP8 (Lottery PoUW) |
| --- | --- | --- |
| Accounting primitive | Exact count $n$ of independent units in an RFC 6962 Merkle tree + post-commit beacon sampling (zero variance on $n$). | Hash-below-target Poisson lottery tickets ($1/\sqrt{S}$ relative error; $3\sigma$ margin leaves $\approx 3\%$ slack even at $S = 10^4$ shares/epoch). |
| Arithmetic & portability | Exact `int8`$\times$`int8`$\to$`int32` + deterministic $q(c,b)$: functionally bit-exact across any compliant integer engine, while roofline saturation requires native INT8 tensor cores (or `TPoW-v2` on NVFP4-dominant dies). | KW: $\mathbb{F}_q$ finite field (mismatched to FP AI kernels). Pearl: FP8 E4M3 requiring reverse-engineered NVIDIA-only *Hawkeye* simulator. |
| Input & parameter gaming | Closed by construction: zero prover-chosen inputs, zero free parameters (avoids noise-rank soft forks and heuristic jackpot filters). | Prover picks $A, B$: needs low-rank noise + heuristic jackpot policy + open ZK-to-ticket cryptographic link to close Basu's usefulness gap. |
| Hardness basis | Concrete hardware roofline + exact shifted-base Karatsuba bilinear bounds ($2.125\times$/$1.69\times$ Strassen; $1.875\times$/$1.56\times$ Winograd-Strassen) + SHA-256 + public leaderboard tightening. | KW Assumption 6.4 (factor-$r$ asymptotic gap); Pearl informal Assumption 1 on quantized low-rank products. |
| Economic utility | $0\%$ useful compute output (pure capacity neutralization / filler). | $90\%$ to $96\%$ useful matmul output on eligible shapes ($k \ge 1024$); excludes narrow attention and nonlinearities. |

#### Inference verification (zkML and optimistic checkers)

Separate from PoUW capacity accounting, verifiable ML checks *what* model executed. Probabilistic linear-algebra checking [32] and sampling-based Succinct Non-Interactive Arguments of Knowledge (SNARKs, as in *VeriML* [93]) paved the way for zero-knowledge machine learning (zkML) inference (*vCNN* [52], *zkCNN* [54], Halo2/EZKL [42, 81], and *zkLLM* [84]). Recent hash-based ZK inference from Attestable [6] reached alpha production throughput on one H100 for Gemma 4 31B ($53\text{ tok/s}$ at batch 1 / 16K context and $77\text{ tok/s}$ at batch 4 / 4K context; $4.35$ to $7.92\text{ MiB}$ proofs; $157$ to $648\text{ ms}$ CPU verification), while lightweight floating-point checkers such as SVIP [85] and TOPLOC [65] tolerate cross-GPU rounding drift at the cost of heuristic tolerances and open weights.

#### Training verification (PoL and optimistic ZK training)

For training runs, Proof-of-Learning (PoL) [41], originally suggested by Shavit [79] for training-cap audits, was shown to be spoofable via adversarial synthetic batches [92] and broken across practical verification tolerances by Fang et al. [30], while Thudi et al. [86] and Kong et al. [46, 47] demonstrated gradient and dataset forging (partially countered under heuristic assumptions by Proof-of-Training-Data [18]). Moving past heuristic PoL, Peigné, Nguyen, and Wang [70] propose pre-committed training specs, network taps, live state Merkle roots, and a zero-knowledge virtual machine (zkVM) with BF16/FP32 precompiles checking sampled steps at estimated single-digit percentage overhead, yet identify the *weight-smuggling attack*: an adversary can train covert weights elsewhere and initialize or merge them into a verified run unless global fleet compute accounting tracks all declared chips. Table 6 summarizes the direct contrast between `TPoW-v1` and matrix PoUW.

### 6.2 Six-regime taxonomy across formal axes

To prevent treaty designers from comparing incompatible tools, we organize the verification design space into six concrete regimes spanning pure synthetic exhaustion to silicon-enforced hardware governance:

- (A) *Pure continuous Proof-of-Exhaustion:* continuous `TPoW-v1` saturation (or BTX-style seeded matmul PoW [16]) consuming 100% of declared cluster time with exact Merkle accounting.
- (B) *Episodic on-demand Proof-of-Exhaustion:* randomized beacon-triggered `TPoW-v1` spot-checks ($\delta_{\text{duty}} \in [1\%, 20\%]$) or interactive timing/VRAM probes [17, 58].
- (C) *Hybrid idle and slack-filling exhaustion (PoUW + TPoW):* authorized inference verified via PoUW and ZK workload proofs, while `TPoW-v1` dynamically absorbs declared idle pools and intra-inference utilization gaps (formalizing Paul Wang's "overhead as a feature" concept analyzed in [5, 48]).
- (D) *Authorized-workload PoUW:* standalone KW [45] or Pearl FP8 [69] tickets attached to commercial serving without synthetic slack filling.
- (E) *Cryptographic or optimistic training/execution verification:* PoL [41], optimistic sampled ZK training [70], zkML [6], and optimistic inference [65, 85].
- (F) *Hardware-Enabled Mechanisms (HEMs / FlexHEGs) and physical facility verification:* on-chip guarantee processors, interconnect caps, offline licensing [1, 2, 49, 73, 74], Rogowski current sensors [43], network taps [17], and Six-Layer physical/institutional inspection [9, 77, 83].

Table 7 compares all six regimes across six evaluation axes: verification soundness and slack bound, economic deadweight loss, IP and commercial confidentiality exposure, hardware and algorithmic fragility, deployment timeline, and sovereignty/political feasibility.

**Table 7: Master comparative evaluation of the six verification regimes on the PoE/PoUW spectrum across six formal technical, economic, and diplomatic axes.**

| **Regime** | **1. Soundness & Slack Bound** | **2. Economic Deadweight Loss** | **3. IP & Commercial Exposure** | **4. Hardware & Algo. Fragility** | **5. Timeline** | **6. Political Feasibility** |
| --- | --- | --- | --- | --- | --- | --- |
| **(A) Pure Continuous PoE** (`TPoW-v1`) | High given chip binding + telemetry: $2\%$-$5\%$ calibrated slack ($0\%$ intra-epoch with VRAM wipe); $<0.01\%$ unit faking. Zero shadow-cluster detection alone. | Prohibitive in steady state: $100\%$ compute lost ($\$273.5\text{M/yr}$, $15.3\text{ MW}$ per 10k H100s; $\$27.35\text{B/yr}$, $1.53\text{ GW}$ per 1M H100s). | Near-zero (best available): pure seeded randomness reveals zero weights, datasets, code, or user traffic. | Bit-exact across all INT8 hardware; no crypto trapdoors. Fragile to arch shifts (B300 needs `TPoW-v2`); open fixed-$W$ theory problem. | Immediate (2026): software on H100/H200 + CC today. | High in emergency pause; politically untenable in long-run commercial steady state. |
| **(B) Episodic PoE** (Spot-check `TPoW-v1`) | Broken as compute cap ($94.5\%$ leaks at $5\%$ duty cycle via checkpointing). Strong only for presence, liveness, and capability checks. | Moderate direct loss ($5.5\%$ opp. cost, $\$15.0\text{M/yr}$ per 10k H100s) plus severe interactive serving SLA disruption. | Near-zero during challenge window; minor operational metadata leak if forced VRAM dumps expose job cadence. | Same as (A), plus sensitive to preemption latency, VRAM-eviction cost, and ramp-cohort sync. | Immediate (2026): software today. | Acceptable for calibration and presence audits; fails standalone treaty assurance. |
| **(C) Hybrid Slack-Filling** (PoUW + `TPoW-v1`) | High ($\approx 5\%$ residual slack if idle + serving gaps closed, conditional on PoUW+ZK soundness and chip binding). | Low-moderate: cuts cost $91.2\%$ vs. (A) ($\$24.0\text{M/yr}$ per 10k H100s; $\$2.68\text{M/yr}$ elec-only for idle-only mode). | Low-moderate: `TPoW-v1` half leaks zero IP; active PoUW+ZK half relies on ZK hiding of weights and prompts. | Medium: inherits PoUW FP8/ZK/attention limits on active serving, while `TPoW-v1` covers idle and slack without input assumptions. | Staged: 2026 idle-only $\to$ 2027-2029 full hybrid. | High: strongest near-term steady-state balance preserving commercial serving. |
| **(D) Pure Useful PoUW** (KW / Pearl + zkML) | Weak-moderate alone: leaves $51.25\%$ capacity open on realistic serving clusters; Poisson $3\sigma$ ticket slack; unproven KW/Pearl bounds; open ZK-ticket link. | Low: $4\%$-$10\%$ active compute overhead ($10\%$-$30\%$ coupling tax est. in [13]); zero intentional idle burn. | High without ZK; low with ZK (open recomputation leaks weights/prompts; frontier ZK remains costly). | High today: NVIDIA-only FP8 (*Hawkeye*), excludes attention $k<1024$ and nonlinearities, heuristic jackpot policy, caching/batching arbitrage. | Medium-term (1-3 yr R&D for ZK link and cross-vendor models). | High commercial appeal, low current assurance for high-stakes pacing treaties alone. |
| **(E) Workload Verification** (PoL / ZK Training) | High for declared runs via optimistic ZK steps [70]; broken for heuristic PoL [30]. Vulnerable to weight smuggling without fleet accounting. | Low-moderate (est. single-digit % for sampled ZK training; $10^2$-$10^4\times$ prohibitive for full non-sampled zkML). | Moderate-high: requires committing to training trajectories, hyperparameters, and data hashes (mitigated via ZK / auditor enclaves). | High: sensitive to distributed FP non-determinism, checkpoint storage overhead, and large-circuit prover soundness. | Medium-long (2-4 yr for frontier optimistic ZK training). | Moderate: well suited for licensing declared frontier runs; cannot enforce pauses alone. |
| **(F) HEMs / FlexHEG & Physical** | Highest structural assurance: solves chip binding, NVLink cluster locks, physical tampering, and shadow clusters (supply chain + NTM). | Very low steady-state tax ($<1\%$-$3\%$ silicon area/runtime once deployed); moderate tooling and inspection capex. | High privacy under CWC-style managed access: local guarantee processors and external power meters avoid exporting weights or prompts. | Low algorithmic fragility; high physical-security stakes (state decapping/fault-injection arms race; requires open-audited silicon). | Long-term (3-7+ yr silicon tape-out and fleet turnover). | Low near-term (hard to trust rival-made silicon); gold standard once internationally co-audited. |

### 6.3 Quantitative cost, power, and leakage frontier at datacenter and global scales

To ground Table 7 in concrete datacenter budgets, we model a 10,000-H100 SXM5 facility ($1{,}250$ 8-GPU HGX nodes) under explicit parameters *[modeled]*: full random-toggle `TPoW-v1` IT load $10.2\text{ kW/node}$ ($15.30\text{ MW}$ at $\text{PUE} = 1.20$), energized idle IT load $2.0\text{ kW/node}$ ($3.00\text{ MW}$), active commercial inference IT load $7.5\text{ kW/node}$ ($11.25\text{ MW}$), industrial electricity $\$0.08/\text{kWh}$, productive compute opportunity cost $\$3.00/\text{GPU-hr}$ ($\$720{,}000/\text{day}$ for 10,000 H100s), and verifier VNNI cloud cost $\$0.04/\text{vCPU-hr}$.

For commercial serving (instantiating Regimes A-D as operational Modes A, B, C0, and C), we model a realistic cluster spending $75\%$ of GPU-hours in active inference and $25\%$ in overnight or diurnal idle troughs, at $65\%$ average tensor-core utilization during active hours (the midpoint of Kubů's $40\%$ to $90\%$ range [48]). Active inference occupies $0.75 \times 0.65 = 48.75\%$ of annual tensor capacity, leaving $51.25\%$ unaccounted ($25.0\%$ diurnal idle plus $26.25\%$ intra-inference slack) and drawing an unmonitored average facility load of $0.75 \times 11.25 + 0.25 \times 3.00 = 9.19\text{ MW}$. Under Mode C (Full Slack-Closing Hybrid), active PoUW+ZK serving carries a modeled $10\%$ active throughput tax, costing $0.75 \times 0.10 \times \$720{,}000/\text{day} = \$54{,}000/\text{day}$ ($\$19.71\text{M/yr}$). Meanwhile, `TPoW-v1` fills the $25.0\%$ diurnal idle window plus $21.25\%$ intra-inference slack ($46.25\%$ TPoW duty equivalent, leaving $5.0\%$ fleet-calibrated structural slack for $95.0\%$ certified occupancy). Against the conservative $15.30\text{ MW}$ saturation ceiling, Mode C adds $+6.11\text{ MW}$ incremental power over unmonitored serving ($\$11{,}736/\text{day} = \$4.28\text{M/yr}$), for a combined annual cost of $\$65{,}736/\text{day} = \$24.0\text{M/yr}$. Table 8 presents the complete comparison, and Figure 3 plots the covert-compute versus economic deadweight-loss frontier alongside the H100 slack-tightening progression.

**Table 8: Operational power, electricity cost, productive opportunity loss, and verifier overhead for a 10,000-H100 SXM5 facility ($1{,}250$ nodes, $\text{PUE}=1.20$, $\$0.08/\text{kWh}$, $\$3.00/\text{GPU-hr}$, $E=60\text{ s}$, $k=32$, fused $1{,}650\text{ TOPS}$) *[modeled]*. Electricity lists full draw versus off and (in parentheses) incremental cost above idle or unmonitored serving baseline.**

| Operational Mode (10k H100s) | Duty | Power | Elec./yr (inc.) | Opp./yr | Total/yr & Verifiers |
| --- | --- | --- | --- | --- | --- |
| **Mode A:** Continuous `TPoW-v1` | $100\%$ | $15.30\text{ MW}$ | $\$10.72\text{M}$ ($\$8.62\text{M}$) | $\$262.80\text{M}$ | $\mathbf{\$273.5\text{M/yr}}$ (inc. $\$271.4\text{M}$); $121$ VNNI ($\$116/\text{day}$), $37.2\text{ Mbps}$. |
| **Mode B:** 5% episodic (+0.5% sw.) | $5.0\%$ | $15.30\text{ MW}$ | $\$0.54\text{M}$ ($\$0.43\text{M}$) | $\$14.45\text{M}$ | $\mathbf{\$15.0\text{M/yr}}$; $\approx 6$ VNNI avg; leaks $94.5\%$ capacity. |
| **Mode C0:** Diurnal idle-only (25%) | $25.0\%$ | $15.30\text{ MW}$ | $\$2.68\text{M}$ ($\$2.15\text{M}$) | $\$0$ | $\mathbf{\$2.68\text{M/yr}}$ (inc. $\$2.15\text{M}$); $\approx 30$ VNNI avg, $9\text{ Mbps}$. |
| **Mode C:** Hybrid PoUW+`TPoW-v1` | $46.25\%$ | $+6.11\text{ MW}$ | inc. $\$4.28\text{M}$ | $\$19.71\text{M}$ | $\mathbf{\$24.0\text{M/yr}}$ ($-91.2\%$ vs. A); $56$ VNNI ($\$54/\text{day}$) + PoUW/ZK. |

```text
(a) Covert BF16 FLOP/yr vs. Annual Cost (10k H100s, 365 d)    | (b) H100 Structural Slack s (%)
                                                              |
  Unmonitored ($0, clamp) :   ~$0M/yr  | 1.25e26 FLOP/yr      | Unfused baseline         61.4%
  (B) 5% Episodic         : $15.0M/yr  | 1.18e26 FLOP/yr      | Fused vs. 1,980 MHz cap  25.4%
  (A) Unfused (61.4%)     : $273.5M/yr | 7.66e25 FLOP/yr      | Uncal. + AMX + unpipel.  18.4%
  (D) Pure PoUW (51.3%)   : $19.7M/yr  | 6.39e25 FLOP/yr      | Fleet-cal. + pipelined    5.1%
  === EU AI Act threshold =============| 1.00e25 FLOP ======  | Per-chip cal. + pipel.    2.2%
  (A) Fleet-cal. (5.1%)   : $273.5M/yr | 6.34e24 FLOP/yr      | + VRAM wipe (E <= 60 s)   0.0%*
  (C) Hybrid PoUW+TPoW    : $24.0M/yr  | 6.24e24 FLOP/yr      |
  (A) Per-chip (2.2%)     : $273.5M/yr | 2.72e24 FLOP/yr      | *Zero intra-epoch time-sliced
  (F) Future HEMs (3-7 yr):  ~$2-7M/yr | <2.0e24 FLOP/yr      |  slack at phi_fault=0 when
                                                              |  s_intra * E < tau_sw.
```
*Figure 3: (a) Covert BF16 FLOP/yr leakage ($40\%$ MFU, 365-day year) versus annual economic cost for a 10,000-H100 facility across verification regimes, plotted against EU AI Act ($10^{25}\text{ FLOP}$) and former EO 14110 ($10^{26}\text{ FLOP}$) thresholds. Unmonitored cost ($\$0/\text{yr}$) is clamped to the left edge of the log horizontal axis ($\$0.95\text{M}$); fleet-calibrated ($5.08\%$, $6.34 \times 10^{24}$) and per-chip ($2.18\%$, $2.72 \times 10^{24}$) points plot exact 365-day leakage. Hybrid PoUW+`TPoW-v1` (Mode C) closes pure PoUW's $51.25\%$ capacity hole while cutting deadweight cost by $91.2\%$ relative to pure continuous `TPoW-v1`. (b) H100 structural slack progression from the unfused baseline ($61.4\%$) down to per-chip calibration ($2.2\%$). The asterisk ($0.0\%^*$) marks zero intra-epoch time-sliced slack under per-chip capped compliance at $\phi_{\text{fault}} = 0$ when paired with a continuous VRAM-wiping probe imposing $\tau_{\text{sw}} \ge 2.56\text{ s}$ at $E \le 60\text{ s}$ (Proposition 5).*

Table 8 and Figure 3 bound the steady-state economics of all three regimes. First, scaling pure continuous `TPoW-v1` (Mode A) to a plausible global frontier fleet of $1{,}000{,}000$ H100-equivalents burns $1.53\text{ GW}$ continuously (roughly 1.5 nuclear power reactors, $\$1.07\text{B/yr}$ in electricity) and destroys $\$26.28\text{B/yr}$ in productive compute value ($\$27.35\text{B/yr}$ total); no coalition of major powers will pay that deadweight tax indefinitely outside an acute pause. Second, pure PoUW leaves an open $6.39 \times 10^{25}\text{ BF16 FLOP/yr}$ door on 10,000 H100s ($1.28 \times 10^{26}\text{ FP8 FLOP/yr}$) from unclosed diurnal idle ($25.0\%$) and intra-inference slack ($26.25\%$), breaching EU AI Act thresholds within two months.

Third, hybrid PoUW+`TPoW-v1` (Mode C) cuts total annual cost by $91.2\%$ relative to Mode A ($\$24.0\text{M/yr}$ vs. $\$273.5\text{M/yr}$ total, or $\$271.4\text{M/yr}$ incremental) while compressing covert leakage from $6.39 \times 10^{25}$ down to $6.24 \times 10^{24}\text{ BF16 FLOP/yr}$ at $5.0\%$ residual slack. Two operational caveats separate Mode C's two halves. Running `TPoW-v1` strictly during diurnal idle troughs (Mode C0, $\$2.68\text{M/yr}$) causes zero commercial serving interference and deploys today via coarse time-division scheduling, whereas interleaving `TPoW-v1` into sub-second intra-inference gaps treats the $10\%$ active serving tax as a modeling assumption. Commercial LLM decode runs in BF16 or FP8 and is HBM3-bandwidth-bound, while fused `TPoW-v1` runs compute-bound INT8 that cycles $64.375\text{ MiB}$ of weights through H100's $50\text{ MiB}$ L2 cache and immediately saturates the $700\text{ W}$ software power cap; evicting key-value (KV) cache lines from L2 and depressing clocks under power cap can inflate P99 time-per-output-token (TPOT) well above $10\%$ unless scheduling isolates decode and filler phases. Combining heterogeneous BF16/FP8 PoUW tickets and INT8 `TPoW-v1` units into a single per-epoch compliance inequality, $\alpha_{\text{pouw}} U_{\text{pouw}} + \alpha_{\text{tpow}} U_{\text{tpow}} \ge 1 - s$, also requires calibrating cross-format exchange weights $(\alpha_{\text{pouw}}, \alpha_{\text{tpow}})$ that neither invite format arbitrage nor penalize legitimate HBM-saturated decode bursts, likely requiring memory-bandwidth telemetry alongside compute accounting (Open Problem 4).

## 7. A composable treaty architecture: where TPoW belongs

### 7.1 The four-layer defense-in-depth stack

Mapping onto Baker et al.'s Six Layers of Verification [9] and the Strategic Stability Alliance's technical verification map [83], Figure 4 places `TPoW-v1` inside Layer 3 of a four-layer composable verification stack:

- *Layer 1 (Physical perimeter, supply chain, and facility accounting)* tracks foundry wafers, CoWoS packaging, and HBM allocations [79], registers declared datacenters, and monitors substation megawatt loads and overhead thermal imagery [90] to bound undeclared shadow clusters.
- *Layer 2 (Chip binding, out-of-band telemetry, and interconnect control)* pairs near-term CVM+GPU Confidential Computing attestation [62] with external Rogowski supply-current probes [43] and egress network certifiers [17] throttling paused pools below $0.1\text{ Gbps}$ (blocking Decoupled DiLoCo [23]), transitioning over 3 to 7 years to open-audited FlexHEG/HEM silicon [49, 74].
- *Layer 3 (Hybrid workload accounting and compute exhaustion)* is where `TPoW-v1` operates: authorized serving and licensed training run under PoUW+ZK or optimistic training proofs [6, 70], while `TPoW-v1` paired with a VRAM-occupancy proof closes declared-idle windows, emergency pauses, and intra-inference slack.
- *Layer 4 (Governance, open boundary discovery, and managed-access escalation)* maintains public adversarial optimization leaderboards (driving $\gamma_{\text{kern}} \to 0$ across every chip generation), versioned per-SKU specifications (`TPoW-v1` for Hopper/B200, `TPoW-v2` for B300 and non-NVIDIA chips), multi-witness transparency logs, and CWC-style short-notice on-site inspections.

```text
+-----------------------------------------------------------------------+    +-----------------------------+
| LAYER 4: Governance, Open Bounds & Managed-Access Escalation          |    | Role 1: Software Bridge     |
| Public optimization leaderboards (gamma_kern -> 0); versioned per-SKU |    | (2026-2030) Installed H100/ |
| specs (TPoW-v1 Hopper/B200 -> TPoW-v2 B300); logs; CWC-style OSI      |    | H200/B200 before HEMs       |
+-----------------------------------^-----------------------------------+    +--------------^--------------+
                                    |                                                       |
+-----------------------------------v-----------------------------------+    +--------------+--------------+
| LAYER 3: Workload Accounting & Compute Exhaustion       [TPoW Layer]  |--->| Role 2: Pause Circuit-Break |
| Active serving/training: PoUW + ZK / optimistic proofs                |    | Mixed-use/crisis idle pools |
| Idle/paused pools: continuous TPoW + VRAM proof; interleaved slack    |--->+-----------------------------+
+-----------------------------------^-----------------------------------+    | Role 3: PoUW Slack Closure  |
                                    |                                        | Diurnal + serving gap (-91%)|
+-----------------------------------v-----------------------------------+    +--------------+--------------+
| LAYER 2: Chip Binding, Physical Telemetry & Interconnect Control      |                   |
| Near-term (2026-2030): CVM+GPU-CC + Rogowski probes + RTT/egress      |    +--------------v--------------+
| certifiers (<0.1 Gbps blocks DiLoCo); long-term: open FlexHEG / HEM   |    | Role 4: Capability Dynamo.  |
+-----------------------------------^-----------------------------------+    | Audits declared GPU class   |
                                    |                                        +-----------------------------+
+-----------------------------------v-----------------------------------+
| LAYER 1: Physical Perimeter, Supply Chain & Facility Accounting       |
| Wafer / CoWoS & HBM supply tracking; declared fleet registry;         |
| substation MW metering; overhead thermal imagery (bounds shadow sites)|
+-----------------------------------------------------------------------+
```
*Figure 4: Four-layer composable international AI treaty verification stack (left) and the four operational roles of `TPoW-v1` inside Layer 3 (right).*

### 7.2 Four operational niches and the power-off decision rule

Within Layer 3, `TPoW-v1` fills four distinct deployment roles where its exact integer arithmetic, zero IP exposure, $1.43 \times 10^{6}:1$ operation asymmetry, and immediate software deployability outperform competing mechanisms:

1. *Software-only bridge before HEM/FlexHEG silicon turnover (2026 to 2030).* Next-generation hardware-enabled governance silicon requires years of open security-core design, international auditing, fab tape-outs, and global datacenter replacement. `TPoW-v1` executes today in software on installed H100, H200, and B200 fleets equipped with Confidential Computing, supplying verifiable capacity accounting during the transition window.
2. *Declared-idle exhaustion and emergency pause circuit-breaker.* During an acute crisis pause, a temporary frontier training moratorium, or the post-quota months of an annual FLOP cap, `TPoW-v1` verifies compliance instantaneously and remotely with zero weight or dataset exposure.

*Explicit decision rule: `TPoW-v1` saturation versus physical power-off.* A natural objection asks why a paused 10,000-H100 facility should burn $15.3\text{ MW}$ running `TPoW-v1` instead of opening the substation breaker to $0\text{ MW}$ and verifying cold standby via power meters and infrared satellites. *Verified physical power-off strictly dominates `TPoW-v1`* whenever an entire physically isolated building is paused for weeks or months and the TVA already operates tamper-evident substation meters and overhead thermal coverage (saving $\$29{,}376/\text{day}$ in electricity and thermal wear). Conversely, *`TPoW-v1` strictly dominates physical power-off* on mixed-use campuses (where 60% of a $100\text{ MW}$ site serves commercial inference while 40% is paused under a shared substation and chiller loop that facility-level MW meters cannot disaggregate), during diurnal or bursty idle troughs (where nightly cold-shutdown of thousands of liquid-cooled HGX boards induces thermal-cycling failures and destroys failover readiness), at day-one crisis onset (weeks before inspectors can wire tamper-evident substation meters on-site), and for physical inventory-presence verification (because an unpowered shell proves zero local computation, whereas it cannot prove the 10,000 H100s were not unbolted overnight and trucked to a clandestine site, while `TPoW-v1` proves the specific attested dies remain present and energized). 3. *PoUW slack-closure complement (Modes C0 and C).* In steady-state treaties permitting commercial serving, `TPoW-v1` closes the diurnal idle trough immediately with zero serving interference (Mode C0, Table 8), and extends via interleaved scheduling (Mode C, Section 6.3) to compress pure PoUW's residual serving slack down to $\approx 5\%$ without exposing commercial model weights. 4. *Trustless hardware capability dynamometer.* Synchronized periodic `TPoW-v1` runs independently measure the true aggregate tensor-core throughput of a declared cluster, catching over-declared dead inventory or concealed higher-class accelerators without trusting vendor datasheets or self-reported telemetry alone.

### 7.3 Institutional governance and cryptographic managed access

Even a mathematically sound protocol fails politically if signatories fear commercial espionage or asymmetric inspection bias. *Cryptographic managed access* restricts routine remote verification strictly to zero-IP artifacts: seeded `TPoW-v1` commitments, blinded ZK inference proofs, and coarse electrical/network envelopes. Physical on-site inspections (Tier 3) follow CWC Verification Annex Part X protocols [66], permitting operators to shroud proprietary storage arrays and software consoles while inspectors verify physical GPU serial numbers, power cabling, cooling temperatures, and quarantined RMA hardware. Alongside managed access, *open collaborative optimization* (as instantiated in the public Lucid Computing $\times$ Yukon `gpu-pow-challenge` benchmark, where Yukon hosts reproducible, sandboxed leaderboard evaluation) turns private kernel and toggle-minimization advantage $\gamma_{\text{kern}}$ into a public good: every treaty state and independent researcher shares an incentive to publish faster bit-exact solvers and exact cryptanalytic shortcuts, pulling $R_{\text{pub}}$ upward toward the true $700\text{ W}$ silicon limit before compliance floors $R_{\min}$ are locked into force.

## 8. Open problems, limitations, and research agenda

Five technical gaps must be closed to move `TPoW-v1` from an empirical Hopper benchmark to an operational layer of an international treaty:

1. *Cross-generation and cross-vendor specification (`TPoW-v2`).* Because NVIDIA Blackwell Ultra (`B300`, `sm_103a`) deprioritizes INT8 by $>10\times$ relative to BF16 and NVFP4 (Section 3.4), `TPoW-v2` must either target NVFP4 directly over an exact `E2M1`$\times 2$ alphabet with explicit K-chunk promotion below the hardware accumulator width, or choose a wider E4M3 integer alphabet exceeding 2-digit NVFP4 Karatsuba reach. Parallel exact integer specifications are also needed for Google TPUs, AWS Trainium, Microsoft Maia, and Huawei Ascend so treaties avoid single-vendor lock-in.
2. *Companion continuous VRAM-occupancy and host-DRAM proofs.* Fused `TPoW-v1` uses $<0.4\%$ of HBM3, leaving both the SRAM-only INT8 ASIC outsourcing threat and instant parked-weight switching open. Designing an incompressible HBM3+DRAM occupancy challenge (building on [17, 27, 58, 71]) that maintains continuous $>95\%$ residency across $80$ to $141\text{ GB}$ HBM3 challenged at unpredictable intra-epoch timestamps simultaneously defeats SRAM-only proxy ASICs, blocks asynchronous PCIe DMA prefetch and small $4$ to $8\text{ GB}$ shards, and triggers Proposition 5's zero-slack cutoff ($\tau_{\text{sw}} > s_{\text{intra}} E$ at $\phi_{\text{fault}} = 0$).
3. *State-grade hardware binding, cluster Rogowski aggregation, and waveform mimicry.* Today's software-deployable binding relies on vendor GPU Confidential Computing plus external Rogowski supply-current monitoring [43]. Engineering multi-window, cross-node statistical aggregation to tame 10,000-GPU Rogowski false-alarm base rates, and red-teaming whether a state adversary who breaks GPU CC can shape covert training power profiles (via dummy tensor padding or micro-batch scheduling) to mimic flat uniform-toggle `TPoW-v1` supply current, remain urgent empirical experiments alongside open-audited FlexHEG silicon [73, 74].
4. *Closing the PoUW-ZK composition gap, cross-format accounting, and DiLoCo egress enforcement.* Making Hybrid Mode C fully sound requires solving Kubů's composition open problem [48]: binding PoUW matmul tickets cryptographically to zkML inference witnesses [6] so provers cannot mine synthetic matrices while claiming commercial serving [13]. It also requires formalizing non-arbitrageable cross-format BF16/FP8-to-INT8 capacity conservation ($\alpha_{\text{pouw}} U_{\text{pouw}} + \alpha_{\text{tpow}} U_{\text{tpow}} \ge 1 - s$), engineering low-jitter interleaved scheduling for HBM-bound decode, and enforcing sub-$0.1\text{ Gbps}$ egress certifiers against Decoupled DiLoCo [23] and covert-RL rollout harvesting [19].
5. *Empirical hot-rack calibration and fixed-$W$ theoretical bounds.* Closing `M1` requires multi-hour sustained hot-rack runs across air- and liquid-cooled H100 and H200 clusters under Confidential Computing mode to measure fused sustained $R_{\text{pub}}$ alongside empirical $\epsilon_{\text{bin}}$, $\epsilon_{\text{therm}}$, and $\epsilon_{\text{cc}}$, together with completing the pending `h200-sxm` baseline, unthrottled 112-core AMX measurements, and multi-GPU poaching tests. On the theoretical side, ruling out any sub-cubic exact integer algorithm exploiting `TPoW-v1`'s extreme $2^{26} \times 4096$ by $4096 \times 4096$ fixed-$W$ rectangular aspect ratio over $[-128, 127]$ remains open.

## 9. Conclusion

Verifying an international AI pacing agreement requires separating what a cluster computed from whether spare capacity remained for covert frontier training. `TPoW-v1` shows that bit-exact integer tensor-core exhaustion achieves cross-vendor functional portability, native roofline saturation on INT8-capable Hopper and B200 dies, zero IP disclosure, negligible PCIe Confidential Computing overhead, and real-time CPU auditability at datacenter scale, while avoiding the floating-point modeling traps and Poisson variance of lottery-based PoUW.

Quantitative modeling also fixes strict limits on where `TPoW-v1` belongs. Pure continuous exhaustion is economically unsustainable in steady state, episodic spot-checks fail via checkpointed temporal arbitrage, and no pure mathematical function prevents hardware outsourcing, SRAM-only proxy ASICs, parked VRAM state, or undeclared shadow clusters without chip binding, continuous companion memory probes, and supply-chain accounting. Deployed inside Layer 3 of a four-layer verification stack alongside external supply-current telemetry, egress certifiers, and workload proofs, `TPoW-v1` supplies an immediate 2026 to 2030 bridge prior to HEM silicon, a remote pause circuit-breaker for mixed-use and day-one crisis clusters, a PoUW slack-closure complement, and a trustless capability dynamometer. Designing `TPoW-v2` for Blackwell Ultra NVFP4, pairing it with a continuous $>95\%$ HBM3 occupancy probe, and measuring sustained fused hot-rack calibration floors across live Hopper racks are the three immediate engineering steps required to make that layer treaty-ready.

#### Acknowledgments and disclosure

The author is Director of Research Partnerships at Lucid Computing, which builds verifiable and confidential compute infrastructure, maintains the open-source `gpu-pow-challenge` (`TPoW-v1`) specification, and hosts the NVIDIA H100 SXM5 and Intel Xeon Platinum 8480CL testbed nodes referenced in this paper. All empirical measurements, benchmark code, red-team findings, and negative results reported here are published openly and derive from deterministic harness logs verifiable against `SPEC.md` and `tests/vectors/tpow-v1.json`; the analytical bounds, threat assessments, and treaty recommendations reflect independent technical analysis.

## References

[1] Onni Aarne and James Petrie. International security applications of flexible hardware-enabled guarantees, June 2025. URL <https://arxiv.org/abs/2506.15100>.

[2] Onni Aarne, Tim Fist, and Caleb Withers. Secure, governable chips: Using on-chip mechanisms to manage national security risks from AI & advanced computing. Technical report, Center for a New American Security (CNAS), January 2024. URL <https://www.cnas.org/publications/reports/secure-governable-chips>.

[3] Nir Ailon and Bernard Chazelle. The fast Johnson-Lindenstrauss transform and approximate nearest neighbors. *SIAM Journal on Computing*, 39(1):302-322, 2009. doi: 10.1137/060673096.

[4] Josh Alman and Virginia Vassilevska Williams. Truly subquadratic 3SUM and truly subcubic APSP via triangles in sparse lopsided graphs, October 2026. URL <https://arxiv.org/abs/2610.06783>.

[5] Attestable. Pacing AI requires proof. Attestable Blog, 2026\natexlaba. URL <https://attestable.com/blog/pacing-ai-requires-proof>.

[6] Attestable. Proving LLMs at scale. Attestable Blog, August 2026\natexlabb. URL <https://attestable.com/blog/proving-llms-scale>.

[7] Adam Back. Hashcash - a denial of service counter-measure. Technical report, August 2002. URL <http://www.hashcash.org/papers/hashcash.pdf>.

[8] Erez Badash, Dan Boneh, Ilan Komargodski, and Megha Srivastava. Hawkeye: Reproducing GPU-level non-determinism. In *Proceedings of Machine Learning and Systems (MLSys 2026)*, 2026. URL <https://arxiv.org/abs/2603.20421>.

[9] Mauricio Baker, Gabriel Kulp, Oliver Marks, Miles Brundage, and Lennart Heim. Verifying international agreements on AI: Six layers of verification for rules on large-scale AI development and deployment, July 2025. URL <https://arxiv.org/abs/2507.15916>.

[10] Alejandro Baldominos and Yago Sáez. Coin.AI: A proof-of-useful-work scheme for blockchain-based distributed deep learning. *Entropy*, 21(8):723, 2019. doi: 10.3390/e21080723.

[11] Marshall Ball, Alon Rosen, Manuel Sabin, and Prashant Nalini Vasudevan. Proofs of useful work. Cryptology ePrint Archive, Paper 2017/203, 2017. URL <https://eprint.iacr.org/2017/203>.

[12] Marshall Ball, Alon Rosen, Manuel Sabin, and Prashant Nalini Vasudevan. Proofs of work from worst-case assumptions. In *Advances in Cryptology - CRYPTO 2018*, Lecture Notes in Computer Science, pages 789-819. Springer, 2018. doi: 10.1007/978-3-319-96884-1_26. URL <https://eprint.iacr.org/2018/559>.

[13] Abhinaba Basu. The usefulness gap in proof-of-useful-work: An empirical study of Pearl's cuPOW protocol, June 2026. URL <https://arxiv.org/abs/2606.04819>.

[14] Dan Boneh, Joseph Bonneau, Benedikt Bünz, and Ben Fisch. Verifiable delay functions. In *Advances in Cryptology - CRYPTO 2018*, Lecture Notes in Computer Science, pages 757-788. Springer, 2018. doi: 10.1007/978-3-319-96884-1_25.

[15] Miles Brundage, Shahar Avin, Jasmine Wang, Haydn Belfield, Gretchen Krueger, Gillian Hadfield, Heidy Khlaaf, Jingying Yang, Helen Toner, Ruth Fong, et al. Toward trustworthy AI development: Mechanisms for supporting verifiable claims, 2020. URL <https://arxiv.org/abs/2004.07213>.

[16] BTX. MatMul proof-of-work specification. BTX Protocol Documentation, 2026. URL <https://btx.dev/docs/specs/matmul-pow/>.

[17] Naci Cankaya. A system overview for near-term, low-trust AI compute verification. Working paper, Machine Intelligence Research Institute (MIRI), Technical Governance Team, June 2026. URL <https://techgov.intelligence.org/research/a-system-overview-for-near-term-low-trust-ai-compute-verification>. Published 23 June 2026.

[18] Dami Choi, Yonadav Shavit, and David Duvenaud. Tools for verifying neural models' training data. In *Advances in Neural Information Processing Systems (NeurIPS)*, volume 36, pages 1154-1188, 2023. URL <https://arxiv.org/abs/2307.00682>.

[19] Joshua Clymer. Can governments quickly and cheaply slow AI training? AI Alignment Forum, March 2026. URL <https://www.alignmentforum.org/posts/Xzf3eMnhTko7AxnEy/can-governments-quickly-and-cheaply-slow-ai-training>.

[20] Bram Cohen and Krzysztof Pietrzak. Simple proofs of sequential work. In *Advances in Cryptology - EUROCRYPT 2018*, Lecture Notes in Computer Science, pages 451-467. Springer, 2018. doi: 10.1007/978-3-319-78375-8_15.

[21] Greg Colvin, Andrea Lanfranchi, Michael Carter, and IfDefElse. EIP-1057: ProgPoW, a programmatic proof-of-work. Ethereum Improvement Proposals, No. 1057, May 2018. URL <https://eips.ethereum.org/EIPS/eip-1057>.

[22] DeepSeek-AI. DeepSeek-V3 technical report, December 2024. URL <https://arxiv.org/abs/2412.19437>.

[23] Arthur Douillard, Keith Rush, Yani Donchev, Zachary Charles, Nova Fallen, Ayush Dubey, Ionel Gog, Josef Dean, Blake Woodworth, Zachary Garrett, Nate Keating, Jenny Bishop, Henry Prior, Edouard Yvinec, Arthur Szlam, Marc'Aurelio Ranzato, and Jeff Dean. Decoupled DiLoCo for resilient distributed pre-training, April 2026. URL <https://arxiv.org/abs/2604.21428>.

[24] Michael Dubrovsky, Marshall Ball, and Bogdan Penkovsky. Optical proof of work, 2019. URL <https://arxiv.org/abs/1911.05193>.

[25] Jean-Guillaume Dumas, Clément Pernet, and Alexandre Sedoglavic. A non-commutative algorithm for multiplying $4 \times 4$ matrices using 48 non-complex multiplications, 2025. URL <https://arxiv.org/abs/2506.13242>.

[26] Cynthia Dwork and Moni Naor. Pricing via processing or combatting junk mail. In *Advances in Cryptology - CRYPTO' 92*, volume 740 of *Lecture Notes in Computer Science*, pages 139-147. Springer, 1993. doi: 10.1007/3-540-48071-4_10.

[27] Stefan Dziembowski, Sebastian Faust, Vladimir Kolmogorov, and Krzysztof Pietrzak. Proofs of space. In *Advances in Cryptology - CRYPTO 2015*, Lecture Notes in Computer Science, pages 585-605. Springer, 2015. doi: 10.1007/978-3-662-48000-7_29. URL <https://eprint.iacr.org/2013/796>.

[28] European Parliament and Council of the European Union. Regulation (EU) 2024/1689 laying down harmonised rules on artificial intelligence (Artificial Intelligence Act). Official Journal of the European Union, OJ L, 2024/1689, 12 July 2024 (Article 51(2), $10^{25}$ FLOP threshold), 2024. URL <https://eur-lex.europa.eu/eli/reg/2024/1689/oj>.

[29] Executive Office of the President. Executive Order 14110: Safe, secure, and trustworthy development and use of artificial intelligence. Federal Register, Vol. 88, No. 210, pp. 75191-75226 (issued 30 October 2023; revoked January 2025), 2023. URL <https://www.federalregister.gov/documents/2023/11/01/2023-24283/safe-secure-and-trustworthy-development-and-use-of-artificial-intelligence>.

[30] Congyu Fang, Hengrui Jia, Anvith Thudi, Mohammad Yaghini, Christopher A. Choquette-Choo, Natalie Dullerud, Varun Chandrasekaran, and Nicolas Papernot. Proof-of-learning is currently more broken than you think. In *2023 IEEE 8th European Symposium on Security and Privacy (EuroS&P)*, pages 797-816. IEEE, 2023. doi: 10.1109/EuroSP57164.2023.00052.

[31] Matthias Fitzi, Aggelos Kiayias, Giorgos Panagiotakos, and Alexander Russell. Ofelimos: Combinatorial optimization via proof-of-useful-work. In *Advances in Cryptology - CRYPTO 2022*, Lecture Notes in Computer Science, pages 339-369. Springer, 2022. doi: 10.1007/978-3-031-15979-4_12. URL <https://eprint.iacr.org/2021/1379>.

[32] R\=usi\cn\vs Freivalds. Fast probabilistic algorithms. In *Mathematical Foundations of Computer Science 1979 (MFCS '79)*, Lecture Notes in Computer Science, pages 57-69. Springer, 1979. doi: 10.1007/3-540-09526-8_5.

[33] Yanni Georghiades, Steven Flolid, and Sriram Vishwanath. HashCore: Proof-of-work functions for general purpose processors, 2019. URL <https://arxiv.org/abs/1902.00112>.

[34] Aaron Grattafiori, Abhimanyu Dubey, Abhinav Jauhri, Abhinav Pandey, Abhishek Kadian, Ahmad Al-Dahle, Aiesha Letman, Akhil Mathur, Alan Schelten, Alex Vaughan, et al. The Llama 3 herd of models, July 2024. URL <https://arxiv.org/abs/2407.21783>.

[35] Lennart Heim and Leonie Koessler. Training compute thresholds: Features and functions in AI regulation, May 2024. URL <https://arxiv.org/abs/2405.10799>.

[36] Felix Hoffmann. Challenges of proof-of-useful-work (PoUW). In *2022 IEEE 1st Global Emerging Technology Blockchain Forum: Blockchain & Beyond (iGETblockchain)*, pages 1-5. IEEE, 2022. doi: 10.1109/iGETblockchain56591.2022.10087185.

[37] Jordan Hoffmann, Sebastian Borgeaud, Arthur Mensch, Elena Buchatskaya, Trevor Cai, Eliza Rutherford, Diego de Las Casas, Lisa Anne Hendricks, Johannes Welbl, Aidan Clark, et al. Training compute-optimal large language models. In *Advances in Neural Information Processing Systems (NeurIPS)*, volume 35, pages 30016-30030, 2022. URL <https://arxiv.org/abs/2203.15556>.

[38] Jianyu Huang, Chenhan D. Yu, and Robert A. van de Geijn. Implementing Strassen's algorithm with CUTLASS on NVIDIA Volta GPUs, 2018. URL <https://arxiv.org/abs/1808.07984>.

[39] International Atomic Energy Agency. The Structure and Content of Agreements Between the Agency and States Required in Connection with the Treaty on the Non-Proliferation of Nuclear Weapons. IAEA Information Circular INFCIRC/153 (Corrected), June 1972. URL <https://www.iaea.org/Publications/Documents/Infcircs/Others/infcirc153.pdf>.

[40] International Atomic Energy Agency. Model Protocol Additional to the Agreement(s) Between State(s) and the International Atomic Energy Agency for the Application of Safeguards. IAEA Information Circular INFCIRC/540 (Corrected), September 1997. URL <https://www.iaea.org/Publications/Documents/Infcircs/1997/infcirc540c.pdf>.

[41] Hengrui Jia, Mohammad Yaghini, Christopher A. Choquette-Choo, Natalie Dullerud, Anvith Thudi, Varun Chandrasekaran, and Nicolas Papernot. Proof-of-learning: Definitions and practice. In *2021 IEEE Symposium on Security and Privacy (SP)*, pages 1039-1056. IEEE, 2021. doi: 10.1109/SP40001.2021.00106.

[42] Daniel Kang, Tatsunori Hashimoto, Ion Stoica, and Yi Sun. Scaling up trustless DNN inference with zero-knowledge proofs, 2022. URL <https://arxiv.org/abs/2210.08674>.

[43] Tom Kimpson. Verifying declared AI workloads from GPU supply current, November 2026. URL <https://arxiv.org/abs/2611.29982>.

[44] Daniel Kokotajlo et al. AI 2040: Plan A. AI Futures Project, July 2026. URL <https://blog.aifutures.org/p/ai-2040-plan-a>.

[45] Ilan Komargodski and Omri Weinstein. Proofs of useful work from arbitrary matrix multiplication, 2025. URL <https://arxiv.org/abs/2504.09971>. Version 4 (updated November 2025); IACR Cryptology ePrint Archive, Paper 2025/685. Earlier versions (v1-v3) also list Itamar Schen.

[46] Zhifeng Kong, Amrita Roy Chowdhury, and Kamalika Chaudhuri. Forgeability and membership inference attacks. In *Proceedings of the 15th ACM Workshop on Artificial Intelligence and Security (AISec '22)*, pages 25-31. ACM, 2022. doi: 10.1145/3560830.3563731.

[47] Zhifeng Kong, Amrita Roy Chowdhury, and Kamalika Chaudhuri. Can membership inferencing be refuted?, 2023. URL <https://arxiv.org/abs/2303.03648>.

[48] Ondřej Kubů. Proof of useful work for verifying AI treaties. Personal research essay, also cross-posted on Substack, LessWrong, and the EA Forum, October 2026. URL <https://ondrejkubu.github.io/writing/pouw-verification.html>. Published 9 October 2026.

[49] Gabriel Kulp, Daniel Gonzales, Everett Smith, Lennart Heim, Prateek Puri, Michael J. D. Vermeer, and Zev Winkelman. Hardware-enabled governance mechanisms: Developing technical solutions to exempt items otherwise classified under export control classification numbers 3A090 and 4A090. Working Paper WR-A3056-1, RAND Corporation, January 2024. URL <https://www.rand.org/pubs/working_papers/WRA3056-1.html>.

[50] Ben Laurie, Adam Langley, and Emilia Kasper. Certificate Transparency. RFC 6962, Internet Engineering Task Force (IETF), June 2013. URL <https://datatracker.ietf.org/doc/html/rfc6962>.

[51] League of Entropy. drand: Distributed randomness beacon cryptography specification. drand Documentation (quicknet unchained BLS12-381 beacon), 2024. URL <https://drand.love/docs/cryptography/>.

[52] Seunghwa Lee, Hankyung Ko, Jihye Kim, and Hyunok Oh. vCNN: Verifiable convolutional neural network based on zk-SNARKs. *IEEE Transactions on Dependable and Secure Computing*, 21(4):4254-4270, 2024. doi: 10.1109/TDSC.2023.3348760. URL <https://eprint.iacr.org/2020/584>.

[53] Andrei Lihu, Jincheng Du, Igor Barjaktarevic, Patrick Gerzanics, and Mark Harvilla. A proof of useful work for artificial intelligence on the blockchain, 2020. URL <https://arxiv.org/abs/2001.09244>.

[54] Tianyi Liu, Xiang Xie, and Yupeng Zhang. zkCNN: Zero knowledge proofs for convolutional neural network predictions and accuracy. In *Proceedings of the 2021 ACM SIGSAC Conference on Computer and Communications Security (CCS '21)*, pages 2968-2985. ACM, 2021. doi: 10.1145/3460120.3485379. URL <https://eprint.iacr.org/2021/673>.

[55] Weile Luo, Ruibo Fan, Zeyu Li, Dayou Du, Qiang Wang, and Xiaowen Chu. Benchmarking and dissecting the NVIDIA Hopper GPU architecture, 2024. URL <https://arxiv.org/abs/2402.13499>.

[56] Mohammad Mahmoody, Tal Moran, and Salil Vadhan. Publicly verifiable proofs of sequential work. In *Proceedings of the 4th Conference on Innovations in Theoretical Computer Science (ITCS '13)*, pages 373-388. ACM, 2013. doi: 10.1145/2422436.2422479.

[57] Andrew Miller, Ahmed Kosba, Jonathan Katz, and Elaine Shi. Nonoutsourceable scratch-off puzzles to discourage Bitcoin mining coalitions. In *Proceedings of the 22nd ACM SIGSAC Conference on Computer and Communications Security (CCS '15)*, pages 680-691. ACM, 2015. doi: 10.1145/2810103.2813621.

[58] Saleh K. Monfared, Fatemeh Ganji, Dan Holcomb, and Shahin Tajik. Timing and memory telemetry on GPUs for AI governance, February 2026. URL <https://arxiv.org/abs/2602.09369>.

[59] Fabian Monrose, Peter Wyckoff, and Aviel D. Rubin. Distributed execution with remote audit. In *Proceedings of the Network and Distributed System Security Symposium (NDSS 1999)*, 1999. URL <https://www.ndss-symposium.org/ndss1999/distributed-execution-remote-audit/>.

[60] Satoshi Nakamoto. Bitcoin: A peer-to-peer electronic cash system. Whitepaper, October 2008. URL <https://bitcoin.org/bitcoin.pdf>.

[61] National Institute of Standards and Technology. Secure Hash Standard (SHS). Federal Information Processing Standards Publication (FIPS PUB) 180-4, U.S. Department of Commerce, August 2015. URL <https://csrc.nist.gov/pubs/fips/180-4/upd1/final>.

[62] Rob Nertney. Confidential compute on NVIDIA Hopper H100. Technical Whitepaper WP-11459-001, v1.0, NVIDIA Corporation, July 2023. URL <https://images.nvidia.com/aem-dam/en-zz/Solutions/data-center/HCC-Whitepaper-v1.0.pdf>.

[63] Alexander Novikov, Ngân Vũ, Marvin Eisenberger, Emilien Dupont, Po-Sen Huang, Adam Zsolt Wagner, Sergey Shirobokov, Borislav Kozlovskii, Francisco J. R. Ruiz, Abbas Mehrabian, M. Pawan Kumar, Abigail See, Swarat Chaudhuri, George Holland, Alex Davies, Sebastian Nowozin, Pushmeet Kohli, and Matej Balog. AlphaEvolve: A coding agent for scientific and algorithmic discovery, 2025. URL <https://arxiv.org/abs/2506.13131>.

[64] NVIDIA Corporation. NVIDIA H100 Tensor Core GPU architecture. Technical Whitepaper V1.04, NVIDIA Corporation, 2022. URL <https://resources.nvidia.com/en-us-hopper-architecture/nvidia-h100-tensor-c>.

[65] Jack Min Ong, Matthew Di Ferrante, Aaron Pazdera, Ryan Garner, Sami Jaghouar, Manveer Basra, Max Ryabinin, and Johannes Hagemann. TOPLOC: A locality sensitive hashing scheme for trustless verifiable inference, 2025. URL <https://arxiv.org/abs/2501.16007>.

[66] Organisation for the Prohibition of Chemical Weapons. Convention on the Prohibition of the Development, Production, Stockpiling and Use of Chemical Weapons and on Their Destruction (Chemical Weapons Convention). Opened for signature 13 January 1993, entered into force 29 April 1997; Annex on Implementation and Verification (Part X, Managed Access) and Confidentiality Annex, 1993. URL <https://www.opcw.org/chemical-weapons-convention>.

[67] Katsuhisa Ozaki, Takeshi Ogita, Shin'ichi Oishi, and Siegfried M. Rump. Error-free transformations of matrix multiplication by using fast routines of matrix multiplication and its applications. *Numerical Algorithms*, 59(1):95-118, 2012. doi: 10.1007/s11075-011-9478-1.

[68] Pearl Research Labs. Proof of useful work. Pearl Research Blog, 2026. URL <https://pearlresearch.ai/research/blog/proof-of-useful-work>.

[69] Pearl Research Team. Pearl floating point scheme specification. Whitepaper, Pearl Research Labs, September 2026. URL <https://pearlresearch.ai/Pearl_Whitepaper.pdf>.

[70] Pierre Peigné, Ky Nguyen, and Paul Wang. Proposals and challenges for zero-knowledge verification of frontier AI training, June 2026. URL <https://arxiv.org/abs/2606.05433>. Version 3 updated October 2026.

[71] Daniele Perito and Gene Tsudik. Secure code update for embedded devices via proofs of secure erasure. In *Computer Security - ESORICS 2010*, Lecture Notes in Computer Science, pages 643-662. Springer, 2010. doi: 10.1007/978-3-642-15497-3_39.

[72] James Petrie. Research priorities for AI compute verification. Forthcoming research agenda (draft of 31 August 2026), August 2026. URL <https://docs.google.com/document/d/1xnZpe_FwJyT50aQfA9bDDNddJmNUcT0fwyQ_PixXEQg/>.

[73] James Petrie and Onni Aarne. Technical options for flexible hardware-enabled guarantees, June 2025. URL <https://arxiv.org/abs/2506.03409>.

[74] James Petrie, Onni Aarne, Nora Ammann, and David Dalrymple. Flexible hardware-enabled guarantees for AI compute, June 2025. URL <https://arxiv.org/abs/2506.15093>.

[75] Robi Rahman and Sabiha Tajdari. Detecting hidden ML training with zero-overhead telemetry, June 2026. URL <https://arxiv.org/abs/2606.19262>. Technical AI Governance Research Workshop at ICML 2026.

[76] Girish Sastry, Lennart Heim, Haydn Belfield, Markus Anderljung, Miles Brundage, Julian Hazell, Cullen O'Keefe, Gillian K. Hadfield, Richard Ngo, Konstantin Pilz, George Gor, Emma Bluemke, Sarah Shoker, Janet Egan, Robert F. Trager, Shahar Avin, Adrian Weller, Yoshua Bengio, and Diane Coyle. Computing power and the governance of artificial intelligence, February 2024. URL <https://arxiv.org/abs/2402.08797>.

[77] Aaron Scher and Lisa Thiergart. Mechanisms to verify international agreements about AI development, June 2025. URL <https://arxiv.org/abs/2506.15867>. Machine Intelligence Research Institute (MIRI).

[78] Jaime Sevilla, Lennart Heim, Anson Ho, Tamay Besiroglu, Marius Hobbhahn, and Pablo Villalobos. Compute trends across three eras of machine learning. In *2022 International Joint Conference on Neural Networks (IJCNN)*, pages 1-8. IEEE, 2022. doi: 10.1109/IJCNN55064.2022.9891914.

[79] Yonadav Shavit. What does it take to catch a Chinchilla? verifying rules on large-scale neural network training via compute monitoring, March 2023. URL <https://arxiv.org/abs/2303.11341>.

[80] Ali Shoker. Sustainable blockchain through proof of exercise. In *2017 IEEE 16th International Symposium on Network Computing and Applications (NCA)*, pages 1-9. IEEE, 2017. doi: 10.1109/NCA.2017.8171383.

[81] Tobin South, Alexander Camuto, Shrey Jain, Shayla Nguyen, Robert Mahari, Christian Paquin, Jason Morton, and Alex Pentland. Verifiable evaluations of machine learning models using zkSNARKs, 2024. URL <https://arxiv.org/abs/2402.02675>.

[82] Volker Strassen. Gaussian elimination is not optimal. *Numerische Mathematik*, 13(4):354-356, 1969. doi: 10.1007/BF02165411.

[83] Strategic Stability Alliance. Proofs of useful work for capacity accounting. AI Verification Tech Map, Mechanism R1, September 2026. URL <https://trustbutveri.fyi/mechanisms/proofs-of-useful-work/>.

[84] Haochen Sun, Jason Li, and Hongyang Zhang. zkLLM: Zero knowledge proofs for large language models. In *Proceedings of the 2024 ACM SIGSAC Conference on Computer and Communications Security (CCS '24)*, pages 4405-4419. ACM, 2024\natexlaba. doi: 10.1145/3658644.3670334.

[85] Yifan Sun, Yuhang Li, Yue Zhang, Yuchen Jin, and Huan Zhang. SVIP: Towards verifiable inference of open-source large language models, 2024\natexlabb. URL <https://arxiv.org/abs/2410.22307>.

[86] Anvith Thudi, Hengrui Jia, Ilia Shumailov, and Nicolas Papernot. On the necessity of auditable algorithmic definitions for machine unlearning. In *31st USENIX Security Symposium (USENIX Security 22)*, pages 4007-4022. USENIX Association, 2022. URL <https://www.usenix.org/conference/usenixsecurity22/presentation/thudi>.

[87] United Nations General Assembly. Comprehensive Nuclear-Test-Ban Treaty (CTBT). Adopted 10 September 1996, A/RES/50/245; Protocol Part I (International Monitoring System) and Part II (On-Site Inspections), 1996. URL <https://www.ctbto.org/our-work/verification-regime>.

[88] United States of America and Russian Federation. Treaty Between the United States of America and the Russian Federation on Measures for the Further Reduction and Limitation of Strategic Offensive Arms (New START). Signed 8 April 2010, entered into force 5 February 2011, 2010. URL <https://www.state.gov/strategic-arms-control-and-nonproliferation/>.

[89] United States of America and Union of Soviet Socialist Republics. Treaty Between the United States of America and the Union of Soviet Socialist Republics on the Elimination of Their Intermediate-Range and Shorter-Range Missiles (INF Treaty). Signed 8 December 1987, entered into force 1 June 1988, 1987. URL <https://disarmament.unoda.org/>.

[90] Akash R. Wasil, Tom Reed, Jack William Miller, and Peter Barnett. Verification methods for international AI agreements, August 2024. URL <https://arxiv.org/abs/2408.16074>.

[91] Shmuel Winograd. On multiplication of $2 \times 2$ matrices. *Linear Algebra and its Applications*, 4(4):381-388, 1971. doi: 10.1016/0024-3795(71)90009-7.

[92] Rui Zhang, Jian Liu, Yuan Ding, Zhibo Wang, Qingbiao Wu, and Kui Ren. "Adversarial Examples" for proof-of-learning. In *2022 IEEE Symposium on Security and Privacy (SP)*, pages 1408-1422. IEEE, 2022. doi: 10.1109/SP46214.2022.9833596.

[93] Lingchen Zhao, Qian Wang, Cong Wang, Qi Li, Chao Shen, and Bo Feng. VeriML: Enabling integrity assurances and fair payments for machine learning as a service. *IEEE Transactions on Parallel and Distributed Systems*, 32(10):2524-2540, 2021. doi: 10.1109/TPDS.2021.3068195.
