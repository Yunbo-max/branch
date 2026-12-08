# PSF-MTP: Predictive State Forecasting for Native Multi-Token Prediction

Research protocol drafted 2026-12-08. Source delivered; **no real Qwen CUDA
qualification, formal accuracy/speed result, or production cache adapter**.

## Scientific distinction from LinearSpec

LinearSpec (Wang et al., arXiv:2612.02985, 2026-12-02) avoids a drafter
prefill by inheriting the top target GDN layers and their states, continuing
their GDN recurrences and reading target GQA KV in place. It also uses a
sequential GDN head and context pointer. We attribute these operations to
LinearSpec, not to PSF-MTP.

PSF-MTP asks a different, narrower question: **Can a tiny forecaster predict
a frozen target's future GDN state *sketch* on its own sampled prefixes, and
can that forecast improve subsequent native-MTP proposals beyond access to
the same verified prefix state alone?** A state forecast must actually enter
the next conditional token distribution to support this hypothesis.

## Causal variables

Let c be the accepted token prefix. Obtain its frozen target hidden sequence
H_T(c), layer-26 GDN state S_0, and layer-26/27 mixer readouts. Native MTP
generates y_1,...,y_K using only c and previously sampled tokens.

Use a fixed random bilinear sketch of 4 heads:
  Z_0 = Pi(S_0),    Pi(S) = [P^T S_h Q] for h in {0,8,16,24}
where P,Q each have shape [128,8]. Hence Z is 256-dimensional, while one
layer's full [32,128,128] state has 524288 scalar coordinates.

Immediately AFTER consuming y_j with released native MTP:
  d_j = f_phi(h_j^MTP, Z_0, j)         # predicted true target state change
  Z_hat_j = Z_0 + d_j
  r_j = g_psi(Z_0, d_j)               # C05 forecast
  r_j = g_psi(Z_0, 0)                 # C05 anchor control
  q_(j+1) = softmax(W_lm(Adapt(h_j^MTP, gdn_readout, gqa_readout) + r_j))

The first proposal y_1 is the frozen target's main-head proposal and is
identical between C00..C05. There is no future-token leakage: r_j cannot
affect y_i for i <= j, and no target-future tensor is provided to sample().

## Supervision

For a completed sampled draft, the frozen target **privately** computes its
GDN state S_j^T after the SAME y_1,...,y_j for all j=1,...,K. Each state
is captured from layer-26's real recurrent cache. Do not treat hidden
activations as substitute for true state.

  L_state = (1/K) sum_j || d_j - (Pi(S_j^T)-Z_0) ||^2 /
                      max(mean_j ||Pi(S_j^T)-Z_0||^2, 1e-4)
  L = KL_on_student_draft_prefixes + lambda * L_state

The student sampling path is stop-gradient. The teacher is frozen; training
only updates adapter, state predictor and small feedback head. Feedback
gradients from the token loss reach the forecast network after its readout
has learned nonzero weights; state loss supplies earlier forecast gradients.
No gold answer or teacher future state enters online drafting.

The implementation uses a private incremental frozen-target cache and
snapshots each state after one token. A qualification gate compares the final
GDN cache and all aligned logits with the existing independent full-prefix
teacher forward. Cache mismatch means the experiment MUST NOT train.

## Minimum controlled matrix

C00: released recursive native MTP (no train)
C03: mixer fusion + matching small adapter, full-vocab on-policy KL
C04: C03 + final-K state-sketch auxiliary (no state-to-logit feedback)
C05_anchor: C03 + each-step predictor and shared feedback head using Z_0 only
C05_forecast: identical C05 parameterization + each-step predicted delta feedback

Primary null: C05_forecast does not improve held-out `mean_accepted_after_first`
or TV/KL over C05_anchor at matched data, seed, K, teacher-call and training
budgets. Supporting mechanism: state loss beats the zero-delta forecast error
on genuinely held-out inputs. All arms should report accepted lengths and
token budgets, not only training loss.

First bounded pilot: 64 training-question pool from GSM8K train, 32 optimizer
updates per arm, K=4, one seed, 32-64 disjoint held-out prompts, 2-4 sampled
drafts/prompt. This is a development experiment, not a proof of superiority.
Follow with 3 seeds, K in {2,4,8}, GSM8K + MBPP + length-stratified long
text and matched 8K-context acceptance before any deployment claim.

## Engineering qualification / limits

1. Test sample/replay p-q identity, exact time alignment, and causal invariance
   to changed future draft tokens. Test same parameter count for C05 arms.
2. CUDA qualify on pinned Qwen3.5-4B / AKR native MTP, check actual layer-26
   GDN cache, per-step teacher state labels and full-prefix/cached parity,
   finite nonzero gradients and reload equality. CPU mock CI is insufficient.
3. Current MTP first-step forward still uses all accepted-prefix hidden rows,
   creating a fresh full-prefix MTP cache each block; this does NOT learn
   LinearSpec's zero-prefill design.
4. True **GDN state jump** would require predicting/reconstructing enough of
   all selected layer matrices, their short-conv histories and GQA cache
   consistency, or applying a verified compressed transition under a bounded
   error mechanism. A 256-d sketch cannot replace the full target state.
5. A production drafter must maintain an accepted-prefix MTP cache separately
   from the speculative cache. Because MTP row t consumes hidden h_t and
   token embedding y_(t+1), the last speculative row MUST NOT be committed
   until its shifted token is accepted; reject/rollback must be exact.
   Under non-greedy sampling, use exact q_j for sampling and rejection
   correction. Current p/q verifier is a reference-only implementation.
6. Compare real SGLang/vLLM tokens/s, draft prefill, cache bytes, target
   verification and rollback, and peak GPU memory with LinearSpec once an
   equivalent production adapter exists. Do not infer speed from gate values
   or from state loss.

## Code map

- `state_forecast.py`: multi-horizon sketch predictor and feedback.
- `rollout.py`: next-token state feedback and anchor-matched control.
- `backend.py::teacher_trajectory`: private incremental ground-truth labels.
- `experiments.py`: GPU qualification, OPD training and reference acceptance.
- `tests/test_qwen35_predictive.py`: CPU causal, gradient and mock train suite.

Study status at submission: source delivered, not scientifically run.
