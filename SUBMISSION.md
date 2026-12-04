# Problem 2 – Illiquid Asset Valuation \& Uncertainty Calibration

**Candidate Name:** Sai Praharsh Pothula
**Institution \& Roll Identifier:** \[VIT Chennai | 23BRS1124]
**GitHub Repository Link:** https://github.com/Harshu-ux/yubi-challenge-shadowmark	
**Target Commit Hash:** \[SHA]

## 1\. Problem Definition

Most Indian corporate bonds trade a few times a year, yet platforms must show a fair price for every one daily. The task: price bonds with sparse, noisy, stale prints, and attach an uncertainty statement that is *provably* calibrated rather than a cosmetic ±.

## 2\. Solution Approach with use case

1. A desk opens the **Liquidity Galaxy**: every bond is a star (brightness = recency, halo = uncertainty).
2. Clicking a bond shows price, a **90% band** ("the next print lands here 9 times in 10"), a forward cone, and an **evidence trail** (e.g. 74% sibling bond, 26% peer curve).
3. **Ask the Market** ranks which single trade would remove the most book-wide uncertainty, so RFQs go where information is worth most.
4. **Shock Lab** reprices the book under rate moves, downgrades or sector widening.

Trade-offs: empirical-Bayes closed forms over MCMC (deterministic, 1.5 s/fit vs minutes); conformal over Bayesian intervals (coverage holds even when the model is wrong); zero-build vanilla-JS UI (no Node in the container).

## 3\. User Interface Design

Dark trading-terminal UI: canvas galaxy (pan/zoom, live WebSocket trade-tape with ripples along issuer links), bond deep-dive drawer, Ask the Market and an out-of-sample Proof dashboard. See README screenshots.

## 4\. System Architecture \& Technical Approach

* **Bond maths:** ICMA discounting, ACT/ACT, ACT/365F, 30E/360, short first coupons; Newton yield solver with Brent fallback.
* **Curve:** Nelson–Siegel–Svensson G-sec curve (grid + bounded least squares).
* **Roll-forward:** each print becomes a spread at today via structural roll-down plus Kalman-smoothed rating-group and sector factors; variance grows with age (variogram-estimated drift).
* **Peer curve:** bounded least squares; rating increments ≥ 0 make "worse rating ⇒ wider spread" true by construction.
* **Hierarchy:** issuer→bond Gaussian model, type-II-ML hyperparameters, exact leave-bond-out posteriors in O(n), which make evidence weights exact.
* **Robustness:** leave-one-out z-scores, Huber weights, reject beyond 6σ.
* **Uncertainty:** Mondrian split-conformal (rating × liquidity) calibrated on *the deployed procedure*, plus Adaptive Conformal Inference.

## 5\. Invariants, Concurrency \& Edge Conditions

Tested in 43 automated tests (Hypothesis property tests + adversarial):

* price↔yield round trip < 1e-9; par bond prices at exactly 100 on coupon date; price strictly decreasing in yield
* mark always inside its band; rating monotonicity even on adversarially inverted data
* **no look-ahead**: corrupting all post-cutoff data leaves the fit bit-identical
* deterministic refit; evidence weights sum to 1; posteriors match brute-force Gaussian conditioning
* 300 bp fat-finger print rejected, mark moves < 3 bp; brand-new issuer falls back to curve with full uncertainty; downgrade widens bands; replay scores each print *before* absorbing it.

## 6\. Empirical Benchmarks \& Performance Metrics

Seed 7: 219 bonds, 80 issuers, 2,252 prints, 28 never traded.

|Spread MAE vs truth (bps)|traded <60d|stale|never|all|
|-|-|-|-|-|
|**ShadowMark**|**5.3**|**10.1**|**16.5**|**8.0**|
|Last traded|9.4|25.9|36.1|17.4|
|Matrix (rating×tenor)|28.6|40.7|31.2|32.2|

Out-of-sample coverage (270 unseen prints): 54/64/71/80/**89.3**/94% at nominal 50–95%. Seeds 11/21/3 give 93.7/92.9/90.1% at 90%. CRPS 5.8 bp; price MAE ₹0.22/100. Pipeline 9 s end to end; marking all bonds 14 ms. Environment: Python 3.12 container, single CPU, synthetic market with known truth.

## 7\. Trade-Off Analysis \& Scalability Limits

* **Honest limits:** a model frozen 30 days without updates covers 76.7% (motivates incremental updates + ACI). The band covers the *hidden true value* for 87% of bonds, because calibration only sees bonds that trade (liquidity selection bias).
* **Scale:** fit 1.5 s → 2.5 s for 10× issuers (2,088 bonds, 27,685 prints). Bottlenecks at 10×: per-trade yield inversion during ingest (4.6 s) and the per-issuer Python loop in marginal likelihood. Fixes: vectorised Newton over a cash-flow tensor, incremental ingestion, and sharding issuers across workers (posteriors are independent per issuer).

## 8\. AI Assistance Audit Log

Tool: Claude (Anthropic) for code generation; every line reviewed and benchmarked by me.

1. **Staleness estimated as zero.** AI fitted drift by marginal likelihood on bond-level means. Diagnosis: averaging hides within-bond scatter, so data cannot identify drift. Fix: variogram regression of squared print differences on lag.
2. **Filter chasing single prints** (+4 bp bias). AI set Kalman noise from print noise only, ignoring cross-sectional error. Fix: MLE over an observation-noise inflation κ.
3. **Calibration mismatch.** Conformal was calibrated on a frozen model but deployed with incremental updates, giving 77% coverage at 90%. Fix: calibrate the deployed procedure.
4. **UI crash:** negative canvas radius from a future-dated animation.

