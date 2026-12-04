# ShadowMark

**Pricing bonds that rarely trade, and saying honestly how sure we are.**

Yubi Engineering Campus Challenge · Problem 2: Illiquid Asset Valuation & Uncertainty Calibration

![Liquidity Galaxy](docs/galaxy.png)

ShadowMark prices every bond in a book (including ones that have never traded) from the bonds around it. Each price comes with a 90% band that holds out of sample, plus an evidence trail showing where the price came from. It also ranks which trade would teach the desk the most.

## Run it (one command)

```bash
make run          # docker build + run: prints the benchmark report, then serves the UI
# open http://localhost:8000
```

The container runs the full pipeline on sample data (about 10 s) and prints the report, then serves the UI and API on port 8000.

| Command | What it does |
|---|---|
| `make run` | Build, run the pipeline, serve the UI |
| `make test` | Full test suite inside the pinned container (≈35 s) |
| `make bench` | Benchmark only → `reports/benchmark.json` |
| `make scale` | Fit-time scaling at 1×/3×/10× issuers |
| `make local` / `make local-test` | Same without Docker (Python ≥ 3.11 virtualenv, same pins) |

Plain Docker: `docker build -t shadowmark . && docker run --rm -p 8000:8000 shadowmark`

## Results (seed 7, out-of-sample)

| Spread MAE vs ground truth (bps) | traded <60d | stale | never traded | all |
|---|---|---|---|---|
| **ShadowMark** | **5.3** | **10.1** | **16.5** | **8.0** |
| Last traded price | 9.4 | 25.9 | 36.1 | 17.4 |
| Matrix (rating × tenor) | 28.6 | 40.7 | 31.2 | 32.2 |

- **Calibration:** 89.3% of 270 unseen prints fall inside the 90% band (94.1% inside the 95% band). On other seeds: 93.7%, 92.9%, 90.1%.
- **Live replay with Adaptive Conformal Inference:** 90.7% running coverage.
- **Speed:** 9 s end to end · 1.5 s per fit · 14 ms to mark and price every bond.
- **Determinism:** the hash `fbef1cd80316e217` is identical across machines.

## Architecture & execution flow

```
 simulator (known truth) ──► trades ──► exact yield inversion ──► I-spread over fitted NSS G-sec curve
                                                                         │
                     ┌───────────────────────────────────────────────────┘
                     ▼
   roll every print forward to today:  structural roll-down + Kalman factor drift (rating group, sector)
   variance grows with age (variogram-estimated drift) + rating-event variance
                     │
                     ▼
   monotone peer curve (bounded LSQ) ──► issuer→bond Gaussian hierarchy (type-II ML, exact posteriors)
                     │                         ▲   robust: leave-one-out z, Huber, reject > 6σ
                     ▼                         │   (iterate 5×, deterministic)
   marks + model σ ──► Mondrian split-conformal, calibrated on the *deployed* incremental procedure
                     │
                     ├─► 90% bands, evidence trail, forward cone
                     ├─► value-of-information ranking (exact posterior-variance reduction)
                     ├─► shock engine (rates / downgrade / sector)
                     └─► live replay: score print → ACI step → absorb → Kalman update → reprice issuer
```

Rolling-origin protocol (business days, T = valuation, H = 30). Conformal scores come from running the deployed procedure (fit at a cutoff, then update incrementally on each print) over windows `(T-3H, T-2H]` and `(T-2H, T-H]`. The test is a fresh replay over `(T-H, T]`. Every print is scored before the model absorbs it.

## Repository layout

```
src/shadowmark/
  core/        daycount.py · bond.py (schedules, accrued, price↔yield) · curve.py (NSS)
  market/      simulator.py: synthetic market with ground truth, fat fingers, a downgrade
  engine/      model.py (pipeline) · structural.py · hierarchy.py · kalman.py
               conformal.py (Mondrian + ACI) · analytics.py (VOI, shocks) · live.py (replay)
  eval/        baselines.py · metrics.py (CRPS, Wilson CI)
  api/         server.py (FastAPI + WebSocket) · checks.py (startup invariants)
  ui/static/   index.html · styles.css · app.js: zero-build, no CDN
  pipeline.py  end-to-end run + report
tests/         43 tests: property-based maths, exact posteriors, conformal guarantees,
               no-look-ahead, fat-finger, cold start, shocks, causal replay, API contract
```

## The UI

| | |
|---|---|
| ![Bond](docs/bond.png) | **Bond deep-dive:** price, guaranteed band, spread history with a forward uncertainty cone, an optional "oracle" truth overlay (simulator only), evidence trail, anatomy of the yield, siblings, prints (rejected outliers marked). |
| ![Ask](docs/ask.png) | **Ask the Market:** bonds ranked by ₹ of book-wide mark uncertainty a single new print would remove (it sharpens every sibling of the issuer too). |
| ![Proof](docs/proof.png) | **Proof:** calibration curve with Wilson CIs vs a naive Gaussian band, accuracy vs ground truth, live ACI trail, invariant lights, per-bucket coverage, model internals, honest limits. |
| ![Shock](docs/shock.png) | **Shock Lab:** parallel rate shifts, issuer downgrades, sector widening; P&L counter, book-uncertainty change, most-impacted bonds. |

Keyboard: `Space` play/pause the tape · `Esc` close drawer · double-click the galaxy to re-centre.

## API

| Endpoint | |
|---|---|
| `GET /api/overview` | KPIs, accuracy, coverage, timings |
| `GET /api/bonds` · `GET /api/links` | Marks, bands, PV01 · issuer and peer graph |
| `GET /api/bond/{i}` | Detail, evidence trail, prints, cone, truth series |
| `GET /api/voi` | Ask-the-market ranking |
| `POST /api/shock` | `{"kind": "rates"\|"downgrade"\|"sector", "target": int, "size": float}` |
| `GET /api/proof` | Calibration, invariants, diagnostics |
| `WS /ws/replay` | Live trade tape (`{"paused": false, "speed": 6}`) |

## Conventions & assumptions
- Spreads are I-spreads over a Nelson–Siegel–Svensson curve fitted daily to G-sec quotes.
- Discounting uses ICMA periodic compounding; accrual follows the bond's day count (ACT/ACT default; ACT/365F and 30E/360 supported). A coupon on the settlement date goes to the seller.
- Simplifications (documented): settlement T+0, unadjusted payment dates (no holiday calendar), fixed-coupon bullets only (no calls or step-ups).
- The market is synthetic and illustrative, not calibrated to real Indian data. That is deliberate: only a simulator knows the true value of an untraded bond, so it is the only setting where calibration can be measured honestly. `TradeBook` accepts real trade-reporting data unchanged.
