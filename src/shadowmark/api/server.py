"""FastAPI service: JSON endpoints, a WebSocket trade-tape replay, and the static UI."""
from __future__ import annotations

import asyncio
import math
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import numpy as np
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from ..core.bond import kernel
from ..engine.analytics import NOTIONAL_CR, CR, apply_shock, compute_marks
from ..engine.model import EVENT_VAR, RATING_GROUP
from ..market.simulator import RATINGS, SECTORS, SimConfig
from ..pipeline import ALPHA, State, run
from .checks import invariant_checks

STATIC = Path(__file__).resolve().parent.parent / "ui" / "static"
STATE: dict = {}


def _f(x, nd=4):
    if x is None:
        return None
    x = float(x)
    return None if not math.isfinite(x) else round(x, nd)


def build_state() -> None:
    seed = int(os.environ.get("SHADOWMARK_SEED", "7"))
    st = run(SimConfig(seed=seed), verbose=True)
    STATE["st"] = st
    STATE["checks"] = invariant_checks(st)
    STATE["bonds"] = _bond_rows(st)


@asynccontextmanager
async def lifespan(app: FastAPI):
    if "st" not in STATE:
        build_state()
    yield


app = FastAPI(title="ShadowMark", version="1.0.0", lifespan=lifespan)


def S() -> State:
    return STATE["st"]


def _band(st: State, b: int, spread=None, sd=None, curve=None):
    fit = st.fit_T
    spread = fit.mark_spread[b] if spread is None else spread
    sd = fit.mark_sd[b] if sd is None else sd
    half = st.q_exec[b] * math.sqrt(sd**2 + fit.noise_var[b])
    lo_s, hi_s = spread - half, spread + half
    p_hi = st.sm.price(fit, b, lo_s, curve)  # price falls as spread rises
    p_lo = st.sm.price(fit, b, hi_s, curve)
    return lo_s, hi_s, p_lo, p_hi, half


def _bond_rows(st: State) -> list[dict]:
    md, fit, m = st.md, st.fit_T, st.marks
    rows = []
    n_tr = np.bincount(st.sm.trades.bond[st.sm.trades.day <= fit.cutoff], minlength=len(md.bonds))
    for b in np.nonzero(fit.alive)[0]:
        bond = md.bonds[b]
        lo_s, hi_s, p_lo, p_hi, half = _band(st, b)
        last = int(fit.last_trade_day[b])
        rows.append(dict(
            i=int(b), id=bond.bond_id, issuer=md.bond_meta[b]["issuer"], issuer_idx=int(st.sm.static.issuer_idx[b]),
            sector=md.bond_meta[b]["sector"], sector_idx=int(st.sm.static.sector[b]),
            seniority=md.bond_meta[b]["seniority"], rating=RATINGS[fit.grade[b]], grade=int(fit.grade[b]),
            coupon=_f(bond.coupon * 100, 3), freq=bond.freq, maturity=str(bond.maturity), tenor=_f(fit.tenor[b], 3),
            spread_bps=_f(fit.mark_spread[b] * 1e4, 2), sd_bps=_f(fit.mark_sd[b] * 1e4, 2),
            lo_bps=_f(lo_s * 1e4, 2), hi_bps=_f(hi_s * 1e4, 2), half_bps=_f(half * 1e4, 2),
            price=_f(m.price[b]), price_lo=_f(p_lo), price_hi=_f(p_hi),
            ytm=_f((fit.curve(fit.tenor[b]) + fit.mark_spread[b]) * 100, 4),
            duration=_f(m.duration[b], 3), pv01=_f(m.pv01[b], 0),
            days_since_trade=(fit.cutoff - last) if last >= 0 else None, n_trades=int(n_tr[b]),
            liquidity="recent" if fit.recent_trades[b] > 0 else ("stale" if fit.P[b] > 0 else "never"),
            own_weight=_f(fit.post.k_own[b], 3),
        ))
    return rows


@app.get("/api/overview")
def overview():
    st = S()
    r = st.report
    acc = r["accuracy"]
    book_sd = float(np.nansum(st.marks.pv01 * st.marks.sd * 1e4))
    book_value = float(np.nansum(NOTIONAL_CR * CR / 100 * st.marks.dirty))
    return dict(
        config=r["config"], accuracy=acc, coverage_curve=r["coverage_curve"],
        naive_curve=r["naive_gaussian_curve"], live=r["live"], timings=r["timings"],
        determinism_hash=r["determinism_hash"], rating_actions=r["rating_actions"],
        band_truth_coverage=r["band_truth_coverage"], median_band_halfwidth_bps=r["median_band_halfwidth_bps"],
        crps_bps=r["crps_bps"], price_mae=r["price_mae_per_100"], book_sd_inr=book_sd, book_value_inr=book_value,
        notional_cr=NOTIONAL_CR, alpha=ALPHA, sectors=list(SECTORS), ratings=list(RATINGS),
        issuers=sorted({(b["issuer_idx"], b["issuer"]) for b in STATE["bonds"]}, key=lambda x: x[1]),
    )


@app.get("/api/bonds")
def bonds():
    return STATE["bonds"]


@app.get("/api/links")
def links():
    rows = STATE["bonds"]
    by_issuer: dict[int, list[dict]] = {}
    for r in rows:
        by_issuer.setdefault(r["issuer_idx"], []).append(r)
    out = []
    for grp in by_issuer.values():
        grp = sorted(grp, key=lambda r: r["tenor"])
        for a, b in zip(grp, grp[1:]):
            out.append(dict(s=a["i"], t=b["i"], kind="issuer"))
    # peer links: nearest-tenor bond of another issuer in the same sector & rating group
    for r in rows:
        best = None
        for o in rows:
            if o["issuer_idx"] == r["issuer_idx"] or o["sector_idx"] != r["sector_idx"]:
                continue
            if RATING_GROUP[o["grade"]] != RATING_GROUP[r["grade"]]:
                continue
            d = abs(o["tenor"] - r["tenor"])
            if best is None or d < best[0]:
                best = (d, o["i"])
        if best and r["i"] < best[1]:
            out.append(dict(s=r["i"], t=best[1], kind="peer"))
    return out


@app.get("/api/bond/{i}")
def bond_detail(i: int):
    st = S()
    md, fit, sm = st.md, st.fit_T, st.sm
    if i < 0 or i >= len(md.bonds) or not fit.alive[i]:
        raise HTTPException(404, "unknown or matured bond")
    row = next(r for r in STATE["bonds"] if r["i"] == i)
    tb = sm.trades
    m = (tb.bond == i) & (tb.day <= fit.cutoff)
    used = dict(zip(fit.obs_idx.tolist(), fit.obs_robust.tolist()))
    trades = [dict(date=str(md.dates[tb.day[j]]), day=int(tb.day[j]), spread_bps=_f(tb.spread[j] * 1e4, 2),
                   clean=_f(tb.clean[j]), size_cr=_f(tb.size[j], 2), weight=_f(used.get(int(j), 0.0), 3))
              for j in np.nonzero(m)[0]]
    # forward cone: how the 90% band widens if nobody trades
    cone = []
    for h in range(0, 61, 3):
        var = fit.mark_sd[i] ** 2 + fit.noise_var[i] + (fit.q_idio + fit.q_factor) * h
        cone.append(dict(h=h, lo_bps=_f((fit.mark_spread[i] - st.q_exec[i] * math.sqrt(var)) * 1e4, 2),
                         hi_bps=_f((fit.mark_spread[i] + st.q_exec[i] * math.sqrt(var)) * 1e4, 2)))
    truth = [dict(day=int(t), spread_bps=_f(md.true_spread[t, i] * 1e4, 2)) for t in range(0, fit.cutoff + 1, 2)]
    voi = next((v for v in st.voi if v["bond"] == i), None)
    issuer_idx = sm.static.issuer_idx[i]
    siblings = [r for r in STATE["bonds"] if r["issuer_idx"] == issuer_idx and r["i"] != i]
    return dict(
        bond=row, evidence=sm.evidence(fit, i), trades=trades, cone=cone, truth=truth,
        truth_now_bps=_f(md.true_spread[fit.cutoff, i] * 1e4, 2), voi=voi, siblings=siblings,
        dates=dict(first=str(md.dates[0]), cutoff=str(md.dates[fit.cutoff]), cutoff_day=fit.cutoff),
        curve_bps=_f(fit.curve(fit.tenor[i]) * 1e4, 2), structural_bps=_f(fit.f_C[i] * 1e4, 2),
    )


@app.get("/api/voi")
def voi():
    return S().voi


class ShockReq(BaseModel):
    kind: Literal["rates", "downgrade", "sector"]
    target: int | None = None
    size: float = Field(..., ge=-500, le=500)


@app.post("/api/shock")
def shock(req: ShockReq):
    st = S()
    fit = st.fit_T
    if req.kind in ("downgrade", "sector") and req.target is None:
        raise HTTPException(422, "target required")
    if req.kind == "downgrade" and not (1 <= req.size <= 6):
        raise HTTPException(422, "notches must be 1..6")
    try:
        spread, sd, curve = apply_shock(st.sm, fit, req.kind, req.target, req.size)
    except ValueError as e:
        raise HTTPException(422, str(e)) from e
    new = compute_marks(st.sm, fit, spread, sd, curve)
    out, pnl = [], 0.0
    for r in STATE["bonds"]:
        b = r["i"]
        d_price = new.price[b] - st.marks.price[b]
        if abs(d_price) < 1e-9 and abs(sd[b] - fit.mark_sd[b]) < 1e-12:
            continue
        lo_s, hi_s, p_lo, p_hi, half = _band(st, b, spread[b], sd[b], curve)
        pnl += d_price * NOTIONAL_CR * CR / 100
        out.append(dict(i=b, spread_bps=_f(spread[b] * 1e4, 2), sd_bps=_f(sd[b] * 1e4, 2), price=_f(new.price[b]),
                        d_price=_f(d_price), d_spread_bps=_f((spread[b] - fit.mark_spread[b]) * 1e4, 2),
                        half_bps=_f(half * 1e4, 2), price_lo=_f(p_lo), price_hi=_f(p_hi)))
    book_sd_after = float(np.nansum(new.pv01 * new.sd * 1e4))
    return dict(changed=out, pnl_inr=pnl, n_changed=len(out),
                book_sd_before=float(np.nansum(st.marks.pv01 * st.marks.sd * 1e4)), book_sd_after=book_sd_after)


@app.get("/api/proof")
def proof():
    st = S()
    r = st.report
    ev = st.events
    trail = [dict(seq=e["seq"], coverage=e["coverage"], static=e["static_coverage"], alpha_t=e["alpha_t"]) for e in ev]
    return dict(coverage_curve=r["coverage_curve"], naive_curve=r["naive_gaussian_curve"],
                by_bucket=r["coverage_by_bucket"], accuracy=r["accuracy"], diagnostics=r["diagnostics"],
                checks=STATE["checks"], aci_trail=trail, timings=r["timings"], live=r["live"],
                frozen_stress=r["frozen_stress_coverage_90"], band_truth_coverage=r["band_truth_coverage"],
                fair_truth_coverage=r["fair_value_truth_coverage"], crps_bps=r["crps_bps"],
                n_oos=r["n_oos_prints"], conformal=r["conformal_final"], config=r["config"],
                determinism_hash=r["determinism_hash"], event_var_bps=math.sqrt(EVENT_VAR) * 1e4)


@app.get("/api/replay")
def replay_all():
    return S().events


@app.websocket("/ws/replay")
async def ws_replay(ws: WebSocket):
    await ws.accept()
    events = S().events
    speed = 4.0
    paused = True
    k = 0
    try:
        while True:
            try:
                msg = await asyncio.wait_for(ws.receive_json(), timeout=0.001 if not paused else 0.5)
                if "speed" in msg:
                    speed = float(np.clip(msg["speed"], 0.25, 50))
                if "paused" in msg:
                    paused = bool(msg["paused"])
                if msg.get("restart"):
                    k = 0
                    await ws.send_json(dict(type="restart"))
            except asyncio.TimeoutError:
                pass
            if paused:
                continue
            if k >= len(events):
                await ws.send_json(dict(type="done"))
                paused = True
                continue
            await ws.send_json(dict(type="trade", **events[k]))
            k += 1
            await asyncio.sleep(1.0 / speed)
    except WebSocketDisconnect:
        return


@app.get("/api/health")
def health():
    return JSONResponse(dict(ok="st" in STATE))


app.mount("/static", StaticFiles(directory=STATIC), name="static")


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")
