"""ShadowMark inference engine.

Pipeline for a valuation cutoff day C (only information with day <= C is used):

 1. Trades -> yields (exact inversion) -> I-spreads over that day's fitted NSS G-sec curve.
 2. Roll every print forward to C:
      s_adj = s_obs + [f(x_C) - f(x_t)]          (tenor roll-down, rating actions)
                    + [G(C) - G(t)]              (Kalman-smoothed group + sector factors)
    and give it a variance that grows with staleness:
      var = sigma_noise^2 + q*age + factor-diff var + rating-event var
 3. Collapse to bond-level precision-weighted means, fit the monotone structural curve,
    fit the issuer/bond hierarchy by type-II ML, and compute exact posteriors.
 4. Robustify with leave-one-out standardised residuals (Huber weights, hard reject > 6 sigma)
    so a single fat-finger print cannot hijack a mark.
 5. Iterate 2-4 a fixed number of times (deterministic; no random restarts).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..core.bond import kernel
from ..core.curve import NSSCurve, fit_nss
from ..market.simulator import GSEC_TENORS, RATINGS, SECTORS, SENIORITY, MarketData
from .hierarchy import HierParams, Posterior, fit_hyper, neg_marginal_loglik, posterior
from .kalman import daily_weighted_means, fit_local_level
from .structural import StructuralCurve, design, fit_structural

RATING_GROUP = np.array([0, 0, 1, 1, 2, 2, 2])
GROUP_NAMES = ("AAA/AA+", "AA/AA-", "A+ & below")
EVENT_VAR = 0.0050**2  # prints before a rating action
HUBER_C = 2.5
REJECT_Z = 6.0
LIQUID_LOOKBACK = 60


class CurveBook:
    """Fits (and caches) one NSS curve per day from G-sec quotes."""

    def __init__(self, md: MarketData):
        self.md = md
        self._cache: dict[int, tuple[NSSCurve, float]] = {}

    def curve(self, day: int) -> NSSCurve:
        if day not in self._cache:
            self._cache[day] = fit_nss(GSEC_TENORS, self.md.gsec_quotes[day])
        return self._cache[day][0]

    def rmse_bps(self, day: int) -> float:
        self.curve(day)
        return self._cache[day][1]


class TradeBook:
    """Every trade converted once to yield and I-spread (shared by all fits)."""

    def __init__(self, md: MarketData, curves: CurveBook):
        tr = md.trades
        n = len(tr["day"])
        self.day = tr["day"].astype(int)
        self.bond = tr["bond"].astype(int)
        self.clean = tr["clean"]
        self.size = tr["size"]
        self.ytm = np.empty(n)
        self.tenor = np.empty(n)
        self.spread = np.empty(n)
        for j in range(n):
            b = md.bonds[self.bond[j]]
            d = md.dates[self.day[j]]
            k = kernel(b, d)
            self.ytm[j] = k.yield_from_clean(self.clean[j], guess=b.coupon)
            self.tenor[j] = b.tenor(d)
            self.spread[j] = self.ytm[j] - curves.curve(self.day[j])(self.tenor[j])


@dataclass
class BondStatic:
    issuer_idx: np.ndarray
    sector: np.ndarray
    seniority: np.ndarray
    issuer_ids: list[str]

    @classmethod
    def build(cls, md: MarketData) -> "BondStatic":
        ids = list(md.issuers.keys())
        pos = {k: i for i, k in enumerate(ids)}
        return cls(
            np.array([pos[b.issuer_id] for b in md.bonds]),
            np.array([SECTORS.index(m["sector"]) for m in md.bond_meta]),
            np.array([SENIORITY.index(m["seniority"]) for m in md.bond_meta]),
            ids,
        )


def grade_matrix(md: MarketData, static: BondStatic) -> np.ndarray:
    """[day, bond] rating grade as publicly known on each day."""
    T, nB = len(md.dates), len(md.bonds)
    G = np.zeros((T, nB), dtype=int)
    for bi, b in enumerate(md.bonds):
        hist = md.issuers[b.issuer_id].rating_history
        for d0, r in hist:
            G[d0:, bi] = RATINGS.index(r)
    return G


@dataclass
class Fit:
    cutoff: int
    alive: np.ndarray
    tenor: np.ndarray
    grade: np.ndarray
    structural: StructuralCurve
    hp: HierParams
    post: Posterior
    f_C: np.ndarray
    mark_spread: np.ndarray
    mark_sd: np.ndarray  # model sd of fair spread
    noise_var: np.ndarray  # per-bond trade-noise variance
    q_idio: float
    q_factor: float
    curve: NSSCurve
    P: np.ndarray
    rbar: np.ndarray
    recent_trades: np.ndarray
    last_trade_day: np.ndarray
    obs_idx: np.ndarray  # TradeBook indices used
    obs_w: np.ndarray  # final precision weights
    obs_robust: np.ndarray  # final robust multipliers
    obs_adj: np.ndarray
    obs_z: np.ndarray
    group_level: np.ndarray  # [3, T] smoothed factor levels
    sector_level: np.ndarray  # [8, T]
    diagnostics: dict = field(default_factory=dict)

    def bucket(self, b: np.ndarray | int) -> np.ndarray:
        """Mondrian bucket: rating group x {recently traded, stale}."""
        b = np.asarray(b)
        return RATING_GROUP[self.grade[b]] * 2 + (self.recent_trades[b] > 0).astype(int)


class ShadowMark:
    def __init__(self, md: MarketData, n_iter: int = 5):
        self.md = md
        self.curves = CurveBook(md)
        self.trades = TradeBook(md, self.curves)
        self.static = BondStatic.build(md)
        self.G = grade_matrix(md, self.static)
        self.day_ord = np.array([d.toordinal() for d in md.dates])
        self.mat_ord = np.array([b.maturity.toordinal() for b in md.bonds])
        self.n_iter = n_iter

    # ------------------------------------------------------------------ helpers
    def tenor_on(self, day: int, b=None) -> np.ndarray:
        m = self.mat_ord if b is None else self.mat_ord[b]
        return (m - self.day_ord[day]) / 365.0

    def _noise_var(self, C: int, recent: np.ndarray) -> tuple[np.ndarray, dict]:
        """Trade-noise variance per liquidity class, from same-bond prints <= 3 days apart."""
        tb = self.trades
        sel = np.nonzero(tb.day <= C)[0]
        order = sel[np.lexsort((tb.day[sel], tb.bond[sel]))]
        b, d, s = tb.bond[order], tb.day[order], tb.spread[order]
        same = (b[1:] == b[:-1]) & (d[1:] - d[:-1] <= 3)
        diffs = (s[1:] - s[:-1])[same]
        liquid_pair = recent[b[1:][same]] >= 3
        out = {}
        glob = 1.4826 * np.median(np.abs(diffs)) / np.sqrt(2) if diffs.size > 10 else 0.0008
        for name, m in (("liquid", liquid_pair), ("illiquid", ~liquid_pair)):
            dd = diffs[m]
            out[name] = 1.4826 * np.median(np.abs(dd)) / np.sqrt(2) if dd.size >= 15 else glob
        floor = 0.0001
        sd = np.where(recent >= 3, max(out["liquid"], floor), max(out["illiquid"], floor))
        return sd**2, {k: v * 1e4 for k, v in out.items()}

    @staticmethod
    def _estimate_q(ob, od, s_adj, robust) -> float:
        """Regress squared differences of consecutive same-bond rolled prints on their lag.

        Collapsing to bond means hides staleness from the marginal likelihood, so q is
        identified from within-bond scatter instead (a variogram slope). Robust: rejected
        prints are excluded and the top 2% of squared differences are trimmed.
        """
        keep = robust > 0
        o = np.nonzero(keep)[0]
        o = o[np.lexsort((od[o], ob[o]))]
        same = ob[o][1:] == ob[o][:-1]
        lag = (od[o][1:] - od[o][:-1])[same].astype(float)
        d2 = ((s_adj[o][1:] - s_adj[o][:-1]) ** 2)[same]
        if d2.size < 20:
            return 0.0
        cut = np.quantile(d2, 0.98)
        m = d2 <= cut
        X = np.column_stack([np.ones(m.sum()), lag[m]])
        coef, *_ = np.linalg.lstsq(X, d2[m], rcond=None)  # intercept absorbs 2*noise var
        q = float(coef[1])
        return float(np.clip(q, 0.0, 25e-8))

    # ------------------------------------------------------------------ fit
    def fit(self, C: int) -> Fit:
        md, tb, st = self.md, self.trades, self.static
        nB = len(md.bonds)
        T = len(md.dates)
        tenor_C = self.tenor_on(C)
        alive = tenor_C > 0.05
        grade_C = self.G[C]

        sel = np.nonzero((tb.day <= C) & alive[tb.bond])[0]
        ob = tb.bond[sel]
        od = tb.day[sel]
        s_obs = tb.spread[sel]
        age = (C - od).astype(float)
        grade_t = self.G[od, ob]
        event = grade_t != grade_C[ob]

        recent = np.bincount(ob[od > C - LIQUID_LOOKBACK], minlength=nB)
        last_day = np.full(nB, -1)
        np.maximum.at(last_day, ob, od)
        noise_var, noise_diag = self._noise_var(C, np.bincount(ob[od > C - 120], minlength=nB))

        # structural features at C and at each print's own date
        Xc = design(grade_C, st.sector, st.seniority, tenor_C)
        Xt = design(grade_t, st.sector[ob], st.seniority[ob], tb.tenor[sel])
        grp_o = RATING_GROUP[grade_C[ob]]
        sec_o = st.sector[ob]

        robust = np.ones(sel.size)
        gl = np.zeros((3, T))
        gp = np.zeros((3, T))
        sl = np.zeros((len(SECTORS), T))
        sp = np.zeros((len(SECTORS), T))
        q_f = 0.0
        coef = np.zeros(Xc.shape[1])
        hp = HierParams(0.002**2, 0.0008**2)
        q_idio = 0.05e-8
        z = np.zeros(sel.size)

        for it in range(self.n_iter):
            f_C = Xc @ coef
            f_t = Xt @ coef
            fac_adj = (gl[grp_o, C] - gl[grp_o, od]) + (sl[sec_o, C] - sl[sec_o, od])
            fac_var = np.minimum(q_f * age, gp[grp_o, od] + gp[grp_o, C] + sp[sec_o, od] + sp[sec_o, C])
            s_adj = s_obs + (f_C[ob] - f_t) + fac_adj
            base_var = noise_var[ob] + fac_var + EVENT_VAR * event

            def collapse(q):
                v = base_var + q * age
                w = robust / v
                P = np.bincount(ob, weights=w, minlength=nB)
                Sy = np.bincount(ob, weights=w * s_adj, minlength=nB)
                ybar = np.where(P > 0, Sy / np.where(P > 0, P, 1.0), np.nan)
                return v, w, P, ybar

            # structural curve on bond-level means
            v, w, P, ybar = collapse(q_idio)
            has = (P > 0) & alive
            wb = 1.0 / (1.0 / P[has] + hp.tau_u2 + hp.tau_v2)
            sc = fit_structural(Xc[has], ybar[has], wb)
            coef = sc.coef
            f_C = Xc @ coef
            f_t = Xt @ coef
            s_adj = s_obs + (f_C[ob] - f_t) + fac_adj

            # staleness q from within-bond dispersion: E[(ds_adj)^2] = 2 sigma_n^2 + q * lag
            if it >= 1:
                q_idio = self._estimate_q(ob, od, s_adj, robust)
            v, w, P, ybar = collapse(q_idio)
            P = np.where(alive, P, 0.0)
            rbar = np.where(P > 0, ybar - f_C, 0.0)
            hp = fit_hyper(st.issuer_idx, rbar, P)
            post = posterior(st.issuer_idx, rbar, P, hp)

            # leave-one-out standardised residuals -> robust weights
            w0 = 1.0 / v
            Pb = P[ob]
            P_loo = Pb - robust * w0
            ybar_b = np.where(Pb > 0, (rbar[ob] + f_C[ob]), 0.0)
            with np.errstate(invalid="ignore", divide="ignore"):
                y_loo = np.where(P_loo > 1e-12, (Pb * ybar_b - robust * w0 * s_adj) / np.where(P_loo > 1e-12, P_loo, 1.0), 0.0)
            V0 = post.prior_var[ob]
            u0 = post.prior_mean[ob]
            prec_loo = 1.0 / V0 + np.maximum(P_loo, 0.0)
            th_loo = (u0 / V0 + np.maximum(P_loo, 0.0) * (y_loo - f_C[ob])) / prec_loo
            pred_loo = f_C[ob] + th_loo
            z = (s_adj - pred_loo) / np.sqrt(v + 1.0 / prec_loo)
            az = np.abs(z)
            robust = np.where(az <= HUBER_C, 1.0, np.where(az <= REJECT_Z, HUBER_C / np.maximum(az, 1e-12), 0.0))

            # factor extraction from residuals vs. each bond's static level
            e = s_obs - (f_t + post.mean[ob])
            fw = robust / (noise_var[ob] + post.var[ob] + hp.tau_v2)
            q_list = []
            for g in range(3):
                m = grp_o == g
                y, r = daily_weighted_means(od[m], e[m], fw[m], T)
                y[C + 1:] = np.nan
                gl[g], gp[g], qg = fit_local_level(y, r)
                q_list.append(qg)
            e2 = e - gl[grp_o, od]
            for s in range(len(SECTORS)):
                m = sec_o == s
                y, r = daily_weighted_means(od[m], e2[m], fw[m], T)
                y[C + 1:] = np.nan
                if np.isfinite(y).sum() < 5:
                    sl[s] = 0.0
                    sp[s] = 0.0
                    continue
                sl[s], sp[s], qs = fit_local_level(y, r)
                q_list.append(qs)
            q_f = float(np.mean(q_list))

        # final pass with converged pieces
        f_C = Xc @ coef
        f_t = Xt @ coef
        fac_adj = (gl[grp_o, C] - gl[grp_o, od]) + (sl[sec_o, C] - sl[sec_o, od])
        fac_var = np.minimum(q_f * age, gp[grp_o, od] + gp[grp_o, C] + sp[sec_o, od] + sp[sec_o, C])
        s_adj = s_obs + (f_C[ob] - f_t) + fac_adj
        v = noise_var[ob] + fac_var + EVENT_VAR * event + q_idio * age
        w = robust / v
        P = np.where(alive, np.bincount(ob, weights=w, minlength=nB), 0.0)
        Sy = np.bincount(ob, weights=w * s_adj, minlength=nB)
        rbar = np.where(P > 0, Sy / np.where(P > 0, P, 1.0) - f_C, 0.0)
        post = posterior(st.issuer_idx, rbar, P, hp)
        struct_var = sc.variance(grade_C, st.sector, st.seniority, tenor_C)
        grp_b = RATING_GROUP[grade_C]
        factor_now_var = gp[grp_b, C] + sp[st.sector, C]  # shared, non-diversifiable
        mark_sd = np.sqrt(post.var + struct_var * (1 - post.k_own) ** 2 + factor_now_var)
        mark = f_C + post.mean

        diag = dict(
            tau_u_bps=np.sqrt(hp.tau_u2) * 1e4, tau_v_bps=np.sqrt(hp.tau_v2) * 1e4,
            q_idio_bps2_per_day=q_idio * 1e8, q_factor_bps2_per_day=q_f * 1e8,
            noise_bps=noise_diag, n_obs=int(sel.size), n_rejected=int((robust == 0).sum()),
            n_downweighted=int(((robust > 0) & (robust < 1)).sum()),
            rating_curve_bps=sc.rating_effects_bps(), curve_rmse_bps=self.curves.rmse_bps(C),
        )
        return Fit(
            cutoff=C, alive=alive, tenor=tenor_C, grade=grade_C, structural=sc, hp=hp, post=post,
            f_C=f_C, mark_spread=mark, mark_sd=mark_sd, noise_var=noise_var, q_idio=q_idio,
            q_factor=q_f, curve=self.curves.curve(C), P=P, rbar=rbar, recent_trades=recent,
            last_trade_day=last_day, obs_idx=sel, obs_w=w, obs_robust=robust, obs_adj=s_adj,
            obs_z=z, group_level=gl, sector_level=sl, diagnostics=diag,
        )

    # ------------------------------------------------------------------ prediction
    def predict_trade(self, fit: Fit, b: np.ndarray, day: np.ndarray):
        """Out-of-sample prediction of a print on bond b at day > cutoff, using only fit info
        plus public facts known at that day (tenor roll-down, rating actions)."""
        st = self.static
        b = np.asarray(b)
        day = np.asarray(day)
        ten_t = (self.mat_ord[b] - self.day_ord[day]) / 365.0
        Xt = design(self.G[day, b], st.sector[b], st.seniority[b], ten_t)
        Xc = design(fit.grade[b], st.sector[b], st.seniority[b], fit.tenor[b])
        roll = (Xt - Xc) @ fit.structural.coef
        h = (day - fit.cutoff).astype(float)
        event = self.G[day, b] != fit.grade[b]
        pred = fit.mark_spread[b] + roll
        var = fit.mark_sd[b] ** 2 + fit.noise_var[b] + (fit.q_idio + fit.q_factor) * h + EVENT_VAR * event
        return pred, var

    # ------------------------------------------------------------------ pricing
    def price(self, fit: Fit, b: int, spread: float, curve: NSSCurve | None = None) -> float:
        bond = self.md.bonds[b]
        d = self.md.dates[fit.cutoff]
        c = curve or fit.curve
        return kernel(bond, d).clean(c(fit.tenor[b]) + spread)

    def evidence(self, fit: Fit, b: int, top: int = 6) -> list[dict]:
        """Decompose the posterior-mean residual into contributions (weights sum to 1)."""
        st, tb, md = self.static, self.trades, self.md
        post = fit.post
        items = []
        k_own = float(post.k_own[b])
        if k_own > 0:
            m = tb.bond[fit.obs_idx] == b
            idx = fit.obs_idx[m]
            ww = fit.obs_w[m]
            tot = ww.sum()
            for j, wj in sorted(zip(idx, ww), key=lambda x: -x[1])[:3]:
                items.append(dict(kind="own", weight=k_own * wj / tot, bond=int(b), label="Own trade",
                                  date=str(md.dates[tb.day[j]]), age=int(fit.cutoff - tb.day[j]),
                                  spread_bps=float(tb.spread[j] * 1e4)))
            rest = k_own - sum(x["weight"] for x in items)
            if rest > 1e-6:
                items.append(dict(kind="own", weight=rest, bond=int(b), label="Older own trades"))
        i = st.issuer_idx[b]
        sibs = np.nonzero((st.issuer_idx == i) & (np.arange(len(md.bonds)) != b) & (fit.P > 0))[0]
        inv_d = post.issuer_A["inv_d"]
        sw = post.sib_weight[b] * inv_d[sibs]
        for s, wgt in sorted(zip(sibs, sw), key=lambda x: -x[1]):
            items.append(dict(kind="sibling", weight=float(wgt), bond=int(s), label=md.bonds[s].bond_id,
                              age=int(fit.cutoff - fit.last_trade_day[s]) if fit.last_trade_day[s] >= 0 else None))
        curve_w = 1.0 - sum(x["weight"] for x in items)
        items.append(dict(kind="curve", weight=max(curve_w, 0.0), bond=None,
                          label=f"{RATINGS[fit.grade[b]]} · {SECTORS[st.sector[b]]} peer curve"))
        items.sort(key=lambda x: -x["weight"])
        head = items[:top]
        tail = sum(x["weight"] for x in items[top:])
        if tail > 1e-9:
            head.append(dict(kind="other", weight=tail, bond=None, label="Other evidence"))
        return head
