"""Synthetic Indian-style corporate bond market with a known ground truth.

Why synthetic: on real data the fair value of an untraded bond is unobservable, so
you can't measure whether a confidence interval is calibrated. Here every bond has a
latent true spread on every day; trades are sparse, noisy, heavy-tailed in liquidity,
and contaminated with fat-finger prints and a rating downgrade (regime shift).

All randomness flows from one ``numpy.random.Generator`` seeded by ``SimConfig.seed``.
Numbers are illustrative, not calibrated to any real market.

Latent spread model (decimal):
  s_b(t) = rating_base[g_i(t)] + sector[s_i] + slope[g]*log(T_b(t)/3) + seniority_b
           + issuer_i + bond_b + beta[g] * M(t) + S_sector(t) + I_i(t) + jump_i(t)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, timedelta

import numpy as np

from ..core.bond import Bond, kernel
from ..core.curve import NSSCurve
from ..core.daycount import add_months, year_fraction

RATINGS = ("AAA", "AA+", "AA", "AA-", "A+", "A", "BBB")
RATING_BASE_BPS = np.array([70, 105, 135, 170, 230, 290, 420], dtype=float)
SECTORS = ("PSU", "NBFC", "Housing Finance", "Infrastructure", "Manufacturing", "Power", "Telecom", "Real Estate")
SECTOR_BPS = np.array([-15, 25, 30, 15, 0, 5, 20, 60], dtype=float)
SENIORITY = ("Secured", "Unsecured", "Subordinated")
SENIORITY_BPS = np.array([-10, 0, 60], dtype=float)
GSEC_TENORS = np.array([0.25, 0.5, 1, 2, 3, 5, 7, 10, 14, 20, 30], dtype=float)
ISSUER_WORDS = (
    "Aditya", "Bharat", "Coromandel", "Deccan", "Eastern", "Ganga", "Himalaya", "Indus", "Jyoti",
    "Kaveri", "Lakshmi", "Malabar", "Narmada", "Orient", "Pragati", "Rajput", "Sahyadri", "Tapti",
    "Udaya", "Vindhya", "Yamuna", "Zenith", "Konark", "Satpura", "Nilgiri", "Godavari", "Ajanta",
    "Mahanadi", "Chola", "Vijaya",
)
SECTOR_SUFFIX = {
    "PSU": "Corporation", "NBFC": "Finance", "Housing Finance": "Home Finance",
    "Infrastructure": "Infra", "Manufacturing": "Industries", "Power": "Power",
    "Telecom": "Telecom", "Real Estate": "Realty",
}


@dataclass(frozen=True)
class SimConfig:
    seed: int = 7
    n_issuers: int = 80
    n_days: int = 260
    start: date = date(2025, 12, 1)
    liquidity_median: float = 0.012  # trades/day for the median bond
    liquidity_sigma: float = 1.3
    fat_finger_prob: float = 0.004
    downgrade: bool = True


@dataclass
class Issuer:
    issuer_id: str
    name: str
    sector: str
    rating_history: list[tuple[int, str]]  # (from_day, rating)

    def rating_on(self, day: int) -> str:
        r = self.rating_history[0][1]
        for d, rr in self.rating_history:
            if d <= day:
                r = rr
        return r


@dataclass
class MarketData:
    config: SimConfig
    dates: list[date]
    issuers: dict[str, Issuer]
    bonds: list[Bond]
    bond_meta: list[dict]  # sector, seniority, issuer name
    gsec_quotes: np.ndarray  # [day, tenor] yields
    trades: dict[str, np.ndarray]  # columns: day, bond, clean, size, fat_finger (truth only)
    true_spread: np.ndarray  # [day, bond] decimal; NaN where matured / not issued
    true_curves: list[NSSCurve]
    rating_actions: list[dict] = field(default_factory=list)

    @property
    def valuation_day(self) -> int:
        return len(self.dates) - 1

    def true_clean(self, day: int, b: int) -> float:
        bond = self.bonds[b]
        d = self.dates[day]
        y = self.true_curves[day](bond.tenor(d)) + self.true_spread[day, b]
        return kernel(bond, d).clean(y)


def _business_days(start: date, n: int) -> list[date]:
    out, d = [], start
    while len(out) < n:
        if d.weekday() < 5:
            out.append(d)
        d += timedelta(days=1)
    return out


def simulate(cfg: SimConfig = SimConfig()) -> MarketData:
    rng = np.random.default_rng(cfg.seed)
    dates = _business_days(cfg.start, cfg.n_days)
    T = cfg.n_days
    val_date = dates[-1]

    # ---- G-sec curve dynamics (random walk on level and slope) ----
    b0 = 0.0690 + np.cumsum(rng.normal(0, 0.00015, T))
    b1 = -0.0060 + np.cumsum(rng.normal(0, 0.00010, T))
    curves = [NSSCurve(float(b0[t]), float(b1[t]), 0.0050, 0.0030, 1.6, 9.0) for t in range(T)]
    gsec = np.array([c(GSEC_TENORS) for c in curves]) + rng.normal(0, 0.00005, (T, GSEC_TENORS.size))

    # ---- Factors ----
    grades = np.arange(len(RATINGS))
    beta = 0.6 + 0.25 * grades
    M = np.cumsum(rng.normal(0, 0.00010, T))
    S = np.cumsum(rng.normal(0, 0.00010, (T, len(SECTORS))), axis=0)

    # ---- Issuers ----
    issuers: dict[str, Issuer] = {}
    issuer_list = []
    sector_p = np.array([0.12, 0.22, 0.10, 0.14, 0.14, 0.10, 0.06, 0.12])
    rating_p = np.array([0.20, 0.17, 0.18, 0.15, 0.13, 0.10, 0.07])
    used_names = set()
    for i in range(cfg.n_issuers):
        sec = int(rng.choice(len(SECTORS), p=sector_p))
        g = int(rng.choice(len(RATINGS), p=rating_p))
        if SECTORS[sec] == "PSU":
            g = min(g, 1)
        base = ISSUER_WORDS[i % len(ISSUER_WORDS)]
        name = f"{base} {SECTOR_SUFFIX[SECTORS[sec]]}"
        n = 2
        while name in used_names:
            name = f"{base} {SECTOR_SUFFIX[SECTORS[sec]]} {n}"
            n += 1
        used_names.add(name)
        iid = f"ISS{i:04d}"
        iss = Issuer(iid, name, SECTORS[sec], [(0, RATINGS[g])])
        issuers[iid] = iss
        issuer_list.append(
            dict(
                id=iid, sector=sec, grade=g,
                effect=rng.normal(0, 0.0015 * (1 + 0.2 * g)),
                walk=np.cumsum(rng.normal(0, 0.00005 * (1 + 0.3 * g), T)),
                jump=np.zeros(T),
            )
        )

    # ---- Rating action: one AA-bucket issuer downgraded 2 notches ~3/4 through ----
    rating_actions = []
    if cfg.downgrade:
        cands = [x for x in issuer_list if x["grade"] in (1, 2, 3) and SECTORS[x["sector"]] != "PSU"]
        if cands:
            victim = cands[int(rng.integers(len(cands)))]
            day = int(T * 0.75)
            old_g = victim["grade"]
            new_g = old_g + 2
            issuers[victim["id"]].rating_history.append((day, RATINGS[new_g]))
            victim["new_grade"] = (day, new_g)
            victim["jump"][day:] = 0.0040  # market prices more than the notch change
            rating_actions.append(dict(day=day, date=str(dates[day]), issuer_id=victim["id"],
                                       issuer=issuers[victim["id"]].name,
                                       old=RATINGS[old_g], new=RATINGS[new_g]))

    def grade_on(x, t):
        if "new_grade" in x and t >= x["new_grade"][0]:
            return x["new_grade"][1]
        return x["grade"]

    # ---- Bonds ----
    bonds: list[Bond] = []
    meta: list[dict] = []
    bond_params = []
    for x in issuer_list:
        nb = min(1 + int(rng.geometric(0.38)) - 1, 7) or 1
        for j in range(nb):
            for _attempt in range(50):
                orig_tenor = int(rng.choice([3, 5, 7, 10, 15], p=[0.25, 0.3, 0.2, 0.17, 0.08]))
                issue_offset_m = int(rng.integers(0, 12 * orig_tenor))
                maturity = add_months(date(val_date.year, val_date.month, 15), int(12 * orig_tenor - issue_offset_m + rng.integers(-6, 6)))
                issue = add_months(maturity, -12 * orig_tenor)
                if year_fraction(val_date, maturity) > 0.35 and issue < dates[0]:
                    break
            sec_name = SECTORS[x["sector"]]
            sen = int(rng.choice(3, p=[0.45, 0.45, 0.10])) if sec_name in ("NBFC", "Housing Finance") else int(rng.choice(2, p=[0.55, 0.45]))
            freq = int(rng.choice([1, 2], p=[0.7, 0.3]))
            g0 = x["grade"]
            coupon = round((0.0700 + RATING_BASE_BPS[g0] / 1e4 + rng.normal(0, 0.004)) / 0.0005) * 0.0005
            b = Bond(
                bond_id=f"{x['id'][3:]}-{j + 1}-{maturity.year}",
                issuer_id=x["id"], coupon=max(coupon, 0.05), freq=freq, issue=issue,
                maturity=maturity, daycount="ACT/ACT",
            )
            bonds.append(b)
            meta.append(dict(sector=sec_name, seniority=SENIORITY[sen], issuer=issuers[x["id"]].name))
            bond_params.append(dict(issuer=x, sen=sen, idio=rng.normal(0, 0.0008)))

    nB = len(bonds)
    true_spread = np.full((T, nB), np.nan)
    day_ord = np.array([d.toordinal() for d in dates])
    for bi, (b, p) in enumerate(zip(bonds, bond_params)):
        x = p["issuer"]
        ten = (b.maturity.toordinal() - day_ord) / 365.0
        g = np.full(T, x["grade"])
        if "new_grade" in x:
            g[x["new_grade"][0]:] = x["new_grade"][1]
        slope = (8 + 4 * g) / 1e4
        s = (
            RATING_BASE_BPS[g] / 1e4 + SECTOR_BPS[x["sector"]] / 1e4
            + slope * np.log(np.maximum(ten, 0.75) / 3.0) + SENIORITY_BPS[p["sen"]] / 1e4
            + x["effect"] + p["idio"] + beta[g] * M + S[:, x["sector"]]
            + x["walk"] + x["jump"]
        )
        s[ten <= 0.02] = np.nan
        true_spread[:, bi] = s

    # ---- Trades: Poisson arrivals with heavy-tailed liquidity ----
    lam = cfg.liquidity_median * np.exp(rng.normal(0, cfg.liquidity_sigma, nB))
    for bi, (b, p) in enumerate(zip(bonds, bond_params)):
        if p["issuer"]["grade"] <= 1:
            lam[bi] *= 2.5
        if meta[bi]["sector"] == "PSU":
            lam[bi] *= 1.5
    lam = np.minimum(lam, 2.0)
    rows = []
    for t in range(T):
        counts = rng.poisson(lam)
        for bi in np.nonzero(counts)[0]:
            if np.isnan(true_spread[t, bi]):
                continue
            b = bonds[bi]
            if year_fraction(dates[t], b.maturity) < 0.1:
                continue
            k = kernel(b, dates[t])
            for _ in range(int(counts[bi])):
                noise_bps = 2.0 + 8.0 / (1.0 + 25.0 * lam[bi])
                y = curves[t](b.tenor(dates[t])) + true_spread[t, bi] + rng.normal(0, noise_bps / 1e4)
                ff = rng.random() < cfg.fat_finger_prob
                if ff:
                    y += rng.choice([-1, 1]) * rng.uniform(0.008, 0.03)
                clean = round(float(k.clean(y)), 4)
                size = float(np.round(np.exp(rng.normal(np.log(5), 1.0)), 2))  # INR crore
                rows.append((t, bi, clean, size, ff))
    trades = {
        "day": np.array([r[0] for r in rows], dtype=np.int32),
        "bond": np.array([r[1] for r in rows], dtype=np.int32),
        "clean": np.array([r[2] for r in rows], dtype=float),
        "size": np.array([r[3] for r in rows], dtype=float),
        "fat_finger": np.array([r[4] for r in rows], dtype=bool),
    }
    return MarketData(cfg, dates, issuers, bonds, meta, gsec, trades, true_spread, curves, rating_actions)
