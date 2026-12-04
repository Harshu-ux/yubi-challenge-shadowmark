"""End-to-end: coverage holds out of sample, replay is causal, API contract."""
import numpy as np
import pytest
from fastapi.testclient import TestClient

from shadowmark.engine.live import replay_events


def test_out_of_sample_coverage_near_nominal(state):
    cc = {round(c["level"], 2): c for c in state.report["coverage_curve"]}
    c90 = cc[0.9]
    assert c90["ci_lo"] <= 0.9 <= c90["ci_hi"] + 0.02
    assert 0.82 <= c90["empirical"] <= 0.97


def test_conformal_beats_naive_gaussian_calibration(state):
    r = state.report
    err_conf = np.mean([abs(c["empirical"] - c["level"]) for c in r["coverage_curve"]])
    err_naive = np.mean([abs(c["empirical"] - c["level"]) for c in r["naive_gaussian_curve"]])
    assert err_conf <= err_naive + 0.01


def test_replay_scores_each_print_before_absorbing_it(state):
    """Changing a print's own price must not change the prediction it was scored against."""
    sm, fit = state.sm, state.fit_1
    end = state.md.valuation_day
    ev = replay_events(sm, fit, state.conf_0, end)
    k = 10
    tb = sm.trades
    idx = np.nonzero((tb.day > fit.cutoff) & (tb.day <= end) & fit.alive[tb.bond])[0]
    idx = idx[np.argsort(tb.day[idx], kind="stable")]
    j = idx[k]
    old = tb.spread[j]
    try:
        tb.spread[j] = old + 0.02
        ev2 = replay_events(sm, fit, state.conf_0, end)
    finally:
        tb.spread[j] = old
    assert ev2[k]["pred_bps"] == ev[k]["pred_bps"]
    assert ev2[k]["spread_bps"] != ev[k]["spread_bps"]


def test_aci_live_coverage(state):
    assert abs(state.report["live"]["aci_coverage"] - 0.9) < 0.06


@pytest.fixture(scope="module")
def client(state):
    from shadowmark.api import server
    from shadowmark.api.checks import invariant_checks

    server.STATE["st"] = state
    server.STATE["checks"] = invariant_checks(state)
    server.STATE["bonds"] = server._bond_rows(state)
    with TestClient(server.app) as c:
        yield c


def test_api_contract(client, state):
    assert client.get("/api/health").json()["ok"]
    ov = client.get("/api/overview").json()
    assert ov["config"]["n_live"] == int(state.fit_T.alive.sum())
    bonds = client.get("/api/bonds").json()
    assert all(r["price_lo"] <= r["price"] <= r["price_hi"] for r in bonds)
    b = bonds[0]["i"]
    d = client.get(f"/api/bond/{b}").json()
    assert abs(sum(e["weight"] for e in d["evidence"]) - 1) < 1e-9
    assert client.get("/api/voi").status_code == 200
    proof = client.get("/api/proof").json()
    assert all(c["ok"] for c in proof["checks"]), proof["checks"]
    assert client.get("/").status_code == 200


def test_api_rejects_bad_input(client):
    assert client.get("/api/bond/999999").status_code == 404
    assert client.post("/api/shock", json={"kind": "downgrade", "size": 2}).status_code == 422
    assert client.post("/api/shock", json={"kind": "rates", "size": 9999}).status_code == 422
    assert client.post("/api/shock", json={"kind": "downgrade", "target": 0, "size": 9}).status_code == 422
    assert client.post("/api/shock", json={"kind": "nope", "size": 1}).status_code == 422


def test_api_shock_rates(client):
    r = client.post("/api/shock", json={"kind": "rates", "size": 25}).json()
    assert r["n_changed"] > 0 and r["pnl_inr"] < 0


def test_websocket_replay_streams(client):
    with client.websocket_connect("/ws/replay") as ws:
        ws.send_json({"paused": False, "speed": 50})
        msg = ws.receive_json()
        assert msg["type"] == "trade" and "covered" in msg
