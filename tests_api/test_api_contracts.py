"""FastAPI contract, edge-case guard, and strict JSON serialization tests."""

from __future__ import annotations

import json
import math

import pytest
from fastapi.testclient import TestClient

from api.main import app


@pytest.fixture(scope="module")
def client() -> TestClient:
    with TestClient(app) as tc:
        yield tc


def _assert_strict_json(resp) -> dict | list:
    raw = resp.text
    assert "NaN" not in raw
    assert "Infinity" not in raw
    return json.loads(raw)


def test_health_and_meta(client: TestClient) -> None:
    r_h = client.get("/api/health")
    assert r_h.status_code == 200
    h = _assert_strict_json(r_h)
    assert h["status"] == "ok"
    assert h["parquetCount"] == 13
    assert h["clutchPossessionsCount"] > 50000

    r_m = client.get("/api/meta/teams-seasons")
    assert r_m.status_code == 200
    m = _assert_strict_json(r_m)
    assert "2026-27" in m["seasons"]
    assert len(m["philosophyPresets"]) == 4
    for _, w in m["philosophyPresets"].items():
        assert len(w) == 9
        assert "same_pos_weight" in w
        assert "rim_guardrail_penalty" in w
        assert "spacing_guardrail_penalty" in w


def test_slate_and_clock_validation(client: TestClient) -> None:
    r_s = client.get("/api/games/slate")
    assert r_s.status_code == 200
    slate = _assert_strict_json(r_s)
    assert len(slate["items"]) > 0
    assert slate["liveFeedStatus"] in {"LIVE_OK", "FALLBACK_2026_27"}

    # OT clock cannot exceed 300s
    r_bad = client.get("/api/games/0022600414/state?period=5&clock_sec=350")
    assert r_bad.status_code == 422


def test_offline_v3_fallback_and_coach_bundle(client: TestClient) -> None:
    r_g = client.get("/api/lab/wp-replay/games")
    assert r_g.status_code == 200
    games = _assert_strict_json(r_g)["games"]
    assert len(games) > 0
    gid = games[0]["gameId"]

    # Sideline bundle inside Q4 0:24 clutch window
    r_b = client.post(
        "/api/coach/sideline-bundle",
        json={
            "gameId": gid,
            "coachSide": "Home",
            "period": 4,
            "clockSec": 24.0,
            "includeEndgameSummary": True,
            "includeBoundaryAnalysis": False,
        },
    )
    assert r_b.status_code == 200
    b = _assert_strict_json(r_b)
    assert b["gameState"]["period"] <= 4
    assert b["gameState"]["isClutchWindow"] is True
    assert b["substitutionStatus"] in {"READY", "WAITING_5V5_LOCK", "PRE_TIPOFF", "UNMATCHED_ROSTER"}
    if b["substitutionStatus"] == "READY":
        assert len(b["substitution"]["ownOnCourt"]) == 5
        assert len(b["substitution"]["oppOnCourt"]) == 5
        for p in b["substitution"]["ownOnCourt"]:
            assert p["hydrationTier"] in {"PEAK", "NORMAL", "FATIGUED", "REDLINE"}
            assert "heightFormatted" in p


def test_unmatched_roster_guard_and_clutch_endpoints(client: TestClient) -> None:
    # Passing completely unknown player IDs must NOT crash with KeyError: 'estNetSwing100'
    r_sub = client.post(
        "/api/substitutions/recommend",
        json={
            "seasonYear": "2026-27",
            "ownTeam": "OKC",
            "oppTeam": "BOS",
            "ownOnIds": [9999901, 9999902, 9999903, 9999904, 9999905],
            "oppOnIds": [9999911, 9999912, 9999913, 9999914, 9999915],
            "gamePeriod": 2,
            "clockSec": 360.0,
        },
    )
    assert r_sub.status_code == 200
    sub_data = _assert_strict_json(r_sub)
    assert sub_data["warning"] == "INSUFFICIENT_MATCHED_ROSTER"
    assert len(sub_data["ownOnCourt"]) == 5
    assert sub_data["topSubInRecommendations"] == []

    # Raw 1.2s trailing foul (no 2.0s floor clamp)
    r_tf = client.post(
        "/api/clutch/trailing-foul",
        json={"secondsRemaining": 1.2, "margin": -3, "oppInBonus": True, "timeoutsLeft": 1, "includeBoundaryAnalysis": True},
    )
    assert r_tf.status_code == 200
    tf = _assert_strict_json(r_tf)
    assert math.isclose(tf["secondsRemaining"], 1.2, rel_tol=1e-4)
    assert "clockCurve" in tf["boundaryAnalysis"]

    r_u3 = client.post("/api/clutch/foul-up-3", json={"secondsRemaining": 8.0, "oppFtPct": 0.80, "opp3pPct": 0.36})
    assert r_u3.status_code == 200
    assert _assert_strict_json(r_u3)["recommendation"] in {"FOUL_UP_3", "DEFEND_STRAIGHT_UP"}

    r_st = client.post("/api/clutch/strategies", json={"startClock": 90.0, "marginOff": -4, "defInBonus": 1})
    assert r_st.status_code == 200
    assert "strategy_recommendations" in _assert_strict_json(r_st)


def test_scouting_and_gm_endpoints(client: TestClient) -> None:
    assert client.get("/api/scouting/ZZZ/vulnerability").status_code == 404

    r_v = client.get("/api/scouting/BOS/vulnerability?include_league=true")
    assert r_v.status_code == 200
    v = _assert_strict_json(r_v)
    assert len(v["leagueComparison"]) == 30

    r_rot = client.get("/api/scouting/BOS/rotations")
    assert r_rot.status_code == 200
    assert len(_assert_strict_json(r_rot)["timeline"]) == 48

    r_al = client.get("/api/scouting/BOS/star-rest-alert?period=5&clock_sec=180")
    assert r_al.status_code == 200
    assert _assert_strict_json(r_al)["status"] == "OT_NO_SCHEDULED_REST"

    r_gm = client.get("/api/gm/roster-audit?team_tricode=OKC&season_year=2025-26&top_n_rotation=8")
    assert r_gm.status_code == 200
    gm_data = _assert_strict_json(r_gm)
    assert gm_data["totalCombos"] == 56

    out_pid = gm_data["rosterAuditDf"][-1]["playerId"]
    pool = _assert_strict_json(client.get("/api/gm/player-pool?season_year=2025-26&team_tricode=BOS"))
    in_pid = pool[0]["playerId"]

    r_sw = client.post(
        "/api/gm/simulate-swap",
        json={
            "ownTeam": "OKC",
            "outPlayerId": out_pid,
            "inPlayerId": in_pid,
            "seasonYear": "2025-26",
            "rivalTeams": ["BOS", "DEN"],
            "topNRotation": 8,
        },
    )
    assert r_sw.status_code == 200
    sw = _assert_strict_json(r_sw)
    assert "beforeSummary" in sw and "afterSummary" in sw

    r_sp = client.get("/api/gm/specialists?season_year=2025-26&category=ALL&top_n=10")
    assert r_sp.status_code == 200
    assert len(_assert_strict_json(r_sp)["items"]) == 10


def test_lab_endpoints_and_h2h_filtering(client: TestClient) -> None:
    players = _assert_strict_json(client.get("/api/lab/fatigue/players"))
    assert len(players) > 10
    pid = players[0]["playerId"]
    assert client.get(f"/api/lab/fatigue/{pid}").status_code == 200

    h2h_sum = _assert_strict_json(client.get("/api/lab/h2h/summary"))
    def_name = h2h_sum["defenderNames"][0]
    r_hp = client.get(f"/api/lab/h2h/pairs?mode=defender&player_name={def_name}&min_poss=20&limit=10")
    assert r_hp.status_code == 200
    assert len(_assert_strict_json(r_hp)["items"]) <= 10

    assert client.get("/api/lab/mismatches?season_year=2026-27&own_team=OKC&opp_team=BOS").status_code == 200
    assert client.get("/api/lab/hydration-star-proof").status_code == 200
    assert client.get("/api/lab/comeback-landscape").status_code == 200

    games = _assert_strict_json(client.get("/api/lab/wp-replay/games"))["games"]
    gid = games[0]["gameId"]
    r_wp = client.get(f"/api/lab/wp-replay/{gid}")
    assert r_wp.status_code == 200
    assert len(_assert_strict_json(r_wp)["trajectory"]) > 0


def test_spa_static_mount_and_api_404_isolation(client: TestClient) -> None:
    r_root = client.get("/")
    assert r_root.status_code == 200
    assert "Gonzaga NBA Sideline" in r_root.text

    r_missing_api = client.get("/api/nonexistent-endpoint")
    assert r_missing_api.status_code == 404
