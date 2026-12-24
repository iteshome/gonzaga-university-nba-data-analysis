"""Unit and integration tests for end-game strategy, Gatorade stamina, and substitution pipelines."""

from __future__ import annotations

import json
import unittest

import joblib
import pandas as pd

from src.clutch_foul_engine import (
    evaluate_foul_up_3,
    evaluate_trailing_foul_strategy,
    load_clutch_ft_table,
    rank_foul_targets_and_inbounders,
)
from src.data_loader import parse_clock_seconds
from src.fatigue_gatorade import compute_gatorade_score
from src.gm_engine import audit_team_roster, find_gm_specialists, simulate_roster_swap
from src.lineup_guardrails import (
    detect_live_attack_alerts,
    evaluate_lineup_guardrails,
    evaluate_timeout_trigger,
)
from src.live_game_connector import _replay_live_pbp_state, _resolve_target_action_idx
from src.models import MODELS_DIR, PROCESSED_DIR, WP_FEATURES, EndGameRecommender, add_wp_features
from src.opponent_scouting import (
    check_upcoming_star_rest_window,
    get_opponent_rotation_windows,
    get_team_vulnerability_card,
    load_scouting_tables,
)
from src.substitution_engine import SubstitutionAdvisor, SubstitutionWeights


class TestDataAndPossessions(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.poss = pd.read_parquet(PROCESSED_DIR / "clutch_possessions.parquet")
        cls.wp_model = joblib.load(MODELS_DIR / "wp_spline_gam.joblib")
        cls.wp_lr = joblib.load(MODELS_DIR / "wp_logreg.joblib")
        cls.rec = EndGameRecommender(cls.poss, cls.wp_model, cls.wp_lr)

        cls.profiles = pd.read_parquet(PROCESSED_DIR / "player_profiles.parquet")
        cls.resilience = pd.read_parquet(PROCESSED_DIR / "player_stamina_resilience.parquet")
        cls.advisor = SubstitutionAdvisor(cls.profiles, cls.resilience)

    def test_clock_parsing(self) -> None:
        s = pd.Series(["PT04M55.00S", "PT00M02.30S", "PT12M00.00S"])
        parsed = parse_clock_seconds(s).tolist()
        self.assertAlmostEqual(parsed[0], 295.0, places=2)
        self.assertAlmostEqual(parsed[1], 2.3, places=2)
        self.assertAlmostEqual(parsed[2], 720.0, places=2)

    def test_clutch_dataset_invariants(self) -> None:
        q4 = self.poss[self.poss["period"] == 4]
        self.assertTrue((q4["startClock"] <= 300.0).all())
        self.assertTrue((self.poss["possSeconds"] >= 0.0).all())
        self.assertTrue((self.poss["possSeconds"] <= 48.0).all())
        self.assertTrue(self.poss["offWon"].isin([0, 1]).all())
        feat = add_wp_features(self.poss)
        self.assertEqual(int(feat[WP_FEATURES].isna().sum().sum()), 0)

    def test_wp_monotonicity_margin_and_clock(self) -> None:
        margins = [-6, -2, 0, 2, 6]
        wps = [self.rec.predict_state_wp(start_clock=90.0, margin_off=m) for m in margins]
        for i in range(len(wps) - 1):
            self.assertLess(wps[i], wps[i + 1])

        self.assertGreater(
            self.rec.predict_state_wp(start_clock=180.0, margin_off=-5),
            self.rec.predict_state_wp(start_clock=30.0, margin_off=-5),
        )
        self.assertGreater(
            self.rec.predict_state_wp(start_clock=30.0, margin_off=5),
            self.rec.predict_state_wp(start_clock=180.0, margin_off=5),
        )

    def test_similarity_deduplication_and_bounds(self) -> None:
        sims = self.rec.find_similar_situations(start_clock=45.0, margin_off=-3, top_k=60)
        self.assertGreaterEqual(len(sims), 30)
        self.assertEqual(sims["gameId"].nunique(), len(sims))
        self.assertTrue((sims["marginOffStart"].sub(-3).abs() <= 2).all())

    def test_strategy_evaluator_scenarios(self) -> None:
        lead = self.rec.evaluate_strategies(start_clock=32.0, margin_off=3, def_in_bonus=1, top_k=80)
        self.assertEqual(lead["role"], "Leading")
        self.assertIn("Slow", lead["top_recommendation"]["paceTier"])

        trail = self.rec.evaluate_strategies(start_clock=45.0, margin_off=-4, def_in_bonus=1, top_k=80)
        self.assertEqual(trail["role"], "Trailing")
        self.assertIn("Fast", trail["top_recommendation"]["paceTier"])

        tied = self.rec.evaluate_strategies(start_clock=34.0, margin_off=0, def_in_bonus=1, top_k=80)
        self.assertEqual(tied["role"], "Tied")
        self.assertFalse(tied["strategy_recommendations"].empty)

    def test_gatorade_score_drain_and_recovery(self) -> None:
        fresh = float(compute_gatorade_score(60.0, 300.0, 360.0))
        mid = float(compute_gatorade_score(360.0, 1200.0, 0.0))
        redline = float(compute_gatorade_score(660.0, 1980.0, 0.0))
        self.assertGreater(fresh, mid)
        self.assertGreater(mid, redline)
        self.assertLess(redline, 45.0)
        # Bench rest increases Gatorade score at same cumulative load
        no_rest = float(compute_gatorade_score(120.0, 1440.0, 0.0))
        after_rest = float(compute_gatorade_score(120.0, 1440.0, 480.0))
        self.assertGreater(after_rest, no_rest)

    def test_physical_mismatch_and_substitution_advisor(self) -> None:
        mm = self.advisor.find_physical_mismatch_targets(
            "2026-27", "OKC", "BOS", min_style_sim=0.50, min_height_adv=1.5, max_speed_loss=0.06
        )
        self.assertFalse(mm.empty)
        self.assertTrue((mm["speedDiffMph"] >= -0.06).all())
        self.assertTrue((mm["styleSimilarity"] >= 0.48).all())

        okc_r = self.advisor.get_team_roster("2026-27", "OKC", rotation_only=True)
        bos_r = self.advisor.get_team_roster("2026-27", "BOS", rotation_only=True)
        okc_on = okc_r["playerId"].head(5).astype(int).tolist()
        bos_non = bos_r[~bos_r["isStar"]]
        bos_on = (bos_non if len(bos_non) >= 5 else bos_r)["playerId"].head(5).astype(int).tolist()

        res = self.advisor.recommend_substitutions(
            season_year="2026-27",
            own_team="OKC",
            opp_team="BOS",
            own_on_ids=okc_on,
            opp_on_ids=bos_on,
            player_fatigue_state={okc_on[0]: {"contSec": 600.0, "cumSec": 1800.0, "recentBenchSec": 0.0}},
            recent_opp_sub_in_id=bos_on[-1],
        )
        self.assertTrue(res["context"]["isStarRestingWindow"])
        self.assertFalse(res["topSubInRecommendations"].empty)
        self.assertEqual(len(res["ownOnCourt"]), 5)
        self.assertEqual(len(res["oppOnCourt"]), 5)

    def test_player_fatigue_curves_and_outliers(self) -> None:
        pf_sum = pd.read_parquet(PROCESSED_DIR / "player_fatigue_summary.parquet")
        pf_curves = pd.read_parquet(PROCESSED_DIR / "player_fatigue_curves.parquet")
        qual = pf_sum[pf_sum["qualifiedOutlierPool"]]
        self.assertGreaterEqual(len(qual), 150)
        self.assertTrue((qual["totalFGA"] >= 450).all())
        self.assertTrue((qual["tiredFGA"] >= 80).all())
        self.assertTrue((qual["freshFGA"] >= 80).all())
        self.assertFalse(pf_curves.empty)

    def test_h2h_1v1_length_and_speed_findings(self) -> None:
        from pathlib import Path

        h2h_path = Path(__file__).resolve().parent.parent / "reports" / "h2h_matchup_findings.json"
        with open(h2h_path, "r", encoding="utf-8") as f:
            h2h = json.load(f)
        rows = {r["bucket"]: r for r in h2h["same_type_length_speed_1v1"]}
        fast_tall = rows["Defender Taller/Longer & NOT Slower"]
        slow_tall = rows["Defender Taller/Longer BUT Slower"]
        self.assertLess(fast_tall["ptsPer100Poss"], slow_tall["ptsPer100Poss"])
        self.assertLess(fast_tall["pts100VsOffBase"], slow_tall["pts100VsOffBase"])

        pairs = pd.read_parquet(PROCESSED_DIR / "h2h_career_pairs.parquet")
        self.assertGreater(len(pairs), 100000)

    def test_live_pbp_replay_and_foul_awareness(self) -> None:
        # Synthetic minimal 5v5 Q1 slice verifying starter inference, continuous/bench time, and fouls
        h_id, a_id = 100, 200
        actions = [
            {"period": 1, "clock": "PT11M40.00S", "teamId": h_id, "personId": 1, "actionType": "2pt", "scoreHome": 2, "scoreAway": 0, "possession": h_id},
            {"period": 1, "clock": "PT11M20.00S", "teamId": a_id, "personId": 11, "actionType": "3pt", "scoreHome": 2, "scoreAway": 3, "possession": a_id},
            {"period": 1, "clock": "PT10M50.00S", "teamId": h_id, "personId": 2, "actionType": "2pt", "scoreHome": 4, "scoreAway": 3, "possession": h_id},
            {"period": 1, "clock": "PT10M30.00S", "teamId": h_id, "personId": 3, "actionType": "foul", "subType": "personal", "scoreHome": 4, "scoreAway": 3, "possession": a_id},
            {"period": 1, "clock": "PT10M10.00S", "teamId": h_id, "personId": 4, "actionType": "2pt", "scoreHome": 6, "scoreAway": 3, "possession": h_id},
            {"period": 1, "clock": "PT10M00.00S", "teamId": h_id, "personId": 5, "actionType": "2pt", "scoreHome": 8, "scoreAway": 3, "possession": h_id},
            {"period": 1, "clock": "PT09M00.00S", "teamId": h_id, "personId": 1, "actionType": "substitution", "subType": "out", "scoreHome": 8, "scoreAway": 3, "possession": h_id},
            {"period": 1, "clock": "PT09M00.00S", "teamId": h_id, "personId": 6, "actionType": "substitution", "subType": "in", "scoreHome": 8, "scoreAway": 3, "possession": h_id},
            {"period": 1, "clock": "PT08M00.00S", "teamId": h_id, "personId": 6, "actionType": "2pt", "scoreHome": 10, "scoreAway": 3, "possession": h_id},
            # Sub player 1 back in at 07:00 (after 120s bench rest) and play to 06:00
            {"period": 1, "clock": "PT07M00.00S", "teamId": h_id, "personId": 6, "actionType": "substitution", "subType": "out", "scoreHome": 10, "scoreAway": 3, "possession": h_id},
            {"period": 1, "clock": "PT07M00.00S", "teamId": h_id, "personId": 1, "actionType": "substitution", "subType": "in", "scoreHome": 10, "scoreAway": 3, "possession": h_id},
            {"period": 1, "clock": "PT06M00.00S", "teamId": h_id, "personId": 1, "actionType": "2pt", "scoreHome": 12, "scoreAway": 3, "possession": h_id},
        ]
        rep = _replay_live_pbp_state(actions, h_id, a_id)
        self.assertEqual(rep["homeOnIds"], [1, 2, 3, 4, 5])
        self.assertEqual(rep["lastSubInHome"], 1)
        self.assertEqual(rep["foulsMap"][3], 1)
        self.assertAlmostEqual(rep["fatigueState"][1]["cumSec"], 240.0, places=1)
        # Player 1 rested 120s before checking back in and keeps that rest credit during the stint
        self.assertAlmostEqual(rep["fatigueState"][1]["recentBenchSec"], 120.0, places=1)
        self.assertAlmostEqual(rep["fatigueState"][1]["contSec"], 60.0, places=1)

    def test_adjustable_weights_and_buzzer_tie(self) -> None:
        # Buzzer-tie at 2s left tied 0 should yield ~57% home OT WP on clockEffect, not <50%
        tied_end = self.rec.evaluate_strategies(start_clock=2.0, margin_off=0, is_home_off=1, top_k=60)
        clk_effs = tied_end["strategy_recommendations"]["clockEffectWPDelta"].to_numpy()
        # base_wp at 2s tied with ball > 0.57, so wp_zero - base_wp should equal 0.57 - base_wp cleanly
        self.assertTrue((abs((tied_end["model_wp"] + clk_effs) - 0.57) < 0.01).all())

        # Custom SubstitutionWeights should change estNetSwing100 predictably
        okc_r = self.advisor.get_team_roster("2026-27", "OKC", rotation_only=True)
        bos_r = self.advisor.get_team_roster("2026-27", "BOS", rotation_only=True)
        okc_on = okc_r["playerId"].head(5).astype(int).tolist()
        bos_on = bos_r[~bos_r["isStar"]]["playerId"].head(5).astype(int).tolist()
        w_default = self.advisor.recommend_substitutions("2026-27", "OKC", "BOS", okc_on, bos_on)
        w_heavy_fat = self.advisor.recommend_substitutions(
            "2026-27",
            "OKC",
            "BOS",
            okc_on,
            bos_on,
            player_fatigue_state={okc_on[0]: {"contSec": 660.0, "cumSec": 1900.0, "recentBenchSec": 0.0}},
            weights=SubstitutionWeights(fatigue_weight=2.2),
        )
        self.assertGreater(
            w_heavy_fat["topSubInRecommendations"]["estNetSwing100"].max(),
            w_default["topSubInRecommendations"]["estNetSwing100"].max(),
        )

    def test_step1_clutch_foul_engine_and_targetability(self) -> None:
        ft_df = load_clutch_ft_table()
        self.assertFalse(ft_df.empty)
        for col in [
            "seasonYear",
            "playerId",
            "playerName",
            "shrunkClutchFtPct",
            "targetabilityScore",
            "inboundSafetyScore",
            "ballHandlerTouchProb",
        ]:
            self.assertIn(col, ft_df.columns)
        self.assertTrue(ft_df["shrunkClutchFtPct"].between(0.25, 0.99).all())

        # Trailing -3 with 20s left vs weak 62% FT shooter favors fouling vs 48s left
        foul_late = evaluate_trailing_foul_strategy(
            recommender=self.rec,
            seconds_remaining=20.0,
            margin=-3,
            opp_in_bonus=True,
            timeouts_left=1,
            opp_on_ft_pct=0.62,
        )
        self.assertEqual(foul_late["recommendation"], "INTENTIONAL_FOUL")
        self.assertGreater(foul_late["wpDelta"], 0.0)
        self.assertIn("breakevenClockSec", foul_late["boundaryAnalysis"])
        self.assertIn("breakevenOppFtPct", foul_late["boundaryAnalysis"])

        defend_early = evaluate_trailing_foul_strategy(
            recommender=self.rec,
            seconds_remaining=48.0,
            margin=-3,
            opp_in_bonus=True,
            timeouts_left=1,
            opp_on_ft_pct=0.85,
        )
        self.assertEqual(defend_early["recommendation"], "DEFEND_STRAIGHT_UP")
        self.assertLess(defend_early["wpDelta"], 0.0)

        # Foul Up 3: 6s left vs 1.5s desperation heave
        up3_short = evaluate_foul_up_3(
            recommender=self.rec, seconds_remaining=6.0, opp_ft_pct=0.80, opp_3p_pct=0.38
        )
        self.assertIn(up3_short["recommendation"], {"FOUL_UP_3", "DEFEND_STRAIGHT_UP"})
        self.assertIn("byOpp3pPct", up3_short["sensitivity"])
        self.assertIn("byIntentionalMissOrebProb", up3_short["sensitivity"])

        up3_heave = evaluate_foul_up_3(
            recommender=self.rec, seconds_remaining=1.5, opp_ft_pct=0.80, opp_3p_pct=0.36
        )
        self.assertEqual(up3_heave["recommendation"], "DEFEND_STRAIGHT_UP")

        # Targetability & inbounder ranking
        okc_r = self.advisor.get_team_roster("2025-26", "OKC", rotation_only=True)
        bos_r = self.advisor.get_team_roster("2025-26", "BOS", rotation_only=True)
        ranked = rank_foul_targets_and_inbounders(
            ft_df,
            opp_on_ids=bos_r["playerId"].head(5).astype(int).tolist(),
            own_bench_ids=okc_r["playerId"].iloc[5:10].astype(int).tolist(),
            season_year="2025-26",
            own_on_ids=okc_r["playerId"].head(5).astype(int).tolist(),
        )
        self.assertFalse(ranked["foulTargets"].empty)
        self.assertFalse(ranked["inboundCandidates"].empty)
        self.assertIn("playerName", ranked["bestFoulTarget"])
        self.assertIn("playerName", ranked["bestInbounder"])

    def test_step2_guardrails_timeout_alerts_and_live_runs(self) -> None:
        # Guardrails: 0 rim protectors & <3 shooters should trigger penalties
        no_rim_low_space = pd.DataFrame(
            [
                {"playerName": "G1", "archetype": "Primary Ball-Handler", "blkPer36": 0.2, "fg3aShare": 0.40, "fg3aPer36": 6.0},
                {"playerName": "G2", "archetype": "Combo / Connector Guard", "blkPer36": 0.3, "fg3aShare": 0.15, "fg3aPer36": 1.2},
                {"playerName": "W1", "archetype": "3&D / Perimeter Wing", "blkPer36": 0.4, "fg3aShare": 0.45, "fg3aPer36": 5.5},
                {"playerName": "F1", "archetype": "Slasher / Paint Finisher", "blkPer36": 0.5, "fg3aShare": 0.10, "fg3aPer36": 0.8},
                {"playerName": "F2", "archetype": "Slasher / Paint Finisher", "blkPer36": 0.7, "fg3aShare": 0.12, "fg3aPer36": 1.0},
            ]
        )
        g_bad = evaluate_lineup_guardrails(no_rim_low_space)
        self.assertEqual(g_bad["rimProtectorsAfter"], 0)
        self.assertEqual(g_bad["shootersAfter"], 2)
        self.assertAlmostEqual(g_bad["guardrailPenalty"], 3.75, places=2)
        self.assertIn("NO_RIM_PROTECTION", g_bad["guardrailFlags"])

        balanced = pd.DataFrame(
            [
                {"playerName": "G1", "archetype": "Primary Ball-Handler", "blkPer36": 0.2, "fg3aShare": 0.40, "fg3aPer36": 6.0},
                {"playerName": "G2", "archetype": "Combo / Connector Guard", "blkPer36": 0.3, "fg3aShare": 0.35, "fg3aPer36": 4.2},
                {"playerName": "W1", "archetype": "3&D / Perimeter Wing", "blkPer36": 0.4, "fg3aShare": 0.50, "fg3aPer36": 6.0},
                {"playerName": "F1", "archetype": "Stretch Big", "blkPer36": 0.8, "fg3aShare": 0.42, "fg3aPer36": 5.0},
                {"playerName": "C1", "archetype": "Rim-Protecting Big", "blkPer36": 2.1, "fg3aShare": 0.05, "fg3aPer36": 0.3},
            ]
        )
        g_ok = evaluate_lineup_guardrails(balanced)
        self.assertEqual(g_ok["guardrailPenalty"], 0.0)
        self.assertEqual(g_ok["guardrailFlags"], [])

        # SubstitutionAdvisor guardrail columns
        okc_r = self.advisor.get_team_roster("2026-27", "OKC", rotation_only=True)
        bos_r = self.advisor.get_team_roster("2026-27", "BOS", rotation_only=True)
        sub_res = self.advisor.recommend_substitutions(
            "2026-27",
            "OKC",
            "BOS",
            okc_r["playerId"].head(5).astype(int).tolist(),
            bos_r["playerId"].head(5).astype(int).tolist(),
        )
        top_df = sub_res["topSubInRecommendations"]
        for col in ["rawNetSwing100", "rimProtectorsAfter", "shootersAfter", "guardrailPenalty", "guardrailFlags"]:
            self.assertIn(col, top_df.columns)
        self.assertIn("ownRimProtectorsOn", sub_res["context"])
        self.assertIn("ownShootersOn", sub_res["context"])

        # Timeout trigger: fatigued lineup + 8-0 opponent run -> HIGH trigger, Hydration Sponsor wording
        okc_ids = okc_r["playerId"].head(5).astype(int).tolist()
        tired_state = {pid: {"contSec": 600.0, "cumSec": 1800.0, "recentBenchSec": 0.0} for pid in okc_ids}
        trig_high = evaluate_timeout_trigger(
            own_on_ids=okc_ids,
            fatigue_state=tired_state,
            opp_scoring_run=8,
            margin=-4,
            period=3,
            clock_sec=240.0,
            timeouts_remaining=3,
            profiles_df=self.profiles,
        )
        self.assertTrue(trig_high["shouldCallTimeout"])
        self.assertEqual(trig_high["urgency"], "HIGH")
        self.assertIn("Hydration Sponsor", trig_high["rationale"])
        self.assertNotIn("2K Gatorade", trig_high["rationale"])
        self.assertGreater(trig_high["estimatedHydrationGain"], 0.0)

        trig_none = evaluate_timeout_trigger(
            own_on_ids=okc_ids,
            fatigue_state=tired_state,
            opp_scoring_run=10,
            margin=-4,
            period=3,
            clock_sec=240.0,
            timeouts_remaining=0,
            profiles_df=self.profiles,
        )
        self.assertFalse(trig_none["shouldCallTimeout"])

        # Live attack alerts against h2h_defender_cards.parquet
        h2h_cards = pd.read_parquet(PROCESSED_DIR / "h2h_defender_cards.parquet")
        vuln_cand = h2h_cards[(h2h_cards["vsTallerEfgDelta"] >= 0.02) & (h2h_cards["vsTallerFGA"] >= 100) & (h2h_cards["heightInches"] <= 76)]
        if not vuln_cand.empty:
            def_id = int(vuln_cand.iloc[0]["defId"])
            tall_scorer = self.profiles[(self.profiles["seasonYear"] == "2026-27") & (self.profiles["heightInches"] >= 80) & (self.profiles["usgPct"] >= 0.20)]
            if not tall_scorer.empty:
                atk_ids = tall_scorer["playerId"].head(5).astype(int).tolist()
                alerts = detect_live_attack_alerts(
                    own_on_ids=atk_ids,
                    opp_on_ids=[def_id],
                    profiles_df=self.profiles,
                    h2h_defender_cards_df=h2h_cards,
                    season_year="2026-27",
                )
                self.assertGreaterEqual(len(alerts), 1)
                self.assertEqual(alerts[0]["alertType"], "Attack Matchup Now")

        # Live PBP scoring run tracking
        h_id, a_id = 100, 200
        run_actions = [
            {"period": 2, "clock": "PT06M00.00S", "teamId": h_id, "personId": 1, "actionType": "2pt", "scoreHome": 40, "scoreAway": 40, "possession": h_id},
            {"period": 2, "clock": "PT05M30.00S", "teamId": a_id, "personId": 11, "actionType": "3pt", "scoreHome": 40, "scoreAway": 43, "possession": a_id},
            {"period": 2, "clock": "PT05M00.00S", "teamId": a_id, "personId": 12, "actionType": "3pt", "scoreHome": 40, "scoreAway": 46, "possession": a_id},
            {"period": 2, "clock": "PT04M30.00S", "teamId": a_id, "personId": 13, "actionType": "2pt", "scoreHome": 40, "scoreAway": 48, "possession": a_id},
            {"period": 2, "clock": "PT04M20.00S", "teamId": h_id, "personId": 0, "actionType": "timeout", "subType": "full", "scoreHome": 40, "scoreAway": 48, "possession": h_id},
        ]
        rep = _replay_live_pbp_state(run_actions, h_id, a_id)
        self.assertEqual(rep["awayUnansweredRun"], 8)
        self.assertEqual(rep["awayRecentRun"], 8)
        self.assertEqual(rep["homeTimeoutsRemaining"], 6)

    def test_step3_opponent_scouting_and_app_import(self) -> None:
        vuln_df, rot_df = load_scouting_tables()
        self.assertEqual(int(vuln_df.isna().sum().sum()), 0)
        self.assertEqual(int(rot_df.isna().sum().sum()), 0)
        self.assertEqual(vuln_df[vuln_df["seasonYear"] == "ALL"]["teamTricode"].nunique(), 30)
        self.assertEqual(rot_df[rot_df["seasonYear"] == "ALL"]["teamTricode"].nunique(), 30)

        card = get_team_vulnerability_card(vuln_df, "BOS")
        self.assertEqual(card["seasonUsed"], "ALL")
        self.assertIn("vulnerabilityScore", card)
        self.assertIn("leagueRanks", card)
        self.assertEqual(card["leagueRanks"]["totalTeams"], 30)

        rot_info = get_opponent_rotation_windows(rot_df, "BOS", season_year="2026-27")
        self.assertEqual(rot_info["seasonUsed"], "2025-26")
        self.assertEqual(len(rot_info["quarterWindows"]), 4)
        self.assertEqual(len(rot_info["timeline"]), 48)

        ot_alert = check_upcoming_star_rest_window(rot_df, "BOS", period=5, clock_sec=180.0)
        self.assertFalse(ot_alert["alert"])
        self.assertEqual(ot_alert["status"], "OT_NO_SCHEDULED_REST")

        # Quarter + clock target action resolution (replaces Game Timeline %)
        pbp_mock = [
            {"period": 1, "clock": "PT11M30.00S"},
            {"period": 1, "clock": "PT06M00.00S"},
            {"period": 4, "clock": "PT04M30.00S"},
            {"period": 4, "clock": "PT02M30.00S"},
            {"period": 4, "clock": "PT00M15.00S"},
        ]
        idx_q4_3m, at_end_mid = _resolve_target_action_idx(pbp_mock, target_period=4, target_clock_sec=180.0)
        self.assertEqual(idx_q4_3m, 3)  # stops after Q4 4:30 (before Q4 2:30)
        self.assertFalse(at_end_mid)
        idx_q4_end, at_end_zero = _resolve_target_action_idx(pbp_mock, target_period=4, target_clock_sec=0.0)
        self.assertEqual(idx_q4_end, 5)
        self.assertTrue(at_end_zero)

        # Check app.py imports cleanly without runtime exceptions
        import app as workbench_app

        self.assertTrue(callable(workbench_app.load_all_engines))
        self.assertTrue(callable(workbench_app.main))

    def test_gm_war_room_audit_swap_and_specialists(self) -> None:
        ft_df = load_clutch_ft_table()
        resilience_df = pd.read_parquet(PROCESSED_DIR / "player_stamina_resilience.parquet")
        h2h_def = pd.read_parquet(PROCESSED_DIR / "h2h_defender_cards.parquet")
        h2h_off = pd.read_parquet(PROCESSED_DIR / "h2h_offender_cards.parquet")
        vuln_df, rot_df = load_scouting_tables()

        audit = audit_team_roster(
            "OKC",
            "2025-26",
            self.profiles,
            ft_df,
            resilience_df,
            h2h_def,
            vuln_df=vuln_df,
            rot_df=rot_df,
            top_n_rotation=8,
        )
        self.assertEqual(audit["teamTricode"], "OKC")
        self.assertEqual(audit["totalCombos"], 56)  # C(8, 5)
        self.assertFalse(audit["combosDf"].empty)
        self.assertGreaterEqual(len(audit["gmDiagnoses"]), 1)

        out_pid = int(audit["rosterAuditDf"].iloc[-1]["playerId"])
        bos_pool = self.profiles[(self.profiles["seasonYear"] == "2025-26") & (self.profiles["teamTricode"] == "BOS")]
        in_pid = int(bos_pool.sort_values("shrunkNetRating", ascending=False).iloc[0]["playerId"])
        sim = simulate_roster_swap(
            own_team="OKC",
            out_player_id=out_pid,
            in_player_id=in_pid,
            season_year="2025-26",
            profiles_df=self.profiles,
            clutch_ft_df=ft_df,
            resilience_df=resilience_df,
            h2h_def_cards_df=h2h_def,
            h2h_off_cards_df=h2h_off,
            vuln_df=vuln_df,
            rot_df=rot_df,
            rival_teams=["BOS", "DEN"],
            top_n_rotation=8,
        )
        self.assertIn("closingScoreDelta", sim)
        self.assertIn("viableBalancedDelta", sim)
        self.assertFalse(sim["contenderFitDf"].empty)

        gems = find_gm_specialists(
            season_year="2025-26",
            profiles_df=self.profiles,
            clutch_ft_df=ft_df,
            resilience_df=resilience_df,
            h2h_def_cards_df=h2h_def,
            h2h_off_cards_df=h2h_off,
            category="LENGTH_OUTLIERS",
            exclude_team="OKC",
        )
        self.assertFalse(gems.empty)
        self.assertNotIn("OKC", set(gems["teamTricode"].tolist()))


if __name__ == "__main__":
    unittest.main()
