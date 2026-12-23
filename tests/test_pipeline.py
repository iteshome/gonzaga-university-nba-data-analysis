"""Unit and integration tests for end-game strategy, Gatorade stamina, and substitution pipelines."""

from __future__ import annotations

import json
import unittest

import joblib
import pandas as pd

from src.data_loader import parse_clock_seconds
from src.fatigue_gatorade import compute_gatorade_score
from src.live_game_connector import _replay_live_pbp_state
from src.models import MODELS_DIR, PROCESSED_DIR, WP_FEATURES, EndGameRecommender, add_wp_features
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


if __name__ == "__main__":
    unittest.main()
