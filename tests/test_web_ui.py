"""Тесты веб-сервера и API интерактивного IFRS Point-in-Time EDA UI."""

from __future__ import annotations

import json
import unittest

from tornado.testing import AsyncHTTPTestCase

from app import make_app
from src.web_analytics import DEFAULT_DB_PATH


class TestWebUIApp(AsyncHTTPTestCase):
    def get_app(self):
        return make_app(db_path=DEFAULT_DB_PATH)

    def test_static_and_index_served(self) -> None:
        resp = self.fetch("/")
        self.assertEqual(resp.code, 200)
        body = resp.body.decode("utf-8")
        self.assertIn("IFRS Terminal", body)
        self.assertIn("tickerPills", body)
        self.assertIn("chartMonteCarlo", body)

        js = self.fetch("/static/app.js")
        self.assertEqual(js.code, 200)
        css = self.fetch("/static/styles.css")
        self.assertEqual(css.code, 200)

    def test_tickers_endpoint_lists_db_tickers(self) -> None:
        resp = self.fetch("/api/tickers")
        self.assertEqual(resp.code, 200)
        data = json.loads(resp.body.decode("utf-8"))
        tickers = {t["ticker"] for t in data["tickers"]}
        self.assertTrue({"GAZP", "INCB", "IRKT"}.issubset(tickers))

    def test_dashboard_works_for_every_ticker_and_respects_pit_as_of(self) -> None:
        tickers_resp = json.loads(self.fetch("/api/tickers").body.decode("utf-8"))
        for item in tickers_resp["tickers"]:
            tk = item["ticker"]
            resp = self.fetch(f"/api/dashboard/{tk}")
            self.assertEqual(resp.code, 200, f"Failed for {tk}: {resp.body[:200]}")
            d = json.loads(resp.body.decode("utf-8"))
            self.assertEqual(d["ticker"], tk)
            self.assertGreater(len(d["financials"]["periods"]), 0)
            self.assertIn("sensitivity", d["valuation"])
            self.assertIn("monte_carlo", d["valuation"])
            self.assertEqual(d["valuation"]["monte_carlo"]["n_simulations"], 10000)
            self.assertGreater(len(d["benchmarking"]["db_comparison"]), 0)

        # Проверка Point-in-Time среза as_of (без look-ahead bias)
        pit_resp = self.fetch("/api/dashboard/IRKT?as_of=2024-08-28")
        self.assertEqual(pit_resp.code, 200)
        pit_d = json.loads(pit_resp.body.decode("utf-8"))
        for p in pit_d["financials"]["periods"]:
            self.assertLessEqual(p["publication_date"], "2024-08-28")
        self.assertEqual(len(pit_d["financials"]["periods"]), 3)

    def test_live_simulation_post_endpoint(self) -> None:
        payload = json.dumps(
            {
                "revenue_base_m": 7500,
                "ebitda_margin_pct": 34.0,
                "key_rate_pct": 12.0,
                "target_ev_ebitda": 6.5,
                "gross_debt_m": 1800,
                "cash_m": 1500,
                "payout_ratio_pct": 50,
                "current_price": 85.0,
            }
        )
        resp = self.fetch(
            "/api/simulate/INCB",
            method="POST",
            body=payload,
            headers={"Content-Type": "application/json"},
        )
        self.assertEqual(resp.code, 200)
        sim = json.loads(resp.body.decode("utf-8"))
        self.assertEqual(sim["params"]["key_rate_pct"], 12.0)
        self.assertEqual(sim["params"]["ebitda_margin_pct"], 34.0)
        self.assertGreater(sim["monte_carlo"]["regimes"]["bull"]["median"], sim["monte_carlo"]["regimes"]["bear"]["median"])

    def test_csv_export_endpoint(self) -> None:
        resp = self.fetch("/api/export/IRKT.csv")
        self.assertEqual(resp.code, 200)
        text = resp.body.decode("utf-8")
        self.assertIn("ticker,period_end", text)
        self.assertIn("IRKT", text)


if __name__ == "__main__":
    unittest.main()
