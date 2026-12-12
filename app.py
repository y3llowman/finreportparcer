"""Веб-сервер (Tornado) для интерактивного IFRS Point-in-Time EDA дашборда.

Запуск:
    .venv/bin/python app.py [--host 127.0.0.1] [--port 8050] [--db data/ifrs_pit.sqlite]
"""

from __future__ import annotations

import argparse
import io
import json
import logging
from pathlib import Path
from typing import Any

import tornado.ioloop
import tornado.web

from src.web_analytics import (
    DEFAULT_DB_PATH,
    _sanitize_json,
    build_financial_panel,
    build_ticker_dashboard,
    list_available_tickers,
    load_pit_dataframe,
    run_valuation_simulation,
)

logger = logging.getLogger("ifrs_ui")

REPO_ROOT = Path(__file__).resolve().parent
FRONTEND_DIR = REPO_ROOT / "frontend"


class BaseAPIHandler(tornado.web.RequestHandler):
    def set_default_headers(self) -> None:
        self.set_header("Content-Type", "application/json; charset=utf-8")
        self.set_header("Cache-Control", "no-store")

    def write_json(self, payload: Any, status: int = 200) -> None:
        self.set_status(status)
        self.write(json.dumps(_sanitize_json(payload), ensure_ascii=False))


class TickersHandler(BaseAPIHandler):
    def initialize(self, db_path: Path) -> None:
        self.db_path = db_path

    def get(self) -> None:
        tickers = list_available_tickers(self.db_path)
        self.write_json({"db_path": str(self.db_path), "tickers": tickers})


class DashboardHandler(BaseAPIHandler):
    def initialize(self, db_path: Path) -> None:
        self.db_path = db_path

    def get(self, ticker: str) -> None:
        as_of = self.get_query_argument("as_of", default="").strip() or None
        refresh_moex = self.get_query_argument("refresh_moex", default="0").strip() in ("1", "true", "yes")
        try:
            data = build_ticker_dashboard(
                ticker=ticker,
                db_path=self.db_path,
                as_of=as_of,
                refresh_moex=refresh_moex,
            )
            self.write_json(data)
        except Exception as exc:
            logger.exception("Ошибка построения дашборда для %s", ticker)
            self.write_json({"error": str(exc)}, status=500)


class SimulateHandler(BaseAPIHandler):
    def initialize(self, db_path: Path) -> None:
        self.db_path = db_path

    def post(self, ticker: str) -> None:
        try:
            body = json.loads(self.request.body.decode("utf-8") or "{}")
            as_of = body.get("as_of") or None
            df_pit = load_pit_dataframe(self.db_path, ticker, as_of=as_of)
            panel = build_financial_panel(df_pit, ticker)
            val = run_valuation_simulation(
                panel=panel,
                ticker=ticker,
                market_price=body.get("current_price"),
                overrides=body,
            )
            self.write_json(val)
        except Exception as exc:
            logger.exception("Ошибка симуляции для %s", ticker)
            self.write_json({"error": str(exc)}, status=400)


class ExportCSVHandler(tornado.web.RequestHandler):
    def initialize(self, db_path: Path) -> None:
        self.db_path = db_path

    def get(self, ticker: str) -> None:
        as_of = self.get_query_argument("as_of", default="").strip() or None
        df_pit = load_pit_dataframe(self.db_path, ticker, as_of=as_of)
        buf = io.StringIO()
        cols = [
            "ticker",
            "period_end",
            "period_months_norm",
            "publication_date",
            "statement_type",
            "metric_name",
            "value_m",
            "raw_label",
            "page_num",
            "validation_status",
            "source_file",
        ]
        if not df_pit.empty:
            df_pit[[c for c in cols if c in df_pit.columns]].to_csv(buf, index=False)
        else:
            buf.write(",".join(cols) + "\n")
        self.set_header("Content-Type", "text/csv; charset=utf-8")
        fname = f"{ticker.upper()}_ifrs_pit{'_' + as_of if as_of else ''}.csv"
        self.set_header("Content-Disposition", f'attachment; filename="{fname}"')
        self.write(buf.getvalue())


class IndexHandler(tornado.web.RequestHandler):
    def get(self) -> None:
        index_file = FRONTEND_DIR / "index.html"
        self.set_header("Content-Type", "text/html; charset=utf-8")
        self.write(index_file.read_text(encoding="utf-8"))


def make_app(db_path: Path = DEFAULT_DB_PATH) -> tornado.web.Application:
    return tornado.web.Application(
        [
            (r"/", IndexHandler),
            (r"/api/tickers", TickersHandler, {"db_path": db_path}),
            (r"/api/dashboard/([A-Za-z0-9_-]+)", DashboardHandler, {"db_path": db_path}),
            (r"/api/simulate/([A-Za-z0-9_-]+)", SimulateHandler, {"db_path": db_path}),
            (r"/api/export/([A-Za-z0-9_-]+)\.csv", ExportCSVHandler, {"db_path": db_path}),
            (r"/static/(.*)", tornado.web.StaticFileHandler, {"path": str(FRONTEND_DIR)}),
        ],
        debug=False,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="IFRS Point-in-Time EDA Web UI")
    parser.add_argument("--host", default="127.0.0.1", help="Хост сервера (по умолчанию 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8050, help="Порт сервера (по умолчанию 8050)")
    parser.add_argument("--db", default=str(DEFAULT_DB_PATH), help="Путь к SQLite БД")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )
    db_path = Path(args.db).resolve()
    app = make_app(db_path=db_path)
    app.listen(args.port, address=args.host)
    logger.info("IFRS EDA UI запущен: http://%s:%d  (БД: %s)", args.host, args.port, db_path)
    tornado.ioloop.IOLoop.current().start()


if __name__ == "__main__":
    main()
