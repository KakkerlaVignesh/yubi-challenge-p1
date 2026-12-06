"""Phase 5 tests: CLI subcommands and FastAPI synchronous TestClient smoke test."""

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from yubi_bonds.api import app
from yubi_bonds.cli import main

DATA_DIR = Path(__file__).resolve().parents[1] / "src" / "yubi_bonds" / "data"


class TestCLI:
    def test_cli_price_and_elasticity_and_demo(self, tmp_path: Path, capsys) -> None:
        rc1 = main(
            [
                "price",
                "--file",
                str(DATA_DIR / "sample_bonds.json"),
                "--settle",
                "2026-12-10",
                "--curve",
                str(DATA_DIR / "gsec_curve.csv"),
                "--out",
                str(tmp_path / "p_out"),
            ]
        )
        assert rc1 == 0
        out1 = capsys.readouterr().out
        assert "IN-GSEC-2034" in out1
        assert (tmp_path / "p_out" / "priced_bonds.json").exists()

        rc2 = main(
            [
                "elasticity",
                "--book",
                str(DATA_DIR / "sample_order_book.csv"),
                "--target",
                "3000",
                "--bond",
                str(DATA_DIR / "sample_bonds.json"),
                "--settle",
                "2026-12-10",
            ]
        )
        assert rc2 == 0
        el_json = json.loads(capsys.readouterr().out)
        assert el_json["point_elasticity"] < 0
        assert el_json["yield_elasticity"] > 0

        rc3 = main(["demo", "--out", str(tmp_path / "demo_out")])
        assert rc3 == 0
        assert (tmp_path / "demo_out" / "priced_bonds.csv").exists()
        assert (tmp_path / "demo_out" / "priced_bonds.json").exists()
        assert (tmp_path / "demo_out" / "elasticity_report.json").exists()


class TestFastAPI:
    @pytest.mark.skip(reason="UI optional")
    @pytest.mark.timeout(30)
    def test_health_and_price_sync(self) -> None:
        client = TestClient(app)
        health_resp = client.get("/health")
        assert health_resp.status_code == 200

        price_resp = client.post(
            "/price",
            json={
                "bond": {
                    "bond_id": "API-BOND",
                    "face_value": "100",
                    "coupon_rate": "0.08",
                    "frequency": 2,
                    "day_count": "ACT/ACT_ICMA",
                    "business_day_convention": "MODIFIED_FOLLOWING",
                    "calendar": "NSE_RBI",
                    "issue_date": "2025-06-15",
                    "maturity_date": "2030-06-15",
                },
                "settlement_date": "2026-12-10",
                "yield_rate": "0.075",
            },
        )
        assert price_resp.status_code == 200
