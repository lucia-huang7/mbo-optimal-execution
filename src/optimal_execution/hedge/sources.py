"""Read local issuer workbooks, closing prices and FRED observations."""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import pandas as pd

from ..io import sha256_file


def urls(cfg):
    links = {}
    for ticker, fund in cfg["funds"].items():
        links[f"{ticker}.issuer.xml"] = (
            "https://www.blackrock.com/varnish-api/blk-one01-product-data/product-data/api/v1/"
            "get-fund-document?appType=PRODUCT_PAGE&appSubType=ISHARES&targetSite=us-ishares"
            f"&locale=en_US&portfolioId={fund['portfolio_id']}&component=fundDownload&userType=individual"
        )
        links[f"{ticker}.2020.csv"] = (
            "https://www.kaggle.com/api/v1/datasets/download/jacksoncrow/stock-market-dataset/"
            f"etfs%2F{ticker}.csv"
        )
        links[f"{ticker}.market.json"] = (
            f"https://api.stockanalysis.com/api/symbol/e/{ticker}/history?range=10Y&period=Daily"
        )
    for key in factors(cfg):
        links[f"{key}.csv"] = (
            f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={key}"
        )
    return links


def fetch(folder, cfg):
    folder.mkdir(parents=True, exist_ok=True)
    for name, url in urls(cfg).items():
        dest = folder / name
        if dest.exists():
            continue
        data = subprocess.run(
            [
                "curl",
                "--fail",
                "--silent",
                "--show-error",
                "--location",
                "--retry",
                "2",
                "--max-time",
                "60",
                url,
            ],
            check=True,
            stdout=subprocess.PIPE,
        ).stdout
        if not data or b"<html" in data[:500].lower():
            raise ValueError(f"{name} is unavailable. Supply the source file locally.")
        with tempfile.NamedTemporaryFile(dir=folder, delete=False) as fp:
            fp.write(data)
        os.replace(fp.name, dest)


def factors(cfg):
    return [*cfg["rates"], *[v["spread"] for v in cfg["funds"].values()]]


def history(path: Path):
    # Other worksheets contain unescaped ampersands in hyperlink attributes.
    # Parse only the issuer's Historical worksheet, retaining ex-date payouts.
    sheet = (
        path.read_text()
        .split('<ss:Worksheet ss:Name="Historical">', 1)[1]
        .split("</ss:Worksheet>", 1)[0]
    )
    table = ET.fromstring(sheet.replace("ss:", "").strip())
    rows = [[d.text for d in r.findall(".//Data")] for r in table.findall("Row")]
    if rows[0][:3] != ["As Of", "NAV per Share", "Ex-Dividends"]:
        raise ValueError("unexpected issuer schema")
    frame = pd.DataFrame([r[:3] for r in rows[1:]], columns=["day", "nav", "payout"])
    frame.day = pd.to_datetime(frame.day, format="%b %d, %Y")
    frame = frame.set_index("day", verify_integrity=True).sort_index()
    frame.payout = frame.payout.replace("--", "0")
    return frame.astype(float)


def read_inputs(folder, cfg):
    obs = {}
    for key in factors(cfg):
        frame = pd.read_csv(folder / f"{key}.csv", parse_dates=["observation_date"])
        obs[key] = frame.set_index("observation_date", verify_integrity=True)[key]
    yields = pd.DataFrame(obs).sort_index().loc[: cfg["test_end"]].dropna()
    funds = {}
    for ticker in cfg["funds"]:
        x = history(folder / f"{ticker}.issuer.xml")
        early = pd.read_csv(
            folder / f"{ticker}.2020.csv", parse_dates=["Date"]
        ).set_index("Date", verify_integrity=True)
        recent = pd.DataFrame(
            json.loads((folder / f"{ticker}.market.json").read_text())["data"]
        )
        recent["t"] = pd.to_datetime(recent.t)
        recent = recent.set_index("t", verify_integrity=True).sort_index()
        early_close = early.Close.loc["2020-01":"2020-03"].round(2)
        x["close"] = pd.concat([early_close, recent.c.loc["2023-12":]])
        x["volume"] = recent.v
        funds[ticker] = x.loc[: cfg["test_end"]]
    return funds, yields, {f: sha256_file(folder / f) for f in urls(cfg)}
