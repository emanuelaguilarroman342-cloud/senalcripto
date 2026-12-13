import argparse
import datetime
import json
import time

import numpy as np
import pandas as pd
import requests

API = "https://api.coingecko.com/api/v3"
FEE = 0.001

EXCLUIR = {"USDT", "USDC", "DAI", "USDE", "USDS", "FDUSD", "TUSD", "BUSD",
           "PYUSD", "USD1", "USDD", "FIGR_HELOC", "WBTC", "STETH", "WSTETH",
           "WEETH", "WBETH", "CBBTC", "BSC-USD", "USDTB", "BUIDL", "USYC",
           "SUSDE", "SUSDS", "XAUT", "PAXG"}
PALABRAS = ("usd", "tether", "wrapped", "staked", "bridged", "tokenized",
            "treasury", "heloc", "gold")


def get(path, params=None, retries=6):
    for i in range(retries):
        r = requests.get(API + path, params=params, timeout=30)
        if r.status_code == 429:
            time.sleep(20 * (i + 1))
            continue
        r.raise_for_status()
        return r.json()
    raise RuntimeError("Limite de la API alcanzado. Intenta en un minuto.")


def es_raro(cid, sym):
    return sym in EXCLUIR or any(w in cid for w in PALABRAS)


def top_coins(n):
    data = get("/coins/markets", {"vs_currency": "usd", "order": "market_cap_desc",
                                  "per_page": n + 25, "page": 1})
    ok = [(c["id"], c["symbol"].upper()) for c in data
          if not es_raro(c["id"], c["symbol"].upper())]
    return ok[:n]


def prices(coin_id):
    d = get(f"/coins/{coin_id}/market_chart",
            {"vs_currency": "usd", "days": 365, "interval": "daily"})
    idx = pd.to_datetime([p[0] for p in d["prices"]], unit="ms").normalize()
    s = pd.Series([p[1] for p in d["prices"]], index=idx)
    return s[~s.index.duplicated()].dropna()


def rsi(s, n=14):
    delta = s.diff()
    up = delta.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    down = (-delta.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / down)


def indicators(s):
    df = pd.DataFrame({"price": s})
    df["sma50"] = s.rolling(50).mean()
    df["sma200"] = s.rolling(200).mean()
    df["rsi"] = rsi(s)
    df["mom30"] = s.pct_change(30)
    df["vol"] = s.pct_change().rolling(30).std() * np.sqrt(365)
    return df


def score(df):
    sc = (np.where(df.price > df.sma50, 1, -1)
          + np.where(df.sma50 > df.sma200, 1, -1)
          + np.where(df.mom30 > 0, 1, -1)
          + np.where(df.rsi < 30, 1, np.where(df.rsi > 70, -1, 0)))
    sc = pd.Series(sc, index=df.index, dtype=float)
    sc[df[["sma200", "mom30", "rsi"]].isna().any(axis=1)] = np.nan
    return sc


def label(sc):
    return "COMPRAR" if sc >= 2 else "EVITAR" if sc <= -2 else "ESPERAR"


def backtest(df):
    sc = score(df).dropna()
    pos, cur = [], 0
    for v in sc:
        if cur == 0 and v >= 2:
            cur = 1
        elif cur == 1 and v <= 0:
            cur = 0
        pos.append(cur)
    pos = pd.Series(pos, index=sc.index).shift(1).fillna(0)
    ret = df.price.pct_change().reindex(sc.index).fillna(0)
    trades = pos.diff().abs().fillna(0)
    strat = pos * ret - trades * FEE
    equity = (1 + strat).cumprod()
    hold = (1 + ret).cumprod()
    return {
        "estrategia": equity.iloc[-1] - 1,
        "hold": hold.iloc[-1] - 1,
        "max_caida": (equity / equity.cummax() - 1).min(),
        "operaciones": int(np.ceil(trades.sum() / 2)),
    }


def analyze(coin_id, symbol):
    df = indicators(prices(coin_id))
    last = df.iloc[-1]
    sc = score(df).iloc[-1]
    bt = backtest(df)
    return {"sym": symbol, "precio": last.price, "rsi": last.rsi, "mom30": last.mom30,
            "vol": last.vol, "score": sc, "senal": label(sc), **bt}


def guardar_json(rows, ruta):
    out = {
        "fecha": datetime.date.today().isoformat(),
        "monedas": [{
            "sym": r["sym"],
            "precio": float(r["precio"]),
            "rsi": round(float(r["rsi"])),
            "mom30": round(float(r["mom30"]) * 100, 1),
            "vol": round(float(r["vol"]) * 100),
            "senal": r["senal"].lower(),
            "estrategia": round(float(r["estrategia"]) * 100, 1),
            "hold": round(float(r["hold"]) * 100, 1),
            "max_caida": round(float(r["max_caida"]) * 100, 1),
            "operaciones": int(r["operaciones"]),
        } for r in rows],
    }
    with open(ruta, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--top", type=int, default=10)
    ap.add_argument("--coins", nargs="*")
    ap.add_argument("--json", help="guardar resultados en este archivo")
    a = ap.parse_args()

    coins = [(c, c.upper()) for c in a.coins] if a.coins else top_coins(a.top)
    rows = []
    for cid, sym in coins:
        try:
            r = analyze(cid, sym)
            if r["vol"] < 0.10 and 0.9 < r["precio"] < 1.1:
                print(f"  {sym}: stablecoin, omitida")
            elif np.isnan(r["score"]):
                print(f"  {sym}: poco historial, omitida")
            else:
                rows.append(r)
                print(f"  analizado {sym}")
        except Exception as e:
            print(f"  {sym}: error ({e})")
        time.sleep(2.5)

    rows.sort(key=lambda r: (r["score"], r["estrategia"]), reverse=True)
    print(f"\n{'MONEDA':<7}{'PRECIO':>12}{'RSI':>6}{'30d':>8}{'VOLAT.':>8}"
          f"{'SENAL':>9}{'ESTRAT.':>9}{'HOLD':>8}{'CAIDA':>8}{'OPS':>5}")
    for r in rows:
        print(f"{r['sym']:<7}{r['precio']:>12,.4f}{r['rsi']:>6.0f}{r['mom30']:>8.1%}"
              f"{r['vol']:>8.0%}{r['senal']:>9}{r['estrategia']:>9.1%}"
              f"{r['hold']:>8.1%}{r['max_caida']:>8.1%}{r['operaciones']:>5}")

    if a.json and rows:
        guardar_json(rows, a.json)
        print(f"\nGuardado en {a.json}")

    buys = [r["sym"] for r in rows if r["senal"] == "COMPRAR"]
    print("\nCon senal de COMPRAR hoy:", ", ".join(buys) if buys else "ninguna (mejor esperar)")
    print("NO es asesoria financiera ni garantiza resultados.")


if __name__ == "__main__":
    main()
