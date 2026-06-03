# ============================================================
# Macro Quant Terminal v16 - Risk Engine Plus
# ============================================================

import warnings
warnings.filterwarnings("ignore")

import os
import time
import re
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf
import matplotlib.pyplot as plt
import plotly.graph_objects as go
import plotly.express as px
import requests
try:
    from bs4 import BeautifulSoup
    HAS_BS4 = True
except Exception:
    BeautifulSoup = None
    HAS_BS4 = False
import xml.etree.ElementTree as ET
from urllib.parse import quote_plus, urlparse, parse_qs, unquote
from email.utils import parsedate_to_datetime
from dotenv import load_dotenv

# .env 자동 로드
load_dotenv()

# ── 선택 패키지 ──────────────────────────────────────────────
try:
    import google.generativeai as genai
    HAS_GENAI = True
except Exception:
    genai = None
    HAS_GENAI = False

try:
    from anthropic import Anthropic as AnthropicClient
    HAS_ANTHROPIC = True
except Exception:
    AnthropicClient = None
    HAS_ANTHROPIC = False

try:
    from pykrx import stock as krx_stock
    HAS_PYKRX = True
except Exception:
    HAS_PYKRX = False

try:
    from pycoingecko import CoinGeckoAPI
    cg = CoinGeckoAPI()
    HAS_COINGECKO = True
except Exception:
    HAS_COINGECKO = False

# 자동 새로고침
try:
    from streamlit_autorefresh import st_autorefresh
    HAS_AUTOREFRESH = True
except Exception:
    HAS_AUTOREFRESH = False

# ── Secrets / 환경변수 로드 ───────────────────────────────────
# 공개 배포에서는 API Key를 브라우저 입력창의 기본값으로 넣지 않습니다.
# 우선순위: Streamlit Secrets → OS 환경변수 → 빈 문자열
# st.secrets는 Streamlit Cloud의 Settings → Secrets에 넣은 값입니다.
def read_secret(name: str, default: str = "") -> str:
    val = ""
    try:
        val = st.secrets.get(name, "")  # type: ignore[attr-defined]
    except Exception:
        val = ""
    if val is None or str(val).strip() == "":
        val = os.getenv(name, default)
    return str(val).strip() if val is not None else default

ENV_GEMINI_KEY      = read_secret("GEMINI_API_KEY")
ENV_ANTHROPIC_KEY   = read_secret("ANTHROPIC_API_KEY")
ENV_FRED_KEY        = read_secret("FRED_API_KEY")
ENV_KRX_ID          = read_secret("KRX_ID")
ENV_KRX_PW          = read_secret("KRX_PW")

# 공개 앱에서 키 입력창을 숨기는 기본값입니다.
# 로컬에서 테스트할 때만 사이드바에서 켤 수 있게 아래 옵션을 제공합니다.
PUBLIC_SAFE_MODE_DEFAULT = True


# ============================================================
# 0. 페이지 설정 & CSS
# ============================================================

st.set_page_config(
    page_title="MACRO QUANT TERMINAL v16",
    layout="wide",
    page_icon="🏛️",
)

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;700&family=Noto+Sans+KR:wght@400;700&display=swap');
    html, body, [data-testid="stAppViewContainer"] {
        background-color: #0b0e14;
        font-family: 'Noto Sans KR', sans-serif;
        color: #adbac7;
    }
    [data-testid="stSidebar"] {
        background-color: #15181f;
        border-right: 1px solid #2d3139;
    }
    h1 { color: #4da6ff !important; font-weight: 700; font-family: 'JetBrains Mono', sans-serif; }
    h2, h3 { color: #f0f6fc !important; border-left: 4px solid #4da6ff; padding-left: 12px; }
    .stMetric { background-color: #15181f; border: 1px solid #2d3139; padding: 15px; border-radius: 6px; }

    .summary-card {
        background: linear-gradient(135deg, #15181f 0%, #10141c 100%);
        border: 1px solid #2d3139;
        border-radius: 12px;
        padding: 18px;
        min-height: 120px;
    }
    .summary-title {
        font-size: 13px;
        color: #8b949e;
        margin-bottom: 6px;
    }
    .summary-value {
        font-size: 24px;
        font-weight: 700;
        color: #f0f6fc;
    }
    .summary-note {
        font-size: 12px;
        color: #adbac7;
        margin-top: 6px;
    }
    .safe-pill {
        display: inline-block;
        border: 1px solid #2d3139;
        border-radius: 999px;
        padding: 4px 10px;
        margin-right: 6px;
        font-size: 12px;
        background-color: #15181f;
    }
</style>
""", unsafe_allow_html=True)


# ============================================================
# 1. 상수
# ============================================================

SECTOR_ETFS: Dict[str, str] = {
    "Communication Services": "XLC",
    "Consumer Discretionary": "XLY",
    "Consumer Staples": "XLP",
    "Energy": "XLE",
    "Financials": "XLF",
    "Health Care": "XLV",
    "Industrials": "XLI",
    "Materials": "XLB",
    "Real Estate": "XLRE",
    "Technology": "XLK",
    "Utilities": "XLU",
}

SECTOR_STOCKS: Dict[str, List[str]] = {
    "Communication Services": ["GOOGL", "META", "NFLX", "DIS", "TMUS", "CMCSA"],
    "Consumer Discretionary": ["AMZN", "TSLA", "HD", "MCD", "NKE", "BKNG"],
    "Consumer Staples": ["PG", "COST", "WMT", "KO", "PEP", "PM"],
    "Energy": ["XOM", "CVX", "COP", "SLB", "EOG", "OXY"],
    "Financials": ["JPM", "BAC", "WFC", "GS", "MS", "BLK"],
    "Health Care": ["LLY", "UNH", "JNJ", "ABBV", "MRK", "TMO"],
    "Industrials": ["GE", "CAT", "RTX", "HON", "UNP", "DE"],
    "Materials": ["LIN", "SHW", "FCX", "NEM", "APD", "ECL"],
    "Real Estate": ["PLD", "AMT", "EQIX", "WELL", "SPG", "DLR"],
    "Technology": ["NVDA", "MSFT", "AAPL", "AVGO", "AMD", "ORCL"],
    "Utilities": ["NEE", "SO", "DUK", "AEP", "SRE", "EXC"],
}

KR_STOCKS: Dict[str, List[str]] = {
    "반도체": ["005930.KS", "000660.KS"],
    "2차전지": ["006400.KS", "051910.KS"],
    "바이오": ["207940.KS", "068270.KS"],
    "금융": ["055550.KS", "105560.KS"],
    "자동차": ["005380.KS", "000270.KS"],
}

KR_ETFS: Dict[str, str] = {
    "KOSPI200": "069500.KS",
    "KOSDAQ150": "229200.KS",
    "KR반도체": "091160.KS",
    "KR인버스": "114800.KS",
}

COMMODITIES: Dict[str, str] = {
    "WTI 원유": "CL=F",
    "브렌트 원유": "BZ=F",
    "금": "GC=F",
    "은": "SI=F",
    "구리": "HG=F",
    "천연가스": "NG=F",
}

CRYPTO_TICKERS: Dict[str, str] = {
    "Bitcoin": "BTC-USD",
    "Ethereum": "ETH-USD",
    "BNB": "BNB-USD",
}

GLOBAL_INDICES: Dict[str, str] = {
    "S&P500": "^GSPC",
    "나스닥": "^IXIC",
    "DOW": "^DJI",
    "KOSPI": "^KS11",
    "KOSDAQ": "^KQ11",
    "닛케이": "^N225",
    "항셍": "^HSI",
    "상해종합": "000001.SS",
    "DAX": "^GDAXI",
    "VIX": "^VIX",
    "달러인덱스": "DX-Y.NYB",
    "원달러": "KRW=X",
    "TLT(장기채)": "TLT",
    "GLD(금)": "GLD",
}

ETF_TO_SECTOR = {v: k for k, v in SECTOR_ETFS.items()}
ALL_SECTOR_ETFS = list(SECTOR_ETFS.values())
ALL_STOCKS = sorted(set(t for tl in SECTOR_STOCKS.values() for t in tl))

FRED_REGISTRY: Dict[str, Dict] = {
    # Liquidity core. App internal unit is Billion USD unless otherwise noted.
    "WALCL":        {"label": "Fed Total Assets", "transform": "/1000", "unit_raw": "Millions of U.S. Dollars", "app_unit": "Billion USD", "frequency": "Weekly, Wednesday level", "source": "FRED / Board of Governors", "verified_url": "https://fred.stlouisfed.org/series/WALCL", "url": "https://fred.stlouisfed.org/graph/fredgraph.csv?id=WALCL"},
    "WDTGAL":       {"label": "TGA Balance, Wednesday Level", "transform": "/1000", "unit_raw": "Millions of U.S. Dollars", "app_unit": "Billion USD", "frequency": "Weekly, Wednesday level", "source": "FRED / Board of Governors", "verified_url": "https://fred.stlouisfed.org/series/WDTGAL", "url": "https://fred.stlouisfed.org/graph/fredgraph.csv?id=WDTGAL"},
    "WTREGEN":      {"label": "TGA Balance, Week Average", "transform": "/1000", "unit_raw": "Millions of U.S. Dollars", "app_unit": "Billion USD", "frequency": "Weekly, week average ending Wednesday", "source": "FRED / Board of Governors", "verified_url": "https://fred.stlouisfed.org/series/WTREGEN", "url": "https://fred.stlouisfed.org/graph/fredgraph.csv?id=WTREGEN"},
    "RRPONTSYD":    {"label": "Overnight Reverse Repo", "transform": "none", "unit_raw": "Billions of U.S. Dollars", "app_unit": "Billion USD", "frequency": "Daily", "source": "FRED / New York Fed temporary open market operations", "verified_url": "https://fred.stlouisfed.org/series/RRPONTSYD", "url": "https://fred.stlouisfed.org/graph/fredgraph.csv?id=RRPONTSYD"},

    # Money, rates, credit, inflation, labor.
    "M2SL":         {"label": "M2 Money Stock", "transform": "none", "unit_raw": "Billions of Dollars", "app_unit": "Billion USD", "frequency": "Monthly", "source": "FRED / Board of Governors H.6", "verified_url": "https://fred.stlouisfed.org/series/M2SL", "url": "https://fred.stlouisfed.org/graph/fredgraph.csv?id=M2SL"},
    "TB3MS":        {"label": "3M T-Bill Rate", "transform": "/100", "unit_raw": "Percent", "app_unit": "Decimal rate", "frequency": "Monthly", "source": "FRED / Board of Governors H.15", "verified_url": "https://fred.stlouisfed.org/series/TB3MS", "url": "https://fred.stlouisfed.org/graph/fredgraph.csv?id=TB3MS"},
    "DGS10":        {"label": "10Y Treasury Yield", "transform": "none", "unit_raw": "Percent", "app_unit": "Percent", "frequency": "Daily", "source": "FRED / Board of Governors H.15", "verified_url": "https://fred.stlouisfed.org/series/DGS10", "url": "https://fred.stlouisfed.org/graph/fredgraph.csv?id=DGS10"},
    "DGS2":         {"label": "2Y Treasury Yield", "transform": "none", "unit_raw": "Percent", "app_unit": "Percent", "frequency": "Daily", "source": "FRED / Board of Governors H.15", "verified_url": "https://fred.stlouisfed.org/series/DGS2", "url": "https://fred.stlouisfed.org/graph/fredgraph.csv?id=DGS2"},
    "T10Y2Y":       {"label": "10Y-2Y Yield Spread", "transform": "none", "unit_raw": "Percent", "app_unit": "Percent", "frequency": "Daily", "source": "FRED / St. Louis Fed, based on Treasury data", "verified_url": "https://fred.stlouisfed.org/series/T10Y2Y", "url": "https://fred.stlouisfed.org/graph/fredgraph.csv?id=T10Y2Y"},
    "BAMLH0A0HYM2": {"label": "HY Credit Spread", "transform": "none", "unit_raw": "Percent", "app_unit": "Percent", "frequency": "Daily close", "source": "FRED / ICE BofA", "verified_url": "https://fred.stlouisfed.org/series/BAMLH0A0HYM2", "url": "https://fred.stlouisfed.org/graph/fredgraph.csv?id=BAMLH0A0HYM2"},
    "NFCI":         {"label": "Chicago Fed NFCI", "transform": "none", "unit_raw": "Index", "app_unit": "Index", "frequency": "Weekly, ending Friday", "source": "FRED / Chicago Fed", "verified_url": "https://fred.stlouisfed.org/series/NFCI", "url": "https://fred.stlouisfed.org/graph/fredgraph.csv?id=NFCI"},
    "CPIAUCSL":     {"label": "CPI-U All Items", "transform": "none", "unit_raw": "Index 1982-1984=100", "app_unit": "Index", "frequency": "Monthly", "source": "FRED / BLS", "verified_url": "https://fred.stlouisfed.org/series/CPIAUCSL", "url": "https://fred.stlouisfed.org/graph/fredgraph.csv?id=CPIAUCSL"},
    "UNRATE":       {"label": "Unemployment Rate", "transform": "none", "unit_raw": "Percent", "app_unit": "Percent", "frequency": "Monthly", "source": "FRED / BLS", "verified_url": "https://fred.stlouisfed.org/series/UNRATE", "url": "https://fred.stlouisfed.org/graph/fredgraph.csv?id=UNRATE"},

    # GDP and Buffett-indicator proxy.
    "GDP":          {"label": "Nominal GDP", "transform": "none", "unit_raw": "Billions of Dollars, SAAR", "app_unit": "Billion USD", "frequency": "Quarterly", "source": "FRED / BEA", "verified_url": "https://fred.stlouisfed.org/series/GDP", "url": "https://fred.stlouisfed.org/graph/fredgraph.csv?id=GDP"},
    "GDPC1":        {"label": "Real GDP", "transform": "none", "unit_raw": "Billions of chained 2017 dollars, SAAR", "app_unit": "Billion chained USD", "frequency": "Quarterly", "source": "FRED / BEA", "verified_url": "https://fred.stlouisfed.org/series/GDPC1", "url": "https://fred.stlouisfed.org/graph/fredgraph.csv?id=GDPC1"},
    "NCBEILQ027S":  {"label": "Nonfinancial Corporate Equities", "transform": "/1000", "unit_raw": "Millions of U.S. Dollars", "app_unit": "Billion USD", "frequency": "Quarterly, end of period", "source": "FRED / Financial Accounts", "verified_url": "https://fred.stlouisfed.org/series/NCBEILQ027S", "url": "https://fred.stlouisfed.org/graph/fredgraph.csv?id=NCBEILQ027S"},
}


# ── 지정학 뉴스 레이더 설정 ──────────────────────────────────
# Google News RSS는 무료로 접근 가능한 공개 RSS를 사용합니다. 뉴스 원문 전문이 아니라
# 제목/출처/시간/링크 중심으로 수집하고, LLM에는 요약 가능한 짧은 맥락만 전달합니다.
GEO_NEWS_QUERIES: Dict[str, str] = {
    "중동·유가": "Middle East OR Israel OR Iran OR Gaza OR Hezbollah OR Strait of Hormuz oil market",
    "러시아·우크라이나": "Russia Ukraine war sanctions energy market",
    "중국·대만": "China Taiwan Strait military exercise semiconductor market",
    "한반도": "North Korea missile South Korea geopolitical risk market",
    "홍해·해상운송": "Red Sea Houthi shipping attack Suez oil freight",
    "제재·공급망": "sanctions export controls supply chain chips energy",
    "사이버·인프라": "cyberattack critical infrastructure financial markets",
}

GEO_RISK_KEYWORDS_HIGH = [
    "war", "invasion", "missile", "airstrike", "attack", "escalation", "nuclear",
    "sanction", "blockade", "strait of hormuz", "taiwan strait", "red sea", "houthi",
    "oil facility", "mobilization", "military drill", "cyberattack", "terror",
    "전쟁", "침공", "미사일", "공습", "공격", "확전", "핵", "제재", "봉쇄",
    "호르무즈", "대만해협", "홍해", "후티", "사이버공격", "테러",
]

GEO_RISK_KEYWORDS_MED = [
    "tension", "threat", "warning", "troops", "drone", "conflict", "ceasefire",
    "tariff", "export control", "supply disruption", "shipping", "oil prices",
    "긴장", "위협", "경고", "병력", "드론", "분쟁", "휴전", "관세", "수출통제",
    "공급 차질", "해운", "유가",
]

RISK_LEVEL_ORDER = {"Low": 0, "Medium": 1, "High": 2}
RISK_LEVEL_KO = {"Low": "낮음", "Medium": "보통", "High": "높음"}

SAVETICKER_BASE_URLS = [
    "https://saveticker.com/news",
    "https://www.saveticker.com/news",
]

SAVETICKER_DISCOVERY_TERMS = [
    "iran", "israel", "hormuz", "red sea", "houthi",
    "ukraine", "russia", "taiwan", "china", "north korea",
    "sanctions", "oil", "war", "missile",
]


# ============================================================
# 2. 유틸리티
# ============================================================

def safe_zscore(s: pd.Series) -> pd.Series:
    s = pd.to_numeric(s, errors="coerce")
    std = s.std(ddof=0)
    if pd.isna(std) or std == 0:
        return pd.Series(np.zeros(len(s)), index=s.index)
    return (s - s.mean()) / std


def pct_n(s: pd.Series, n: int) -> float:
    s = pd.to_numeric(s, errors="coerce").dropna()
    if len(s) <= n or s.iloc[-n] == 0:
        return np.nan
    return float(s.iloc[-1] / s.iloc[-n] - 1.0)


def ann_vol(r: pd.Series, window: int = None) -> float:
    r = pd.to_numeric(r, errors="coerce").dropna()
    if window:
        r = r.tail(window)
    return float(r.std() * np.sqrt(252)) if len(r) >= 5 else np.nan


def max_dd(price: pd.Series, w: int = 126) -> float:
    s = pd.to_numeric(price, errors="coerce").dropna().tail(w)
    return float((s / s.cummax() - 1).min()) if len(s) >= 2 else np.nan


def get_val(df: pd.DataFrame, col: str) -> float:
    if col not in df.columns:
        return np.nan
    s = df[col].dropna()
    return float(s.iloc[-1]) if not s.empty else np.nan


def get_delta(df: pd.DataFrame, col: str, n: int = 21) -> float:
    if col not in df.columns:
        return np.nan
    s = df[col].dropna()
    if len(s) < n:
        return np.nan
    return float(s.iloc[-1] - s.iloc[-n])


def pct_change_by_calendar(series: pd.Series, periods: int, freq: str = "ME") -> pd.Series:
    """Calculate calendar-aware pct change for macro series, then map back to original dates."""
    s = pd.to_numeric(series, errors="coerce").dropna().sort_index()
    if s.empty:
        return pd.Series(index=series.index, dtype=float)
    sampled = s.resample(freq).last().dropna()
    changed = sampled.pct_change(periods) * 100.0
    return changed.reindex(series.index, method="ffill")


def build_indicator_audit_table(macro: pd.DataFrame, buffett_info: dict) -> pd.DataFrame:
    """Create a human-readable audit table showing official source, unit, latest value, and transformation."""
    rows = []
    for sid, meta in FRED_REGISTRY.items():
        if sid in macro.columns:
            s = macro[sid].dropna()
            latest_date = str(s.index[-1].date()) if not s.empty else ""
            latest_val = float(s.iloc[-1]) if not s.empty else np.nan
        else:
            latest_date, latest_val = "", np.nan
        rows.append({
            "지표ID": sid,
            "지표명": meta.get("label", sid),
            "공식/원천 출처": meta.get("source", ""),
            "원자료 단위": meta.get("unit_raw", ""),
            "앱 내부 단위": meta.get("app_unit", ""),
            "빈도": meta.get("frequency", ""),
            "앱 변환": meta.get("transform", "none"),
            "최신일": latest_date,
            "최신값(앱 단위)": latest_val,
            "검증 링크": meta.get("verified_url", meta.get("url", "")),
        })

    if buffett_info:
        rows.append({
            "지표ID": "Buffett",
            "지표명": "Buffett Indicator proxy",
            "공식/원천 출처": "FRED NCBEILQ027S / FRED GDP",
            "원자료 단위": "Equity: millions USD; GDP: billions USD",
            "앱 내부 단위": "ratio",
            "빈도": "Quarterly / delayed proxy",
            "앱 변환": "NCBEILQ027S/1000 ÷ GDP",
            "최신일": buffett_info.get("date", ""),
            "최신값(앱 단위)": buffett_info.get("ratio", np.nan),
            "검증 링크": "https://fred.stlouisfed.org/series/NCBEILQ027S | https://fred.stlouisfed.org/series/GDP",
        })
    return pd.DataFrame(rows)


# ============================================================
# 3. 데이터 로더
# ============================================================

@st.cache_data(ttl=3600, show_spinner=False)
def load_fred(series_id: str) -> pd.Series:
    meta = FRED_REGISTRY.get(series_id, {})
    url = meta.get("url", f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}")
    try:
        df = pd.read_csv(url)
        df.columns = [c.strip() for c in df.columns]
        # 날짜 컬럼 찾기
        date_col = next(
            (c for c in df.columns if "date" in c.lower()),
            df.columns[0]
        )
        # 값 컬럼 찾기
        val_cols = [c for c in df.columns if c != date_col]
        if not val_cols:
            return pd.Series(dtype=float, name=series_id)
        val_col = val_cols[0]

        df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
        df[val_col] = pd.to_numeric(df[val_col].replace(".", np.nan), errors="coerce")
        s = df.dropna(subset=[date_col, val_col]).set_index(date_col)[val_col].sort_index()
        s.index.name = "DATE"

        transform = meta.get("transform", "none")
        if transform == "/1000":
            s = s / 1000
        elif transform == "/100":
            s = s / 100

        return s.rename(series_id)
    except Exception as e:
        st.warning(f"FRED {series_id} 로드 실패: {e}")
        return pd.Series(dtype=float, name=series_id)


@st.cache_data(ttl=1800, show_spinner=False)
def fetch_prices(tickers: List[str], period: str = "1y") -> Tuple[pd.DataFrame, pd.DataFrame]:
    if not tickers:
        return pd.DataFrame(), pd.DataFrame()
    try:
        raw = yf.download(
            tickers, period=period,
            auto_adjust=True, progress=False, threads=True
        )
        if raw.empty:
            return pd.DataFrame(), pd.DataFrame()

        def extract(field):
            if isinstance(raw.columns, pd.MultiIndex):
                if field in raw.columns.get_level_values(0):
                    return raw[field].copy()
            else:
                if field in raw.columns:
                    return raw[[field]].copy()
            return pd.DataFrame()

        close = extract("Close")
        volume = extract("Volume")
        if isinstance(close, pd.DataFrame):
            close = close.ffill()
        if isinstance(volume, pd.DataFrame):
            volume = volume.ffill()
        return close, volume
    except Exception:
        return pd.DataFrame(), pd.DataFrame()


@st.cache_data(ttl=7200, show_spinner=False)
def fetch_fear_greed() -> dict:
    try:
        r = requests.get(
            "https://production.dataviz.cnn.io/index/fearandgreed/graphdata",
            timeout=10,
            headers={"User-Agent": "Mozilla/5.0"},
        )
        data = r.json()
        cur = data["fear_and_greed"]
        return {
            "score": float(cur["score"]),
            "rating": cur["rating"],
            "prev_close": float(cur.get("previous_close", cur["score"])),
            "prev_week": float(cur.get("previous_1_week", cur["score"])),
            "prev_month": float(cur.get("previous_1_month", cur["score"])),
        }
    except Exception:
        return {"score": 50, "rating": "N/A", "prev_close": 50, "prev_week": 50, "prev_month": 50}


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_crypto_dom() -> dict:
    if not HAS_COINGECKO:
        return {}
    try:
        data = cg.get_global()
        return {
            "btc": data["market_cap_percentage"].get("btc", 0),
            "eth": data["market_cap_percentage"].get("eth", 0),
            "total_mc": data["total_market_cap"].get("usd", 0),
            "mc_chg_24h": data.get("market_cap_change_percentage_24h_usd", 0),
        }
    except Exception:
        return {}


@st.cache_data(ttl=86400, show_spinner=False)
def fetch_buffett() -> dict:
    """
    Buffett Indicator = U.S. equity market value / nominal GDP.

    IMPORTANT FIX:
    The previous version used Yahoo ^W5000 as if it were total market capitalization.
    ^W5000 is an index level, not dollar market cap, so it must not be divided by GDP.

    This version uses FRED Flow of Funds proxy:
    - NCBEILQ027S: Nonfinancial Corporate Business; Corporate Equities; Liability, Level
                   units = millions of U.S. dollars
    - GDP: nominal Gross Domestic Product
           units = billions of dollars, SAAR

    App internal unit: billion USD.
    """
    try:
        equity_bn = load_fred("NCBEILQ027S")   # app unit = billion USD via FRED_REGISTRY transform
        gdp_bn = load_fred("GDP")              # app unit = billion USD, quarterly SAAR

        if equity_bn.empty or gdp_bn.empty:
            return {}

        df = pd.concat(
            [equity_bn.rename("EquityMarketValue_Bn"), gdp_bn.rename("GDP_Bn")],
            axis=1,
        ).sort_index().ffill().dropna()

        if df.empty:
            return {}

        latest = df.iloc[-1]
        ratio = float(latest["EquityMarketValue_Bn"] / latest["GDP_Bn"]) if latest["GDP_Bn"] > 0 else np.nan

        # These are heuristic bands, not trading rules.
        if ratio >= 2.00:
            val = "극단적 고평가 구간 가능성"
        elif ratio >= 1.50:
            val = "크게 고평가"
        elif ratio >= 1.20:
            val = "다소 고평가"
        elif ratio >= 0.90:
            val = "중립/적정권"
        elif ratio >= 0.70:
            val = "다소 저평가"
        else:
            val = "크게 저평가"

        return {
            "ratio": ratio,
            "valuation": val,
            "equity_bn": float(latest["EquityMarketValue_Bn"]),
            "gdp_bn": float(latest["GDP_Bn"]),
            "date": str(df.index[-1].date()),
            "method": "FRED NCBEILQ027S / GDP",
            "note": "Flow of Funds 기반 근사치. 실시간 시가총액이 아니라 분기 자료입니다.",
        }
    except Exception as e:
        return {"error": str(e)}


@st.cache_data(ttl=3600, show_spinner=False)
def build_macro() -> pd.DataFrame:
    series_dict = {}
    for sid in FRED_REGISTRY:
        s = load_fred(sid)
        if not s.empty:
            series_dict[sid] = s

    if not series_dict:
        st.error("FRED 데이터를 불러오지 못했습니다. FRED API 키와 네트워크를 확인하세요.")
        st.stop()

    macro = pd.concat(series_dict.values(), axis=1).sort_index().ffill().dropna(how="all").tail(1500)

    # 순유동성 계산
    # WALCL and WDTGAL are both Wednesday-level series; WTREGEN is kept as an audit/fallback week-average TGA.
    tga_col = "WDTGAL" if "WDTGAL" in macro.columns else ("WTREGEN" if "WTREGEN" in macro.columns else None)
    if tga_col:
        macro["TGA"] = macro[tga_col]
    if all(c in macro.columns for c in ["WALCL", "TGA", "RRPONTSYD"]):
        macro["Net_Liq"] = macro["WALCL"] - macro["TGA"] - macro["RRPONTSYD"]
        macro["Net_Liq_1W"]  = macro["Net_Liq"].diff(5)
        macro["Net_Liq_1M"]  = macro["Net_Liq"].diff(21)
        macro["Net_Liq_MA20"] = macro["Net_Liq"].rolling(20).mean()
        macro["Net_Liq_MA60"] = macro["Net_Liq"].rolling(60).mean()

    if "M2SL" in macro.columns:
        macro["M2_YoY"] = pct_change_by_calendar(macro["M2SL"], 12, "ME")

    if "CPIAUCSL" in macro.columns:
        macro["CPI_YoY"] = pct_change_by_calendar(macro["CPIAUCSL"], 12, "ME")

    if "BAMLH0A0HYM2" in macro.columns:
        macro["HY_1M_Chg"] = macro["BAMLH0A0HYM2"].diff(21)

    if "DGS10" in macro.columns:
        macro["DGS10_1M_Chg"] = macro["DGS10"].diff(21)

    if "NFCI" in macro.columns:
        macro["NFCI_1M_Chg"] = macro["NFCI"].diff(4)

    return macro


# ============================================================
# 4. 레짐 분류
# ============================================================

def classify_regime(macro: pd.DataFrame, vix: float) -> Dict:
    if macro.empty:
        return {"master": "Unknown", "score": 0}

    def g(col):
        return get_val(macro, col)

    net_liq     = g("Net_Liq")
    net_liq_ma  = g("Net_Liq_MA20")
    net_liq_1m  = g("Net_Liq_1M")
    hy          = g("BAMLH0A0HYM2")
    hy_1m       = g("HY_1M_Chg")
    nfci        = g("NFCI")
    curve       = g("T10Y2Y")
    dgs10_1m    = g("DGS10_1M_Chg")
    cpi_yoy     = g("CPI_YoY")
    m2_yoy      = g("M2_YoY")
    unrate      = g("UNRATE")

    liq_ok  = pd.notna(net_liq) and pd.notna(net_liq_ma)
    liquidity = "Expanding" if (liq_ok and net_liq > net_liq_ma and net_liq_1m >= 0) else "Contracting"
    vol_reg = "High Vol" if vix >= 30 else ("Elevated" if vix >= 20 else "Calm")
    credit  = "Stress Rising" if (pd.notna(hy_1m) and hy_1m > 0) else "Stress Easing"
    fin     = "Tight" if (pd.notna(nfci) and nfci > 0) else "Loose"
    curve_r = "Inverted" if (pd.notna(curve) and curve < 0) else "Normal"
    rates   = "Rising" if (pd.notna(dgs10_1m) and dgs10_1m > 0.1) else "Falling/Stable"
    infl    = "High" if pd.notna(cpi_yoy) and cpi_yoy > 4 else ("Moderate" if pd.notna(cpi_yoy) and cpi_yoy > 2 else "Low")
    m2_g    = "Expanding" if pd.notna(m2_yoy) and m2_yoy > 5 else ("Contracting" if pd.notna(m2_yoy) and m2_yoy < 0 else "Stable")

    score = 0.0
    score += 1.5 if liquidity == "Expanding" else -1.5
    score += 1.0 if vol_reg == "Calm" else (-1.5 if vol_reg == "High Vol" else -0.5)
    score += 1.0 if credit == "Stress Easing" else -1.0
    score += 0.5 if fin == "Loose" else -0.5
    score += 0.5 if curve_r == "Normal" else -0.5
    score += 0.5 if m2_g == "Expanding" else (-0.3 if m2_g == "Contracting" else 0)
    if infl == "High":
        score -= 0.5

    if score >= 2.5:
        master = "강한 Risk-On"
    elif score >= 1.0:
        master = "Risk-On"
    elif score <= -2.5:
        master = "강한 Risk-Off"
    elif score <= -1.0:
        master = "Risk-Off"
    else:
        master = "Mixed/Transition"

    if "Risk-On" in master:
        preferred = "성장주·기술주·경기민감섹터·크립토"
        avoid = "장기채·달러·방어주"
    elif "Risk-Off" in master:
        preferred = "금·달러·단기채·방어주(필수소비재·헬스케어·유틸리티)"
        avoid = "성장주·크립토·고위험채권"
    elif infl == "High":
        preferred = "실물자산·에너지·금·원자재"
        avoid = "장기채·고밸류에이션 성장주"
    else:
        preferred = "분산 포트폴리오"
        avoid = "과도한 단일 자산 집중"

    return {
        "master": master, "score": round(score, 2),
        "liquidity": liquidity, "vol": vol_reg, "credit": credit,
        "fin": fin, "curve": curve_r, "rates": rates,
        "inflation": infl, "m2": m2_g,
        "preferred": preferred, "avoid": avoid,
        "net_liq": net_liq, "net_liq_1m": net_liq_1m,
        "hy": hy, "hy_1m": hy_1m, "nfci": nfci,
        "curve_val": curve, "dgs10": g("DGS10"), "dgs2": g("DGS2"),
        "cpi_yoy": cpi_yoy, "m2_yoy": m2_yoy, "unrate": unrate,
    }


# ============================================================
# 5. 섹터 스코어링
# ============================================================

@dataclass
class ScoreConfig:
    rs_1m: float = 0.30
    rs_3m: float = 0.20
    volume: float = 0.12
    trend: float = 0.16
    low_vol: float = 0.10
    drawdown: float = 0.06
    macro_fit: float = 0.06
    valuation: float = 0.04
    geo_news: float = 0.04


def calc_macro_fit(sector: str, regime: Dict) -> float:
    score = 0.0
    master = regime.get("master", "")
    liq    = regime.get("liquidity", "")
    vol    = regime.get("vol", "")
    credit = regime.get("credit", "")
    rates  = regime.get("rates", "")
    infl   = regime.get("inflation", "")

    offensive   = {"Technology","Communication Services","Consumer Discretionary","Industrials","Materials","Financials"}
    defensive   = {"Utilities","Consumer Staples","Health Care"}
    rate_sens   = {"Real Estate","Utilities","Technology"}
    infl_ben    = {"Energy","Materials"}

    if "Risk-On"  in master and sector in offensive:  score += 0.70
    if "Risk-Off" in master and sector in defensive:  score += 0.90
    if "Risk-Off" in master and sector in {"Technology","Consumer Discretionary"}: score -= 0.50
    if liq == "Expanding" and sector in {"Technology","Communication Services"}: score += 0.35
    if liq == "Contracting" and sector in defensive:  score += 0.35
    if vol == "High Vol" and sector in defensive:     score += 0.45
    if vol == "High Vol" and sector in {"Technology","Consumer Discretionary"}: score -= 0.30
    if credit == "Stress Rising" and sector in {"Consumer Staples","Health Care","Utilities"}: score += 0.35
    if credit == "Stress Rising" and sector in {"Consumer Discretionary","Financials","Real Estate"}: score -= 0.35
    if rates == "Rising" and sector in {"Financials","Energy"}: score += 0.25
    if rates == "Rising" and sector in rate_sens:     score -= 0.30
    if infl == "High" and sector in infl_ben:         score += 0.40
    if infl == "High" and sector in {"Technology","Real Estate"}: score -= 0.30

    return float(score)


def calc_geo_news_fit(sector: str, geo_summary: Optional[Dict]) -> float:
    """뉴스 기반 지정학 리스크가 섹터에 미치는 방향성 점수.
    공식 투자 규칙이 아니라, 뉴스 리스크를 MacroFit에 연결하기 위한 보조 휴리스틱입니다.
    """
    if not geo_summary:
        return 0.0
    level = str(geo_summary.get("level", "Low"))
    themes = str(geo_summary.get("top_themes", "")).lower()
    if level == "Low":
        return 0.0

    intensity = 1.0 if level == "High" else 0.5
    score = 0.0

    defensive = {"Utilities", "Consumer Staples", "Health Care"}
    growth_sensitive = {"Technology", "Consumer Discretionary", "Communication Services"}

    # 중동/호르무즈/홍해/유가 리스크: 에너지·금·원자재 방어성 우위, 성장주 비용 부담
    if any(k in themes for k in ["중동", "유가", "홍해", "해상", "hormuz", "red sea", "oil"]):
        if sector == "Energy":
            score += 0.55 * intensity
        if sector == "Materials":
            score += 0.20 * intensity
        if sector in growth_sensitive:
            score -= 0.25 * intensity

    # 중국/대만 리스크: 반도체·기술주 공급망 리스크, 방어주 선호
    if any(k in themes for k in ["중국", "대만", "taiwan", "china"]):
        if sector == "Technology":
            score -= 0.45 * intensity
        if sector == "Industrials":
            score -= 0.15 * intensity
        if sector in defensive:
            score += 0.20 * intensity

    # 러시아/우크라이나·제재: 에너지/소재 일부 방어, 금융/경기민감 부담
    if any(k in themes for k in ["러시아", "우크라이나", "제재", "russia", "ukraine", "sanction"]):
        if sector in {"Energy", "Materials"}:
            score += 0.25 * intensity
        if sector in {"Financials", "Industrials", "Consumer Discretionary"}:
            score -= 0.15 * intensity

    # 리스크가 높으면 전반적으로 방어 섹터 가산
    if level == "High" and sector in defensive:
        score += 0.25
    return float(score)


def score_sectors(
    close: pd.DataFrame,
    volume: pd.DataFrame,
    regime: Dict,
    cfg: ScoreConfig,
    sector_pe: Optional[Dict[str, float]] = None,
    geo_summary: Optional[Dict] = None,
) -> pd.DataFrame:
    spy = close.get("SPY") if "SPY" in close.columns else None
    if spy is None or spy.dropna().empty:
        return pd.DataFrame()

    rows = []
    for sector, etf in SECTOR_ETFS.items():
        if etf not in close.columns:
            continue
        price = close[etf].dropna()
        if len(price) < 80:
            continue
        ret = price.pct_change().dropna()
        spy_a = spy.reindex(price.index).ffill().dropna()
        common = price.index.intersection(spy_a.index)
        price, spy_p = price.reindex(common).dropna(), spy_a.reindex(common).dropna()
        if len(price) < 80:
            continue

        rs1m = pct_n(price, 21)
        spy1m = pct_n(spy_p, 21)
        rs3m = pct_n(price, 63)
        spy3m = pct_n(spy_p, 63)
        rs1m_v = (rs1m - spy1m) if (pd.notna(rs1m) and pd.notna(spy1m)) else np.nan
        rs3m_v = (rs3m - spy3m) if (pd.notna(rs3m) and pd.notna(spy3m)) else np.nan

        vol_surge = np.nan
        if etf in volume.columns:
            v = volume[etf].dropna()
            if len(v) >= 21 and v.iloc[-21:-1].mean() > 0:
                vol_surge = float(v.iloc[-1] / v.iloc[-21:-1].mean())

        ma20 = price.rolling(20).mean().iloc[-1]
        ma50 = price.rolling(50).mean().iloc[-1]
        trend = 0.0
        if pd.notna(ma20) and pd.notna(ma50) and ma50 > 0:
            trend = float((price.iloc[-1] / ma50 - 1) + (0.05 if ma20 > ma50 else -0.05))

        rows.append({
            "Sector": sector, "ETF": etf,
            "Last": float(price.iloc[-1]),
            "1W": pct_n(price, 5), "1M": pct_n(price, 21),
            "3M": pct_n(price, 63), "6M": pct_n(price, 126),
            "RS_1M": rs1m_v, "RS_3M": rs3m_v,
            "VolSurge": vol_surge, "Trend": trend,
            "Vol20": ann_vol(ret, 20), "MDD126": max_dd(price, 126),
            "MacroFit": calc_macro_fit(sector, regime),
            "PE": float((sector_pe or {}).get(sector, np.nan)),
            "PEPenalty": pe_penalty_score((sector_pe or {}).get(sector, np.nan)),
            "GeoNewsFit": calc_geo_news_fit(sector, geo_summary),
        })

    df = pd.DataFrame(rows)
    if df.empty:
        return df

    df["Z_RS1M"]    = safe_zscore(df["RS_1M"])
    df["Z_RS3M"]    = safe_zscore(df["RS_3M"])
    df["Z_Vol"]     = safe_zscore(df["VolSurge"])
    df["Z_Trend"]   = safe_zscore(df["Trend"])
    df["Z_LowVol"]  = safe_zscore(-df["Vol20"])
    df["Z_DD"]      = safe_zscore(df["MDD126"])
    df["Z_MacroFit"]= safe_zscore(df["MacroFit"])
    # PEPenalty는 이미 음수 방향으로 설계되어 있어 그대로 반영합니다.
    # GeoNewsFit은 뉴스 리스크가 특정 섹터에 유리/불리하게 작용하는 보조 점수입니다.
    df["Z_GeoNewsFit"] = safe_zscore(df["GeoNewsFit"])

    df["Score"] = (
        cfg.rs_1m    * df["Z_RS1M"]  +
        cfg.rs_3m    * df["Z_RS3M"]  +
        cfg.volume   * df["Z_Vol"]   +
        cfg.trend    * df["Z_Trend"] +
        cfg.low_vol  * df["Z_LowVol"]+
        cfg.drawdown * df["Z_DD"]    +
        cfg.macro_fit* df["Z_MacroFit"] +
        cfg.valuation* df["PEPenalty"] +
        cfg.geo_news * df["Z_GeoNewsFit"]
    )
    return df.sort_values("Score", ascending=False).reset_index(drop=True)


def score_stocks(
    close: pd.DataFrame,
    volume: pd.DataFrame,
    selected_sectors: List[str],
) -> pd.DataFrame:
    universe = sorted(set(t for s in selected_sectors for t in SECTOR_STOCKS.get(s, [])))
    stock_sector = {t: s for s, tl in SECTOR_STOCKS.items() for t in tl}
    rows = []
    for t in universe:
        if t not in close.columns:
            continue
        price = close[t].dropna()
        if len(price) < 80:
            continue
        ret = price.pct_change().dropna()
        vol_surge = np.nan
        if t in volume.columns:
            v = volume[t].dropna()
            if len(v) >= 21 and v.iloc[-21:-1].mean() > 0:
                vol_surge = float(v.iloc[-1] / v.iloc[-21:-1].mean())
        ma20 = price.rolling(20).mean().iloc[-1]
        ma50 = price.rolling(50).mean().iloc[-1]
        trend = 0.0
        if pd.notna(ma20) and pd.notna(ma50) and ma50 > 0:
            trend = float((price.iloc[-1] / ma50 - 1) + (0.05 if ma20 > ma50 else -0.05))
        rows.append({
            "Ticker": t, "Sector": stock_sector.get(t, "Unknown"),
            "Last": float(price.iloc[-1]),
            "1W": pct_n(price, 5), "1M": pct_n(price, 21), "3M": pct_n(price, 63),
            "VolSurge": vol_surge, "Trend": trend,
            "Vol20": ann_vol(ret, 20), "MDD126": max_dd(price, 126),
        })
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    for col in ["1M", "3M", "VolSurge", "Trend"]:
        df[f"Z_{col}"] = safe_zscore(df[col])
    df["Z_LowVol"] = safe_zscore(-df["Vol20"])
    df["Z_MDD"]    = safe_zscore(df["MDD126"])
    df["Score"] = (
        0.30 * df["Z_1M"]     + 0.20 * df["Z_3M"] +
        0.15 * df["Z_VolSurge"] + 0.18 * df["Z_Trend"] +
        0.10 * df["Z_LowVol"] + 0.07 * df["Z_MDD"]
    )
    return df.sort_values("Score", ascending=False).reset_index(drop=True)


# ============================================================
# 6. MPT 최적화 (벡터화)
# ============================================================

def optimize_mpt(
    price_df: pd.DataFrame,
    assets: List[str],
    rf: float,
    cash_w: float,
    max_asset: float,
    max_sector: float,
    a2s: Dict[str, str],
    n_sim: int = 8000,
) -> Tuple[Dict[str, float], pd.DataFrame]:
    """Constrained random-search MPT optimizer.

    v16 change:
    - max_asset: single asset cap on total portfolio weight.
    - max_sector: sector exposure cap on total portfolio weight.

    The random weights are generated over risky assets and later multiplied by
    invest=(1-cash_w). Therefore the cap inside the risky sleeve is adjusted by invest.
    """
    assets = [a for a in assets if a in price_df.columns]
    if not assets:
        return {"CASH": 1.0}, pd.DataFrame()

    prices = price_df[assets].dropna(how="all").ffill().dropna()
    rets = prices.pct_change().dropna()
    if len(rets) < 30:
        w = min(max_asset, (1 - cash_w) / max(len(assets), 1))
        base = {a: w for a in assets}
        scale = (1 - cash_w) / sum(base.values()) if sum(base.values()) > 0 else 0
        return {**{a: float(v * scale) for a, v in base.items()}, "CASH": cash_w}, pd.DataFrame()

    mu  = rets.mean().values * 252
    cov = rets.cov().values  * 252
    n   = len(assets)
    invest = max(1 - cash_w, 1e-9)

    # Total-portfolio asset cap converted to risky-sleeve cap.
    sleeve_asset_cap = min(1.0, max_asset / invest)

    rng    = np.random.default_rng(42)
    raw_w  = rng.random((n_sim, n))
    raw_w  = raw_w / raw_w.sum(axis=1, keepdims=True)
    raw_w  = np.minimum(raw_w, sleeve_asset_cap)
    raw_w  = raw_w / raw_w.sum(axis=1, keepdims=True)

    # Sector-cap validation. If the requested total portfolio cap is mathematically impossible
    # given the number of available sectors and the risky sleeve size, relax it to the
    # minimum feasible cap and keep a note in cloud.attrs.
    sectors = [a2s.get(a, ETF_TO_SECTOR.get(a, a)) for a in assets]
    unique_sectors = sorted(set(sectors))
    min_feasible_total_sector_cap = invest / max(len(unique_sectors), 1)
    effective_max_sector = max(max_sector, min_feasible_total_sector_cap)
    sleeve_sector_cap = min(1.0, effective_max_sector / invest)
    sector_matrix = np.zeros((n, len(unique_sectors)))
    for i, sec in enumerate(sectors):
        sector_matrix[i, unique_sectors.index(sec)] = 1.0
    sector_exposure = raw_w @ sector_matrix
    valid_mask = (sector_exposure <= sleeve_sector_cap + 1e-9).all(axis=1)

    p_ret = raw_w @ mu
    p_var = np.einsum("ij,jk,ik->i", raw_w, cov, raw_w)
    p_vol = np.sqrt(np.maximum(p_var, 0))
    sharpe = np.where(p_vol > 0, (p_ret - rf) / p_vol, -np.inf)
    sharpe = np.where(valid_mask, sharpe, -np.inf)

    if np.isfinite(sharpe).any():
        best_i = int(np.argmax(sharpe))
        best_w = raw_w[best_i]
        constraint_note = "sector_cap_valid"
    else:
        # Fallback: equal allocation across sectors, equal allocation within selected assets of each sector.
        best_w = np.zeros(n)
        sec_budget = min(sleeve_sector_cap, 1.0 / max(len(unique_sectors), 1))
        for sec in unique_sectors:
            idx = [i for i, s in enumerate(sectors) if s == sec]
            if idx:
                best_w[idx] = sec_budget / len(idx)
        if best_w.sum() <= 0:
            best_w[:] = 1.0 / n
        best_w = np.minimum(best_w, sleeve_asset_cap)
        best_w = best_w / best_w.sum()
        constraint_note = "fallback_equal_sector"

    result = {a: float(best_w[i] * invest) for i, a in enumerate(assets)}
    result["CASH"] = float(cash_w)

    cloud = pd.DataFrame({
        "Volatility": p_vol[:500], "Return": p_ret[:500], "Sharpe": sharpe[:500],
        "ValidSectorCap": valid_mask[:500],
    })
    cloud.attrs["constraint_note"] = constraint_note
    cloud.attrs["valid_ratio"] = float(valid_mask.mean()) if len(valid_mask) else np.nan
    cloud.attrs["requested_max_sector"] = float(max_sector)
    cloud.attrs["effective_max_sector"] = float(effective_max_sector)
    return result, cloud


def calc_cash(vix: float, regime: Dict, geo_risk: str) -> float:
    c = 0.10
    if vix >= 30:   c += 0.20
    elif vix >= 25: c += 0.12
    elif vix >= 20: c += 0.06
    if regime.get("liquidity") == "Contracting": c += 0.08
    if regime.get("credit") == "Stress Rising":  c += 0.08
    if regime.get("fin") == "Tight":             c += 0.05
    if "Risk-Off" in regime.get("master", ""):   c += 0.07
    if geo_risk == "Medium": c += 0.05
    elif geo_risk == "High": c += 0.12
    return float(min(max(c, 0.05), 0.50))


def perf_stats(rets: pd.Series, rf: float = 0.0) -> Dict:
    rets = pd.to_numeric(rets, errors="coerce").dropna()
    if len(rets) < 2:
        return {k: np.nan for k in ["CAGR","Vol","Sharpe","Sortino","MDD","WinRate"]}
    eq   = (1 + rets).cumprod()
    yrs  = max((rets.index[-1] - rets.index[0]).days / 365.25, 1/365.25)
    cagr = eq.iloc[-1] ** (1/yrs) - 1
    vol  = rets.std() * np.sqrt(252)
    exc  = rets - rf / 252
    dv   = rets[rets < 0].std() * np.sqrt(252)
    return {
        "CAGR": cagr, "Vol": vol,
        "Sharpe":  exc.mean() * 252 / vol if vol > 0 else np.nan,
        "Sortino": exc.mean() * 252 / dv  if dv  > 0 else np.nan,
        "MDD": (eq / eq.cummax() - 1).min(),
        "WinRate": (rets > 0).mean(),
    }


# ============================================================
# v16 추가 기능: 포트폴리오 진단 / 신뢰도 / 리스크 기여도
# ============================================================

def portfolio_daily_returns(price_df: pd.DataFrame, weights: Dict[str, float]) -> pd.Series:
    assets = [a for a in weights if a != "CASH" and a in price_df.columns]
    if not assets:
        return pd.Series(dtype=float)
    px = price_df[assets].dropna(how="all").ffill().dropna()
    if px.empty or len(px) < 30:
        return pd.Series(dtype=float)
    rets = px.pct_change().dropna()
    w = pd.Series({a: weights.get(a, 0.0) for a in assets})
    return rets.mul(w, axis=1).sum(axis=1)

def portfolio_diagnostics(price_df: pd.DataFrame, weights: Dict[str, float], benchmark_series: Optional[pd.Series] = None) -> Dict:
    port_ret = portfolio_daily_returns(price_df, weights)
    if port_ret.empty:
        return {"Vol": np.nan, "Beta": np.nan, "MDD": np.nan, "HHI": np.nan, "Corr": pd.DataFrame(), "RiskContrib": pd.DataFrame()}

    vol = float(port_ret.std() * np.sqrt(252))
    eq = (1 + port_ret).cumprod()
    mdd = float((eq / eq.cummax() - 1).min())

    beta = np.nan
    if benchmark_series is not None and not benchmark_series.dropna().empty:
        bench_ret = benchmark_series.reindex(port_ret.index).ffill().pct_change().dropna()
        common = port_ret.index.intersection(bench_ret.index)
        if len(common) > 30 and bench_ret.reindex(common).var() > 0:
            beta = float(np.cov(port_ret.reindex(common), bench_ret.reindex(common))[0, 1] / bench_ret.reindex(common).var())

    risky_weights = pd.Series({k: v for k, v in weights.items() if k != "CASH" and v > 0})
    hhi = float((risky_weights ** 2).sum()) if not risky_weights.empty else np.nan

    assets = [a for a in weights if a != "CASH" and a in price_df.columns]
    corr = pd.DataFrame()
    risk_contrib = pd.DataFrame()
    if len(assets) >= 2:
        rets = price_df[assets].dropna(how="all").ffill().pct_change().dropna()
        corr = rets.corr()
        cov = rets.cov().values * 252
        w = np.array([weights.get(a, 0.0) for a in assets])
        pvar = float(w.T @ cov @ w)
        if pvar > 0:
            marginal = cov @ w
            contrib = w * marginal / pvar
            risk_contrib = pd.DataFrame({
                "자산": assets,
                "비중": w,
                "리스크 기여도": contrib,
            }).sort_values("리스크 기여도", ascending=False)

    return {"Vol": vol, "Beta": beta, "MDD": mdd, "HHI": hhi, "Corr": corr, "RiskContrib": risk_contrib}

def recommendation_confidence_score(
    sector_rank: pd.DataFrame,
    p_weights: Dict[str, float],
    diagnostics: Dict,
    freshness: List[Dict],
    geo_summary: Dict,
) -> Tuple[int, str, List[str]]:
    score = 70
    reasons = []

    if sector_rank.empty:
        score -= 25
        reasons.append("섹터 점수 데이터 부족")
    elif len(sector_rank) < 8:
        score -= 10
        reasons.append("일부 섹터 데이터 누락")

    stale_count = sum(1 for r in freshness if r.get("상태", "").startswith("⚠️")) if freshness else 0
    if stale_count >= 3:
        score -= 15
        reasons.append(f"{stale_count}개 지표 기준일 확인 필요")
    elif stale_count > 0:
        score -= 7
        reasons.append(f"{stale_count}개 지표 지연")

    vol = diagnostics.get("Vol", np.nan)
    beta = diagnostics.get("Beta", np.nan)
    hhi = diagnostics.get("HHI", np.nan)
    if pd.notna(vol) and vol > 0.30:
        score -= 12
        reasons.append("예상 변동성 높음")
    if pd.notna(beta) and beta > 1.25:
        score -= 8
        reasons.append("SPY 대비 베타 높음")
    if pd.notna(hhi) and hhi > 0.25:
        score -= 8
        reasons.append("자산 집중도 높음")

    if geo_summary.get("level") == "High":
        score -= 10
        reasons.append("지정학 뉴스 리스크 High")
    elif geo_summary.get("level") == "Medium":
        score -= 5
        reasons.append("지정학 뉴스 리스크 Medium")

    cash = p_weights.get("CASH", 0.0)
    if cash >= 0.30:
        score += 3
        reasons.append("현금 버퍼 확보")

    score = int(max(0, min(100, score)))
    label = "High" if score >= 75 else ("Medium" if score >= 55 else "Low")
    if not reasons:
        reasons = ["주요 위험 신호 제한적"]
    return score, label, reasons[:6]


# ============================================================
# v16 추가 기능 A: 데이터 기준일 확인 - 지표 빈도별 허용 지연일
# ============================================================

# 단일 7일 기준은 월간/분기 지표에 과도하게 엄격합니다.
# v16에서는 FRED_REGISTRY의 frequency 텍스트를 기반으로 허용 지연일을 다르게 적용합니다.
FRESHNESS_ALLOWED_DAYS = {
    "Daily": 5,
    "Weekly": 14,
    "Monthly": 65,
    "Quarterly": 140,
}
STALE_WARN_DAYS = FRESHNESS_ALLOWED_DAYS["Weekly"]

def allowed_stale_days_for_series(series_id: str) -> int:
    freq = str(FRED_REGISTRY.get(series_id, {}).get("frequency", "")).lower()
    if "daily" in freq:
        return FRESHNESS_ALLOWED_DAYS["Daily"]
    if "weekly" in freq or "week" in freq:
        return FRESHNESS_ALLOWED_DAYS["Weekly"]
    if "monthly" in freq:
        return FRESHNESS_ALLOWED_DAYS["Monthly"]
    if "quarterly" in freq:
        return FRESHNESS_ALLOWED_DAYS["Quarterly"]
    return 30

def check_data_freshness(macro: pd.DataFrame) -> List[Dict]:
    """각 FRED 시리즈의 최신 업데이트 날짜와 지표별 허용 지연 기준을 반환."""
    today = datetime.now().date()
    results = []
    target_ids = [
        "WALCL", "WDTGAL", "WTREGEN", "RRPONTSYD",
        "M2SL", "DGS10", "DGS2", "T10Y2Y", "BAMLH0A0HYM2",
        "NFCI", "CPIAUCSL", "UNRATE", "GDP", "NCBEILQ027S"
    ]
    for sid in target_ids:
        if sid not in macro.columns:
            continue
        s = macro[sid].dropna()
        if s.empty:
            continue
        last_date = s.index[-1].date()
        days_old = (today - last_date).days
        allowed_days = allowed_stale_days_for_series(sid)
        meta = FRED_REGISTRY.get(sid, {})
        results.append({
            "지표": meta.get("label", sid),
            "ID": sid,
            "최신일": str(last_date),
            "지연(일)": days_old,
            "허용 지연(일)": allowed_days,
            "빈도": meta.get("frequency", ""),
            "상태": "⚠️ 확인 필요" if days_old > allowed_days else "✅ 정상",
        })
    return results


# ============================================================
# v15 추가 기능 B: 섹터 PER 밸류에이션
# ============================================================

@st.cache_data(ttl=86400, show_spinner=False)
def fetch_sector_pe() -> Dict[str, float]:
    """각 섹터 ETF의 trailing PER을 수집."""
    pe_map = {}
    for sector, etf in SECTOR_ETFS.items():
        try:
            info = yf.Ticker(etf).info
            pe = info.get("trailingPE") or info.get("forwardPE")
            if pe and isinstance(pe, (int, float)) and 0 < pe < 500:
                pe_map[sector] = float(pe)
        except Exception:
            pass
    return pe_map


def pe_valuation_text(pe: float) -> str:
    if pe <= 0:
        return "N/A"
    if pe < 12:
        return "저평가"
    elif pe < 18:
        return "적정"
    elif pe < 25:
        return "다소 고평가"
    elif pe < 35:
        return "고평가"
    else:
        return "극단적 고평가"


def pe_penalty_score(pe: float) -> float:
    """PER이 높을수록 섹터 스코어 페널티 (-0.0 ~ -0.5)."""
    if pd.isna(pe) or pe <= 0:
        return 0.0
    if pe < 18:
        return 0.0
    elif pe < 25:
        return -0.1
    elif pe < 35:
        return -0.25
    else:
        return -0.5


# ============================================================
# v15 추가 기능 C: 내 포트폴리오 직접 입력 파서
# ============================================================

def parse_my_portfolio(text: str) -> Dict[str, float]:
    """
    '종목:비중%' 형식 텍스트를 파싱.
    예: NVDA:20\nQQQ:15\nCASH:10
    반환: {티커: 비중(0~1)}
    """
    result = {}
    for line in str(text or "").strip().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.replace(",", ":").replace("=", ":").split(":")
        if len(parts) < 2:
            continue
        ticker = parts[0].strip().upper()
        try:
            weight_raw = float(parts[1].strip().replace("%", ""))
            weight = weight_raw / 100 if weight_raw > 1.5 else weight_raw
            if ticker and 0 < weight <= 1.0:
                result[ticker] = weight
        except Exception:
            pass
    # 정규화
    total = sum(result.values())
    if total > 0:
        result = {k: v / total for k, v in result.items()}
    return result


def compare_portfolios(
    my_portfolio: Dict[str, float],
    rec_portfolio: Dict[str, float],
    a2s: Dict[str, str],
) -> pd.DataFrame:
    """내 포트폴리오 vs 추천 포트폴리오 차이 비교표."""
    all_assets = sorted(set(list(my_portfolio.keys()) + list(rec_portfolio.keys())))
    rows = []
    for asset in all_assets:
        my_w = my_portfolio.get(asset, 0.0)
        rec_w = rec_portfolio.get(asset, 0.0)
        diff = rec_w - my_w
        sector = a2s.get(asset, ETF_TO_SECTOR.get(asset, "기타"))
        action = ""
        if diff > 0.02:
            action = f"▲ {diff:+.1%} 늘리기"
        elif diff < -0.02:
            action = f"▼ {diff:+.1%} 줄이기"
        else:
            action = "≈ 유지"
        rows.append({
            "자산": asset,
            "섹터": sector if asset != "CASH" else "현금",
            "내 비중": my_w,
            "추천 비중": rec_w,
            "차이": diff,
            "조정 방향": action,
        })
    df = pd.DataFrame(rows).sort_values("차이", key=abs, ascending=False)
    return df


# ============================================================
# v15 추가 기능 D: 거래비용 반영 백테스트
# ============================================================

# bps = basis points (1bps = 0.01%)
COST_BPS = {
    "US_ETF":    2,    # 미국 ETF: 스프레드 약 2bps (수수료 0)
    "US_STOCK": 2,    # 미국 주식: 수수료 0 + 스프레드
    "KR_STOCK": 33,   # 한국 주식: 수수료 1.5bps + 매도세 18bps + 스프레드 ~5bps ≈ 편도 약 33bps (왕복 66bps)
    "CRYPTO":   10,   # 크립토: 테이커 수수료 약 10bps
}


# ============================================================
# 7. 백테스트
# ============================================================

def run_backtest(
    sector_close: pd.DataFrame,
    start: str,
    top_n: int = 3,
    benchmark: str = "SPY",
    cost_bps: int = 0,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    needed = ALL_SECTOR_ETFS + [benchmark]
    close = sector_close[[c for c in needed if c in sector_close.columns]].dropna(how="all").ffill().dropna()
    if close.empty or benchmark not in close.columns or len(close) < 150:
        return pd.DataFrame(), pd.DataFrame()

    close = close.loc[pd.to_datetime(start):]
    daily = close.pct_change().fillna(0)
    rebal = close.resample("ME").last().index
    actual = []
    for d in rebal:
        idx = close.index[close.index <= d]
        if len(idx) > 0:
            actual.append(idx[-1])
    actual = sorted(set(actual))

    strat = pd.Series(index=close.index, dtype=float)
    logs  = []
    wts   = {e: 0.0 for e in ALL_SECTOR_ETFS}
    prev_wts = {e: 0.0 for e in ALL_SECTOR_ETFS}
    total_cost_paid = 0.0

    for i, dt in enumerate(actual):
        loc = close.index.get_loc(dt)
        if loc < 90:
            continue
        hist = close.iloc[:loc+1]
        spy  = hist[benchmark]
        rows = []
        for etf in ALL_SECTOR_ETFS:
            if etf not in hist.columns:
                continue
            p = hist[etf].dropna()
            if len(p) < 90:
                continue
            rs1m = (pct_n(p,21) or 0) - (pct_n(spy,21) or 0)
            rs3m = (pct_n(p,63) or 0) - (pct_n(spy,63) or 0)
            tr   = 1.0 if p.iloc[-1] > p.rolling(50).mean().iloc[-1] else -1.0
            rows.append({"ETF": etf, "Score": 0.5*rs1m + 0.4*rs3m + 0.1*tr})

        chosen = pd.DataFrame(rows).sort_values("Score", ascending=False).head(top_n)["ETF"].tolist()
        new_wts = {e: (1/top_n if e in chosen else 0.0) for e in ALL_SECTOR_ETFS}

        # 거래비용 계산: 회전율 × 편도 비용
        turnover = sum(abs(new_wts[e] - prev_wts.get(e, 0.0)) for e in ALL_SECTOR_ETFS) / 2
        period_cost = turnover * cost_bps / 10000
        total_cost_paid += period_cost

        prev_wts = new_wts.copy()
        wts = new_wts
        logs.append({
            "날짜": str(dt.date()),
            "보유섹터": ", ".join(chosen),
            "회전율": f"{turnover:.1%}",
            "비용(bps)": round(turnover * cost_bps, 2),
        })

        next_dt = actual[i+1] if i+1 < len(actual) else close.index[-1]
        period  = close.index[(close.index > dt) & (close.index <= next_dt)]
        for j, day in enumerate(period):
            day_ret = sum(
                daily.loc[day, e] * w for e, w in wts.items() if e in daily.columns
            )
            # 비용은 리밸런싱 직후 첫 거래일에 차감
            if j == 0:
                day_ret -= period_cost
            strat.loc[day] = day_ret

    strat = strat.dropna()
    equity = pd.DataFrame({
        "섹터로테이션": (1 + strat).cumprod(),
        benchmark: (1 + daily.loc[strat.index, benchmark]).cumprod(),
    })
    return equity, pd.DataFrame(logs)




# ============================================================
# 8. 지정학 뉴스·티커 뉴스 레이더
# ============================================================

def combine_risk_level(manual_level: str, auto_level: str) -> str:
    """수동 지정학 리스크와 뉴스 기반 자동 리스크 중 더 높은 단계를 사용."""
    manual_level = manual_level if manual_level in RISK_LEVEL_ORDER else "Medium"
    auto_level = auto_level if auto_level in RISK_LEVEL_ORDER else "Low"
    return manual_level if RISK_LEVEL_ORDER[manual_level] >= RISK_LEVEL_ORDER[auto_level] else auto_level


def _parse_pubdate(value) -> Optional[datetime]:
    if not value:
        return None
    try:
        dt = parsedate_to_datetime(str(value))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except Exception:
        try:
            return pd.to_datetime(value, utc=True).to_pydatetime()
        except Exception:
            return None


def _risk_item_score(text: str, published: Optional[datetime] = None) -> Tuple[int, str, str]:
    """뉴스 제목/요약에서 지정학 리스크 점수와 핵심 키워드를 추출."""
    text_l = str(text or "").lower()
    hits_high = [kw for kw in GEO_RISK_KEYWORDS_HIGH if kw.lower() in text_l]
    hits_med = [kw for kw in GEO_RISK_KEYWORDS_MED if kw.lower() in text_l]
    score = min(30, len(hits_high) * 9 + len(hits_med) * 4)

    if published is not None:
        now = datetime.now(timezone.utc)
        age_hours = max((now - published).total_seconds() / 3600, 0)
        if age_hours <= 12:
            score += 6
        elif age_hours <= 24:
            score += 4
        elif age_hours <= 72:
            score += 2

    severity = "High" if score >= 18 else ("Medium" if score >= 8 else "Low")
    keywords = ", ".join((hits_high + hits_med)[:6]) if (hits_high or hits_med) else "-"
    return int(score), severity, keywords


def _classify_geo_theme(text: str) -> str:
    t = str(text or "").lower()
    if any(k in t for k in ["iran", "israel", "gaza", "hezbollah", "hormuz", "middle east", "후티", "이란", "이스라엘", "호르무즈"]):
        return "중동·유가"
    if any(k in t for k in ["russia", "ukraine", "moscow", "kyiv", "러시아", "우크라이나"]):
        return "러시아·우크라이나"
    if any(k in t for k in ["china", "taiwan", "taiwan strait", "중국", "대만"]):
        return "중국·대만"
    if any(k in t for k in ["north korea", "south korea", "missile", "북한", "한국", "미사일"]):
        return "한반도"
    if any(k in t for k in ["red sea", "houthi", "suez", "shipping", "홍해", "해운", "수에즈"]):
        return "홍해·해상운송"
    if any(k in t for k in ["cyber", "hack", "사이버", "해킹"]):
        return "사이버·인프라"
    if any(k in t for k in ["sanction", "tariff", "export control", "제재", "관세", "수출통제"]):
        return "제재·공급망"
    return "기타"


@st.cache_data(ttl=900, show_spinner=False)
def fetch_google_news_rss(query: str, days: int = 2, limit: int = 12) -> pd.DataFrame:
    """Google News RSS 검색 결과를 표준 테이블로 변환."""
    q = f"({query}) when:{int(days)}d"
    url = "https://news.google.com/rss/search?q=" + quote_plus(q) + "&hl=ko&gl=KR&ceid=KR:ko"
    rows = []
    try:
        r = requests.get(url, timeout=12, headers={"User-Agent": "Mozilla/5.0"})
        r.raise_for_status()
        root = ET.fromstring(r.content)
        for item in root.findall(".//item")[:limit]:
            title = item.findtext("title") or ""
            link = item.findtext("link") or ""
            pub_raw = item.findtext("pubDate") or ""
            source_el = item.find("source")
            source = source_el.text if source_el is not None else "Google News"
            published = _parse_pubdate(pub_raw)
            score, severity, keywords = _risk_item_score(title, published)
            rows.append({
                "시간": published.strftime("%Y-%m-%d %H:%M") if published else "",
                "테마": _classify_geo_theme(title),
                "심각도": severity,
                "RiskScore": score,
                "제목": title,
                "출처": source,
                "핵심키워드": keywords,
                "링크": link,
                "Query": query,
            })
    except Exception:
        return pd.DataFrame()
    return pd.DataFrame(rows)


def _normalize_saveticker_url(raw_url: str) -> Optional[str]:
    """SaveTicker 뉴스 상세 URL을 표준화합니다. /news/숫자 또는 /news/해시 형태를 허용합니다."""
    if not raw_url:
        return None
    url = str(raw_url).strip()
    if not url:
        return None
    if url.startswith("/news/"):
        url = "https://saveticker.com" + url
    elif url.startswith("news/"):
        url = "https://saveticker.com/" + url
    if "saveticker.com/news/" not in url and "www.saveticker.com/news/" not in url:
        return None
    url = url.split("#")[0].strip()
    return url


def _extract_saveticker_links_from_html(html: str) -> List[str]:
    """SaveTicker HTML/스크립트 안에 포함된 뉴스 상세 링크를 최대한 추출합니다."""
    if not html:
        return []
    links = set()
    # href="/news/123", escaped JSON 경로, 절대 URL을 모두 처리
    patterns = [
        r'href=["\']([^"\']*/news/[A-Za-z0-9_-]+[^"\']*)["\']',
        r'(https?://(?:www\.)?saveticker\.com/news/[A-Za-z0-9_-]+)',
        r'(?<![A-Za-z0-9_])(/news/[A-Za-z0-9_-]+)',
    ]
    for pat in patterns:
        for m in re.findall(pat, html):
            url = _normalize_saveticker_url(m)
            if url:
                links.add(url)
    return sorted(links)


def _parse_korean_saveticker_time(text: str) -> Optional[datetime]:
    """SaveTicker 상세 페이지의 '2026. 05. 21. 17:15:09' 형태 시간을 파싱합니다."""
    if not text:
        return None
    m = re.search(r'(20\d{2})\.\s*(\d{1,2})\.\s*(\d{1,2})\.\s*(\d{1,2}):(\d{2})(?::(\d{2}))?', str(text))
    if not m:
        return None
    y, mo, d, h, mi, sec = m.groups()
    try:
        # SaveTicker는 한국어 서비스이므로 Asia/Seoul 기준으로 보고 UTC aware로 변환하지 않고 naive 문자열 표시만 사용
        return datetime(int(y), int(mo), int(d), int(h), int(mi), int(sec or 0))
    except Exception:
        return None


def _saveticker_plain_text_from_html(html: str) -> str:
    if HAS_BS4 and BeautifulSoup is not None:
        soup = BeautifulSoup(html, "html.parser")
        for tag in soup(["script", "style", "noscript"]):
            tag.decompose()
        return "\n".join(line.strip() for line in soup.get_text("\n").splitlines() if line.strip())
    return re.sub(r"<[^>]+>", "\n", html)


@st.cache_data(ttl=900, show_spinner=False)
def fetch_saveticker_news_detail(url: str) -> Dict:
    """SaveTicker 상세 뉴스 페이지를 파싱합니다. 실패 시 빈 dict를 반환합니다."""
    url = _normalize_saveticker_url(url)
    if not url:
        return {}
    try:
        r = requests.get(url, timeout=12, headers={"User-Agent": "Mozilla/5.0"})
        r.raise_for_status()
        html = r.text
        text = _saveticker_plain_text_from_html(html)
        lines = [x.strip() for x in text.splitlines() if x.strip()]

        title = ""
        if HAS_BS4 and BeautifulSoup is not None:
            soup = BeautifulSoup(html, "html.parser")
            og = soup.find("meta", property="og:title")
            if og and og.get("content"):
                title = str(og.get("content")).replace(": 세이브티커", "").strip()
            if not title:
                h = soup.find(["h1", "h2", "h3"])
                if h:
                    title = h.get_text(" ", strip=True)
        if not title:
            # '뉴스 상세', 출처, 시간 다음에 나오는 긴 라인을 제목 후보로 사용
            candidates = [ln for ln in lines if len(ln) >= 8 and ln not in {"뉴스", "뉴스 상세", "SAVE"} and not ln.startswith("댓글") and "본 콘텐츠" not in ln]
            title = candidates[0] if candidates else "SaveTicker 뉴스"

        source = "SaveTicker"
        m_src = re.search(r'출처[:：]\s*([^\n]+)', text)
        if m_src:
            source = m_src.group(1).strip()[:40]
        elif "로이터" in text or "Reuters" in text:
            source = "Reuters / SaveTicker"

        published = _parse_korean_saveticker_time(text)
        body_lines = []
        seen_title = False
        for ln in lines:
            if title and (ln == title or title in ln):
                seen_title = True
                continue
            if seen_title:
                if any(stop in ln for stop in ["본 콘텐츠", "이 뉴스는", "댓글 숨기기", "댓글 ", "오래된순", "긍정적", "부정적"]):
                    break
                if len(ln) > 1:
                    body_lines.append(ln)
        body = " ".join(body_lines[:8])
        if not body:
            body = " ".join(lines[:20])

        combined = f"{title} {body}"
        score, severity, keywords = _risk_item_score(combined, published)
        return {
            "시간": published.strftime("%Y-%m-%d %H:%M") if published else "",
            "테마": _classify_geo_theme(combined),
            "심각도": severity,
            "RiskScore": score,
            "제목": title,
            "요약": body[:700],
            "출처": source,
            "핵심키워드": keywords,
            "링크": url,
            "NewsSource": "SaveTicker",
        }
    except Exception:
        return {}


@st.cache_data(ttl=900, show_spinner=False)
def discover_saveticker_links(days: int = 2, limit: int = 80) -> List[str]:
    """SaveTicker 뉴스 링크를 최대한 발견합니다. 메인/검색형 URL은 동적 렌더링이면 빈 결과일 수 있습니다."""
    urls = set()
    target_pages = list(SAVETICKER_BASE_URLS)
    # SaveTicker가 query param을 지원하는 경우를 대비한 best-effort discovery
    for term in SAVETICKER_DISCOVERY_TERMS:
        target_pages.append(f"https://saveticker.com/news?keyword={quote_plus(term)}")
        target_pages.append(f"https://saveticker.com/news?q={quote_plus(term)}")

    for page in target_pages:
        try:
            r = requests.get(page, timeout=10, headers={"User-Agent": "Mozilla/5.0"})
            if r.status_code >= 400:
                continue
            for u in _extract_saveticker_links_from_html(r.text):
                urls.add(u)
            if len(urls) >= limit:
                break
        except Exception:
            continue
    return list(sorted(urls))[:limit]




def _extract_saveticker_url_from_any_link(link: str) -> Optional[str]:
    """Extract a SaveTicker news detail URL from a direct or encoded/redirect URL."""
    if not link:
        return None
    candidates = [str(link), unquote(str(link))]
    try:
        parsed = urlparse(str(link))
        qs = parse_qs(parsed.query)
        for key in ["url", "u", "q", "target"]:
            for val in qs.get(key, []):
                candidates.append(val)
                candidates.append(unquote(val))
    except Exception:
        pass
    for cand in candidates:
        m = re.search(r'https?://(?:www\.)?saveticker\.com/news/[A-Za-z0-9_-]+', cand)
        if m:
            return _normalize_saveticker_url(m.group(0))
        m = re.search(r'(?<![A-Za-z0-9_])(/news/[A-Za-z0-9_-]+)', cand)
        if m:
            return _normalize_saveticker_url(m.group(1))
    return None


@st.cache_data(ttl=900, show_spinner=False)
def fetch_saveticker_news_from_google_index(days: int = 3, limit: int = 30) -> pd.DataFrame:
    """
    Best-effort SaveTicker news feed without manual URL input.
    SaveTicker's main page is often client-rendered, so this uses Google News RSS
    constrained to saveticker.com/news and then parses SaveTicker detail pages when possible.
    """
    query = (
        'site:saveticker.com/news '
        '(이란 OR 이스라엘 OR 호르무즈 OR 홍해 OR 후티 OR 우크라이나 OR 러시아 OR 대만 OR 중국 '
        'OR 북한 OR 미사일 OR 전쟁 OR 제재 OR 유가 OR 공급망 OR 반도체 OR 관세 '
        'OR Iran OR Israel OR Hormuz OR Red Sea OR Houthi OR Ukraine OR Russia OR Taiwan OR China OR sanctions OR oil)'
    )
    q = f"({query}) when:{int(days)}d"
    url = "https://news.google.com/rss/search?q=" + quote_plus(q) + "&hl=ko&gl=KR&ceid=KR:ko"
    rows = []
    try:
        r = requests.get(url, timeout=12, headers={"User-Agent": "Mozilla/5.0"})
        r.raise_for_status()
        root = ET.fromstring(r.content)
        for item in root.findall(".//item")[:limit]:
            title = item.findtext("title") or ""
            link = item.findtext("link") or ""
            pub_raw = item.findtext("pubDate") or ""
            published = _parse_pubdate(pub_raw)
            direct_url = _extract_saveticker_url_from_any_link(link)
            detail = fetch_saveticker_news_detail(direct_url) if direct_url else {}
            if detail:
                detail["NewsSource"] = "SaveTicker detail via Google index"
                rows.append(detail)
            else:
                score, severity, keywords = _risk_item_score(title, published)
                rows.append({
                    "시간": published.strftime("%Y-%m-%d %H:%M") if published else "",
                    "테마": _classify_geo_theme(title),
                    "심각도": severity,
                    "RiskScore": score,
                    "제목": title,
                    "요약": "",
                    "출처": "SaveTicker / Google index",
                    "핵심키워드": keywords,
                    "링크": direct_url or link,
                    "NewsSource": "SaveTicker via Google index",
                })
    except Exception:
        return pd.DataFrame()
    if not rows:
        return pd.DataFrame()
    out = pd.DataFrame(rows)
    out["_dedup"] = out["제목"].astype(str).str.lower().str.replace(r"\s+", " ", regex=True)
    out = out.drop_duplicates("_dedup").drop(columns=["_dedup"])
    return out.sort_values(["RiskScore", "시간"], ascending=[False, False]).reset_index(drop=True)

@st.cache_data(ttl=900, show_spinner=False)
def fetch_saveticker_geopolitical_news(seed_urls_text: str = "", limit: int = 50, days: int = 3) -> pd.DataFrame:
    """SaveTicker 뉴스 상세를 가져와 지정학 리스크 테이블로 변환합니다.

    - 메인 뉴스 페이지에서 링크를 자동 발견하려고 시도합니다.
    - 사용자가 사이드바에 SaveTicker 상세 URL을 붙여 넣으면 그 URL을 우선 분석합니다.
    - SaveTicker가 클라이언트 렌더링으로 목록을 숨기면 자동 발견이 빈 결과일 수 있으므로 fallback이 필요합니다.
    """
    seed_urls = []
    for part in re.split(r"[\n,\s]+", str(seed_urls_text or "")):
        u = _normalize_saveticker_url(part)
        if u:
            seed_urls.append(u)
    links = list(dict.fromkeys(seed_urls + discover_saveticker_links(limit=limit)))[:limit]
    rows = []
    for u in links:
        item = fetch_saveticker_news_detail(u)
        if item:
            rows.append(item)

    # If the SaveTicker list page is client-rendered and direct discovery is sparse,
    # use a SaveTicker-constrained Google News index feed so the app can still pull news automatically.
    indexed = fetch_saveticker_news_from_google_index(days=days, limit=limit)
    if not indexed.empty:
        rows.extend(indexed.to_dict("records"))

    if not rows:
        return pd.DataFrame()
    out = pd.DataFrame(rows)
    out["_dedup"] = out["제목"].astype(str).str.lower().str.replace(r"\s+", " ", regex=True)
    out = out.drop_duplicates("_dedup").drop(columns=["_dedup"])
    # 지정학 키워드가 전혀 없는 일반 뉴스도 섞일 수 있으므로 score/theme 기준으로 정렬
    out = out.sort_values(["RiskScore", "시간"], ascending=[False, False]).reset_index(drop=True)
    return out


@st.cache_data(ttl=900, show_spinner=False)
def fetch_geopolitical_news(
    days: int = 2,
    per_query: int = 8,
    source_mode: str = "SaveTicker + Google RSS",
    saveticker_urls: str = "",
) -> pd.DataFrame:
    frames = []

    use_saveticker = source_mode in ["SaveTicker + Google RSS", "SaveTicker only"]
    use_google = source_mode in ["SaveTicker + Google RSS", "Google RSS only"]

    if use_saveticker:
        sv = fetch_saveticker_geopolitical_news(seed_urls_text=saveticker_urls, limit=60, days=days)
        if not sv.empty:
            frames.append(sv)

    if use_google:
        for _, q in GEO_NEWS_QUERIES.items():
            df = fetch_google_news_rss(q, days=days, limit=per_query)
            if not df.empty:
                df["NewsSource"] = "Google News RSS"
                if "요약" not in df.columns:
                    df["요약"] = ""
                frames.append(df)

    if not frames:
        return pd.DataFrame()
    out = pd.concat(frames, ignore_index=True)
    out["_dedup"] = out["제목"].astype(str).str.lower().str.replace(r"\s+", " ", regex=True)
    out = out.drop_duplicates("_dedup").drop(columns=["_dedup"])
    out = out.sort_values(["RiskScore", "시간"], ascending=[False, False]).reset_index(drop=True)
    return out


def summarize_geopolitical_risk(news_df: pd.DataFrame) -> Dict:
    if news_df is None or news_df.empty:
        return {"score": 0, "level": "Low", "summary": "뉴스 기반 지정학 리스크 신호 부족", "top_themes": "-"}
    top = news_df.head(25).copy()
    raw_score = float(top["RiskScore"].clip(upper=20).sum())
    high_count = int((top["심각도"] == "High").sum())
    med_count = int((top["심각도"] == "Medium").sum())
    score = int(min(100, raw_score + high_count * 6 + med_count * 2))
    level = "High" if score >= 60 or high_count >= 3 else ("Medium" if score >= 30 or high_count >= 1 or med_count >= 3 else "Low")
    themes = top.groupby("테마")["RiskScore"].sum().sort_values(ascending=False).head(3)
    theme_text = ", ".join(f"{k}({v:.0f})" for k, v in themes.items()) if not themes.empty else "-"
    return {
        "score": score,
        "level": level,
        "summary": f"뉴스 기반 지정학 리스크: {RISK_LEVEL_KO.get(level, level)} / 100점 환산 {score}",
        "top_themes": theme_text,
        "high_count": high_count,
        "medium_count": med_count,
    }


@st.cache_data(ttl=1200, show_spinner=False)
def fetch_ticker_news(tickers: List[str], limit_per_ticker: int = 5) -> pd.DataFrame:
    """관심 티커별 Yahoo Finance 뉴스. 실패해도 앱 전체가 멈추지 않게 설계."""
    rows = []
    clean_tickers = []
    for t in tickers:
        t = str(t).strip().upper()
        if t and t not in clean_tickers:
            clean_tickers.append(t)
    for ticker in clean_tickers[:25]:
        try:
            news_items = yf.Ticker(ticker).news or []
        except Exception:
            news_items = []
        for item in news_items[:limit_per_ticker]:
            content = item.get("content", {}) if isinstance(item, dict) else {}
            title = item.get("title") or content.get("title") or ""
            publisher = item.get("publisher") or (content.get("provider") or {}).get("displayName") or "Yahoo Finance"
            link = item.get("link") or ((content.get("canonicalUrl") or {}).get("url")) or ((content.get("clickThroughUrl") or {}).get("url")) or ""
            pub = item.get("providerPublishTime") or content.get("pubDate") or content.get("displayTime")
            if isinstance(pub, (int, float)):
                published = datetime.fromtimestamp(pub, tz=timezone.utc)
            else:
                published = _parse_pubdate(pub)
            score, severity, keywords = _risk_item_score(title, published)
            rows.append({
                "Ticker": ticker,
                "시간": published.strftime("%Y-%m-%d %H:%M") if published else "",
                "심각도": severity,
                "RiskScore": score,
                "제목": title,
                "출처": publisher,
                "핵심키워드": keywords,
                "링크": link,
            })
    if not rows:
        return pd.DataFrame()
    out = pd.DataFrame(rows)
    out["_dedup"] = (out["Ticker"] + "|" + out["제목"]).str.lower().str.replace(r"\s+", " ", regex=True)
    out = out.drop_duplicates("_dedup").drop(columns=["_dedup"])
    return out.sort_values(["RiskScore", "시간"], ascending=[False, False]).reset_index(drop=True)


def news_df_to_llm_context(df: pd.DataFrame, n: int = 10) -> str:
    if df is None or df.empty:
        return "N/A"
    cols = [c for c in ["시간", "테마", "Ticker", "심각도", "RiskScore", "제목", "출처"] if c in df.columns]
    return df.head(n)[cols].to_string(index=False)



# ============================================================
# 8-1. 공개 UX / 추천 이유 / LLM 사용량 보조 함수
# ============================================================

MAX_LLM_CALLS_PER_SESSION = 5


def get_llm_calls_used() -> int:
    """현재 브라우저 세션에서 사용한 LLM 호출 횟수."""
    if "llm_calls_used" not in st.session_state:
        st.session_state["llm_calls_used"] = 0
    return int(st.session_state.get("llm_calls_used", 0))


def llm_calls_remaining() -> int:
    return max(MAX_LLM_CALLS_PER_SESSION - get_llm_calls_used(), 0)


def register_llm_call() -> bool:
    """LLM 호출 가능 여부를 확인하고, 가능하면 1회 차감."""
    used = get_llm_calls_used()
    if used >= MAX_LLM_CALLS_PER_SESSION:
        return False
    st.session_state["llm_calls_used"] = used + 1
    return True


def find_row(df: pd.DataFrame, key_col: str, key_val: str) -> Optional[pd.Series]:
    if df is None or df.empty or key_col not in df.columns:
        return None
    matched = df[df[key_col] == key_val]
    if matched.empty:
        return None
    return matched.iloc[0]


def pct_text(x) -> str:
    try:
        if pd.isna(x):
            return "N/A"
        return f"{float(x):+.1%}"
    except Exception:
        return "N/A"


def build_portfolio_reason_table(
    weights: Dict[str, float],
    a2s: Dict[str, str],
    sector_rank: pd.DataFrame,
    stock_rank: pd.DataFrame,
    regime: Dict,
    geo_summary: Dict,
) -> pd.DataFrame:
    """포트폴리오 각 자산의 선택 이유를 초보자용 문장으로 정리."""
    rows = []
    sector_lookup = {}
    if sector_rank is not None and not sector_rank.empty:
        for _, r in sector_rank.iterrows():
            sector_lookup[str(r.get("ETF", ""))] = r
            sector_lookup[str(r.get("Sector", ""))] = r

    for asset, weight in sorted(weights.items(), key=lambda x: x[1], reverse=True):
        if asset == "CASH":
            reason_bits = []
            if regime.get("liquidity") == "Contracting":
                reason_bits.append("순유동성 수축")
            if regime.get("credit") == "Stress Rising":
                reason_bits.append("신용 스트레스 상승")
            if "Risk-Off" in str(regime.get("master", "")):
                reason_bits.append("방어적 시장 레짐")
            if geo_summary.get("level") in ["Medium", "High"]:
                reason_bits.append(f"뉴스 리스크 {geo_summary.get('level')}")
            reason = ", ".join(reason_bits) if reason_bits else "변동성 대비 기본 안전 버퍼"
            rows.append({
                "자산": asset,
                "비중": weight,
                "유형": "현금",
                "섹터": "Cash",
                "선택 이유": reason,
                "확인할 리스크": "현금 비중이 높으면 상승장 수익을 일부 놓칠 수 있음",
            })
            continue

        sector = a2s.get(asset, ETF_TO_SECTOR.get(asset, "Unknown"))
        asset_type = "섹터 ETF" if asset in ETF_TO_SECTOR else "개별 종목"
        reason_parts = []
        risk_parts = []

        if asset in ETF_TO_SECTOR:
            r = sector_lookup.get(asset)
            if r is not None:
                reason_parts.append(f"섹터 점수 {float(r.get('Score', 0)):.2f}")
                reason_parts.append(f"1M 상대강도 {pct_text(r.get('RS_1M'))}")
                reason_parts.append(f"3M 상대강도 {pct_text(r.get('RS_3M'))}")
                mf = r.get("MacroFit", np.nan)
                if pd.notna(mf) and float(mf) > 0:
                    reason_parts.append("현재 매크로 레짐과 적합")
                if pd.notna(r.get("Vol20", np.nan)) and float(r.get("Vol20")) > 0.30:
                    risk_parts.append("변동성 높음")
        else:
            r = find_row(stock_rank, "Ticker", asset)
            if r is not None:
                reason_parts.append(f"종목 점수 {float(r.get('Score', 0)):.2f}")
                reason_parts.append(f"1M 수익률 {pct_text(r.get('1M'))}")
                reason_parts.append(f"3M 수익률 {pct_text(r.get('3M'))}")
                if pd.notna(r.get("VolSurge", np.nan)) and float(r.get("VolSurge")) > 1.2:
                    reason_parts.append("거래량 증가")
                if pd.notna(r.get("Vol20", np.nan)) and float(r.get("Vol20")) > 0.40:
                    risk_parts.append("개별 종목 변동성 큼")
                if pd.notna(r.get("MDD126", np.nan)) and float(r.get("MDD126")) < -0.20:
                    risk_parts.append("최근 낙폭 큼")

        if sector in {"Technology", "Consumer Discretionary", "Communication Services"} and "Risk-Off" in str(regime.get("master", "")):
            risk_parts.append("Risk-Off에서 성장주 부담 가능")
        if sector in {"Energy", "Materials"} and regime.get("inflation") == "Low":
            risk_parts.append("인플레 둔화 시 원자재 민감도 확인")
        if geo_summary.get("level") == "High" and sector in {"Energy", "Industrials", "Technology"}:
            risk_parts.append("지정학 뉴스 영향 가능")

        rows.append({
            "자산": asset,
            "비중": weight,
            "유형": asset_type,
            "섹터": sector,
            "선택 이유": " · ".join(reason_parts) if reason_parts else "포트폴리오 최적화 결과 포함",
            "확인할 리스크": " · ".join(risk_parts) if risk_parts else "특이 리스크 없음, 단 시장 급변 시 재확인",
        })
    return pd.DataFrame(rows)


# ============================================================
# 9. LLM
# ============================================================

SYSTEM_RISK = """당신은 퀀트 모델 결과를 설명하는 리스크 분석 보조자입니다.
매수/매도 단정 표현을 절대 금지합니다. 데이터에 근거해 한국어로 설명하세요.
초보자도 이해할 수 있도록 어려운 용어는 괄호로 풀어 쓰세요.
불확실성, 데이터 지연 가능성, 모델 한계를 반드시 포함하세요."""

SYSTEM_ANALYST = """당신은 퀀트 모델 결과를 설명하는 애널리스트입니다.
매수/매도 지시, 목표가, 수익 보장 표현을 절대 금지합니다.
제공된 데이터에만 근거해 설명하고, 없는 정보를 지어내지 마세요.
초보자도 이해하도록 쉽게 설명하되, 근거 지표와 리스크를 반드시 제시하세요."""


def call_llm(system_prompt: str, user_prompt: str, gemini_key: str, anthropic_key: str) -> str:
    if not (gemini_key or anthropic_key):
        return "사이드바에서 Gemini 또는 Anthropic API Key를 입력해주세요."

    if not register_llm_call():
        return f"세션당 LLM 분석은 최대 {MAX_LLM_CALLS_PER_SESSION}회로 제한되어 있습니다. 과도한 API 사용을 막기 위한 공개 배포용 안전장치입니다. 새로고침 후 다시 사용할 수 있습니다."

    # Anthropic 우선
    if anthropic_key and HAS_ANTHROPIC:
        try:
            client = AnthropicClient(api_key=anthropic_key)
            resp = client.messages.create(
                model="claude-opus-4-5",
                max_tokens=2048,
                system=system_prompt,
                messages=[{"role": "user", "content": user_prompt}],
            )
            return resp.content[0].text
        except Exception as e:
            return f"Anthropic 오류: {e}"

    # Gemini fallback
    if gemini_key and HAS_GENAI:
        try:
            genai.configure(api_key=gemini_key)
            preferred = [
                "gemini-2.5-flash", "gemini-2.5-flash-lite",
                "gemini-2.0-flash", "gemini-2.0-flash-lite", "gemini-1.5-flash",
            ]
            available = []
            try:
                for m in genai.list_models():
                    name = m.name.replace("models/", "")
                    methods = getattr(m, "supported_generation_methods", []) or []
                    if "generateContent" in methods:
                        available.append(name)
            except Exception:
                pass

            model_name = next(
                (p for p in preferred if p in available),
                available[0] if available else "gemini-2.5-flash"
            )
            model = genai.GenerativeModel(
                model_name=model_name,
                system_instruction=system_prompt,
            )
            resp = model.generate_content(user_prompt)
            return resp.text
        except Exception as e:
            return f"Gemini 오류: {e}"

    return "사용 가능한 LLM 클라이언트가 없습니다. requirements.txt와 API Key 설정을 확인해주세요."


# ============================================================
# 10. 사이드바
# ============================================================

st.sidebar.markdown("### 🛠️ CONTROL PANEL")

# ── 자동 새로고침 ──
if HAS_AUTOREFRESH:
    auto_refresh_min = st.sidebar.selectbox(
        "자동 새로고침",
        ["끄기", "15분", "30분", "60분"],
        index=2,
    )
    if auto_refresh_min != "끄기":
        interval_ms = {"15분": 15*60*1000, "30분": 30*60*1000, "60분": 60*60*1000}[auto_refresh_min]
        st_autorefresh(interval=interval_ms, key="auto_refresh")
else:
    st.sidebar.caption("자동 새로고침: streamlit-autorefresh 미설치")

view_mode = st.sidebar.radio(
    "보기 모드",
    ["Beginner", "Advanced"],
    index=0,
    help="Beginner는 핵심 결론과 쉬운 설명 위주, Advanced는 원자료·시뮬레이션·세부 로그까지 표시합니다.",
)
is_advanced = view_mode == "Advanced"

if st.sidebar.button("🔄 데이터 새로고침"):
    st.cache_data.clear()
    st.rerun()

geo_risk        = st.sidebar.selectbox("지정학 위험", ["Low", "Medium", "High"], index=1)
analysis_period = st.sidebar.selectbox("분석 기간",   ["6mo","1y","2y","5y"], index=1)
top_sector_n    = st.sidebar.slider("상위 섹터 수", 2, 6, 3)
top_stock_n     = st.sidebar.slider("후보 종목 수", 4, 16, 8)
portfolio_mode  = st.sidebar.selectbox(
    "포트폴리오 방식",
    ["Sector ETF Only","Stocks Only","Hybrid ETF + Stocks"],
    index=2,
)
max_single  = st.sidebar.slider("단일 자산 최대 비중", 0.10, 0.50, 0.25, 0.05)
max_sect_w  = st.sidebar.slider("단일 섹터 최대 비중", 0.25, 0.80, 0.45, 0.05)
n_sim       = st.sidebar.slider("MPT 시뮬레이션 수", 2000, 20000, 8000, 1000)
bt_start    = st.sidebar.selectbox(
    "백테스트 시작",
    ["2019-01-01","2020-01-01","2021-01-01","2022-01-01","2023-01-01"],
    index=1,
)
bt_cost_bps = st.sidebar.slider(
    "백테스트 거래비용 (bps)",
    min_value=0, max_value=30, value=2, step=1,
    help="0=비용없음(이상적), 2=미국ETF현실적, 5=중간, 10=보수적. 1bps=0.01%",
)

# ── 내 포트폴리오 직접 입력 ──
st.sidebar.markdown("### 📋 내 포트폴리오 입력")
my_portfolio_text = st.sidebar.text_area(
    "종목:비중% 형식으로 입력",
    value="",
    placeholder="QQQ:30\nNVDA:15\nGLD:10\nTLT:15\nCASH:30",
    height=130,
    help="티커:비중% 형식. 합계가 100%가 아니어도 자동 정규화됩니다.",
)
show_kr     = st.sidebar.checkbox("한국 시장 포함", value=False, help="공개 배포 기본값은 꺼짐입니다. 한국 시장 데이터가 필요할 때만 켜세요.")
show_crypto = st.sidebar.checkbox("크립토 포함",   value=True)
show_comm   = st.sidebar.checkbox("원자재 포함",   value=True)

st.sidebar.markdown("### 🛰️ 지정학 뉴스 리스크")
auto_geo_news = st.sidebar.checkbox("뉴스 기반 지정학 리스크 자동 반영", value=True)
news_source_mode = st.sidebar.selectbox(
    "지정학 뉴스 소스",
    ["SaveTicker + Google RSS", "SaveTicker only", "Google RSS only"],
    index=0,
)
news_days = st.sidebar.slider("뉴스 검색 기간(일)", 1, 7, 2)
saveticker_seed_urls = st.sidebar.text_area(
    "SaveTicker 뉴스 URL 직접 추가",
    value="",
    placeholder="https://saveticker.com/news/132042\nhttps://saveticker.com/news/103320",
    height=90,
    help="SaveTicker 목록 페이지가 동적 렌더링으로 비어 있으면, 관심 있는 상세 뉴스 URL을 붙여넣어 분석할 수 있습니다.",
)
news_ticker_text = st.sidebar.text_input("뉴스 추적 티커", value="SPY,QQQ,TLT,GLD,HYG,USO,SMH,NVDA,TSLA")

st.sidebar.markdown("### ⚖️ 섹터 스코어 가중치")
w_rs1m  = st.sidebar.slider("1M 상대강도",  0.0, 0.6, 0.30, 0.05)
w_rs3m  = st.sidebar.slider("3M 상대강도",  0.0, 0.6, 0.20, 0.05)
w_vol   = st.sidebar.slider("거래량 급증",  0.0, 0.4, 0.12, 0.02)
w_trend = st.sidebar.slider("추세",         0.0, 0.4, 0.16, 0.02)
w_lv    = st.sidebar.slider("저변동성",     0.0, 0.3, 0.10, 0.02)
w_dd    = st.sidebar.slider("낙폭 방어",    0.0, 0.3, 0.06, 0.02)
w_mf    = st.sidebar.slider("매크로 적합도",0.0, 0.3, 0.06, 0.02)
w_val   = st.sidebar.slider("밸류에이션(PER) 보정", 0.0, 0.2, 0.04, 0.01,
                            help="PER이 높은 섹터에는 소폭 페널티를 부여합니다. yfinance ETF PER 값이 누락될 수 있어 보조 지표로만 사용하세요.")
w_geo   = st.sidebar.slider("뉴스 리스크 섹터 보정", 0.0, 0.2, 0.04, 0.01,
                            help="지정학 뉴스 테마가 특정 섹터에 주는 영향을 MacroFit 보조 점수로 반영합니다.")
cfg     = ScoreConfig(w_rs1m, w_rs3m, w_vol, w_trend, w_lv, w_dd, w_mf, w_val, w_geo)

st.sidebar.markdown("### 🔐 API / 공개 배포 보안")
public_safe_mode = st.sidebar.checkbox(
    "공개 배포 보안 모드",
    value=PUBLIC_SAFE_MODE_DEFAULT,
    help="켜두면 API Key 입력창을 숨기고 Streamlit Secrets 또는 환경변수만 사용합니다.",
)

server_gemini_key = ENV_GEMINI_KEY
server_anthropic_key = ENV_ANTHROPIC_KEY

if server_gemini_key:
    st.sidebar.success("Gemini Key: 서버 Secrets에서 로드됨")
else:
    st.sidebar.warning("Gemini Key: 미설정")

if server_anthropic_key:
    st.sidebar.success("Anthropic Key: 서버 Secrets에서 로드됨")
else:
    st.sidebar.caption("Anthropic Key: 선택사항 / 미설정")

st.sidebar.markdown("### 🤖 LLM 사용량")
st.sidebar.caption(f"이번 세션 사용: {get_llm_calls_used()} / {MAX_LLM_CALLS_PER_SESSION}회")
if get_llm_calls_used() >= MAX_LLM_CALLS_PER_SESSION:
    st.sidebar.warning("LLM 분석 한도 도달: 새로고침 후 다시 사용하세요.")

# 보안상 서버 Secrets 값을 브라우저 입력창의 기본값으로 넣지 않습니다.
# 입력창을 켜더라도 사용자가 직접 입력한 세션값만 사용합니다.
if public_safe_mode:
    gemini_key = server_gemini_key
    anthropic_key = server_anthropic_key
else:
    st.sidebar.info("로컬 테스트 모드: 입력한 키는 이 세션에서만 사용됩니다. GitHub에 저장되지 않습니다.")
    manual_gemini_key = st.sidebar.text_input("Gemini API Key 직접 입력", type="password", value="", placeholder="AIzaSy...")
    manual_anthropic_key = st.sidebar.text_input("Anthropic API Key 직접 입력", type="password", value="", placeholder="sk-ant-...")
    gemini_key = manual_gemini_key.strip() or server_gemini_key
    anthropic_key = manual_anthropic_key.strip() or server_anthropic_key


# ============================================================
# 11. 데이터 로딩
# ============================================================

st.title("🏛️ MACRO QUANT TERMINAL v16")
st.caption("공개 배포 보안 강화 · 추천 신뢰도 · 섹터 한도 실제 적용 · PER/뉴스 리스크 반영 · 포트폴리오 베타/상관관계/리스크 기여도 · 데이터 기준일 지표별 판정")

all_us = ALL_SECTOR_ETFS + ["SPY","QQQ","RSP","TLT","HYG","GLD"] + ALL_STOCKS
global_tickers = list(GLOBAL_INDICES.values())
comm_tickers   = list(COMMODITIES.values())
crypto_tickers = list(CRYPTO_TICKERS.values())
kr_tickers     = list(KR_ETFS.values()) + [t for tl in KR_STOCKS.values() for t in tl]

with st.spinner("📡 데이터 수집 중... (최초 실행 시 1~2분 소요)"):
    macro_df                = build_macro()
    sector_close, sect_vol  = fetch_prices(all_us,         period=analysis_period)
    stock_close,  stk_vol   = fetch_prices(ALL_STOCKS,     period=analysis_period)
    global_close, _         = fetch_prices(global_tickers, period="1y")
    fear_greed              = fetch_fear_greed()
    buffett                 = fetch_buffett()

    comm_close  = fetch_prices(comm_tickers,   period="1y")[0] if show_comm   else pd.DataFrame()
    crypto_close= fetch_prices(crypto_tickers, period="1y")[0] if show_crypto else pd.DataFrame()
    crypto_dom  = fetch_crypto_dom()                            if show_crypto else {}
    kr_close    = fetch_prices(kr_tickers,     period="1y")[0] if show_kr     else pd.DataFrame()

# VIX
vix = 20.0
if "^VIX" in global_close.columns:
    v = global_close["^VIX"].dropna()
    if not v.empty:
        vix = float(v.iloc[-1])

regime  = classify_regime(macro_df, vix)

# 뉴스 기반 지정학 리스크 자동 산정
if auto_geo_news:
    geo_news_df = fetch_geopolitical_news(
        days=news_days,
        per_query=8,
        source_mode=news_source_mode,
        saveticker_urls=saveticker_seed_urls,
    )
    geo_news_summary = summarize_geopolitical_risk(geo_news_df)
else:
    geo_news_df = pd.DataFrame()
    geo_news_summary = {"score": 0, "level": "Low", "summary": "뉴스 자동 반영 꺼짐", "top_themes": "-"}

effective_geo_risk = combine_risk_level(geo_risk, geo_news_summary.get("level", "Low")) if auto_geo_news else geo_risk

rf_rate = float(macro_df["TB3MS"].dropna().iloc[-1]) if "TB3MS" in macro_df.columns and not macro_df["TB3MS"].dropna().empty else 0.04
cash_w  = calc_cash(vix, regime, effective_geo_risk)

# 섹터·종목 스코어링
# v16: PER 밸류에이션과 지정학 뉴스 섹터 영향을 점수에 반영합니다.
sector_pe = fetch_sector_pe()
sector_rank = score_sectors(
    sector_close, sect_vol, regime, cfg,
    sector_pe=sector_pe,
    geo_summary=geo_news_summary if auto_geo_news else None,
)
sel_sectors = sector_rank.head(top_sector_n)["Sector"].tolist() if not sector_rank.empty else []
stock_rank  = score_stocks(stock_close, stk_vol, sel_sectors)
sel_etfs    = [SECTOR_ETFS[s] for s in sel_sectors if s in SECTOR_ETFS]
sel_stocks  = stock_rank.head(top_stock_n)["Ticker"].tolist() if not stock_rank.empty else []

# 포트폴리오 조합
stock_sector_map = {t: s for s, tl in SECTOR_STOCKS.items() for t in tl}

if portfolio_mode == "Sector ETF Only":
    p_assets = sel_etfs
    p_price  = sector_close
    a2s      = {e: ETF_TO_SECTOR.get(e, e) for e in p_assets}
elif portfolio_mode == "Stocks Only":
    p_assets = sel_stocks
    p_price  = stock_close
    a2s      = stock_sector_map
else:
    p_assets = sel_etfs + sel_stocks
    frames   = []
    if sel_etfs:
        frames.append(sector_close[[e for e in sel_etfs if e in sector_close.columns]])
    if sel_stocks:
        frames.append(stock_close[[t for t in sel_stocks if t in stock_close.columns]])
    p_price = pd.concat(frames, axis=1) if frames else pd.DataFrame()
    a2s     = {**{e: ETF_TO_SECTOR.get(e, e) for e in sel_etfs}, **stock_sector_map}

# 관심 티커 + 실제 포트폴리오 후보 티커 뉴스 수집
news_watchlist = [t.strip().upper() for t in str(news_ticker_text).split(",") if t.strip()]
selected_news_tickers = list(dict.fromkeys(news_watchlist + [a for a in p_assets if a != "CASH"]))
ticker_news_df = fetch_ticker_news(selected_news_tickers, limit_per_ticker=4) if auto_geo_news else pd.DataFrame()

p_weights, mpt_cloud = optimize_mpt(p_price, p_assets, rf_rate, cash_w, max_single, max_sect_w, a2s, n_sim)

# v16: 포트폴리오 리스크 진단과 추천 신뢰도
benchmark_spy = sector_close["SPY"] if "SPY" in sector_close.columns else None
portfolio_diag = portfolio_diagnostics(p_price, p_weights, benchmark_spy)
freshness_preview = check_data_freshness(macro_df)
confidence_score, confidence_label, confidence_reasons = recommendation_confidence_score(
    sector_rank, p_weights, portfolio_diag, freshness_preview, geo_news_summary
)

# v16: 내 포트폴리오 파싱
my_portfolio = parse_my_portfolio(my_portfolio_text) if my_portfolio_text.strip() else {}

# 섹터 익스포저
sec_exp: Dict[str, float] = {}
for a, w in p_weights.items():
    if a == "CASH":
        continue
    s = a2s.get(a, ETF_TO_SECTOR.get(a, "Unknown"))
    sec_exp[s] = sec_exp.get(s, 0) + w

# 리스크 플래그
risk_flags = []
if vix >= 30:
    risk_flags.append(("🚨", f"VIX {vix:.1f} — 시장 공포 수준 매우 높음"))
elif vix >= 25:
    risk_flags.append(("⚠️", f"VIX {vix:.1f} — 변동성 확대 구간"))
if regime.get("liquidity") == "Contracting":
    risk_flags.append(("⚠️", "순유동성 수축 — 위험자산 부담"))
if regime.get("credit") == "Stress Rising":
    risk_flags.append(("⚠️", "하이일드 스프레드 확대 — 신용 리스크 상승"))
if regime.get("curve") == "Inverted":
    risk_flags.append(("⚠️", "10Y-2Y 금리 역전 — 경기 침체 선행 신호"))
if regime.get("inflation") == "High":
    risk_flags.append(("⚠️", "고인플레이션 — 성장주 밸류에이션 부담"))
if auto_geo_news and geo_news_summary.get("level") == "High":
    risk_flags.append(("🚨", f"뉴스 기반 지정학 리스크 High — {geo_news_summary.get('top_themes','-')}"))
elif auto_geo_news and geo_news_summary.get("level") == "Medium":
    risk_flags.append(("⚠️", f"뉴스 기반 지정학 리스크 Medium — {geo_news_summary.get('top_themes','-')}"))
if effective_geo_risk != geo_risk:
    risk_flags.append(("🛰️", f"수동 지정학 위험 {geo_risk} → 뉴스 반영 {effective_geo_risk}로 보정"))
if cash_w >= 0.30:
    risk_flags.append(("🛡️", f"동적 현금 {cash_w:.0%} — 방어 포지션 권고"))
if not risk_flags:
    risk_flags.append(("✅", "주요 리스크 플래그 없음"))



# ============================================================
# 12. 공개용 핵심 요약 대시보드
# ============================================================

st.markdown("---")
st.markdown("## 🧭 오늘의 핵심 요약")
st.caption("처음 보는 사용자는 이 5개 카드만 먼저 보면 됩니다. 세부 근거는 아래 탭에서 확인하세요.")

summary_cols = st.columns(6)
summary_cols[0].markdown(
    f"""
    <div class="summary-card">
      <div class="summary-title">시장 레짐</div>
      <div class="summary-value">{regime.get('master','Unknown')}</div>
      <div class="summary-note">종합 점수 {regime.get('score',0):+.2f}</div>
    </div>
    """,
    unsafe_allow_html=True,
)
liq_label = regime.get("liquidity", "-")
liq_delta = get_delta(macro_df, "Net_Liq") if "Net_Liq" in macro_df.columns else np.nan
summary_cols[1].markdown(
    f"""
    <div class="summary-card">
      <div class="summary-title">순유동성 방향</div>
      <div class="summary-value">{liq_label}</div>
      <div class="summary-note">1M 변화 {liq_delta:+.1f}B</div>
    </div>
    """,
    unsafe_allow_html=True,
)
sector_text = ", ".join(sel_sectors[:3]) if sel_sectors else "데이터 부족"
summary_cols[2].markdown(
    f"""
    <div class="summary-card">
      <div class="summary-title">상위 섹터</div>
      <div class="summary-value" style="font-size:18px;">{sector_text}</div>
      <div class="summary-note">섹터 로테이션 점수 기준</div>
    </div>
    """,
    unsafe_allow_html=True,
)
summary_cols[3].markdown(
    f"""
    <div class="summary-card">
      <div class="summary-title">현금 비중</div>
      <div class="summary-value">{cash_w:.0%}</div>
      <div class="summary-note">VIX·신용·유동성·지정학 반영</div>
    </div>
    """,
    unsafe_allow_html=True,
)
geo_level = geo_news_summary.get("level", "Low") if auto_geo_news else "Off"
summary_cols[4].markdown(
    f"""
    <div class="summary-card">
      <div class="summary-title">뉴스 리스크</div>
      <div class="summary-value">{geo_level}</div>
      <div class="summary-note">{geo_news_summary.get('top_themes','-')}</div>
    </div>
    """,
    unsafe_allow_html=True,
)
summary_cols[5].markdown(
    f"""
    <div class="summary-card">
      <div class="summary-title">추천 신뢰도</div>
      <div class="summary-value">{confidence_score}/100</div>
      <div class="summary-note">{confidence_label} · {', '.join(confidence_reasons[:2])}</div>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.expander("🔐 공개 배포 보안 점검", expanded=False):
    st.markdown("""
    이 앱은 API Key 값을 화면에 표시하지 않도록 구성되어 있습니다. 공개 배포에서는 사이드바의 **공개 배포 보안 모드**를 켜두는 것을 권장합니다.
    """)
    sec1, sec2, sec3, sec4, sec5 = st.columns(5)
    sec1.metric("Gemini Secret", "설정됨" if bool(server_gemini_key) else "미설정")
    sec2.metric("Anthropic Secret", "설정됨" if bool(server_anthropic_key) else "미설정")
    sec3.metric("GitHub 업로드 금지", ".env / secrets.toml")
    sec4.metric("한국시장 기본값", "Off" if not show_kr else "On")
    sec5.metric("LLM 사용량", f"{get_llm_calls_used()}/{MAX_LLM_CALLS_PER_SESSION}")
    st.info("GitHub에는 `.env`, `.streamlit/secrets.toml`을 올리지 말고, Streamlit Cloud의 Settings → Secrets에만 실제 키를 넣으세요.")

st.caption(f"현재 보기 모드: **{view_mode}** · Beginner는 핵심 요약 중심, Advanced는 세부 데이터와 시뮬레이션까지 표시합니다.")
st.markdown("---")

# ============================================================
# 13. 탭 UI
# ============================================================

tabs = st.tabs([
    "① 초보자 가이드",
    "② 글로벌 시장",
    "③ 유동성 모니터",
    "④ 매크로 레짐",
    "⑤ 섹터 로테이션",
    "⑥ 한국 시장",
    "⑦ 크립토",
    "⑧ 원자재",
    "⑨ 포트폴리오",
    "⑩ 내 포트폴리오",
    "⑪ 백테스트",
    "⑫ 지정학 뉴스",
    "⑬ AI 분석",
    "⑭ 데이터 품질",
])

# ───────── ① 초보자 가이드 ─────────
with tabs[0]:
    st.markdown("### 🧭 이 앱을 읽는 순서")
    st.info("**분석 흐름**: 글로벌 유동성 → 지정학 뉴스 리스크 → 매크로 레짐 판단 → 강한 섹터 선택 → 종목 스캔 → 포트폴리오 구성")

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("""
        #### 1단계: 유동성 확인
        - **Fed 자산**: 연준 보유 자산 (클수록 우호)
        - **TGA**: 재무부 현금통장 (클수록 부담)
        - **역레포(RRP)**: 금융기관이 연준에 맡긴 돈 (클수록 부담)
        - **순유동성** = Fed자산 - TGA - RRP
        - **M2**: 시중 통화량 총액
        """)
    with c2:
        st.markdown("""
        #### 2단계: 레짐 판단
        - **Risk-On**: 공격적 환경 → 성장주·크립토 유리
        - **Risk-Off**: 방어적 환경 → 금·달러·채권 유리
        - **VIX**: 20 이하=안정, 25↑=주의, 30↑=위험
        - **버핏지표**: 150% 이상 → 역사적 고평가
        - **공포탐욕지수**: 25↓=공포, 75↑=탐욕
        """)
    with c3:
        st.markdown("""
        #### 3단계: 자산 선택
        - **섹터 ETF**: 11개 섹터 중 강한 곳
        - **한국 시장**: KOSPI·외국인 수급
        - **크립토**: BTC 도미넌스로 알트시즌 파악
        - **원자재**: 인플레·달러 헤지 자산
        - **MPT**: 수익률-위험 균형 비중 계산
        """)

    glossary = pd.DataFrame([
        {"용어": "순유동성",      "설명": "Fed자산 - TGA - RRP. 시장 유동성 간이 측정값"},
        {"용어": "VIX",          "설명": "공포지수. 높을수록 시장 불안"},
        {"용어": "하이일드 스프레드","설명": "위험 회사채 추가 금리. 오르면 신용 위험 증가"},
        {"용어": "수익률 커브 역전","설명": "단기>장기 금리 비정상. 경기침체 선행 신호"},
        {"용어": "NFCI",         "설명": "금융환경 지수. 양수=긴축, 음수=완화"},
        {"용어": "버핏지표",      "설명": "주식시장가치/GDP. 150%↑=역사적 고평가"},
        {"용어": "M2",           "설명": "시중 통화량. 빠르게 늘면 유동성 확대"},
        {"용어": "BTC 도미넌스",  "설명": "전체 크립토 중 BTC 비중. 낮으면 알트시즌"},
        {"용어": "공포탐욕지수",  "설명": "CNN 심리지수. 0=극도공포, 100=극도탐욕"},
        {"용어": "상대강도(RS)",  "설명": "SPY 대비 초과 수익률. 양수=아웃퍼폼"},
        {"용어": "뉴스 기반 지정학 점수", "설명": "전쟁·제재·해상운송·미사일 등 키워드와 최신성을 점수화한 위험 신호"},
        {"용어": "MPT",          "설명": "수익률-위험 균형 최적 비중 계산 이론"},
    ])
    st.dataframe(glossary, hide_index=True, use_container_width=True)

    with st.expander("🔎 공식 지표 검증표: 원천·단위·빈도·최신값 확인", expanded=False):
        audit_df = build_indicator_audit_table(macro_df, buffett)
        st.caption("핵심은 단위 통일입니다. 앱 내부에서 WALCL, TGA, RRP, NCBEILQ027S 등은 Billion USD 기준으로 맞춰 계산합니다.")
        st.dataframe(
            audit_df,
            hide_index=True,
            use_container_width=True,
            column_config={
                "최신값(앱 단위)": st.column_config.NumberColumn("최신값(앱 단위)", format="%.4f"),
                "검증 링크": st.column_config.LinkColumn("검증 링크"),
            },
            height=460,
        )
        st.info("순유동성은 공식 지표가 아니라 공식 원천 데이터(WALCL, TGA, RRP)를 조합한 파생 지표입니다. 현재 앱은 주간 수요일 기준 정합성을 위해 TGA는 WDTGAL을 기본으로 사용하고, WTREGEN은 검증/보조 지표로 유지합니다.")

    st.warning("⚠️ 연구·학습용 도구입니다. 실제 투자 전 수수료·세금·환율·슬리피지·개별 기업 분석을 별도 확인하세요.")

# ───────── ② 글로벌 시장 ─────────
with tabs[1]:
    st.markdown("### 🌍 글로벌 시장 현황")

    c1, c2, c3, c4 = st.columns(4)
    fg = fear_greed.get("score", 50)
    c1.metric("공포탐욕지수", f"{fg:.0f}", fear_greed.get("rating","N/A"))
    if buffett and "ratio" in buffett:
        c2.metric("버핏지표", f"{buffett.get('ratio',0)*100:.0f}%", buffett.get("valuation",""))
    elif buffett and "error" in buffett:
        c2.metric("버핏지표", "오류", "FRED 로드 실패")
    else:
        c2.metric("버핏지표", "N/A", "")
    c3.metric("VIX", f"{vix:.2f}", regime.get("vol",""))
    c4.metric("레짐", regime.get("master","Unknown"), f"점수 {regime.get('score',0):+.1f}")

    st.markdown("### 주요 지수·자산")
    idx_rows = []
    for name, ticker in GLOBAL_INDICES.items():
        if ticker not in global_close.columns:
            continue
        s = global_close[ticker].dropna()
        if len(s) < 2:
            continue
        idx_rows.append({
            "자산": name,
            "현재가": float(s.iloc[-1]),
            "1일(%)": (float(s.iloc[-1]/s.iloc[-2]-1)*100) if len(s)>=2 else np.nan,
            "1개월(%)": (float(s.iloc[-1]/s.iloc[-21]-1)*100) if len(s)>=21 else np.nan,
            "3개월(%)": (float(s.iloc[-1]/s.iloc[-63]-1)*100) if len(s)>=63 else np.nan,
        })

    if idx_rows:
        idx_df = pd.DataFrame(idx_rows)
        st.dataframe(
            idx_df, hide_index=True, use_container_width=True,
            column_config={
                "현재가":   st.column_config.NumberColumn("현재가",   format="%.2f"),
                "1일(%)":   st.column_config.NumberColumn("1일(%)",   format="%+.2f%%"),
                "1개월(%)": st.column_config.NumberColumn("1개월(%)", format="%+.2f%%"),
                "3개월(%)": st.column_config.NumberColumn("3개월(%)", format="%+.2f%%"),
            }
        )

    st.markdown("### 주요 지수 추이 (정규화 100)")
    chart_tickers = {"S&P500":"^GSPC","KOSPI":"^KS11","나스닥":"^IXIC","금(GLD)":"GLD","TLT":"TLT"}
    chart_data = {}
    for name, t in chart_tickers.items():
        if t in global_close.columns:
            s = global_close[t].dropna()
            if not s.empty:
                chart_data[name] = s / s.iloc[0] * 100
    if chart_data:
        st.line_chart(pd.DataFrame(chart_data).dropna(how="all"), height=360)

# ───────── ③ 유동성 모니터 ─────────
with tabs[2]:
    st.markdown("### 💧 글로벌 유동성 모니터")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Fed 자산", f"${get_val(macro_df,'WALCL'):,.1f}B",    f"1M {get_delta(macro_df,'WALCL'):+.1f}B")
    c2.metric("TGA 잔고", f"${get_val(macro_df,'TGA'):,.1f}B",  f"1M {get_delta(macro_df,'TGA'):+.1f}B")
    c3.metric("역레포",   f"${get_val(macro_df,'RRPONTSYD'):,.1f}B",f"1M {get_delta(macro_df,'RRPONTSYD'):+.1f}B")
    c4.metric("순유동성", f"${get_val(macro_df,'Net_Liq'):,.1f}B",   f"1M {get_delta(macro_df,'Net_Liq'):+.1f}B")

    c5, c6, c7, c8 = st.columns(4)
    c5.metric("M2",      f"${get_val(macro_df,'M2SL'):,.0f}B",   f"YoY {get_val(macro_df,'M2_YoY'):+.1f}%")
    c6.metric("CPI YoY", f"{get_val(macro_df,'CPI_YoY'):.1f}%", regime.get("inflation",""))
    c7.metric("실업률",  f"{get_val(macro_df,'UNRATE'):.1f}%",   "")
    c8.metric("10Y 금리",f"{get_val(macro_df,'DGS10'):.2f}%",    f"{get_delta(macro_df,'DGS10'):+.2f}%")

    nl = get_val(macro_df,"Net_Liq")
    nl_ma = get_val(macro_df,"Net_Liq_MA20")
    if pd.notna(nl) and pd.notna(nl_ma):
        if nl > nl_ma:
            st.success(f"순유동성 ${nl:,.1f}B → 20일 평균 ${nl_ma:,.1f}B 상회 (유동성 우호적)")
        else:
            st.warning(f"순유동성 ${nl:,.1f}B → 20일 평균 ${nl_ma:,.1f}B 하회 (유동성 부담)")

    col_a, col_b = st.columns(2)
    with col_a:
        if "Net_Liq" in macro_df.columns:
            st.markdown("#### 순유동성 추이")
            cols = [c for c in ["Net_Liq","Net_Liq_MA20","Net_Liq_MA60"] if c in macro_df.columns]
            st.line_chart(macro_df[cols].tail(730), height=280)
    with col_b:
        if "M2SL" in macro_df.columns:
            st.markdown("#### M2 통화량")
            st.line_chart(macro_df[["M2SL"]].tail(730), height=280)

    col_c, col_d = st.columns(2)
    with col_c:
        liq_cols = [c for c in ["WALCL","TGA","RRPONTSYD"] if c in macro_df.columns]
        if liq_cols:
            st.markdown("#### Fed자산 vs TGA vs RRP")
            st.line_chart(macro_df[liq_cols].tail(730), height=280)
    with col_d:
        rate_cols = [c for c in ["DGS10","DGS2","T10Y2Y"] if c in macro_df.columns]
        if rate_cols:
            st.markdown("#### 금리 커브")
            st.line_chart(macro_df[rate_cols].tail(365), height=280)

    # 날짜별 유동성 기록 테이블
    if "Net_Liq" in macro_df.columns:
        st.markdown("### 날짜별 유동성 기록")
        col_map = {
            "WALCL":"Fed자산(B)","TGA":"TGA(B)","RRPONTSYD":"RRP(B)",
            "Net_Liq":"순유동성(B)","Net_Liq_1W":"1W변화","Net_Liq_1M":"1M변화",
            "Net_Liq_MA20":"20일MA","Net_Liq_MA60":"60일MA",
        }
        avail_cols = [c for c in col_map if c in macro_df.columns]
        hist = macro_df[avail_cols].rename(columns={c: col_map[c] for c in avail_cols})
        hist = hist.dropna(subset=["순유동성(B)"]).tail(90).sort_index(ascending=False)

        # ── 수정: reset_index 후 인덱스 컬럼 이름 안전하게 처리 ──
        hist = hist.reset_index()
        first_col = hist.columns[0]          # 'DATE' 또는 다른 이름
        hist = hist.rename(columns={first_col: "날짜"})
        hist["날짜"] = pd.to_datetime(hist["날짜"]).dt.date.astype(str)

        st.dataframe(hist, hide_index=True, use_container_width=True, height=320)
        st.download_button(
            "⬇️ CSV 다운로드",
            data=hist.to_csv(index=False).encode("utf-8-sig"),
            file_name="liquidity.csv",
            mime="text/csv",
        )

# ───────── ④ 매크로 레짐 ─────────
with tabs[3]:
    st.markdown("### 🌐 매크로 레짐 대시보드")

    master = regime.get("master","Unknown")
    score  = regime.get("score",0)

    if "강한 Risk-On" in master:
        st.success(f"## {master}  (종합 점수: {score:+.2f})")
    elif "Risk-On" in master:
        st.success(f"## {master}  (종합 점수: {score:+.2f})")
    elif "강한 Risk-Off" in master:
        st.error(f"## {master}  (종합 점수: {score:+.2f})")
    elif "Risk-Off" in master:
        st.warning(f"## {master}  (종합 점수: {score:+.2f})")
    else:
        st.info(f"## {master}  (종합 점수: {score:+.2f})")

    col1, col2 = st.columns(2)
    col1.markdown(f"**선호 자산**: {regime.get('preferred','-')}")
    col2.markdown(f"**주의 자산**: {regime.get('avoid','-')}")

    r1,r2,r3 = st.columns(3)
    r1.metric("유동성",  regime.get("liquidity","-"))
    r2.metric("변동성",  regime.get("vol","-"), f"VIX {vix:.1f}")
    r3.metric("신용",    regime.get("credit","-"), f"HY {regime.get('hy',0):.2f}%")
    r4,r5,r6 = st.columns(3)
    r4.metric("금융환경",regime.get("fin","-"),   f"NFCI {regime.get('nfci',0):.2f}")
    r5.metric("금리커브",regime.get("curve","-"),  f"10Y-2Y {regime.get('curve_val',0):.2f}%")
    r6.metric("인플레",  regime.get("inflation","-"), f"CPI {regime.get('cpi_yoy',0):.1f}%")
    r7,r8,_ = st.columns(3)
    r7.metric("금리방향",regime.get("rates","-"), f"10Y {regime.get('dgs10',0):.2f}%")
    r8.metric("M2 성장", regime.get("m2","-"),    f"{regime.get('m2_yoy',0):.1f}% YoY")

    if buffett and "ratio" in buffett:
        st.markdown("### 버핏지표")
        st.info(f"버핏지표: **{buffett.get('ratio',0)*100:.0f}%** → {buffett.get('valuation','')}\n\n계산식: {buffett.get('method','-')} / 기준일: {buffett.get('date','-')} / 주식가치: ${buffett.get('equity_bn',0):,.0f}B / GDP: ${buffett.get('gdp_bn',0):,.0f}B\n\n{buffett.get('note','')}")
    elif buffett and "error" in buffett:
        st.warning(f"버핏지표 계산 실패: {buffett.get('error')}")

    st.markdown("### 리스크 플래그")
    for emoji, msg in risk_flags:
        if emoji == "🚨":  st.error(f"{emoji} {msg}")
        elif emoji == "✅": st.success(f"{emoji} {msg}")
        else:               st.warning(f"{emoji} {msg}")

    col_a, col_b = st.columns(2)
    with col_a:
        if "BAMLH0A0HYM2" in macro_df.columns:
            st.markdown("#### 하이일드 스프레드")
            st.line_chart(macro_df[["BAMLH0A0HYM2"]].tail(365), height=250)
    with col_b:
        if "NFCI" in macro_df.columns:
            st.markdown("#### 금융환경지수 (NFCI)")
            st.line_chart(macro_df[["NFCI"]].tail(365), height=250)

# ───────── ⑤ 섹터 로테이션 ─────────
with tabs[4]:
    st.markdown("### 🔁 섹터 로테이션 분석")
    if sector_rank.empty:
        st.error("섹터 데이터를 불러오지 못했습니다.")
    else:
        st.success(f"선택 섹터: **{', '.join(sel_sectors)}**")

        # PER 컬럼 추가
        display_rank = sector_rank.copy()
        display_rank["PER"] = display_rank["Sector"].map(sector_pe)
        display_rank["PER 평가"] = display_rank["PER"].apply(
            lambda x: pe_valuation_text(x) if pd.notna(x) else "N/A"
        )

        st.dataframe(
            display_rank[["Sector","ETF","Score","1W","1M","3M","RS_1M","RS_3M","VolSurge","Vol20","MacroFit","GeoNewsFit","PEPenalty","PER","PER 평가"]],
            hide_index=True, use_container_width=True,
            column_config={
                "Score":    st.column_config.NumberColumn("Score",   format="%.3f"),
                "1W":       st.column_config.NumberColumn("1W",      format="%+.2%"),
                "1M":       st.column_config.NumberColumn("1M",      format="%+.2%"),
                "3M":       st.column_config.NumberColumn("3M",      format="%+.2%"),
                "RS_1M":    st.column_config.NumberColumn("RS 1M",   format="%+.2%"),
                "RS_3M":    st.column_config.NumberColumn("RS 3M",   format="%+.2%"),
                "VolSurge": st.column_config.NumberColumn("VolSurge",format="%.2fx"),
                "Vol20":    st.column_config.NumberColumn("Vol20",   format="%.2%"),
                "MacroFit": st.column_config.NumberColumn("MacroFit",format="%+.2f"),
                "GeoNewsFit": st.column_config.NumberColumn("GeoNewsFit",format="%+.2f"),
                "PEPenalty": st.column_config.NumberColumn("PEPenalty",format="%+.2f"),
                "PER":      st.column_config.NumberColumn("PER",     format="%.1f"),
                "PER 평가": st.column_config.TextColumn("PER 평가"),
            }
        )

        # PER 경고
        if sector_pe:
            overvalued = [(s, pe) for s, pe in sector_pe.items() if pe > 30]
            if overvalued:
                for s, pe in overvalued[:3]:
                    st.warning(f"⚠️ {s}: PER {pe:.1f} — 역사적 고평가 구간. 모멘텀 투자 시 주의.")

        st.bar_chart(sector_rank.set_index("Sector")["Score"], height=300)

        st.markdown("### 상위 섹터 내 종목")
        if not stock_rank.empty:
            st.dataframe(
                stock_rank[["Ticker","Sector","Score","Last","1W","1M","3M","VolSurge","Vol20","MDD126"]],
                hide_index=True, use_container_width=True,
                column_config={
                    "Score":    st.column_config.NumberColumn("Score",   format="%.3f"),
                    "Last":     st.column_config.NumberColumn("Last",    format="$%.2f"),
                    "1W":       st.column_config.NumberColumn("1W",      format="%+.2%"),
                    "1M":       st.column_config.NumberColumn("1M",      format="%+.2%"),
                    "3M":       st.column_config.NumberColumn("3M",      format="%+.2%"),
                    "VolSurge": st.column_config.NumberColumn("VolSurge",format="%.2fx"),
                    "Vol20":    st.column_config.NumberColumn("Vol20",   format="%.2%"),
                    "MDD126":   st.column_config.NumberColumn("MDD126",  format="%.2%"),
                }
            )

        if is_advanced and sector_pe:
            st.markdown("### 섹터 PER 밸류에이션 상세")
            pe_rows = []
            for sector, pe in sorted(sector_pe.items(), key=lambda x: x[1]):
                pe_rows.append({
                    "섹터": sector,
                    "ETF": SECTOR_ETFS.get(sector, ""),
                    "Trailing PER": pe,
                    "평가": pe_valuation_text(pe),
                    "스코어 페널티": pe_penalty_score(pe),
                })
            pe_df = pd.DataFrame(pe_rows)
            st.dataframe(
                pe_df, hide_index=True, use_container_width=True,
                column_config={
                    "Trailing PER":   st.column_config.NumberColumn("Trailing PER",  format="%.1f"),
                    "스코어 페널티": st.column_config.NumberColumn("스코어 페널티", format="%.2f"),
                }
            )
            st.caption("PER은 trailing 12개월 기준. 섹터마다 정상 PER 범위가 달라 절대값보다 역사적 맥락이 중요합니다.")

# ───────── ⑥ 한국 시장 ─────────
with tabs[5]:
    st.markdown("### 🇰🇷 한국 시장 분석")
    if not show_kr:
        st.info("사이드바에서 '한국 시장 포함'을 체크해주세요.")
    else:
        # 원달러 환율
        if "KRW=X" in global_close.columns:
            s = global_close["KRW=X"].dropna()
            if not s.empty:
                krw = float(s.iloc[-1])
                krw_1m = float(s.iloc[-21]) if len(s) >= 21 else krw
                st.metric("원/달러", f"{krw:,.1f}", f"1M {krw - krw_1m:+.1f}")

        # 한국 ETF 추이
        st.markdown("### 한국 ETF 추이")
        kr_chart = {}
        for name, ticker in KR_ETFS.items():
            if ticker in kr_close.columns:
                s = kr_close[ticker].dropna()
                if not s.empty:
                    kr_chart[name] = s / s.iloc[0] * 100
        if kr_chart:
            st.line_chart(pd.DataFrame(kr_chart).dropna(how="all"), height=300)

        # 한국 종목 현황
        st.markdown("### 한국 주요 종목")
        kr_rows = []
        for sector, tickers in KR_STOCKS.items():
            for t in tickers:
                if t in kr_close.columns:
                    s = kr_close[t].dropna()
                    if len(s) < 2:
                        continue
                    kr_rows.append({
                        "섹터": sector, "종목": t,
                        "현재가":   float(s.iloc[-1]),
                        "1M(%)":   pct_n(s,21)*100 if pd.notna(pct_n(s,21)) else np.nan,
                        "3M(%)":   pct_n(s,63)*100 if pd.notna(pct_n(s,63)) else np.nan,
                        "52W 최고": float(s.tail(252).max()),
                        "52W 최저": float(s.tail(252).min()),
                    })
        if kr_rows:
            st.dataframe(
                pd.DataFrame(kr_rows), hide_index=True, use_container_width=True,
                column_config={
                    "현재가":   st.column_config.NumberColumn("현재가",   format="%.0f"),
                    "1M(%)":   st.column_config.NumberColumn("1M(%)",   format="%+.2f%%"),
                    "3M(%)":   st.column_config.NumberColumn("3M(%)",   format="%+.2f%%"),
                    "52W 최고": st.column_config.NumberColumn("52W 최고",format="%.0f"),
                    "52W 최저": st.column_config.NumberColumn("52W 최저",format="%.0f"),
                }
            )

        # 한-미 상관관계
        if "^KS11" in global_close.columns and "^GSPC" in global_close.columns:
            kor = global_close["^KS11"].pct_change().dropna()
            us  = global_close["^GSPC"].pct_change().dropna()
            common = kor.index.intersection(us.index)
            if len(common) > 30:
                corr = float(kor.reindex(common).corr(us.reindex(common)))
                st.info(f"KOSPI ↔ S&P500 상관계수 (1년): **{corr:.2f}**")

        st.markdown("""
        #### 한국 시장 핵심 포인트
        - **외국인 수급**: 외국인 순매수 → KOSPI 상승 압력
        - **원달러 환율**: 달러 강세 = 원화 약세 = 외국인 이탈 우려
        - **반도체 사이클**: 삼성전자·SK하이닉스는 글로벌 메모리 사이클 동조
        - **중국 경제**: 한국 수출의 25% → 중국 PMI·경기 필수 확인
        """)

# ───────── ⑦ 크립토 ─────────
with tabs[6]:
    st.markdown("### ₿ 크립토 시장")
    if not show_crypto:
        st.info("사이드바에서 '크립토 포함'을 체크해주세요.")
    else:
        if crypto_dom:
            c1, c2, c3, c4 = st.columns(4)
            btc_dom = crypto_dom.get("btc", 0)
            c1.metric("BTC 도미넌스", f"{btc_dom:.1f}%",
                      "알트시즌 가능" if btc_dom < 45 else ("BTC 강세" if btc_dom > 55 else "중립"))
            c2.metric("ETH 도미넌스", f"{crypto_dom.get('eth',0):.1f}%", "")
            total_mc = crypto_dom.get("total_mc", 0)
            c3.metric("전체 시총", f"${total_mc/1e12:.2f}T" if total_mc > 1e12 else f"${total_mc/1e9:.0f}B", "")
            c4.metric("24h 시총 변화", f"{crypto_dom.get('mc_chg_24h',0):+.2f}%", "")

        crypto_rows = []
        for name, ticker in CRYPTO_TICKERS.items():
            if ticker not in crypto_close.columns:
                continue
            s = crypto_close[ticker].dropna()
            if len(s) < 2:
                continue
            crypto_rows.append({
                "코인": name, "현재가($)": float(s.iloc[-1]),
                "1일(%)": pct_n(s,1)*100  if len(s)>=2  else np.nan,
                "1주(%)": pct_n(s,7)*100  if len(s)>=7  else np.nan,
                "1M(%)":  pct_n(s,30)*100 if len(s)>=30 else np.nan,
                "3M(%)":  pct_n(s,90)*100 if len(s)>=90 else np.nan,
                "ATH 대비(%)": (float(s.iloc[-1])/float(s.max())-1)*100,
            })
        if crypto_rows:
            st.dataframe(
                pd.DataFrame(crypto_rows), hide_index=True, use_container_width=True,
                column_config={
                    "현재가($)":   st.column_config.NumberColumn("현재가",   format="$%,.0f"),
                    "1일(%)":      st.column_config.NumberColumn("1일",      format="%+.2f%%"),
                    "1주(%)":      st.column_config.NumberColumn("1주",      format="%+.2f%%"),
                    "1M(%)":       st.column_config.NumberColumn("1M",       format="%+.2f%%"),
                    "3M(%)":       st.column_config.NumberColumn("3M",       format="%+.2f%%"),
                    "ATH 대비(%)": st.column_config.NumberColumn("ATH 대비", format="%.1f%%"),
                }
            )

        crypto_chart = {}
        for name, ticker in CRYPTO_TICKERS.items():
            if ticker in crypto_close.columns:
                s = crypto_close[ticker].dropna()
                if not s.empty:
                    crypto_chart[name] = s / s.iloc[0] * 100
        if crypto_chart:
            st.line_chart(pd.DataFrame(crypto_chart).dropna(how="all"), height=300)

        m = regime.get("master","")
        if "Risk-On" in m:
            st.success("Risk-On 환경: 크립토는 위험자산으로 상대적으로 유리할 수 있습니다.")
        elif "Risk-Off" in m:
            st.warning("Risk-Off 환경: 크립토는 하락 압력을 받는 경향이 있습니다.")
        else:
            st.info("Mixed 환경: BTC 도미넌스와 유동성을 함께 확인하세요.")

# ───────── ⑧ 원자재 ─────────
with tabs[7]:
    st.markdown("### 🛢️ 원자재")
    if not show_comm:
        st.info("사이드바에서 '원자재 포함'을 체크해주세요.")
    else:
        comm_rows = []
        for name, ticker in COMMODITIES.items():
            if ticker not in comm_close.columns:
                continue
            s = comm_close[ticker].dropna()
            if len(s) < 2:
                continue
            comm_rows.append({
                "원자재": name, "현재가": float(s.iloc[-1]),
                "1M(%)": pct_n(s,21)*100 if pd.notna(pct_n(s,21)) else np.nan,
                "3M(%)": pct_n(s,63)*100 if pd.notna(pct_n(s,63)) else np.nan,
                "6M(%)": pct_n(s,126)*100 if pd.notna(pct_n(s,126)) else np.nan,
                "52W 최고": float(s.tail(252).max()),
                "52W 최저": float(s.tail(252).min()),
            })
        if comm_rows:
            st.dataframe(
                pd.DataFrame(comm_rows), hide_index=True, use_container_width=True,
                column_config={
                    "현재가":   st.column_config.NumberColumn("현재가",  format="%.2f"),
                    "1M(%)":   st.column_config.NumberColumn("1M(%)",  format="%+.2f%%"),
                    "3M(%)":   st.column_config.NumberColumn("3M(%)",  format="%+.2f%%"),
                    "6M(%)":   st.column_config.NumberColumn("6M(%)",  format="%+.2f%%"),
                    "52W 최고": st.column_config.NumberColumn("52W 최고",format="%.2f"),
                    "52W 최저": st.column_config.NumberColumn("52W 최저",format="%.2f"),
                }
            )

            norm = {}
            for name, ticker in COMMODITIES.items():
                if ticker in comm_close.columns:
                    s = comm_close[ticker].dropna()
                    if not s.empty:
                        norm[name] = s / s.iloc[0] * 100
            if norm:
                st.line_chart(pd.DataFrame(norm).dropna(how="all"), height=300)

        infl = regime.get("inflation","")
        if infl == "High":
            st.warning("고인플레이션: 금·원유·원자재가 헤지 수단으로 주목받을 수 있습니다.")
        elif regime.get("rates") == "Rising":
            st.info("금리 상승: 금은 기회비용 증가로 부담. 에너지·구리는 경기에 따라 다름.")
        else:
            st.info("원자재는 레짐 변화의 선행 신호로 관찰 가치가 있습니다.")

# ───────── ⑨ 포트폴리오 ─────────
with tabs[8]:
    st.markdown("### 🎯 포트폴리오 빌더")
    st.info(f"레짐: **{regime.get('master')}** | 동적 현금: **{cash_w:.0%}** | 방식: **{portfolio_mode}**")

    reason_df = build_portfolio_reason_table(p_weights, a2s, sector_rank, stock_rank, regime, geo_news_summary)

    st.markdown("### ✅ 추천 포트폴리오와 선택 이유")
    st.caption("각 자산이 왜 들어갔는지, 어떤 리스크를 확인해야 하는지 한 줄로 정리합니다.")
    st.dataframe(
        reason_df,
        hide_index=True,
        use_container_width=True,
        column_config={
            "비중": st.column_config.NumberColumn("비중", format="%.2%"),
            "선택 이유": st.column_config.TextColumn("선택 이유", width="large"),
            "확인할 리스크": st.column_config.TextColumn("확인할 리스크", width="large"),
        },
        height=360 if is_advanced else 260,
    )

    st.markdown("### 🧪 추천 신뢰도 & 포트폴리오 리스크 진단")
    d1, d2, d3, d4, d5 = st.columns(5)
    d1.metric("추천 신뢰도", f"{confidence_score}/100", confidence_label)
    d2.metric("예상 변동성", f"{portfolio_diag.get('Vol', np.nan):.1%}" if pd.notna(portfolio_diag.get('Vol', np.nan)) else "N/A")
    d3.metric("SPY 베타", f"{portfolio_diag.get('Beta', np.nan):.2f}" if pd.notna(portfolio_diag.get('Beta', np.nan)) else "N/A")
    d4.metric("추정 MDD", f"{portfolio_diag.get('MDD', np.nan):.1%}" if pd.notna(portfolio_diag.get('MDD', np.nan)) else "N/A")
    d5.metric("집중도 HHI", f"{portfolio_diag.get('HHI', np.nan):.2f}" if pd.notna(portfolio_diag.get('HHI', np.nan)) else "N/A")
    st.caption("신뢰도 차감/가산 이유: " + " · ".join(confidence_reasons))

    if is_advanced:
        risk_contrib = portfolio_diag.get("RiskContrib", pd.DataFrame())
        if isinstance(risk_contrib, pd.DataFrame) and not risk_contrib.empty:
            st.markdown("#### 자산별 리스크 기여도")
            st.dataframe(
                risk_contrib, hide_index=True, use_container_width=True,
                column_config={
                    "비중": st.column_config.NumberColumn("비중", format="%.2%"),
                    "리스크 기여도": st.column_config.NumberColumn("리스크 기여도", format="%.2%"),
                }
            )
        corr = portfolio_diag.get("Corr", pd.DataFrame())
        if isinstance(corr, pd.DataFrame) and not corr.empty:
            st.markdown("#### 자산 상관관계 히트맵")
            fig_corr = px.imshow(corr, text_auto=".2f", color_continuous_scale="RdBu", zmin=-1, zmax=1)
            fig_corr.update_layout(height=430, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig_corr, use_container_width=True)

    col1, col2 = st.columns([4, 4])
    with col1:
        st.markdown("**자산 비중**")
        fig, ax = plt.subplots(figsize=(4,4))
        fig.patch.set_alpha(0)
        ax.pie(p_weights.values(), labels=p_weights.keys(), autopct="%1.1f%%", textprops={"fontsize":8})
        ax.add_artist(plt.Circle((0,0),0.55,fc="#0b0e14"))
        st.pyplot(fig)
    with col2:
        st.markdown("**섹터 익스포저**")
        if sec_exp:
            fig2, ax2 = plt.subplots(figsize=(4,4))
            fig2.patch.set_alpha(0)
            ax2.pie(sec_exp.values(), labels=sec_exp.keys(), autopct="%1.1f%%", textprops={"fontsize":8})
            ax2.add_artist(plt.Circle((0,0),0.55,fc="#0b0e14"))
            st.pyplot(fig2)

    if not mpt_cloud.empty and is_advanced:
        st.markdown("### MPT 시뮬레이션")
        fig_mpt = px.scatter(
            mpt_cloud, x="Volatility", y="Return", color="Sharpe",
            color_continuous_scale="RdYlGn",
            labels={"Volatility":"연율화 변동성","Return":"연율화 수익률"},
        )
        fig_mpt.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", height=350)
        st.plotly_chart(fig_mpt, use_container_width=True)
    elif not mpt_cloud.empty:
        st.info("MPT 시뮬레이션 산점도는 Advanced 모드에서 표시됩니다.")

    st.markdown("### 리스크 플래그")
    for emoji, msg in risk_flags:
        if emoji == "🚨":  st.error(f"{emoji} {msg}")
        elif emoji == "✅": st.success(f"{emoji} {msg}")
        else:               st.warning(f"{emoji} {msg}")

# ───────── ⑩ 내 포트폴리오 ─────────
with tabs[9]:
    st.markdown("### 📋 내 포트폴리오 vs 추천 포트폴리오")
    st.caption("사이드바에서 '내 포트폴리오 입력'에 현재 보유 종목을 입력하면 추천 포트폴리오와 차이를 비교합니다.")

    if not my_portfolio:
        st.info("사이드바 '내 포트폴리오 입력'에 보유 종목을 입력해주세요.\n\n예시:\n```\nQQQ:30\nNVDA:15\nGLD:10\nTLT:15\nCASH:30\n```")
    else:
        st.markdown("#### 입력된 내 포트폴리오")
        my_df = pd.DataFrame([
            {"자산": k, "비중": v, "섹터": a2s.get(k, ETF_TO_SECTOR.get(k, "기타")) if k != "CASH" else "현금"}
            for k, v in sorted(my_portfolio.items(), key=lambda x: x[1], reverse=True)
        ])
        mc1, mc2 = st.columns(2)
        with mc1:
            st.dataframe(
                my_df, hide_index=True, use_container_width=True,
                column_config={"비중": st.column_config.NumberColumn("비중", format="%.1%")}
            )
        with mc2:
            fig_my, ax_my = plt.subplots(figsize=(4,4))
            fig_my.patch.set_alpha(0)
            ax_my.pie(my_portfolio.values(), labels=my_portfolio.keys(),
                      autopct="%1.1f%%", textprops={"fontsize":8})
            ax_my.add_artist(plt.Circle((0,0),0.55,fc="#0b0e14"))
            st.pyplot(fig_my)

        st.markdown("#### 내 포트폴리오 vs 추천 포트폴리오 비교")
        comparison_df = compare_portfolios(my_portfolio, p_weights, a2s)
        st.dataframe(
            comparison_df, hide_index=True, use_container_width=True,
            column_config={
                "내 비중":   st.column_config.NumberColumn("내 비중",   format="%.1%"),
                "추천 비중": st.column_config.NumberColumn("추천 비중", format="%.1%"),
                "차이":      st.column_config.NumberColumn("차이",      format="%+.1%"),
                "조정 방향": st.column_config.TextColumn("조정 방향",   width="medium"),
            }
        )

        # 리밸런싱 금액 계산
        st.markdown("#### 리밸런싱 금액 계산")
        total_amount = st.number_input(
            "총 포트폴리오 금액 (달러 또는 원화)",
            min_value=100,
            value=10_000_000,
            step=100_000,
            help="본인 통화로 입력하면 각 자산별 매수/매도 금액이 계산됩니다.",
        )
        rebal_rows = []
        for _, row in comparison_df.iterrows():
            if abs(row["차이"]) < 0.01:
                continue
            amount = row["차이"] * total_amount
            rebal_rows.append({
                "자산": row["자산"],
                "현재": f"{row['내 비중']:.1%}",
                "목표": f"{row['추천 비중']:.1%}",
                "매매 금액": amount,
                "방향": "매수" if amount > 0 else "매도",
            })
        if rebal_rows:
            rebal_df = pd.DataFrame(rebal_rows)
            st.dataframe(
                rebal_df, hide_index=True, use_container_width=True,
                column_config={
                    "매매 금액": st.column_config.NumberColumn(
                        "매매 금액", format="%+,.0f"
                    ),
                }
            )
        st.warning("⚠️ 매매 금액은 참고용입니다. 실제 거래 시 수수료·세금·환율·최소 거래 단위를 반드시 확인하세요.")

# ───────── ⑪ 백테스트 ─────────
with tabs[10]:
    st.markdown("### 📈 섹터 로테이션 백테스트")

    # 비용 없음 vs 비용 있음 비교
    cost_info = f"거래비용 {bt_cost_bps}bps/회전율 1% (설정: 사이드바)"
    st.caption(f"매 월말 리밸런싱. {cost_info}")

    col_bt1, col_bt2 = st.columns(2)
    with col_bt1:
        bt_equity_nocost, _ = run_backtest(sector_close, start=bt_start, top_n=top_sector_n, cost_bps=0)
        if not bt_equity_nocost.empty:
            bt_equity_nocost = bt_equity_nocost.rename(columns={"섹터로테이션": "비용없음"})
    with col_bt2:
        bt_equity_cost, bt_log = run_backtest(sector_close, start=bt_start, top_n=top_sector_n, cost_bps=bt_cost_bps)

    if bt_equity_cost.empty:
        st.warning("데이터 부족. 분석 기간을 2y 또는 5y로 늘려보세요.")
    else:
        # 두 결과 합쳐서 비교 차트
        if not bt_equity_nocost.empty:
            compare_bt = pd.concat([
                bt_equity_nocost[["비용없음"]],
                bt_equity_cost[["섹터로테이션", "SPY"]].rename(columns={"섹터로테이션": f"비용{bt_cost_bps}bps"}),
            ], axis=1).dropna(how="all")
            st.line_chart(compare_bt, height=360)
        else:
            st.line_chart(bt_equity_cost, height=360)

        # 성과 비교표
        strat_r = bt_equity_cost["섹터로테이션"].pct_change().dropna()
        spy_r   = bt_equity_cost["SPY"].pct_change().dropna()

        stats_rows = [perf_stats(strat_r, rf_rate), perf_stats(spy_r, rf_rate)]
        stats_idx  = [f"섹터로테이션({bt_cost_bps}bps)", "SPY(벤치마크)"]

        if not bt_equity_nocost.empty:
            nocost_r = bt_equity_nocost["비용없음"].pct_change().dropna()
            stats_rows.insert(0, perf_stats(nocost_r, rf_rate))
            stats_idx.insert(0, "섹터로테이션(비용없음)")

        stats = pd.DataFrame(stats_rows, index=stats_idx)
        st.dataframe(
            stats, use_container_width=True,
            column_config={
                "CAGR":    st.column_config.NumberColumn("CAGR",    format="%.2%"),
                "Vol":     st.column_config.NumberColumn("변동성",  format="%.2%"),
                "Sharpe":  st.column_config.NumberColumn("Sharpe",  format="%.2f"),
                "Sortino": st.column_config.NumberColumn("Sortino", format="%.2f"),
                "MDD":     st.column_config.NumberColumn("MDD",     format="%.2%"),
                "WinRate": st.column_config.NumberColumn("승률",    format="%.2%"),
            }
        )

        # 비용 영향 요약
        if not bt_equity_nocost.empty:
            nocost_cagr = perf_stats(bt_equity_nocost["비용없음"].pct_change().dropna(), rf_rate)["CAGR"]
            cost_cagr   = perf_stats(strat_r, rf_rate)["CAGR"]
            if pd.notna(nocost_cagr) and pd.notna(cost_cagr):
                cost_drag = nocost_cagr - cost_cagr
                st.info(f"💡 거래비용 {bt_cost_bps}bps 적용 시 연간 CAGR 약 **{cost_drag:.2%}** 감소. "
                        f"회전율이 높은 전략일수록 비용 영향이 큽니다.")

        with st.expander("리밸런싱 로그 (비용 포함)"):
            st.dataframe(bt_log.tail(24), hide_index=True, use_container_width=True)

# ───────── ⑫ 지정학 뉴스 ─────────
with tabs[11]:
    st.markdown("### 🛰️ 지정학 뉴스·티커 뉴스 레이더")
    st.caption("SaveTicker 뉴스와 Google News RSS, 티커 뉴스를 함께 모아 지정학 이벤트가 포트폴리오 리스크에 미치는 영향을 점검합니다. 뉴스는 지연·누락될 수 있으므로 최종 판단 전 원문 확인이 필요합니다.")

    n1, n2, n3, n4 = st.columns(4)
    n1.metric("뉴스 기반 리스크", RISK_LEVEL_KO.get(geo_news_summary.get("level", "Low"), geo_news_summary.get("level", "Low")), f"Score {geo_news_summary.get('score',0)}/100")
    n2.metric("적용 지정학 리스크", effective_geo_risk, f"수동: {geo_risk}")
    n3.metric("주요 테마", geo_news_summary.get("top_themes", "-"))
    n4.metric("현금 비중", f"{cash_w:.0%}", "뉴스 반영 후")

    if auto_geo_news:
        if geo_news_summary.get("level") == "High":
            st.error(f"🚨 {geo_news_summary.get('summary')} — 방어 자산과 현금 비중을 더 보수적으로 해석해야 합니다.")
        elif geo_news_summary.get("level") == "Medium":
            st.warning(f"⚠️ {geo_news_summary.get('summary')} — 원자재, 달러, 금, 방산/에너지 노출을 함께 점검하세요.")
        else:
            st.success(f"✅ {geo_news_summary.get('summary')}")
    else:
        st.info("사이드바에서 '뉴스 기반 지정학 리스크 자동 반영'을 켜면 뉴스 점수가 현금 비중 계산에 반영됩니다.")

    st.markdown("### 🌐 지정학 뉴스 요약")
    st.caption(f"현재 뉴스 소스: {news_source_mode}. SaveTicker 상세 URL 직접 입력 + SaveTicker 색인 뉴스 자동 수집을 함께 사용합니다.")
    if geo_news_df.empty:
        st.warning("지정학 뉴스를 불러오지 못했거나 검색 결과가 없습니다. SaveTicker 메인 페이지는 동적 렌더링으로 목록이 비어 보일 수 있으니, 중요한 뉴스는 사이드바에 상세 URL을 직접 붙여넣어 주세요.")
    else:
        show_geo = geo_news_df.head(40).copy()
        display_cols = [c for c in ["NewsSource", "시간", "테마", "심각도", "RiskScore", "제목", "요약", "출처", "핵심키워드", "링크"] if c in show_geo.columns]
        st.dataframe(
            show_geo[display_cols],
            hide_index=True,
            use_container_width=True,
            column_config={
                "RiskScore": st.column_config.NumberColumn("RiskScore", format="%d"),
                "링크": st.column_config.LinkColumn("원문 링크"),
            },
            height=460,
        )
        st.download_button(
            "⬇️ 지정학 뉴스 CSV 저장",
            data=show_geo.to_csv(index=False).encode("utf-8-sig"),
            file_name="geopolitical_news_radar.csv",
            mime="text/csv",
        )

    st.markdown("### 🧾 관심 티커 뉴스")
    st.caption("사이드바의 '뉴스 추적 티커'와 현재 포트폴리오 후보 티커를 함께 확인합니다.")
    if ticker_news_df.empty:
        st.info("티커 뉴스를 불러오지 못했거나 표시할 뉴스가 없습니다. 티커명을 확인하거나 잠시 후 다시 시도하세요.")
    else:
        show_ticker_news = ticker_news_df.head(60).copy()
        st.dataframe(
            show_ticker_news[["Ticker", "시간", "심각도", "RiskScore", "제목", "출처", "핵심키워드", "링크"]],
            hide_index=True,
            use_container_width=True,
            column_config={
                "RiskScore": st.column_config.NumberColumn("RiskScore", format="%d"),
                "링크": st.column_config.LinkColumn("원문 링크"),
            },
            height=380,
        )
        st.download_button(
            "⬇️ 티커 뉴스 CSV 저장",
            data=show_ticker_news.to_csv(index=False).encode("utf-8-sig"),
            file_name="ticker_news_watchlist.csv",
            mime="text/csv",
        )

    st.markdown("### 🤖 LLM 지정학 리스크 브리핑")
    st.caption(f"공개 배포 보호를 위해 세션당 LLM 호출은 최대 {MAX_LLM_CALLS_PER_SESSION}회입니다. 남은 횟수: {llm_calls_remaining()}회")
    if not (gemini_key or anthropic_key):
        st.warning("사이드바에서 Gemini 또는 Anthropic API Key를 입력하면 뉴스 기반 브리핑을 생성할 수 있습니다.")
    news_question = st.text_area(
        "뉴스 기반 질문",
        value="현재 지정학 뉴스가 포트폴리오와 섹터 선택에 어떤 리스크를 주는지 초보자도 이해하게 설명해줘.",
        height=90,
    )
    if st.button("🛰️ 뉴스 리스크 AI 브리핑", disabled=(not bool(gemini_key or anthropic_key) or llm_calls_remaining() <= 0)):
        news_prompt = f"""
[뉴스 기반 지정학 리스크 요약]
{geo_news_summary}

[주요 지정학 뉴스]
{news_df_to_llm_context(geo_news_df, 12)}

[관심 티커 뉴스]
{news_df_to_llm_context(ticker_news_df, 12)}

[현재 매크로 레짐]
레짐: {regime.get('master')} | VIX: {vix:.1f} | 유동성: {regime.get('liquidity')} | 신용: {regime.get('credit')}
적용 지정학 리스크: {effective_geo_risk} | 현금 비중: {cash_w:.0%}
포트폴리오: {p_weights}

[사용자 질문]
{news_question}

출력 형식:
1. 지금 가장 중요한 지정학 이슈 3가지
2. 영향을 받을 수 있는 자산/섹터
3. 현재 포트폴리오에서 주의할 부분
4. 방어적으로 확인할 체크리스트
5. 데이터 한계
"""
        with st.spinner("뉴스 리스크 브리핑 생성 중..."):
            st.info(call_llm(SYSTEM_RISK, news_prompt, gemini_key, anthropic_key))

# ───────── ⑬ AI 분석 ─────────
with tabs[12]:
    st.markdown("### 🤖 AI 분석")
    st.caption(f"AI는 매수/매도를 단정하지 않습니다. 데이터 기반 해석과 리스크 설명만 제공합니다. 남은 LLM 호출: {llm_calls_remaining()}회")

    has_llm = bool(gemini_key or anthropic_key)
    if not has_llm:
        st.warning("사이드바에서 Gemini 또는 Anthropic API Key를 입력하세요.")

    analysis_type = st.radio(
        "분석 유형",
        ["리스크 분석", "섹터/종목 추천 이유", "자유 질문"],
        horizontal=True,
    )
    user_q = ""
    if analysis_type == "자유 질문":
        user_q = st.text_area(
            "질문 입력", height=100,
            placeholder="예: 지금 KOSPI와 나스닥 중 어느 쪽이 더 유리한가요?",
        )

    if st.button("🔎 AI 분석 실행", disabled=(not has_llm or llm_calls_remaining() <= 0)):
        macro_summary = {
            "레짐": regime.get("master"),
            "점수": regime.get("score"),
            "유동성": regime.get("liquidity"),
            "순유동성_1M변화": round(regime.get("net_liq_1m") or 0, 1),
            "VIX": vix,
            "인플레이션": regime.get("inflation"),
            "금리커브": regime.get("curve"),
            "신용": regime.get("credit"),
            "선호자산": regime.get("preferred"),
            "주의자산": regime.get("avoid"),
        }
        top_s = sector_rank.head(5)[["Sector","Score","RS_1M","RS_3M","MacroFit"]].to_string(index=False) if not sector_rank.empty else "N/A"
        top_t = stock_rank.head(8)[["Ticker","Sector","Score","1M","3M"]].to_string(index=False)         if not stock_rank.empty else "N/A"
        flags = "\n".join(f"{e} {m}" for e, m in risk_flags)
        geo_context = news_df_to_llm_context(geo_news_df, 8)
        ticker_news_context = news_df_to_llm_context(ticker_news_df, 8)

        if analysis_type == "리스크 분석":
            prompt = f"""
[매크로 레짐]
{macro_summary}

[상위 섹터]
{top_s}

[포트폴리오 비중]
{p_weights}

[추천 신뢰도와 포트폴리오 리스크]
신뢰도: {confidence_score}/100 ({confidence_label})
신뢰도 이유: {', '.join(confidence_reasons)}
예상 변동성: {portfolio_diag.get('Vol', np.nan)}
SPY 베타: {portfolio_diag.get('Beta', np.nan)}
추정 MDD: {portfolio_diag.get('MDD', np.nan)}
집중도 HHI: {portfolio_diag.get('HHI', np.nan)}

[리스크 플래그]
{flags}

[지정학 뉴스 요약]
{geo_news_summary}

[주요 지정학 뉴스]
{geo_context}

[관심 티커 뉴스]
{ticker_news_context}

[공포탐욕지수]
{fear_greed}

출력 형식:
1. 현재 레짐 요약 (초보자용)
2. 가장 큰 리스크 요인 3가지
3. 이 환경에서 주의할 자산
4. 모델 한계와 추가 확인 사항
"""
            system = SYSTEM_RISK

        elif analysis_type == "섹터/종목 추천 이유":
            prompt = f"""
[매크로 레짐]
{macro_summary}

[선택 섹터]
{', '.join(sel_sectors)}

[상위 섹터 랭킹]
{top_s}

[상위 종목 랭킹]
{top_t}

[포트폴리오]
{p_weights}

[추천 신뢰도와 포트폴리오 리스크]
신뢰도: {confidence_score}/100 ({confidence_label})
신뢰도 이유: {', '.join(confidence_reasons)}
예상 변동성: {portfolio_diag.get('Vol', np.nan)}
SPY 베타: {portfolio_diag.get('Beta', np.nan)}
추정 MDD: {portfolio_diag.get('MDD', np.nan)}
집중도 HHI: {portfolio_diag.get('HHI', np.nan)}

[지정학 뉴스 요약]
{geo_news_summary}

[주요 지정학 뉴스]
{geo_context}

[관심 티커 뉴스]
{ticker_news_context}

출력 형식:
1. 한 줄 결론
2. 섹터 선택 이유 (지표 근거)
3. 반대 시나리오 (틀릴 수 있는 조건)
4. 초보자 체크리스트
5. 모델 한계
"""
            system = SYSTEM_ANALYST

        else:
            prompt = f"""
[현재 시장 환경]
레짐: {regime.get('master')} | VIX: {vix:.1f}
인플레: {regime.get('inflation')} | 금리커브: {regime.get('curve')}
순유동성 1M변화: {round(regime.get('net_liq_1m') or 0, 1)}B
지정학 뉴스 요약: {geo_news_summary}
주요 지정학 뉴스: {geo_context}
관심 티커 뉴스: {ticker_news_context}

[추천 신뢰도와 포트폴리오 리스크]
신뢰도: {confidence_score}/100 ({confidence_label})
신뢰도 이유: {', '.join(confidence_reasons)}
예상 변동성: {portfolio_diag.get('Vol', np.nan)}
SPY 베타: {portfolio_diag.get('Beta', np.nan)}
추정 MDD: {portfolio_diag.get('MDD', np.nan)}
집중도 HHI: {portfolio_diag.get('HHI', np.nan)}

[사용자 질문]
{user_q}
"""
            system = SYSTEM_ANALYST

        with st.spinner("AI 분석 중..."):
            result_text = call_llm(system, prompt, gemini_key, anthropic_key)
            st.info(result_text)

    st.warning("⚠️ AI 해석은 참고용입니다. 실제 투자 전 반드시 추가 확인이 필요합니다.")

st.caption("Disclaimer: 연구·학습용 프로토타입입니다. 투자 조언이 아닙니다.")
# ───────── ⑭ 데이터 품질 ─────────
with tabs[13]:
    st.markdown("### 🔍 데이터 기준일 & 품질 점검")
    st.caption("각 FRED 지표의 마지막 업데이트 날짜를 확인합니다. v16은 일간/주간/월간/분기 지표별로 다른 허용 지연 기준을 적용합니다.")

    freshness = check_data_freshness(macro_df)
    if freshness:
        fresh_df = pd.DataFrame(freshness)
        stale_count = sum(1 for r in freshness if str(r.get("상태", "")).startswith("⚠️"))
        if stale_count > 0:
            st.warning(f"⚠️ {stale_count}개 지표가 각 지표별 허용 지연 기준을 초과했습니다. FRED 서버 상태, 발표 주기, 네트워크를 확인하세요.")
        else:
            st.success("✅ 모든 주요 지표가 각 지표별 발표 주기 기준으로 정상 범위입니다.")

        st.dataframe(
            fresh_df, hide_index=True, use_container_width=True,
            column_config={
                "지연(일)": st.column_config.NumberColumn("지연(일)", format="%d"),
                "허용 지연(일)": st.column_config.NumberColumn("허용 지연(일)", format="%d"),
                "상태": st.column_config.TextColumn("상태"),
            }
        )
    else:
        st.warning("데이터 기준일을 확인할 수 없습니다.")

    st.markdown("### 📋 공식 지표 검증표")
    audit_df = build_indicator_audit_table(macro_df, buffett)
    st.dataframe(
        audit_df, hide_index=True, use_container_width=True,
        column_config={
            "최신값(앱 단위)": st.column_config.NumberColumn("최신값(앱 단위)", format="%.4f"),
            "검증 링크": st.column_config.LinkColumn("검증 링크"),
        },
        height=460,
    )
    st.info("""
    **데이터 사실성 체크리스트**
    - WALCL: 연준 수요일 기준 주간 데이터. 1~2일 지연 정상.
    - WDTGAL/WTREGEN: TGA 잔고. 주간 데이터라 최대 7일 지연 정상.
    - RRPONTSYD: 일별 RRP. 1일 지연이 일반적.
    - BAMLH0A0HYM2: ICE BofA 하이일드 스프레드. 1일 지연.
    - CPIAUCSL: 월별 발표. 1~2개월 지연 정상.
    - 순유동성(Net Liquidity): WALCL - TGA - RRP로 계산하는 파생 지표입니다. 공식 명칭이 아닙니다.
    """)

    if sector_pe:
        st.markdown("### 섹터 PER 수집 현황")
        pe_status = pd.DataFrame([
            {"섹터": s, "ETF": SECTOR_ETFS.get(s,""), "Trailing PER": pe, "평가": pe_valuation_text(pe)}
            for s, pe in sorted(sector_pe.items(), key=lambda x: x[1])
        ])
        st.dataframe(
            pe_status, hide_index=True, use_container_width=True,
            column_config={"Trailing PER": st.column_config.NumberColumn("Trailing PER", format="%.1f")}
        )
        st.caption(f"PER 수집된 섹터: {len(sector_pe)}/{len(SECTOR_ETFS)}개. yfinance 제공 값이며 실시간이 아닌 지연 데이터입니다.")

    st.markdown("### 자동 새로고침 상태")
    if HAS_AUTOREFRESH:
        st.success("streamlit-autorefresh 설치됨. 사이드바에서 주기 설정 가능.")
    else:
        st.warning("streamlit-autorefresh 미설치. `pip install streamlit-autorefresh` 후 재시작하세요.")

