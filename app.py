import os
import re
import time
import random
import json
import logging
import datetime as dt
from dataclasses import dataclass
from typing import Dict, List, Optional, Set
from concurrent.futures import ThreadPoolExecutor

import requests
import pandas as pd
import numpy as np

# --- 3rd Party Integrations ---
try:
    import yfinance as yf
except ImportError:
    yf = None
try:
    from bs4 import BeautifulSoup
except ImportError:
    BeautifulSoup = None
try:
    import ollama
except ImportError:
    ollama = None

# ==========================================
# --- CONFIGURATION & LOGGING ---
# ==========================================
# SEC requires a specific User-Agent format: "Name contact@email.com"
SEC_USER_AGENT = "Vaclemor vaclemor@gmail.com"
NTFY_TOPIC = "abdullah_8k_quantum_v1" 
LLM_MODEL = "llama3" 
MIN_DOLLAR_VOLUME = 1_000_000 
POLLING_INTERVAL = 60 

# Setup Logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    handlers=[logging.FileHandler("scanner.log"), logging.StreamHandler()]
)
logger = logging.getLogger(__name__)

SEC_HEADERS = {"User-Agent": SEC_USER_AGENT, "Accept-Encoding": "gzip, deflate"}
BASE_SLEEP = 0.6 
HISTORY_FILE = "processed_filings.json"

_session = requests.Session()

@dataclass
class Filing:
    cik: int
    company: str
    form: str
    accession: str
    link: str

# --- PERSISTENCE ---
def load_history() -> Set[str]:
    if os.path.exists(HISTORY_FILE):
        try:
            with open(HISTORY_FILE, "r") as f:
                return set(json.load(f))
        except Exception as e:
            logger.error(f"Failed to load history: {e}")
    return set()

def save_history(history: Set[str]):
    try:
        with open(HISTORY_FILE, "w") as f:
            json.dump(list(history), f)
    except Exception as e:
        logger.error(f"Failed to save history: {e}")

# --- SEC DATA FETCHING ---
def _sec_get(url: str):
    """Safe GET request with rate limiting and error logging."""
    time.sleep(BASE_SLEEP + random.uniform(0.1, 0.3))
    try:
        r = _session.get(url, headers=SEC_HEADERS, timeout=15)
        if r.status_code != 200:
            logger.warning(f"SEC Access Error: {r.status_code} for {url}")
            return None
        return r
    except Exception as e:
        logger.error(f"Request Exception for {url}: {e}")
        return None

def fetch_live_8ks() -> List[Filing]:
    """Pulls and parses the SEC Atom feed with robust regex."""
    url = "https://www.sec.gov/cgi-bin/browse-edgar?action=getcurrent&type=8-K&output=atom"
    r = _sec_get(url)
    if not r or not BeautifulSoup: return []
    
    soup = BeautifulSoup(r.content, "xml")
    entries = soup.find_all("entry")
    filings = []
    
    for entry in entries:
        try:
            title_text = entry.title.text
            # Regex to find 10-digit CIK inside parentheses
            cik_match = re.search(r"\((\d{10})\)", title_text)
            if not cik_match:
                continue
                
            cik = int(cik_match.group(1))
            # Extract company name (usually before the first dash or parenthesis)
            company = title_text.split(" - ")[1].split(" (")[0] if " - " in title_text else "Unknown"
            
            link = entry.link["href"]
            # accession is the unique ID in the URL
            accession = link.split("/")[-1].replace(".txt", "")
            
            filings.append(Filing(cik, company, "8-K", accession, link))
        except Exception as e:
            logger.debug(f"Failed to parse entry: {e}")
            continue
            
    return filings

def load_cik_to_ticker() -> Dict[int, str]:
    logger.info("Updating CIK-to-Ticker map...")
    r = _sec_get("https://www.sec.gov/files/company_tickers_exchange.json")
    if not r: return {}
    try:
        data = r.json()
        # Some SEC JSONs use 'data' as a list of lists
        if "data" in data and "fields" in data:
            cik_idx = data["fields"].index("cik")
            ticker_idx = data["fields"].index("ticker")
            return {int(row[cik_idx]): str(row[ticker_idx]).upper() for row in data["data"]}
    except Exception as e:
        logger.error(f"CIK Map Parse Error: {e}")
    return {}

# --- ANALYSIS ENGINE ---
def market_metrics(ticker: str):
    if not yf or "CIK-" in ticker: return None
    try:
        t = yf.Ticker(ticker)
        hist = t.history(period="5d", interval="1d")
        if hist.empty or len(hist) < 2:
            logger.warning(f"Insufficient price data for {ticker}")
            return None
            
        today = hist.iloc[-1]
        prev_days = hist.iloc[:-1]
        vol_avg = prev_days['Volume'].mean()
        
        # Avoid division by zero
        rvol = today['Volume'] / vol_avg if vol_avg > 0 else 1.0
        
        return {
            "price": today['Close'],
            "rvol": rvol,
            "dollar_vol": today['Close'] * today['Volume'],
            "rel_pos": (today['Close'] - today['Low']) / (today['High'] - today['Low']) if (today['High'] - today['Low']) > 0 else 0.5,
            "short_pct": t.info.get("shortPercentOfFloat", 0) * 100
        }
    except Exception as e:
        logger.error(f"yFinance Error for {ticker}: {e}")
        return None

def classify_8k(link, ticker):
    r = _sec_get(link)
    if not r or not BeautifulSoup or not ollama: return None
    try:
        # Clean text for LLM
        soup = BeautifulSoup(r.text, "html.parser")
        text = re.sub(r"\s+", " ", soup.get_text())[:12000]
        
        prompt = (f"Analyze 8-K for {ticker}. Focus on financial impact. "
                  "Return ONLY JSON: {\"materiality\": 0-1, \"sentiment\": -1 to 1, \"summary\": \"<15 words\"}")
        
        resp = ollama.chat(
            model=LLM_MODEL, 
            messages=[{"role": "user", "content": prompt + "\n\n" + text}],
            format="json"
        )
        return json.loads(resp['message']['content'])
    except Exception as e:
        logger.error(f"LLM Classification Error for {ticker}: {e}")
        return None

def send_phone_alert(ticker, signal, summary, vec):
    if not NTFY_TOPIC or NTFY_TOPIC == "CHANGE_THIS": return
    title = f"{signal}: {ticker} (Alpha: {vec:.2f})"
    try:
        requests.post(
            f"https://ntfy.sh/{NTFY_TOPIC}", 
            data=summary.encode('utf-8'), 
            headers={"Title": title, "Priority": "high", "Tags": "rocket"}
        )
    except Exception as e:
        logger.error(f"Alert failed: {e}")

# --- PROCESSING LOGIC ---
def process_filing(f: Filing, cik2ticker: Dict[int, str]):
    ticker = cik2ticker.get(f.cik)
    if not ticker:
        # No ticker usually means OTC, private, or a fund (untradeable for this strat)
        return f.accession

    metrics = market_metrics(ticker)
    if not metrics:
        return f.accession
        
    ai = classify_8k(f.link, ticker)
    if not ai:
        return f.accession
        
    vec = ai.get("materiality", 0) * ai.get("sentiment", 0)
    signal = "VOID"

    # --- STRATEGY LOGIC ---
    if vec > 0.1 and metrics['rel_pos'] >= 0.70 and metrics['rvol'] > 1.5:
        signal = "LONG (Gap & Go)"
        if metrics['short_pct'] > 15: 
            signal = "LONG (SQUEEZE)"

    if signal != "VOID":
        if metrics['dollar_vol'] < MIN_DOLLAR_VOLUME: 
            signal = f"LOW VOL: {signal}"
            
        logger.info(f"!!! TRIGGER: {ticker} | {signal} | Alpha: {vec:.2f}")
        send_phone_alert(ticker, signal, ai.get("summary", "No summary"), vec)
    else:
        logger.info(f"[-] {ticker} parsed: Neutral/Low Alpha ({vec:.2f})")
            
    return f.accession

def run_scanner():
    logger.info(">>> 8-K QUANTUM LIVE MONITOR ONLINE <<<")
    send_phone_alert("SYSTEM", "HEARTBEAT", "Scanner started successfully.", 0.0)
    
    cik_map = load_cik_to_ticker()
    history = load_history()

    while True:
        cycle_start = dt.datetime.now()
        logger.info(f"Cycle started at {cycle_start.strftime('%H:%M:%S')}")
        
        try:
            all_live = fetch_live_8ks()
            new_filings = [f for f in all_live if f.accession not in history]
            
            logger.info(f"Found {len(all_live)} filings, {len(new_filings)} are new.")

            if new_filings:
                # Use fewer workers if you hit 403 errors frequently
                with ThreadPoolExecutor(max_workers=3) as exe:
                    results = list(exe.map(lambda f: process_filing(f, cik_map), new_filings))
                    
                    # Update history with processed accessions
                    processed_ids = [r for r in results if r]
                    history.update(processed_ids)
                    save_history(history)
            
        except Exception as e:
            logger.error(f"Critical Loop Error: {e}")
        
        # Periodically refresh CIK map (once an hour)
        if cycle_start.minute == 0:
            cik_map = load_cik_to_ticker()

        time.sleep(POLLING_INTERVAL)

if __name__ == "__main__":
    try:
        run_scanner()
    except KeyboardInterrupt:
        logger.info("Scanner shut down by user.")