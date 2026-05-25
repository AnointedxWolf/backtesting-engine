"""
Data fetcher — wraps yfinance to return a clean daily OHLCV DataFrame.

SSL note (Windows):
  yfinance 1.3+ uses curl_cffi as its HTTP backend. curl_cffi has its own
  TLS stack separate from Python's ssl module, so truststore.inject_into_ssl()
  alone doesn't fix the Windows certificate-store problem. The fix is:
  1. Build a combined PEM bundle (certifi Mozilla certs + Windows CA store certs).
  2. Write it to a temp file.
  3. Set CURL_CA_BUNDLE to that path before yfinance makes any connections.
  curl_cffi reads CURL_CA_BUNDLE lazily (on first connection), so setting the
  env var here — before any download calls — is sufficient.

yfinance reliability:
  yfinance occasionally returns an empty DataFrame for valid tickers (network
  hiccup, Yahoo rate-limit, bad date range). All callers must check for an
  empty return rather than assuming data arrived.
"""

import base64
import os
import ssl
import tempfile

import certifi
import truststore

truststore.inject_into_ssl()  # patches Python ssl module for the Anthropic SDK

# Build combined cert bundle: certifi (Mozilla roots) + Windows CA store.
# curl_cffi reads CURL_CA_BUNDLE at connection time, so set it before any
# yfinance import or download call.
def _build_combined_bundle() -> str:
    bundle_path = os.path.join(tempfile.gettempdir(), "yf_combined_ca_bundle.pem")
    with open(certifi.where(), "rb") as f:
        base = f.read()
    extra = b""
    for store in ("ROOT", "CA"):
        try:
            for cert, enc, _ in ssl.enum_certificates(store):
                if enc == "x509_asn":
                    extra += (
                        b"-----BEGIN CERTIFICATE-----\n"
                        + base64.encodebytes(cert)
                        + b"-----END CERTIFICATE-----\n"
                    )
        except Exception:
            pass  # non-Windows platforms won't have enum_certificates
    with open(bundle_path, "wb") as f:
        f.write(base + extra)
    return bundle_path

_BUNDLE_PATH = _build_combined_bundle()
os.environ["CURL_CA_BUNDLE"]     = _BUNDLE_PATH
os.environ["REQUESTS_CA_BUNDLE"] = _BUNDLE_PATH
os.environ["SSL_CERT_FILE"]      = _BUNDLE_PATH

import pandas as pd
import yfinance as yf  # imported after CURL_CA_BUNDLE is set


def fetch_ohlcv(ticker: str, start: str, end: str) -> pd.DataFrame:
    """Fetch daily OHLCV bars for *ticker* between *start* and *end* (ISO dates).

    Returns a DataFrame with columns [open, high, low, close, volume] indexed
    by date (DatetimeIndex, UTC-naive). Returns an empty DataFrame if yfinance
    returns no data — callers must handle that case.
    """
    raw = yf.download(
        ticker,
        start=start,
        end=end,
        interval="1d",
        auto_adjust=True,   # adjusts for splits/dividends — prices are comparable across time
        progress=False,
        threads=False,
    )

    if raw.empty:
        return pd.DataFrame()

    df = raw.copy()
    # yfinance returns MultiIndex columns like ("Close", "AAPL") — flatten to lowercase
    df.columns = [
        c[0].lower() if isinstance(c, tuple) else c.lower()
        for c in df.columns
    ]

    df = df[["open", "high", "low", "close", "volume"]].dropna(subset=["close"])
    df.index = pd.to_datetime(df.index).tz_localize(None)
    df.index.name = "date"

    return df
