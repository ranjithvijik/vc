"""
Download the FREE public inputs used alongside PitchBook. Run this on a machine with internet:
    python -m src.data_sources.fetch_public_data --email you@university.edu

Sources
- SEC Form D data sets (quarterly ZIPs, 2008+): private offerings; a free proxy for deal counts and sizes.
- Damodaran (NYU Stern) price/sales and EV/sales by industry: a public-market valuation benchmark.
- FRED: rate series used as context for venture-debt spreads (prime rate, 10-year Treasury, Baa spread).
PitchBook and WRDS (CRSP / Thomson S12) data are licensed and must be exported by hand; see DATA_SOURCES.md.
"""
import argparse, io, re, time, zipfile
from pathlib import Path
import urllib.request
import pandas as pd

RAW = Path(__file__).resolve().parents[2] / "data" / "raw"
FORM_D_INDEX = "https://www.sec.gov/data-research/sec-markets-data/form-d-data-sets"
DAMODARAN_CURRENT = "https://pages.stern.nyu.edu/~adamodar/pc/datasets/psdata.xls"
DAMODARAN_ARCHIVE = "https://pages.stern.nyu.edu/~adamodar/pc/archives/psdata{yy}.xls"
FRED = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}"
FRED_SERIES = {"DPRIME": "prime_rate", "DGS10": "ust10y", "BAA10Y": "baa_spread"}


def _get(url, email, retries=3):
    # The SEC asks for a User-Agent that includes contact details, and at most 10 requests per second.
    req = urllib.request.Request(url, headers={"User-Agent": f"academic-replication {email}"})
    for k in range(retries):
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.read()
        except Exception as e:
            if k == retries - 1:
                raise
            time.sleep(2 * (k + 1))


def fetch_form_d(email, start=2008, end=2023):
    out = RAW / "form_d"; out.mkdir(parents=True, exist_ok=True)
    html = _get(FORM_D_INDEX, email).decode("utf-8", "ignore")
    links = sorted(set(re.findall(r'href="([^"]+?\.zip)"', html)))
    frames = []
    for link in links:
        m = re.search(r"(20\d\d)q([1-4])", link.lower())
        if not m or not (start <= int(m.group(1)) <= end):
            continue
        url = link if link.startswith("http") else "https://www.sec.gov" + link
        zip_path = out / Path(url).name
        if zip_path.exists() and zip_path.stat().st_size > 0 and zipfile.is_zipfile(zip_path):
            raw_zip = zip_path.read_bytes()
        else:
            raw_zip = _get(url, email)
            if not raw_zip or not zipfile.is_zipfile(io.BytesIO(raw_zip)):
                raise ValueError(f"Downloaded invalid or empty Form D ZIP payload from {url}")
            zip_path.write_bytes(raw_zip)
        z = zipfile.ZipFile(io.BytesIO(raw_zip))
        names = {Path(n).name.upper(): n for n in z.namelist()}
        if "OFFERING.TSV" in names and "FORMDSUBMISSION.TSV" in names:
            off = pd.read_csv(z.open(names["OFFERING.TSV"]), sep="\t", low_memory=False)
            sub = pd.read_csv(z.open(names["FORMDSUBMISSION.TSV"]), sep="\t", low_memory=False)
            frames.append(off.merge(sub, on="ACCESSIONNUMBER", how="left").assign(year=int(m.group(1)), quarter=int(m.group(2))))
        time.sleep(0.2)
    if frames:
        df = pd.concat(frames, ignore_index=True)
        df.to_parquet(out / "form_d_offerings.parquet") if _has_parquet() else df.to_csv(out / "form_d_offerings.csv", index=False)
        print(f"Form D: {len(df):,} offerings, {len(frames)} quarters")


def fetch_damodaran(start=2000, end=2024):
    out = RAW / "damodaran"; out.mkdir(parents=True, exist_ok=True)
    got = []
    for y in range(start, end + 1):
        try:
            (out / f"psdata_{y}.xls").write_bytes(_get(DAMODARAN_ARCHIVE.format(yy=f"{y % 100:02d}"), "n/a"))
            got.append(y)
        except Exception:
            pass  # archive coverage/naming varies by year
    (out / "psdata_current.xls").write_bytes(_get(DAMODARAN_CURRENT, "n/a"))
    print(f"Damodaran P/S: archive years {got}, plus the current file")


def fetch_fred():
    out = RAW / "fred"; out.mkdir(parents=True, exist_ok=True)
    dfs = []
    for sid, name in FRED_SERIES.items():
        s = pd.read_csv(io.BytesIO(_get(FRED.format(sid=sid), "n/a")))
        s.columns = ["date", name]
        s["date"] = pd.to_datetime(s["date"]); s[name] = pd.to_numeric(s[name], errors="coerce")
        dfs.append(s.set_index("date").resample("QE").mean())
    q = pd.concat(dfs, axis=1).reset_index()
    q["year"], q["quarter"] = q["date"].dt.year, q["date"].dt.quarter
    q.to_csv(out / "fred_quarterly.csv", index=False)
    print(f"FRED: {len(q)} quarters")


def _has_parquet():
    try:
        import pyarrow  # noqa
        return True
    except ImportError:
        return False


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--email", required=True, help="contact e-mail for the SEC User-Agent header")
    ap.add_argument("--skip", nargs="*", default=[], choices=["formd", "damodaran", "fred"])
    a = ap.parse_args()
    if "fred" not in a.skip: fetch_fred()
    if "damodaran" not in a.skip: fetch_damodaran()
    if "formd" not in a.skip: fetch_form_d(a.email)
