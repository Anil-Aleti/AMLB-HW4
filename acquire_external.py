"""Collect dated SEC filing excerpts; this is NOT needed for offline reproduction.

Set SEC_USER_AGENT to your own name and email. Requests are serial and spaced
at least 0.2 seconds apart (strictly fewer than 10 requests/second).
Only filing metadata is read from today's submissions endpoint; no current SIC,
description, financial facts, or other current company attributes become features.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import time
import warnings
from urllib.parse import urljoin

import pandas as pd
import requests
from bs4 import BeautifulSoup, XMLParsedAsHTMLWarning
from lxml import html

warnings.filterwarnings('ignore', category=XMLParsedAsHTMLWarning)

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / '.cache' / 'sec'


class SEC:
    def __init__(self):
        agent = os.environ.get('SEC_USER_AGENT', '')
        if '@' not in agent or len(agent.split()) < 2:
            raise RuntimeError('Set SEC_USER_AGENT to your own name and email.')
        self.session = requests.Session()
        self.session.headers.update({'User-Agent': agent, 'Accept-Encoding': 'gzip, deflate'})
        self.last = 0.0
        CACHE.mkdir(parents=True, exist_ok=True)

    def get(self, url):
        path = CACHE / (hashlib.sha256(url.encode()).hexdigest() + '.bin')
        if path.exists():
            return path.read_bytes()
        for attempt in range(4):
            time.sleep(max(0.0, 0.22 - (time.monotonic() - self.last)))
            self.last = time.monotonic()
            response = self.session.get(url, timeout=60)
            if response.status_code == 429 or response.status_code >= 500:
                time.sleep(3 * (attempt + 1))
                continue
            response.raise_for_status()
            path.write_bytes(response.content)
            return response.content
        raise RuntimeError(f'SEC unavailable: {url}')

    def filings(self, cik, cutoff):
        payload = json.loads(self.get(f'https://data.sec.gov/submissions/CIK{int(cik):010d}.json'))
        parts = [pd.DataFrame(payload['filings']['recent'])]
        for history in payload['filings'].get('files', []):
            # Fetch only histories that could contain the desired pre-cutoff filing.
            if history['filingFrom'] <= cutoff and history['filingTo'] >= '2023-01-01':
                parts.append(pd.DataFrame(json.loads(self.get('https://data.sec.gov/submissions/' + history['name']))))
        frame = pd.concat(parts, ignore_index=True).drop_duplicates('accessionNumber')
        return frame.loc[(frame.filingDate <= cutoff) & (frame.filingDate >= '2023-01-01')]

    def document(self, cik, filing):
        base = f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{filing.accessionNumber.replace('-', '')}/"
        url = base + filing.primaryDocument
        raw = self.get(url)
        text = extract_text(raw)
        # Some submissions entries identify the inline-XBRL filing-fee exhibit
        # as primaryDocument. The archived filing index identifies the real form.
        if len(text) < 60000 and filing.form not in ['10-K', '20-F', '40-F']:
            index = BeautifulSoup(self.get(base + filing.accessionNumber + '-index.html'), 'lxml')
            for row in index.select('table.tableFile tr'):
                cells = row.find_all('td')
                if len(cells) >= 4 and cells[3].get_text(strip=True) == filing.form:
                    link = cells[2].find('a', href=True)
                    if link:
                        alternate = urljoin('https://www.sec.gov', link['href'])
                        if '/ix?doc=' in alternate:
                            alternate = 'https://www.sec.gov' + alternate.split('/ix?doc=', 1)[1]
                        if alternate != url:
                            raw2 = self.get(alternate)
                            text2 = extract_text(raw2)
                            if len(text2) > len(text):
                                url, raw, text = alternate, raw2, text2
        return url, raw, text


def extract_text(raw):
    document = html.fromstring(raw)
    for node in list(document.iter()):
        if isinstance(node.tag, str) and node.tag.lower() in ['script', 'style', 'ix:header', 'ix:hidden']:
            parent = node.getparent()
            if parent is not None:
                parent.remove(node)
    text = ' '.join(document.itertext()).replace('\u200b', '').replace('\ufeff', '').replace('\u00ad', '')
    return re.sub(r'\s+', ' ', text).strip()


def excerpts(text, established, stock_id=None):
    """Extract actual filing passages, never generated descriptions.

    Locate business sections rather than embedding risk factors or statements.
    A table-of-contents occurrence typically has a page number immediately after
    the title; exclude those and require a plausible paragraph after a heading.
    """
    # A split-font summary title in this filing defeats the general heading
    # matcher. The literal dated document's first business overview was audited.
    if stock_id == 'S175':
        audited = re.search(r'\bOverview\s+(?=Odyssey is a clinical-stage)', text)
        if audited:
            return text[audited.end():audited.end() + 20000], 'audited_business_overview'
    if established:
        patterns = [r'items?\s*1[.\s]*(?:and\s*2[.\s]*)?[\s:\u2014\-]*b\s*usiness\b', r'item\s*4[.\s:\u2014\-]+information on the company\b', r'business overview\b', r'(?-i:\bGENERAL\b)', r'\boverview\b']
    else:
        patterns = [r'(?-i:\bPROSPECTUS SUMMARY\b)', r'(?-i:\bSUMMARY\b)', r'prospectus summary\b', r'summary\s+of\s+the\s+prospectus\b', r'our company\b', r'business overview\b', r'our business\b', r'\boverview\b']
    candidates = []
    for priority, pattern in enumerate(patterns):
        for match in re.finditer(pattern, text, re.I):
            start = match.end()
            if not established and start > min(150000, 0.30 * len(text)):
                continue
            tail = text[start:start + 500]
            if re.match(r'\s*[.\u2026\s]*\d{1,3}(?:\s|$)', tail, re.I):
                continue
            if not re.match(r'^[\s:.]*(?:[A-Z]|[\u201c\u2018(\"][A-Z])', tail):
                continue
            if not established and re.match(r'\s*(?:CONSOLIDATED|SELECTED|HISTORICAL|COMBINED)\s+(?:FINANCIAL|AND)', tail):
                continue
            if not established and re.match(r'\s*Startups Act', tail):
                continue
            # Paragraphs have sentence structure; contents pages do not.
            paragraph = text[start:start + 10000]
            if len(re.findall(r'[.!?]\s+[A-Z]', paragraph[:1800])) < 3:
                continue
            candidates.append((priority, start, paragraph))
    # For prospectuses the summary is usually enough. For annual filings use
    # the business section; save two distinct passages for auditing/embedding.
    selected = []
    for _, start, paragraph in sorted(candidates):
        if all(abs(start - previous) > 8000 for previous, _ in selected):
            selected.append((start, paragraph))
        if len(selected) == (1 if established else 2):
            break
    if not selected:
        # Explicit, auditable fallback; avoid silently fabricating a description.
        return text[:18000], 'document_start_fallback'
    return '\n\n'.join(p for _, p in selected)[:20000], 'business_or_prospectus_summary'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--limit', type=int)
    parser.add_argument('--repair', action='store_true', help='Retry short prospectus amendments lacking a business section.')
    args = parser.parse_args()
    sec = SEC()
    companies = pd.read_csv(ROOT / 'data/companies.csv', keep_default_na=False)
    destination = ROOT / '.cache/external_text.parquet'
    records = pd.read_parquet(destination).to_dict('records') if destination.exists() else []
    if args.repair:
        records = [r for r in records if int(r['stock_id'][1:]) <= 100 or
                   (r['full_text_chars'] >= 60000 and r['extraction'] != 'document_start_fallback')]
    done = {r['stock_id'] for r in records}
    failures = []
    for company in companies.to_dict('records'):
        sid = company['stock_id']
        if sid in done:
            continue
        if args.limit and len(records) >= args.limit:
            break
        established = company['status'] == 'established'
        cutoff = '2025-06-30' if established else (pd.Timestamp(company['listing_date']) - pd.Timedelta(days=1)).strftime('%Y-%m-%d')
        try:
            filings = sec.filings(company['sec_cik'], cutoff)
            forms = ['10-K', '20-F', '40-F'] if established else ['S-1', 'S-1/A', 'F-1', 'F-1/A', '424B4']
            options = filings.loc[filings.form.isin(forms)].sort_values(['filingDate', 'accessionNumber'], ascending=False)
            if options.empty and not established:
                options = filings.loc[filings.form.isin(['10-K', '20-F', '40-F', 'S-3', 'F-3'])].sort_values('filingDate', ascending=False)
            if options.empty:
                raise RuntimeError('No eligible filing found')
            for _, filing in options.head(20).iterrows():
                url, raw, text = sec.document(company['sec_cik'], filing)
                excerpt, extraction = excerpts(text, established, sid)
                # A final amendment can contain only exhibits/Part II. Walk
                # backward to a complete, still strictly pre-IPO prospectus.
                if established or (len(text) >= 60000 and extraction != 'document_start_fallback'):
                    break
            record = dict(stock_id=sid, source_url=url, source_date=filing.filingDate,
                          cutoff=cutoff, form=filing.form, accession=filing.accessionNumber,
                          source_sha256=hashlib.sha256(raw).hexdigest(), text=excerpt,
                          extraction=extraction, full_text_chars=len(text))
            records.append(record)
            pd.DataFrame(records).to_parquet(destination, index=False)
            print(f'{sid} {company["ticker"]}: {filing.form} {filing.filingDate}, {len(text):,} chars, {extraction}', flush=True)
        except Exception as exc:
            failures.append((sid, str(exc)))
            print(f'FAILED {sid}: {exc}', flush=True)
    print(f'Collected {len(records)}/197 filings. Failures: {failures}', flush=True)


if __name__ == '__main__':
    main()
