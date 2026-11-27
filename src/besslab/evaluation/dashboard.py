"""Render a digest JSON into a self-contained HTML dashboard (inline data, no server needed)."""
from __future__ import annotations

import html
import json
from pathlib import Path

TEMPLATE = Path(__file__).parent / 'templates' / 'dashboard.html'


def default_title(digest: dict) -> str:
    year = digest['period']['start'][:4]
    kpis = [r['kpis'] for r in digest['runs']]
    parts = ((['FCR'] if any('fcr_reserved_mwh' in k or 'capacity_result_eur_fcr' in k for k in kpis) else [])
             + (['aFRR'] if any('capacity_result_eur_afrr' in k or 'afrr_pos_reserved_mwh' in k for k in kpis) else []) + ['DA'])
    if any('trade_result_eur_ida1' in k for k in kpis):
        parts.append('IDA')
    if any('trade_result_eur_idc' in k or 'idc_orders' in k for k in kpis):
        parts.append('IDC')
    return f'Zyklenbudget {" + ".join(parts)} {year}' if len(parts) > 1 else f'Zyklenbudget Day-ahead {year}'


def write_dashboard(digest_path, out_html, title: str | None = None) -> Path:
    raw = Path(digest_path).read_text(encoding='utf-8')
    title = html.escape(title or default_title(json.loads(raw)))
    page = TEMPLATE.read_text(encoding='utf-8').replace('__TITLE__', title).replace('__DIGEST_JSON__', raw.replace('</', '<\\/'))
    out = Path(out_html)
    out.write_text(page, encoding='utf-8')
    return out
