"""Mortgage credit risk on Freddie Mac loans: PD, LGD and PSAK 71 / IFRS 9 ECL, printed as a bank risk report.

The app reads only aggregated files in app/data (built by src/export_app_data.py). Freddie Mac's terms restrict
redistribution of the loan-level data, so no loan-level rows are shipped with it.
"""
import base64
import json
from html import escape
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

HERE = Path(__file__).parent
DATA = HERE / "data"
REPO = "https://github.com/febrifaresi/mortgage-credit-risk"

PAPER, BAND, INK, INK2, RULE, RED = "#F9FBF6", "#E5EEDD", "#1E2B24", "#4A5A50", "#B7C4B1", "#B3261E"
BLUE, ORANGE, AQUA, YELLOW, GRAY = "#257de0", "#f47230", "#00b894", "#f2a600", "#9AA59D"
SERIF = "Source Serif 4, Georgia, serif"
MONO = "IBM Plex Mono, ui-monospace, monospace"
PAGES = ["Summary", "Vintages", "PD model", "LGD", "Scenario desk", "Scorecard", "Notes"]

st.set_page_config(page_title="Mortgage credit risk: PD, LGD, ECL", page_icon="🏦", layout="wide")


@st.cache_data
def font_faces() -> str:
    faces = [("Source Serif 4", 400, "normal", "source-serif-4-latin-400-normal"),
             ("Source Serif 4", 400, "italic", "source-serif-4-latin-400-italic"),
             ("Source Serif 4", 600, "normal", "source-serif-4-latin-600-normal"),
             ("Source Serif 4", 700, "normal", "source-serif-4-latin-700-normal"),
             ("IBM Plex Mono", 400, "normal", "ibm-plex-mono-latin-400-normal"),
             ("IBM Plex Mono", 500, "normal", "ibm-plex-mono-latin-500-normal"),
             ("IBM Plex Mono", 600, "normal", "ibm-plex-mono-latin-600-normal")]
    css = ""
    for fam, w, style, f in faces:
        b64 = base64.b64encode((HERE / "fonts" / f"{f}.woff2").read_bytes()).decode()
        css += (f"@font-face{{font-family:'{fam}';font-weight:{w};font-style:{style};font-display:swap;"
                f"src:url(data:font/woff2;base64,{b64}) format('woff2');}}\n")
    return css


st.markdown(f"<style>{font_faces()}</style>", unsafe_allow_html=True)
st.markdown(f"""
<style>
:root {{ --paper:{PAPER}; --band:{BAND}; --ink:{INK}; --ink2:{INK2}; --rule:{RULE}; --red:{RED}; }}
html, body, .stApp, .stMarkdown, p, li, label, input {{ font-family:'Source Serif 4', Georgia, serif; color:var(--ink); }}
.stApp {{ background:#E9EDE4; }}
header[data-testid="stHeader"] {{ background:transparent; }}
footer, #MainMenu {{ visibility:hidden; }}
/* continuous-form paper: green bars every three lines, tractor-feed holes down both margins */
.block-container {{ position:relative; max-width:1280px; margin:1.2rem auto 2rem; padding:2.2rem 4.2rem 3rem;
  background:
    radial-gradient(circle at 18px 12px, #E9EDE4 5.5px, #C9D2C3 6.5px, transparent 7px) left top / 36px 24px repeat-y,
    radial-gradient(circle at 18px 12px, #E9EDE4 5.5px, #C9D2C3 6.5px, transparent 7px) right top / 36px 24px repeat-y,
    repeating-linear-gradient(to bottom, var(--band) 0 72px, var(--paper) 72px 144px);
  box-shadow:0 1px 0 #C9D2C3, 0 0 0 1px #D3DBCE; }}
.block-container::before, .block-container::after {{ content:""; position:absolute; top:0; bottom:0; width:1px;
  border-left:1px dashed #B7C4B1; }}
.block-container::before {{ left:38px; }} .block-container::after {{ right:38px; }}
.runhead {{ font-family:'IBM Plex Mono', monospace; font-size:.78rem; color:var(--ink2); display:flex; justify-content:space-between;
  border-bottom:1px dashed var(--ink2); padding-bottom:6px; margin-bottom:1.4rem; gap:12px; flex-wrap:wrap; }}
h1.q {{ font-family:'Source Serif 4', serif !important; font-weight:700 !important; font-size:2.75rem !important; line-height:1.08 !important;
  margin:0 !important; padding:0 !important; color:var(--ink) !important; max-width:22ch; letter-spacing:-0.01em; }}
.head p.lede {{ font-size:1.12rem; line-height:1.55; color:#2E3B33; max-width:66ch; margin:.9rem 0 0; }}
.head p.lede b {{ color:var(--red); }}
/* ledgers */
table.ledger {{ border-collapse:collapse; width:100%; font-family:'IBM Plex Mono', monospace; font-size:.86rem; margin:.4rem 0 .4rem;
  font-variant-numeric:tabular-nums; }}
.ledger, .ledger tr, .ledger td, .ledger th {{ border-left:none !important; border-right:none !important; }}
.ledger th {{ border-top:none !important; white-space:nowrap; text-align:left; font-weight:500; color:var(--ink2); border-bottom:1px solid var(--ink); padding:6px 10px 5px; font-size:.78rem; }}
.ledger td {{ padding:6px 10px; border-top:none !important; border-bottom:1px dotted var(--rule) !important; white-space:nowrap; background:transparent; }}
.ledger {{ border:none !important; }}
.ledger-wrap {{ overflow-x:auto; -webkit-overflow-scrolling:touch; }}
.ledger td.r, .ledger th.r {{ text-align:right; }}
.ledger tr.total td {{ border-top:1px solid var(--ink); border-bottom:3px double var(--ink); font-weight:600; }}
.ledger td.neg {{ color:var(--red); }}
.ledger tr.hi td {{ background:rgba(179,38,30,.07); }}
.ledger caption {{ caption-side:top; text-align:left; font-family:'Source Serif 4', serif; font-weight:600; font-size:1.05rem;
  color:var(--ink); padding:0 0 4px; }}
/* navigation: job steps of the batch run */
.st-key-page div[data-testid="stRadio"] > label[data-testid="stWidgetLabel"] {{ display:none; }}
.st-key-page, .st-key-page div[data-testid="stRadio"] {{ width:100% !important; }}
.st-key-page div[data-testid="stRadioGroup"] {{ display:grid !important; grid-template-columns:repeat(7, minmax(0,1fr)); gap:0 !important;
  margin:1.6rem 0 1.2rem; counter-reset:step; border-top:1px solid var(--ink); border-bottom:1px solid var(--ink); width:100%; }}
.st-key-page div[data-testid="stRadioGroup"] > div {{ margin:0 !important; counter-increment:step; display:flex; border-right:1px dotted var(--ink2); }}
.st-key-page div[data-testid="stRadioGroup"] > div:last-child {{ border-right:none; }}
.st-key-page div[data-testid="stRadioGroup"] label[data-testid="stRadioOption"] {{ display:block; flex:1; width:100%; margin:0; padding:8px 12px 9px; cursor:pointer; box-sizing:border-box; }}
.st-key-page div[data-testid="stRadioGroup"] label[data-testid="stRadioOption"] > div > div:first-child {{ display:none; }}
.st-key-page div[data-testid="stRadioGroup"] label[data-testid="stRadioOption"]::before {{ content:"step " counter(step, decimal-leading-zero);
  display:block; font-family:'IBM Plex Mono', monospace; font-size:.72rem; color:var(--ink2); }}
.st-key-page div[data-testid="stRadioGroup"] label[data-testid="stRadioOption"] p {{ font-family:'Source Serif 4', serif; font-weight:600; font-size:1.05rem; margin:0; color:var(--ink); }}
.st-key-page div[data-testid="stRadioGroup"] > div:hover {{ background:rgba(30,43,36,.06); }}
.st-key-page div[data-testid="stRadioGroup"] > div[data-selected="true"] {{ background:var(--ink); }}
.st-key-page div[data-testid="stRadioGroup"] > div[data-selected="true"] p, .st-key-page div[data-testid="stRadioGroup"] > div[data-selected="true"] label::before {{ color:#EEF3EA !important; }}
.st-key-page div[data-testid="stRadioGroup"] label:has(input:focus-visible) {{ outline:3px solid {BLUE}; outline-offset:-3px; }}
.pg {{ display:flex; align-items:baseline; justify-content:space-between; gap:16px; margin:.2rem 0 .8rem; flex-wrap:wrap; }}
.pg .t {{ font-family:'Source Serif 4', serif; font-weight:700; font-size:1.75rem; color:var(--ink); line-height:1.15; }}
.pg .n {{ font-family:'IBM Plex Mono', monospace; font-size:.78rem; color:var(--ink2); }}
.memo {{ background:rgba(255,255,255,.72); border-left:3px solid var(--ink); padding:10px 16px; margin:0 0 1.1rem; max-width:900px;
  font-size:1.02rem; line-height:1.55; }}
.memo b {{ font-weight:600; }}
div[data-testid="stMarkdownContainer"] p.fig {{ font-family:'IBM Plex Mono', monospace; font-size:.8rem; color:var(--ink2); margin:.5rem 0 .1rem; }}
div[data-testid="stMarkdownContainer"] p.cap {{ font-size:.9rem; color:var(--ink2); line-height:1.5; max-width:84ch; margin:.1rem 0 1rem; }}
div[data-testid="stPlotlyChart"] {{ background:rgba(255,255,255,.82); border:1px solid #CBD5C6; padding:4px 0; box-sizing:border-box; }}
div[data-baseweb="select"] > div, div[data-baseweb="input"] {{ border-radius:0 !important; background:#fff !important; }}
div[data-testid="stWidgetLabel"] p {{ font-family:'IBM Plex Mono', monospace; font-size:.8rem; color:var(--ink2); }}
.readout {{ font-family:'IBM Plex Mono', monospace; border:1px solid var(--ink); background:#fff; padding:14px 18px; }}
.readout .big {{ font-family:'Source Serif 4', serif; font-weight:700; font-size:2.4rem; line-height:1.05; }}
.readout .lbl {{ font-size:.78rem; color:var(--ink2); }}
.notes ol {{ columns:2 420px; column-gap:56px; padding-left:1.3rem; }} .notes li {{ break-inside:avoid; margin-bottom:.8rem; line-height:1.55; }}
@media (max-width: 900px) {{
  .block-container {{ padding:1.4rem 1.2rem 2rem; background:repeating-linear-gradient(to bottom, var(--band) 0 72px, var(--paper) 72px 144px); }}
  .block-container::before, .block-container::after {{ display:none; }}
  h1.q {{ font-size:2rem !important; }}
  .st-key-page div[data-testid="stRadioGroup"] {{ grid-template-columns:repeat(2, minmax(0,1fr)); }}
  .st-key-page div[data-testid="stRadioGroup"] > div {{ border-bottom:1px dotted var(--ink2); }}
  table.ledger {{ font-size:.74rem; }} .ledger td, .ledger th {{ padding:5px 6px; }}
}}
</style>
""", unsafe_allow_html=True)


# ----------------------------------------------------------------------------- data
@st.cache_data
def load():
    rj = lambda n: json.loads((DATA / f"{n}.json").read_text())  # noqa: E731
    rp = lambda n: pd.read_parquet(DATA / f"{n}.parquet")  # noqa: E731
    return {"pd": rj("pd_model"), "lgd": rj("lgd_model"), "ecl": rj("ecl"), "sc": rj("scorecard"),
            "curves": rp("vintage_curves"), "vint": rp("vintages"), "bands": rp("score_bands"),
            "grid": rp("ecl_grid"), "state": rp("ecl_by_state"), "byvint": rp("ecl_by_vintage")}


D = load()
E = D["ecl"]
CUR = E["current"]
SC = CUR["scenarios"]


def money(x, unit="m"):
    return f"${x / 1e6:,.0f}m" if unit == "m" else f"${x / 1e9:,.1f}bn"


def pct(x, d=2):
    return f"{100 * x:.{d}f}%".replace("-", "−")


def signed(x, d=1, suffix=""):
    return f"{x:+.{d}f}{suffix}".replace("-", "−")


def layout(fig, h=380, **kw):
    legend = kw.pop("legend", dict(orientation="h", yanchor="bottom", y=1.02, x=0))
    fig.update_layout(height=h, margin=dict(l=12, r=20, t=36, b=12), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font=dict(family=MONO, color=INK, size=12),
                      hoverlabel=dict(bgcolor="#fff", bordercolor=INK, font=dict(family=MONO, color=INK, size=12)),
                      legend={**legend, "bgcolor": "rgba(0,0,0,0)"}, **kw)
    fig.update_xaxes(gridcolor="#D9E1D4", zeroline=False, linecolor=INK, ticks="outside", tickcolor=INK)
    fig.update_yaxes(gridcolor="#D9E1D4", zeroline=False, linecolor=INK, ticks="outside", tickcolor=INK)
    return fig


def ledger(header, rows, right=(), total=None, caption=None, hi=None):
    th = "".join(f'<th class="{"r" if i in right else ""}">{escape(h)}</th>' for i, h in enumerate(header))
    body = ""
    for k, r in enumerate(rows):
        cls = ' class="hi"' if hi is not None and k == hi else ""
        body += f"<tr{cls}>" + "".join(f'<td class="{"r" if i in right else ""}">{c}</td>' for i, c in enumerate(r)) + "</tr>"
    if total:
        body += '<tr class="total">' + "".join(f'<td class="{"r" if i in right else ""}">{c}</td>' for i, c in enumerate(total)) + "</tr>"
    cap = f"<caption>{caption}</caption>" if caption else ""
    st.markdown(f'<div class="ledger-wrap"><table class="ledger">{cap}<tr>{th}</tr>{body}</table></div>', unsafe_allow_html=True)


def page(title, n):
    st.markdown(f'<div class="pg"><div class="t" role="heading" aria-level="2">{title}</div><div class="n">{n}</div></div>',
                unsafe_allow_html=True)


def memo(html):
    st.markdown(f'<div class="memo">{html}</div>', unsafe_allow_html=True)


def fig_label(text):
    st.markdown(f'<p class="fig">{text}</p>', unsafe_allow_html=True)


def cap(text):
    st.markdown(f'<p class="cap">{text}</p>', unsafe_allow_html=True)


# ----------------------------------------------------------------------------- head
sev, w = SC["severe"]["ecl"], CUR["weighted_ecl"]
st.markdown(f"""
<div class="runhead"><span>CREDIT RISK BATCH / FREDDIE MAC SFLLD R48 / 1,075,000 LOANS 2005-2026</span>
<span>BOOK AS OF {CUR['date'][:7]} / PSAK 71 - IFRS 9</span></div>
<div class="head">
 <h1 class="q">What would another 2008 cost a mortgage book today?</h1>
 <p class="lede">For the {CUR['by_stage'][0]['loans'] + CUR['by_stage'][1]['loans'] + CUR['by_stage'][2]['loans']:,} Freddie Mac loans still
 active in December 2025 ({money(CUR['upb'], 'bn')} outstanding), the probability-weighted expected credit loss is
 {money(w)}, {pct(CUR['coverage'])} of the balance. A 2008-style year (unemployment +4.5 points, house prices −15 %)
 takes it to <b>{money(sev)}, {sev / w:.1f} times the provision</b>. The models behind it were tested on the years they
 never saw, including the two crises in the data.</p>
</div>
""", unsafe_allow_html=True)

sheet = st.radio("Report", PAGES, horizontal=True, key="page", label_visibility="collapsed")

# ----------------------------------------------------------------------------- summary
if sheet == "Summary":
    page("Provision summary", f"ECL / scenario-weighted / book {CUR['date'][:7]}")
    names = ["upside", "base", "downside", "severe"]
    rows = []
    for n in names:
        s = SC[n]
        rows.append([n, f"{s['weight']:.0%}", signed(s["d_unrate"], 1, " pp"), signed(100 * s["hpi_growth"], 0, " %"),
                     pct(s["mean_pd_12m"]), pct(s["mean_lgd"], 1), money(s["ecl"]), pct(s["coverage"])])
    ledger(["scenario", "weight", "unemployment", "house prices", "PD 12m", "LGD", "ECL", "coverage"], rows,
           right=(1, 2, 3, 4, 5, 6, 7), total=["probability-weighted", "100%", "", "", "", "", money(w), pct(CUR["coverage"])],
           caption="Scenarios for the first year after the reporting date", hi=3)
    c1, c2 = st.columns([1, 1], gap="large")
    with c1:
        st_rows = [[f"stage {r['stage']}", f"{r['loans']:,}", money(r["upb"], "bn"), money(r["ecl"]), pct(r["coverage"])]
                   for r in CUR["by_stage"]]
        ledger(["stage", "loans", "balance", "ECL", "coverage"], st_rows, right=(1, 2, 3, 4),
               total=["total", f"{sum(r['loans'] for r in CUR['by_stage']):,}", money(CUR["upb"], "bn"), money(w), pct(CUR["coverage"])],
               caption="By stage")
        cap("Stage 3: 90+ days past due. Stage 2: 30 to 89 days past due, forbearance, modification, an earlier default that "
            "cured, or a 12-month PD at least three times the PD at origination and above 1 %. Stage 1: the rest.")
    with c2:
        bt_rows = []
        for b in E["backtests"]:
            m = b["macro_next_year"]
            bt_rows.append([b["date"][:4], f"{signed(m['d_unrate'], 1)}pp, {signed(100 * m['hpi_growth'], 0)}%",
                            money(b["el12"]["flat"]), money(b["el12"]["as_happened"]), money(b["el12"]["as_happened_downturn_lgd"]),
                            money(b["realised"]["eventual_loss"])])
        ledger(["Dec", "next year", "flat", "actual", "crisis LGD", "realised"], bt_rows, right=(1, 2, 3, 4, 5),
               caption="Back-test: 12-month expected loss against realised loss")
        cap("Realised loss: the losses eventually booked on loans that defaulted within the 12 months (or were already in "
            "default). December 2007 is close with the macro path that happened; December 2019 overstates, because the COVID "
            "defaults were forbearance that cured.")
    memo("<b>Reading.</b> The provision is small because the book is safe today: the average mark-to-market LTV is under 50 % "
         "after a decade of rising prices, and most loans carry rates far below the market. The severe scenario is where it "
         "becomes expensive: PDs more than double, and loss severity moves from the post-2012 pattern to the crisis pattern.")

# ----------------------------------------------------------------------------- vintages
elif sheet == "Vintages":
    page("Vintage performance", "22 origination years / 50,000 sampled loans each")
    V = D["vint"]
    C = D["curves"]
    hi = st.multiselect("Vintages to highlight", list(range(2005, 2025)), default=[2006, 2007, 2017], max_selections=4)
    fig_label("FIG 1  cumulative share of loans in default (90+ days), by years since first payment")
    fig = go.Figure()
    cols = [RED, ORANGE, BLUE, AQUA]
    for y, g in C[C.vintage <= 2024].groupby("vintage"):
        if y in hi:
            continue
        fig.add_trace(go.Scatter(x=g.age / 12, y=g.cum_default, mode="lines", line=dict(color=GRAY, width=1), opacity=.6,
                                 name=str(y), showlegend=False, hovertemplate=f"{y}: %{{y:.1%}} after %{{x:.1f}} y<extra></extra>"))
    for i, y in enumerate(hi):
        g = C[C.vintage == y]
        fig.add_trace(go.Scatter(x=g.age / 12, y=g.cum_default, mode="lines", line=dict(color=cols[i], width=2.6), name=str(y),
                                 hovertemplate=f"{y}: %{{y:.1%}} after %{{x:.1f}} y<extra></extra>"))
    layout(fig, h=420, xaxis_title="years since first payment", yaxis=dict(tickformat=".0%"))
    st.plotly_chart(fig, width="stretch")
    fig_label("FIG 2  share of loans ever 90+ days late against share that ended in a loss")
    f2 = go.Figure()
    V2 = V[V.vintage <= 2024]
    f2.add_trace(go.Bar(x=V2.vintage, y=V2.default_rate, name="ever 90+ days past due", marker_color=BLUE,
                        hovertemplate="%{x}: %{y:.1%} defaulted<extra></extra>"))
    f2.add_trace(go.Bar(x=V2.vintage, y=V2.loss_rate, name="ended in a loss", marker_color=RED,
                        hovertemplate="%{x}: %{y:.2%} ended in a loss<extra></extra>"))
    layout(f2, h=360, barmode="group", yaxis=dict(tickformat=".0%"), bargap=0.25)
    st.plotly_chart(f2, width="stretch")
    rows = [[int(r.vintage), f"{r.loans:,}", f"{r.fico:.0f}", f"{r.ltv:.0f}", f"{r.orig_rate:.2f}", pct(r.default_rate, 1),
             pct(r.cure_rate, 0) if pd.notna(r.cure_rate) else "-", pct(r.loss_rate, 2),
             pct(r.median_severity, 0) if pd.notna(r.median_severity) else "-", pct(r.prepaid_rate, 0)]
            for r in V.itertuples()]
    ledger(["vintage", "loans", "FICO", "LTV", "rate", "defaulted", "cured", "loss", "severity", "prepaid"], rows,
           right=tuple(range(1, 10)), caption="Vintage ledger (averages at origination; outcomes to June 2026)")

# ----------------------------------------------------------------------------- PD
elif sheet == "PD model":
    P = D["pd"]
    R = pd.DataFrame(P["by_snapshot"])
    R["year"] = R.snapshot.str[:4].astype(int)
    page("12-month PD", f"trained on December {P['train'][0][:4]}-{P['train'][1][:4]} / tested on {P['oot'][0][:4]}-{P['oot'][1][:4]}")
    memo("Each December, every loan that is current or less than 90 days late gets a 12-month probability of default. "
         "A WoE scorecard and gradient boosting were fitted on 2007-2015 and frozen. Out of time they keep ranking loans "
         "well, except at December 2019: <b>nothing in a borrower's file predicts a pandemic</b>. That gap is what the "
         "forward-looking macro scenarios in the ECL are for.")
    c1, c2 = st.columns(2, gap="large")
    with c1:
        fig_label("FIG 3  Gini by snapshot")
        f = go.Figure()
        f.add_vrect(x0=2015.5, x1=2024.5, fillcolor=INK, opacity=0.05, line_width=0)
        for m, col, nm in [("pd_scorecard", BLUE, "WoE scorecard"), ("pd_gbm", ORANGE, "gradient boosting")]:
            f.add_trace(go.Scatter(x=R.year, y=R[f"{m}_gini"], mode="lines+markers", name=nm, line=dict(color=col, width=2.2),
                                   marker=dict(size=7, line=dict(color="#fff", width=1.5)),
                                   hovertemplate=nm + " %{x}: Gini %{y:.2f}<extra></extra>"))
        f.add_annotation(x=2020, y=0.95, text="out of time", showarrow=False, font=dict(color=INK2))
        layout(f, h=380, yaxis=dict(range=[0.3, 1]), legend=dict(orientation="h", y=-0.2, x=0))
        st.plotly_chart(f, width="stretch")
    with c2:
        fig_label("FIG 4  observed 12-month default rate against mean predicted PD")
        f = go.Figure()
        f.add_vrect(x0=2015.5, x1=2024.5, fillcolor=INK, opacity=0.05, line_width=0)
        f.add_trace(go.Scatter(x=R.year, y=R.observed_dr, mode="lines+markers", name="observed", line=dict(color=INK, width=2.4),
                               hovertemplate="%{x}: observed %{y:.2%}<extra></extra>"))
        f.add_trace(go.Scatter(x=R.year, y=R.pd_scorecard_mean_pd, mode="lines", name="scorecard PD", line=dict(color=BLUE, width=2, dash="dash"),
                               hovertemplate="%{x}: predicted %{y:.2%}<extra></extra>"))
        layout(f, h=380, yaxis=dict(tickformat=".1%"), legend=dict(orientation="h", y=-0.2, x=0))
        st.plotly_chart(f, width="stretch")
    B = D["bands"]
    yr = st.select_slider("Calibration year (December snapshot)", options=sorted(B.year.unique()), value=2022)
    b = B[B.year == yr]
    fig_label(f"FIG 5  calibration by score band, December {yr}: observed default rate against predicted PD")
    f = go.Figure()
    f.add_trace(go.Bar(x=b.score_band.astype(int).astype(str), y=b.observed, name="observed", marker_color=INK,
                       customdata=b.loans, hovertemplate="score %{x}: observed %{y:.2%} (%{customdata:,} loans)<extra></extra>"))
    f.add_trace(go.Scatter(x=b.score_band.astype(int).astype(str), y=b.pd_scorecard, name="scorecard PD", mode="lines+markers",
                           line=dict(color=BLUE, width=2), hovertemplate="score %{x}: predicted %{y:.2%}<extra></extra>"))
    tv = [0.0005, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5]
    layout(f, h=360, yaxis=dict(type="log", tickvals=tv, ticktext=[f"{100 * v:g}%" for v in tv], title="default rate (log scale)"),
           xaxis_title="score band (higher is safer)")
    st.plotly_chart(f, width="stretch")
    s = P["summary"]
    ledger(["model", "Gini train", "Gini out of time", "KS out of time", "mean PD OOT", "observed OOT"],
           [["WoE scorecard (champion)", f"{s['pd_scorecard']['train_gini']:.3f}", f"{s['pd_scorecard']['oot_gini']:.3f}",
             f"{s['pd_scorecard']['oot_ks']:.3f}", pct(s['pd_scorecard']['oot_mean_pd']), pct(s['pd_scorecard']['oot_observed'])],
            ["gradient boosting (challenger)", f"{s['pd_gbm']['train_gini']:.3f}", f"{s['pd_gbm']['oot_gini']:.3f}",
             f"{s['pd_gbm']['oot_ks']:.3f}", pct(s['pd_gbm']['oot_mean_pd']), pct(s['pd_gbm']['oot_observed'])]],
           right=(1, 2, 3, 4, 5), caption="Discrimination (pooled across snapshots)")
    iv = sorted(P["iv"].items(), key=lambda kv: -kv[1])[:12]
    ledger(["feature", "information value", "strength"],
           [[k, f"{v:.3f}", "very strong" if v > 0.5 else "strong" if v > 0.3 else "medium" if v > 0.1 else "weak"] for k, v in iv],
           right=(1,), caption="Information value, top 12 features (training data)")
    cap("The raw note rate was replaced by SATO, the spread over the market rate at origination: the rate level mostly "
        "told the model which year a loan was made. Score stability against training (PSI) runs 0.2-0.6 out of time, because "
        "house prices rose and LTVs fell; the ranking held up regardless.")

# ----------------------------------------------------------------------------- LGD
elif sheet == "LGD":
    L = D["lgd"]
    page("Loss given default", f"{L['defaults']:,} defaults / {L['loss_terminations_with_lgd']:,} liquidations with a loss record")
    memo("A default here is 90+ days late, so many defaults cure. LGD is split in two: the chance that a default ends in a "
         "liquidation (short sale, foreclosure, note sale), times the loss as a share of the balance when it does. "
         "Both depend on the <b>mark-to-market LTV</b>: the balance against the original value moved by the FHFA state "
         "house-price index.")
    B = pd.DataFrame(L["by_ltv_band"])
    bands = ["<60", "60-80", "80-100", "100-120", "120+"]
    fig_label("FIG 6  LGD given default by mark-to-market LTV at default")
    f = go.Figure()
    for era, col in [("defaults 2005-2011", RED), ("defaults 2012-2026", BLUE)]:
        g = B[B.era == era].set_index("ltv_band").reindex(bands)
        f.add_trace(go.Bar(x=[f"{b} %" for b in bands], y=g.lgd_given_default, name=era, marker_color=col,
                           text=[pct(v, 0) for v in g.lgd_given_default], textposition="outside", cliponaxis=False,
                           customdata=np.c_[g.liquidated, g.severity, g.defaults],
                           hovertemplate=era + "<br>LTV %{x}: LGD %{y:.1%}<br>liquidated %{customdata[0]:.0%}, "
                                         "severity %{customdata[1]:.0%}<br>%{customdata[2]:,} defaults<extra></extra>"))
    layout(f, h=400, barmode="group", yaxis=dict(tickformat=".0%", range=[0, 0.46]), xaxis_title="mark-to-market LTV at default")
    st.plotly_chart(f, width="stretch")
    rows = []
    for k, lab in [("crisis_model_on_modern", "crisis model on 2012+ defaults"), ("modern_out_of_time", "2012-17 model on 2018+ defaults")]:
        v = L[k]
        rows.append([lab, pct(v["liq_observed"], 1), pct(v["liq_predicted"], 1), f"{v['liq_auc']:.2f}",
                     pct(v["sev_observed"], 1), pct(v["sev_predicted"], 1), f"{v['sev_mae']:.3f}", f"{v['sev_mae_mean_only']:.3f}"])
    ledger(["test", "liquidated", "predicted", "AUC", "severity", "predicted", "MAE", "MAE, mean only"], rows,
           right=tuple(range(1, 8)), caption="Out-of-time tests")
    cap("A model fitted on the crisis predicts 46 % of modern defaults would be liquidated; 17 % were. Loss mitigation "
        "(forbearance, modification) and rising prices changed the regime, so the ECL uses two LGDs: a base LGD fitted on "
        "defaults since 2012, and a downturn LGD fitted on 2005-2011 defaults for the severe scenario.")

# ----------------------------------------------------------------------------- scenario desk
elif sheet == "Scenario desk":
    G = D["grid"]
    page("Scenario desk", f"December 2025 book / {money(CUR['upb'], 'bn')} / pick a year-one path")
    c1, c2, c3 = st.columns([1.2, 1.2, 1], gap="large")
    du = c1.select_slider("Unemployment change, pp", options=sorted(G.d_unrate.unique()), value=2.0)
    hp = c2.select_slider("House prices, change", options=sorted(G.hpi.unique()), value=-0.05,
                          format_func=lambda v: f"{100 * v:+.0f} %".replace("-", "−"))
    mode = c3.radio("LGD regime", ["base", "blend", "downturn"], index=1, horizontal=False,
                    captions=["post-2012 pattern", "half and half", "2005-2011 crisis"], key="lgdmode")
    g = G[(G.d_unrate == du) & (G.hpi == hp) & (G.lgd_mode == mode)].set_index("stage")
    tot = g.ecl.sum()
    mult = tot / CUR["weighted_ecl"]
    r1, r2, r3 = st.columns(3, gap="medium")
    r1.markdown(f'<div class="readout"><div class="lbl">ECL, this path</div><div class="big">{money(tot)}</div>'
                f'<div class="lbl">{pct(tot / CUR["upb"])} of the balance</div></div>', unsafe_allow_html=True)
    r2.markdown(f'<div class="readout"><div class="lbl">against the booked provision</div><div class="big">{mult:.1f}x</div>'
                f'<div class="lbl">probability-weighted ECL {money(CUR["weighted_ecl"])}</div></div>', unsafe_allow_html=True)
    r3.markdown(f'<div class="readout"><div class="lbl">mean PD 12m, performing loans</div><div class="big">'
                f'{pct(np.average(g.loc[[1, 2], "pd12"], weights=g.loc[[1, 2], "loans"]))}</div>'
                f'<div class="lbl">balance-weighted LGD {pct(np.average(g.lgd, weights=g.upb), 1)}</div></div>', unsafe_allow_html=True)
    st.markdown("<div style='height:.8rem'></div>", unsafe_allow_html=True)
    ledger(["stage", "loans", "balance", "ECL", "coverage"],
           [[f"stage {s}", f"{int(g.loc[s, 'loans']):,}", money(g.loc[s, "upb"], "bn"), money(g.loc[s, "ecl"]), pct(g.loc[s, "ecl"] / g.loc[s, "upb"])]
            for s in (1, 2, 3)],
           right=(1, 2, 3, 4), total=["total", f"{int(g.loans.sum()):,}", money(g.upb.sum(), "bn"), money(tot), pct(tot / g.upb.sum())],
           caption=f"Unemployment {signed(du, 1)} pp, house prices {signed(100 * hp, 0)} %, {mode} LGD")
    fig_label("FIG 7  ECL across house-price paths for the chosen unemployment change and LGD regime")
    h = G[(G.d_unrate == du) & (G.lgd_mode == mode)].groupby("hpi").ecl.sum()
    f = go.Figure(go.Bar(x=[f"{100 * v:+.0f}%" for v in h.index], y=h.values / 1e6,
                         marker_color=[RED if v == hp else "#7C8C80" for v in h.index],
                         hovertemplate="house prices %{x}: ECL $%{y:,.0f}m<extra></extra>"))
    f.add_hline(y=CUR["weighted_ecl"] / 1e6, line=dict(color=INK, dash="dash", width=1.2),
                annotation_text="booked provision", annotation_position="top left")
    layout(f, h=340, yaxis_title="ECL, $ million", xaxis_title="house-price change in year one", showlegend=False)
    st.plotly_chart(f, width="stretch")
    cap("Values come from a grid computed on the December 2025 book with the full method: the scorecard PD with LTVs moved "
        "by the house-price path, the unemployment satellite on top, the chosen LGD regime, and lifetime loss for stage 2.")

# ----------------------------------------------------------------------------- scorecard
elif sheet == "Scorecard":
    S = D["sc"]
    F = S["features"]
    page("Scorecard calculator", f"{S['base_score']} points at {S['base_odds']}:1 good:bad odds, {S['pdo']} points to double the odds")
    memo("Score one loan by hand. Every feature falls into a bin; every bin carries points. Higher scores are safer. "
         "This is the champion model behind the 12-month PD in the provision.")

    def binpoints(c, v):
        f = F[c]
        if v is None or (isinstance(v, float) and np.isnan(v)):
            key = "missing"
        elif f["kind"] == "num":
            key = str(int(np.digitize([v], f["edges"])[0]))
        else:
            key = str(v)
        woe = f["woe"].get(key, 0.0)
        return -f["coef"] * woe * S["factor"], woe

    a, b, c = st.columns(3, gap="large")
    vals = {
        "fico": a.slider("FICO at origination", 600, 840, 740, 5),
        "dti": a.slider("Debt-to-income, %", 10, 50, 36),
        "ltv": a.slider("LTV at origination, %", 40, 97, 80),
        "mtm_ltv": a.slider("Mark-to-market LTV now, %", 20, 130, 55),
        "dq_now": b.select_slider("Payments behind now", options=[0, 1, 2], value=0),
        "n30_12m": b.slider("Months 30+ days late, last 12", 0, 12, 0),
        "worst_12m": b.select_slider("Worst status, last 12 months (months behind)", options=[0, 1, 2, 3, 4, 5, 6], value=0),
        "prior_default": int(b.toggle("Defaulted before and cured", value=False)),
        "modified_now": int(b.toggle("Loan modified", value=False)),
        "forbearance_now": int(b.toggle("In forbearance now", value=False)),
        "sato": c.slider("Rate spread over market at origination, pp", -1.0, 2.0, 0.0, 0.125),
        "rate_gap": c.slider("Loan rate minus today's market rate, pp", -4.0, 3.0, -2.0, 0.25),
        "age": c.slider("Loan age, months", 0, 240, 48, 6),
        "orig_term": c.select_slider("Original term, months", options=[180, 240, 360], value=360),
        "purpose": c.selectbox("Purpose", ["P", "C", "N"], format_func=lambda x: {"P": "purchase", "C": "cash-out refinance", "N": "refinance"}[x]),
        "occupancy": c.selectbox("Occupancy", ["P", "S", "I"], format_func=lambda x: {"P": "owner-occupied", "S": "second home", "I": "investor"}[x]),
    }
    defaults = {"cltv": vals["ltv"], "mi_pct": 0 if vals["ltv"] <= 80 else 25, "orig_upb": 250000, "units": 1, "n_borrowers": 2,
                "upb_ratio": max(0.3, 1 - vals["age"] / 400), "channel": "R", "property_type": "SF", "first_time_buyer": "N"}
    allv = {**defaults, **vals}
    pts, rows = 0.0, []
    for feat in F:
        p_, woe = binpoints(feat, allv.get(feat))
        pts += p_
        rows.append((feat, allv.get(feat), p_))
    base = S["offset"] - S["factor"] * S["intercept"]
    score = base + pts
    pd12 = 1 / (1 + np.exp((score - S["offset"]) / S["factor"]))
    r1, r2 = st.columns([1, 2], gap="large")
    with r1:
        st.markdown(f'<div class="readout"><div class="lbl">score</div><div class="big">{score:.0f}</div>'
                    f'<div class="lbl">12-month PD {pct(pd12)} &nbsp;|&nbsp; odds {(1 - pd12) / pd12:,.0f}:1</div></div>',
                    unsafe_allow_html=True)
        cap("Loan size, channel, property type and other minor features are held at typical values.")
    with r2:
        rows = sorted(rows, key=lambda r: -abs(r[2]))[:10]
        ledger(["feature", "value", "points"],
               [[k, f"{v:g}" if isinstance(v, (int, float)) else str(v), f'<span class="{"neg" if p < 0 else ""}">{signed(p, 0)}</span>']
                for k, v, p in rows], right=(1, 2), caption="Largest contributions (base points " + f"{base:.0f})")

# ----------------------------------------------------------------------------- notes
else:
    page("Notes", "data, method, limits")
    st.markdown(f"""<div class="notes"><ol>
<li><b>Data.</b> Freddie Mac Single-Family Loan-Level Dataset, release R48: the 50,000-loan sample of every vintage from
2005 to 2026 (25,000 for 2026), 1,075,000 fixed-rate mortgages and 59.5 million monthly records to June 2026. Free for
non-commercial use; redistribution is restricted, so this app ships only aggregates. House prices: FHFA all-transactions
index by state. Unemployment: US rate (BLS, via FRED).</li>
<li><b>Default.</b> 90+ days past due, REO acquired, or a short sale, third-party sale, REO disposition or note sale.</li>
<li><b>PD.</b> One row per performing loan per December 2007-2024; target: default in the next 12 months. WoE logistic
scorecard (champion) and gradient boosting (challenger) trained on 2007-2015 and tested on 2016-2024.</li>
<li><b>LGD.</b> P(liquidation | default) x severity (actual loss / balance at default, 0-150 %). Base LGD from 2012+
defaults, downturn LGD from 2005-2011 defaults.</li>
<li><b>ECL.</b> Stage 1: 12-month PD x LGD x balance. Stage 2: lifetime loss with a default term structure from the
2009-2015 cohorts and 7.3 % prepayment a year, discounted at the loan rate. Stage 3: LGD x balance. Four scenarios
weighted 15 / 45 / 30 / 10 %.</li>
<li><b>Macro.</b> Unemployment moves the PD through a satellite regression on the 18 December snapshots (+0.20 log-points per
pp). House prices move the mark-to-market LTV, which feeds the PD and LGD. Without the COVID year the unemployment effect is
not significant: a real model risk.</li>
<li><b>Back-test.</b> Book of December 2007: expected loss {money(E['backtests'][0]['el12']['as_happened'])} against
{money(E['backtests'][0]['realised']['eventual_loss'])} realised; the count of defaults was overstated about 2x and the
severity understated, which offset. Book of December 2019: {money(E['backtests'][1]['el12']['as_happened'])} against
{money(E['backtests'][1]['realised']['eventual_loss'])}.</li>
<li><b>Limits.</b> US GSE mortgages, not an Indonesian bank book; scenario weights and paths are assumptions; LGD ignores
the time value of the workout; the sample starts in 2005, so the 2007 book holds only 2005-2007 loans.
Code and tests: <a href="{REPO}" target="_blank">{REPO.replace('https://', '')}</a>.</li>
</ol></div>""", unsafe_allow_html=True)
