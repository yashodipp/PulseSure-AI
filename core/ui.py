from __future__ import annotations

import html

import streamlit as st


PALETTES = {
    "Dark": {
        "bg": "#07111f",
        "panel": "rgba(17, 31, 50, .72)",
        "text": "#edf6ff",
        "muted": "#91a4bb",
        "line": "rgba(147, 197, 253, .14)",
    },
    "Light": {
        "bg": "#f4f8fc",
        "panel": "rgba(255, 255, 255, .82)",
        "text": "#102035",
        "muted": "#5c6d80",
        "line": "rgba(15, 118, 110, .14)",
    },
}


def apply_theme(mode: str) -> None:
    colors = PALETTES[mode]
    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@600;700;800&display=swap');
        :root {{ --bg:{colors['bg']}; --panel:{colors['panel']}; --text:{colors['text']};
                 --muted:{colors['muted']}; --line:{colors['line']}; --mint:#2dd4bf;
                 --blue:#60a5fa; --violet:#a78bfa; --danger:#fb7185; }}
        html, body, [class*="css"], [data-testid="stAppViewContainer"] {{
            font-family:'DM Sans',sans-serif; color:var(--text);
        }}
        [data-testid="stAppViewContainer"] {{
            background:
              radial-gradient(circle at 15% 5%, rgba(45,212,191,.12), transparent 27%),
              radial-gradient(circle at 85% 0%, rgba(96,165,250,.12), transparent 30%), var(--bg);
        }}
        [data-testid="stHeader"] {{ background:transparent; }}
        [data-testid="stSidebar"] {{
            background:linear-gradient(180deg, rgba(5,20,33,.98), rgba(10,30,49,.96));
            border-right:1px solid rgba(125,211,252,.12);
        }}
        [data-testid="stSidebar"] * {{ color:#e8f4ff; }}
        .block-container {{ max-width:1420px; padding-top:1.5rem; padding-bottom:3rem; }}
        h1,h2,h3 {{ font-family:'Manrope',sans-serif; letter-spacing:-.035em; }}
        .hero {{
            border:1px solid var(--line); border-radius:28px; padding:38px 40px;
            background:linear-gradient(135deg, rgba(45,212,191,.16), rgba(96,165,250,.10) 48%, rgba(167,139,250,.10));
            box-shadow:0 24px 60px rgba(0,0,0,.18); overflow:hidden; position:relative;
            animation:rise .55s ease-out;
        }}
        .hero:after {{ content:''; position:absolute; width:260px; height:260px; right:-90px; top:-120px;
            border-radius:50%; background:rgba(45,212,191,.12); filter:blur(2px); }}
        .eyebrow {{ color:var(--mint); font-size:.78rem; font-weight:700; letter-spacing:.13em; text-transform:uppercase; }}
        .hero h1 {{ font-size:clamp(2.1rem,5vw,4rem); line-height:1.03; margin:.5rem 0 .8rem; max-width:850px; }}
        .hero p {{ color:var(--muted); font-size:1.06rem; max-width:760px; margin:0; }}
        .glass {{ background:var(--panel); border:1px solid var(--line); border-radius:20px;
            padding:22px; box-shadow:0 12px 34px rgba(0,0,0,.10); backdrop-filter:blur(18px);
            transition:transform .2s ease,border-color .2s ease; height:100%; }}
        .glass:hover {{ transform:translateY(-3px); border-color:rgba(45,212,191,.42); }}
        .kpi-label {{ color:var(--muted); font-size:.76rem; letter-spacing:.08em; text-transform:uppercase; font-weight:700; }}
        .kpi-value {{ font:800 1.75rem 'Manrope'; margin:.22rem 0; }}
        .kpi-note {{ color:var(--muted); font-size:.82rem; }}
        .status {{ display:inline-flex; gap:.5rem; align-items:center; padding:.35rem .65rem; border-radius:99px;
            background:rgba(45,212,191,.11); color:var(--mint); font-weight:700; font-size:.8rem; }}
        .dot {{ width:8px; height:8px; border-radius:50%; background:var(--mint); box-shadow:0 0 0 5px rgba(45,212,191,.11); }}
        .section-title {{ margin-top:2.2rem; margin-bottom:.3rem; }}
        .section-copy {{ color:var(--muted); margin-bottom:1.3rem; }}
        div.stButton > button, div.stDownloadButton > button {{
            border:0; border-radius:12px; padding:.7rem 1rem; font-weight:700;
            background:linear-gradient(110deg,#14b8a6,#3b82f6); color:white;
            box-shadow:0 10px 25px rgba(20,184,166,.18); transition:.2s ease;
        }}
        div.stButton > button:hover, div.stDownloadButton > button:hover {{ transform:translateY(-2px); box-shadow:0 14px 30px rgba(59,130,246,.25); }}
        [data-baseweb="select"] > div, [data-testid="stNumberInput"] input {{ border-radius:12px !important; }}
        [data-testid="stMetric"] {{ background:var(--panel); border:1px solid var(--line); border-radius:18px; padding:18px; }}
        .risk-high {{ color:#fb7185; }} .risk-low {{ color:#2dd4bf; }}
        @keyframes rise {{ from {{ opacity:0; transform:translateY(12px) }} to {{ opacity:1; transform:none }} }}
        @media(max-width:700px) {{ .hero {{ padding:26px 24px; border-radius:22px; }} .block-container {{ padding-left:1rem; padding-right:1rem; }} }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def hero(eyebrow: str, title: str, copy: str) -> None:
    st.markdown(
        f'<section class="hero"><div class="eyebrow">{html.escape(eyebrow)}</div>'
        f'<h1>{html.escape(title)}</h1><p>{html.escape(copy)}</p></section>',
        unsafe_allow_html=True,
    )


def section(title: str, copy: str = "") -> None:
    st.markdown(f'<h2 class="section-title">{html.escape(title)}</h2>', unsafe_allow_html=True)
    if copy:
        st.markdown(f'<p class="section-copy">{html.escape(copy)}</p>', unsafe_allow_html=True)


def card(title: str, value: str, note: str) -> None:
    st.markdown(
        f'<div class="glass"><div class="kpi-label">{html.escape(title)}</div>'
        f'<div class="kpi-value">{html.escape(value)}</div>'
        f'<div class="kpi-note">{html.escape(note)}</div></div>',
        unsafe_allow_html=True,
    )


def plotly_config() -> dict[str, object]:
    return {"displayModeBar": False, "responsive": True}

