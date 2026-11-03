import base64
import csv
import datetime as dt
import html
import io
import os
import shutil
import tempfile
import time
import uuid

import streamlit as st
import streamlit.components.v1 as components

import rag_pipeline as rp
from embeddings import Embedder
from experiment_log import log_row
from llm_client import generate_full, list_models
from metrics import MetricsTracker
from vector_store import ChromaStore

# Aplikacija radi s OPTIMIZIRANOM konfiguracijom A (rezultat eksperimenta): višejezični e5 embedding,
# hibridna pretraga (vektorska + BM25), segmenti 400/100, top-5.
# rag_pipeline.CONFIG (početna konfiguracija, koristi je pokreni_test.py) se NE mijenja.
# Za povratak na početnu konfiguraciju: CFG = rp.CONFIG i PRETRAGA = "vektorska".
CFG = {**rp.CONFIG, "embedder": "intfloat/multilingual-e5-small", "chunk_size": 400, "overlap": 100, "top_k": 5}
PRETRAGA = "hibridna"

# Ikona aplikacije (ista se koristi u kartici preglednika i u bočnom panelu)
ICON_B64 = (
    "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"
)
LOGO_SVG = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 128 128" width="44" height="44"> <defs> <linearGradient id="a_bg" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#34D9C3"/><stop offset=".55" stop-color="#0891B2"/><stop offset="1" stop-color="#0B3C49"/></linearGradient> <linearGradient id="a_gl" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#fff" stop-opacity=".60"/><stop offset="1" stop-color="#fff" stop-opacity="0"/></linearGradient> <linearGradient id="a_bub" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#FFFFFF"/><stop offset="1" stop-color="#C9F7EE"/></linearGradient> <filter id="a_sh" x="-20%" y="-20%" width="145%" height="155%"><feDropShadow dx="0" dy="4" stdDeviation="3.5" flood-color="#04303A" flood-opacity=".38"/></filter> <clipPath id="a_cp"><rect width="44" height="44" rx="30"/></clipPath> </defs> <rect width="44" height="44" rx="30" fill="url(#a_bg)"/> <g clip-path="url(#a_cp)"><ellipse cx="44" cy="-6" rx="96" ry="58" fill="url(#a_gl)"/></g> <rect x="1" y="1" width="126" height="126" rx="29" fill="none" stroke="#fff" stroke-opacity=".35" stroke-width="2"/> <g filter="url(#a_sh)"> <path d="M32 24h36l16 16v48a8 8 0 0 1-8 8H32a8 8 0 0 1-8-8V32a8 8 0 0 1 8-8z" fill="#fff" fill-opacity=".97"/> <path d="M68 24l16 16H72a4 4 0 0 1-4-4z" fill="#9FE3D8"/> <rect x="33" y="48" width="30" height="5" rx="2.5" fill="#0D9488" fill-opacity=".55"/> <rect x="33" y="58" width="20" height="5" rx="2.5" fill="#0D9488" fill-opacity=".35"/> </g> <g filter="url(#a_sh)"> <path d="M62 64H96a10 10 0 0 1 10 10V88a10 10 0 0 1-10 10H80L68 109V98H62a10 10 0 0 1-10-10V74a10 10 0 0 1 10-10z" fill="url(#a_bub)"/> <circle cx="66" cy="81" r="4.2" fill="#0D9488"/><circle cx="79" cy="81" r="4.2" fill="#0891B2"/><circle cx="92" cy="81" r="4.2" fill="#0E7490"/> </g> <path d="M99 16l3.4 9.4L112 29l-9.6 3.6L99 42l-3.4-9.4L86 29l9.6-3.6z" fill="#FDE68A"/> </svg> '


def _ikona():
    try:
        from PIL import Image
        return Image.open(io.BytesIO(base64.b64decode(ICON_B64)))
    except Exception:
        return "💬"


st.set_page_config(
    page_title="PDF Chatbot",
    page_icon=_ikona(),
    layout="wide",
)

# ------------------ STIL ------------------
st.markdown("""
<style>
:root {
    --bg: #F1F7F7;
    --card: #FFFFFF;
    --ink: #10292F;
    --muted: #5E7B82;
    --line: #D9E8E6;
    --accent: #0D9488;
    --accent2: #0891B2;
    --soft: #E3F6F2;
    --ok: #12B76A;
    --bad: #F04438;
}

html, body, .stApp {
    background: radial-gradient(1100px 480px at 92% -12%, #CFF1EA 0%, rgba(207,241,234,0) 60%),
                radial-gradient(800px 380px at -8% 0%, #D9EEF9 0%, rgba(217,238,249,0) 55%),
                var(--bg) !important;
    color: var(--ink);
    color-scheme: light;
}

header[data-testid="stHeader"] { background: transparent; }
#MainMenu, footer { visibility: hidden; }
.block-container { padding-top: 1.6rem; max-width: 1100px; }

/* ---------- bočni panel ---------- */
section[data-testid="stSidebar"] {
    background: #FFFFFF !important;
    border-right: 1px solid var(--line);
}
section[data-testid="stSidebar"] .block-container { padding-top: 1.4rem; }
section[data-testid="stSidebar"] h2, section[data-testid="stSidebar"] h3 { color: var(--ink) !important; }
.side-title {
    font-size: .74rem; font-weight: 700; letter-spacing: .09em; text-transform: uppercase;
    color: var(--muted); margin: 1.1rem 0 .5rem 0;
}
.brand { display:flex; align-items:center; gap:.7rem; margin-bottom:.4rem; }
.brand .logo { width:44px; height:44px; flex:none; filter: drop-shadow(0 6px 12px rgba(13,148,136,.35)); }
.brand .logo svg { display:block; }
.brand b { font-size: 1.15rem; color: var(--ink); display:block; line-height:1.1; }
.brand span { font-size: .78rem; color: var(--muted); }

.status {
    display:flex; align-items:center; gap:.55rem; padding:.6rem .8rem; border-radius:12px;
    background:#F4FAF9; border:1px solid var(--line); font-size:.88rem; color: var(--ink); margin-bottom:1.2rem;
}
.dot { width:9px; height:9px; border-radius:50%; flex:none; }
.dot.ok { background: var(--ok); box-shadow: 0 0 0 4px rgba(18,183,106,.16); }
.dot.bad { background: var(--bad); box-shadow: 0 0 0 4px rgba(240,68,56,.16); }
.status small { color: var(--muted); display:block; font-size:.76rem; }

.stats { display:flex; gap:.6rem; margin-top:.6rem; }
.stat { flex:1; background:#F4FAF9; border:1px solid var(--line); border-radius:12px; padding:.55rem .75rem; }
.stat b { font-size:1.25rem; color: var(--accent); display:block; line-height:1.15; }
.stat span { font-size:.74rem; color: var(--muted); }

.doc-chip {
    display:flex; justify-content:space-between; gap:.6rem; align-items:center;
    background: var(--soft); border:1px solid #C3E8E1; color: var(--ink);
    border-radius:12px; padding:.5rem .75rem; font-size:.86rem; margin-top:.4rem;
    min-height: 2.4rem;
}
.doc-chip .nm { overflow:hidden; text-overflow:ellipsis; white-space:nowrap; font-weight:600; }
.doc-chip .ct { color: var(--muted); white-space:nowrap; font-size:.78rem; }

/* ---------- naslov ---------- */
.hero {
    background: linear-gradient(120deg, #0B3C49 0%, #0D7C78 55%, #2DB8A6 100%);
    border-radius: 22px; padding: 1.35rem 1.8rem; margin-bottom: 1.2rem;
    box-shadow: 0 14px 34px rgba(13,148,136,.24);
}
.hero h1 { color:#fff !important; font-size:1.75rem; margin:0 0 .15rem 0; padding:0; letter-spacing:-.01em; }
.hero p { color: rgba(255,255,255,.86) !important; margin:0; font-size:.98rem; }

/* ---------- kartice ---------- */
div[data-testid="stVerticalBlockBorderWrapper"] {
    background: var(--card);
    border: 1px solid var(--line) !important;
    border-radius: 20px !important;
    box-shadow: 0 14px 34px rgba(13,148,136,.10), 0 2px 8px rgba(16,41,47,.05);
    padding: .5rem .7rem;
}
h2, h3, .stSubheader { color: var(--ink) !important; letter-spacing: -.01em; }
label, .stTextInput label, .stFileUploader label { color: var(--muted) !important; font-weight: 600 !important; }

/* ---------- tabovi ---------- */
[role="tab"] { background: transparent; }
[role="tab"] p, [role="tab"] div { font-weight:600; font-size:1rem; color: var(--muted) !important; }
[role="tab"][aria-selected="true"] p, [role="tab"][aria-selected="true"] div { color: var(--accent) !important; }
[role="tab"]:hover p, [role="tab"]:hover div { color: var(--accent) !important; }
div[data-baseweb="tab-highlight"], .react-aria-SelectionIndicator {
    background-color: var(--accent) !important; height:3px !important; border-radius:3px;
}
div[data-baseweb="tab-border"] { background-color: var(--line) !important; }
[role="tablist"] { border-bottom: 1px solid var(--line); }

/* ---------- polje za pitanje ---------- */
div[data-testid="stTextInputRootElement"], div[data-baseweb="input"], div[data-baseweb="base-input"] {
    background:#FFFFFF !important; border-radius:14px !important;
}
div[data-testid="stTextInputRootElement"], div[data-baseweb="input"] { border:1.5px solid #C6DEDA !important; }
div[data-testid="stTextInputRootElement"]:focus-within, div[data-baseweb="input"]:focus-within {
    border-color: var(--accent) !important; box-shadow: 0 0 0 3px rgba(13,148,136,.15);
}
div[data-testid="stTextInputRootElement"] input, div[data-baseweb="input"] input {
    color: var(--ink) !important; background: transparent !important; font-size:1.04rem;
}

/* ---------- dugmad ---------- */
.stButton > button, div[data-testid="stFormSubmitButton"] > button, .stDownloadButton > button {
    background: linear-gradient(120deg, var(--accent), var(--accent2));
    color:#FFFFFF !important; border:none; border-radius:12px; padding:.55rem 1.3rem; font-weight:600;
    box-shadow: 0 6px 16px rgba(13,148,136,.28);
    transition: transform .12s ease, box-shadow .12s ease;
}
.stButton > button:hover, div[data-testid="stFormSubmitButton"] > button:hover, .stDownloadButton > button:hover {
    transform: translateY(-1px); box-shadow: 0 10px 22px rgba(13,148,136,.34); color:#FFFFFF !important; border:none;
}
.stButton > button p, div[data-testid="stFormSubmitButton"] > button p, .stDownloadButton > button p { color:#FFFFFF !important; }
div[data-testid="stFormSubmitButton"] > button:disabled, .stButton > button:disabled {
    background:#D2E2E0 !important; box-shadow:none; transform:none; cursor:not-allowed;
}

div[data-testid="stHorizontalBlock"] .stButton > button,
div[data-testid="stHorizontalBlock"] .stDownloadButton > button { width:100%; white-space:nowrap; }
.status + div { margin-top: .2rem; }

/* dugmad u bočnom panelu zauzimaju punu širinu, poravnata s elementima iznad i ispod */
section[data-testid="stSidebar"] [data-testid="stElementContainer"],
section[data-testid="stSidebar"] .element-container,
section[data-testid="stSidebar"] .stButton { width:100% !important; }
section[data-testid="stSidebar"] .stButton > button { width:100% !important; }

/* poruke nakon indeksiranja */
.flash { border-radius:12px; padding:.6rem .8rem; font-size:.88rem; margin-top:.7rem; font-weight:600; line-height:1.4; }
.flash.ok { background:#E6F8EE; border:1px solid #A6E4C1; color:#0B7A4B; }
.flash.warn { background:#FFF4E5; border:1px solid #FEDF89; color:#B54708; }
.flash.info { background:#E8F4FB; border:1px solid #BFE0F2; color:#0B5E86; }
.doc-chip .ct { color:#0B7A4B !important; font-weight:600; }

/* ---------- učitavanje PDF-a ---------- */
section[data-testid="stFileUploaderDropzone"] {
    background:#F2FAF8; border:2px dashed #9FD6CC; border-radius:16px;
}
section[data-testid="stFileUploaderDropzone"] * { color: var(--ink); }
section[data-testid="stFileUploaderDropzone"] button {
    background: linear-gradient(120deg, var(--accent), var(--accent2)) !important;
    color:#FFFFFF !important; border:none !important; border-radius:10px !important;
}
section[data-testid="stFileUploaderDropzone"] button * { color:#FFFFFF !important; }

/* ---------- razgovor ---------- */
.chat-user {
    background: var(--soft); color: var(--ink); padding:.95rem 1.2rem;
    border-radius:16px 16px 16px 4px; margin:1.1rem 0 .6rem 0; font-weight:600;
}
.chat-bot {
    background:#FFFFFF; color: var(--ink); padding:1.05rem 1.3rem;
    border-radius:16px 16px 4px 16px; border:1px solid var(--line); border-left:5px solid var(--accent);
    line-height:1.65;
}
.chat-bot.warn { border-left-color:#F79009; }
.chips { margin-top:.65rem; display:flex; flex-wrap:wrap; gap:.4rem; }
.chip {
    display:inline-block; padding:.22rem .7rem; background:#EBF4F3; border-radius:999px;
    color: var(--muted); font-size:.8rem; border:1px solid #D6E8E5;
}
.chip.src { background:#E3F6F2; color: var(--accent); border-color:#C3E8E1; font-weight:600; }
.chip.warn { background:#FFF4E5; color:#B54708; border-color:#FEDF89; }
.lbl { margin-top:.9rem; font-size:.74rem; font-weight:700; letter-spacing:.09em; text-transform:uppercase; color: var(--muted); }

.ctx {
    background:#F4FAF9; border:1px solid var(--line); border-radius:12px; padding:.7rem .9rem;
    margin-bottom:.55rem; font-size:.88rem; color: var(--ink); line-height:1.55;
}
.ctx .hd { font-weight:700; color: var(--accent); font-size:.78rem; margin-bottom:.3rem; }

details.dt { margin-top:.7rem; }
details.dt summary { cursor:pointer; color: var(--accent); font-weight:600; font-size:.88rem; padding:.3rem 0; }
details.dt[open] summary { margin-bottom:.5rem; }

/* prazno stanje */
.steps { display:flex; gap:.9rem; flex-wrap:wrap; margin-top:.4rem; }
.step { flex:1; min-width:170px; background:#F4FAF9; border:1px solid var(--line); border-radius:16px; padding:1rem 1.1rem; }
.step .n {
    width:28px; height:28px; border-radius:50%; background: linear-gradient(120deg, var(--accent), var(--accent2));
    color:#fff; font-weight:700; display:flex; align-items:center; justify-content:center; margin-bottom:.55rem; font-size:.9rem;
}
.step b { display:block; color: var(--ink); margin-bottom:.15rem; }
.step span { color: var(--muted); font-size:.88rem; }

/* ---------- historija ---------- */
div[data-testid="stExpander"] {
    background:#FFFFFF; border:1px solid var(--line) !important; border-radius:16px !important;
    box-shadow: 0 4px 14px rgba(16,41,47,.05); margin-bottom:.6rem; overflow:hidden;
}
div[data-testid="stExpander"] summary { color: var(--ink); font-weight:600; background:#FFFFFF !important; }
div[data-testid="stExpander"] details, div[data-testid="stExpander"] details > div { background:#FFFFFF !important; }
div[data-testid="stExpander"] summary p { color: var(--ink) !important; }
div[data-testid="stExpander"] summary:hover { color: var(--accent); }
.hist-note { color: var(--muted); font-size:.9rem; margin-bottom:.8rem; }

/* postavke */
.kv span:first-child, .kv span:last-child { color: var(--ink); }
.kv span:first-child { color: var(--muted); }
.kv { display:flex; gap:1rem; justify-content:space-between; padding:.32rem 0; border-bottom:1px dashed var(--line); font-size:.84rem; }
.kv span:first-child { color: var(--muted); }
.kv span:last-child { color: var(--ink); font-weight:600; text-align:right; word-break:break-word; }

/* ---------- svijetli izgled i kad je Streamlit/OS u tamnom načinu ---------- */
/* učitani PDF (red s nazivom fajla) */
div[data-testid="stFileUploader"] [data-testid="stFileUploaderFile"],
div[data-testid="stFileUploader"] [data-testid="stFileChip"],
div[data-testid="stFileUploader"] li {
    background:#FFFFFF !important; border:1px solid var(--line) !important; border-radius:12px !important;
}
div[data-testid="stFileUploader"] [data-testid="stFileUploaderFile"] div,
div[data-testid="stFileUploader"] [data-testid="stFileUploaderFile"] span,
div[data-testid="stFileUploader"] [data-testid="stFileUploaderFile"] small,
div[data-testid="stFileUploader"] [data-testid="stFileUploaderFileName"],
div[data-testid="stFileUploader"] [data-testid="stFileChip"] * { color: var(--ink) !important; }
div[data-testid="stFileUploader"] [data-testid="stFileUploaderFile"] small { color: var(--muted) !important; }
div[data-testid="stFileUploader"] [data-testid="stFileUploaderFile"] button { background:transparent !important; box-shadow:none !important; }
div[data-testid="stFileUploader"] [data-testid="stFileUploaderFile"] button svg { fill: var(--muted) !important; color: var(--muted) !important; }
div[data-testid="stFileUploader"] [data-testid="stFileUploaderFile"] svg { color: var(--accent); }

/* padajuća lista (Ukloni dokument), i za novije verzije Streamlita */
[data-testid="stSelectbox"] [role="group"], [data-testid="stSelectbox"] [data-baseweb="select"] > div {
    background:#FFFFFF !important; border:1.5px solid #C6DEDA !important; border-radius:12px !important;
}
[data-testid="stSelectbox"] [role="group"]:focus-within { border-color: var(--accent) !important; box-shadow:0 0 0 3px rgba(13,148,136,.15); }
[data-testid="stSelectbox"] * { color: var(--ink) !important; }
[data-testid="stSelectbox"] svg { fill: var(--muted) !important; }
[role="listbox"], div:has(> [role="listbox"]) { background:#FFFFFF !important; border-radius:12px !important; }
[role="option"] { background:#FFFFFF !important; color: var(--ink) !important; }
[role="option"] * { color: var(--ink) !important; }
[role="option"]:hover, [role="option"][aria-selected="true"] { background: var(--soft) !important; }

/* padajuća lista, starije verzije (baseweb) */
div[data-baseweb="select"] > div {
    background:#FFFFFF !important; border:1.5px solid #C6DEDA !important; border-radius:12px !important;
}
div[data-baseweb="select"] > div:focus-within { border-color: var(--accent) !important; box-shadow:0 0 0 3px rgba(13,148,136,.15); }
div[data-baseweb="select"] *, div[data-baseweb="select"] input { color: var(--ink) !important; background-color: transparent !important; }
div[data-baseweb="select"] svg { fill: var(--muted) !important; }
div[data-baseweb="popover"], div[data-baseweb="popover"] > div, div[data-baseweb="menu"], ul[role="listbox"] {
    background:#FFFFFF !important; border-radius:12px !important;
}
li[role="option"] { background:#FFFFFF !important; color: var(--ink) !important; }
li[role="option"] * { color: var(--ink) !important; }
li[role="option"]:hover, li[role="option"][aria-selected="true"] { background: var(--soft) !important; }

/* ======================= LIQUID GLASS ======================= */
:root { --glass: rgba(255,255,255,.50); --glass2: rgba(255,255,255,.72); --edge: rgba(255,255,255,.78); }
html, body, .stApp { background: #E6F2F3 !important; }
.stApp::before {
    content:""; position:fixed; inset:-5%; z-index:0; pointer-events:none;
    background:
        radial-gradient(520px 430px at 10% 16%, rgba(45,212,191,.60), transparent 70%),
        radial-gradient(560px 460px at 90% 10%, rgba(56,189,248,.55), transparent 70%),
        radial-gradient(620px 520px at 72% 90%, rgba(129,140,248,.38), transparent 70%),
        radial-gradient(480px 420px at 4% 92%, rgba(250,204,21,.24), transparent 70%);
    filter: blur(12px);
}
[data-testid="stAppViewContainer"] { position:relative; z-index:1; }
/* bočni panel mora ostati skrolabilan kad se otvore postavke */
section[data-testid="stSidebar"] { z-index:1; }
[data-testid="stSidebarContent"] { overflow-y:auto !important; height:100vh; }
[data-testid="stSidebarUserContent"] { overflow:visible !important; max-height:none !important; height:auto !important; }
[data-testid="stSidebarContent"] { padding-bottom:2rem; }
[data-testid="stHeader"] { z-index:2; }
[data-testid="stAppViewContainer"], [data-testid="stMain"], .main { background: transparent !important; }

/* staklene površine */
section[data-testid="stSidebar"] {
    background: rgba(255,255,255,.42) !important;
    -webkit-backdrop-filter: blur(26px) saturate(180%); backdrop-filter: blur(26px) saturate(180%);
    border-right: 1px solid var(--edge) !important;
    box-shadow: 8px 0 40px rgba(13,148,136,.10), inset -1px 0 0 rgba(255,255,255,.6);
}
div[data-testid="stVerticalBlockBorderWrapper"], div[data-testid="stExpander"],
.status, .stat, .doc-chip, .step, .ctx, .chat-bot, .chat-user, .flash.info, .chip, .kv {
    -webkit-backdrop-filter: blur(18px) saturate(165%); backdrop-filter: blur(18px) saturate(165%);
}
div[data-testid="stVerticalBlockBorderWrapper"], div[data-testid="stExpander"], .status, .stat, .step, .ctx {
    background: var(--glass) !important;
    border: 1px solid var(--edge) !important;
    box-shadow: 0 12px 36px rgba(13,148,136,.13), 0 2px 6px rgba(16,41,47,.05),
                inset 0 1px 0 rgba(255,255,255,.95), inset 0 -1px 0 rgba(255,255,255,.30);
}
div[data-testid="stExpander"] details, div[data-testid="stExpander"] details > div,
div[data-testid="stExpander"] summary { background: transparent !important; }
.doc-chip { background: rgba(255,255,255,.55) !important; border: 1px solid var(--edge) !important;
            box-shadow: inset 0 1px 0 rgba(255,255,255,.9), 0 4px 14px rgba(13,148,136,.08); }
.chat-user { background: rgba(255,255,255,.45); border: 1px solid var(--edge);
             box-shadow: inset 0 1px 0 rgba(255,255,255,.9); }
.chat-bot { background: var(--glass2); border: 1px solid var(--edge); border-left: 5px solid var(--accent);
            box-shadow: 0 8px 26px rgba(13,148,136,.10), inset 0 1px 0 rgba(255,255,255,.95); }
.chip { background: rgba(255,255,255,.55); border: 1px solid var(--edge); box-shadow: inset 0 1px 0 rgba(255,255,255,.9); }
.chip.src { background: rgba(204,243,236,.65); border-color: rgba(255,255,255,.85); }
.flash.ok { background: rgba(209,250,229,.62); backdrop-filter: blur(14px); }
.flash.warn { background: rgba(255,237,213,.65); backdrop-filter: blur(14px); }
.flash.info { background: rgba(224,242,254,.65); }
.ctx { background: rgba(255,255,255,.5) !important; }
.kv { background: transparent; border-bottom: 1px dashed rgba(16,41,47,.14); backdrop-filter: none; -webkit-backdrop-filter: none; }

/* naslovna traka */
.hero {
    position: relative; overflow: hidden;
    background: linear-gradient(125deg, rgba(11,60,73,.97) 0%, rgba(13,124,120,.95) 55%, rgba(45,184,166,.93) 100%);
    border: 1px solid rgba(255,255,255,.40);
    box-shadow: 0 18px 44px rgba(13,148,136,.30), inset 0 1px 0 rgba(255,255,255,.45), inset 0 -1px 0 rgba(255,255,255,.12);
}
.hero::after {
    content:""; position:absolute; inset:0; pointer-events:none;
    background: linear-gradient(112deg, rgba(255,255,255,.26) 0%, rgba(255,255,255,.06) 32%, rgba(255,255,255,0) 55%);
}

/* polja */
div[data-testid="stTextInputRootElement"], div[data-baseweb="input"], div[data-baseweb="base-input"] {
    background: rgba(255,255,255,.62) !important;
    -webkit-backdrop-filter: blur(14px); backdrop-filter: blur(14px);
}
div[data-testid="stTextInputRootElement"], div[data-baseweb="input"] {
    border: 1px solid rgba(255,255,255,.9) !important;
    box-shadow: inset 0 1px 3px rgba(16,41,47,.10), 0 4px 14px rgba(13,148,136,.08);
}
section[data-testid="stFileUploaderDropzone"] {
    background: rgba(255,255,255,.38) !important; border: 2px dashed rgba(13,148,136,.40);
    -webkit-backdrop-filter: blur(12px); backdrop-filter: blur(12px);
}
div[data-testid="stFileUploader"] [data-testid="stFileUploaderFile"],
div[data-testid="stFileUploader"] [data-testid="stFileChip"], div[data-testid="stFileUploader"] li {
    background: rgba(255,255,255,.72) !important; border: 1px solid var(--edge) !important;
}
[data-testid="stSelectbox"] [role="group"], [data-testid="stSelectbox"] [data-baseweb="select"] > div,
div[data-baseweb="select"] > div {
    background: rgba(255,255,255,.66) !important; border: 1px solid rgba(255,255,255,.9) !important;
    box-shadow: inset 0 1px 3px rgba(16,41,47,.10);
}

/* dugmad */
.stButton > button, div[data-testid="stFormSubmitButton"] > button, .stDownloadButton > button,
section[data-testid="stFileUploaderDropzone"] button {
    background: linear-gradient(135deg, rgba(13,148,136,.95), rgba(8,145,178,.90)) !important;
    border: 1px solid rgba(255,255,255,.50) !important;
    box-shadow: 0 10px 24px rgba(13,148,136,.34), inset 0 1px 0 rgba(255,255,255,.60), inset 0 -2px 6px rgba(0,0,0,.08) !important;
}
.stButton > button:hover, div[data-testid="stFormSubmitButton"] > button:hover, .stDownloadButton > button:hover {
    box-shadow: 0 14px 30px rgba(13,148,136,.42), inset 0 1px 0 rgba(255,255,255,.70), inset 0 -2px 6px rgba(0,0,0,.08) !important;
    filter: brightness(1.05);
}
div[data-testid="stFormSubmitButton"] > button:disabled, .stButton > button:disabled {
    background: rgba(255,255,255,.55) !important; box-shadow: inset 0 1px 0 rgba(255,255,255,.9) !important; filter:none;
}
div[data-testid="stFormSubmitButton"] > button:disabled p, .stButton > button:disabled p { color: #8AA3A8 !important; }

/* tabovi */
[role="tablist"] { border-bottom: 1px solid rgba(255,255,255,.7); }

/* ======================= OBAVIJESTI (toast, gore desno) ======================= */
.toast {
    position: fixed; top: 64px; right: 24px; z-index: 999999; width: 340px; max-width: calc(100vw - 48px);
    display:flex; gap:.85rem; align-items:center; padding: .95rem 1.1rem; border-radius: 18px; overflow:hidden;
    background: rgba(255,255,255,.74);
    -webkit-backdrop-filter: blur(22px) saturate(190%); backdrop-filter: blur(22px) saturate(190%);
    border: 1px solid rgba(255,255,255,.9);
    box-shadow: 0 18px 44px rgba(16,41,47,.20), 0 4px 12px rgba(13,148,136,.12), inset 0 1px 0 rgba(255,255,255,.95);
    animation: toastIn .5s cubic-bezier(.2,.9,.3,1.15) both, toastOut .5s ease 4.0s forwards;
}
.toast .ti {
    flex:none; width:38px; height:38px; border-radius:50%; display:flex; align-items:center; justify-content:center;
    color:#fff; font-weight:800; font-size:1.1rem;
    background: linear-gradient(135deg,#34D399,#059669); box-shadow: 0 6px 14px rgba(5,150,105,.40), inset 0 1px 0 rgba(255,255,255,.6);
}
.toast.info .ti { background: linear-gradient(135deg,#38BDF8,#0284C7); box-shadow: 0 6px 14px rgba(2,132,199,.40), inset 0 1px 0 rgba(255,255,255,.6); }
.toast.warn .ti { background: linear-gradient(135deg,#FBBF24,#D97706); box-shadow: 0 6px 14px rgba(217,119,6,.40), inset 0 1px 0 rgba(255,255,255,.6); }
.toast b { display:block; color: var(--ink); font-size:.95rem; line-height:1.25; }
.toast span.tx { display:block; color: var(--muted); font-size:.84rem; margin-top:.1rem; line-height:1.3; word-break:break-word; }
.toast .bar {
    position:absolute; left:0; bottom:0; height:3px; width:100%; transform-origin:left;
    background: linear-gradient(90deg,#34D399,#0D9488); animation: toastBar 4.5s linear forwards;
}
.toast.info .bar { background: linear-gradient(90deg,#38BDF8,#0D9488); }
.toast.warn .bar { background: linear-gradient(90deg,#FBBF24,#F59E0B); }
@keyframes toastIn { from { opacity:0; transform: translateX(40px) scale(.96); } to { opacity:1; transform: none; } }
@keyframes toastOut { to { opacity:0; transform: translateX(30px); visibility:hidden; pointer-events:none; } }
@keyframes toastBar { from { transform: scaleX(1); } to { transform: scaleX(0); } }

/* dugmad za brisanje */
.st-key-btn_del_all button {
    background: linear-gradient(135deg, rgba(244,63,94,.95), rgba(225,29,72,.92)) !important;
    color:#FFFFFF !important; border:1px solid rgba(255,255,255,.45) !important;
    box-shadow: 0 10px 24px rgba(225,29,72,.30), inset 0 1px 0 rgba(255,255,255,.55), inset 0 -2px 6px rgba(0,0,0,.08) !important;
}
.st-key-btn_del_all button p { color:#FFFFFF !important; }
.st-key-btn_del_all button:hover {
    box-shadow: 0 14px 30px rgba(225,29,72,.40), inset 0 1px 0 rgba(255,255,255,.70) !important;
}
/* neaktivna dugmad */
.st-key-btn_del_all button:disabled, .st-key-btn_csv button:disabled,
div[data-testid="stSidebar"] button:disabled {
    background: rgba(255,255,255,.55) !important; color:#94A3B8 !important;
    border:1px solid rgba(148,163,184,.45) !important; cursor:not-allowed !important;
    box-shadow: inset 0 1px 0 rgba(255,255,255,.9) !important; opacity:1 !important;
}
.st-key-btn_del_all button:disabled p, .st-key-btn_csv button:disabled p,
div[data-testid="stSidebar"] button:disabled p { color:#94A3B8 !important; }
[class*="st-key-del_"] button {
    width:34px !important; min-width:34px !important; height:34px !important; min-height:34px !important; padding:0 !important;
    background: rgba(244,63,94,.10) !important; border:1px solid rgba(244,63,94,.28) !important;
    box-shadow:none !important; color:#E11D48 !important; border-radius:10px !important; margin-top:5px;
}
[class*="st-key-del_"] button p { color:#E11D48 !important; font-size:.85rem !important; }
[class*="st-key-del_"] button:hover { background: rgba(244,63,94,.20) !important; border-color:rgba(244,63,94,.55) !important; }
</style>
""", unsafe_allow_html=True)


def esc(text) -> str:
    """HTML escape (pitanje i odgovor modela se nikad ne ispisuju kao sirovi HTML)."""
    return html.escape("" if text is None else str(text)).replace("\n", "<br>")


def pages_label(a, b) -> str:
    if a is None:
        return ""
    return f"str. {a}" if a == b or b is None else f"str. {a}–{b}"


# ------------------ PATH ------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PERSIST_DIR = os.path.join(BASE_DIR, "chroma_db")
os.makedirs(PERSIST_DIR, exist_ok=True)

# ------------------ STATE ------------------
S = st.session_state
if "history" not in S:
    S.history = []
if "embedder" not in S:
    S.embedder = Embedder(CFG["embedder"])
if "store" not in S:
    # Zasebna kolekcija za svaku sesiju (svaki prozor preglednika): dokumenti jedne sesije
    # nisu vidljivi drugoj, a "Očisti historiju" briše samo vlastite dokumente.
    S.store = ChromaStore(persist_directory=PERSIST_DIR, collection_name=f"sesija_{uuid.uuid4().hex}")
if "last_info" not in S:
    S.last_info = ""
if "chunks" not in S:
    S.chunks = []           # svi segmenti ove sesije (za BM25 pretragu)
if "bm25" not in S:
    S.bm25 = None
if "indexed" not in S:
    S.indexed = []          # [{"name", "source", "n"}]
if "lm" not in S:
    S.lm = {"ok": None, "models": [], "t": 0.0}


def refresh_lm(force: bool = False):
    """Provjera LM Studio servera (najviše jednom u 20 s, ili na zahtjev)."""
    if force or time.time() - S.lm["t"] > 20:
        modeli = list_models()
        S.lm = {"ok": modeli is not None, "models": modeli or [], "t": time.time()}


refresh_lm()

if "toast" not in S:
    S.toast = None


def toast(vrsta: str, naslov: str, tekst: str = ""):
    """Obavijest u gornjem desnom uglu (prikazuje se jednom, nakon sljedećeg osvježavanja)."""
    S.toast = {"k": vrsta, "t": naslov, "x": tekst}


def obrisi_jedan(chat_id: str):
    S.history = [h for h in S.history if h["id"] != chat_id]
    S.last_info = ""
    toast("ok", "Pitanje obrisano", "Razgovor je uklonjen iz historije.")


def obrisi_sve():
    n = len(S.history)
    S.history = []
    S.last_info = ""
    toast("ok", "Historija obrisana", f"Obrisano razgovora: {n}")


def csv_preuzet():
    toast("ok", "Historija preuzeta", "Fajl: historija_razgovora.csv")


def ukloni_dokument():
    ime = S.get("izbor_dok", "—")
    nadjen = next((d for d in S.indexed if d["name"] == ime), None)
    if nadjen:
        S.store.collection.delete(where={"source": nadjen["source"]})
        S.indexed = [x for x in S.indexed if x["name"] != ime]
        S.chunks = [c for c in S.chunks if c["doc"] != nadjen["source"]]
        S.bm25 = rp.build_bm25(S.chunks) if S.chunks else None
        toast("ok", "Dokument uklonjen", ime)
    S.izbor_dok = "—"


# obavijest (toast) iz prethodne akcije
_t = S.toast
S.toast = None
_toast_slot = st.container()   # stalno mjesto u stablu elemenata (da se tabovi ne resetuju kad se obavijest pojavi)
if _t:
    _ikona_t = {"ok": "✓", "info": "i", "warn": "!"}.get(_t["k"], "✓")
    _toast_slot.markdown(
        f"<div class='toast {_t['k']}'><div class='ti'>{_ikona_t}</div>"
        f"<div><b>{esc(_t['t'])}</b>{'<span class=tx>' + esc(_t['x']) + '</span>' if _t['x'] else ''}</div>"
        f"<div class='bar'></div></div>", unsafe_allow_html=True)

# ------------------ BOČNI PANEL ------------------
with st.sidebar:
    st.markdown(f"""
    <div class="brand"><div class="logo">{LOGO_SVG}</div><div><b>PDF Chatbot</b><span>Lokalni RAG asistent</span></div></div>
    """, unsafe_allow_html=True)

    # status
    st.markdown("<div class='side-title'>Status</div>", unsafe_allow_html=True)
    if S.lm["ok"]:
        modeli = S.lm["models"]
        opis = modeli[0] if len(modeli) == 1 else (f"{len(modeli)} modela dostupno" if modeli else "model nije učitan")
        st.markdown(f"<div class='status'><span class='dot ok'></span><div>LM Studio povezan"
                    f"<small>{esc(opis)}</small></div></div>", unsafe_allow_html=True)
    else:
        st.markdown("<div class='status'><span class='dot bad'></span><div>LM Studio nije dostupan"
                    "<small>Pokreni server i učitaj model</small></div></div>", unsafe_allow_html=True)
    if st.button("🔄 Osvježi status"):
        refresh_lm(force=True)
        if S.lm["ok"]:
            toast("ok", "Status osvježen", f"LM Studio je povezan ({len(S.lm['models'])} model/a dostupno).")
        else:
            toast("warn", "Status osvježen", "LM Studio nije dostupan. Pokreni server i učitaj model.")
        st.rerun()

    n_docs = len(S.indexed)
    n_chunks = sum(d["n"] for d in S.indexed)
    st.markdown(f"<div class='stats'><div class='stat'><b>{n_docs}</b><span>dokumenata</span></div>"
                f"<div class='stat'><b>{n_chunks}</b><span>segmenata</span></div></div>", unsafe_allow_html=True)

    # dokumenti
    st.markdown("<div class='side-title'>Dokumenti</div>", unsafe_allow_html=True)
    files = st.file_uploader("Dodaj PDF", type=["pdf"], accept_multiple_files=True)

    if st.button("Indeksiraj dokumente", disabled=not files):
        if not files:
            st.warning("Dodaj PDF dokumente!")
        else:
            poruke = []
            with st.spinner("Obrada..."):
                tmp_dir = tempfile.mkdtemp()   # privremeni folder, briše se nakon obrade
                try:
                    for pdf in files:
                        if any(d["name"] == pdf.name for d in S.indexed):
                            poruke.append(("info", f"{pdf.name}: već je indeksiran."))
                            continue

                        path = os.path.join(tmp_dir, "ulaz.pdf")
                        with open(path, "wb") as f:
                            f.write(pdf.getbuffer())

                        chunks, _ = rp.load_and_chunk_pdf(path, CFG)
                        if not chunks:
                            poruke.append(("warn", f"{pdf.name}: nije pronađen tekst (možda je skeniran)."))
                            continue

                        ids = [str(uuid.uuid4()) for _ in chunks]
                        for c in chunks:
                            c["doc"] = rp.norm_doc(pdf.name)
                        embeddings = S.embedder.embed([c["text"] for c in chunks])

                        S.store.add_documents(
                            ids=ids,
                            embeddings=embeddings,
                            documents=[c["text"] for c in chunks],
                            metadatas=[{"source": rp.norm_doc(pdf.name),
                                        "start_page": c["start_page"],
                                        "end_page": c["end_page"]} for c in chunks]
                        )
                        S.chunks.extend(chunks)
                        S.indexed.append({"name": pdf.name, "source": rp.norm_doc(pdf.name), "n": len(chunks)})
                        poruke.append(("ok", f"Dokument je uspješno indeksiran: {pdf.name} ({len(chunks)} segmenata)"))
                finally:
                    shutil.rmtree(tmp_dir, ignore_errors=True)
            if S.chunks:
                S.bm25 = rp.build_bm25(S.chunks)
            S.flash = poruke
            ok_n = sum(1 for v, _ in poruke if v == "ok")
            if ok_n == 1:
                toast("ok", "Dokument indeksiran", next(t for v, t in poruke if v == "ok").split(": ", 1)[-1])
            elif ok_n > 1:
                toast("ok", "Dokumenti indeksirani", f"Indeksirano dokumenata: {ok_n}")
            elif poruke:
                toast("warn", "Ništa nije indeksirano", poruke[0][1])
            st.rerun()

    # poruke nakon indeksiranja (prikazuju se jednom, poslije osvježavanja)
    for vrsta, tekst in S.get("flash", []):
        ikona = {"ok": "✅", "warn": "⚠️", "info": "ℹ️"}[vrsta]
        st.markdown(f"<div class='flash {vrsta}'>{ikona} {esc(tekst)}</div>", unsafe_allow_html=True)
    S.flash = []

    for d in S.indexed:
        st.markdown(f"<div class='doc-chip'><span class='nm'>📄 {esc(d['name'])}</span>"
                    f"<span class='ct'>✓ indeksiran · {d['n']} seg.</span></div>", unsafe_allow_html=True)

    if S.indexed:
        izbor = st.selectbox("Ukloni dokument iz indeksa", ["—"] + [d["name"] for d in S.indexed], key="izbor_dok")
        st.button("Ukloni odabrani dokument", disabled=(izbor == "—"), on_click=ukloni_dokument)

    # postavke
    st.markdown("<div class='side-title'>Postavke sistema</div>", unsafe_allow_html=True)
    with st.expander("Prikaži postavke (samo za čitanje)"):
        redovi = [("Pretraga", "hibridna (vektorska + BM25)" if PRETRAGA == "hibridna" else "vektorska"),
                  ("Embedding model", CFG["embedder"]), ("Veličina segmenta", CFG["chunk_size"]),
                  ("Preklapanje", CFG["overlap"]), ("Broj dohvaćenih (top-k)", CFG["top_k"]),
                  ("Temperatura", CFG["temperature"]), ("Najviše tokena", CFG["max_tokens"])]
        st.markdown("".join(f"<div class='kv'><span>{k}</span><span>{esc(v)}</span></div>" for k, v in redovi),
                    unsafe_allow_html=True)

# ------------------ NASLOV ------------------
st.markdown("""
<div class="hero">
    <h1>Postavi pitanje svojim dokumentima</h1>
    <p>Odgovori se generišu samo iz tvojih PDF-ova, uz navedene izvore (dokument i stranica).</p>
</div>
""", unsafe_allow_html=True)

# ------------------ TABOVI ------------------
tab_chat, tab_hist = st.tabs(["💬 Razgovor", "🕘 Historija razgovora"])

# ------------------ CHAT TAB ------------------
with tab_chat:
    ima_dokumenata = bool(S.indexed)

    with st.container(border=True):
        try:
            forma = st.form("forma_pitanje", clear_on_submit=False, border=False)
        except TypeError:   # starije verzije Streamlita nemaju parametar border
            forma = st.form("forma_pitanje", clear_on_submit=False)
        with forma:
            question = st.text_input(
                "Postavi pitanje",
                placeholder="Npr. Do kada se predaje prijava?" if ima_dokumenata
                else "Prvo dodaj i indeksiraj dokumente u lijevom panelu",
                disabled=not ima_dokumenata,
            )
            send = st.form_submit_button("Pošalji pitanje", disabled=not ima_dokumenata)

        # dugme je zaključano dok je polje prazno; otključava se čim se počne kucati
        components.html("""
        <script>
        (function () {
            const P = window.parent.document;
            function sync() {
                const inp = P.querySelector('input[aria-label="Postavi pitanje"]');
                const btn = Array.from(P.querySelectorAll('button')).find(b => (b.innerText || '').trim() === 'Pošalji pitanje');
                if (!inp || !btn) return;
                btn.disabled = inp.disabled || inp.value.trim() === '';
            }
            setInterval(sync, 120);
            sync();
        })();
        </script>
        """, height=0)

        if send and question.strip():

            t_pretraga = time.perf_counter()
            q_emb = S.embedder.embed([question], kind="query")[0]
            if PRETRAGA == "hibridna" and S.bm25 is not None:
                retrieved = rp.retrieve_hybrid(S.store, S.bm25, S.chunks, q_emb, question, CFG["top_k"])
            else:
                retrieved = rp.retrieve(S.store, q_emb, CFG["top_k"])
            t_pretraga = round(time.perf_counter() - t_pretraga, 2)   # embedding pitanja + dohvat segmenata
            context = "\n\n".join(r["text"] for r in retrieved)

            raw_answer = ""
            gen = {"model": "", "prompt_tokens": None, "completion_tokens": None, "finish_reason": ""}
            metrics = {}

            if not context:
                answer = rp.NO_ANSWER
            else:
                prompt = rp.build_prompt(context, question)

                tracker = MetricsTracker()
                tracker.start()

                with st.spinner("Razmišljam..."):
                    gen = generate_full(prompt, max_tokens=CFG["max_tokens"], temperature=CFG["temperature"])

                metrics = tracker.stop()
                raw_answer = gen["text"]
                answer = rp.clean_answer(raw_answer)

            empty_after_cleaning = bool(raw_answer) and not answer

            # ---------- konzola ----------
            print("\n------- REZULTATI MJERENJA --------")
            print(f"Model: {gen['model']}")
            print(f"Pitanje: {question}")
            if metrics:
                print(f"Vrijeme odgovora: {metrics['response_time']} s")
                print(f"CPU LM Studio (prosjek/vrh): {metrics['cpu_lm_avg']} / {metrics['cpu_lm_peak']} %")
                print(f"RAM LM Studio: start {metrics['ram_lm_start_mb']} MB, vrh {metrics['ram_lm_peak_mb']} MB")
                print(f"Tokeni (prompt/odgovor): {gen['prompt_tokens']} / {gen['completion_tokens']}, "
                      f"finish_reason: {gen['finish_reason']}")
                if metrics["lm_procs"] == 0:
                    print("!!! UPOZORENJE: LM Studio proces nije pronađen - RAM/CPU nisu valjani.")
            if empty_after_cleaning:
                print("!!! UPOZORENJE: odgovor je nakon čišćenja prazan. Sirovi:", repr(raw_answer[:200]))
            print("-----------------------------------\n")

            # ---------- CSV log ----------
            tps = None
            if metrics and gen["completion_tokens"] and metrics["response_time"] > 0:
                tps = round(gen["completion_tokens"] / metrics["response_time"], 2)

            log_row({
                "model": "aplikacija", "model_server": gen["model"], "uslov": "app", "ponavljanje": 1,
                "pretraga": PRETRAGA,
                "question": question,
                "embedder": CFG["embedder"], "chunk_size": CFG["chunk_size"], "overlap": CFG["overlap"],
                "top_k": CFG["top_k"], "temperature": CFG["temperature"], "max_tokens": CFG["max_tokens"],
                "strip_repeated": CFG["strip_repeated"],
                "n_chunks_retrieved": len(retrieved),
                "retrieved_sources": "; ".join(sorted({r["doc"] for r in retrieved})),
                "retrieved_pages": "; ".join(f'{r["doc"]}:{r["start_page"]}-{r["end_page"]}' for r in retrieved),
                "retrieved_context": context,
                "raw_answer": raw_answer, "final_answer": answer, "empty_after_cleaning": empty_after_cleaning,
                "finish_reason": gen["finish_reason"], "prompt_tokens": gen["prompt_tokens"],
                "completion_tokens": gen["completion_tokens"], "tokens_per_s": tps,
                **metrics,
            }, path=os.path.join(BASE_DIR, "rezultati", "log_aplikacija.csv"))

            S.last_info = f"Model: {gen['model']} | vrijeme: {metrics.get('response_time', '-')} s"

            S.history.append({
                "id": str(uuid.uuid4()),
                "q": question,
                "a": answer,
                "info": S.last_info,
                "time": dt.datetime.now().strftime("%d.%m.%Y %H:%M"),
                "model": gen["model"],
                "rt": metrics.get("response_time"),
                "t_ret": t_pretraga,
                "ptok": gen["prompt_tokens"], "ctok": gen["completion_tokens"], "tps": tps,
                "finish": gen["finish_reason"],
                "ram": metrics.get("ram_lm_peak_mb"), "cpu_avg": metrics.get("cpu_lm_avg"),
                "cpu_peak": metrics.get("cpu_lm_peak"),
                "cfg": {"search": PRETRAGA, "embedder": CFG["embedder"], "chunk": CFG["chunk_size"], "overlap": CFG["overlap"],
                        "top_k": CFG["top_k"], "temp": CFG["temperature"], "max_tokens": CFG["max_tokens"]},
                "refused": answer.strip().startswith(rp.NO_ANSWER[:20]),
                "ctx": [{"doc": r["doc"], "pages": pages_label(r["start_page"], r["end_page"]), "text": r["text"]}
                        for r in retrieved],
            })

            st.rerun()

    def prikazi_odgovor(chat, puni: bool = True):
        """Pitanje, odgovor, izvori i podaci o mjerenju."""
        if puni:
            st.markdown(f"<div class='chat-user'>{esc(chat['q'])}</div>", unsafe_allow_html=True)
        klasa = "chat-bot warn" if chat.get("refused") else "chat-bot"
        st.markdown(f"<div class='{klasa}'>{esc(chat['a'])}</div>", unsafe_allow_html=True)

        chips = []
        if chat.get("rt") is not None:
            chips.append(f"⏱ odgovor modela {chat['rt']} s")
        if chat.get("t_ret") is not None:
            chips.append(f"🔎 pretraga {chat['t_ret']} s")
        if chat.get("ctok"):
            chips.append(f"🔤 {chat['ctok']} tokena")
        if chat.get("tps"):
            chips.append(f"⚡ {chat['tps']} tok/s")
        if chat.get("model"):
            chips.append(f"🤖 {esc(chat['model'])}")
        if chat.get("time"):
            chips.append(f"🕒 {esc(chat['time'])}")
        html_chips = "".join(f"<span class='chip'>{c}</span>" for c in chips)
        if chat.get("finish") == "length":
            html_chips += "<span class='chip warn'>⚠ odgovor je presječen (limit tokena)</span>"
        if html_chips:
            st.markdown(f"<div class='chips'>{html_chips}</div>", unsafe_allow_html=True)

        def kv(k, v):
            return f"<div class='kv'><span>{k}</span><span>{esc(v)}</span></div>" if v not in (None, "") else ""

        cf = chat.get("cfg", {})
        detalji = "".join([
            kv("Pitanje", chat["q"]),
            kv("Vrijeme upita", chat.get("time")),
            kv("Model", chat.get("model")),
            kv("Vrijeme odgovora modela (LM Studio)", f"{chat['rt']} s" if chat.get("rt") is not None else None),
            kv("Vrijeme pretrage (embedding pitanja + dohvat)", f"{chat['t_ret']} s" if chat.get("t_ret") is not None else None),
            kv("Ukupno (pretraga + odgovor)", f"{round(chat['t_ret'] + chat['rt'], 2)} s"
               if chat.get("rt") is not None and chat.get("t_ret") is not None else None),
            kv("Tokeni (prompt / odgovor)", f"{chat.get('ptok')} / {chat.get('ctok')}" if chat.get("ptok") else None),
            kv("Brzina generisanja", f"{chat['tps']} tok/s" if chat.get("tps") else None),
            kv("Razlog završetka", {"stop": "model je sam završio", "length": "presječeno (limit tokena)"}.get(chat.get("finish"), chat.get("finish"))),
            kv("Dohvaćeno segmenata", len(chat.get("ctx", [])) or None),
            kv("RAM LM Studio (vrh)", f"{chat['ram']} MB" if chat.get("ram") else None),
            kv("CPU LM Studio (prosjek / vrh)", f"{chat.get('cpu_avg')} / {chat.get('cpu_peak')} %" if chat.get("cpu_avg") is not None else None),
            kv("Pretraga", {"hibridna": "hibridna (vektorska + BM25)"}.get(cf.get("search"), cf.get("search"))),
            kv("Embedding model", cf.get("embedder")),
            kv("Segment / preklapanje / top-k", f"{cf.get('chunk')} / {cf.get('overlap')} / {cf.get('top_k')}" if cf else None),
            kv("Temperatura / limit tokena", f"{cf.get('temp')} / {cf.get('max_tokens')}" if cf else None),
        ])
        napomena = ("<div class='hist-note' style='margin-top:.6rem'>Vrijeme odgovora modela mjeri se od slanja upita "
                    "LM Studiu do kraja generisanja (obrada prompta + generisanje tokena). Pretraga se računa posebno.</div>")
        st.markdown(f"<details class='dt'><summary>Detalji mjerenja i postavke</summary>{detalji}{napomena}</details>",
                    unsafe_allow_html=True)

        izvori = []
        for c in chat.get("ctx", []):
            oznaka = f"📄 {esc(c['doc'])}" + (f" · {esc(c['pages'])}" if c["pages"] else "")
            if oznaka not in izvori:
                izvori.append(oznaka)
        if izvori:
            st.markdown("<div class='lbl'>Izvori</div><div class='chips'>"
                        + "".join(f"<span class='chip src'>{o}</span>" for o in izvori) + "</div>",
                        unsafe_allow_html=True)
            dijelovi = "".join(
                f"<div class='ctx'><div class='hd'>{esc(c['doc'])}{' · ' + esc(c['pages']) if c['pages'] else ''}</div>"
                f"{esc(c['text'][:900])}{'…' if len(c['text']) > 900 else ''}</div>"
                for c in chat["ctx"])
            # HTML <details> umjesto st.expander, jer se expanderi ne mogu ugnijezditi (historija)
            st.markdown(f"<details class='dt'><summary>Prikaži korištene dijelove dokumenata ({len(chat['ctx'])})"
                        f"</summary>{dijelovi}</details>", unsafe_allow_html=True)

    if S.history:
        st.markdown("<div class='lbl' style='margin:1.1rem 0 .5rem 0'>Razgovor u ovoj sesiji</div>", unsafe_allow_html=True)
        for br, chat in enumerate(reversed(S.history)):
            naslov = chat["q"] if len(chat["q"]) <= 110 else chat["q"][:107] + "..."
            with st.expander(naslov, expanded=(br == 0)):   # najnovije pitanje je otvoreno, ostala zatvorena
                prikazi_odgovor(chat, puni=False)
    elif not ima_dokumenata:
        st.markdown("""
        <div class="steps">
            <div class="step"><div class="n">1</div><b>Dodaj PDF</b><span>U lijevom panelu učitaj jedan ili više dokumenata.</span></div>
            <div class="step"><div class="n">2</div><b>Indeksiraj</b><span>Klikni "Indeksiraj dokumente" i sačekaj da se obrada završi.</span></div>
            <div class="step"><div class="n">3</div><b>Pitaj</b><span>Postavi pitanje i dobij odgovor s navedenim izvorom.</span></div>
        </div>
        """, unsafe_allow_html=True)

# ------------------ HISTORIJA TAB ------------------
with tab_hist:
    top_l, top_r1, top_r2 = st.columns([6.0, 1.5, 1.5], gap="small")
    with top_l:
        st.subheader("🕘 Historija razgovora")
        st.markdown("<div class='hist-note'>Klikni na pitanje da vidiš odgovor. Svako pitanje se može obrisati posebno.</div>",
                    unsafe_allow_html=True)

    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["vrijeme", "pitanje", "odgovor", "izvori", "model", "vrijeme_odgovora_modela_s", "vrijeme_pretrage_s",
                "ukupno_s", "tokeni_prompt", "tokeni_odgovor", "tokena_u_s", "razlog_zavrsetka", "dohvaceno_segmenata",
                "ram_lm_vrh_mb", "cpu_lm_prosjek_pct", "pretraga", "embedding", "chunk", "overlap", "top_k"])
    for h in S.history:
        cf = h.get("cfg", {})
        w.writerow([h.get("time", ""), h["q"], h["a"],
                    "; ".join(sorted({f"{c['doc']} {c['pages']}".strip() for c in h.get("ctx", [])})),
                    h.get("model", ""), h.get("rt", ""), h.get("t_ret", ""),
                    (round(h["rt"] + h["t_ret"], 2) if h.get("rt") is not None and h.get("t_ret") is not None else ""),
                    h.get("ptok", ""), h.get("ctok", ""),
                    h.get("tps", ""), h.get("finish", ""), len(h.get("ctx", [])), h.get("ram", ""),
                    h.get("cpu_avg", ""), cf.get("search", ""), cf.get("embedder", ""), cf.get("chunk", ""),
                    cf.get("overlap", ""), cf.get("top_k", "")])

    with top_r1:
        st.download_button("⬇ Preuzmi (CSV)", buf.getvalue().encode("utf-8-sig"),
                           file_name="historija_razgovora.csv", mime="text/csv",
                           disabled=not S.history, on_click=csv_preuzet, key="btn_csv")
    with top_r2:
        st.button("🗑 Obriši sve", key="btn_del_all", disabled=not S.history, on_click=obrisi_sve,
                  help="Briše cijelu historiju razgovora (dokumenti ostaju indeksirani)")

    if not S.history:
        st.info("Još nema razgovora.")
    else:
        for chat in reversed(S.history):
            c_exp, c_del = st.columns([14, 1], gap="small")
            with c_exp:
                with st.expander(chat["q"] if len(chat["q"]) <= 110 else chat["q"][:107] + "..."):
                    prikazi_odgovor(chat, puni=False)
            with c_del:
                st.button("🗑", key=f"del_{chat['id']}", on_click=obrisi_jedan, args=(chat["id"],),
                          help="Obriši ovo pitanje")