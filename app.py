import streamlit as st
import pandas as pd
import numpy as np
import joblib
import textwrap

from pathlib import Path
from scipy.sparse import hstack


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="RomanSense | AI Sentiment Analyzer",
    page_icon="💜",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==========================================
# PROFESSIONAL CSS DESIGN
# ==========================================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Manrope:wght@500;600;700;800&display=swap');

:root {
    --navy: #111C35;
    --purple: #6556D9;
    --cyan: #35B8C8;
    --text: #17233F;
    --muted: #64718B;
    --border: #E5E9F3;
}

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif !important;
    font-size: 14px !important;
}

.stApp {
    background:
        radial-gradient(circle at 85% 5%, rgba(101,86,217,.09), transparent 25%),
        radial-gradient(circle at 5% 40%, rgba(53,184,200,.07), transparent 25%),
        #F4F6FC !important;
    color: var(--text) !important;
}

/* OVERALL LAYOUT */

.block-container {
    max-width: 1380px;
    padding-top: 1.5rem;
    padding-bottom: 2rem;
    animation: fadeUp .6s ease both;
}

/* GLOBAL TEXT SIZES */

h1 {
    font-size: 29px !important;
    font-weight: 800 !important;
}

h2 {
    font-size: 23px !important;
    font-weight: 750 !important;
}

h3 {
    font-size: 18px !important;
    font-weight: 750 !important;
}

h4 {
    font-size: 16px !important;
    font-weight: 700 !important;
}

p, li {
    font-size: 13px !important;
    line-height: 1.7 !important;
    color: var(--muted);
}

.stMarkdown, .stCaption {
    font-size: 13px !important;
}

label {
    font-size: 13px !important;
}

/* SIDEBAR */

[data-testid="stSidebar"] {
    background: linear-gradient(
        155deg, #111C35, #202B50 55%, #302B69
    ) !important;
    border-right: 1px solid rgba(255,255,255,.12);
}

[data-testid="stSidebar"] > div:first-child {
    padding: 1.2rem 1rem;
}

[data-testid="stSidebar"] * {
    color: #F5F7FF;
}

/* SIDEBAR BRAND */

.brand-container {
    display: flex;
    align-items: center;
    gap: 12px;
    padding: 15px 5px 22px;
    width: 100%;
}

.brand-icon {
    width: 47px;
    height: 47px;
    min-width: 47px;
    display: flex;
    align-items: center;
    justify-content: center;
    border-radius: 14px;
    background: linear-gradient(135deg, #8273F3, #35B8C8);
    color: #FFFFFF !important;
    font-size: 19px !important;
    font-weight: 900 !important;
    letter-spacing: -1px;
    box-shadow: 0 7px 22px rgba(101,86,217,.35);
    animation: logoGlow 3s ease-in-out infinite;
}

.brand-name {
    color: #FFFFFF !important;
    font-family: 'Manrope', sans-serif;
    font-size: 21px !important;
    font-weight: 800 !important;
    line-height: 1.3;
}

.brand-subtitle {
    color: #C4CBE3 !important;
    font-size: 9px !important;
    letter-spacing: 1.1px;
    margin-top: 4px;
}

.sidebar-label {
    color: #A9B5D8 !important;
    font-size: 10px !important;
    font-weight: 800 !important;
    letter-spacing: 1.5px;
    margin: 18px 0 8px;
}

[data-testid="stSidebar"] hr {
    border-color: rgba(255,255,255,.16) !important;
    margin: 12px 0;
}

[data-testid="stSidebar"] [data-testid="stSelectbox"] label {
    color: #FFFFFF !important;
    font-size: 12px !important;
    font-weight: 700 !important;
}

/* SIDEBAR SELECTBOX */

[data-testid="stSidebar"] [data-testid="stSelectbox"] [data-baseweb="select"],
[data-testid="stSidebar"] [data-testid="stSelectbox"] [data-baseweb="select"] > div {
    background: #FFFFFF !important;
    border: 1px solid #D9DFF0 !important;
    border-radius: 10px !important;
}

[data-testid="stSidebar"] [data-testid="stSelectbox"] [data-baseweb="select"] *,
[data-testid="stSidebar"] [data-testid="stSelectbox"] [role="combobox"],
[data-testid="stSidebar"] [data-testid="stSelectbox"] [role="combobox"] * {
    color: #17233F !important;
    -webkit-text-fill-color: #17233F !important;
    opacity: 1 !important;
}

[data-baseweb="popover"],
[data-baseweb="popover"] [role="listbox"],
[data-baseweb="popover"] [role="option"] {
    background: #FFFFFF !important;
    color: #17233F !important;
}

[data-baseweb="popover"] [role="option"]:hover,
[data-baseweb="popover"] [role="option"][aria-selected="true"] {
    background: #EEEAFE !important;
    color: #342A83 !important;
}

/* SIDEBAR CAPTIONS */

[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p {
    color: #BFC8E4 !important;
    font-size: 11px !important;
}

/* BUTTONS */

.stButton > button,
.stDownloadButton > button {
   background: linear-gradient(110deg, #D6E9FA, #C5DDF3) !important;
    color: #315783 !important;
    border: none !important;
    border-radius: 10px !important;
    min-height: 40px;
    font-size: 13px !important;
    font-weight: 700 !important;
    box-shadow: 0 5px 15px rgba(101,86,217,.18);
    transition: all .25s ease !important;
}

.stButton > button *,
.stDownloadButton > button * {
    color: #FFFFFF !important;
    font-size: 13px !important;
}

.stButton > button:hover,
.stDownloadButton > button:hover {
    transform: translateY(-3px);
    box-shadow: 0 10px 22px rgba(101,86,217,.3);
}

/* INPUTS */

.stTextArea textarea,
.stTextInput input {
    background: #FFFFFF !important;
    color: #17233F !important;
    border: 1px solid #DCE2EF !important;
    border-radius: 11px !important;
    font-size: 13px !important;
}

.stTextArea textarea:focus,
.stTextInput input:focus {
    border: 1.5px solid #6556D9 !important;
    box-shadow: 0 0 0 3px rgba(101,86,217,.1) !important;
}

.stTextArea label,
.stTextInput label {
    color: #17233F !important;
    font-size: 13px !important;
    font-weight: 700 !important;
}

/* METRICS */

[data-testid="stMetric"] {
    background: linear-gradient(145deg, #FFFFFF, #F8F9FF) !important;
    border: 1px solid #E5E9F3 !important;
    border-radius: 13px !important;
    padding: 15px !important;
    box-shadow: 0 6px 18px rgba(26,39,74,.05);
    transition: all .25s ease;
    animation: fadeUp .6s ease both;
}

[data-testid="stMetric"]:hover {
    transform: translateY(-4px);
    box-shadow: 0 12px 24px rgba(26,39,74,.1);
}

[data-testid="stMetricLabel"] * {
    color: #64718B !important;
    font-size: 11px !important;
    font-weight: 700 !important;
}

[data-testid="stMetricValue"] * {
    color: #17233F !important;
    font-size: 25px !important;
    font-weight: 850 !important;
}

/* FEATURE CARDS AND CONTAINERS */

[data-testid="stVerticalBlockBorderWrapper"] {
    background: #FFFFFF !important;
    border: 1px solid #E5E9F3 !important;
    border-radius: 14px !important;
    box-shadow: 0 5px 18px rgba(26,39,74,.045);
    transition:
        transform .3s ease,
        box-shadow .3s ease,
        border-color .3s ease !important;
    animation: cardEntrance .65s ease both;
}

[data-testid="stVerticalBlockBorderWrapper"]:hover {
    transform: translateY(-5px);
    border-color: #C9C5F5 !important;
    box-shadow: 0 13px 28px rgba(75,65,160,.11);
}

/* ALERTS */

[data-testid="stAlert"] {
    background: #F0F1FF !important;
    border: 1px solid #DCDDFB !important;
    border-radius: 11px !important;
}

[data-testid="stAlert"] * {
    color: #17233F !important;
    font-size: 12px !important;
}

/* TABLES */

[data-testid="stDataFrame"] {
    border: 1px solid #E5E9F3 !important;
    border-radius: 11px;
    overflow: hidden;
}

/* CHARTS */

[data-testid="stVegaLiteChart"],
[data-testid="stArrowVegaLiteChart"] {
    background: #FFFFFF !important;
    border: 1px solid #E5E9F3 !important;
    border-radius: 13px !important;
    padding: 10px !important;
}

/* DIVIDERS AND LINKS */

hr {
    border-color: #E5E9F3 !important;
}

a {
    color: #6556D9 !important;
}

/* HERO SECTION */

.hero-panel {
    display: grid;
    grid-template-columns: 1.15fr .85fr;
    gap: 25px;
    align-items: center;
    overflow: hidden;
    padding: 30px;
    margin-bottom: 24px;
    border: 1px solid rgba(255,255,255,.12);
    border-radius: 20px;
    background: linear-gradient(
        120deg, #111C35, #252B58, #5142A7
    );
    box-shadow: 0 15px 35px rgba(25,32,73,.13);
    animation: fadeUp .8s ease both;
}

.hero-kicker {
    color: #A9EAF0 !important;
    font-size: 10px !important;
    font-weight: 800;
    letter-spacing: 1.8px;
    margin-bottom: 14px;
}

.hero-panel h1 {
    color: #FFFFFF !important;
    font-size: clamp(27px, 3.3vw, 43px) !important;
    line-height: 1.2 !important;
    margin-bottom: 13px !important;
}

.hero-panel h1 span {
    background: linear-gradient(90deg, #A89CFF, #65D8DF);
    -webkit-background-clip: text;
    background-clip: text;
    color: transparent;
}

.hero-panel p {
    color: #D5DAF0 !important;
    font-size: 13px !important;
    line-height: 1.8 !important;
    max-width: 550px;
}

.hero-pills {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    margin-top: 19px;
}

.hero-pills span {
    border: 1px solid rgba(255,255,255,.2);
    background: rgba(255,255,255,.09);
    color: #FFFFFF !important;
    border-radius: 30px;
    padding: 6px 10px;
    font-size: 10px !important;
}

/* HERO ART - NO EXTERNAL IMAGE REQUIRED */

.hero-art {
    position: relative;
    min-height: 245px;
    display: flex;
    align-items: center;
    justify-content: center;
    overflow: hidden;
    border-radius: 17px;
    background:
        radial-gradient(circle at 50% 40%, rgba(101,86,217,.65), transparent 48%),
        linear-gradient(145deg, #26315D, #171D3D);
    border: 1px solid rgba(255,255,255,.14);
    animation: floating 5s ease-in-out infinite;
}

.hero-orbit {
    position: absolute;
    width: 190px;
    height: 190px;
    border: 1px solid rgba(169,234,240,.35);
    border-radius: 50%;
    animation: rotateOrbit 18s linear infinite;
}

.hero-orbit::before,
.hero-orbit::after {
    content: "";
    position: absolute;
    border: 1px solid rgba(169,234,240,.22);
    border-radius: 50%;
}

.hero-orbit::before {
    inset: 20px;
}

.hero-orbit::after {
    inset: 42px;
}

.hero-ai-icon {
    width: 95px;
    height: 95px;
    display: flex;
    align-items: center;
    justify-content: center;
    border-radius: 27px;
    background: linear-gradient(135deg, #8273F3, #35B8C8);
    color: white !important;
    font-size: 34px !important;
    font-weight: 900;
    box-shadow: 0 12px 35px rgba(53,184,200,.24);
    z-index: 2;
    animation: logoGlow 3s ease-in-out infinite;
}

.hero-float-card {
    position: absolute;
    bottom: 13px;
    left: 13px;
    right: 13px;
    padding: 12px 14px;
    border: 1px solid rgba(255,255,255,.25);
    border-radius: 11px;
    background: rgba(17,28,53,.78);
    backdrop-filter: blur(12px);
    z-index: 3;
}

.hero-float-label {
    color: #A9EAF0 !important;
    font-size: 9px !important;
    letter-spacing: 1.4px;
    font-weight: 800;
}

.hero-float-value {
    color: #FFFFFF !important;
    font-size: 14px !important;
    font-weight: 800;
    margin-top: 5px;
}

/* HOME FEATURE CARDS */

.feature-card {
    min-height: 150px;
    padding: 19px;
    border: 1px solid #E5E9F3;
    border-radius: 14px;
    background: linear-gradient(145deg, #FFFFFF, #F9FAFF);
    box-shadow: 0 5px 16px rgba(26,39,74,.04);
    transition: all .3s ease;
    animation: cardEntrance .7s ease both;
}

.feature-card:hover {
    transform: translateY(-6px);
    border-color: #C9C5F5;
    box-shadow: 0 14px 27px rgba(75,65,160,.11);
}

.feature-icon {
    width: 37px;
    height: 37px;
    display: flex;
    align-items: center;
    justify-content: center;
    border-radius: 11px;
    background: #EEEAFE;
    color: #6556D9 !important;
    font-size: 17px !important;
    margin-bottom: 13px;
}

.feature-card h3 {
    color: #17233F !important;
    font-size: 15px !important;
    margin: 0 0 8px 0 !important;
}

.feature-card p {
    color: #64718B !important;
    font-size: 11px !important;
    line-height: 1.65 !important;
    margin: 0 !important;
}

/* HOW IT WORKS */

.step-card {
    padding: 17px;
    min-height: 112px;
    border-radius: 13px;
    background: #FFFFFF;
    border: 1px solid #E5E9F3;
    transition: all .25s ease;
}

.step-card:hover {
    transform: translateY(-4px);
    border-color: #C9C5F5;
}

.step-number {
    color: #6556D9 !important;
    font-size: 10px !important;
    font-weight: 900;
    letter-spacing: 1px;
}

.step-card h4 {
    font-size: 14px !important;
    margin: 7px 0 !important;
}

.step-card p {
    font-size: 11px !important;
    margin: 0 !important;
}

/* FOOTER */

.footer {
    text-align: center;
    color: #8791A7 !important;
    padding: 20px 0;
    font-size: 11px !important;
    border-top: 1px solid #E5E9F3;
    margin-top: 27px;
}

/* ANIMATIONS */

@keyframes fadeUp {
    from {
        opacity: 0;
        transform: translateY(15px);
    }
    to {
        opacity: 1;
        transform: translateY(0);
    }
}

@keyframes cardEntrance {
    from {
        opacity: 0;
        transform: translateY(12px);
    }
    to {
        opacity: 1;
        transform: translateY(0);
    }
}

@keyframes floating {
    0%, 100% {
        transform: translateY(0);
    }
    50% {
        transform: translateY(-7px);
    }
}

@keyframes logoGlow {
    0%, 100% {
        box-shadow: 0 7px 22px rgba(53,184,200,.2);
    }
    50% {
        box-shadow: 0 8px 30px rgba(123,108,240,.5);
    }
}

@keyframes rotateOrbit {
    from {
        transform: rotate(0deg);
    }
    to {
        transform: rotate(360deg);
    }
}

/* MOBILE RESPONSIVE */

@media (max-width: 850px) {
    .hero-panel {
        grid-template-columns: 1fr;
        padding: 22px;
    }

    .hero-art {
        min-height: 210px;
    }

    .hero-panel h1 {
        font-size: 29px !important;
    }
}

@media (max-width: 600px) {
    .block-container {
        padding-top: 1rem;
    }

    h1 {
        font-size: 24px !important;
    }

    h2 {
        font-size: 20px !important;
    }

    .feature-card {
        min-height: auto;
    }
}

/* ACCESSIBILITY */

@media (prefers-reduced-motion: reduce) {
    *, *::before, *::after {
        animation: none !important;
        transition: none !important;
    }
}


/* =====================================================
   ROMANSENSE VISUAL REFINEMENTS
   These rules only affect presentation.
   ===================================================== */

/* Keep sidebar text readable, while allowing code/pre blocks
   to use their own dark text on light backgrounds. */
[data-testid="stSidebar"] {
    color: #F5F7FF !important;
}
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] span,
[data-testid="stSidebar"] div:not(.brand-icon):not(.brand-name):not(.brand-subtitle) {
    text-shadow: none;
}
[data-testid="stSidebar"] pre,
[data-testid="stSidebar"] code,
[data-testid="stSidebar"] [data-testid="stCode"],
[data-testid="stSidebar"] [data-testid="stCode"] * {
    color: #17233F !important;
    -webkit-text-fill-color: #17233F !important;
    background: #F4F6FC !important;
}
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] {
    color: #F5F7FF !important;
}
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
    color: #D7DEF3 !important;
}

/* Sidebar navigation control: readable in every state. */
[data-testid="stSidebar"] [data-baseweb="select"],
[data-testid="stSidebar"] [data-baseweb="select"] > div {
    background: #FFFFFF !important;
}
[data-testid="stSidebar"] [role="combobox"],
[data-testid="stSidebar"] [role="combobox"] * {
    color: #17233F !important;
    -webkit-text-fill-color: #17233F !important;
}

/* More balanced page rhythm and card dimensions. */
.block-container {
    max-width: 1450px !important;
    padding-left: clamp(1rem, 3vw, 2.8rem) !important;
    padding-right: clamp(1rem, 3vw, 2.8rem) !important;
}
.feature-card {
    min-height: 178px !important;
    height: 100%;
    display: flex;
    flex-direction: column;
    justify-content: flex-start;
    padding: 21px !important;
}
.step-card {
    min-height: 132px !important;
    height: 100%;
}
[data-testid="stVerticalBlockBorderWrapper"] {
    border-radius: 17px !important;
}
[data-testid="stMetric"] {
    min-height: 112px;
    display: flex;
    flex-direction: column;
    justify-content: center;
}
.hero-panel {
    min-height: 365px;
    padding: clamp(24px, 3vw, 42px) !important;
    gap: clamp(20px, 3vw, 38px) !important;
}
.hero-art {
    min-height: 270px !important;
}
.hero-orbit {
    width: 205px !important;
    height: 205px !important;
}
.hero-float-card {
    left: 16px !important;
    right: 16px !important;
    bottom: 16px !important;
}


.page-photo-banner {
    position: relative;
    min-height: 145px;
    display: flex;
    align-items: flex-end;
    padding: 20px 24px;
    margin: 12px 0 22px;
    overflow: hidden;
    border-radius: 16px;
    background-size: cover;
    background-position: center;
    box-shadow: 0 9px 24px rgba(26,39,74,.10);
    animation: fadeUp .6s ease both;
}
.page-photo-banner::before {
    content: "";
    position: absolute;
    inset: 0;
    background: linear-gradient(90deg, rgba(17,28,53,.88), rgba(35,42,88,.40));
}
.page-photo-banner div {
    position: relative;
    z-index: 1;
}
.page-photo-banner strong {
    display: block;
    color: #FFFFFF !important;
    font-size: 19px;
    font-weight: 800;
}
.page-photo-banner span {
    display: block;
    color: #E3E9FA !important;
    font-size: 12px;
    margin-top: 4px;
}
@media (max-width: 700px) {
    .visual-card { height: 165px; }
    .page-photo-banner { min-height: 125px; padding: 16px; }
}

/* Image-led editorial cards on the home page. */
.visual-card {
    position: relative;
    height: 190px;
    overflow: hidden;
    border-radius: 17px;
    border: 1px solid rgba(255,255,255,.55);
    box-shadow: 0 10px 25px rgba(26,39,74,.10);
    background: #202B50;
    isolation: isolate;
    transition: transform .3s ease, box-shadow .3s ease;
    animation: cardEntrance .7s ease both;
}
.visual-card:hover {
    transform: translateY(-6px);
    box-shadow: 0 17px 32px rgba(26,39,74,.18);
}
.visual-card img {
    width: 100%;
    height: 100%;
    object-fit: cover;
    display: block;
    transition: transform .55s ease;
}
.visual-card:hover img {
    transform: scale(1.06);
}
.visual-card::after {
    content: "";
    position: absolute;
    inset: 0;
    z-index: 1;
    background: linear-gradient(180deg, rgba(12,20,43,.02) 15%, rgba(12,20,43,.88) 100%);
}
.visual-card-copy {
    position: absolute;
    z-index: 2;
    left: 18px;
    right: 18px;
    bottom: 16px;
}
.visual-card-copy strong {
    display: block;
    color: #FFFFFF !important;
    font-size: 16px;
    font-weight: 800;
    margin-bottom: 4px;
}
.visual-card-copy span {
    display: block;
    color: #E5EAF8 !important;
    font-size: 11px;
    line-height: 1.5;
}
.section-eyebrow {
    color: #6556D9 !important;
    font-size: 10px !important;
    font-weight: 800 !important;
    letter-spacing: 1.5px;
    text-transform: uppercase;
    margin-bottom: 6px;
}

/* Improve readability for Streamlit's native widgets. */
[data-testid="stText"],
[data-testid="stMarkdownContainer"] p {
    color: #53627F;
}
[data-testid="stDataFrame"] *,
[data-testid="stTable"] * {
    font-size: 12px;
}
.stTextArea textarea {
    min-height: 190px;
}
.stButton > button,
.stDownloadButton > button {
    min-height: 44px !important;
    border-radius: 12px !important;
}
.stButton > button:focus,
.stDownloadButton > button:focus {
    box-shadow: 0 0 0 3px rgba(101,86,217,.2) !important;
}

/* Respect reduced-motion preferences. */
@media (prefers-reduced-motion: reduce) {
    .visual-card, .visual-card img {
        transition: none !important;
        animation: none !important;
    }
}



/* =====================================================
   ROMANSENSE FEATURE CARDS — REQUESTED STYLE UPDATE
   Only the six cards under "What Can RomanSense Do?" are affected.
   ===================================================== */

/* =====================================================
   ROMANSENSE — SOFT BLUE PROFESSIONAL THEME
   Presentation styling only. Model logic unchanged.
   ===================================================== */

/* FEATURE CARDS */
.feature-card {
    background: linear-gradient(
        145deg, #FFFFFF 0%, #F0F7FF 100%
    ) !important;
    border: 1.5px solid #C5D7EA !important;
    border-radius: 18px !important;
    box-shadow: 0 5px 16px rgba(39, 72, 112, 0.08) !important;
    transition:
        transform .4s ease,
        box-shadow .4s ease,
        border-color .4s ease !important;
    animation: romanSenseCardEnter .7s ease both;
}

.feature-card:hover {
    transform: translateY(-5px) !important;
    border-color: #7899BD !important;
    background: linear-gradient(
        145deg, #FFFFFF, #E6F1FF
    ) !important;
    box-shadow: 0 12px 25px rgba(39, 72, 112, 0.14) !important;
}

/* FEATURE CARD TEXT */
.feature-card h3 {
    color: #203B5C !important;
}

.feature-card p {
    color: #536780 !important;
}

.feature-icon {
    background: #E4F0FC !important;
    border: 1px solid #C5D9EF !important;
    color: #315783 !important;
}

/* HOW IT WORKS CARDS */
.step-card {
    background: linear-gradient(
        145deg, #FFFFFF, #F0F7FF
    ) !important;
    border: 1.5px solid #C5D7EA !important;
    border-radius: 16px !important;
    box-shadow: 0 5px 15px rgba(39, 72, 112, 0.07) !important;
    transition: all .4s ease !important;
}

.step-card:hover {
    transform: translateY(-5px) !important;
    border-color: #7899BD !important;
    box-shadow: 0 12px 24px rgba(39, 72, 112, 0.13) !important;
}

.step-card h4 {
    color: #203B5C !important;
}

.step-card p {
    color: #536780 !important;
}

/* METRIC CARDS */
[data-testid="stMetric"] {
    background: linear-gradient(
        145deg, #FFFFFF, #F0F7FF
    ) !important;
    border: 1.5px solid #C5D7EA !important;
    border-radius: 16px !important;
    box-shadow: 0 5px 15px rgba(39, 72, 112, 0.07) !important;
    transition: all .4s ease !important;
}

[data-testid="stMetric"]:hover {
    transform: translateY(-4px) !important;
    border-color: #7899BD !important;
    box-shadow: 0 11px 23px rgba(39, 72, 112, 0.13) !important;
}

[data-testid="stMetricLabel"] * {
    color: #536780 !important;
}

[data-testid="stMetricValue"] * {
    color: #203B5C !important;
}

/* BORDERED CONTAINERS */
[data-testid="stVerticalBlockBorderWrapper"] {
    background: #FFFFFF !important;
    border: 1.5px solid #C5D7EA !important;
    border-radius: 17px !important;
    box-shadow: 0 5px 16px rgba(39, 72, 112, 0.06) !important;
    transition: border-color .35s ease, box-shadow .35s ease !important;
}

[data-testid="stVerticalBlockBorderWrapper"]:hover {
    border-color: #91ACCC !important;
    box-shadow: 0 9px 22px rgba(39, 72, 112, 0.11) !important;
}

/* YELLOW WARNING BOX REPLACEMENT */
[data-testid="stAlert"] {
    background: #EEF6FF !important;
    border: 1.5px solid #B9CDE3 !important;
    border-left: 4px solid #527BA8 !important;
    border-radius: 13px !important;
    box-shadow: 0 4px 13px rgba(39, 72, 112, 0.06) !important;
}

[data-testid="stAlert"] * {
    color: #294766 !important;
}

/* SIDEBAR TEXT READABILITY */
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] {
    color: #E2EAF7 !important;
}

[data-testid="stSidebar"] [data-testid="stSelectbox"] label {
    color: #FFFFFF !important;
}

[data-testid="stSidebar"] [role="combobox"],
[data-testid="stSidebar"] [role="combobox"] * {
    color: #17233F !important;
    -webkit-text-fill-color: #17233F !important;
}

/* CHARTS AND TABLE FRAMES */
[data-testid="stVegaLiteChart"],
[data-testid="stArrowVegaLiteChart"],
[data-testid="stDataFrame"],
[data-testid="stTable"] {
    border: 1.5px solid #C5D7EA !important;
    border-radius: 14px !important;
    background: #FFFFFF !important;
}

/* GENERAL CONTENT TEXT */
[data-testid="stMain"] [data-testid="stMarkdownContainer"] p,
[data-testid="stMain"] [data-testid="stText"],
[data-testid="stMain"] li {
    color: #40516B !important;
}

/* IMAGE CARDS */
.visual-card {
    border: 1.5px solid #B9CDE3 !important;
    transition: transform .4s ease, box-shadow .4s ease !important;
}

.visual-card:hover {
    border-color: #7899BD !important;
    transform: translateY(-5px);
}

/* SMOOTH ENTRANCE ANIMATION */
@keyframes romanSenseCardEnter {
    from {
        opacity: 0;
        transform: translateY(12px);
    }
    to {
        opacity: 1;
        transform: translateY(0);
    }
}

/* ACCESSIBILITY */
@media (prefers-reduced-motion: reduce) {
    .feature-card,
    .step-card,
    .visual-card,
    [data-testid="stMetric"],
    [data-testid="stVerticalBlockBorderWrapper"] {
        animation: none !important;
        transition: none !important;
    }
}



</style>
""", unsafe_allow_html=True)


# ==========================================
# TABLE STYLING
# ==========================================

SENTIMENT_COLORS = {
    "Positive": "#DDF5EA",
    "Negative": "#FCE5E8",
    "Neutral": "#E5EDFA",
    "Unsure": "#F3EAFB"
}


def style_results_table(df):

    def color_rows(row):
        color = SENTIMENT_COLORS.get(
            row["Sentiment"], "#FFFFFF"
        )

        return [
            f"background-color: {color}; color: #17233F"
            for _ in row
        ]

    return (
        df.style
        .apply(color_rows, axis=1)
        .set_table_styles([
            {
                "selector": "th",
                "props": [
                    ("background-color", "#202B50"),
                    ("color", "white"),
                    ("font-weight", "bold"),
                    ("padding", "10px"),
                    ("font-size", "12px")
                ]
            },
            {
                "selector": "td",
                "props": [
                    ("padding", "9px"),
                    ("font-size", "12px"),
                    ("border-bottom", "1px solid #E5E9F3")
                ]
            }
        ])
    )


def style_summary_table(df):

    def color_rows(row):
        color = SENTIMENT_COLORS.get(
            row["Sentiment"], "#FFFFFF"
        )

        return [
            f"background-color: {color}; color: #17233F"
            for _ in row
        ]

    return (
        df.style
        .apply(color_rows, axis=1)
        .format({"Percentage": "{:.2f}%"})
        .set_table_styles([
            {
                "selector": "th",
                "props": [
                    ("background-color", "#202B50"),
                    ("color", "white"),
                    ("font-weight", "bold"),
                    ("padding", "10px"),
                    ("font-size", "12px")
                ]
            }
        ])
    )


def style_negative_table(df):

    return (
        df.style
        .set_properties(**{
            "background-color": "#FCE5E8",
            "color": "#17233F",
            "padding": "9px",
            "border-bottom": "1px solid #E5E9F3"
        })
        .set_table_styles([
            {
                "selector": "th",
                "props": [
                    ("background-color", "#202B50"),
                    ("color", "white"),
                    ("font-weight", "bold"),
                    ("padding", "10px"),
                    ("font-size", "12px")
                ]
            }
        ])
    )


# ==========================================
# LOAD TRAINED MODEL
# ==========================================

@st.cache_resource
def load_model():

    model_path = (
        Path(__file__).parent / "romansense_model.joblib"
    )

    return joblib.load(model_path)


try:

    model_package = load_model()

    word_vectorizer = model_package["word_vectorizer"]
    char_vectorizer = model_package["char_vectorizer"]
    sentiment_model = model_package["model"]

    UNSURE_THRESHOLD = model_package["unsure_threshold"]

except Exception as error:

    st.error(f"Model loading failed: {error}")
    st.stop()


# ==========================================
# SIDEBAR NAVIGATION
# ==========================================

st.sidebar.html("""
<div class="brand-container">

    <div class="brand-icon">RS</div>

    <div>
        <div class="brand-name">RomanSense</div>

        <div class="brand-subtitle">
            ROMAN URDU SENTIMENT ANALYZER
        </div>
    </div>

</div>
""")

st.sidebar.divider()

st.sidebar.markdown(
    '<div class="sidebar-label">NAVIGATION</div>',
    unsafe_allow_html=True
)

page = st.sidebar.selectbox(
    "Select Page",
    [
        "Home",
        "Analyse Comments",
        "Results",
        "About Model"
    ],
    label_visibility="collapsed"
)

st.sidebar.divider()


st.sidebar.html("""
<div style="padding: 8px 4px;">

    <div style="
        color: #FFFFFF;
        font-size: 15px;
        font-weight: 800;
        margin-bottom: 7px;
    ">
        RomanSense AI
    </div>

    <div style="
        color: #A9D8F5;
        font-size: 10px;
        font-weight: 800;
        letter-spacing: 1px;
        margin-bottom: 6px;
    ">
        INTELLIGENT SENTIMENT ANALYSIS
    </div>

    <div style="
        color: #D7DEF3;
        font-size: 11px;
        line-height: 1.8;
    ">
        Roman Urdu NLP System<br>
        AI-Powered Text Understanding
    </div>

</div>
""")



# ==========================================
# HOME PAGE
# ==========================================

if page == "Home":

    hero_html = textwrap.dedent("""
    <section class="hero-panel">

        <div>

            <div class="hero-kicker">
                AI-POWERED CUSTOMER INSIGHTS
            </div>

            <h1>
                Understand every<br>
                <span>customer voice.</span>
            </h1>

            <p>
                Turn Roman Urdu feedback into clear sentiment insights.
                Discover what customers love, what needs attention,
                and where your business can improve.
            </p>

            <div class="hero-pills">
                <span>Roman Urdu NLP</span>
                <span>Smart Sentiment Detection</span>
                <span>Customer Insights</span>
            </div>

        </div>

        <div class="hero-art">

            <div class="hero-orbit"></div>

            <div class="hero-ai-icon">
                RS
            </div>

            <div class="hero-float-card">

                <div class="hero-float-label">
                    SENTIMENT INTELLIGENCE
                </div>

                <div class="hero-float-value">
                    Listen. Understand. Improve.
                </div>

            </div>

        </div>

    </section>
    """)

    st.html(hero_html)




    st.markdown("## Welcome to RomanSense")

    st.markdown(
        "An AI-powered Roman Urdu Comment Sentiment Analyzer "
        "designed to understand customer feedback."
    )

    st.markdown(
        "RomanSense helps online sellers understand customer "
        "opinions through automated sentiment classification."
    )

    st.divider()

    st.markdown("## What Can RomanSense Do?")

    feature_data = [
        (
            "😊",
            "Positive Sentiment",
            "Identify happy customers and positive feedback about your products and services."
        ),
        (
            "⚠️",
            "Negative Sentiment",
            "Discover customer complaints and negative experiences that need attention."
        ),
        (
            "💬",
            "Neutral Sentiment",
            "Identify comments that express neither positive nor negative opinions."
        ),
        (
            "🔍",
            "Unsure Predictions",
            "Flag uncertain predictions for manual review."
        ),
        (
            "📊",
            "Sentiment Analytics",
            "Generate sentiment summaries and distribution charts."
        ),
        (
            "✍️",
            "Text Analysis",
            "Analyse multiple Roman Urdu comments directly."
        )
    ]

    col1, col2, col3 = st.columns(3)

    columns = [col1, col2, col3]

    for index, (icon, title, description) in enumerate(feature_data):

        with columns[index % 3]:

            st.markdown(
                f"""
                <div class="feature-card">
                    <div class="feature-icon">{icon}</div>
                    <h3>{title}</h3>
                    <p>{description}</p>
                </div>
                """,
                unsafe_allow_html=True
            )

        if index == 2:
            columns = [col1, col2, col3]

    st.divider()

    st.markdown("## How It Works")

    step1, step2, step3 = st.columns(3)

    with step1:

        st.markdown("""
        <div class="step-card">
            <div class="step-number">STEP 01</div>
            <h4>Enter Comments</h4>
            <p>Enter Roman Urdu customer feedback.</p>
        </div>
        """, unsafe_allow_html=True)

    with step2:

        st.markdown("""
        <div class="step-card">
            <div class="step-number">STEP 02</div>
            <h4>AI Analysis</h4>
            <p>The trained ML model analyses the comments.</p>
        </div>
        """, unsafe_allow_html=True)

    with step3:

        st.markdown("""
        <div class="step-card">
            <div class="step-number">STEP 03</div>
            <h4>View Results</h4>
            <p>Explore sentiment predictions and analytics.</p>
        </div>
        """, unsafe_allow_html=True)

    st.divider()

    st.success(
        "Ready to analyse? Open Analyse Comments from the sidebar."
    )

    st.warning(
        "AI predictions may not always be correct. "
        "Please review important comments manually."
    )

    st.markdown("""
    <div class="footer">
        RomanSense | AI-Powered Roman Urdu Sentiment Analyzer
        <br>
        Listen. Understand. Improve.
    </div>
    """, unsafe_allow_html=True)


# ==========================================
# ANALYSE COMMENTS PAGE
# ==========================================

elif page == "Analyse Comments":

    st.title("Analyse Roman Urdu Comments")
    st.markdown("""
    <div class="page-photo-banner" style="background-image:url('https://images.unsplash.com/photo-1552664730-d307ca884978?auto=format&fit=crop&w=1400&q=85');">
        <div><strong>Turn customer words into useful insights</strong><span>Enter Roman Urdu feedback and review the model's sentiment predictions.</span></div>
    </div>
    """, unsafe_allow_html=True)

    st.write(
        "Enter customer comments below and let RomanSense "
        "identify their sentiment."
    )

    st.divider()

    st.markdown("## Enter Your Comments")

    with st.container(border=True):

        comment_text = st.text_area(
            "Write your comments:",
            height=210,
            placeholder=(
                "Bohat achi product hai\n"
                "Delivery bohat late thi\n"
                "Theek hai\n"
                "Product ki quality zabardast hai"
            ),
            key="comment_text"
        )

        st.caption(
            "Enter multiple comments by writing each comment "
            "on a new line."
        )

        if st.button(
            "Analyse Comments",
            type="primary",
            width="stretch"
        ):

            if not comment_text.strip():

                st.error(
                    "Please enter at least one comment."
                )

            else:

                input_comments = [
                    line.strip()
                    for line in comment_text.splitlines()
                    if line.strip()
                ]

                try:

                    with st.spinner(
                        "RomanSense AI is analysing your comments..."
                    ):

                        # ORIGINAL MODEL PREDICTION LOGIC

                        word_features = (
                            word_vectorizer.transform(input_comments)
                        )

                        char_features = (
                            char_vectorizer.transform(input_comments)
                        )

                        combined_features = hstack(
                            [word_features, char_features]
                        ).tocsr()

                        predictions = sentiment_model.predict(
                            combined_features
                        )

                        decision_scores = (
                            sentiment_model.decision_function(
                                combined_features
                            )
                        )

                        sorted_scores = np.sort(
                            decision_scores,
                            axis=1
                        )

                        margins = (
                            sorted_scores[:, -1]
                            - sorted_scores[:, -2]
                        )

                        final_labels = [
                            "Unsure"
                            if margin < UNSURE_THRESHOLD
                            else prediction

                            for prediction, margin in zip(
                                predictions, margins
                            )
                        ]

                        results_df = pd.DataFrame({
                            "Comment": input_comments,
                            "Sentiment": final_labels,
                            "Review Status": [
                                "Manual review required"
                                if label == "Unsure"
                                else "Prediction available"
                                for label in final_labels
                            ]
                        })

                        st.session_state[
                            "analysis_results"
                        ] = results_df

                    st.success(
                        f"Analysis completed for {len(results_df)} comments!"
                    )

                    st.markdown("## Analysis Results")

                    st.dataframe(
                        style_results_table(results_df),
                        width="stretch",
                        hide_index=True
                    )

                    st.info(
                        "Unsure results require manual review. "
                        "Decision margins are not probability percentages."
                    )

                except Exception as error:

                    st.error(
                        f"An error occurred during analysis: {error}"
                    )


# ==========================================
# RESULTS PAGE
# ==========================================

elif page == "Results":

    st.title("Sentiment Analytics Dashboard")
    st.markdown("""
    <div class="page-photo-banner" style="background-image:url('https://images.unsplash.com/photo-1551288049-bebda4e38f71?auto=format&fit=crop&w=1400&q=85');">
        <div><strong>See the bigger picture</strong><span>Explore sentiment trends and customer feedback summaries.</span></div>
    </div>
    """, unsafe_allow_html=True)

    st.write(
        "Explore customer sentiment distribution and analysis results."
    )

    results_df = st.session_state.get(
        "analysis_results"
    )

    if results_df is None or results_df.empty:

        st.info(
            "No results available. Please analyse comments first."
        )

    else:

        total_comments = len(results_df)

        sentiment_counts = (
            results_df["Sentiment"]
            .value_counts()
            .reindex(
                ["Positive", "Negative", "Neutral", "Unsure"],
                fill_value=0
            )
        )

        sentiment_percentages = (
            sentiment_counts / total_comments * 100
        )

        st.divider()

        st.markdown("## Overall Summary")

        col1, col2, col3, col4, col5 = st.columns(5)

        col1.metric(
            "Total Comments",
            total_comments
        )

        col2.metric(
            "Positive",
            int(sentiment_counts["Positive"])
        )

        col3.metric(
            "Negative",
            int(sentiment_counts["Negative"])
        )

        col4.metric(
            "Neutral",
            int(sentiment_counts["Neutral"])
        )

        col5.metric(
            "Unsure",
            int(sentiment_counts["Unsure"])
        )

        st.divider()

        st.markdown("## Sentiment Distribution")

        chart_df = pd.DataFrame({
            "Sentiment": sentiment_counts.index,
            "Percentage": sentiment_percentages.values
        })

        chart_col1, chart_col2 = st.columns(2)

        with chart_col1:

            with st.container(border=True):

                st.markdown("### Sentiment Overview")

                st.bar_chart(
                    chart_df.set_index("Sentiment"),
                    color="#6556D9",
                    width="stretch"
                )

        with chart_col2:

            with st.container(border=True):

                st.markdown("### Sentiment Percentages")

                st.dataframe(
                    style_summary_table(chart_df),
                    width="stretch",
                    hide_index=True
                )

        st.divider()

        st.markdown("## Negative Customer Feedback")

        negative_comments = results_df[
            results_df["Sentiment"] == "Negative"
        ]

        if negative_comments.empty:

            st.success(
                "No comments were classified as Negative."
            )

        else:

            st.dataframe(
                style_negative_table(
                    negative_comments[
                        ["Comment", "Sentiment"]
                    ]
                ),
                width="stretch",
                hide_index=True
            )

        st.divider()

        st.markdown("## Download Analysis Results")

        csv_data = results_df.to_csv(
            index=False
        ).encode("utf-8-sig")

        st.download_button(
            "Download Results as CSV",
            data=csv_data,
            file_name="romansense_results.csv",
            mime="text/csv",
            width="stretch"
        )

        st.caption(
            "Percentages include all analysed comments, "
            "including Unsure results."
        )


# ==========================================
# ABOUT MODEL PAGE
# ==========================================

elif page == "About Model":

    st.title("About RomanSense Model")
    st.markdown("""
    <div class="page-photo-banner" style="background-image:url('https://images.unsplash.com/photo-1485827404703-89b55fcc595e?auto=format&fit=crop&w=1400&q=85');">
        <div><strong>Machine learning behind RomanSense</strong><span>Learn how text features and classification work together.</span></div>
    </div>
    """, unsafe_allow_html=True)

    st.write(
        "RomanSense uses a machine learning pipeline "
        "to classify Roman Urdu comments into sentiment categories."
    )

    st.divider()

    st.markdown("## Model Architecture")

    with st.container(border=True):

        st.markdown("### Word-Level TF-IDF")

        st.write(
            "Uses unigrams and bigrams to extract word-level features."
        )

        st.divider()

        st.markdown("### Character-Level TF-IDF")

        st.write(
            "Uses 3–5 character n-grams to capture character patterns."
        )

        st.divider()

        st.markdown("### Combined Features")

        st.write(
            "Combines word-level and character-level features."
        )

        st.divider()

        st.markdown("### Linear Support Vector Classifier")

        st.write(
            "Uses LinearSVC for sentiment classification."
        )

    st.divider()

    st.markdown("## Model Evaluation")

    metric_col1, metric_col2 = st.columns(2)

    metric_col1.metric(
        "Test Accuracy",
        f"{model_package['test_accuracy'] * 100:.2f}%"
    )

    metric_col2.metric(
        "Test Macro-F1",
        f"{model_package['test_macro_f1'] * 100:.2f}%"
    )

    st.divider()

    st.markdown("## Uncertainty Handling")

    st.write(
        f"Decision margin threshold: {UNSURE_THRESHOLD}"
    )

    st.caption(
        "This threshold is based on LinearSVC decision margins, "
        "not calibrated probabilities or confidence percentages."
    )

    st.warning(
        "The model may misclassify comments, especially when "
        "language is ambiguous, sarcastic, or context-dependent. "
        "Manual review is recommended."
    )

    st.divider()

    st.markdown("## Privacy")

    st.write(
        "Comments are processed during the application session. "
        "Analysis results are kept in the active Streamlit session."
    )

    st.markdown("""
    <div class="footer">
        RomanSense | Machine Learning Project
        <br>
        AI-Powered Roman Urdu Sentiment Analyzer
    </div>
    """, unsafe_allow_html=True)