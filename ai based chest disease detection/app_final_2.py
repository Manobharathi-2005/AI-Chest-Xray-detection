import os
import json
import hashlib
import streamlit as st
from PIL import Image
import numpy as np
import cv2
import ollama

st.set_page_config(
    page_title="PulmoScan — AI Chest Analysis",
    layout="wide",
    initial_sidebar_state="expanded",
    page_icon="🫁"
)

os.environ["OLLAMA_NO_CUDA"] = "1"

# ══════════════════════════════════════════════════════════════════════
#  LOCAL USER STORAGE  (JSON flat-file, no DB needed)
# ══════════════════════════════════════════════════════════════════════
USERS_FILE = "users.json"

def _load_users():
    if os.path.exists(USERS_FILE):
        try:
            with open(USERS_FILE) as f:
                return json.load(f)
        except Exception:
            pass
    return {}

def _save_users(users: dict):
    with open(USERS_FILE, "w") as f:
        json.dump(users, f, indent=2)

def _hash(pw: str) -> str:
    return hashlib.sha256(pw.encode()).hexdigest()

def auth_register(username: str, password: str, full_name: str, role: str) -> tuple[bool, str]:
    users = _load_users()
    if username in users:
        return False, "Username already exists."
    users[username] = {
        "password": _hash(password),
        "full_name": full_name,
        "role": role,
        "scans_run": 0,
    }
    _save_users(users)
    return True, "Account created!"

def auth_login(username: str, password: str) -> tuple[bool, str, dict]:
    users = _load_users()
    if username not in users:
        return False, "User not found.", {}
    if users[username]["password"] != _hash(password):
        return False, "Incorrect password.", {}
    return True, "Welcome back!", users[username]

def increment_scan(username: str):
    users = _load_users()
    if username in users:
        users[username]["scans_run"] = users[username].get("scans_run", 0) + 1
        _save_users(users)

# ══════════════════════════════════════════════════════════════════════
#  SHARED CSS  (login + main app share identical tokens)
# ══════════════════════════════════════════════════════════════════════
GLOBAL_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700;800&family=JetBrains+Mono:wght@300;400;500&display=swap');

:root {
  --bg-base:      #04080f;
  --glass-bg:     rgba(255,255,255,0.028);
  --glass-bg2:    rgba(255,255,255,0.052);
  --glass-border: rgba(255,255,255,0.07);
  --grad-teal:    linear-gradient(135deg,#0ef0d4,#0dbdff);
  --grad-rose:    linear-gradient(135deg,#ff6b6b,#ff9a56);
  --grad-violet:  linear-gradient(135deg,#a78bfa,#7c3aed);
  --grad-sage:    linear-gradient(135deg,#34d399,#059669);
  --grad-amber:   linear-gradient(135deg,#fbbf24,#f97316);
  --grad-hero:    linear-gradient(135deg,#0ef0d4 0%,#0dbdff 50%,#a78bfa 100%);
  --text-primary:   rgba(255,255,255,0.92);
  --text-secondary: rgba(255,255,255,0.52);
  --text-tertiary:  rgba(255,255,255,0.28);
  --shadow-md: 0 8px 32px rgba(0,0,0,0.5);
  --shadow-lg: 0 20px 60px rgba(0,0,0,0.6);
  --font-sans: 'Outfit',sans-serif;
  --font-mono: 'JetBrains Mono',monospace;
  --r-sm:10px; --r-md:16px; --r-lg:24px; --r-xl:32px;
}

*,*::before,*::after{box-sizing:border-box}
html,body,[class*="css"]{font-family:var(--font-sans)!important;color:var(--text-primary)!important}

[data-testid="stAppViewContainer"]{
  background:
    radial-gradient(ellipse 80% 50% at 10% 0%,  rgba(14,240,212,0.07) 0%,transparent 60%),
    radial-gradient(ellipse 60% 40% at 90% 20%, rgba(13,189,255,0.06) 0%,transparent 55%),
    radial-gradient(ellipse 70% 60% at 50% 100%,rgba(167,139,250,0.05) 0%,transparent 60%),
    var(--bg-base)!important;
  background-attachment:fixed!important;
}
[data-testid="stHeader"]{display:none!important}
#MainMenu,footer{visibility:hidden}
.block-container{padding:2rem 2.5rem 4rem!important;max-width:1280px!important}

/* ── Sidebar ── */
[data-testid="stSidebar"]{
  background:radial-gradient(ellipse 100% 40% at 50% 0%,rgba(14,240,212,0.04) 0%,transparent 60%),rgba(7,13,24,0.95)!important;
  border-right:1px solid var(--glass-border)!important;
  backdrop-filter:blur(20px)!important;
}
[data-testid="stSidebar"]>div:first-child{padding:1.5rem 1.2rem!important}

/* ── Typography helpers ── */
.t-display{
  font-size:clamp(1.6rem,3vw,2.2rem);font-weight:800;letter-spacing:-0.03em;line-height:1.1;
  background:var(--grad-hero);-webkit-background-clip:text;-webkit-text-fill-color:transparent;background-clip:text;
}
.t-label{font-family:var(--font-mono);font-size:0.62rem;letter-spacing:0.18em;text-transform:uppercase;color:var(--text-tertiary)}

/* ── Glass card ── */
.glass{
  background:var(--glass-bg);border:1px solid var(--glass-border);border-radius:var(--r-xl);
  backdrop-filter:blur(24px) saturate(1.3);-webkit-backdrop-filter:blur(24px) saturate(1.3);
  box-shadow:var(--shadow-md),inset 0 1px 0 rgba(255,255,255,0.05);
  padding:28px 30px;margin-bottom:20px;animation:fadeSlideUp 0.5s ease both;
}
.glass:hover{border-color:rgba(255,255,255,0.11);box-shadow:var(--shadow-lg),inset 0 1px 0 rgba(255,255,255,0.07);transition:border-color .3s,box-shadow .3s}
.glass-sm{background:var(--glass-bg);border:1px solid var(--glass-border);border-radius:var(--r-lg);backdrop-filter:blur(16px);-webkit-backdrop-filter:blur(16px);padding:18px 22px;margin-bottom:14px}

/* ── Section header ── */
.section-header{display:flex;align-items:center;gap:12px;margin-bottom:22px}
.step-pill{font-family:var(--font-mono);font-size:0.6rem;font-weight:500;letter-spacing:0.15em;padding:4px 10px;border-radius:20px;text-transform:uppercase;white-space:nowrap}
.step-1{background:rgba(14,240,212,0.12);color:#0ef0d4;border:1px solid rgba(14,240,212,0.2)}
.step-2{background:rgba(167,139,250,0.12);color:#a78bfa;border:1px solid rgba(167,139,250,0.2)}
.step-3{background:rgba(251,191,36,0.12);color:#fbbf24;border:1px solid rgba(251,191,36,0.2)}
.step-done{background:rgba(52,211,153,0.12);color:#34d399;border:1px solid rgba(52,211,153,0.2)}
.section-title{font-size:0.95rem;font-weight:600;color:var(--text-primary);letter-spacing:-0.01em}
.section-line{flex:1;height:1px;background:linear-gradient(90deg,var(--glass-border) 0%,transparent 100%)}

/* ── Hero ── */
.hero-wrap{position:relative;padding:36px 40px;border-radius:28px;margin-bottom:36px;overflow:hidden;border:1px solid var(--glass-border);background:var(--glass-bg);backdrop-filter:blur(32px);box-shadow:var(--shadow-md);animation:fadeSlideUp 0.6s ease both}
.hero-glow{position:absolute;top:-80px;right:-80px;width:320px;height:320px;background:radial-gradient(circle,rgba(14,240,212,0.1) 0%,transparent 65%);pointer-events:none}
.hero-glow2{position:absolute;bottom:-60px;left:-40px;width:240px;height:240px;background:radial-gradient(circle,rgba(167,139,250,0.07) 0%,transparent 65%);pointer-events:none}
.hero-eyebrow{font-family:var(--font-mono);font-size:0.62rem;letter-spacing:0.2em;text-transform:uppercase;color:#0ef0d4;margin-bottom:10px;opacity:0.8}
.hero-sub{font-size:0.875rem;color:var(--text-secondary);margin-top:8px;max-width:520px;line-height:1.6}
.hero-badge{display:inline-block;font-family:var(--font-mono);font-size:0.58rem;letter-spacing:0.15em;padding:5px 14px;border-radius:20px;background:rgba(255,107,107,0.12);border:1px solid rgba(255,107,107,0.2);color:#ff8585;text-transform:uppercase;margin-top:18px}

/* ── Stat tile ── */
.stat-tile{background:var(--glass-bg);border:1px solid var(--glass-border);border-radius:var(--r-lg);padding:22px 24px;position:relative;overflow:hidden;transition:transform .2s,box-shadow .2s}
.stat-tile:hover{transform:translateY(-2px);box-shadow:var(--shadow-md)}
.stat-tile-accent{position:absolute;top:0;left:0;right:0;height:2px;border-radius:2px 2px 0 0}
.stat-tile-label{font-family:var(--font-mono);font-size:0.6rem;letter-spacing:0.18em;text-transform:uppercase;color:var(--text-tertiary);margin-top:6px}
.stat-tile-value{font-size:1.9rem;font-weight:800;letter-spacing:-0.03em;margin-top:4px;background:var(--grad-teal);-webkit-background-clip:text;-webkit-text-fill-color:transparent;background-clip:text}
.stat-tile-value.danger{background:var(--grad-rose);-webkit-background-clip:text;background-clip:text}
.stat-tile-value.success{background:var(--grad-sage);-webkit-background-clip:text;background-clip:text}

/* ── Prob bars ── */
.prob-list{display:flex;flex-direction:column;gap:10px}
.prob-row{display:grid;grid-template-columns:158px 1fr 46px;align-items:center;gap:12px}
.prob-name{font-size:0.78rem;font-weight:500;color:var(--text-primary);white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.prob-hint{font-family:var(--font-mono);font-size:0.6rem;color:var(--text-tertiary);display:block;margin-top:1px}
.prob-track{height:5px;background:rgba(255,255,255,0.05);border-radius:8px;overflow:hidden}
.prob-fill{height:100%;border-radius:8px;transition:width .9s cubic-bezier(0.22,1,0.36,1)}
.prob-fill.hi{background:var(--grad-rose);box-shadow:0 0 8px rgba(255,107,107,0.4)}
.prob-fill.md{background:var(--grad-amber)}
.prob-fill.lo{background:var(--grad-teal)}
.prob-pct{font-family:var(--font-mono);font-size:0.68rem;color:var(--text-secondary);text-align:right}

/* ── Alert ── */
.alert{display:flex;gap:12px;align-items:flex-start;padding:16px 20px;border-radius:var(--r-md);font-size:0.84rem;line-height:1.55;animation:fadeSlideUp .4s ease both;margin:14px 0}
.alert-icon{font-size:1rem;flex-shrink:0;margin-top:1px}
.alert.info{background:rgba(13,189,255,0.07);border:1px solid rgba(13,189,255,0.18)}
.alert.success{background:rgba(52,211,153,0.07);border:1px solid rgba(52,211,153,0.18)}
.alert.warn{background:rgba(251,191,36,0.07);border:1px solid rgba(251,191,36,0.18)}
.alert.danger{background:rgba(255,107,107,0.07);border:1px solid rgba(255,107,107,0.18)}

/* ── Sidebar text ── */
.sb-logo{font-size:1.05rem;font-weight:800;letter-spacing:-0.02em;padding:6px 2px 22px;border-bottom:1px solid var(--glass-border);margin-bottom:22px;background:var(--grad-teal);-webkit-background-clip:text;-webkit-text-fill-color:transparent;background-clip:text}
.sb-section{font-family:var(--font-mono);font-size:0.58rem;letter-spacing:0.2em;text-transform:uppercase;color:var(--text-tertiary);margin:20px 0 10px;padding-bottom:6px;border-bottom:1px solid var(--glass-border)}
.risk-card{background:var(--glass-bg2);border:1px solid var(--glass-border);border-radius:var(--r-md);padding:16px 18px;margin-top:12px;text-align:center}
.risk-label-text{font-family:var(--font-mono);font-size:0.58rem;letter-spacing:0.18em;text-transform:uppercase;color:var(--text-tertiary);margin-bottom:6px}
.risk-value{font-size:1.3rem;font-weight:800;letter-spacing:-0.02em}

/* ── Widget overrides ── */
[data-testid="stWidgetLabel"] p,.stSelectbox label p,.stNumberInput label p,.stFileUploader label p,.stTextInput label p{font-family:var(--font-mono)!important;font-size:0.63rem!important;letter-spacing:0.15em!important;text-transform:uppercase!important;color:var(--text-tertiary)!important}
div[data-baseweb="select"]>div{background:rgba(255,255,255,0.04)!important;border:1px solid var(--glass-border)!important;border-radius:var(--r-sm)!important;color:var(--text-primary)!important;font-family:var(--font-sans)!important;font-size:0.85rem!important;transition:border-color .2s}
div[data-baseweb="select"]>div:hover,div[data-baseweb="select"]>div:focus-within{border-color:rgba(14,240,212,0.35)!important;box-shadow:0 0 0 3px rgba(14,240,212,0.06)!important}
div[data-baseweb="input"] input{background:rgba(255,255,255,0.04)!important;border:1px solid var(--glass-border)!important;border-radius:var(--r-sm)!important;color:var(--text-primary)!important;font-family:var(--font-sans)!important;font-size:0.85rem!important}
div[data-baseweb="input"] input:focus{border-color:rgba(14,240,212,0.35)!important;box-shadow:0 0 0 3px rgba(14,240,212,0.06)!important;outline:none!important}
[data-testid="stFileUploader"] section{background:rgba(255,255,255,0.02)!important;border:1px dashed rgba(255,255,255,0.1)!important;border-radius:var(--r-lg)!important;transition:border-color .25s,background .25s}
[data-testid="stFileUploader"] section:hover{background:rgba(14,240,212,0.03)!important;border-color:rgba(14,240,212,0.25)!important}
[data-testid="stFileUploader"] section p{font-family:var(--font-sans)!important;font-size:0.82rem!important;color:var(--text-secondary)!important}

/* ── Buttons ── */
.stButton>button{font-family:var(--font-sans)!important;font-weight:600!important;font-size:0.82rem!important;border-radius:var(--r-sm)!important;padding:10px 22px!important;border:none!important;letter-spacing:0.01em!important;transition:all .22s ease!important;width:100%}
div[data-testid="column"]:nth-child(1) .stButton>button{background:linear-gradient(135deg,#0ef0d4,#0dbdff)!important;color:#04080f!important;box-shadow:0 4px 18px rgba(14,240,212,0.25)!important}
div[data-testid="column"]:nth-child(1) .stButton>button:hover{transform:translateY(-2px)!important;box-shadow:0 8px 28px rgba(14,240,212,0.38)!important}
div[data-testid="column"]:nth-child(2) .stButton>button{background:rgba(167,139,250,0.12)!important;color:#a78bfa!important;border:1px solid rgba(167,139,250,0.22)!important}
div[data-testid="column"]:nth-child(2) .stButton>button:hover{background:rgba(167,139,250,0.2)!important;transform:translateY(-1px)!important}
div[data-testid="column"]:nth-child(3) .stButton>button{background:rgba(52,211,153,0.1)!important;color:#34d399!important;border:1px solid rgba(52,211,153,0.2)!important}
div[data-testid="column"]:nth-child(3) .stButton>button:hover{background:rgba(52,211,153,0.18)!important;transform:translateY(-1px)!important}
div[data-testid="column"]:nth-child(4) .stButton>button{background:rgba(255,107,107,0.08)!important;color:#ff8585!important;border:1px solid rgba(255,107,107,0.18)!important}
div[data-testid="column"]:nth-child(4) .stButton>button:hover{background:rgba(255,107,107,0.14)!important;transform:translateY(-1px)!important}
.stDownloadButton>button{background:linear-gradient(135deg,rgba(52,211,153,0.2),rgba(5,150,105,0.2))!important;color:#34d399!important;border:1px solid rgba(52,211,153,0.3)!important;border-radius:var(--r-sm)!important;font-family:var(--font-sans)!important;font-weight:600!important;font-size:0.82rem!important;width:100%!important;padding:10px 22px!important}
.stDownloadButton>button:hover{background:linear-gradient(135deg,rgba(52,211,153,0.3),rgba(5,150,105,0.3))!important;transform:translateY(-1px)!important}

/* ── Expander / image / misc ── */
[data-testid="stExpander"]{background:var(--glass-bg)!important;border:1px solid var(--glass-border)!important;border-radius:var(--r-md)!important;backdrop-filter:blur(12px)!important}
details summary span{font-family:var(--font-sans)!important;font-size:0.82rem!important;font-weight:500!important;color:var(--text-secondary)!important}
[data-testid="stImage"] img{border-radius:var(--r-lg)!important;border:1px solid var(--glass-border)!important}
[data-testid="stSpinner"]{color:var(--text-secondary)!important}
[data-testid="metric-container"]{background:var(--glass-bg)!important;border:1px solid var(--glass-border)!important;border-radius:var(--r-lg)!important;padding:18px 20px!important}
[data-testid="stMetricLabel"]{font-family:var(--font-mono)!important;font-size:0.6rem!important;letter-spacing:0.15em!important;color:var(--text-tertiary)!important}
[data-testid="stMetricValue"]{font-family:var(--font-sans)!important;font-weight:800!important;color:var(--text-primary)!important}
::-webkit-scrollbar{width:4px;height:4px}
::-webkit-scrollbar-track{background:transparent}
::-webkit-scrollbar-thumb{background:rgba(255,255,255,0.1);border-radius:4px}
::-webkit-scrollbar-thumb:hover{background:rgba(14,240,212,0.3)}

/* ── Animations ── */
@keyframes fadeSlideUp{from{opacity:0;transform:translateY(14px)}to{opacity:1;transform:translateY(0)}}
@keyframes pulseGlow{0%,100%{box-shadow:0 0 0 0 rgba(14,240,212,0)}50%{box-shadow:0 0 18px 4px rgba(14,240,212,0.15)}}
@keyframes float{0%,100%{transform:translateY(0)}50%{transform:translateY(-8px)}}
.anim-delay-1{animation-delay:.08s}.anim-delay-2{animation-delay:.16s}.anim-delay-3{animation-delay:.24s}.anim-delay-4{animation-delay:.32s}

/* ── Misc ── */
.empty-state{display:flex;flex-direction:column;align-items:center;justify-content:center;padding:64px 32px;text-align:center;animation:fadeSlideUp .5s ease both}
.empty-icon{font-size:3.2rem;margin-bottom:16px;opacity:0.2;animation:pulseGlow 3s ease-in-out infinite}
.empty-text{font-family:var(--font-mono);font-size:0.7rem;letter-spacing:0.12em;color:var(--text-tertiary);text-transform:uppercase;line-height:1.8}
.fancy-divider{height:1px;background:linear-gradient(90deg,transparent,var(--glass-border) 30%,var(--glass-border) 70%,transparent);margin:28px 0}
.ai-explanation{font-size:0.855rem;line-height:1.75;color:rgba(255,255,255,0.72);padding:6px 2px;font-weight:300}
.disease-tags{display:flex;flex-wrap:wrap;gap:8px;margin-top:14px}
.disease-tag{font-family:var(--font-mono);font-size:0.65rem;padding:5px 12px;border-radius:20px;background:rgba(255,107,107,0.1);border:1px solid rgba(255,107,107,0.2);color:#ffaaaa;letter-spacing:0.05em}
.gradcam-caption{font-family:var(--font-mono);font-size:0.63rem;color:var(--text-tertiary);letter-spacing:0.08em;line-height:1.7;margin-top:10px;padding:12px 14px;background:rgba(255,255,255,0.02);border-radius:var(--r-sm);border:1px solid var(--glass-border)}

/* ══ LOGIN PAGE ══════════════════════════════════════════════════════ */
.login-wrap{
  min-height:80vh;display:flex;align-items:center;justify-content:center;
  padding:40px 20px;
}
.login-card{
  width:100%;max-width:440px;
  background:var(--glass-bg2);
  border:1px solid var(--glass-border);
  border-radius:28px;
  backdrop-filter:blur(32px) saturate(1.4);
  -webkit-backdrop-filter:blur(32px) saturate(1.4);
  box-shadow:var(--shadow-lg),inset 0 1px 0 rgba(255,255,255,0.06);
  padding:40px 38px;
  animation:fadeSlideUp .6s ease both;
  position:relative;overflow:hidden;
}
.login-card::before{
  content:'';position:absolute;top:-100px;right:-100px;
  width:280px;height:280px;
  background:radial-gradient(circle,rgba(14,240,212,0.08) 0%,transparent 65%);
  pointer-events:none;
}
.login-card::after{
  content:'';position:absolute;bottom:-80px;left:-60px;
  width:220px;height:220px;
  background:radial-gradient(circle,rgba(167,139,250,0.06) 0%,transparent 65%);
  pointer-events:none;
}
.login-logo-wrap{text-align:center;margin-bottom:30px}
.login-logo-icon{font-size:2.8rem;animation:float 3.5s ease-in-out infinite;display:inline-block;margin-bottom:10px}
.login-logo-text{
  font-size:1.55rem;font-weight:800;letter-spacing:-0.03em;
  background:var(--grad-hero);-webkit-background-clip:text;-webkit-text-fill-color:transparent;background-clip:text;
  display:block;
}
.login-logo-sub{font-family:var(--font-mono);font-size:0.6rem;letter-spacing:0.2em;color:var(--text-tertiary);text-transform:uppercase;margin-top:4px}
.login-tab-row{display:flex;gap:6px;margin-bottom:28px;background:rgba(255,255,255,0.03);border-radius:10px;padding:4px}
.login-tab{
  flex:1;text-align:center;padding:9px 0;border-radius:8px;
  font-family:var(--font-mono);font-size:0.68rem;letter-spacing:0.1em;text-transform:uppercase;
  cursor:pointer;transition:all .22s ease;color:var(--text-tertiary);border:none;background:transparent;
}
.login-tab.active{background:rgba(14,240,212,0.12);color:#0ef0d4;border:1px solid rgba(14,240,212,0.22)}
.login-field-label{font-family:var(--font-mono);font-size:0.6rem;letter-spacing:0.15em;text-transform:uppercase;color:var(--text-tertiary);margin-bottom:7px;display:block}
.login-input-wrap{margin-bottom:16px}
.login-btn{
  width:100%;padding:13px;border:none;border-radius:10px;
  background:linear-gradient(135deg,#0ef0d4,#0dbdff);
  color:#04080f;font-family:var(--font-sans);font-weight:700;font-size:0.9rem;
  letter-spacing:0.02em;cursor:pointer;
  box-shadow:0 4px 20px rgba(14,240,212,0.28);
  transition:all .22s ease;margin-top:8px;
}
.login-btn:hover{transform:translateY(-2px);box-shadow:0 8px 30px rgba(14,240,212,0.4)}
.login-divider{height:1px;background:linear-gradient(90deg,transparent,var(--glass-border),transparent);margin:24px 0}
.login-footer{text-align:center;font-family:var(--font-mono);font-size:0.58rem;letter-spacing:0.12em;color:var(--text-tertiary);text-transform:uppercase;line-height:1.8}

/* ══ CREDITS PAGE ══════════════════════════════════════════════════ */
.credits-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:18px;margin-top:8px}
.credit-card{
  background:var(--glass-bg);border:1px solid var(--glass-border);
  border-radius:var(--r-lg);padding:24px 26px;
  backdrop-filter:blur(16px);-webkit-backdrop-filter:blur(16px);
  animation:fadeSlideUp .5s ease both;
  transition:transform .2s,box-shadow .2s;
}
.credit-card:hover{transform:translateY(-3px);box-shadow:var(--shadow-md)}
.credit-card-top{display:flex;align-items:center;gap:14px;margin-bottom:14px}
.credit-avatar{
  width:46px;height:46px;border-radius:50%;
  display:flex;align-items:center;justify-content:center;
  font-size:1.3rem;flex-shrink:0;
}
.credit-name{font-size:0.95rem;font-weight:700;letter-spacing:-0.01em;color:var(--text-primary)}
.credit-role{font-family:var(--font-mono);font-size:0.6rem;letter-spacing:0.12em;text-transform:uppercase;color:var(--text-tertiary);margin-top:2px}
.credit-desc{font-size:0.8rem;line-height:1.65;color:var(--text-secondary)}
.credit-tag{display:inline-block;font-family:var(--font-mono);font-size:0.58rem;padding:3px 9px;border-radius:12px;margin:3px 3px 0 0;letter-spacing:0.06em}
.tag-teal{background:rgba(14,240,212,0.1);border:1px solid rgba(14,240,212,0.2);color:#0ef0d4}
.tag-violet{background:rgba(167,139,250,0.1);border:1px solid rgba(167,139,250,0.2);color:#a78bfa}
.tag-rose{background:rgba(255,107,107,0.1);border:1px solid rgba(255,107,107,0.2);color:#ff8585}
.tag-amber{background:rgba(251,191,36,0.1);border:1px solid rgba(251,191,36,0.2);color:#fbbf24}
.tag-sage{background:rgba(52,211,153,0.1);border:1px solid rgba(52,211,153,0.2);color:#34d399}
.tech-pill{display:inline-flex;align-items:center;gap:6px;padding:8px 16px;border-radius:20px;background:var(--glass-bg);border:1px solid var(--glass-border);font-size:0.78rem;font-weight:500;margin:4px;color:var(--text-secondary)}
.tech-pill-icon{font-size:1rem}

/* ══ USER PROFILE CARD ═══════════════════════════════════════════════ */
.profile-card{
  display:flex;align-items:center;gap:14px;
  background:var(--glass-bg2);border:1px solid var(--glass-border);border-radius:var(--r-md);
  padding:14px 16px;margin-bottom:6px;
}
.profile-avatar{
  width:38px;height:38px;border-radius:50%;
  background:linear-gradient(135deg,#0ef0d4,#0dbdff);
  display:flex;align-items:center;justify-content:center;
  font-size:1rem;font-weight:800;color:#04080f;flex-shrink:0;
}
.profile-name{font-size:0.88rem;font-weight:600;color:var(--text-primary)}
.profile-role{font-family:var(--font-mono);font-size:0.58rem;letter-spacing:0.12em;text-transform:uppercase;color:var(--text-tertiary);margin-top:2px}
</style>
"""

st.markdown(GLOBAL_CSS, unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════
#  SESSION STATE INIT
# ══════════════════════════════════════════════════════════════════════
for k, v in [("logged_in", False), ("username", ""), ("user_info", {}), ("page", "login"), ("auth_tab", "login")]:
    if k not in st.session_state:
        st.session_state[k] = v

# ══════════════════════════════════════════════════════════════════════
#  ██  LOGIN / REGISTER PAGE
# ══════════════════════════════════════════════════════════════════════
def render_login():
    # Hide sidebar on login
    st.markdown("<style>[data-testid='stSidebar']{display:none!important}</style>", unsafe_allow_html=True)

    st.markdown('<div class="login-wrap">', unsafe_allow_html=True)

    col = st.columns([1, 1.6, 1])[1]
    with col:
        # Logo
        st.markdown("""
        <div class="login-logo-wrap">
            <span class="login-logo-icon">🫁</span>
            <span class="login-logo-text">PulmoScan AI</span>
            <div class="login-logo-sub">Chest X-ray · Deep Learning Pipeline · v3.0</div>
        </div>
        """, unsafe_allow_html=True)

        # Tab switcher (visual only — state-driven)
        tab_login_active   = "active" if st.session_state.auth_tab == "login"    else ""
        tab_reg_active     = "active" if st.session_state.auth_tab == "register" else ""
        st.markdown(f"""
        <div class="login-tab-row">
            <div class="login-tab {tab_login_active}" onclick="">Sign In</div>
            <div class="login-tab {tab_reg_active}" onclick="">Create Account</div>
        </div>
        """, unsafe_allow_html=True)

        # Real tab toggle via Streamlit radio (styled away)
        tab = st.radio("", ["Sign In", "Create Account"], horizontal=True,
                       label_visibility="collapsed",
                       index=0 if st.session_state.auth_tab == "login" else 1)
        st.session_state.auth_tab = "login" if tab == "Sign In" else "register"

        # ── SIGN IN ──────────────────────────────────────────────────
        if st.session_state.auth_tab == "login":
            username = st.text_input("Username", placeholder="your_username", key="li_user")
            password = st.text_input("Password", type="password", placeholder="••••••••", key="li_pass")

            if st.button("Sign In  →", key="login_btn"):
                if not username or not password:
                    st.markdown('<div class="alert warn"><span class="alert-icon">⚠️</span><span>Please fill in all fields.</span></div>', unsafe_allow_html=True)
                else:
                    ok, msg, info = auth_login(username, password)
                    if ok:
                        st.session_state.logged_in = True
                        st.session_state.username  = username
                        st.session_state.user_info = info
                        st.session_state.page      = "app"
                        st.rerun()
                    else:
                        st.markdown(f'<div class="alert danger"><span class="alert-icon">✕</span><span>{msg}</span></div>', unsafe_allow_html=True)

            st.markdown('<div class="login-divider"></div>', unsafe_allow_html=True)
            st.markdown('<div class="login-footer">Don\'t have an account? Switch to Create Account above.</div>', unsafe_allow_html=True)

        # ── CREATE ACCOUNT ───────────────────────────────────────────
        else:
            full_name = st.text_input("Full Name", placeholder="Dr. Jane Smith", key="reg_name")
            username  = st.text_input("Username", placeholder="drjanesmith", key="reg_user")
            role      = st.selectbox("Role", ["Radiologist","Clinician","Researcher","Student","Other"], key="reg_role")
            password  = st.text_input("Password", type="password", placeholder="Min 6 characters", key="reg_pass")
            confirm   = st.text_input("Confirm Password", type="password", placeholder="Repeat password", key="reg_conf")

            if st.button("Create Account  →", key="register_btn"):
                if not all([full_name, username, password, confirm]):
                    st.markdown('<div class="alert warn"><span class="alert-icon">⚠️</span><span>Please fill in all fields.</span></div>', unsafe_allow_html=True)
                elif len(password) < 6:
                    st.markdown('<div class="alert warn"><span class="alert-icon">⚠️</span><span>Password must be at least 6 characters.</span></div>', unsafe_allow_html=True)
                elif password != confirm:
                    st.markdown('<div class="alert danger"><span class="alert-icon">✕</span><span>Passwords do not match.</span></div>', unsafe_allow_html=True)
                else:
                    ok, msg = auth_register(username, password, full_name, role)
                    if ok:
                        st.markdown(f'<div class="alert success"><span class="alert-icon">✅</span><span>{msg} Please sign in.</span></div>', unsafe_allow_html=True)
                        st.session_state.auth_tab = "login"
                        st.rerun()
                    else:
                        st.markdown(f'<div class="alert danger"><span class="alert-icon">✕</span><span>{msg}</span></div>', unsafe_allow_html=True)

    st.markdown('</div>', unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════
#  ██  CREDITS PAGE
# ══════════════════════════════════════════════════════════════════════
def render_credits():
    # ── Shared back-button CSS ───────────────────────────────────────
    st.markdown("""
    <style>
    .back-btn-wrap .stButton>button {
        background: rgba(255,255,255,0.04) !important;
        border: 1px solid rgba(255,255,255,0.1) !important;
        color: rgba(255,255,255,0.55) !important;
        font-family: 'JetBrains Mono', monospace !important;
        font-size: 0.68rem !important;
        font-weight: 500 !important;
        letter-spacing: 0.12em !important;
        text-transform: uppercase !important;
        padding: 9px 22px !important;
        border-radius: 20px !important;
        width: auto !important;
        backdrop-filter: blur(10px) !important;
        transition: all 0.22s ease !important;
    }
    .back-btn-wrap .stButton>button:hover {
        background: rgba(14,240,212,0.08) !important;
        border-color: rgba(14,240,212,0.3) !important;
        color: #0ef0d4 !important;
        transform: translateX(-3px) translateY(0) !important;
        box-shadow: 0 0 16px rgba(14,240,212,0.1) !important;
    }
    /* ── Pricing cards ─────────────────────────────────────────── */
    .plan-grid { display: flex; gap: 20px; margin-top: 8px; flex-wrap: wrap; }
    .plan-card {
        flex: 1; min-width: 220px;
        border-radius: 22px;
        padding: 30px 26px 26px;
        position: relative;
        overflow: hidden;
        transition: transform 0.25s ease, box-shadow 0.25s ease;
        cursor: default;
    }
    .plan-card:hover { transform: translateY(-6px); }

    /* Basic */
    .plan-basic {
        background: rgba(255,255,255,0.03);
        border: 1px solid rgba(255,255,255,0.08);
        box-shadow: 0 8px 32px rgba(0,0,0,0.4);
    }
    /* Pro – highlighted */
    .plan-pro {
        background: linear-gradient(145deg, rgba(14,240,212,0.08) 0%, rgba(13,189,255,0.06) 100%);
        border: 1px solid rgba(14,240,212,0.28);
        box-shadow: 0 8px 40px rgba(14,240,212,0.18), 0 0 0 1px rgba(14,240,212,0.1);
    }
    /* Plus */
    .plan-plus {
        background: linear-gradient(145deg, rgba(167,139,250,0.08) 0%, rgba(124,58,237,0.06) 100%);
        border: 1px solid rgba(167,139,250,0.28);
        box-shadow: 0 8px 40px rgba(167,139,250,0.15);
    }

    .plan-badge {
        position: absolute; top: 16px; right: 16px;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.56rem; font-weight: 700;
        letter-spacing: 0.14em; text-transform: uppercase;
        padding: 3px 10px; border-radius: 20px;
    }
    .badge-popular {
        background: rgba(14,240,212,0.18);
        border: 1px solid rgba(14,240,212,0.35);
        color: #0ef0d4;
    }
    .badge-power {
        background: rgba(167,139,250,0.18);
        border: 1px solid rgba(167,139,250,0.35);
        color: #a78bfa;
    }

    .plan-icon { font-size: 2rem; margin-bottom: 12px; display: block; }
    .plan-name {
        font-family: 'Outfit', sans-serif;
        font-size: 1.1rem; font-weight: 800;
        letter-spacing: -0.02em; margin-bottom: 2px;
    }
    .plan-name-basic  { color: rgba(255,255,255,0.75); }
    .plan-name-pro    { color: #0ef0d4; }
    .plan-name-plus   { color: #a78bfa; }

    .plan-price {
        font-family: 'Outfit', sans-serif;
        font-size: 2.2rem; font-weight: 800;
        letter-spacing: -0.04em; line-height: 1;
        margin: 14px 0 4px;
    }
    .plan-price-basic { color: rgba(255,255,255,0.85); }
    .plan-price-pro   {
        background: linear-gradient(135deg, #0ef0d4, #0dbdff);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
        background-clip: text;
    }
    .plan-price-plus  {
        background: linear-gradient(135deg, #a78bfa, #7c3aed);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
        background-clip: text;
    }
    .plan-period {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.65rem; letter-spacing: 0.1em;
        color: rgba(255,255,255,0.3);
        text-transform: uppercase; margin-bottom: 20px; display: block;
    }

    .plan-divider {
        height: 1px;
        background: rgba(255,255,255,0.07);
        margin: 18px 0;
    }
    .plan-features { list-style: none; padding: 0; margin: 0 0 24px; }
    .plan-features li {
        font-size: 0.83rem; line-height: 1.6;
        color: rgba(255,255,255,0.6);
        padding: 5px 0;
        display: flex; align-items: flex-start; gap: 9px;
    }
    .plan-features li .feat-icon {
        flex-shrink: 0; margin-top: 2px;
        font-size: 0.72rem; font-weight: 700;
        font-family: 'JetBrains Mono', monospace;
    }
    .feat-on-basic  { color: rgba(255,255,255,0.4); }
    .feat-on-pro    { color: #0ef0d4; }
    .feat-on-plus   { color: #a78bfa; }
    .feat-off       { color: rgba(255,255,255,0.18); text-decoration: line-through; }

    .plan-btn {
        display: block; width: 100%;
        padding: 11px 0; border-radius: 10px;
        font-family: 'Outfit', sans-serif;
        font-size: 0.82rem; font-weight: 700;
        letter-spacing: 0.02em; text-align: center;
        border: none; cursor: default;
        transition: opacity 0.2s;
    }
    .plan-btn-basic {
        background: rgba(255,255,255,0.06);
        border: 1px solid rgba(255,255,255,0.12);
        color: rgba(255,255,255,0.7);
    }
    .plan-btn-pro {
        background: linear-gradient(135deg, #0ef0d4, #0dbdff);
        color: #04080f;
        box-shadow: 0 4px 18px rgba(14,240,212,0.3);
    }
    .plan-btn-plus {
        background: linear-gradient(135deg, #a78bfa, #7c3aed);
        color: #ffffff;
        box-shadow: 0 4px 18px rgba(167,139,250,0.3);
    }
    .plan-btn:hover { opacity: 0.88; }

    .plan-current-tag {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.58rem; letter-spacing: 0.12em; text-transform: uppercase;
        text-align: center; margin-top: 10px;
        color: rgba(255,255,255,0.28);
    }
    </style>
    """, unsafe_allow_html=True)

    # ── Back button (top) ───────────────────────────────────────────
    bcol, _ = st.columns([1, 5])
    with bcol:
        st.markdown('<div class="back-btn-wrap">', unsafe_allow_html=True)
        if st.button("\u2190  Home", key="credits_back_top"):
            st.session_state.page = "app"
            st.rerun()
        st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="fancy-divider" style="margin:14px 0 26px"></div>', unsafe_allow_html=True)

    # ── Hero ────────────────────────────────────────────────────────
    st.markdown("""
    <div class="hero-wrap">
        <div class="hero-glow"></div>
        <div class="hero-glow2"></div>
        <div class="hero-eyebrow">About · Plans · Team · Stack</div>
        <div class="t-display">Credits & Plans</div>
        <div class="hero-sub">
            Explore PulmoScan AI's access plans and meet the team behind the project.
        </div>
    </div>
    """, unsafe_allow_html=True)

    def section(step, cls, title):
        st.markdown(
            f'<div class="section-header">'
            f'<span class="step-pill {cls}">{step}</span>'
            f'<span class="section-title">{title}</span>'
            f'<span class="section-line"></span></div>',
            unsafe_allow_html=True
        )

    # ════════════════════════════════════════════════════════════════
    #  PRICING PLANS
    # ════════════════════════════════════════════════════════════════
    section("01  Plans", "step-1", "Choose Your Access Plan")

    PLANS_HTML = """
    <div class="plan-grid">

      <!-- BASIC -->
      <div class="plan-card plan-basic">
        <span class="plan-icon">🩺</span>
        <div class="plan-name plan-name-basic">Basic</div>
        <div class="plan-price plan-price-basic">Free</div>
        <span class="plan-period">Forever · No card required</span>
        <div class="plan-divider"></div>
        <ul class="plan-features">
          <li><span class="feat-icon feat-on-basic">✓</span> Upload chest X-ray (PNG/JPG)</li>
          <li><span class="feat-icon feat-on-basic">✓</span> Binary triage (Normal / Disease)</li>
          <li><span class="feat-icon feat-on-basic">✓</span> 5 scans per day</li>
          <li><span class="feat-icon feat-on-basic">✓</span> Basic result display</li>
          <li><span class="feat-icon feat-off">✗</span> 14-class pathology detection</li>
          <li><span class="feat-icon feat-off">✗</span> Grad-CAM heatmap</li>
          <li><span class="feat-icon feat-off">✗</span> AI clinical summary</li>
          <li><span class="feat-icon feat-off">✗</span> CSV export</li>
          <li><span class="feat-icon feat-off">✗</span> Lifestyle risk analysis</li>
        </ul>
        <div class="plan-btn plan-btn-basic">Get Started Free</div>
        <div class="plan-current-tag">Current plan</div>
      </div>

      <!-- PRO -->
      <div class="plan-card plan-pro">
        <span class="plan-badge badge-popular">Most Popular</span>
        <span class="plan-icon">🔬</span>
        <div class="plan-name plan-name-pro">Pro</div>
        <div class="plan-price plan-price-pro">₹499</div>
        <span class="plan-period">Per month · Billed monthly</span>
        <div class="plan-divider"></div>
        <ul class="plan-features">
          <li><span class="feat-icon feat-on-pro">✓</span> Everything in Basic</li>
          <li><span class="feat-icon feat-on-pro">✓</span> 14-class pathology detection</li>
          <li><span class="feat-icon feat-on-pro">✓</span> Grad-CAM attention heatmap</li>
          <li><span class="feat-icon feat-on-pro">✓</span> AI clinical summary (TinyLlama)</li>
          <li><span class="feat-icon feat-on-pro">✓</span> CSV export of all predictions</li>
          <li><span class="feat-icon feat-on-pro">✓</span> Lifestyle risk scoring</li>
          <li><span class="feat-icon feat-on-pro">✓</span> 50 scans per day</li>
          <li><span class="feat-icon feat-on-pro">✓</span> Scan history &amp; counter</li>
          <li><span class="feat-icon feat-off">✗</span> Priority GPU inference</li>
        </ul>
        <div class="plan-btn plan-btn-pro">Upgrade to Pro</div>
        <div class="plan-current-tag">&nbsp;</div>
      </div>

      <!-- PLUS -->
      <div class="plan-card plan-plus">
        <span class="plan-badge badge-power">Full Power</span>
        <span class="plan-icon">🧬</span>
        <div class="plan-name plan-name-plus">Plus</div>
        <div class="plan-price plan-price-plus">₹999</div>
        <span class="plan-period">Per month · Billed annually</span>
        <div class="plan-divider"></div>
        <ul class="plan-features">
          <li><span class="feat-icon feat-on-plus">✓</span> Everything in Pro</li>
          <li><span class="feat-icon feat-on-plus">✓</span> Priority GPU inference</li>
          <li><span class="feat-icon feat-on-plus">✓</span> Unlimited scans per day</li>
          <li><span class="feat-icon feat-on-plus">✓</span> Batch upload (up to 20 X-rays)</li>
          <li><span class="feat-icon feat-on-plus">✓</span> GPT-4V multimodal explanation</li>
          <li><span class="feat-icon feat-on-plus">✓</span> Automated PDF diagnostic report</li>
          <li><span class="feat-icon feat-on-plus">✓</span> DICOM file support</li>
          <li><span class="feat-icon feat-on-plus">✓</span> API access (REST)</li>
          <li><span class="feat-icon feat-on-plus">✓</span> Dedicated support &amp; SLA</li>
        </ul>
        <div class="plan-btn plan-btn-plus">Upgrade to Plus</div>
        <div class="plan-current-tag">&nbsp;</div>
      </div>

    </div>
    """
    st.markdown(PLANS_HTML, unsafe_allow_html=True)

    st.markdown('<div class="fancy-divider"></div>', unsafe_allow_html=True)

    # ════════════════════════════════════════════════════════════════
    #  TEAM
    # ════════════════════════════════════════════════════════════════
    section("02  Team", "step-2", "Project Members")

    TEAM = [
        {
            "name": "Arjun S",
            "role": "Project Lead · ML Engineer",
            "avatar": "A",
            "avatar_grad": "linear-gradient(135deg,#0ef0d4,#0dbdff)",
            "desc": "Designed the binary triage pipeline, EfficientNet-B0 fine-tuning, Grad-CAM visualisation, and overall system architecture.",
            "tags": [("Deep Learning","tag-teal"),("PyTorch","tag-teal"),("Grad-CAM","tag-violet")],
        },
        {
            "name": "Team Member 2",
            "role": "Frontend · UI/UX Engineer",
            "avatar": "T",
            "avatar_grad": "linear-gradient(135deg,#a78bfa,#7c3aed)",
            "desc": "Developed the Streamlit interface, design system, glassmorphism theme, and responsive layout.",
            "tags": [("Streamlit","tag-violet"),("CSS","tag-violet"),("UX Design","tag-rose")],
        },
        {
            "name": "Team Member 3",
            "role": "Data Engineer · Researcher",
            "avatar": "D",
            "avatar_grad": "linear-gradient(135deg,#fbbf24,#f97316)",
            "desc": "Curated and preprocessed the NIH ChestX-ray14 dataset, managed augmentation pipelines, and benchmark evaluations.",
            "tags": [("NIH Dataset","tag-amber"),("Preprocessing","tag-amber"),("Research","tag-sage")],
        },
        {
            "name": "Team Member 4",
            "role": "Backend · Keras Classifier",
            "avatar": "B",
            "avatar_grad": "linear-gradient(135deg,#34d399,#059669)",
            "desc": "Built and trained the 14-class Keras multi-label classifier, integrated TensorFlow inference, and CSV export pipeline.",
            "tags": [("TensorFlow","tag-sage"),("Keras","tag-sage"),("Multi-label","tag-teal")],
        },
    ]

    cols = st.columns(2, gap="medium")
    for idx, m in enumerate(TEAM):
        tags_html = "".join(f'<span class="credit-tag {tc}">{tn}</span>' for tn, tc in m["tags"])
        with cols[idx % 2]:
            st.markdown(f"""
            <div class="credit-card anim-delay-{idx+1}">
                <div class="credit-card-top">
                    <div class="credit-avatar" style="background:{m['avatar_grad']}">{m['avatar']}</div>
                    <div>
                        <div class="credit-name">{m['name']}</div>
                        <div class="credit-role">{m['role']}</div>
                    </div>
                </div>
                <div class="credit-desc">{m['desc']}</div>
                <div style="margin-top:12px">{tags_html}</div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown('<div class="fancy-divider"></div>', unsafe_allow_html=True)

    # ── Tech Stack ───────────────────────────────────────────────────
    section("03  Stack", "step-3", "Technology Used")

    TECH = [
        ("Py","Python 3.10"),("Pt","PyTorch"),("Tf","TensorFlow / Keras"),
        ("EN","EfficientNet-B0"),("St","Streamlit"),("Ll","Ollama · TinyLlama"),
        ("CV","OpenCV"),("Np","NumPy / Pandas"),("DS","NIH ChestX-ray14"),
    ]
    pills = "".join(
        f'<span class="tech-pill"><span style="font-family:\'JetBrains Mono\',monospace;'
        f'font-size:0.58rem;color:rgba(255,255,255,0.35);margin-right:2px">{i}</span>{n}</span>'
        for i, n in TECH
    )
    st.markdown(f'<div class="glass" style="padding:22px 26px">{pills}</div>', unsafe_allow_html=True)

    st.markdown('<div class="fancy-divider"></div>', unsafe_allow_html=True)

    # ── Acknowledgements ─────────────────────────────────────────────
    section("04  Thanks", "step-done", "Acknowledgements")
    st.markdown("""
    <div class="glass" style="padding:24px 28px">
        <div style="font-size:0.875rem;line-height:1.85;color:rgba(255,255,255,0.6)">
            <span style="color:rgba(255,255,255,0.85);font-weight:600">NIH Clinical Center</span> — for releasing the ChestX-ray14 dataset under public domain.<br>
            <span style="color:rgba(255,255,255,0.85);font-weight:600">Anthropic</span> — for foundational LLM research that inspired our clinical explanation module.<br>
            <span style="color:rgba(255,255,255,0.85);font-weight:600">Our Guide / Mentor</span> — for invaluable guidance throughout the project lifecycle.<br>
            <span style="color:rgba(255,255,255,0.85);font-weight:600">Streamlit &amp; PyTorch teams</span> — for open-source tooling that made rapid prototyping possible.
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="login-footer" style="margin-top:32px;padding-bottom:20px">
    PulmoScan AI · Final Year B.E. Project · 2024–25 · For Research Use Only
    </div>
    """, unsafe_allow_html=True)

    # ── Back button (bottom) ─────────────────────────────────────────
    st.markdown('<div class="fancy-divider" style="margin:36px 0 24px"></div>', unsafe_allow_html=True)
    bcol2, _ = st.columns([1, 5])
    with bcol2:
        st.markdown('<div class="back-btn-wrap">', unsafe_allow_html=True)
        if st.button("\u2190  Back to Home", key="credits_back_bottom"):
            st.session_state.page = "app"
            st.rerun()
        st.markdown('</div>', unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════
#  ██  MAIN APP PAGE
# ══════════════════════════════════════════════════════════════════════
def render_app():
    # ── Config ──────────────────────────────────────────────────────
    BINARY_MODEL_PATH_STATE = "best_model.pth"
    MULTI_MODEL_PATH        = "basemodel.h5"
    LABELS_PATH             = "labels.json"
    IMG_SIZE                = 224

    DEFAULT_LABELS = [
        "Atelectasis","Cardiomegaly","Consolidation","Edema","Effusion",
        "Emphysema","Fibrosis","Hernia","Infiltration","Mass",
        "Nodule","Pleural_Thickening","Pneumonia","Pneumothorax",
    ]
    DISEASE_HINTS = {
        "Atelectasis":"partial collapse","Cardiomegaly":"enlarged heart",
        "Consolidation":"fluid-filled","Edema":"fluid buildup",
        "Effusion":"pleural fluid","Emphysema":"air-sac damage",
        "Fibrosis":"lung scarring","Hernia":"tissue protrusion",
        "Infiltration":"airspace opaque","Mass":"abnormal growth",
        "Nodule":"small growth","Pleural_Thickening":"pleural scar",
        "Pneumonia":"infection","Pneumothorax":"lung collapse",
    }

    def load_labels(path):
        if os.path.exists(path):
            try:
                with open(path) as f: return json.load(f)
            except: pass
        return DEFAULT_LABELS

    LABELS = load_labels(LABELS_PATH)

    # ── Sidebar ─────────────────────────────────────────────────────
    with st.sidebar:
        st.markdown('<div class="sb-logo">🫁 PulmoScan AI</div>', unsafe_allow_html=True)

        # User profile card
        info = st.session_state.user_info
        initials = "".join(w[0].upper() for w in info.get("full_name","U").split()[:2])
        st.markdown(f"""
        <div class="profile-card">
            <div class="profile-avatar">{initials}</div>
            <div>
                <div class="profile-name">{info.get('full_name','User')}</div>
                <div class="profile-role">{info.get('role','Member')} · {info.get('scans_run',0)} scans</div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown('<div class="sb-section">Navigation</div>', unsafe_allow_html=True)
        nav = st.radio("", ["🔬  Analyser", "🏆  Credits"], label_visibility="collapsed")
        if "Credits" in nav:
            st.session_state.page = "credits"
            st.rerun()

        st.markdown('<div class="sb-section">Patient · Lifestyle</div>', unsafe_allow_html=True)
        smoker     = st.selectbox("Smoking Status", ["Non-smoker","Current smoker","Former smoker"])
        cigarettes = 0
        if smoker != "Non-smoker":
            cigarettes = st.number_input("Cigarettes / day", 0, 100, 0)

        st.markdown('<div class="sb-section" style="margin-top:6px">Alcohol Intake</div>', unsafe_allow_html=True)
        drinker = st.selectbox("Drinking Status", ["Non-drinker","Social drinker","Regular drinker"])
        drinks  = 0
        if drinker != "Non-drinker":
            drinks = st.number_input("Drinks / month", 0, 200, 0)

        risk_score = min((cigarettes//5 if smoker!="Non-smoker" else 0)+
                         (drinks//20   if drinker!="Non-drinker" else 0), 6)
        risk_labels = ["Low","Low-Mod","Moderate","Mod-High","High","High","Critical"]
        risk_colors = ["#34d399","#34d399","#fbbf24","#fb923c","#ff6b6b","#ff6b6b","#ff4040"]
        rl, rc = risk_labels[risk_score], risk_colors[risk_score]
        st.markdown(f'<div class="risk-card"><div class="risk-label-text">Lifestyle Risk Index</div><div class="risk-value" style="color:{rc}">{rl}</div></div>', unsafe_allow_html=True)

        st.markdown("---")
        if st.button("⎋  Sign Out", key="signout"):
            for k in ["logged_in","username","user_info","page","nof","dis","preds"]:
                st.session_state.pop(k, None)
            st.session_state.page = "login"
            st.rerun()

        st.markdown('<div style="font-family:\'JetBrains Mono\',monospace;font-size:0.62rem;color:rgba(255,255,255,0.22);line-height:1.9;padding:2px 2px">⚠ FOR RESEARCH ONLY<br>Not a clinical diagnostic tool.<br>Always consult a radiologist.</div>', unsafe_allow_html=True)

    # ── Helpers ─────────────────────────────────────────────────────
    def section(step, cls, title):
        st.markdown(f'<div class="section-header"><span class="step-pill {cls}">{step}</span><span class="section-title">{title}</span><span class="section-line"></span></div>', unsafe_allow_html=True)

    def alert(kind, icon, body):
        st.markdown(f'<div class="alert {kind}"><span class="alert-icon">{icon}</span><span>{body}</span></div>', unsafe_allow_html=True)

    def prob_bars(labels, preds, hints):
        rows = "".join(
            f'<div class="prob-row anim-delay-{min(i%4+1,4)}"><div><span class="prob-name">{labels[i]}</span><span class="prob-hint">{hints.get(labels[i],"")}</span></div><div class="prob-track"><div class="prob-fill {"hi" if preds[i]>=0.55 else "md" if preds[i]>=0.3 else "lo"}" style="width:{preds[i]*100:.1f}%"></div></div><span class="prob-pct">{preds[i]*100:.0f}%</span></div>'
            for i in np.argsort(-preds)[:14]
        )
        st.markdown(f'<div class="glass" style="animation-delay:0.1s"><div class="prob-list">{rows}</div></div>', unsafe_allow_html=True)

    # ── Imports ─────────────────────────────────────────────────────
    import torch
    from torchvision import transforms, models
    import torch.nn as nn
    import tensorflow as tf

    val_tfms = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
    ])

    def preprocess_pil_for_keras(pil_img):
        img = pil_img.resize((IMG_SIZE,IMG_SIZE)).convert("RGB")
        return np.expand_dims(np.array(img).astype("float32")/255.0, 0)

    @st.cache_resource
    def load_keras_model(path):
        return tf.keras.models.load_model(path, compile=False)

    @st.cache_resource
    def load_binary_pytorch(path):
        m = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, 2)
        m.load_state_dict(torch.load(path, map_location="cpu"), strict=False)
        m.eval(); return m

    def run_binary(model, pil):
        with torch.no_grad(): lg = model(val_tfms(pil).unsqueeze(0)).numpy()[0]
        ex = np.exp(lg-np.max(lg)); pr = ex/ex.sum()
        return pr[0], pr[1]

    def run_keras(model, pil):
        return np.array(model.predict(preprocess_pil_for_keras(pil))).squeeze()

    def grad_cam(model, pil, class_idx=1):
        fmap=None; grad=None
        def fh(m,i,o): nonlocal fmap; fmap=o
        def bh(m,gi,go): nonlocal grad; grad=go[0]
        h1=model.features.register_forward_hook(fh)
        h2=model.features.register_full_backward_hook(bh)
        model(val_tfms(pil).unsqueeze(0))[0,class_idx].backward()
        w=grad.mean(dim=(2,3),keepdim=True)
        cam=(w*fmap).sum(1).squeeze().detach().numpy()
        cam=np.maximum(cam,0); cam=cv2.resize(cam,(IMG_SIZE,IMG_SIZE))
        cam=(cam-cam.min())/(cam.max()-cam.min()+1e-8)
        h1.remove(); h2.remove(); return cam

    def get_llm_advice(diseases):
        prompt = f"""Chest X-ray AI detected: {', '.join(diseases)}.
Patient: Smoker={smoker} ({cigarettes} cigs/day), Drinker={drinker} ({drinks}/month).
Explain each finding (1-2 sentences), relate to lifestyle, give 3 recommendations. Under 220 words, plain English."""
        os.environ["CUDA_VISIBLE_DEVICES"]=""; os.environ["OLLAMA_NO_CUDA"]="1"
        try:
            r=ollama.chat(model="tinyllama",messages=[{"role":"user","content":prompt}],options={"num_gpu":0})
            return r["message"]["content"]
        except Exception as e:
            err=str(e)
            hint=("GPU out of memory. Restart Ollama: <code>set OLLAMA_NO_CUDA=1 && ollama serve</code>"
                  if any(x in err for x in ["allocate","CUDA","runner"]) else f"Ollama error: {err}")
            return f"⚠️ AI explanation unavailable.<br><br>{hint}"

    # ── Hero ────────────────────────────────────────────────────────
    st.markdown(f"""
    <div class="hero-wrap">
        <div class="hero-glow"></div><div class="hero-glow2"></div>
        <div class="hero-eyebrow">Chest X-ray · Deep Learning Pipeline · v3.0</div>
        <div class="t-display">PulmoScan AI</div>
        <div class="hero-sub">
            Binary triage + 14-class pathology detection. Welcome back,
            <strong style="color:#0ef0d4">{info.get('full_name','').split()[0]}</strong>.
        </div>
        <span class="hero-badge">⚠ Research Use Only — Not for Clinical Decision Making</span>
    </div>
    """, unsafe_allow_html=True)

    # ── Section 1 — Input ───────────────────────────────────────────
    section("01  Input", "step-1", "Upload Chest X-ray")
    col_up, col_act = st.columns([1.1,1], gap="large")

    with col_up:
        uploaded = st.file_uploader("Drop your X-ray (PNG / JPG)", type=["png","jpg","jpeg"], label_visibility="collapsed")
        if uploaded:
            pil = Image.open(uploaded).convert("RGB")
            st.image(pil, width=680)
            alert("info","🔍","Image loaded. Run the analysis pipeline to detect pathologies.")

    with col_act:
        st.markdown('<div class="t-label" style="margin-bottom:14px">Actions</div>', unsafe_allow_html=True)
        c1,c2,c3,c4 = st.columns(4)
        with c1: run_btn      = st.button("▶ Analyse")
        with c2: show_gradcam = st.button("🌡 Grad-CAM")
        with c3: download_csv = st.button("↓ Export")
        with c4: clear_btn    = st.button("✕ Clear")

        st.markdown('<div class="fancy-divider"></div>', unsafe_allow_html=True)
        st.markdown("""
        <div class="glass-sm" style="animation:fadeSlideUp .5s ease both">
            <div class="t-label" style="margin-bottom:10px">Pipeline Overview</div>
            <div style="font-size:0.8rem;color:rgba(255,255,255,0.5);line-height:1.75">
                <span style="color:#0ef0d4;font-weight:600">Stage 1</span> — EfficientNet-B0 binary triage<br>
                <span style="color:#a78bfa;font-weight:600">Stage 2</span> — Keras 14-class multi-label<br>
                <span style="color:#fbbf24;font-weight:600">Stage 3</span> — TinyLlama clinical summary<br>
                <span style="color:#34d399;font-weight:600">Stage 4</span> — Grad-CAM attention map
            </div>
        </div>
        """, unsafe_allow_html=True)

        if clear_btn:
            for k in ["nof","dis","preds"]: st.session_state.pop(k,None)
            alert("success","✅","Session cleared.")

    st.markdown('<div class="fancy-divider"></div>', unsafe_allow_html=True)

    # ── Section 2 — Processing ──────────────────────────────────────
    section("02  Processing", "step-2", "Model Inference")

    if run_btn:
        if not uploaded:
            alert("warn","⚠️","Please upload an X-ray image before running the pipeline.")
        else:
            pil = Image.open(uploaded).convert("RGB")
            binary_model = load_binary_pytorch(BINARY_MODEL_PATH_STATE)
            with st.spinner("Stage 1 — Binary triage…"):
                nof, dis = run_binary(binary_model, pil)
            st.session_state.update({"nof":nof,"dis":dis})
            increment_scan(st.session_state.username)

            c_nof,c_dis = st.columns(2)
            with c_nof:
                st.markdown(f'<div class="stat-tile anim-delay-1" style="animation:fadeSlideUp .4s ease both"><div class="stat-tile-accent" style="background:var(--grad-sage)"></div><div class="stat-tile-label">No Finding Confidence</div><div class="stat-tile-value {"success" if nof>0.5 else ""}">{nof*100:.1f}%</div></div>', unsafe_allow_html=True)
            with c_dis:
                st.markdown(f'<div class="stat-tile anim-delay-2" style="animation:fadeSlideUp .4s ease both"><div class="stat-tile-accent" style="background:var(--grad-rose)"></div><div class="stat-tile-label">Disease Probability</div><div class="stat-tile-value {"danger" if dis>0.5 else ""}">{dis*100:.1f}%</div></div>', unsafe_allow_html=True)

            if dis <= 0.5:
                alert("success","✅","<strong>No significant pathology detected.</strong> Chest X-ray appears within normal limits.")
                st.session_state.pop("preds",None)
            else:
                alert("danger","⚠️","<strong>Abnormality detected.</strong> Proceeding to 14-class classification…")
                keras_model = load_keras_model(MULTI_MODEL_PATH)
                with st.spinner("Stage 2 — 14-class classification…"):
                    preds = run_keras(keras_model, pil)
                st.session_state["preds"] = preds

    st.markdown('<div class="fancy-divider"></div>', unsafe_allow_html=True)

    # ── Section 3 — Results ─────────────────────────────────────────
    section("03  Results", "step-3", "Pathology Scores & Explanation")

    if "preds" in st.session_state:
        preds = st.session_state["preds"]
        idxs  = np.argsort(-preds)
        top   = [LABELS[i] for i in idxs[:3] if preds[i]>0.2]

        if top:
            tags = "".join(f'<span class="disease-tag">{d}</span>' for d in top)
            st.markdown(f'<div class="glass anim-delay-1" style="animation:fadeSlideUp .4s ease both;padding:20px 24px"><div class="t-label" style="margin-bottom:8px">Top Detections</div><div class="disease-tags">{tags}</div></div>', unsafe_allow_html=True)

        prob_bars(LABELS, preds, DISEASE_HINTS)

        if top:
            st.markdown('<div class="section-header" style="margin-top:8px"><span class="step-pill step-done">AI Explanation</span><span class="section-title">Clinical Summary</span><span class="section-line"></span></div>', unsafe_allow_html=True)
            with st.expander("📋  View AI-generated clinical summary", expanded=True):
                with st.spinner("Stage 3 — Generating explanation with TinyLlama…"):
                    advice = get_llm_advice(top)
                st.markdown(f'<div class="ai-explanation">{advice.replace(chr(10),"<br>")}</div>', unsafe_allow_html=True)
            alert("warn","⚠️","AI output is informational only. This does not replace a radiologist's report.")

    elif not (show_gradcam or run_btn or download_csv) and "nof" not in st.session_state:
        st.markdown('<div class="empty-state"><div class="empty-icon">🫁</div><div class="empty-text">Upload an X-ray image<br>and click <strong style="color:rgba(14,240,212,0.7)">▶ Analyse</strong> to see results</div></div>', unsafe_allow_html=True)

    # ── Grad-CAM ────────────────────────────────────────────────────
    if show_gradcam:
        st.markdown('<div class="fancy-divider"></div>', unsafe_allow_html=True)
        section("04  Visual","step-done","Grad-CAM Attention Map")
        if not uploaded:
            alert("warn","⚠️","Upload an image first.")
        else:
            pil=Image.open(uploaded).convert("RGB")
            bm=load_binary_pytorch(BINARY_MODEL_PATH_STATE)
            with st.spinner("Computing gradient-weighted class activation map…"):
                cam=grad_cam(bm,pil)
            img_np=np.array(pil.resize((IMG_SIZE,IMG_SIZE)))
            hm=cv2.cvtColor(cv2.applyColorMap(np.uint8(255*cam),cv2.COLORMAP_JET),cv2.COLOR_BGR2RGB)
            overlay=(0.5*img_np+0.5*hm).astype(np.uint8)
            gc_col,_ = st.columns([1,0.6])
            with gc_col:
                st.image(overlay, width=620)
                st.markdown('<div class="gradcam-caption">🔴 Red/warm — highest contribution to disease prediction<br>🔵 Blue/cool — lower activation, less salient for classification<br>Generated from EfficientNet-B0 final convolutional layers via gradient weighting.</div>', unsafe_allow_html=True)

    # ── CSV Export ──────────────────────────────────────────────────
    if download_csv:
        if "nof" not in st.session_state:
            alert("warn","⚠️","Run the analysis pipeline first.")
        else:
            import pandas as pd
            rows=[{"Label":"No Finding","Probability":float(st.session_state["nof"])},
                  {"Label":"Disease","Probability":float(st.session_state["dis"])}]
            if "preds" in st.session_state:
                for i,p in enumerate(st.session_state["preds"]):
                    rows.append({"Label":LABELS[i],"Probability":float(p)})
            csv=pd.DataFrame(rows).to_csv(index=False).encode("utf-8")
            st.download_button("⬇  Download predictions.csv", csv, "predictions.csv", mime="text/csv")


# ══════════════════════════════════════════════════════════════════════
#  ROUTER
# ══════════════════════════════════════════════════════════════════════
if not st.session_state.logged_in:
    render_login()
elif st.session_state.page == "credits":
    render_credits()
else:
    render_app()
