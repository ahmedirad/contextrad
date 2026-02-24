"""
ContextRAD — Intelligent Clinical Insight
Agentic Radiology Reporting Workstation
4-step wizard: Clinical Context -> Radiological Context -> Contextual Analysis -> Results

Multi-step agentic pipeline powered by MedGemma 1.5 4B + MedASR + OCR.
Each image is analyzed independently (89.5% F1); longitudinal comparison
is handled by GradCAM attention difference maps — not the VLM.

Targets: Main Track + Agentic Workflow + Novel Task + Edge AI prizes.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

import io
import json
import time
import zipfile
import tempfile
import shutil
from pathlib import Path
from typing import Optional

import streamlit as st
import streamlit.components.v1 as _components
import PIL.Image

# ── Page config ───────────────────────────────────────────────────────────────
_LOGO_PATH = os.path.join(os.path.dirname(__file__), "media", "favicon.png")
st.set_page_config(
    page_title="ContextRAD",
    page_icon=_LOGO_PATH if os.path.exists(_LOGO_PATH) else "🩻",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Theme CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

/* ── Global ── */
.stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"],
section[data-testid="stSidebar"], [data-testid="stSidebarContent"] {
    background-color: #fafafa !important; color: #333 !important;
}
section[data-testid="stSidebar"] {
    background-color: #f4f6f8 !important;
    border-right: 1px solid #eaeaea !important;
}
[data-testid="stSidebarContent"] { background-color: #f4f6f8 !important; }

/* ── Typography ── */
html, body { font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif; }
.stApp, .stMarkdown, p, li, label { font-family: 'Inter', sans-serif !important; color: #374151; }
[data-testid="stMarkdownContainer"], [data-testid="stText"],
[data-testid="stWidgetLabel"], [data-testid="stCaptionContainer"],
.stTextInput label, .stTextArea label, .stRadio label, .stSelectbox label {
    font-family: 'Inter', sans-serif !important;
}
h1,h2,h3,h4,h5,h6,.stMarkdown h1,.stMarkdown h2,.stMarkdown h3 {
    font-family: 'Inter', sans-serif !important; color: #1f2937 !important; font-weight: 600 !important;
}
.stMarkdown h3 { font-size: 1.05rem !important; margin: 0.5rem 0 0.4rem 0 !important; }
.stMarkdown h4 { font-size: 0.95rem !important; margin: 0.4rem 0 0.3rem 0 !important; }
.stMarkdown h1 a,.stMarkdown h2 a,.stMarkdown h3 a,.stMarkdown h4 a,
.stMarkdown h5 a,.stMarkdown h6 a { display: none !important; }

/* ── MedASR audio input ── */

/* ── Hide Streamlit chrome ── */
[data-testid="stStatusWidget"] { display: none !important; }
[data-testid="stToolbar"] { display: none !important; }
footer { display: none !important; }
[data-testid="stSidebarCollapseButton"] { display: none !important; }

/* ── Header ── */
.app-header {
    display: flex; align-items: center; gap: 0.8rem;
    padding: 0; margin-bottom: 0;
}
.app-header .title { font-size: 1.6rem; font-weight: 700; color: #0e7490; letter-spacing: -0.02em; }
.badge {
    font-size: 0.72rem; font-weight: 500; background: #ecfeff; color: #0891b2;
    padding: 0.2rem 0.6rem; border-radius: 99px; border: 1px solid #cffafe;
}
/* Remove Streamlit's default top padding on the main content area */
[data-testid="stMainBlockContainer"] { padding-top: 2.5rem !important; }
[data-testid="stMain"] > div:first-child { padding-top: 0 !important; }
.block-container { padding-top: 2.5rem !important; }
[data-testid="stAppViewContainer"] { overflow: visible !important; }
[data-testid="stMarkdownContainer"] { overflow: visible !important; }
[data-testid="stVerticalBlock"] > div { overflow: visible !important; }

/* ── Step nav: pill shape for all nav buttons ── */
[data-testid="stHorizontalBlock"]:first-of-type button {
    border-radius: 99px !important; font-size: 0.85rem !important;
    font-weight: 500 !important; padding: 0.45rem 0.5rem !important;
    min-height: 2rem !important; transition: all 0.15s ease !important;
}
[data-testid="stHorizontalBlock"]:first-of-type button[data-testid="stBaseButton-primary"] {
    opacity: 1 !important;
}
[data-testid="stHorizontalBlock"]:first-of-type button[data-testid="stBaseButton-secondary"]:not(:disabled) {
    background: #f0fdf4 !important; color: #15803d !important;
    border: 1px solid #bbf7d0 !important;
}
[data-testid="stHorizontalBlock"]:first-of-type button[data-testid="stBaseButton-secondary"]:not(:disabled) p {
    color: #15803d !important;
}
[data-testid="stHorizontalBlock"]:first-of-type button[data-testid="stBaseButton-secondary"]:not(:disabled):hover {
    background: #dcfce7 !important; border-color: #86efac !important;
}
[data-testid="stHorizontalBlock"]:first-of-type button[data-testid="stBaseButton-secondary"]:disabled {
    opacity: 0.45 !important;
}

/* ── Dividers ── */
.soft-divider { height: 1px; border: none; margin: 1.2rem 0; background: #e5e7eb; }

/* ── Cards ── */
.metric-card {
    background: #fff; border-radius: 14px; padding: 1.1rem; border: 1px solid #f3f4f6;
    border-left: 4px solid #0e7490; margin-bottom: 0.8rem;
    box-shadow: 0 2px 4px rgba(0,0,0,0.02);
}
.metric-card.warning { border-left-color: #f59e0b; background: #fffbeb; }
.metric-card.danger  { border-left-color: #ef4444; background: #fef2f2; }
.metric-card.success { border-left-color: #10b981; background: #ecfdf5; }

.finding-card {
    border: 1px solid #f3f4f6; border-radius: 10px; padding: 0.8rem 1rem;
    margin-bottom: 0.5rem; background: #fff; box-shadow: 0 1px 2px rgba(0,0,0,0.02);
}

/* ── Step header ── */
.step-header {
    font-size: 1.2rem; font-weight: 600; color: #1f2937; margin-bottom: 1rem;
    display: flex; align-items: center; gap: 0.5rem;
}
.step-number {
    display: inline-flex; align-items: center; justify-content: center;
    width: 28px; height: 28px; border-radius: 50%;
    background: #e0f2fe; color: #0284c7; font-size: 0.9rem; font-weight: 700;
}

/* ── Inputs ── */
.stTextInput > div > div > input, .stTextArea > div > div > textarea {
    border-radius: 10px !important; border: 1px solid #e5e7eb !important;
    background: #fff !important; padding: 0.6rem 0.8rem !important; color: #1f2937 !important;
}
.stTextInput > div > div > input:focus, .stTextArea > div > div > textarea:focus {
    border-color: #0e7490 !important; box-shadow: 0 0 0 3px rgba(14,116,144,0.1) !important;
}

/* ── Buttons ── */
.stButton > button[kind="primary"] {
    background-color: #0e7490 !important; color: #ffffff !important;
    border-radius: 12px !important; border-color: #0e7490 !important;
    padding: 0.6rem 1.8rem !important; font-weight: 600 !important;
    box-shadow: 0 4px 6px rgba(14,116,144,0.2) !important;
}
.stButton > button[kind="primary"] p,
.stButton > button[kind="primary"] span {
    color: #ffffff !important;
}
.stButton > button[kind="primary"]:hover {
    background-color: #155e75 !important; color: #ffffff !important;
    transform: translateY(-1px);
    box-shadow: 0 6px 8px rgba(14,116,144,0.25) !important;
}
.stButton > button[kind="secondary"], .stButton > button:not([kind]) {
    color: #4b5563 !important; border: 1px solid #e5e7eb !important;
    border-radius: 12px !important; background: #fff !important;
}

/* ── Sidebar ── */
.sidebar-title { font-size: 1.1rem; font-weight: 600; color: #111827; margin-bottom: 0.5rem; }
.sidebar-section {
    font-size: 0.75rem; font-weight: 600; color: #9ca3af;
    text-transform: uppercase; letter-spacing: 0.08em; margin-top: 1rem; margin-bottom: 0.5rem;
}
.edge-badge { padding: 0.2rem 0.6rem; border-radius: 6px; font-size: 0.7rem; font-weight: 600; }
.edge-badge.gpu  { background: #dcfce7; color: #166534; }
.edge-badge.int8 { background: #ffedd5; color: #9a3412; }
.edge-badge.int4 { background: #fee2e2; color: #991b1b; }

.section-label {
    font-size: 0.82rem !important; font-weight: 600 !important; color: #6b7280 !important;
    text-transform: uppercase; letter-spacing: 0.06em; margin: 0 0 0.6rem 0 !important;
}

/* ── Pipeline trace ── */
.pipeline-step {
    background: #fff; border: 1px solid #f3f4f6; border-radius: 10px;
    padding: 0.7rem 1rem; margin-bottom: 0.5rem; font-size: 0.9rem;
}
.pipeline-step.ok { border-left: 3px solid #10b981; }
.pipeline-step.error { border-left: 3px solid #ef4444; }
.pipeline-step.skipped { border-left: 3px solid #d1d5db; }
.pipeline-step .timing { color: #9ca3af; font-size: 0.78rem; margin-left: auto; }
.pipeline-step .reasoning { color: #6b7280; font-size: 0.82rem; }

/* ── Report / Log boxes ── */
.report-box {
    background: #fff; border: 1px solid #e5e7eb; border-radius: 12px;
    padding: 1.1rem 1.3rem; font-size: 0.9rem; line-height: 1.75;
    box-shadow: 0 1px 3px rgba(0,0,0,0.04); margin-bottom: 0.8rem;
    white-space: pre-wrap; color: #374151;
}
.log-box {
    background: #f9fafb; color: #374151; font-family: 'SF Mono', 'Fira Code', monospace;
    font-size: 0.78rem; padding: 0.9rem; border-radius: 8px;
    max-height: 220px; overflow-y: auto; border: 1px solid #e5e7eb;
}
.review-banner {
    background: #fef2f2; border: 1px solid #fca5a5; border-radius: 10px;
    padding: 0.9rem 1.1rem; color: #b91c1c; font-weight: 500; margin-bottom: 1rem;
}

/* ── Agent status animation ── */
.agent-status {
    display: flex; align-items: center; gap: 0.6rem; padding: 0.6rem 1rem;
    border-radius: 10px; background: #f0f9ff; border: 1px solid #bae6fd;
    margin-bottom: 0.5rem; font-size: 0.9rem; color: #0369a1;
}
.agent-status .dot {
    width: 8px; height: 8px; border-radius: 50%; background: #0ea5e9;
    animation: pulse-dot 1.2s ease-in-out infinite;
}
@keyframes pulse-dot {
    0%, 100% { opacity: 1; transform: scale(1); }
    50% { opacity: 0.4; transform: scale(0.7); }
}
</style>
""", unsafe_allow_html=True)


# ── Floating sidebar toggle (injected into parent DOM) ────────────────────────
_components.html("""
<style>
#stl-toggle {
    position: fixed; top: 14px; left: 14px; z-index: 999999;
    width: 36px; height: 36px; background: #fff; border: 1px solid #e5e7eb;
    border-radius: 8px; box-shadow: 0 1px 3px rgba(0,0,0,0.12); cursor: pointer;
    font-size: 18px; color: #6b7280; display: flex; align-items: center;
    justify-content: center; user-select: none; transition: all 0.15s ease;
}
#stl-toggle:hover { background: #f3f4f6; border-color: #0e7490; color: #0e7490; }
</style>
<script>
(function() {
    var pdoc = window.parent.document;
    function createBtn() {
        if (pdoc.getElementById('stl-toggle')) return;
        var btn = pdoc.createElement('button');
        btn.id = 'stl-toggle'; btn.title = 'Toggle sidebar'; btn.textContent = '\\u2630';
        btn.onclick = function() {
            var n = pdoc.querySelector('[data-testid="stSidebarCollapseButton"] button');
            if (!n) n = pdoc.querySelector('[data-testid="stSidebarCollapseButton"]');
            if (n) { n.click(); setTimeout(sync, 200); return; }
            var sb = pdoc.querySelector('[data-testid="stSidebar"]');
            if (sb) { var b = sb.querySelector('button'); if(b){ b.click(); setTimeout(sync,200); } }
        };
        if (!pdoc.getElementById('stl-toggle-style')) {
            var s = pdoc.createElement('style'); s.id = 'stl-toggle-style';
            s.textContent = document.querySelector('style').textContent;
            pdoc.head.appendChild(s);
        }
        pdoc.body.appendChild(btn);
    }
    function sync() {
        var btn = pdoc.getElementById('stl-toggle'); if (!btn) return;
        var sb = pdoc.querySelector('[data-testid="stSidebar"]');
        btn.textContent = (sb && sb.getAttribute('aria-expanded') !== 'false') ? '\\u2715' : '\\u2630';
    }
    function init() {
        createBtn(); sync();
        var sb = pdoc.querySelector('[data-testid="stSidebar"]');
        if (sb) new MutationObserver(sync).observe(sb, { attributes: true, attributeFilter: ['aria-expanded','class','style'] });
    }
    if (pdoc.readyState === 'complete' || pdoc.readyState === 'interactive') init();
    else pdoc.addEventListener('DOMContentLoaded', init);
    setTimeout(init, 800); setTimeout(init, 2000);
})();
</script>
""", height=0)


# ── Session state ─────────────────────────────────────────────────────────────
def init_session():
    defaults = {
        "wizard_step": 1,
        # Step 1: Clinical
        "clinical_history": "",
        "clinical_docs": [],
        # Step 2: Pathology (optional)
        "pathology_pil": None,
        "pathology_label": "",
        # Step 3: Radiological
        "study1_pil": None, "study1_encoded": None,
        "study1_label": "", "study1_date": "",
        "study1_tmpdir": None,
        "study2_pil": None, "study2_encoded": None,
        "study2_label": "", "study2_date": "",
        "study2_tmpdir": None,
        "max_slices": 30,
        "rad_comments": "",
        # Step 4: Pipeline
        "pipeline_running": False,
        "pipeline_done": False,
        "pipeline_messages": [],
        "patient_state": None,
        "agent_tool_calls": [],
        # Step 5: Results
        # Step 6: Final Analysis
        "final_analysis_done": False,
        "final_analysis_fields": {},
        "hist_slice_idx": 0,
        "curr_slice_idx": 0,
        # Settings
        "edge_mode": "Full (bfloat16)",
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

init_session()


# ── Helpers ───────────────────────────────────────────────────────────────────

def _medasr_transcribe(audio_bytes: bytes) -> str:
    from src.transcription import MedASRTranscriber
    t = MedASRTranscriber()
    return t.transcribe_bytes(audio_bytes)


def _save_uploaded(uf):
    tmpdir = tempfile.mkdtemp()
    dest = os.path.join(tmpdir, uf.name)
    with open(dest, "wb") as f:
        f.write(uf.getbuffer())
    return dest, tmpdir


def _extract_zip(path):
    tmpdir = tempfile.mkdtemp()
    with zipfile.ZipFile(path, "r") as z:
        z.extractall(tmpdir)
    return tmpdir


def _load_study(uf, max_slices):
    from src.imaging import prepare_volume
    suffix = Path(uf.name).suffix.lower()
    fpath, tmpdir = _save_uploaded(uf)
    src = fpath
    if suffix == ".zip":
        edir = _extract_zip(fpath)
        shutil.rmtree(tmpdir)
        tmpdir = edir
        src = edir
    encoded, pils = prepare_volume(src, max_slices=max_slices)
    return encoded, pils, uf.name, tmpdir


def _cleanup(tmpdir):
    if tmpdir and os.path.exists(tmpdir):
        shutil.rmtree(tmpdir, ignore_errors=True)


def _step_pills(current):
    labels = [
        "1 · Clinical",
        "2 · Pathology",
        "3 · Radiology",
        "4 · Analysis",
        "5 · Results",
        "6 · Final Report",
    ]
    max_reachable = _max_reachable_step()
    cols = st.columns(len(labels), gap="small")
    for i, (col, lab) in enumerate(zip(cols, labels), 1):
        with col:
            disabled = i > max_reachable or i == current
            clicked = st.button(
                lab, key=f"nav_step_{i}",
                use_container_width=True,
                disabled=disabled,
                type="primary" if i == current else "secondary",
            )
            if clicked and not disabled:
                st.session_state.wizard_step = i
                st.rerun()


def _max_reachable_step():
    """Determine the furthest step the user can navigate to based on current state."""
    if st.session_state.get("final_analysis_done"):
        return 6
    if st.session_state.get("pipeline_done") and st.session_state.get("patient_state"):
        return 6
    has_s1 = st.session_state.get("study1_pil") is not None
    has_patho = st.session_state.get("pathology_pil") is not None
    if has_s1 or has_patho:
        return 4
    return 3


def _audio_widget(key, text="Dictate with MedASR"):
    from audio_recorder_streamlit import audio_recorder
    import hashlib
    audio_bytes = audio_recorder(
        text=text, recording_color="#ef4444",
        neutral_color="#0e7490", icon_size="lg", key=key,
    )
    if not audio_bytes:
        return None
    hk = f"_audio_hash_{key}"
    h = hashlib.md5(audio_bytes).hexdigest()
    if st.session_state.get(hk) == h:
        return None
    st.session_state[hk] = h
    return audio_bytes


def _get_quantize():
    m = st.session_state.get("edge_mode", "Full (bfloat16)")
    if "INT8" in m: return "int8"
    if "INT4" in m: return "int4"
    return None


# ── Sidebar ───────────────────────────────────────────────────────────────────
import base64 as _b64
_sidebar_logo = os.path.join(os.path.dirname(__file__), "media", "contextradlogo-transparent.png")
if os.path.exists(_sidebar_logo):
    with open(_sidebar_logo, "rb") as _sf:
        _sidebar_logo_b64 = _b64.b64encode(_sf.read()).decode()
else:
    _sidebar_logo_b64 = None

with st.sidebar:
    if _sidebar_logo_b64:
        st.markdown(
            f'<div style="padding: 1rem 0 0.5rem 0; text-align:left;">'
            f'<img src="data:image/png;base64,{_sidebar_logo_b64}" style="width:100%; max-width:220px; display:block; image-rendering:auto;" />'
            f'</div>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown('<div class="sidebar-title">ContextRAD</div>', unsafe_allow_html=True)
    st.markdown('<div class="soft-divider"></div>', unsafe_allow_html=True)

    st.markdown('<div class="sidebar-section">Edge AI Mode</div>', unsafe_allow_html=True)
    st.session_state.edge_mode = st.radio(
        "Precision", ["Full (bfloat16)", "INT8 quantized", "INT4 quantized"],
        index=0, key="edge_radio", label_visibility="collapsed",
        help="Lower precision = less VRAM, suitable for edge deployment",
    )

    mode = st.session_state.edge_mode
    if "INT4" in mode:
        st.markdown('<span class="edge-badge int4">INT4 — Edge</span>', unsafe_allow_html=True)
        st.caption("~2.5 GB VRAM")
    elif "INT8" in mode:
        st.markdown('<span class="edge-badge int8">INT8 — Efficient</span>', unsafe_allow_html=True)
        st.caption("~5 GB VRAM")
    else:
        st.markdown('<span class="edge-badge gpu">BF16 — Full</span>', unsafe_allow_html=True)
        st.caption("~10 GB VRAM")

    st.markdown('<div class="soft-divider"></div>', unsafe_allow_html=True)
    st.markdown('<div class="sidebar-section">System</div>', unsafe_allow_html=True)

    @st.fragment(run_every=5)
    def _live_gpu_stats():
        try:
            import torch, subprocess
            if torch.cuda.is_available():
                gn = torch.cuda.get_device_name(0)
                vt = torch.cuda.get_device_properties(0).total_memory / 1e9
                try:
                    smi = subprocess.check_output(
                        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                        timeout=3,
                    )
                    vu = float(smi.decode().strip().split("\n")[0]) / 1024
                except Exception:
                    vu = torch.cuda.memory_reserved(0) / 1e9
                st.markdown(f"**GPU:** {gn}")
                pct = vu / vt if vt > 0 else 0
                st.progress(min(pct, 1.0), text=f"VRAM: {vu:.1f} / {vt:.1f} GB")
            else:
                st.info("No GPU — CPU mode")
        except Exception:
            st.info("GPU detection failed")

    _live_gpu_stats()

    st.markdown('<div class="soft-divider"></div>', unsafe_allow_html=True)
    st.markdown('<div class="sidebar-section">Agentic Pipeline</div>', unsafe_allow_html=True)
    st.markdown(
        "1. Init patient state\n"
        "2. Document OCR extraction\n"
        "3. Study 1 analysis (MedGemma)\n"
        "4. Study 1 localization (GradCAM)\n"
        "5. Study 2 analysis (MedGemma)\n"
        "6. Study 2 localization (GradCAM)\n"
        "7. Attention difference map\n"
        "8. Pathology analysis (MedGemma)\n"
        "9. Comparison synthesis\n"
        "10. Clinical data parsing (MedGemma)\n"
        "11. Report synthesis\n"
        "12. Quality gate\n\n"
        "*Tools run dynamically based on inputs*"
    )

    st.markdown('<div class="soft-divider"></div>', unsafe_allow_html=True)
    if st.button("Reset Everything", use_container_width=True, type="secondary"):
        _cleanup(st.session_state.get("study1_tmpdir"))
        _cleanup(st.session_state.get("study2_tmpdir"))
        for key in list(st.session_state.keys()):
            del st.session_state[key]
        st.rerun()

    st.markdown(
        '<div style="margin-top:1rem; font-size:0.8rem; color:#9ca3af;">'
        '<b>ContextRAD</b> — Intelligent Clinical Insight<br>'
        'Powered by MedGemma 1.5 4B + MedASR<br>'
        'Kaggle MedGemma Impact Challenge 2026'
        '</div>', unsafe_allow_html=True,
    )


# ── Header ────────────────────────────────────────────────────────────────────
st.markdown(
    '<div style="display:flex; align-items:center; justify-content:flex-end; margin-bottom:0.3rem; padding-top:0.5rem;">'
    '<span class="badge">MedGemma 1.5 4B</span>'
    '</div>',
    unsafe_allow_html=True,
)
_step_pills(st.session_state.wizard_step)

# Scroll to top on every step change
import time as _time
_scroll_js = f"""
<script>
(function() {{
    var nonce = '{_time.time()}';
    var main = window.parent.document.querySelector('section.main');
    if (main) main.scrollTo({{top: 0, behavior: 'instant'}});
}})();
</script>
"""
_components.html(_scroll_js, height=0)


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 1 — Clinical Context
# ═══════════════════════════════════════════════════════════════════════════════
if st.session_state.wizard_step == 1:
    st.markdown(
        '<div class="step-header"><span class="step-number">1</span> Clinical Context</div>',
        unsafe_allow_html=True,
    )

    st.markdown('<p class="section-label">Clinical Information</p>', unsafe_allow_html=True)
    st.markdown(
        '<p style="font-size:0.85rem; color:#6b7280; margin:-0.3rem 0 0.5rem 0;">'
        'Enter patient demographics and clinical history — the model will extract structured data automatically'
        '</p>',
        unsafe_allow_html=True,
    )

    st.session_state.clinical_history = st.text_area(
        "Clinical information",
        value=st.session_state.clinical_history, height=140,
        placeholder="e.g. 65 y/o male with history of colorectal cancer and hepatic metastases, on FOLFOX chemotherapy. Presenting for follow-up CT abdomen.",
        label_visibility="collapsed",
    )

    audio_val = st.audio_input("🎙  Dictate with MedASR", key="hist_audio_input")
    if audio_val is not None:
        import hashlib as _hl
        audio_bytes = audio_val.read()
        audio_hash = _hl.md5(audio_bytes).hexdigest()
        if st.session_state.get("_hist_audio_hash") != audio_hash:
            st.session_state["_hist_audio_hash"] = audio_hash
            with st.spinner("Processing with MedASR..."):
                try:
                    st.session_state.clinical_history = _medasr_transcribe(audio_bytes)
                except Exception as e:
                    st.error(f"MedASR error: {e}")
            if st.session_state.clinical_history:
                st.toast("Transcription complete!", icon="✅")
                st.rerun()

    st.markdown('<div class="soft-divider"></div>', unsafe_allow_html=True)

    # ── Clinical Document Upload ──
    st.markdown('<p class="section-label">Clinical Documents (optional)</p>', unsafe_allow_html=True)
    st.markdown(
        '<p style="font-size:0.85rem; color:#6b7280; margin:-0.3rem 0 0.5rem 0;">'
        'Upload referral letters, lab reports, prior radiology reports, or discharge summaries '
        '— text will be extracted automatically via OCR'
        '</p>',
        unsafe_allow_html=True,
    )
    doc_files = st.file_uploader(
        "Upload clinical documents",
        type=["pdf", "png", "jpg", "jpeg", "tif", "tiff", "bmp"],
        accept_multiple_files=True,
        key="doc_uploader",
        label_visibility="collapsed",
        help="PDF (text or scanned), PNG, JPEG, TIFF, BMP",
    )
    if doc_files:
        st.session_state.clinical_docs = [
            {"bytes": f.read(), "name": f.name} for f in doc_files
        ]
        st.success(f"{len(doc_files)} document(s) attached — text will be extracted during analysis.")
    else:
        st.session_state.clinical_docs = []

    st.markdown('<div class="soft-divider"></div>', unsafe_allow_html=True)
    _, col_next = st.columns([4, 1])
    with col_next:
        if st.button("Next \u2192", type="primary", use_container_width=True):
            st.session_state.wizard_step = 2
            st.rerun()


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 2 — Pathology Context (optional)
# ═══════════════════════════════════════════════════════════════════════════════
elif st.session_state.wizard_step == 2:
    st.markdown(
        '<div class="step-header"><span class="step-number">2</span> Pathology Context <span style="font-weight:400; font-size:0.85rem; color:#6b7280;">(optional)</span></div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        '<p style="font-size:0.85rem; color:#6b7280; margin:-0.3rem 0 0.5rem 0;">'
        'Upload a single histopathology slide image for pathological analysis. '
        'Skip this step if no pathology data is available.'
        '</p>',
        unsafe_allow_html=True,
    )

    patho_file = st.file_uploader(
        "Upload pathology slide",
        type=["png", "jpg", "jpeg", "tif", "tiff", "bmp"],
        key="patho_uploader", label_visibility="collapsed",
        help="Single microscopy / histopathology slide image (PNG, JPEG, TIFF, BMP)",
    )
    if patho_file is not None:
        try:
            patho_img = PIL.Image.open(patho_file)
            if patho_img.mode != "RGB":
                patho_img = patho_img.convert("RGB")
            st.session_state.pathology_pil = patho_img
            st.session_state.pathology_label = patho_file.name
            st.success(f"Loaded pathology slide: {patho_file.name}")
            st.image(patho_img, caption=f"Pathology — {patho_file.name}", use_container_width=True)
        except Exception as e:
            st.error(f"Failed to load pathology image: {e}")
    elif st.session_state.pathology_pil is not None:
        st.image(st.session_state.pathology_pil, caption=f"Pathology — {st.session_state.pathology_label}", use_container_width=True)
    else:
        st.info("No pathology slide uploaded — this step is optional.")

    st.markdown('<div class="soft-divider"></div>', unsafe_allow_html=True)
    col_back, _, col_next = st.columns([1, 3, 1])
    with col_back:
        if st.button("← Back", use_container_width=True):
            st.session_state.wizard_step = 1
            st.rerun()
    with col_next:
        if st.button("Next →", type="primary", use_container_width=True):
            st.session_state.wizard_step = 3
            st.rerun()
        st.caption("Skip if no pathology data.")


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 3 — Radiological Context
# ═══════════════════════════════════════════════════════════════════════════════
elif st.session_state.wizard_step == 3:
    st.markdown(
        '<div class="step-header"><span class="step-number">3</span> Radiological Context</div>',
        unsafe_allow_html=True,
    )

    # ── Study uploads ──
    col_s1, col_s2 = st.columns(2)

    with col_s1:
        st.markdown('<p class="section-label">Study 1 — Base</p>', unsafe_allow_html=True)
        st.session_state.study1_date = st.date_input("Study 1 Date", value=None, key="s1_date")
        s1_file = st.file_uploader(
            "Upload Study 1", type=["png", "jpg", "jpeg", "dcm", "zip", "nii", "nii.gz"],
            key="s1_uploader", label_visibility="collapsed",
            help="PNG/JPEG, single DICOM, ZIP of DICOM series, or NIfTI",
        )
        if s1_file is not None:
            with st.spinner("Loading Study 1..."):
                try:
                    _cleanup(st.session_state.study1_tmpdir)
                    enc, pils, label, tmpdir = _load_study(s1_file, st.session_state.max_slices)
                    st.session_state.study1_encoded = enc
                    st.session_state.study1_pil = pils
                    st.session_state.study1_label = label
                    st.session_state.study1_tmpdir = tmpdir
                    st.success(f"Loaded: {label} ({len(pils)} slice(s))")
                except Exception as e:
                    st.error(f"Failed: {e}")

        if st.session_state.study1_pil:
            pils = st.session_state.study1_pil
            idx = st.slider("Preview (Study 1)", 0, len(pils)-1, 0, key="s1_slider") if len(pils) > 1 else 0
            st.image(pils[idx], caption=f"Study 1 — slice {idx+1}/{len(pils)}", use_container_width=True)
        else:
            st.info("No Study 1 loaded yet.")

    with col_s2:
        st.markdown('<p class="section-label">Study 2 — Comparison (optional)</p>', unsafe_allow_html=True)
        st.session_state.study2_date = st.date_input("Study 2 Date", value=None, key="s2_date")
        s2_file = st.file_uploader(
            "Upload Study 2", type=["png", "jpg", "jpeg", "dcm", "zip", "nii", "nii.gz"],
            key="s2_uploader", label_visibility="collapsed",
            help="Upload a follow-up study for longitudinal comparison",
        )
        if s2_file is not None:
            with st.spinner("Loading Study 2..."):
                try:
                    _cleanup(st.session_state.study2_tmpdir)
                    enc, pils, label, tmpdir = _load_study(s2_file, st.session_state.max_slices)
                    st.session_state.study2_encoded = enc
                    st.session_state.study2_pil = pils
                    st.session_state.study2_label = label
                    st.session_state.study2_tmpdir = tmpdir
                    st.success(f"Loaded: {label} ({len(pils)} slice(s))")
                except Exception as e:
                    st.error(f"Failed: {e}")

        if st.session_state.study2_pil:
            pils = st.session_state.study2_pil
            idx = st.slider("Preview (Study 2)", 0, len(pils)-1, 0, key="s2_slider") if len(pils) > 1 else 0
            st.image(pils[idx], caption=f"Study 2 — slice {idx+1}/{len(pils)}", use_container_width=True)
        else:
            st.info("No comparison study uploaded (optional).")

    st.markdown('<div class="soft-divider"></div>', unsafe_allow_html=True)

    # ── Radiologist comments ──
    st.markdown('<p class="section-label">Radiologist Comments (optional)</p>', unsafe_allow_html=True)
    st.markdown(
        '<p style="font-size:0.85rem; color:#6b7280; margin:-0.3rem 0 0.5rem 0;">'
        'Write or dictate any additional observations, clinical correlation requests, or notes'
        '</p>',
        unsafe_allow_html=True,
    )

    st.session_state.rad_comments = st.text_area(
        "Radiologist comments",
        value=st.session_state.rad_comments, height=100,
        placeholder="e.g. Correlate with prior CT, consider MRI with contrast, patient uncooperative with motion artifact...",
        label_visibility="collapsed",
    )

    rad_audio_val = st.audio_input("🎙  Dictate with MedASR", key="rad_audio_input")
    if rad_audio_val is not None:
        import hashlib as _hl
        rad_audio_bytes = rad_audio_val.read()
        rad_audio_hash = _hl.md5(rad_audio_bytes).hexdigest()
        if st.session_state.get("_rad_audio_hash") != rad_audio_hash:
            st.session_state["_rad_audio_hash"] = rad_audio_hash
            with st.spinner("Processing with MedASR..."):
                try:
                    st.session_state.rad_comments = _medasr_transcribe(rad_audio_bytes)
                except Exception as e:
                    st.error(f"MedASR error: {e}")
            if st.session_state.rad_comments:
                st.toast("Transcription complete!", icon="✅")
                st.rerun()

    st.markdown('<div class="soft-divider"></div>', unsafe_allow_html=True)
    col_back, _, col_next = st.columns([1, 3, 1])
    with col_back:
        if st.button("← Back", use_container_width=True):
            st.session_state.wizard_step = 2
            st.rerun()
    with col_next:
        has_s1 = st.session_state.study1_encoded is not None
        has_patho = st.session_state.pathology_pil is not None
        can_proceed = has_s1 or has_patho
        if st.button("Next →", type="primary", use_container_width=True, disabled=not can_proceed):
            st.session_state.wizard_step = 4
            st.rerun()
        if not can_proceed:
            st.caption("Upload at least Study 1 or a pathology slide.")


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 4 — Contextual Analysis
# ═══════════════════════════════════════════════════════════════════════════════
elif st.session_state.wizard_step == 4:
    st.markdown(
        '<div class="step-header"><span class="step-number">4</span> Contextual Analysis</div>',
        unsafe_allow_html=True,
    )

    has_s1 = st.session_state.study1_pil is not None
    has_s2 = st.session_state.study2_pil is not None
    has_patho = st.session_state.pathology_pil is not None

    if not has_s1 and not has_patho:
        st.error("Upload at least Study 1 or a pathology slide. Go back to Step 2.")
    else:
        # Show summary of what will be analyzed
        s1_date_str = str(st.session_state.study1_date) if st.session_state.study1_date else "Not set"
        s2_date_str = str(st.session_state.study2_date) if st.session_state.study2_date else "Not set"

        clinical_preview = st.session_state.clinical_history[:100] + "..." if len(st.session_state.clinical_history) > 100 else st.session_state.clinical_history

        summary_lines = [f'<b>Clinical Info:</b> {clinical_preview or "None provided"}<br>']
        if has_s1:
            summary_lines.append(
                f'<b>Study 1:</b> {st.session_state.study1_label} '
                f'({len(st.session_state.study1_pil)} slices, {s1_date_str})<br>'
            )
        if has_s2:
            summary_lines.append(
                f'<b>Study 2:</b> {st.session_state.study2_label} '
                f'({len(st.session_state.study2_pil)} slices, {s2_date_str})<br>'
            )
        if has_patho:
            summary_lines.append(f'<b>Pathology:</b> {st.session_state.pathology_label}<br>')

        mode_parts = []
        if has_s1 and has_s2:
            mode_parts.append("Comparison")
        elif has_s1:
            mode_parts.append("Single study")
        if has_patho:
            mode_parts.append("Pathology")
        mode_str = " + ".join(mode_parts) if mode_parts else "N/A"

        st.markdown(
            f'<div class="metric-card">'
            + "".join(summary_lines)
            + f'<b>Mode:</b> {mode_str} '
            f'<span style="color:#6b7280;">(agent decides which tools to use dynamically)</span>'
            f'</div>',
            unsafe_allow_html=True,
        )

    col_back, _, col_run = st.columns([1, 2, 2])
    with col_back:
        if st.button("← Back", use_container_width=True):
            st.session_state.wizard_step = 3
            st.rerun()
    with col_run:
        run_disabled = st.session_state.pipeline_running or (not has_s1 and not has_patho)
        n_tools = 3  # init + parse_ehr + quality_gate
        if has_s1:
            n_tools += 2  # analyze_t0 + localize_t0
        if has_s2:
            n_tools += 4  # analyze_t1 + localize_t1 + comparison + synthesize
        if has_patho:
            n_tools += 1  # analyze_pathology
        if (st.session_state.get("clinical_docs") or []):
            n_tools += 1  # document OCR
        run_label = f"▶ Run Contextual Analysis — {n_tools} tools"
        _run_clicked = st.button(run_label, type="primary", use_container_width=True, disabled=run_disabled)

    # Pipeline execution — full width, outside columns
    if _run_clicked:
        st.session_state.pipeline_running = True
        st.session_state.pipeline_done = False
        st.session_state.patient_state = None
        st.session_state.agent_tool_calls = []
        st.session_state.pipeline_messages = []

        from src.agent import RadiologyDigitalTwinAgent

        quantize = _get_quantize()
        agent = RadiologyDigitalTwinAgent(quantize=quantize)

        ehr_parts = []
        if st.session_state.clinical_history:
            ehr_parts.append(st.session_state.clinical_history)
        ehr_text = "\n".join(ehr_parts) if ehr_parts else ""

        st.markdown('<div class="soft-divider"></div>', unsafe_allow_html=True)
        status_container = st.container()
        progress_bar = st.progress(0, text="Initializing...")

        def _show(msg, pct):
            st.session_state.pipeline_messages.append(msg)
            progress_bar.progress(pct, text=msg)
            with status_container:
                st.markdown(
                    f'<div class="agent-status"><span class="dot"></span>{msg}</div>',
                    unsafe_allow_html=True,
                )
            _scroll_nonce = str(_time.time())
            _components.html(
                '<script>/* ' + _scroll_nonce + ' */'
                'var main=window.parent.document.querySelector("section.main");'
                'if(main)main.scrollTo({top:main.scrollHeight,behavior:"smooth"});'
                '</script>',
                height=0,
            )

        try:
            _show("Agent is initializing patient session...", 5)
            agent.tool_init_patient("ANON", ehr_text)

            doc_files = st.session_state.get("clinical_docs", [])
            if doc_files:
                _show("Agent is extracting text from clinical documents (OCR)...", 7)
                agent.tool_extract_documents(doc_files)

            if has_s1:
                agent.patient.historical_encoded = st.session_state.study1_encoded
                agent.patient.historical_pil = st.session_state.study1_pil
            if has_s2:
                agent.patient.current_encoded = st.session_state.study2_encoded
                agent.patient.current_pil = st.session_state.study2_pil
            if has_patho:
                agent.patient.pathology_pil = st.session_state.pathology_pil

            mode_parts_log = []
            if has_s1 and has_s2:
                mode_parts_log.append("comparison")
            elif has_s1:
                mode_parts_log.append("single-study")
            if has_patho:
                mode_parts_log.append("pathology")
            mode = " + ".join(mode_parts_log)
            agent.patient.log(
                f"[Agent Decision] Mode: {mode} — "
                + (f"Study 1={len(st.session_state.study1_pil)} slices" if has_s1 else "No radiology")
                + (f", Study 2={len(st.session_state.study2_pil)} slices" if has_s2 else "")
                + (f", Pathology slide" if has_patho else "")
                + "."
            )
            _show(f"Agent selected {mode} pipeline...", 8)

            if st.session_state.rad_comments:
                _show("Agent is processing radiologist comments (MedASR)...", 10)
                agent.tool_transcribe_audio(
                    mock_text=st.session_state.rad_comments, target="comments",
                )

            if has_s1:
                _show("Agent is analyzing Study 1 with MedGemma...", 15)
                agent.tool_analyze_t0()

                _show("Agent is localizing findings in Study 1 (GradCAM + text)...", 25)
                agent.tool_localize_t0()

            if has_s2:
                _show("Agent is analyzing Study 2 with MedGemma...", 35)
                agent.tool_analyze_t1()

                _show("Agent is localizing findings in Study 2 (GradCAM + text)...", 45)
                agent.tool_localize_t1()

                _show("Agent is computing attention-based comparison (GradCAM diff)...", 55)
                agent.tool_compute_comparison()

            if has_patho:
                _show("Agent is analyzing pathology slide with MedGemma...", 60)
                agent.tool_analyze_pathology()

            _show("Agent is extracting structured clinical data (MedGemma NLP)...", 65)
            agent.tool_parse_ehr()

            if has_s2:
                _show("Agent is synthesizing comparison report...", 70)
                agent.tool_synthesize_report()
            else:
                fallback_summary = "Analysis complete."
                if agent.patient.t0_report and "IMPRESSION:" in agent.patient.t0_report:
                    fallback_summary = agent.patient.t0_report.split("IMPRESSION:")[-1].strip()[:200]
                elif agent.patient.pathology_report:
                    fallback_summary = agent.patient.pathology_report[:200]
                agent.patient.analysis_result = {
                    "summary": fallback_summary,
                    "findings": [],
                    "interval_changes": [],
                    "overall_confidence": 0.75,
                    "requires_human_review": True,
                    "review_reason": "AI-generated medical analysis requires human clinical oversight",
                }

            _show("Agent is running quality gate review...", 90)
            agent.tool_review_and_validate()

            st.session_state.patient_state = agent.patient
            st.session_state.agent_tool_calls = agent.get_tool_call_summary()
            progress_bar.progress(100, text="Analysis complete!")
            with status_container:
                st.success(f"Agentic pipeline complete — {len(agent.get_tool_call_summary())} tools executed.")

        except Exception as e:
            with status_container:
                st.error(f"Pipeline error: {e}")
            st.session_state.patient_state = agent.patient
            st.session_state.agent_tool_calls = agent.get_tool_call_summary()
            st.session_state.pipeline_running = False
            raise

        st.session_state.pipeline_running = False
        st.session_state.pipeline_done = True
        st.session_state.wizard_step = 5
        st.rerun()


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 5 — Results
# ═══════════════════════════════════════════════════════════════════════════════
elif st.session_state.wizard_step == 5:
    st.markdown(
        '<div class="step-header"><span class="step-number">5</span> Results</div>',
        unsafe_allow_html=True,
    )

    ps = st.session_state.patient_state
    has_s2 = st.session_state.study2_pil is not None

    if ps is None:
        st.warning("No results available. Run the analysis first.")
        if st.button("← Back"):
            st.session_state.wizard_step = 3
            st.rerun()
    else:
        result = ps.analysis_result

        # Human review banner
        conf = result.get("overall_confidence", 0)
        if result.get("requires_human_review"):
            st.markdown(
                f'<div class="review-banner">HUMAN CLINICAL REVIEW REQUIRED — '
                f'Confidence: {conf:.0%} — '
                f'{result.get("review_reason", "")}</div>',
                unsafe_allow_html=True,
            )

        # ══════════════════════════════════════════════════════════════════
        # TAB LAYOUT: Reports | Visual Analysis | Pipeline Trace
        # ══════════════════════════════════════════════════════════════════
        tab_reports, tab_visual, tab_trace = st.tabs([
            "Clinical Reports", "Visual Analysis", "Pipeline Trace"
        ])

        # ── TAB 1: Clinical Reports (5-section layout) ────────────────────
        with tab_reports:

            # ── Section 1: Patient Clinical Data ──
            st.markdown('<p class="section-label">1. Patient Clinical Data</p>', unsafe_allow_html=True)
            ehr = ps.ehr_structured or {}

            # Keys to skip — internal/junk fields that should never display
            _ehr_skip = {
                "raw_output", "summary", "soap_note", "soap", "report",
                "overall_confidence", "requires_human_review", "review_reason",
                "findings", "interval_changes", "t0_description", "t1_description",
                "comparison", "computational_comparison",
            }
            # Values that mean "nothing useful"
            _empty_vals = {"?", "unknown", "Unknown", "N/A", "n/a", "None", "[]", "{}",
                           "", "0", "none", "null"}

            def _is_junk(v):
                """Check if a value is raw JSON garbage, too long, or a dict/list dump."""
                s = str(v).strip()
                if s in _empty_vals:
                    return True
                if '```json' in s or '\\n' in s[:50]:
                    return True
                if isinstance(v, str) and len(v) > 500:
                    return True
                if s.startswith('[') and s.endswith(']') and len(s) < 30:
                    return True
                return False

            def _flatten_value(v):
                """Recursively convert Python dicts/lists to clean readable text."""
                if v is None:
                    return ""
                if isinstance(v, str):
                    return v.strip()
                if isinstance(v, (int, float, bool)):
                    return str(v)
                if isinstance(v, list):
                    parts = [_flatten_value(i) for i in v if _flatten_value(i)]
                    return ", ".join(parts) if parts else ""
                if isinstance(v, dict):
                    # Try to extract meaningful text from common patterns
                    # e.g. {'condition': 'breast lump'} → "breast lump"
                    # e.g. {'sex': 'female', 'age': 65} → "Sex: female, Age: 65"
                    parts = []
                    for k2, v2 in v.items():
                        flat = _flatten_value(v2)
                        if flat and flat not in _empty_vals:
                            parts.append(f"{k2.replace('_', ' ').title()}: {flat}")
                    return ", ".join(parts) if parts else ""
                return str(v)

            # Extract age/sex — handle nested dicts like {'sex': 'female', 'age': 65}
            # which MedGemma sometimes nests under a "patient" key
            patient_obj = ehr.get("patient", {})
            if isinstance(patient_obj, dict):
                age_val = patient_obj.get("age", ehr.get("age", ""))
                sex_val = patient_obj.get("sex", patient_obj.get("gender",
                          ehr.get("sex", ehr.get("gender", ""))))
            else:
                age_val = ehr.get("age", "")
                sex_val = ehr.get("sex", ehr.get("gender", ""))

            age_str = _flatten_value(age_val)
            sex_str = _flatten_value(sex_val)
            if age_str in _empty_vals:
                age_str = ""
            if sex_str in _empty_vals:
                sex_str = ""

            patient_lines = []
            if age_str:
                patient_lines.append(f"<b>Age:</b> {age_str}")
            if sex_str:
                patient_lines.append(f"<b>Sex:</b> {sex_str}")

            # Clinical history — prefer the raw input over extracted
            history_text = ""
            if ps.ehr_text:
                raw_ehr = ps.ehr_text.split("--- Extracted from uploaded documents ---")[0].strip()
                if raw_ehr:
                    history_text = raw_ehr
            if not history_text:
                h = ehr.get("clinical_history", ehr.get("history", ""))
                history_text = _flatten_value(h)
                if _is_junk(history_text):
                    history_text = ""

            if history_text:
                patient_lines.append(f"<b>Clinical History:</b> {history_text}")

            indication = _flatten_value(ehr.get("indication", ehr.get("reason", "")))
            if indication and not _is_junk(indication):
                patient_lines.append(f"<b>Indication:</b> {indication}")

            # Additional clean fields from EHR extraction
            _already_shown = {"age", "sex", "gender", "clinical_history", "history",
                              "indication", "reason", "patient"}
            for key in ehr:
                if key in _ehr_skip or key in _already_shown:
                    continue
                val = ehr[key]
                if _is_junk(val):
                    continue
                display_val = _flatten_value(val)
                if not display_val or display_val in _empty_vals or len(display_val) > 300:
                    continue
                label = key.replace("_", " ").title()
                patient_lines.append(f"<b>{label}:</b> {display_val}")

            if patient_lines:
                st.markdown(
                    '<div class="report-box">' + "<br>".join(patient_lines) + '</div>',
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    '<div class="report-box"><i>No clinical information provided</i></div>',
                    unsafe_allow_html=True,
                )

            st.markdown('<div class="soft-divider"></div>', unsafe_allow_html=True)

            # Dynamic section counter
            _sec = 1  # Section 1 (Patient Clinical Data) already rendered above

            # ── Study 1 Report ──
            if ps.t0_report:
                _sec += 1
                st.markdown(f'<p class="section-label">{_sec}. Study 1 Report</p>', unsafe_allow_html=True)
                s1_date = str(st.session_state.study1_date) if st.session_state.study1_date else ""
                s1_caption = st.session_state.study1_label + (f" ({s1_date})" if s1_date else "")
                if s1_caption:
                    st.caption(s1_caption)
                _edit_key = "edit_t0_report"
                if st.session_state.get(_edit_key):
                    new_val = st.text_area("Edit Study 1 Report", value=ps.t0_report, height=200, key="ta_t0")
                    c1, c2 = st.columns(2)
                    with c1:
                        if st.button("Save", key="save_t0", use_container_width=True):
                            ps.t0_report = new_val
                            st.session_state[_edit_key] = False
                            st.rerun()
                    with c2:
                        if st.button("Cancel", key="cancel_t0", use_container_width=True):
                            st.session_state[_edit_key] = False
                            st.rerun()
                else:
                    report_html = ps.t0_report.strip().replace("\n", "<br>")
                    st.markdown(f'<div class="report-box">{report_html}</div>', unsafe_allow_html=True)
                    if st.button("✏️ Edit", key="btn_edit_t0"):
                        st.session_state[_edit_key] = True
                        st.rerun()
                st.markdown('<div class="soft-divider"></div>', unsafe_allow_html=True)

            # ── Study 2 Report (if exists) ──
            if has_s2 and ps.t1_report:
                _sec += 1
                st.markdown(f'<p class="section-label">{_sec}. Study 2 Report</p>', unsafe_allow_html=True)
                s2_date = str(st.session_state.study2_date) if st.session_state.study2_date else ""
                s2_caption = st.session_state.study2_label + (f" ({s2_date})" if s2_date else "")
                if s2_caption:
                    st.caption(s2_caption)
                _edit_key = "edit_t1_report"
                if st.session_state.get(_edit_key):
                    new_val = st.text_area("Edit Study 2 Report", value=ps.t1_report, height=200, key="ta_t1")
                    c1, c2 = st.columns(2)
                    with c1:
                        if st.button("Save", key="save_t1", use_container_width=True):
                            ps.t1_report = new_val
                            st.session_state[_edit_key] = False
                            st.rerun()
                    with c2:
                        if st.button("Cancel", key="cancel_t1", use_container_width=True):
                            st.session_state[_edit_key] = False
                            st.rerun()
                else:
                    report_html = ps.t1_report.strip().replace("\n", "<br>")
                    st.markdown(f'<div class="report-box">{report_html}</div>', unsafe_allow_html=True)
                    if st.button("✏️ Edit", key="btn_edit_t1"):
                        st.session_state[_edit_key] = True
                        st.rerun()
                st.markdown('<div class="soft-divider"></div>', unsafe_allow_html=True)

            # ── Pathology Report (if exists) ──
            if ps.pathology_report:
                _sec += 1
                st.markdown(f'<p class="section-label">{_sec}. Pathology Report</p>', unsafe_allow_html=True)
                patho_label = st.session_state.get("pathology_label", "")
                if patho_label:
                    st.caption(f"Histopathology — {patho_label}")
                _edit_key = "edit_patho_report"
                if st.session_state.get(_edit_key):
                    new_val = st.text_area("Edit Pathology Report", value=ps.pathology_report, height=200, key="ta_patho")
                    c1, c2 = st.columns(2)
                    with c1:
                        if st.button("Save", key="save_patho", use_container_width=True):
                            ps.pathology_report = new_val
                            st.session_state[_edit_key] = False
                            st.rerun()
                    with c2:
                        if st.button("Cancel", key="cancel_patho", use_container_width=True):
                            st.session_state[_edit_key] = False
                            st.rerun()
                else:
                    formatted_patho = ps.pathology_report.strip().replace("\n", "<br>")
                    st.markdown(f'<div class="report-box">{formatted_patho}</div>', unsafe_allow_html=True)
                    if st.button("✏️ Edit", key="btn_edit_patho"):
                        st.session_state[_edit_key] = True
                        st.rerun()
                st.markdown('<div class="soft-divider"></div>', unsafe_allow_html=True)

            # ── Clinical Data Summary ──
            _sec += 1
            section_num = _sec
            st.markdown(
                f'<p class="section-label">{section_num}. Clinical Data Summary</p>',
                unsafe_allow_html=True,
            )
            st.caption("Structured data extracted by MedGemma NLP + document OCR")

            clinical_data_parts = []

            if ehr:
                display_ehr = {}
                for k, v in ehr.items():
                    if k in _ehr_skip or k in _already_shown:
                        continue
                    if _is_junk(v):
                        continue
                    display_val = _flatten_value(v)
                    if not display_val or display_val in _empty_vals or len(display_val) > 300:
                        continue
                    display_ehr[k] = display_val
                if display_ehr:
                    ehr_lines = []
                    for k, v in display_ehr.items():
                        label = k.replace("_", " ").title()
                        ehr_lines.append(f"<b>{label}:</b> {v}")
                    clinical_data_parts.append(
                        "<b>Structured Clinical Fields (MedGemma):</b><br>"
                        + "<br>".join(ehr_lines)
                    )

            if ps.document_text:
                doc_preview = ps.document_text[:1500]
                if len(ps.document_text) > 1500:
                    doc_preview += "..."
                clinical_data_parts.append(
                    f"<b>Extracted from Uploaded Documents (OCR):</b><br>{doc_preview}"
                )

            if clinical_data_parts:
                st.markdown(
                    '<div class="report-box">' + '<br><br>'.join(clinical_data_parts) + '</div>',
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    '<div class="report-box"><i>No clinical documents or structured data available</i></div>',
                    unsafe_allow_html=True,
                )
            st.markdown('<div class="soft-divider"></div>', unsafe_allow_html=True)

            # Prompt user to proceed to Final Report
            st.markdown('<div class="soft-divider"></div>', unsafe_allow_html=True)
            st.info("Proceed to **Step 6 — Final Report** to generate the integrated analysis.")

        # ── TAB 2: Visual Analysis ────────────────────────────────────────
        with tab_visual:
            has_gradcam = ps.t0_gradcam_overlay is not None or ps.t1_gradcam_overlay is not None
            has_attn_diff = ps.attention_diff_overlay is not None and has_s2
            has_patho_img = ps.pathology_pil is not None
            comp = ps.computational_comparison

            if has_gradcam or has_attn_diff:
                st.markdown('<p class="section-label">GradCAM Attention Maps</p>', unsafe_allow_html=True)
                st.caption("Warm colors = regions MedGemma's vision encoder focused on during analysis")

                if has_s2 and has_attn_diff:
                    col_v1, col_v2, col_v3 = st.columns(3)
                    with col_v1:
                        img = ps.t0_gradcam_overlay if ps.t0_gradcam_overlay is not None else (
                            ps.historical_pil[0].resize((384, 384), PIL.Image.LANCZOS) if ps.historical_pil else None)
                        if img:
                            st.image(img, caption=f"Study 1 — {st.session_state.study1_label}", use_container_width=True)
                    with col_v2:
                        img = ps.t1_gradcam_overlay if ps.t1_gradcam_overlay is not None else (
                            ps.current_pil[0].resize((384, 384), PIL.Image.LANCZOS) if ps.current_pil else None)
                        if img:
                            st.image(img, caption=f"Study 2 — {st.session_state.study2_label}", use_container_width=True)
                    with col_v3:
                        st.image(ps.attention_diff_overlay, caption="Attention Difference", use_container_width=True)
                    st.caption("Difference: Red = increased attention (new/worsening) · Blue = decreased attention (improving)")

                elif has_s2:
                    col_v1, col_v2 = st.columns(2)
                    with col_v1:
                        img = ps.t0_gradcam_overlay if ps.t0_gradcam_overlay is not None else (
                            ps.historical_pil[0].resize((384, 384), PIL.Image.LANCZOS) if ps.historical_pil else None)
                        if img:
                            st.image(img, caption=f"Study 1 — {st.session_state.study1_label}", use_container_width=True)
                    with col_v2:
                        img = ps.t1_gradcam_overlay if ps.t1_gradcam_overlay is not None else (
                            ps.current_pil[0].resize((384, 384), PIL.Image.LANCZOS) if ps.current_pil else None)
                        if img:
                            st.image(img, caption=f"Study 2 — {st.session_state.study2_label}", use_container_width=True)

                else:
                    _, col_center, _ = st.columns([1, 2, 1])
                    with col_center:
                        img = ps.t0_gradcam_overlay if ps.t0_gradcam_overlay is not None else (
                            ps.historical_pil[0].resize((384, 384), PIL.Image.LANCZOS) if ps.historical_pil else None)
                        if img:
                            st.image(img, caption=f"Study 1 — {st.session_state.study1_label}", use_container_width=True)

                st.markdown('<div class="soft-divider"></div>', unsafe_allow_html=True)

            # Pathology slide
            if has_patho_img:
                st.markdown('<p class="section-label">Pathology Slide</p>', unsafe_allow_html=True)
                st.caption("Uploaded histopathology slide analyzed by MedGemma")
                _, col_patho, _ = st.columns([1, 2, 1])
                with col_patho:
                    st.image(ps.pathology_pil, caption=f"Pathology — {st.session_state.get('pathology_label', '')}", use_container_width=True)
                st.markdown('<div class="soft-divider"></div>', unsafe_allow_html=True)

            # Attention comparison details
            if comp and has_s2:
                st.markdown('<p class="section-label">Attention Comparison Details</p>', unsafe_allow_html=True)

                overall_comp = comp.get("overall", "")
                score = comp.get("attention_change_score", 0)
                if "increased" in overall_comp.lower() or "progressing" in overall_comp.lower():
                    cc = "danger"
                elif "decreased" in overall_comp.lower() or "improvement" in overall_comp.lower():
                    cc = "success"
                else:
                    cc = ""
                st.markdown(
                    f'<div class="metric-card {cc}"><b>Assessment:</b> {overall_comp}</div>',
                    unsafe_allow_html=True,
                )

                if score > 0:
                    st.markdown(
                        f'<div class="finding-card">Attention change score: <b>{score:.4f}</b> '
                        f'({"minimal" if score < 0.02 else "moderate" if score < 0.08 else "significant"} shift)</div>',
                        unsafe_allow_html=True,
                    )

                for finding in comp.get("attention_findings", []):
                    icon = "🔴" if finding["change"] == "increased" else "🟢"
                    st.markdown(f'<div class="finding-card">{icon} {finding["description"]}</div>', unsafe_allow_html=True)

            if not has_gradcam and not has_attn_diff and not (comp and has_s2) and not has_patho_img:
                st.info("No visual analysis data available.")

        # ── TAB 3: Pipeline Trace ─────────────────────────────────────────
        with tab_trace:
            st.markdown('<p class="section-label">Agentic Pipeline Trace</p>', unsafe_allow_html=True)
            st.caption("Complete audit trail — every tool with reasoning, timing, inputs/outputs")

            tool_calls = st.session_state.get("agent_tool_calls", [])
            if tool_calls:
                total_ms = sum(tc["elapsed_ms"] for tc in tool_calls)
                st.markdown(f"**Total:** {total_ms/1000:.1f}s across {len(tool_calls)} tool calls")

                for i, tc in enumerate(tool_calls, 1):
                    icon = {"ok": "✅", "error": "❌", "skipped": "⏭️"}.get(tc["status"], "❓")
                    st.markdown(
                        f'<div class="pipeline-step {tc["status"]}">'
                        f'{icon} <b>#{i} {tc["tool"]}</b>'
                        f'<span class="timing">{tc["elapsed_ms"]}ms</span><br>'
                        f'<span class="reasoning">{tc["reasoning"]}</span>'
                        f'</div>',
                        unsafe_allow_html=True,
                    )
                    with st.expander(f"#{i} {tc['tool']} — details", expanded=False):
                        st.json({"inputs": tc["inputs"], "outputs": tc["outputs"]})

            # Raw JSON
            _hidden_keys = {"raw_output", "computational_comparison", "report", "soap_note"}
            with st.expander("Raw Analysis JSON"):
                display_result = {k: v for k, v in result.items()
                                  if k not in _hidden_keys}
                st.json(display_result)

            # Agent log
            with st.expander("Agent Processing Log"):
                log_html = "<br>".join(ps.processing_log)
                st.markdown(f'<div class="log-box">{log_html}</div>', unsafe_allow_html=True)

        # Navigation
        st.markdown('<div class="soft-divider"></div>', unsafe_allow_html=True)
        col_back, _, col_next = st.columns([1, 3, 1])
        with col_back:
            if st.button("← New Analysis", use_container_width=True):
                st.session_state.wizard_step = 1
                st.session_state.pipeline_done = False
                st.session_state.final_analysis_done = False
                st.session_state.final_analysis_fields = {}
                st.session_state.patient_state = None
                st.session_state.agent_tool_calls = []
                st.rerun()
        with col_next:
            if st.button("Final Report →", type="primary", use_container_width=True):
                st.session_state.wizard_step = 6
                st.rerun()


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 6 — Final Report (field-by-field MedGemma synthesis)
# ═══════════════════════════════════════════════════════════════════════════════
elif st.session_state.wizard_step == 6:
    st.markdown(
        '<div class="step-header"><span class="step-number">6</span> Final Report</div>',
        unsafe_allow_html=True,
    )

    ps = st.session_state.patient_state
    if ps is None:
        st.error("No analysis data. Go back to Step 4 to run the pipeline.")
    else:
        has_s2 = st.session_state.study2_pil is not None
        has_patho = ps.pathology_report != ""
        has_labs = ps.document_text != ""
        fields = st.session_state.final_analysis_fields

        if not fields:
            col_back_6, _, col_gen = st.columns([1, 2, 2])
            with col_back_6:
                if st.button("← Results", use_container_width=True):
                    st.session_state.wizard_step = 5
                    st.rerun()
            with col_gen:
                gen_clicked = st.button(
                    "▶ Generate Final Report", type="primary",
                    use_container_width=True,
                )

            if gen_clicked:
                from src.medgemma import MedGemmaEngine

                _get_quantize_fn = _get_quantize
                engine = MedGemmaEngine(quantize=_get_quantize_fn())

                field_defs = []

                # ── Clinical Indication (extract, don't generate) ──
                clin_data = ""
                if ps.ehr_text:
                    clin_data = ps.ehr_text.split("--- Extracted from uploaded documents ---")[0].strip()[:400]
                field_defs.append((
                    "CLINICAL INDICATION",
                    f"TEXT:\n{clin_data or 'No clinical data.'}\n\n"
                    "TASK: Extract from TEXT above and output exactly:\n"
                    "[age]-year-old [sex] presenting with [chief complaint]. "
                    "History: [relevant history]. Reason for imaging: [reason].\n\n"
                    "Fill each bracket with words copied from TEXT. If missing, write 'not specified'. "
                    "Output only the filled sentence. Nothing else.",
                    60,
                ))

                # ── Imaging Findings (quote, don't paraphrase) ──
                reports = ""
                if ps.t0_report:
                    reports += f"STUDY 1 REPORT:\n{ps.t0_report[:500]}\n\n"
                if ps.t1_report:
                    reports += f"STUDY 2 REPORT:\n{ps.t1_report[:500]}\n\n"
                if reports:
                    n_studies = "both studies" if ps.t1_report else "the study"
                    field_defs.append((
                        "IMAGING FINDINGS",
                        f"{reports}"
                        f"TASK: List the ABNORMAL findings from {n_studies} as a bullet list.\n"
                        "- Copy each abnormal finding word-for-word from the FINDINGS sections\n"
                        "- Start each bullet with '- '\n"
                        "- Skip normal findings (clear lungs, normal heart, unremarkable mediastinum)\n"
                        "- Maximum 4 bullets total combining both studies\n"
                        "- If two studies describe the same lesion, list the most recent description\n"
                        "Output only the bullet list.",
                        80,
                    ))

                # ── Interval Change (compare specific quotes) ──
                if has_s2 and ps.t0_report and ps.t1_report:
                    t0_imp = ps.t0_report.split('IMPRESSION:')[-1].strip()[:150] if 'IMPRESSION:' in ps.t0_report else ps.t0_report[:150]
                    t1_imp = ps.t1_report.split('IMPRESSION:')[-1].strip()[:150] if 'IMPRESSION:' in ps.t1_report else ps.t1_report[:150]
                    t0_findings = ps.t0_report.split('FINDINGS:')[-1].split('IMPRESSION:')[0].strip()[:250] if 'FINDINGS:' in ps.t0_report else ""
                    t1_findings = ps.t1_report.split('FINDINGS:')[-1].split('IMPRESSION:')[0].strip()[:250] if 'FINDINGS:' in ps.t1_report else ""

                    field_defs.append((
                        "INTERVAL CHANGE",
                        f"STUDY 1 FINDINGS: {t0_findings}\nSTUDY 1 IMPRESSION: {t0_imp}\n\n"
                        f"STUDY 2 FINDINGS: {t1_findings}\nSTUDY 2 IMPRESSION: {t1_imp}\n\n"
                        "TASK: Compare Study 1 to Study 2. State what changed in 2 sentences:\n"
                        "Sentence 1: What the lesion looked like in Study 1 (quote the description).\n"
                        "Sentence 2: How it changed in Study 2 (quote the description).\n"
                        "Use only words from the reports. Do NOT speculate about cause.",
                        80,
                    ))

                # ── Pathology Correlation (extract diagnosis) ──
                if has_patho:
                    field_defs.append((
                        "PATHOLOGY CORRELATION",
                        f"PATHOLOGY REPORT:\n{ps.pathology_report[:500]}\n\n"
                        "TASK: Write 3 sentences summarizing the pathology report above.\n"
                        "First sentence: State the specimen type and tissue architecture.\n"
                        "Second sentence: State the key cell findings and staining results (e.g. CK, TTF-1).\n"
                        "Third sentence: State the final diagnosis exactly as written in the report.\n"
                        "Copy words from the report. Do NOT add interpretation. Do NOT number the sentences.",
                        80,
                    ))

                # ── Lab Correlation (list abnormal values) ──
                if has_labs:
                    field_defs.append((
                        "LAB CORRELATION",
                        f"LAB DATA:\n{ps.document_text[:500]}\n\n"
                        "TASK: Write one sentence listing all abnormal lab values.\n"
                        "Example format: 'Total cholesterol is elevated at 300 mg/dL (reference <200), "
                        "triglycerides elevated at 250 mg/dL (reference <150).'\n"
                        "Only include values marked High, Very High, or Low. Skip normal values.\n"
                        "Output only the sentence. Do NOT use JSON or code format.",
                        80,
                    ))

                # ── Impression (combine extracted impressions) ──
                impression_parts = []
                if ps.t0_report and 'IMPRESSION:' in ps.t0_report:
                    impression_parts.append(f"Study 1 impression: {ps.t0_report.split('IMPRESSION:')[-1].strip()[:200]}")
                if ps.t1_report and 'IMPRESSION:' in ps.t1_report:
                    impression_parts.append(f"Study 2 impression: {ps.t1_report.split('IMPRESSION:')[-1].strip()[:200]}")
                if has_patho:
                    diag = ps.pathology_report.split('IMPRESSION:')[-1].strip()[:200] if 'IMPRESSION:' in ps.pathology_report else ps.pathology_report.split('DIAGNOSIS')[-1].strip()[:200]
                    impression_parts.append(f"Pathology diagnosis: {diag}")
                imp_text = "\n".join(impression_parts)

                # Detect modality from reports to avoid confusion
                _modality = "imaging"
                if ps.t0_report:
                    _mod_lower = ps.t0_report[:200].lower()
                    if "x-ray" in _mod_lower or "xray" in _mod_lower or "radiograph" in _mod_lower:
                        _modality = "chest X-ray"
                    elif "ct " in _mod_lower or "computed tomography" in _mod_lower:
                        _modality = "CT"
                    elif "mri" in _mod_lower or "magnetic resonance" in _mod_lower:
                        _modality = "MRI"

                field_defs.append((
                    "IMPRESSION",
                    f"EXTRACTED IMPRESSIONS:\n{imp_text}\n\n"
                    "TASK: Combine the impressions above into 2-3 sentences.\n"
                    "Rules:\n"
                    "- Use the exact same medical terms from the impressions\n"
                    f"- The imaging modality is {_modality} — use this exact term\n"
                    "- If pathology confirms a diagnosis, state it as confirmed\n"
                    "- Do NOT add findings not listed above\n"
                    "- Do NOT say 'I' or add disclaimers",
                    80,
                ))

                # ── Recommendation ──
                field_defs.append((
                    "RECOMMENDATION",
                    f"IMPRESSIONS:\n{imp_text}\n\n"
                    "TASK: Write 1 specific clinical recommendation sentence.\n"
                    "Examples of good format:\n"
                    "- 'CT chest with contrast recommended for staging.'\n"
                    "- 'PET-CT recommended to assess for metastatic disease.'\n"
                    "- 'Multidisciplinary tumor board review recommended.'\n"
                    "- 'Clinical and radiographic follow-up in 3 months.'\n"
                    "Pick the most appropriate one based on the impressions. "
                    "Do NOT say 'I recommend'. Do NOT mention AI.",
                    50,
                ))

                status_container = st.container()
                progress = st.progress(0, text="Generating final report...")

                for idx, (field_name, prompt, max_tok) in enumerate(field_defs):
                    pct = int((idx / len(field_defs)) * 100)
                    progress.progress(pct, text=f"Generating {field_name}...")
                    with status_container:
                        st.markdown(
                            f'<div class="agent-status"><span class="dot"></span>Generating {field_name}...</div>',
                            unsafe_allow_html=True,
                        )
                    try:
                        result_text = engine._generate_text(prompt, max_new_tokens=max_tok)
                        result_text = engine._strip_cot_leakage(result_text)
                        import re as _re
                        result_text = _re.sub(r'^(Sentence \d+:\s*)', '', result_text, flags=_re.MULTILINE)
                        result_text = _re.sub(r'^(First|Second|Third) sentence:\s*', '', result_text, flags=_re.MULTILINE | _re.IGNORECASE)
                        result_text = _re.sub(r'^(TASK|RULES|TEXT|OUTPUT):.*$', '', result_text, flags=_re.MULTILINE)
                        if result_text.strip().startswith('```'):
                            result_text = _re.sub(r'```\w*\n?', '', result_text)
                            result_text = _re.sub(r'[\[\]{}"]+', '', result_text)
                        result_text = result_text.strip()
                        fields[field_name] = result_text
                    except Exception as e:
                        fields[field_name] = f"Generation failed: {e}"

                progress.progress(100, text="Final report complete!")
                st.session_state.final_analysis_fields = fields
                st.session_state.final_analysis_done = True
                st.rerun()

        else:
            # Display completed final report
            st.markdown(
                '<div class="metric-card">'
                '<b>FINAL INTEGRATED REPORT</b>'
                '</div>',
                unsafe_allow_html=True,
            )

            for field_name, field_text in fields.items():
                _ekey = f"edit_final_{field_name}"
                if st.session_state.get(_ekey):
                    st.markdown(f'<b>{field_name}:</b>', unsafe_allow_html=True)
                    new_val = st.text_area(f"Edit {field_name}", value=field_text, height=120, key=f"ta_final_{field_name}")
                    c1, c2 = st.columns(2)
                    with c1:
                        if st.button("Save", key=f"save_final_{field_name}", use_container_width=True):
                            st.session_state.final_analysis_fields[field_name] = new_val
                            st.session_state[_ekey] = False
                            st.rerun()
                    with c2:
                        if st.button("Cancel", key=f"cancel_final_{field_name}", use_container_width=True):
                            st.session_state[_ekey] = False
                            st.rerun()
                else:
                    formatted_text = field_text.strip().replace("\n", "<br>")
                    st.markdown(
                        f'<div class="report-box">'
                        f'<b>{field_name}:</b><br>{formatted_text}'
                        f'</div>',
                        unsafe_allow_html=True,
                    )
                    if st.button("✏️ Edit", key=f"btn_edit_final_{field_name}"):
                        st.session_state[_ekey] = True
                        st.rerun()

            # Regenerate button
            st.markdown('<div class="soft-divider"></div>', unsafe_allow_html=True)
            col_back_6, _, col_regen, col_new = st.columns([1, 1, 1, 1])
            with col_back_6:
                if st.button("← Results", use_container_width=True):
                    st.session_state.wizard_step = 5
                    st.rerun()
            with col_regen:
                if st.button("↻ Regenerate Report", use_container_width=True):
                    st.session_state.final_analysis_fields = {}
                    st.session_state.final_analysis_done = False
                    st.rerun()
            with col_new:
                if st.button("← New Analysis", use_container_width=True, key="new_from_6"):
                    st.session_state.wizard_step = 1
                    st.session_state.pipeline_done = False
                    st.session_state.final_analysis_done = False
                    st.session_state.final_analysis_fields = {}
                    st.session_state.patient_state = None
                    st.session_state.agent_tool_calls = []
                    st.rerun()
