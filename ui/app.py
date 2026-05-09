"""
ui/app.py — Intelligent Reading Comprehension & Quiz Generation System
NUCES AI Project 2026 | Streamlit UI

Screens:
  1. Article Input
  2. Question & Answer Quiz View
  3. Hint Panel
  4. Developer / Analytics Dashboard
"""

import os, sys, time, random, re
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

# ── Path Setup ─────────────────────────────────────────────────────────────────
HERE     = os.path.dirname(os.path.abspath(__file__))
ROOT     = os.path.abspath(os.path.join(HERE, ".."))
SRC_DIR  = os.path.join(ROOT, "src")

if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

# ── Page Config (MUST be first Streamlit call) ─────────────────────────────────
st.set_page_config(
    page_title   = "QuizGen AI | NUCES",
    page_icon    = "📖",
    layout       = "wide",
    initial_sidebar_state = "expanded",
)

# ── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Serif+Display&family=DM+Sans:wght@300;400;500;600&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

/* ── Background ── */
.stApp {
    background: linear-gradient(135deg, #0f172a 0%, #1e293b 50%, #0f172a 100%);
    min-height: 100vh;
}

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #1e293b 0%, #0f172a 100%);
    border-right: 1px solid rgba(99,102,241,0.2);
}
[data-testid="stSidebar"] .stMarkdown h1,
[data-testid="stSidebar"] .stMarkdown h2,
[data-testid="stSidebar"] .stMarkdown h3,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] p {
    color: #e2e8f0 !important;
}

/* ── Brand Title ── */
.brand-title {
    font-family: 'DM Serif Display', serif;
    font-size: 2.6rem;
    background: linear-gradient(135deg, #818cf8, #e879f9, #38bdf8);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    margin-bottom: 0.1rem;
}
.brand-sub {
    color: #64748b;
    font-size: 0.85rem;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    margin-bottom: 1.5rem;
}

/* ── Cards ── */
.card {
    background: rgba(30,41,59,0.8);
    border: 1px solid rgba(99,102,241,0.15);
    border-radius: 16px;
    padding: 1.5rem;
    margin-bottom: 1rem;
    backdrop-filter: blur(10px);
}
.card-accent {
    border-left: 4px solid #818cf8;
}

/* ── Option buttons ── */
.opt-btn {
    display: block;
    width: 100%;
    padding: 0.85rem 1.2rem;
    margin-bottom: 0.6rem;
    background: rgba(30,41,59,0.9);
    border: 1px solid rgba(99,102,241,0.25);
    border-radius: 10px;
    color: #e2e8f0;
    font-size: 0.95rem;
    cursor: pointer;
    text-align: left;
    transition: all 0.2s;
}
.opt-btn:hover { border-color: #818cf8; background: rgba(99,102,241,0.12); }
.opt-correct  { border-color: #34d399 !important; background: rgba(52,211,153,0.12) !important; color: #34d399 !important; }
.opt-wrong    { border-color: #f87171 !important; background: rgba(248,113,113,0.12) !important; color: #f87171 !important; }
.opt-neutral  { border-color: rgba(99,102,241,0.25); }

/* ── Hint pills ── */
.hint-pill {
    background: rgba(56,189,248,0.08);
    border: 1px solid rgba(56,189,248,0.25);
    border-radius: 10px;
    padding: 0.9rem 1.2rem;
    margin-bottom: 0.6rem;
    color: #bae6fd;
    font-size: 0.9rem;
}
.hint-label {
    font-weight: 600;
    color: #38bdf8;
    font-size: 0.75rem;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    margin-bottom: 0.3rem;
}

/* ── Metric cards ── */
.metric-card {
    background: rgba(30,41,59,0.8);
    border: 1px solid rgba(99,102,241,0.15);
    border-radius: 12px;
    padding: 1rem 1.2rem;
    text-align: center;
}
.metric-val {
    font-family: 'DM Serif Display', serif;
    font-size: 2rem;
    color: #818cf8;
}
.metric-label {
    color: #64748b;
    font-size: 0.78rem;
    text-transform: uppercase;
    letter-spacing: 0.08em;
}

/* ── Article preview ── */
.article-box {
    background: rgba(15,23,42,0.8);
    border: 1px solid rgba(99,102,241,0.1);
    border-radius: 12px;
    padding: 1.2rem 1.4rem;
    color: #cbd5e1;
    font-size: 0.9rem;
    line-height: 1.7;
    max-height: 260px;
    overflow-y: auto;
}

/* ── Section headings ── */
.section-head {
    font-family: 'DM Serif Display', serif;
    font-size: 1.3rem;
    color: #e2e8f0;
    margin-bottom: 0.8rem;
}

/* ── Result badge ── */
.badge-correct {
    display: inline-block;
    background: rgba(52,211,153,0.15);
    border: 1px solid #34d399;
    color: #34d399;
    padding: 0.3rem 1rem;
    border-radius: 99px;
    font-size: 0.85rem;
    font-weight: 600;
}
.badge-wrong {
    display: inline-block;
    background: rgba(248,113,113,0.15);
    border: 1px solid #f87171;
    color: #f87171;
    padding: 0.3rem 1rem;
    border-radius: 99px;
    font-size: 0.85rem;
    font-weight: 600;
}

/* ── Streamlit overrides ── */
.stTextArea textarea {
    background: rgba(15,23,42,0.9) !important;
    border: 1px solid rgba(99,102,241,0.25) !important;
    border-radius: 10px !important;
    color: #e2e8f0 !important;
    font-family: 'DM Sans', sans-serif !important;
}
.stButton > button {
    background: linear-gradient(135deg, #6366f1, #8b5cf6) !important;
    color: white !important;
    border: none !important;
    border-radius: 8px !important;
    font-weight: 500 !important;
    transition: opacity 0.2s !important;
}
.stButton > button:hover { opacity: 0.85 !important; }

div[data-testid="stTabs"] button {
    color: #94a3b8 !important;
    font-weight: 500 !important;
}
div[data-testid="stTabs"] button[aria-selected="true"] {
    color: #818cf8 !important;
    border-bottom-color: #818cf8 !important;
}

/* Hide Streamlit branding */
#MainMenu, footer, header { visibility: hidden; }
</style>
""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# Model Loading (cached)
# ══════════════════════════════════════════════════════════════════════════════

@st.cache_resource(show_spinner=False)
def load_model_a():
    try:
        from model_A_Train import predict_answer as pa
        return pa
    except Exception as e:
        return None

@st.cache_resource(show_spinner=False)
def load_model_b():
    try:
        from model_b_train import load_model_b as lmb, generate as gen
        models = lmb()
        return models, gen
    except Exception as e:
        return None, None

@st.cache_data(show_spinner=False)
def load_race_samples(n: int = 200):
    """Load random RACE samples for the 'load random' feature."""
    try:
        data_path = os.path.join(ROOT, "data", "processed", "val_expanded.csv")
        df = pd.read_csv(data_path)
        df = df[df["label"] == 1].dropna(subset=["article", "question", "option_text"])
        df = df.sample(min(n, len(df)), random_state=42).reset_index(drop=True)
        return df
    except Exception:
        return None

# ══════════════════════════════════════════════════════════════════════════════
# Session State Initialisation
# ══════════════════════════════════════════════════════════════════════════════

defaults = {
    "article"         : "",
    "question"        : "",
    "options"         : {},
    "correct_answer"  : "",
    "correct_label"   : "",
    "selected_option" : None,
    "checked"         : False,
    "distractors"     : [],
    "hints"           : {},
    "hints_revealed"  : 0,
    "answer_revealed" : False,
    "current_screen"  : "input",   # input | quiz | analytics
    "inference_log"   : [],        # list of dicts for analytics
    "model_a_loaded"  : False,
    "model_b_loaded"  : False,
    "quiz_ready"      : False,
}
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v

# ══════════════════════════════════════════════════════════════════════════════
# Sidebar
# ══════════════════════════════════════════════════════════════════════════════

with st.sidebar:
    st.markdown("""
    <div style='padding:0.5rem 0 1rem'>
        <div style='font-family:"DM Serif Display",serif;font-size:1.5rem;
                    background:linear-gradient(135deg,#818cf8,#e879f9);
                    -webkit-background-clip:text;-webkit-text-fill-color:transparent;
                    background-clip:text;'>
            📖 QuizGen AI
        </div>
        <div style='color:#475569;font-size:0.72rem;letter-spacing:0.1em;
                    text-transform:uppercase;margin-top:0.2rem;'>
            NUCES · AI Project 2026
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")
    screen = st.radio(
        "Navigation",
        ["📄 Article Input", "🧠 Quiz", "📊 Analytics"],
        index=["📄 Article Input", "🧠 Quiz", "📊 Analytics"].index(
            {"input": "📄 Article Input",
             "quiz" : "🧠 Quiz",
             "analytics": "📊 Analytics"}
            .get(st.session_state.current_screen, "📄 Article Input")
        ),
    )
    st.session_state.current_screen = {
        "📄 Article Input": "input",
        "🧠 Quiz"         : "quiz",
        "📊 Analytics"    : "analytics",
    }[screen]

    st.markdown("---")

    # Model status
    st.markdown("**Model Status**")
    predict_answer = load_model_a()
    b_models, generate = load_model_b()

    ma_ok = predict_answer is not None
    mb_ok = b_models is not None and generate is not None

    st.markdown(
        f"{'🟢' if ma_ok else '🔴'} Model A (Verifier) — "
        f"{'Ready' if ma_ok else 'Not loaded'}",
    )
    st.markdown(
        f"{'🟢' if mb_ok else '🔴'} Model B (Gen) — "
        f"{'Ready' if mb_ok else 'Not loaded'}",
    )

    if not ma_ok or not mb_ok:
        st.warning("Train models first:\n```\npython src/model_A_Train.py\npython src/model_b_train.py\n```")

    st.markdown("---")
    st.markdown(
        "<div style='color:#475569;font-size:0.75rem;'>⚠️ AI-generated content. "
        "Always verify answers.</div>",
        unsafe_allow_html=True,
    )

# ══════════════════════════════════════════════════════════════════════════════
# Helpers
# ══════════════════════════════════════════════════════════════════════════════

def run_inference(article, question, options, correct_label):
    """Call Model A + Model B and log the result."""
    log_entry = {
        "timestamp"    : time.strftime("%H:%M:%S"),
        "question_len" : len(question),
        "article_len"  : len(article),
        "ma_pred"      : None,
        "ma_correct"   : None,
        "ma_latency"   : None,
        "mb_latency"   : None,
        "distractors"  : [],
        "hints"        : {},
    }

    # --- Model A ---
    if predict_answer:
        t0 = time.time()
        try:
            pred_label, prob_dict = predict_answer(article, question, options)
            log_entry["ma_pred"]    = pred_label
            log_entry["ma_correct"] = int(pred_label == correct_label)
            log_entry["ma_probs"]   = prob_dict
        except Exception as ex:
            pred_label = list(options.keys())[0]
            log_entry["ma_pred"] = pred_label
            log_entry["ma_correct"] = 0
            log_entry["ma_probs"] = {k: 0.25 for k in options}
            st.warning(f"Model A error: {ex}")
        log_entry["ma_latency"] = round(time.time() - t0, 3)
    else:
        pred_label = list(options.keys())[0]
        log_entry["ma_probs"] = {k: 0.25 for k in options}

    # --- Model B ---
    if b_models and generate:
        correct_text = options.get(correct_label, "")
        t0 = time.time()
        try:
            result = generate(article, question, correct_text, models=b_models)
            log_entry["distractors"] = result.get("distractors", [])
            log_entry["hints"]       = result.get("hints", {})
        except Exception as ex:
            log_entry["distractors"] = ["Option X", "Option Y", "Option Z"]
            log_entry["hints"] = {
                "hint_1": "Re-read the passage carefully.",
                "hint_2": "Focus on the key sentences related to the question.",
                "hint_3": "The answer is explicitly stated in the article.",
            }
            st.warning(f"Model B error: {ex}")
        log_entry["mb_latency"] = round(time.time() - t0, 3)
    else:
        log_entry["distractors"] = ["Option X", "Option Y", "Option Z"]
        log_entry["hints"] = {
            "hint_1": "Re-read the passage carefully.",
            "hint_2": "Focus on key sentences.",
            "hint_3": "The answer is in the article.",
        }

    st.session_state.inference_log.append(log_entry)
    return log_entry


def build_quiz_options(correct_label, correct_text, distractors):
    """
    Build 4-option dict with the correct answer shuffled among distractors.
    Returns {label: text} and which label holds the correct answer.
    """
    labels = ["A", "B", "C", "D"]
    dist   = (distractors + ["", "", ""])[:3]  # ensure exactly 3
    texts  = [correct_text] + dist
    random.shuffle(texts)
    options      = {l: t for l, t in zip(labels, texts)}
    answer_label = [l for l, t in options.items() if t == correct_text][0]
    return options, answer_label


# ══════════════════════════════════════════════════════════════════════════════
# SCREEN 1 — Article Input
# ══════════════════════════════════════════════════════════════════════════════

if st.session_state.current_screen == "input":

    st.markdown("""
    <div class="brand-title">QuizGen AI</div>
    <div class="brand-sub">Intelligent Reading Comprehension · NUCES AI 2026</div>
    """, unsafe_allow_html=True)

    col_main, col_side = st.columns([3, 2], gap="large")

    with col_main:
        st.markdown('<div class="section-head">📄 Reading Passage</div>', unsafe_allow_html=True)

        # Random sample loader
        load_col, _ = st.columns([1, 3])
        with load_col:
            if st.button("🎲 Load Random Sample"):
                samples = load_race_samples()
                if samples is not None and len(samples) > 0:
                    row = samples.sample(1).iloc[0]
                    st.session_state.article        = row["article"]
                    st.session_state.question       = row["question"]
                    st.session_state.correct_answer = row["option_text"]
                    st.session_state.correct_label  = row.get("option_label", "A")
                    # Build options dict from raw row if columns present
                    for col_lbl in ["A", "B", "C", "D"]:
                        pass   # handled via expanded CSV — use what we have
                    st.session_state.quiz_ready  = False
                    st.session_state.checked     = False
                    st.session_state.selected_option = None
                    st.rerun()
                else:
                    st.error("Could not load RACE samples. Check data/processed/val_expanded.csv exists.")

        article_input = st.text_area(
            "Paste your reading passage here:",
            value        = st.session_state.article,
            height       = 260,
            placeholder  = "Paste a reading passage (paragraph or more)…",
            label_visibility = "collapsed",
        )
        st.session_state.article = article_input

        st.markdown('<div class="section-head" style="margin-top:1rem">❓ Question</div>', unsafe_allow_html=True)
        question_input = st.text_input(
            "Question:",
            value       = st.session_state.question,
            placeholder = "Enter your comprehension question…",
            label_visibility = "collapsed",
        )
        st.session_state.question = question_input

        st.markdown('<div class="section-head" style="margin-top:1rem">✅ Correct Answer</div>', unsafe_allow_html=True)
        answer_input = st.text_input(
            "Correct Answer:",
            value        = st.session_state.correct_answer,
            placeholder  = "Enter the correct answer text…",
            label_visibility = "collapsed",
        )
        st.session_state.correct_answer = answer_input

        # Submit
        st.markdown("<br>", unsafe_allow_html=True)
        if st.button("🚀  Generate Quiz", use_container_width=True):
            if not st.session_state.article.strip():
                st.error("Please enter a reading passage.")
            elif not st.session_state.question.strip():
                st.error("Please enter a question.")
            elif not st.session_state.correct_answer.strip():
                st.error("Please enter the correct answer.")
            else:
                with st.spinner("Running Model A + Model B inference…"):
                    # Temporary options dict for Model A (will be rebuilt after)
                    tmp_options = {"A": st.session_state.correct_answer,
                                   "B": "", "C": "", "D": ""}
                    log = run_inference(
                        st.session_state.article,
                        st.session_state.question,
                        tmp_options,
                        "A",
                    )

                distractors  = log["distractors"]
                correct_text = st.session_state.correct_answer
                quiz_opts, ans_lbl = build_quiz_options("A", correct_text, distractors)

                st.session_state.options         = quiz_opts
                st.session_state.correct_label   = ans_lbl
                st.session_state.distractors     = distractors
                st.session_state.hints           = log["hints"]
                st.session_state.selected_option = None
                st.session_state.checked         = False
                st.session_state.hints_revealed  = 0
                st.session_state.answer_revealed = False
                st.session_state.quiz_ready      = True
                st.session_state.current_screen  = "quiz"
                st.rerun()

    with col_side:
        st.markdown('<div class="section-head">📋 Instructions</div>', unsafe_allow_html=True)
        st.markdown("""
        <div class="card">
        <ol style="color:#94a3b8;font-size:0.88rem;line-height:1.9;padding-left:1.2rem;">
            <li>Paste a reading passage <b style="color:#818cf8">or</b> click <b style="color:#818cf8">Load Random Sample</b> to use a RACE example.</li>
            <li>Enter your comprehension question.</li>
            <li>Enter the correct answer text.</li>
            <li>Click <b style="color:#818cf8">Generate Quiz</b>.</li>
            <li>The system will create 3 distractor options using <b style="color:#818cf8">Model B</b> and verify answers with <b style="color:#818cf8">Model A</b>.</li>
        </ol>
        </div>
        """, unsafe_allow_html=True)

        if st.session_state.article:
            word_count = len(st.session_state.article.split())
            st.markdown(f"""
            <div class="card" style="margin-top:0.5rem">
                <div style="color:#64748b;font-size:0.75rem;text-transform:uppercase;letter-spacing:0.08em;">Passage Stats</div>
                <div style="color:#e2e8f0;margin-top:0.5rem;font-size:0.9rem;">
                    📝 <b>{word_count}</b> words<br>
                    🔤 <b>{len(st.session_state.article)}</b> characters<br>
                    📌 <b>{len(re.split(r'(?<=[.!?])\\s+', st.session_state.article))}</b> sentences
                </div>
            </div>
            """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# SCREEN 2 & 3 — Quiz View + Hint Panel
# ══════════════════════════════════════════════════════════════════════════════

elif st.session_state.current_screen == "quiz":

    if not st.session_state.quiz_ready:
        st.warning("No quiz loaded. Please go to **Article Input** first.")
        if st.button("← Back to Input"):
            st.session_state.current_screen = "input"
            st.rerun()
        st.stop()

    st.markdown("""
    <div class="brand-title" style="font-size:1.8rem;">Quiz View</div>
    <div class="brand-sub">Answer the question · use hints if needed</div>
    """, unsafe_allow_html=True)

    # Back button
    if st.button("← New Question"):
        st.session_state.current_screen = "input"
        st.rerun()

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Layout: Left = Article + Quiz, Right = Hints ──
    quiz_col, hint_col = st.columns([3, 2], gap="large")

    with quiz_col:
        # Article preview
        st.markdown('<div class="section-head">📖 Passage</div>', unsafe_allow_html=True)
        preview = st.session_state.article[:700] + ("…" if len(st.session_state.article) > 700 else "")
        st.markdown(f'<div class="article-box">{preview}</div>', unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # ── Screen 2: Question & Options ──────────────────────────────────────
        st.markdown(
            f'<div class="card card-accent">'
            f'<div style="color:#94a3b8;font-size:0.75rem;text-transform:uppercase;'
            f'letter-spacing:0.1em;margin-bottom:0.5rem;">Question</div>'
            f'<div style="color:#e2e8f0;font-size:1.05rem;font-weight:500;">'
            f'{st.session_state.question}</div></div>',
            unsafe_allow_html=True,
        )

        # Options
        st.markdown('<div class="section-head" style="margin-top:0.5rem;">Choose your answer:</div>', unsafe_allow_html=True)
        options = st.session_state.options

        for lbl, text in options.items():
            if not text:
                continue
            if st.session_state.checked:
                if lbl == st.session_state.correct_label:
                    cls = "opt-correct"
                elif lbl == st.session_state.selected_option:
                    cls = "opt-wrong"
                else:
                    cls = "opt-neutral"
                icon = ("✅ " if lbl == st.session_state.correct_label
                        else "❌ " if lbl == st.session_state.selected_option
                        else "")
                st.markdown(
                    f'<div class="opt-btn {cls}">'
                    f'<b>{lbl}.</b> {icon}{text}</div>',
                    unsafe_allow_html=True,
                )
            else:
                selected = lbl == st.session_state.selected_option
                btn_style = ("border:1px solid #818cf8;background:rgba(99,102,241,0.15);"
                             if selected else "")
                if st.button(
                    f"{lbl}.  {text}",
                    key=f"opt_{lbl}",
                    use_container_width=True,
                ):
                    st.session_state.selected_option = lbl
                    st.rerun()

        st.markdown("<br>", unsafe_allow_html=True)

        # Check answer button
        if not st.session_state.checked:
            c1, c2 = st.columns(2)
            with c1:
                if st.button("✔ Check Answer", use_container_width=True,
                             disabled=st.session_state.selected_option is None):
                    st.session_state.checked = True
                    st.rerun()
            with c2:
                if st.button("🔀 New Quiz", use_container_width=True):
                    st.session_state.current_screen = "input"
                    st.rerun()
        else:
            # Result
            is_correct = (st.session_state.selected_option == st.session_state.correct_label)
            if is_correct:
                st.markdown(
                    '<div class="badge-correct">✅  Correct! Well done.</div>',
                    unsafe_allow_html=True,
                )
                st.success(
                    f"The correct answer is **{st.session_state.correct_label}**: "
                    f"{options[st.session_state.correct_label]}"
                )
            else:
                st.markdown(
                    '<div class="badge-wrong">❌  Incorrect.</div>',
                    unsafe_allow_html=True,
                )
                st.error(
                    f"You chose **{st.session_state.selected_option}**. "
                    f"The correct answer was **{st.session_state.correct_label}**: "
                    f"{options[st.session_state.correct_label]}"
                )

            # Model A confidence chart
            if st.session_state.inference_log:
                last = st.session_state.inference_log[-1]
                probs = last.get("ma_probs", {})
                if probs:
                    prob_df = pd.DataFrame({
                        "Option" : list(probs.keys()),
                        "Score"  : [round(v * 100, 1) for v in probs.values()],
                    })
                    fig = px.bar(
                        prob_df, x="Option", y="Score",
                        color="Score",
                        color_continuous_scale=["#312e81", "#6366f1", "#818cf8"],
                        title="Model A — Confidence per Option (%)",
                        template="plotly_dark",
                    )
                    fig.update_layout(
                        plot_bgcolor  = "rgba(0,0,0,0)",
                        paper_bgcolor = "rgba(0,0,0,0)",
                        font_color    = "#94a3b8",
                        title_font_color = "#e2e8f0",
                        showlegend    = False,
                        height        = 220,
                        margin        = dict(l=0, r=0, t=40, b=0),
                    )
                    st.plotly_chart(fig, use_container_width=True)

            if st.button("🔀 Try Another", use_container_width=True):
                st.session_state.current_screen = "input"
                st.rerun()

    # ── Screen 3: Hint Panel ─────────────────────────────────────────────────
    with hint_col:
        st.markdown('<div class="section-head">💡 Hint Panel</div>', unsafe_allow_html=True)

        hints = st.session_state.hints
        hint_keys   = ["hint_1", "hint_2", "hint_3"]
        hint_labels = ["Hint 1 — General Clue",
                       "Hint 2 — More Specific",
                       "Hint 3 — Near Explicit"]

        if not st.session_state.checked:
            revealed = st.session_state.hints_revealed

            if revealed == 0:
                st.markdown(
                    '<div class="card" style="text-align:center;color:#475569;">'
                    '🔒 Hints are hidden. Try answering first, or reveal one hint at a time.</div>',
                    unsafe_allow_html=True,
                )

            for i in range(revealed):
                key = hint_keys[i]
                st.markdown(
                    f'<div class="hint-pill">'
                    f'<div class="hint-label">{hint_labels[i]}</div>'
                    f'{hints.get(key, "Refer to the passage.")}'
                    f'</div>',
                    unsafe_allow_html=True,
                )

            if revealed < 3:
                if st.button(
                    f"🔍 Reveal Hint {revealed + 1}",
                    use_container_width=True,
                ):
                    st.session_state.hints_revealed += 1
                    st.rerun()

            # Reveal Answer only after all 3 hints shown
            if revealed >= 3 and not st.session_state.answer_revealed:
                st.markdown("<br>", unsafe_allow_html=True)
                if st.button("🏳️ Reveal Answer", use_container_width=True):
                    st.session_state.answer_revealed = True
                    st.rerun()

            if st.session_state.answer_revealed:
                ans_text = options.get(st.session_state.correct_label, "")
                st.markdown(
                    f'<div class="card" style="border-color:#34d399;">'
                    f'<div style="color:#34d399;font-weight:600;margin-bottom:0.4rem;">'
                    f'Correct Answer: {st.session_state.correct_label}</div>'
                    f'<div style="color:#e2e8f0;">{ans_text}</div></div>',
                    unsafe_allow_html=True,
                )
        else:
            # After checking — show all hints
            for i, key in enumerate(hint_keys):
                st.markdown(
                    f'<div class="hint-pill">'
                    f'<div class="hint-label">{hint_labels[i]}</div>'
                    f'{hints.get(key, "Refer to the passage.")}'
                    f'</div>',
                    unsafe_allow_html=True,
                )

        # Model B distractors info
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown('<div class="section-head">🎯 Generated Distractors</div>', unsafe_allow_html=True)
        dist = st.session_state.distractors
        if dist:
            for i, d in enumerate(dist[:3], 1):
                st.markdown(
                    f'<div style="background:rgba(232,121,249,0.07);border:1px solid '
                    f'rgba(232,121,249,0.2);border-radius:8px;padding:0.6rem 1rem;'
                    f'margin-bottom:0.4rem;color:#f0abfc;font-size:0.88rem;">'
                    f'<b style="color:#e879f9;">D{i}.</b> {d}</div>',
                    unsafe_allow_html=True,
                )
        else:
            st.info("No distractors generated.")

        # Latency info
        if st.session_state.inference_log:
            last = st.session_state.inference_log[-1]
            st.markdown(
                f'<div style="margin-top:1rem;color:#475569;font-size:0.78rem;">'
                f'⏱ Model A: {last.get("ma_latency","—")}s &nbsp;|&nbsp; '
                f'Model B: {last.get("mb_latency","—")}s</div>',
                unsafe_allow_html=True,
            )


# ══════════════════════════════════════════════════════════════════════════════
# SCREEN 4 — Developer / Analytics Dashboard
# ══════════════════════════════════════════════════════════════════════════════

elif st.session_state.current_screen == "analytics":

    st.markdown("""
    <div class="brand-title" style="font-size:1.8rem;">Analytics Dashboard</div>
    <div class="brand-sub">Model performance · session logs · latency</div>
    """, unsafe_allow_html=True)

    log = st.session_state.inference_log

    if not log:
        st.info("No inferences yet. Run a quiz first to see analytics.")
        st.stop()

    n_total   = len(log)
    n_correct = sum(e.get("ma_correct", 0) for e in log)
    ma_acc    = n_correct / n_total if n_total else 0
    avg_ma_lat = np.mean([e["ma_latency"] for e in log if e.get("ma_latency")])
    avg_mb_lat = np.mean([e["mb_latency"] for e in log if e.get("mb_latency")])

    # ── Top Metrics Row ───────────────────────────────────────────────────────
    m1, m2, m3, m4 = st.columns(4)

    def metric_card(col, val, label):
        col.markdown(
            f'<div class="metric-card">'
            f'<div class="metric-val">{val}</div>'
            f'<div class="metric-label">{label}</div></div>',
            unsafe_allow_html=True,
        )

    metric_card(m1, n_total,             "Total Inferences")
    metric_card(m2, f"{ma_acc*100:.1f}%","Model A Session Acc")
    metric_card(m3, f"{avg_ma_lat:.2f}s","Avg Model A Latency")
    metric_card(m4, f"{avg_mb_lat:.2f}s","Avg Model B Latency")

    st.markdown("<br>", unsafe_allow_html=True)

    tab1, tab2, tab3 = st.tabs(["📈 Session Charts", "📋 Inference Log", "📤 Export"])

    # ── Tab 1: Charts ─────────────────────────────────────────────────────────
    with tab1:
        c1, c2 = st.columns(2)

        with c1:
            # Accuracy over time
            acc_series = [e.get("ma_correct", 0) for e in log]
            running    = [np.mean(acc_series[:i+1]) for i in range(len(acc_series))]
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=list(range(1, len(running)+1)), y=running,
                mode="lines+markers",
                line=dict(color="#818cf8", width=2),
                marker=dict(size=6, color="#6366f1"),
                name="Running Accuracy",
            ))
            fig.update_layout(
                title="Model A — Running Answer Accuracy",
                xaxis_title="Inference #",
                yaxis_title="Accuracy",
                yaxis=dict(range=[0, 1]),
                template="plotly_dark",
                plot_bgcolor="rgba(0,0,0,0)",
                paper_bgcolor="rgba(0,0,0,0)",
                font_color="#94a3b8",
                title_font_color="#e2e8f0",
                height=280,
                margin=dict(l=0, r=0, t=40, b=0),
            )
            st.plotly_chart(fig, use_container_width=True)

        with c2:
            # Latency bar chart
            lat_df = pd.DataFrame({
                "Inference" : list(range(1, n_total+1)),
                "Model A"   : [e.get("ma_latency", 0) for e in log],
                "Model B"   : [e.get("mb_latency", 0) for e in log],
            })
            fig2 = go.Figure()
            fig2.add_trace(go.Bar(name="Model A", x=lat_df["Inference"],
                                  y=lat_df["Model A"], marker_color="#6366f1"))
            fig2.add_trace(go.Bar(name="Model B", x=lat_df["Inference"],
                                  y=lat_df["Model B"], marker_color="#e879f9"))
            fig2.update_layout(
                barmode="group",
                title="Inference Latency (seconds)",
                xaxis_title="Inference #",
                yaxis_title="Seconds",
                template="plotly_dark",
                plot_bgcolor="rgba(0,0,0,0)",
                paper_bgcolor="rgba(0,0,0,0)",
                font_color="#94a3b8",
                title_font_color="#e2e8f0",
                height=280,
                margin=dict(l=0, r=0, t=40, b=0),
            )
            st.plotly_chart(fig2, use_container_width=True)

        # Correct / Incorrect pie
        col_pie, col_blank = st.columns([1, 2])
        with col_pie:
            fig3 = go.Figure(go.Pie(
                labels=["Correct", "Incorrect"],
                values=[n_correct, n_total - n_correct],
                hole=0.55,
                marker=dict(colors=["#34d399", "#f87171"]),
            ))
            fig3.update_layout(
                title="Session Results",
                template="plotly_dark",
                plot_bgcolor="rgba(0,0,0,0)",
                paper_bgcolor="rgba(0,0,0,0)",
                font_color="#94a3b8",
                title_font_color="#e2e8f0",
                height=260,
                margin=dict(l=0, r=0, t=40, b=0),
                showlegend=True,
            )
            st.plotly_chart(fig3, use_container_width=True)

    # ── Tab 2: Log Table ──────────────────────────────────────────────────────
    with tab2:
        log_df = pd.DataFrame([{
            "Time"         : e.get("timestamp", "—"),
            "MA Pred"      : e.get("ma_pred", "—"),
            "Correct?"     : "✅" if e.get("ma_correct") else "❌",
            "MA Latency"   : f"{e.get('ma_latency', 0):.3f}s",
            "MB Latency"   : f"{e.get('mb_latency', 0):.3f}s",
            "Q Length"     : e.get("question_len", 0),
            "Art Length"   : e.get("article_len", 0),
        } for e in log])

        st.dataframe(
            log_df,
            use_container_width=True,
            hide_index=True,
        )

        # Model A summary
        st.markdown("**Model A — Session Summary**")
        from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix
        y_true = [1] * n_total                            # ground truth (correct = 1)
        y_pred = [e.get("ma_correct", 0) for e in log]   # 1 if model got it right

        if len(set(y_pred)) > 1:
            prec = precision_score(y_true, y_pred, zero_division=0)
            rec  = recall_score(y_true, y_pred, zero_division=0)
            f1   = f1_score(y_true, y_pred, zero_division=0)
            cm   = confusion_matrix(y_true, y_pred)

            mc1, mc2, mc3 = st.columns(3)
            metric_card(mc1, f"{prec*100:.1f}%", "Precision")
            metric_card(mc2, f"{rec*100:.1f}%",  "Recall")
            metric_card(mc3, f"{f1*100:.1f}%",   "F1-Score")

    # ── Tab 3: Export ─────────────────────────────────────────────────────────
    with tab3:
        st.markdown("Download the full inference log as CSV.")
        export_df = pd.DataFrame([{
            "timestamp"  : e.get("timestamp"),
            "ma_pred"    : e.get("ma_pred"),
            "ma_correct" : e.get("ma_correct"),
            "ma_latency" : e.get("ma_latency"),
            "mb_latency" : e.get("mb_latency"),
            "q_length"   : e.get("question_len"),
            "art_length" : e.get("article_len"),
            "distractors": "|".join(e.get("distractors", [])),
            "hint_1"     : e.get("hints", {}).get("hint_1", ""),
            "hint_2"     : e.get("hints", {}).get("hint_2", ""),
            "hint_3"     : e.get("hints", {}).get("hint_3", ""),
        } for e in log])

        csv = export_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label    = "📥 Download Log CSV",
            data     = csv,
            file_name= f"quizgen_session_{time.strftime('%Y%m%d_%H%M%S')}.csv",
            mime     = "text/csv",
        )

        if st.button("🗑️ Clear Session Log"):
            st.session_state.inference_log = []
            st.success("Log cleared.")
            st.rerun()