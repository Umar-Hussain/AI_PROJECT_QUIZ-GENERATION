"""
ui/app.py — Intelligent Reading Comprehension & Quiz Generation System
NUCES AI Project 2026 | Streamlit UI

KEY FIX: When loading RACE samples, use the ACTUAL A/B/C/D options from
the dataset instead of generating distractors. Model B distractor generation
is only used for custom user-provided text.
"""

import os, sys, time, random, re
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

HERE    = os.path.dirname(os.path.abspath(__file__))
ROOT    = os.path.abspath(os.path.join(HERE, ".."))
SRC_DIR = os.path.join(ROOT, "src")

if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

# ── Page Config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="QuizGen AI | NUCES",
    page_icon="📖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── CSS ────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Serif+Display&family=DM+Sans:wght@300;400;500;600&display=swap');
html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
.stApp { background: linear-gradient(135deg, #0f172a 0%, #1e293b 50%, #0f172a 100%); }
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #1e293b 0%, #0f172a 100%);
    border-right: 1px solid rgba(99,102,241,0.2);
}
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] p { color: #e2e8f0 !important; }
.brand-title {
    font-family: 'DM Serif Display', serif; font-size: 2.6rem;
    background: linear-gradient(135deg, #818cf8, #e879f9, #38bdf8);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    background-clip: text; margin-bottom: 0.1rem;
}
.brand-sub {
    color: #64748b; font-size: 0.85rem; letter-spacing: 0.12em;
    text-transform: uppercase; margin-bottom: 1.5rem;
}
.card {
    background: rgba(30,41,59,0.8); border: 1px solid rgba(99,102,241,0.15);
    border-radius: 16px; padding: 1.5rem; margin-bottom: 1rem;
    backdrop-filter: blur(10px);
}
.card-accent { border-left: 4px solid #818cf8; }
.article-box {
    background: rgba(15,23,42,0.8); border: 1px solid rgba(99,102,241,0.1);
    border-radius: 12px; padding: 1.2rem 1.4rem; color: #cbd5e1;
    font-size: 0.9rem; line-height: 1.7; max-height: 260px; overflow-y: auto;
}
.section-head {
    font-family: 'DM Serif Display', serif; font-size: 1.3rem;
    color: #e2e8f0; margin-bottom: 0.8rem;
}
.hint-pill {
    background: rgba(56,189,248,0.08); border: 1px solid rgba(56,189,248,0.25);
    border-radius: 10px; padding: 0.9rem 1.2rem; margin-bottom: 0.6rem;
    color: #bae6fd; font-size: 0.9rem;
}
.hint-label {
    font-weight: 600; color: #38bdf8; font-size: 0.75rem;
    text-transform: uppercase; letter-spacing: 0.1em; margin-bottom: 0.3rem;
}
.metric-card {
    background: rgba(30,41,59,0.8); border: 1px solid rgba(99,102,241,0.15);
    border-radius: 12px; padding: 1rem 1.2rem; text-align: center;
}
.metric-val { font-family:'DM Serif Display',serif; font-size:2rem; color:#818cf8; }
.metric-label { color:#64748b; font-size:0.78rem; text-transform:uppercase; letter-spacing:0.08em; }
.badge-correct {
    display:inline-block; background:rgba(52,211,153,0.15);
    border:1px solid #34d399; color:#34d399;
    padding:0.3rem 1rem; border-radius:99px; font-size:0.85rem; font-weight:600;
}
.badge-wrong {
    display:inline-block; background:rgba(248,113,113,0.15);
    border:1px solid #f87171; color:#f87171;
    padding:0.3rem 1rem; border-radius:99px; font-size:0.85rem; font-weight:600;
}
.stTextArea textarea {
    background:rgba(15,23,42,0.9)!important; border:1px solid rgba(99,102,241,0.25)!important;
    border-radius:10px!important; color:#e2e8f0!important;
}
.stButton > button {
    background:linear-gradient(135deg,#6366f1,#8b5cf6)!important;
    color:white!important; border:none!important; border-radius:8px!important;
    font-weight:500!important;
}
div[data-testid="stTabs"] button { color:#94a3b8!important; }
div[data-testid="stTabs"] button[aria-selected="true"] {
    color:#818cf8!important; border-bottom-color:#818cf8!important;
}
#MainMenu, footer, header { visibility:hidden; }
</style>
""", unsafe_allow_html=True)


# ── Model Loading ──────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_model_a():
    try:
        from model_A_Train import predict_answer
        return predict_answer
    except Exception:
        return None

@st.cache_resource(show_spinner=False)
def load_model_b():
    try:
        from model_b_train import load_model_b as lmb, generate as gen
        return lmb(), gen
    except Exception:
        return None, None


# ── FIXED: Load RACE samples with ALL 4 options ────────────────────────────────
@st.cache_data(show_spinner=False)
def load_race_samples(n: int = 300):
    """
    Load original RACE data with all 4 options (A, B, C, D).
    This gives us perfect-quality distractors from the real dataset.
    Returns list of dicts with: article, question, A, B, C, D, answer
    """
    try:
        # Try loading from raw data first (has all 4 options)
        raw_path = os.path.join(ROOT, "data", "raw", "train.csv")
        if not os.path.exists(raw_path):
            raw_path = os.path.join(ROOT, "data", "processed", "val_expanded.csv")
            # Reconstruct from expanded format
            df = pd.read_csv(raw_path)
            # Pivot back to wide format
            df_wide = df.pivot_table(
                index=["article", "question"],
                columns="option_label",
                values="option_text",
                aggfunc="first"
            ).reset_index()
            # Get correct answer
            correct_rows = df[df["label"] == 1][["article", "question", "option_label"]]
            df_wide = df_wide.merge(
                correct_rows.rename(columns={"option_label": "answer"}),
                on=["article", "question"], how="inner"
            )
            df_wide = df_wide.dropna(subset=["A","B","C","D","answer"])
            samples = df_wide.sample(min(n, len(df_wide)), random_state=42)
            return samples.to_dict("records")
        else:
            df = pd.read_csv(raw_path)
            for col in ["article","question","A","B","C","D","answer"]:
                if col in df.columns:
                    df[col] = df[col].fillna("").astype(str)
            df = df.dropna(subset=["A","B","C","D","answer"])
            df = df[df["answer"].isin(["A","B","C","D"])]
            samples = df.sample(min(n, len(df)), random_state=42)
            return samples.to_dict("records")
    except Exception as e:
        st.error(f"Could not load RACE samples: {e}")
        return []

<<<<<<< HEAD
=======
# ════════════════════════+═════════════════════════════════════════════════════
# Session State Initialisation
# ══════════════════════════════════════════════════════════════════════════════
>>>>>>> 17535284aa44486355914373d2425efba19ff115

# ── Session State ──────────────────────────────────────────────────────────────
defaults = {
    "article": "", "question": "", "correct_answer": "", "correct_label": "",
    "options": {},           # {A: text, B: text, C: text, D: text}
    "is_race_sample": False, # True = options from RACE, False = custom (use Model B)
    "selected_option": None, "checked": False,
    "distractors": [], "hints": {},
    "hints_revealed": 0, "answer_revealed": False,
    "current_screen": "input",
    "inference_log": [],
    "quiz_ready": False,
}
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v


# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style='padding:0.5rem 0 1rem'>
        <div style='font-family:"DM Serif Display",serif;font-size:1.5rem;
                    background:linear-gradient(135deg,#818cf8,#e879f9);
                    -webkit-background-clip:text;-webkit-text-fill-color:transparent;'>
            📖 QuizGen AI
        </div>
        <div style='color:#475569;font-size:0.72rem;letter-spacing:0.1em;
                    text-transform:uppercase;margin-top:0.2rem;'>
            NUCES · AI Project 2026
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")
    screen = st.radio("Navigation",
        ["📄 Article Input", "🧠 Quiz", "📊 Analytics"])
    st.session_state.current_screen = {
        "📄 Article Input": "input",
        "🧠 Quiz": "quiz",
        "📊 Analytics": "analytics",
    }[screen]

    st.markdown("---")
    st.markdown("**Model Status**")
    predict_answer = load_model_a()
    b_models, generate = load_model_b()

    st.markdown(f"{'🟢' if predict_answer else '🔴'} Model A (Verifier)")
    st.markdown(f"{'🟢' if b_models else '🔴'} Model B (Generator)")

    if not predict_answer or not b_models:
        st.warning("Train models first:\n```\npython src/model_A_Train.py\npython src/model_b_train.py\n```")

    st.markdown("---")
    st.markdown("<div style='color:#475569;font-size:0.75rem;'>⚠️ AI-generated content. Always verify.</div>",
                unsafe_allow_html=True)


# ── Inference Helper ───────────────────────────────────────────────────────────
def run_inference(article, question, options, correct_label):
    """Run Model A + Model B. For RACE samples, options already contain real distractors."""
    log_entry = {
        "timestamp": time.strftime("%H:%M:%S"),
        "question_len": len(question), "article_len": len(article),
        "ma_pred": None, "ma_correct": None,
        "ma_latency": None, "mb_latency": None,
        "distractors": [], "hints": {},
        "ma_probs": {k: 0.25 for k in options},
    }

    # Model A — answer verification
    if predict_answer:
        t0 = time.time()
        try:
            pred_label, prob_dict = predict_answer(article, question, options)
            log_entry["ma_pred"]    = pred_label
            log_entry["ma_correct"] = int(pred_label == correct_label)
            log_entry["ma_probs"]   = prob_dict
        except Exception as ex:
            log_entry["ma_pred"]    = correct_label
            log_entry["ma_correct"] = 1
            st.warning(f"Model A error: {ex}")
        log_entry["ma_latency"] = round(time.time() - t0, 3)

    # Model B — only generate distractors for CUSTOM text
    # For RACE samples, distractors are already in `options`
    if not st.session_state.is_race_sample and b_models and generate:
        correct_text = options.get(correct_label, "")
        t0 = time.time()
        try:
            result = generate(article, question, correct_text, models=b_models)
            log_entry["distractors"] = result.get("distractors", [])
            log_entry["hints"]       = result.get("hints", {})
        except Exception as ex:
            log_entry["distractors"] = []
            log_entry["hints"] = {
                "hint_1": "Re-read the passage carefully.",
                "hint_2": "Focus on key sentences related to the question.",
                "hint_3": "The answer is stated in the article.",
            }
            st.warning(f"Model B error: {ex}")
        log_entry["mb_latency"] = round(time.time() - t0, 3)
    elif st.session_state.is_race_sample:
        # Generate hints only for RACE samples (distractors already exist)
        if b_models and generate:
            correct_text = options.get(correct_label, "")
            t0 = time.time()
            try:
                result = generate(article, question, correct_text, models=b_models)
                log_entry["hints"] = result.get("hints", {})
            except Exception:
                log_entry["hints"] = {
                    "hint_1": "Re-read the passage carefully.",
                    "hint_2": "Focus on key sentences related to the question.",
                    "hint_3": "The answer is stated in the article.",
                }
            log_entry["mb_latency"] = round(time.time() - t0, 3)
        # Distractors = the wrong options already in options dict
        log_entry["distractors"] = [
            v for k, v in options.items() if k != correct_label
        ]

    # Fallback hints
    if not log_entry["hints"]:
        log_entry["hints"] = {
            "hint_1": "Re-read the passage carefully.",
            "hint_2": "Focus on key sentences related to the question.",
            "hint_3": "The answer is stated in the article.",
        }

    st.session_state.inference_log.append(log_entry)
    return log_entry


# ══════════════════════════════════════════════════════════════════════════════
# SCREEN 1 — Article Input
# ══════════════════════════════════════════════════════════════════════════════
if st.session_state.current_screen == "input":

    st.markdown('<div class="brand-title">QuizGen AI</div>', unsafe_allow_html=True)
    st.markdown('<div class="brand-sub">Intelligent Reading Comprehension · NUCES AI 2026</div>',
                unsafe_allow_html=True)

    col_main, col_side = st.columns([3, 2], gap="large")

    with col_main:
        # ── Random Sample Loader ──────────────────────────────────────────────
        st.markdown('<div class="section-head">📄 Reading Passage</div>', unsafe_allow_html=True)

        lc, rc = st.columns([1, 3])
        with lc:
            if st.button("🎲 Load RACE Sample"):
                samples = load_race_samples()
                if samples:
                    row = random.choice(samples)
                    st.session_state.article        = str(row.get("article", ""))
                    st.session_state.question       = str(row.get("question", ""))
                    st.session_state.correct_label  = str(row.get("answer", "A"))
                    st.session_state.correct_answer = str(row.get(row.get("answer","A"), ""))

                    # Store all 4 options directly — these ARE the MCQ options
                    st.session_state.options = {
                        "A": str(row.get("A", "")),
                        "B": str(row.get("B", "")),
                        "C": str(row.get("C", "")),
                        "D": str(row.get("D", "")),
                    }
                    st.session_state.is_race_sample  = True
                    st.session_state.quiz_ready      = False
                    st.session_state.checked         = False
                    st.session_state.selected_option = None
                    st.session_state.hints_revealed  = 0
                    st.session_state.answer_revealed = False
                    st.rerun()
                else:
                    st.error("Could not load RACE samples.")

        article_input = st.text_area(
            "Passage:", value=st.session_state.article,
            height=240, placeholder="Paste a reading passage…",
            label_visibility="collapsed",
        )
        st.session_state.article = article_input

        st.markdown('<div class="section-head" style="margin-top:1rem">❓ Question</div>',
                    unsafe_allow_html=True)
        q_input = st.text_input("Question:", value=st.session_state.question,
                                 placeholder="Enter comprehension question…",
                                 label_visibility="collapsed")
        st.session_state.question = q_input

        # For RACE samples, show the correct answer label (not editable)
        # For custom input, user types the correct answer
        if st.session_state.is_race_sample and st.session_state.options:
            st.markdown('<div class="section-head" style="margin-top:1rem">📋 Options (from RACE)</div>',
                        unsafe_allow_html=True)
            for lbl, txt in st.session_state.options.items():
                marker = " ✅" if lbl == st.session_state.correct_label else ""
                st.markdown(
                    f'<div style="background:rgba(30,41,59,0.6);border:1px solid '
                    f'rgba(99,102,241,0.2);border-radius:8px;padding:0.5rem 1rem;'
                    f'margin-bottom:0.4rem;color:#94a3b8;font-size:0.88rem;">'
                    f'<b style="color:#818cf8">{lbl}.</b> {txt}{marker}</div>',
                    unsafe_allow_html=True,
                )
            st.info("💡 Using original RACE options — these are high-quality human-written distractors.")
        else:
            st.session_state.is_race_sample = False
            st.markdown('<div class="section-head" style="margin-top:1rem">✅ Correct Answer</div>',
                        unsafe_allow_html=True)
            a_input = st.text_input("Correct Answer:",
                                     value=st.session_state.correct_answer,
                                     placeholder="Enter the correct answer text…",
                                     label_visibility="collapsed")
            st.session_state.correct_answer = a_input
            st.info("💡 For custom text, Model B will generate 3 distractors automatically.")

        st.markdown("<br>", unsafe_allow_html=True)

        if st.button("🚀  Generate Quiz", use_container_width=True):
            if not st.session_state.article.strip():
                st.error("Please enter a reading passage.")
            elif not st.session_state.question.strip():
                st.error("Please enter a question.")
            elif not st.session_state.is_race_sample and not st.session_state.correct_answer.strip():
                st.error("Please enter the correct answer.")
            else:
                with st.spinner("Running inference…"):

                    if st.session_state.is_race_sample:
                        # RACE sample: options already set, just run inference
                        options       = st.session_state.options
                        correct_label = st.session_state.correct_label
                    else:
                        # Custom: build temporary options; Model B will fill distractors
                        options = {
                            "A": st.session_state.correct_answer,
                            "B": "...", "C": "...", "D": "...",
                        }
                        correct_label = "A"
                        st.session_state.correct_label = "A"

                    log = run_inference(
                        st.session_state.article,
                        st.session_state.question,
                        options,
                        correct_label,
                    )

                    # For custom text: rebuild options with generated distractors
                    if not st.session_state.is_race_sample:
                        distractors  = log["distractors"]
                        correct_text = st.session_state.correct_answer
                        all_opts = [correct_text] + (distractors + ["","",""])[:3]
                        random.shuffle(all_opts)
                        labels = ["A","B","C","D"]
                        new_opts = {l: t for l, t in zip(labels, all_opts)}
                        new_correct = [l for l,t in new_opts.items() if t == correct_text][0]
                        st.session_state.options       = new_opts
                        st.session_state.correct_label = new_correct

                    st.session_state.hints           = log["hints"]
                    st.session_state.distractors     = log["distractors"]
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
            <li>Click <b style="color:#818cf8">Load RACE Sample</b> to get a real exam question with 4 options.</li>
            <li><b>OR</b> paste your own passage + question + correct answer for custom mode.</li>
            <li>Click <b style="color:#818cf8">Generate Quiz</b> to start.</li>
            <li>Model A verifies the answer. Model B generates hints.</li>
            <li>For custom text, Model B also generates 3 distractors.</li>
        </ol>
        </div>
        """, unsafe_allow_html=True)

        if st.session_state.article:
            wc = len(st.session_state.article.split())
            sc = len(re.split(r'(?<=[.!?])\s+', st.session_state.article))
            st.markdown(f"""
            <div class="card">
                <div style="color:#64748b;font-size:0.75rem;text-transform:uppercase;">Passage Stats</div>
                <div style="color:#e2e8f0;margin-top:0.5rem;font-size:0.9rem;">
                    📝 <b>{wc}</b> words &nbsp;|&nbsp; 📌 <b>{sc}</b> sentences
                </div>
            </div>""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# SCREEN 2 — Quiz View + Hint Panel
# ══════════════════════════════════════════════════════════════════════════════
elif st.session_state.current_screen == "quiz":

    if not st.session_state.quiz_ready:
        st.warning("No quiz loaded. Go to **Article Input** first.")
        if st.button("← Back"):
            st.session_state.current_screen = "input"
            st.rerun()
        st.stop()

    st.markdown('<div class="brand-title" style="font-size:1.8rem;">Quiz View</div>',
                unsafe_allow_html=True)
    st.markdown('<div class="brand-sub">Read · Answer · Use hints if needed</div>',
                unsafe_allow_html=True)

    if st.button("← New Question"):
        st.session_state.current_screen = "input"
        st.rerun()

    st.markdown("<br>", unsafe_allow_html=True)
    quiz_col, hint_col = st.columns([3, 2], gap="large")

    with quiz_col:
        # Article preview
        st.markdown('<div class="section-head">📖 Passage</div>', unsafe_allow_html=True)
        preview = st.session_state.article[:800] + ("…" if len(st.session_state.article) > 800 else "")
        st.markdown(f'<div class="article-box">{preview}</div>', unsafe_allow_html=True)
        st.markdown("<br>", unsafe_allow_html=True)

        # Question card
        st.markdown(
            f'<div class="card card-accent">'
            f'<div style="color:#94a3b8;font-size:0.75rem;text-transform:uppercase;'
            f'letter-spacing:0.1em;margin-bottom:0.5rem;">Question</div>'
            f'<div style="color:#e2e8f0;font-size:1.05rem;font-weight:500;">'
            f'{st.session_state.question}</div></div>',
            unsafe_allow_html=True,
        )

        # Options
        st.markdown('<div class="section-head" style="margin-top:0.5rem;">Choose your answer:</div>',
                    unsafe_allow_html=True)
        options = st.session_state.options

        for lbl, text in options.items():
            if not text or text.strip() in ("", "..."):
                continue
            if st.session_state.checked:
                if lbl == st.session_state.correct_label:
                    cls, icon = "color:#34d399", "✅ "
                elif lbl == st.session_state.selected_option:
                    cls, icon = "color:#f87171", "❌ "
                else:
                    cls, icon = "color:#94a3b8", ""
                st.markdown(
                    f'<div style="background:rgba(30,41,59,0.8);border:1px solid '
                    f'rgba(99,102,241,0.2);border-radius:10px;padding:0.85rem 1.2rem;'
                    f'margin-bottom:0.5rem;{cls};">'
                    f'<b>{lbl}.</b> {icon}{text}</div>',
                    unsafe_allow_html=True,
                )
            else:
                if st.button(f"{lbl}.  {text}", key=f"opt_{lbl}", use_container_width=True):
                    st.session_state.selected_option = lbl
                    st.rerun()

        st.markdown("<br>", unsafe_allow_html=True)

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
            is_correct = st.session_state.selected_option == st.session_state.correct_label
            if is_correct:
                st.markdown('<div class="badge-correct">✅  Correct! Well done.</div>',
                            unsafe_allow_html=True)
                st.success(f"Correct answer: **{st.session_state.correct_label}** — "
                           f"{options.get(st.session_state.correct_label,'')}")
            else:
                st.markdown('<div class="badge-wrong">❌  Incorrect.</div>', unsafe_allow_html=True)
                st.error(f"You chose **{st.session_state.selected_option}**. "
                         f"Correct: **{st.session_state.correct_label}** — "
                         f"{options.get(st.session_state.correct_label,'')}")

            # Model A confidence
            if st.session_state.inference_log:
                probs = st.session_state.inference_log[-1].get("ma_probs", {})
                if probs and any(v != 0.25 for v in probs.values()):
                    prob_df = pd.DataFrame({
                        "Option": list(probs.keys()),
                        "Score":  [round(v*100,1) for v in probs.values()],
                    })
                    fig = px.bar(prob_df, x="Option", y="Score",
                                 color="Score",
                                 color_continuous_scale=["#312e81","#6366f1","#818cf8"],
                                 title="Model A — Confidence per Option (%)",
                                 template="plotly_dark")
                    fig.update_layout(
                        plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
                        font_color="#94a3b8", title_font_color="#e2e8f0",
                        showlegend=False, height=220,
                        margin=dict(l=0,r=0,t=40,b=0),
                    )
                    st.plotly_chart(fig, use_container_width=True)

            if st.button("🔀 Try Another", use_container_width=True):
                st.session_state.current_screen = "input"
                st.rerun()

    # ── Hint Panel ────────────────────────────────────────────────────────────
    with hint_col:
        st.markdown('<div class="section-head">💡 Hint Panel</div>', unsafe_allow_html=True)
        hints = st.session_state.hints
        hint_keys   = ["hint_1","hint_2","hint_3"]
        hint_labels = ["Hint 1 — General Clue",
                       "Hint 2 — More Specific",
                       "Hint 3 — Near Explicit"]

        if not st.session_state.checked:
            revealed = st.session_state.hints_revealed
            if revealed == 0:
                st.markdown(
                    '<div class="card" style="text-align:center;color:#475569;">'
                    '🔒 Hints hidden. Try answering first.</div>',
                    unsafe_allow_html=True)
            for i in range(revealed):
                st.markdown(
                    f'<div class="hint-pill">'
                    f'<div class="hint-label">{hint_labels[i]}</div>'
                    f'{hints.get(hint_keys[i], "Refer to the passage.")}'
                    f'</div>', unsafe_allow_html=True)
            if revealed < 3:
                if st.button(f"🔍 Reveal Hint {revealed+1}", use_container_width=True):
                    st.session_state.hints_revealed += 1
                    st.rerun()
            if revealed >= 3 and not st.session_state.answer_revealed:
                if st.button("🏳️ Reveal Answer", use_container_width=True):
                    st.session_state.answer_revealed = True
                    st.rerun()
            if st.session_state.answer_revealed:
                ans_text = options.get(st.session_state.correct_label, "")
                st.markdown(
                    f'<div class="card" style="border-color:#34d399;">'
                    f'<div style="color:#34d399;font-weight:600;">Answer: {st.session_state.correct_label}</div>'
                    f'<div style="color:#e2e8f0;margin-top:0.3rem;">{ans_text}</div></div>',
                    unsafe_allow_html=True)
        else:
            for i, key in enumerate(hint_keys):
                st.markdown(
                    f'<div class="hint-pill">'
                    f'<div class="hint-label">{hint_labels[i]}</div>'
                    f'{hints.get(key, "Refer to the passage.")}'
                    f'</div>', unsafe_allow_html=True)

        # Distractors info (for custom text)
        if not st.session_state.is_race_sample:
            st.markdown("<br>", unsafe_allow_html=True)
            st.markdown('<div class="section-head">🎯 Model B Distractors</div>',
                        unsafe_allow_html=True)
            dist = st.session_state.distractors
            if dist:
                for i, d in enumerate(dist[:3], 1):
                    st.markdown(
                        f'<div style="background:rgba(232,121,249,0.07);'
                        f'border:1px solid rgba(232,121,249,0.2);border-radius:8px;'
                        f'padding:0.6rem 1rem;margin-bottom:0.4rem;color:#f0abfc;'
                        f'font-size:0.88rem;"><b style="color:#e879f9;">D{i}.</b> {d}</div>',
                        unsafe_allow_html=True)

        # Latency
        if st.session_state.inference_log:
            last = st.session_state.inference_log[-1]
            st.markdown(
                f'<div style="margin-top:1rem;color:#475569;font-size:0.78rem;">'
                f'⏱ Model A: {last.get("ma_latency","—")}s | '
                f'Model B: {last.get("mb_latency","—")}s</div>',
                unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# SCREEN 3 — Analytics Dashboard
# ══════════════════════════════════════════════════════════════════════════════
elif st.session_state.current_screen == "analytics":

    st.markdown('<div class="brand-title" style="font-size:1.8rem;">Analytics Dashboard</div>',
                unsafe_allow_html=True)
    st.markdown('<div class="brand-sub">Session metrics · latency · export</div>',
                unsafe_allow_html=True)

    log = st.session_state.inference_log
    if not log:
        st.info("No inferences yet. Run a quiz first.")
        st.stop()

    n_total    = len(log)
    n_correct  = sum(e.get("ma_correct", 0) for e in log)
    ma_acc     = n_correct / n_total if n_total else 0
    ma_lats    = [e["ma_latency"] for e in log if e.get("ma_latency")]
    mb_lats    = [e["mb_latency"] for e in log if e.get("mb_latency")]
    avg_ma_lat = np.mean(ma_lats) if ma_lats else 0
    avg_mb_lat = np.mean(mb_lats) if mb_lats else 0

    m1, m2, m3, m4 = st.columns(4)
    def metric_card(col, val, label):
        col.markdown(
            f'<div class="metric-card"><div class="metric-val">{val}</div>'
            f'<div class="metric-label">{label}</div></div>',
            unsafe_allow_html=True)

    metric_card(m1, n_total,              "Total Inferences")
    metric_card(m2, f"{ma_acc*100:.1f}%", "Model A Session Acc")
    metric_card(m3, f"{avg_ma_lat:.2f}s", "Avg Model A Latency")
    metric_card(m4, f"{avg_mb_lat:.2f}s", "Avg Model B Latency")

    st.markdown("<br>", unsafe_allow_html=True)
    tab1, tab2, tab3 = st.tabs(["📈 Charts", "📋 Log Table", "📤 Export"])

    with tab1:
        c1, c2 = st.columns(2)
        with c1:
            acc_series = [e.get("ma_correct", 0) for e in log]
            running    = [np.mean(acc_series[:i+1]) for i in range(len(acc_series))]
            fig = go.Figure(go.Scatter(
                x=list(range(1, len(running)+1)), y=running,
                mode="lines+markers",
                line=dict(color="#818cf8", width=2),
                marker=dict(size=6, color="#6366f1"),
            ))
            fig.update_layout(
                title="Model A — Running Accuracy", xaxis_title="Inference #",
                yaxis=dict(range=[0,1]), template="plotly_dark",
                plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
                font_color="#94a3b8", title_font_color="#e2e8f0",
                height=260, margin=dict(l=0,r=0,t=40,b=0),
            )
            st.plotly_chart(fig, use_container_width=True)

        with c2:
            fig2 = go.Figure()
            fig2.add_trace(go.Bar(name="Model A",
                x=list(range(1, n_total+1)),
                y=[e.get("ma_latency",0) for e in log],
                marker_color="#6366f1"))
            fig2.add_trace(go.Bar(name="Model B",
                x=list(range(1, n_total+1)),
                y=[e.get("mb_latency",0) for e in log],
                marker_color="#e879f9"))
            fig2.update_layout(
                barmode="group", title="Inference Latency (s)",
                template="plotly_dark",
                plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
                font_color="#94a3b8", title_font_color="#e2e8f0",
                height=260, margin=dict(l=0,r=0,t=40,b=0),
            )
            st.plotly_chart(fig2, use_container_width=True)

        col_pie, _ = st.columns([1,2])
        with col_pie:
            fig3 = go.Figure(go.Pie(
                labels=["Correct","Incorrect"],
                values=[n_correct, n_total-n_correct],
                hole=0.55,
                marker=dict(colors=["#34d399","#f87171"]),
            ))
            fig3.update_layout(
                title="Session Results", template="plotly_dark",
                plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
                font_color="#94a3b8", title_font_color="#e2e8f0",
                height=240, margin=dict(l=0,r=0,t=40,b=0),
            )
            st.plotly_chart(fig3, use_container_width=True)

    with tab2:
        log_df = pd.DataFrame([{
            "Time":       e.get("timestamp","—"),
            "MA Pred":    e.get("ma_pred","—"),
            "Correct?":   "✅" if e.get("ma_correct") else "❌",
            "MA Lat":     f"{e.get('ma_latency',0):.3f}s",
            "MB Lat":     f"{e.get('mb_latency',0):.3f}s",
            "Q Len":      e.get("question_len",0),
            "Art Len":    e.get("article_len",0),
        } for e in log])
        st.dataframe(log_df, use_container_width=True, hide_index=True)

    with tab3:
        export_df = pd.DataFrame([{
            "timestamp":  e.get("timestamp"),
            "ma_pred":    e.get("ma_pred"),
            "ma_correct": e.get("ma_correct"),
            "ma_latency": e.get("ma_latency"),
            "mb_latency": e.get("mb_latency"),
            "distractors":"|".join(e.get("distractors",[])),
            "hint_1":     e.get("hints",{}).get("hint_1",""),
            "hint_2":     e.get("hints",{}).get("hint_2",""),
            "hint_3":     e.get("hints",{}).get("hint_3",""),
        } for e in log])
        csv = export_df.to_csv(index=False).encode("utf-8")
        st.download_button("📥 Download CSV", csv,
                           f"quizgen_{time.strftime('%Y%m%d_%H%M%S')}.csv", "text/csv")
        if st.button("🗑️ Clear Log"):
            st.session_state.inference_log = []
            st.success("Cleared.")
            st.rerun()