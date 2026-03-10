import os
import streamlit as st
from groq import Groq

# Auto-load .env
_env_path = os.path.join(os.path.dirname(__file__), ".env")
if os.path.exists(_env_path):
    with open(_env_path) as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip())

st.set_page_config(page_title="🧠 AI Reasoning Agent", page_icon="🧠", layout="wide")
st.markdown("# 🧠 AI Reasoning Agent")
st.markdown("Compare a regular response vs a step-by-step reasoning response — powered by Groq")

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("🔑 Configuration")
    groq_key = st.text_input("Groq API Key", type="password",
                              value=os.getenv("GROQ_API_KEY", ""),
                              help="Get your free key at console.groq.com")
    if groq_key:
        os.environ["GROQ_API_KEY"] = groq_key

    fast_model = st.selectbox("Fast Model (Regular)", [
        "llama-3.1-8b-instant",
        "llama-3.3-70b-versatile",
        "gemma2-9b-it",
    ])
    reasoning_model = st.selectbox("Reasoning Model", [
        "qwen/qwen3-32b",
        "meta-llama/llama-4-scout-17b-16e-instruct",
        "llama-3.3-70b-versatile",
    ])

    st.markdown("---")
    st.markdown("### Example Questions")
    examples = [
        "How many 'r's are in the word 'strawberry'?",
        "If a bat and ball cost $1.10 total, and the bat costs $1 more than the ball, how much does the ball cost?",
        "A farmer has 17 sheep. All but 9 die. How many are left?",
        "Is 9677 a prime number?",
        "What is the sum of angles in a pentagon?",
    ]
    for ex in examples:
        if st.button(ex, use_container_width=True, key=ex):
            st.session_state["question"] = ex

# ── Main UI ───────────────────────────────────────────────────────────────────
question = st.text_area(
    "Your Question",
    value=st.session_state.get("question", "How many 'r's are in the word 'strawberry'?"),
    height=100,
    placeholder="Ask anything that requires careful thinking..."
)

if st.button("🚀 Run Both Agents", type="primary", use_container_width=True):
    if not groq_key:
        st.error("Please enter your Groq API key in the sidebar")
    elif not question.strip():
        st.error("Please enter a question")
    else:
        client = Groq(api_key=os.getenv("GROQ_API_KEY"))
        col1, col2 = st.columns(2)

        # ── Regular Agent ──────────────────────────────────────────────────
        with col1:
            st.markdown(f"### ⚡ Regular Agent\n`{fast_model}`")
            with st.spinner("Thinking..."):
                resp = client.chat.completions.create(
                    model=fast_model,
                    messages=[
                        {"role": "system", "content": "You are a helpful assistant. Answer concisely."},
                        {"role": "user", "content": question},
                    ]
                )
                regular_answer = resp.choices[0].message.content
            st.markdown(regular_answer)
            st.caption(f"Tokens: {resp.usage.total_tokens} · Time: {resp.usage.completion_time:.2f}s" if hasattr(resp.usage, 'completion_time') else f"Tokens: {resp.usage.total_tokens}")

        # ── Reasoning Agent ────────────────────────────────────────────────
        with col2:
            st.markdown(f"### 🧠 Reasoning Agent\n`{reasoning_model}`")
            with st.spinner("Reasoning step by step..."):
                resp2 = client.chat.completions.create(
                    model=reasoning_model,
                    messages=[
                        {"role": "system", "content": (
                            "You are a careful reasoning assistant. "
                            "Think through problems step by step before giving your final answer. "
                            "Show your full reasoning process clearly."
                        )},
                        {"role": "user", "content": question},
                    ],
                    reasoning_format="parsed" if "qwen" in reasoning_model else None,
                )

            msg = resp2.choices[0].message

            # Show thinking if available (qwen3 returns reasoning_content)
            thinking = getattr(msg, "reasoning_content", None)
            if thinking:
                with st.expander("💭 Show thinking process", expanded=True):
                    st.markdown(f"```\n{thinking}\n```")

            st.markdown(msg.content)
            st.caption(f"Tokens: {resp2.usage.total_tokens}")
