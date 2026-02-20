from __future__ import annotations

import streamlit as st

from chatbot_engine import SelectiveUnlearningChatbot


st.set_page_config(
    page_title="Selective Unlearning Chatbot",
    page_icon="🧠",
    layout="wide",
)


@st.cache_resource
def get_bot() -> SelectiveUnlearningChatbot:
    return SelectiveUnlearningChatbot()


bot = get_bot()

if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": "Hi! I run fully local with no API key. Ask me anything, teach me, or make me forget specific data.",
        }
    ]

st.markdown(
    """
    <style>
    .stApp {
        background: radial-gradient(circle at top left, #111827 0%, #030712 45%, #000 100%);
        color: #f9fafb;
    }
    .glass {
        background: rgba(17, 24, 39, 0.65);
        border: 1px solid rgba(148, 163, 184, 0.3);
        backdrop-filter: blur(8px);
        padding: 1rem;
        border-radius: 16px;
        margin-bottom: 1rem;
    }
    .pill {
        display: inline-block;
        background: linear-gradient(135deg, #34d399, #22c55e);
        color: #052e16;
        font-weight: 700;
        padding: 0.25rem 0.6rem;
        border-radius: 999px;
        font-size: 0.8rem;
        margin-right: 0.4rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("🧠 Selective Unlearning Chatbot")
st.caption("Inspired by your architecture: UI → data storage → training → unlearning → retrained model")

col1, col2 = st.columns([2.2, 1.2])

with col1:
    st.markdown('<div class="glass">', unsafe_allow_html=True)
    st.subheader("Chat Interface")
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.write(msg["content"])

    prompt = st.chat_input("Type a message...")
    if prompt:
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.write(prompt)

        answer = bot.answer(prompt)
        st.session_state.messages.append({"role": "assistant", "content": answer})
        with st.chat_message("assistant"):
            st.write(answer)
    st.markdown("</div>", unsafe_allow_html=True)

with col2:
    st.markdown('<div class="glass">', unsafe_allow_html=True)
    st.subheader("Teach the Bot")
    with st.form("teach_form", clear_on_submit=True):
        user_id = st.text_input("User ID", value="user_01")
        teach_prompt = st.text_area("User prompt")
        teach_response = st.text_area("Bot response")
        submitted = st.form_submit_button("Save & retrain")

    if submitted:
        if teach_prompt.strip() and teach_response.strip():
            memory_id = bot.add_memory(user_id, teach_prompt, teach_response)
            st.success(f"Saved memory #{memory_id}. Model retrained.")
        else:
            st.warning("Prompt and response are required.")

    st.markdown("<span class='pill'>Local only</span><span class='pill'>No API key</span>", unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown('<div class="glass">', unsafe_allow_html=True)
    st.subheader("Selective Unlearning")
    memories = bot.list_memories()
    if memories:
        labels = {f"#{m.id} [{m.user_id}] {m.prompt[:42]}": m.id for m in memories}
        forget_key = st.selectbox("Forget a specific memory", options=list(labels.keys()))
        if st.button("Unlearn selected memory", type="primary"):
            ok = bot.unlearn_memory(labels[forget_key])
            if ok:
                st.success("Selected memory removed. Retraining complete.")
                st.rerun()
            else:
                st.error("Memory not found.")

        users = sorted({m.user_id for m in memories})
        forget_user = st.selectbox("Forget all memories from user", options=users)
        if st.button("Unlearn user data"):
            count = bot.unlearn_user(forget_user)
            st.success(f"Removed {count} memories from {forget_user}. Retraining complete.")
            st.rerun()
    else:
        st.info("No memories yet. Add training data to begin.")

    st.markdown("</div>", unsafe_allow_html=True)

st.divider()
st.markdown(
    """
    ### How this works
    1. **Store data**: every prompt-response pair is saved to local SQLite.
    2. **Train/fine-tune**: a local cosine matcher indexes prompts.
    3. **Unlearn**: remove one memory or full user data on demand.
    4. **Retrain**: index rebuilds immediately without removed data.
    """
)
