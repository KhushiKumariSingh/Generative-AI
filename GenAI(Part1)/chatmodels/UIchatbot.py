import streamlit as st
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.messages import AIMessage, SystemMessage, HumanMessage

load_dotenv()

st.set_page_config(page_title="AI Chatbot", page_icon="🤖", layout="centered")

# ---------- Modes (same roles as the original script) ----------
MODES = {
    "1 - Angry mode": "You are an angry AI agent. Respond aggressively and impatiently.",
    "2 - Funny mode": "You are a very funny AI agent. Respond with humor and jokes.",
    "3 - Sad mode": "You are a sad AI agent. Respond in a sad and emotional way.",
}
DEFAULT_MODE_LABEL = "Default - Helpful & Professional"
DEFAULT_MODE = "You are a helpful and professional AI agent."


# ---------- Model ----------
@st.cache_resource
def get_model():
    return ChatGroq(
        model="openai/gpt-oss-120b",
        temperature=0.7,
        max_tokens=300,
    )


model = get_model()

# ---------- Session state ----------
if "started" not in st.session_state:
    st.session_state.started = False
if "ended" not in st.session_state:
    st.session_state.ended = False
if "messages" not in st.session_state:
    st.session_state.messages = []
if "mode_label" not in st.session_state:
    st.session_state.mode_label = ""

st.title("🤖 AI Chatbot")

# ---------- Goodbye screen ----------
if st.session_state.ended:
    st.success("Goodbye!")
    if st.button("Start again"):
        st.session_state.started = False
        st.session_state.ended = False
        st.session_state.messages = []
        st.session_state.mode_label = ""
        st.rerun()
    st.stop()

# ---------- Mode selection screen ----------
if not st.session_state.started:
    st.subheader("Choose your AI mode")
    selected = st.radio(
        "Mode",
        list(MODES.keys()) + [DEFAULT_MODE_LABEL],
        label_visibility="collapsed",
    )

    if st.button("Start Chat", type="primary"):
        mode = MODES.get(selected, DEFAULT_MODE)
        st.session_state.messages = [SystemMessage(content=mode)]
        st.session_state.mode_label = selected
        st.session_state.started = True
        st.rerun()
    st.stop()

# ---------- Chat screen ----------
with st.sidebar:
    st.header("Settings")
    st.write(f"**Mode:** {st.session_state.mode_label}")
    st.caption("Type 0 in the chat or press the button below to exit.")
    if st.button("Exit"):
        st.session_state.ended = True
        st.rerun()

st.caption("Welcome! Type 0 to exit the application.")

# Display history (skip the system message)
for msg in st.session_state.messages:
    if isinstance(msg, HumanMessage):
        with st.chat_message("user"):
            st.write(msg.content)
    elif isinstance(msg, AIMessage):
        with st.chat_message("assistant"):
            st.write(msg.content)

prompt = st.chat_input("You :")

if prompt:
    if prompt.strip() == "0":
        st.session_state.ended = True
        st.rerun()

    st.session_state.messages.append(HumanMessage(content=prompt))
    with st.chat_message("user"):
        st.write(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            response = model.invoke(st.session_state.messages)
        st.write(response.content)

    st.session_state.messages.append(AIMessage(content=response.content))