import streamlit as st

st.set_page_config(page_title="Movie Night Picker", page_icon="🎬")


@st.cache_resource
def load_engine():
    """Load the RAG engine once, not on every click."""
    import recommender
    return recommender


engine = load_engine()

EXAMPLES = [
    "Something feel-good for tonight",
    "Highly rated horror from the 2010s",
    "Funny action movie",
    "Best sci-fi from the 90s",
]

st.title("🎬 Movie Night Picker")
st.caption(
    f"Tell me what you're in the mood for and I'll suggest movies, with where to watch them in Malaysia. "
    f"Covers {engine.MOVIE_COUNT:,} English films up to {engine.LATEST_YEAR}. "
    "Movie data from TMDB; streaming data from JustWatch."
)

# Chat history lives in session_state, so it survives Streamlit's reruns
if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# Example buttons, shown only before the first question
clicked = None
if not st.session_state.messages:
    cols = st.columns(2)
    for i, example in enumerate(EXAMPLES):
        if cols[i % 2].button(example):
            clicked = example

prompt = st.chat_input("What are you in the mood for?") or clicked

if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.spinner("Finding movies..."):
        answer, movies = engine.recommend(prompt)
    st.session_state.messages.append({"role": "assistant", "content": answer})
    st.rerun()