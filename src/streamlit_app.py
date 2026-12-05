import streamlit as st

st.set_page_config(page_title="Movie Night Picker", page_icon="🎬", layout="centered")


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
AVATARS = {"user": "🙂", "assistant": "🍿"}
GITHUB_URL = "https://github.com/KodesRao/movie-rag"

# ---------- Sidebar: what this is and how it works ----------
with st.sidebar:
    st.header("🎬 About")
    st.write("An AI movie buddy that recommends films from plain-English requests "
             "and shows where to watch them in Malaysia.")
    st.subheader("How it works")
    st.markdown(
        "1. **Understand:** an LLM turns your request into filters (genre, years, rating)\n"
        "2. **Search:** ChromaDB filters the movies, matches titles by name and plots by meaning\n"
        "3. **Rank:** best matches first, with posters and streaming info from TMDB\n"
        "4. **Answer:** the LLM writes a reply using only the movies it found"
    )
    st.subheader("Built with")
    st.markdown("LlamaIndex · ChromaDB · BGE-small embeddings · ILMU GLM-5.3-flash · Streamlit")
    st.markdown(f"[View the code on GitHub]({GITHUB_URL})")
    st.caption(f"{engine.MOVIE_COUNT:,} English films up to {engine.LATEST_YEAR}. "
               "Movie data from TMDB; streaming data from JustWatch. "
               "This product uses the TMDB API but is not endorsed or certified by TMDB.")


# ---------- Poster cards under an answer ----------
def show_cards(cards):
    if not cards:
        return
    cols = st.columns(len(cards))
    for col, card in zip(cols, cards):
        with col:
            if card["poster"]:
                st.markdown(f'<img src="{card["poster"]}" style="width:100%;border-radius:10px;">',
                            unsafe_allow_html=True)
            st.markdown(f"**{card['title']}** ({card['year']})  \n⭐ {card['rating']}")


# ---------- Header ----------
st.title("🎬 Movie Night Picker")
st.caption("Your AI movie buddy. Tell me your mood, a genre, a decade or a title, "
           "and I'll find something to watch tonight.")

# ---------- Chat history (survives Streamlit's reruns) ----------
if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"], avatar=AVATARS[msg["role"]]):
        st.markdown(msg["content"])
        show_cards(msg.get("cards", []))

# ---------- Example buttons (before the first question) ----------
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
        cards = engine.movie_cards(movies)
        # Only show cards for movies the answer actually mentions
        mentioned = [c for c in cards if f"{c['title']} ({c['year']})" in answer]
    st.session_state.messages.append({"role": "assistant", "content": answer, "cards": mentioned})
    st.rerun()