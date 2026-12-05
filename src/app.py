import gradio as gr
from recommender import recommend, MOVIE_COUNT, LATEST_YEAR

EXAMPLES = [
    "Something feel-good for tonight",
    "Highly rated horror from the 2010s",
    "Funny action movie",
    "Best sci-fi from the 90s",
    "A mind-bending thriller with a twist ending",
]


def chat(message, history):
    answer, movies = recommend(message)
    return answer


demo = gr.ChatInterface(
    fn=chat,
    title="🎬 Movie Night Picker",
    description=(
        f"Tell me what you're in the mood for and I'll suggest movies, with where to watch them in Malaysia. "
        f"Covers {MOVIE_COUNT:,} English films up to {LATEST_YEAR}. "
        "Movie data from TMDB; streaming data from JustWatch."
    ),
    examples=EXAMPLES,
)

if __name__ == "__main__":
    demo.launch()