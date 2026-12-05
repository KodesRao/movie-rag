"""Upload the built ChromaDB index to a free Hugging Face *dataset* repo.

GitHub refuses files over 100 MB, and chroma.sqlite3 is bigger than that.
Hugging Face model and dataset repos are still free and handle large files,
so the index lives there and the app downloads it on startup.
"""

# ---------- Block 1: Tools ----------
import os
from pathlib import Path

from dotenv import load_dotenv
from huggingface_hub import HfApi

# ---------- Block 2: Settings ----------
ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")
INDEX_REPO = os.getenv("HF_INDEX_REPO")      # e.g. "your-hf-username/movie-night-picker-index"
DB_PATH = ROOT / "chroma_db"

# ---------- Block 3: Create the dataset repo and upload the folder ----------
api = HfApi(token=os.getenv("HF_TOKEN"))
api.create_repo(INDEX_REPO, repo_type="dataset", exist_ok=True)
print("Dataset repo ready:", INDEX_REPO)

api.upload_folder(folder_path=DB_PATH, repo_id=INDEX_REPO, repo_type="dataset",
                  commit_message="Upload ChromaDB movie index")
print("Done! See: https://huggingface.co/datasets/" + INDEX_REPO)