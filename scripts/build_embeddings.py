from pathlib import Path

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer


MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "app" / "data"

ITEMS_PATH = DATA_DIR / "items.csv"
EMBEDDINGS_PATH = DATA_DIR / "item_embeddings.npy"
INDEX_PATH = DATA_DIR / "items_index.csv"


def build_item_text(df: pd.DataFrame) -> pd.Series:
    return (
        df["brand"].fillna("").astype(str)
        + ". "
        + df["category"].fillna("").astype(str)
        + ". "
        + df["title"].fillna("").astype(str)
    ).str.strip()


def main():
    if not ITEMS_PATH.exists():
        raise FileNotFoundError(f"Не найден файл: {ITEMS_PATH}")

    df = pd.read_csv(ITEMS_PATH)

    required_cols = ["item_id", "title", "brand", "price", "rating", "feedbacks", "category"]
    missing = [col for col in required_cols if col not in df.columns]
    if missing:
        raise ValueError(f"В items.csv не хватает колонок: {missing}")

    df = df.reset_index(drop=True)
    df["text"] = build_item_text(df)

    model = SentenceTransformer(MODEL_NAME)

    embeddings = model.encode(
        df["text"].tolist(),
        show_progress_bar=True,
        normalize_embeddings=True,
    )

    np.save(EMBEDDINGS_PATH, embeddings)

    # Сохраняем индекс, чтобы понимать, что embeddings соответствуют именно этому items.csv
    index_df = df[["item_id", "title", "brand", "category", "price"]].copy()
    index_df.to_csv(INDEX_PATH, index=False)

    print(f"Готово.")
    print(f"Embeddings сохранены: {EMBEDDINGS_PATH}")
    print(f"Index сохранён: {INDEX_PATH}")
    print(f"Размер embeddings: {embeddings.shape}")


if __name__ == "__main__":
    main()