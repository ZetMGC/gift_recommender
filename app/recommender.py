import re
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

from app.config import ITEMS_PATH, MODEL_NAME, EMBEDDINGS_PATH


EXCLUSION_RULES = {
    "одежда": ["футболка", "худи", "свитшот", "кроссовки", "куртка", "рюкзак", "сумка"],
    "кружки": ["кружка", "термокружка"],
    "косметика": ["крем", "сыворотка", "маска", "помада", "шампунь", "парфюм"],
    "уход": ["крем", "сыворотка", "маска", "шампунь", "бальзам"],
    "сладкое": ["шоколад", "конфеты", "печенье", "мармелад"],
    "аксессуары": ["брелок", "чехол", "ремешок", "кошелек"],
}

INTEREST_KEYWORDS = {
    "гейминг": [
        "игров", "клавиатур", "мыш", "геймпад", "rgb", "гарнитур",
        "коврик", "джойстик", "контроллер", "монитор", "микрофон"
    ],
    "техника": ["смарт", "наушник", "колонк", "заряд", "часы", "браслет", "клавиатур", "мыш"],
    "музыка": ["колонк", "наушник", "гарнитур", "микрофон"],
    "спорт": ["кроссов", "фитнес", "браслет", "бутылк", "спортив"],
    "дом": ["плед", "свеч", "диффузор", "лампа", "декор", "ночник"],
    "уют": ["плед", "свеч", "диффузор", "лампа", "декор", "ночник"],
    "красота": ["крем", "сыворот", "маска", "парфюм", "шампунь"],
    "уход": ["крем", "сыворот", "маска", "парфюм", "шампунь"],
}

GIFT_STYLE_KEYWORDS = {
    "полезный": ["умные", "техника", "мышь", "клавиатура", "наушники", "зарядка", "термокружка"],
    "прикольный": ["настольная", "игра", "фигурка", "неон", "подсветка", "пазл"],
    "эстетичный": ["свеча", "арома", "декор", "плед", "диффузор", "лампа"],
    "универсальный": ["наушники", "колонка", "термокружка", "ежедневник"],
    "романтичный": ["свеча", "арома", "плед", "декор", "парфюм"],
}

BANAL_WORDS = ["кружка", "носки", "подарочный набор", "свеча", "статуэтка"]


def normalize_str(value) -> str:
    if value is None:
        return ""
    return str(value).strip()


def normalize_list(value) -> list[str]:
    if value is None:
        return []
    if isinstance(value, list):
        return [normalize_str(x) for x in value if normalize_str(x)]
    if isinstance(value, str):
        return [x.strip() for x in value.split(",") if x.strip()]
    return []


def build_item_text(df: pd.DataFrame) -> pd.Series:
    return (
        df["brand"].fillna("").astype(str)
        + ". "
        + df["category"].fillna("").astype(str)
        + ". "
        + df["title"].fillna("").astype(str)
    ).str.strip()


def load_items() -> pd.DataFrame:
    if not ITEMS_PATH.exists():
        raise FileNotFoundError(f"Не найден файл с товарами: {ITEMS_PATH}")

    df = pd.read_csv(ITEMS_PATH)

    required_cols = ["item_id", "title", "brand", "price", "rating", "feedbacks", "category"]
    missing = [col for col in required_cols if col not in df.columns]

    if missing:
        raise ValueError(f"В items.csv не хватает колонок: {missing}")

    df["price"] = pd.to_numeric(df["price"], errors="coerce").fillna(0)
    df["rating"] = pd.to_numeric(df["rating"], errors="coerce").fillna(0)
    df["feedbacks"] = pd.to_numeric(df["feedbacks"], errors="coerce").fillna(0)
    df["text"] = build_item_text(df)

    return df


def make_profile_text(form: dict) -> str:
    parts = []

    recipient = normalize_str(form.get("recipient"))
    age = form.get("age")
    occasion = normalize_str(form.get("occasion"))
    budget_min = form.get("budget_min")
    budget_max = form.get("budget_max")

    interests = normalize_list(form.get("interests"))
    gift_style = normalize_list(form.get("gift_style"))
    favorite_brands = normalize_list(form.get("favorite_brands"))
    exclusions = normalize_list(form.get("exclusions"))
    already_has = normalize_list(form.get("already_has"))
    comment = normalize_str(form.get("comment"))

    if recipient:
        parts.append(f"подарок {recipient}")
    if age:
        parts.append(f"{age} лет")
    if occasion:
        parts.append(f"на {occasion}")
    if budget_min is not None or budget_max is not None:
        parts.append(f"бюджет {budget_min or ''}-{budget_max or ''}".strip("-"))
    if interests:
        parts.append("интересы: " + ", ".join(interests))
    if gift_style:
        parts.append("тип подарка: " + ", ".join(gift_style))
    if favorite_brands:
        parts.append("любимые бренды: " + ", ".join(favorite_brands))
    if exclusions:
        parts.append("исключить: " + ", ".join(exclusions))
    if already_has:
        parts.append("уже есть: " + ", ".join(already_has))
    if comment:
        parts.append(comment)

    return ", ".join(parts)


def make_profile_core_text(form: dict) -> str:
    parts = []

    interests = normalize_list(form.get("interests"))
    gift_style = normalize_list(form.get("gift_style"))
    favorite_brands = normalize_list(form.get("favorite_brands"))
    comment = normalize_str(form.get("comment"))

    if interests:
        parts.append("интересы: " + ", ".join(interests))
    if gift_style:
        parts.append("тип подарка: " + ", ".join(gift_style))
    if favorite_brands:
        parts.append("любимые бренды: " + ", ".join(favorite_brands))
    if comment:
        parts.append(comment)

    return ", ".join(parts)


def full_text_series(df: pd.DataFrame) -> pd.Series:
    return (
        df["title"].fillna("").astype(str)
        + " "
        + df["category"].fillna("").astype(str)
        + " "
        + df["brand"].fillna("").astype(str)
    ).str.lower()


def fit_price_window(df: pd.DataFrame, budget_min=None, budget_max=None) -> pd.DataFrame:
    result = df.copy()

    if budget_min is not None:
        result = result[result["price"] >= budget_min]
    if budget_max is not None:
        result = result[result["price"] <= budget_max]

    return result


def apply_exclusions(df: pd.DataFrame, exclusions: list[str]) -> pd.DataFrame:
    if not exclusions:
        return df

    result = df.copy()
    text = full_text_series(result)

    banned_terms = set()

    for exc in exclusions:
        exc = exc.lower().strip()
        banned_terms.add(exc)

        for term in EXCLUSION_RULES.get(exc, []):
            banned_terms.add(term.lower())

    mask = pd.Series(True, index=result.index)

    for term in banned_terms:
        if term:
            mask &= ~text.str.contains(re.escape(term), na=False, regex=True)

    return result[mask]


def apply_already_has_filter(df: pd.DataFrame, already_has: list[str]) -> pd.DataFrame:
    if not already_has:
        return df

    result = df.copy()
    text = full_text_series(result)
    mask = pd.Series(True, index=result.index)

    for phrase in already_has:
        phrase = phrase.lower().strip()
        if phrase:
            mask &= ~text.str.contains(re.escape(phrase), na=False, regex=True)

    return result[mask]


def add_basic_features(df: pd.DataFrame) -> pd.DataFrame:
    result = df.copy()

    result["rating_norm"] = result["rating"] / 5.0

    max_feedbacks = max(float(result["feedbacks"].max()), 1.0)
    result["feedbacks_norm"] = result["feedbacks"] / max_feedbacks

    return result


def add_interest_bonus(df: pd.DataFrame, interests: list[str]) -> pd.DataFrame:
    result = df.copy()
    result["interest_bonus"] = 0.0

    text = full_text_series(result)

    for interest in interests:
        interest = interest.lower().strip()
        keywords = INTEREST_KEYWORDS.get(interest, [])

        for kw in keywords:
            result.loc[text.str.contains(re.escape(kw), na=False, regex=True), "interest_bonus"] += 1.0

    max_bonus = max(float(result["interest_bonus"].max()), 1.0)
    result["interest_bonus"] = result["interest_bonus"] / max_bonus

    return result


def add_brand_bonus(df: pd.DataFrame, favorite_brands: list[str]) -> pd.DataFrame:
    result = df.copy()
    result["brand_bonus"] = 0.0

    brands = [x.lower().strip() for x in favorite_brands if x]
    if not brands:
        return result

    brand_series = result["brand"].fillna("").astype(str).str.lower()
    result.loc[brand_series.isin(brands), "brand_bonus"] = 1.0

    return result


def add_style_bonus(df: pd.DataFrame, gift_style: list[str]) -> pd.DataFrame:
    result = df.copy()
    result["style_bonus"] = 0.0

    text = full_text_series(result)

    for style in gift_style:
        style = style.lower().strip()
        keywords = GIFT_STYLE_KEYWORDS.get(style, [])

        for kw in keywords:
            result.loc[text.str.contains(re.escape(kw), na=False, regex=True), "style_bonus"] += 1.0

    max_bonus = max(float(result["style_bonus"].max()), 1.0)
    result["style_bonus"] = result["style_bonus"] / max_bonus

    return result


def add_budget_fit(df: pd.DataFrame, budget_min=None, budget_max=None) -> pd.DataFrame:
    result = df.copy()
    result["budget_fit"] = 0.5

    if budget_min is None and budget_max is None:
        return result

    price = result["price"]

    if budget_min is not None and budget_max is not None:
        center = (budget_min + budget_max) / 2
        half = max((budget_max - budget_min) / 2, 1)
        result["budget_fit"] = 1 - (abs(price - center) / half).clip(upper=1)
    elif budget_max is not None:
        result["budget_fit"] = (price <= budget_max).astype(float)
    elif budget_min is not None:
        result["budget_fit"] = (price >= budget_min).astype(float)

    return result


def add_banal_penalty(df: pd.DataFrame) -> pd.DataFrame:
    result = df.copy()
    result["banal_penalty"] = 0.0

    text = full_text_series(result)

    for word in BANAL_WORDS:
        result.loc[text.str.contains(re.escape(word), na=False, regex=True), "banal_penalty"] = 1.0

    return result


def add_mismatch_penalty(df: pd.DataFrame, recipient: str) -> pd.DataFrame:
    result = df.copy()
    result["mismatch_penalty"] = 0.0

    recipient = normalize_str(recipient).lower()
    if not recipient:
        return result

    text = full_text_series(result)

    if any(x in recipient for x in ["парн", "муж", "друг", "пап"]):
        result.loc[text.str.contains("женск", na=False), "mismatch_penalty"] = 1.0

    if any(x in recipient for x in ["девуш", "жен", "подруг", "мам"]):
        result.loc[text.str.contains("мужск", na=False), "mismatch_penalty"] = 1.0

    return result


def add_context_penalty(df: pd.DataFrame, interests: list[str]) -> pd.DataFrame:
    result = df.copy()
    result["context_penalty"] = 0.0

    interests_lower = [x.lower().strip() for x in interests]
    text = full_text_series(result)

    if "гейминг" in interests_lower:
        weak_gaming_terms = [
            "часы", "браслет", "чай", "кружка", "набор", "свеча",
            "плед", "декор", "уход", "косметика"
        ]

        for term in weak_gaming_terms:
            result.loc[
                text.str.contains(re.escape(term), na=False, regex=True),
                "context_penalty"
            ] = 1.0

    return result


def diversify_top(df: pd.DataFrame, top_k: int, max_per_brand: int = 3, max_per_category: int = 3) -> pd.DataFrame:
    selected = []
    brand_counts = {}
    category_counts = {}

    for _, row in df.iterrows():
        brand = normalize_str(row.get("brand"))
        category = normalize_str(row.get("category"))

        if brand_counts.get(brand, 0) >= max_per_brand:
            continue
        if category_counts.get(category, 0) >= max_per_category:
            continue

        selected.append(row)
        brand_counts[brand] = brand_counts.get(brand, 0) + 1
        category_counts[category] = category_counts.get(category, 0) + 1

        if len(selected) >= top_k:
            break

    if not selected:
        return df.head(top_k)

    return pd.DataFrame(selected)


def build_reasons(row) -> list[str]:
    reasons = []

    if row.get("interest_bonus", 0) > 0:
        reasons.append("имеет тематическое совпадение с интересами")
    if row.get("budget_fit", 0) > 0.6:
        reasons.append("попадает в подходящий бюджет")
    if row.get("brand_bonus", 0) > 0:
        reasons.append("совпадает с предпочитаемым брендом")
    if row.get("style_bonus", 0) > 0:
        reasons.append("соответствует желаемому типу подарка")
    if row.get("rating_norm", 0) >= 0.8:
        reasons.append("имеет высокий рейтинг")

    if not reasons:
        reasons.append("подобран по смысловой близости к анкете")

    return reasons


class GiftRecommender:
    def __init__(self):
        self.df = load_items()
        self.model = SentenceTransformer(MODEL_NAME)

        if not EMBEDDINGS_PATH.exists():
            raise FileNotFoundError(
                f"Не найден файл embeddings: {EMBEDDINGS_PATH}. "
                f"Сначала запусти: python scripts/build_embeddings.py"
            )

        self.item_embeddings = np.load(EMBEDDINGS_PATH)

        if len(self.df) != len(self.item_embeddings):
            raise ValueError(
                "Количество товаров в items.csv не совпадает с количеством embeddings. "
                "Пересобери embeddings командой: python scripts/build_embeddings.py"
            )

    def recommend_by_form(self, form: dict) -> dict:
        top_k = int(form.get("top_k", 10))

        recipient = normalize_str(form.get("recipient"))
        budget_min = form.get("budget_min")
        budget_max = form.get("budget_max")

        interests = normalize_list(form.get("interests"))
        gift_style = normalize_list(form.get("gift_style"))
        favorite_brands = normalize_list(form.get("favorite_brands"))
        exclusions = normalize_list(form.get("exclusions"))
        already_has = normalize_list(form.get("already_has"))

        profile_text = make_profile_text(form)
        profile_core_text = make_profile_core_text(form)

        if not profile_text:
            raise ValueError("Анкета пустая.")

        filtered = self.df.copy()
        filtered = fit_price_window(filtered, budget_min, budget_max)
        filtered = apply_exclusions(filtered, exclusions)
        filtered = apply_already_has_filter(filtered, already_has)

        if filtered.empty:
            return {
                "profile_text": profile_text,
                "profile_core_text": profile_core_text,
                "recommendations": [],
            }

        filtered_indices = filtered.index.to_list()
        filtered_embeddings = self.item_embeddings[filtered_indices]

        query_text = profile_core_text if profile_core_text else profile_text
        query_embedding = self.model.encode([query_text], normalize_embeddings=True)

        scores = cosine_similarity(query_embedding, filtered_embeddings)[0]

        result = filtered.copy()
        result["similarity_score"] = scores

        result = add_basic_features(result)
        result = add_interest_bonus(result, interests)
        result = add_budget_fit(result, budget_min, budget_max)
        result = add_brand_bonus(result, favorite_brands)
        result = add_style_bonus(result, gift_style)
        result = add_banal_penalty(result)
        result = add_mismatch_penalty(result, recipient)
        result = add_context_penalty(result, interests)

        result["final_score"] = (
            0.54 * result["similarity_score"]
            + 0.16 * result["interest_bonus"]
            + 0.08 * result["budget_fit"]
            + 0.08 * result["brand_bonus"]
            + 0.06 * result["style_bonus"]
            + 0.05 * result["rating_norm"]
            + 0.02 * result["feedbacks_norm"]
            - 0.05 * result["banal_penalty"]
            - 0.10 * result["mismatch_penalty"]
            - 0.12 * result["context_penalty"]
        )

        ranked = result.sort_values("final_score", ascending=False)
        ranked = ranked[ranked["final_score"] >= 0.28]
        diversified = diversify_top(
            ranked,
            top_k=top_k,
            max_per_brand=2,
            max_per_category=2,
        )

        recommendations = []

        for _, row in diversified.iterrows():
            item = {
								"item_id": row.get("item_id"),
								"title": normalize_str(row.get("title")),
								"brand": normalize_str(row.get("brand")),
								"category": normalize_str(row.get("category")),
								"price": float(row.get("price", 0)),
								"rating": float(row.get("rating", 0)),
								"feedbacks": float(row.get("feedbacks", 0)),
								"url": normalize_str(row.get("url")),
								"image_url": normalize_str(row.get("image_url")),
                "similarity_score": float(row.get("similarity_score", 0)),
                "final_score": float(row.get("final_score", 0)),
                "reasons": build_reasons(row),
            }
            recommendations.append(item)

        return {
            "profile_text": profile_text,
            "profile_core_text": profile_core_text,
            "recommendations": recommendations,
        }
