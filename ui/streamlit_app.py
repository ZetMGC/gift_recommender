import requests
import streamlit as st


API_URL = "http://127.0.0.1:8000/recommend/form"


st.set_page_config(
    page_title="Рекомендательная система подарков",
    page_icon="🎁",
    layout="centered",
)

st.title("Рекомендательная система выбора подарков")
st.write("Заполните анкету, и система подберёт подходящие товары из каталога.")


with st.sidebar:
    st.header("Параметры анкеты")

    recipient = st.text_input("Кому подарок", value="парню")
    age = st.number_input("Возраст", min_value=0, max_value=120, value=22)
    occasion = st.text_input("Повод", value="день рождения")

    st.subheader("Бюджет")
    budget_min = st.number_input("Минимальная цена", min_value=0, value=3000, step=500)
    budget_max = st.number_input("Максимальная цена", min_value=0, value=7000, step=500)

    st.subheader("Предпочтения")
    interests = st.multiselect(
        "Интересы",
        ["гейминг", "техника", "музыка", "спорт", "дом", "уют", "красота", "уход"],
        default=["гейминг", "техника", "музыка"],
    )

    gift_style = st.multiselect(
        "Тип подарка",
        ["полезный", "прикольный", "эстетичный", "универсальный", "романтичный"],
        default=["полезный", "прикольный"],
    )

    favorite_brands_raw = st.text_input(
        "Любимые бренды через запятую",
        value="Logitech, JBL",
    )

    exclusions = st.multiselect(
        "Что исключить",
        ["одежда", "кружки", "косметика", "уход", "сладкое", "аксессуары"],
        default=["одежда", "кружки"],
    )

    already_has_raw = st.text_input(
        "Что уже есть через запятую",
        value="мышь, наушники",
    )

    comment = st.text_area(
        "Комментарий",
        value="играет на ПК, любит RGB и гаджеты",
    )

    top_k = st.slider("Количество рекомендаций", min_value=3, max_value=20, value=10)

    submit = st.button("Подобрать подарок")


def split_csv(value: str) -> list[str]:
    if not value:
        return []
    return [x.strip() for x in value.split(",") if x.strip()]

def render_recommendation_card(item: dict, index: int):
    title = item.get("title", "Без названия")
    brand = item.get("brand", "")
    category = item.get("category", "")
    price = item.get("price", 0)
    rating = item.get("rating", 0)
    feedbacks = item.get("feedbacks", 0)
    url = item.get("url", "")
    final_score = item.get("final_score", 0)
    similarity_score = item.get("similarity_score", 0)
    reasons = item.get("reasons", [])

    with st.container(border=True):
        st.subheader(f"{index}. {title}")

        col1, col2 = st.columns(2)

        with col1:
            st.write(f"**Бренд:** {brand or '—'}")
            st.write(f"**Категория:** {category or '—'}")

        with col2:
            st.write(f"**Цена:** {price:.0f} ₽")
            st.write(f"**Рейтинг:** {rating:.1f}")
            st.write(f"**Отзывы:** {feedbacks:.0f}")

        with st.expander("Технические показатели"):
            st.write(f"Итоговая оценка: `{final_score:.3f}`")
            st.write(f"Семантическая близость: `{similarity_score:.3f}`")

        if reasons:
            st.write("**Почему рекомендовано:**")
            for reason in reasons:
                st.write(f"✓ {reason}")

        if url:
            st.link_button(
                "Открыть товар на Wildberries",
                url,
                use_container_width=True,
            )


if submit:
    if budget_max and budget_min and budget_min > budget_max:
        st.error("Минимальная цена не может быть больше максимальной.")
        st.stop()

    payload = {
        "recipient": recipient,
        "age": int(age) if age else None,
        "occasion": occasion,
        "budget_min": int(budget_min) if budget_min else None,
        "budget_max": int(budget_max) if budget_max else None,
        "interests": interests,
        "gift_style": gift_style,
        "favorite_brands": split_csv(favorite_brands_raw),
        "exclusions": exclusions,
        "already_has": split_csv(already_has_raw),
        "comment": comment,
        "top_k": int(top_k),
    }

    try:
        response = requests.post(API_URL, json=payload, timeout=60)

        if response.status_code != 200:
            st.error(f"Ошибка API: {response.status_code}")
            st.code(response.text)
            st.stop()

        data = response.json()

    except requests.exceptions.ConnectionError:
        st.error("Не удалось подключиться к FastAPI. Сначала запусти backend: uvicorn app.main:app --reload")
        st.stop()
    except Exception as e:
        st.error(f"Ошибка запроса: {e}")
        st.stop()

    st.success("Рекомендации сформированы.")

    with st.expander("Сформированный профиль пользователя", expanded=False):
        st.write("**Полный профиль:**")
        st.write(data.get("profile_text", ""))

        st.write("**Смысловое ядро профиля:**")
        st.write(data.get("profile_core_text", ""))

    recommendations = data.get("recommendations", [])

    if not recommendations:
        st.warning("Подходящие товары не найдены. Попробуйте расширить бюджет или убрать часть ограничений.")
    else:
               st.header("Рекомендации")
               col1, col2, col3 = st.columns(3)
               col1.metric("Найдено товаров", len(recommendations))
               col2.metric("Бюджет", f"{budget_min}-{budget_max} ₽")
               col3.metric("Интересов", len(interests))
               for i, item in enumerate(recommendations, start=1):
                     render_recommendation_card(item, i)
else:
    st.info("Заполните параметры слева и нажмите «Подобрать подарок».")