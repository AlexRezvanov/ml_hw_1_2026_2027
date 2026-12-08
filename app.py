import pickle
import re
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
TRAIN_URL = "https://raw.githubusercontent.com/Murcha1990/MLDS_ML_2022/main/Hometasks/HT1/cars_train.csv"

NUM = ["year", "km_driven", "mileage", "engine", "max_power",
       "torque_", "max_torque_rpm"]
CAT = ["name", "fuel", "seller_type", "transmission", "owner", "seats"]
RAW = ["name", "year", "km_driven", "fuel", "seller_type",
       "transmission", "owner", "mileage", "engine", "max_power",
       "torque", "seats"]


def load_model():
    with open(BASE / "model.pickle", "rb") as f:
        data = pickle.load(f)
    model = data["model"]
    features = data["features"]
    if list(model.feature_names_in_) != list(features):
        raise ValueError("Список признаков не соответствует модели.")
    return model, features


def extract_torque(value):
    numbers = re.findall(r"\d+(?:\.\d+)?", str(value).replace(",", ""))
    if not numbers:
        return np.nan, np.nan
    numbers = list(map(float, numbers))
    torque = numbers[0]
    if "kgm" in str(value).lower() and "nm" not in str(value).lower():
        torque *= 9.80665
    return torque, max(numbers)


def numeric_data(df):
    df = df.copy()
    for col in ["mileage", "engine", "max_power"]:
        df[col] = pd.to_numeric(
            df[col].astype("string").str.extract(r"([\d.]+)", expand=False),
            errors="coerce"
        )
    for col in ["year", "km_driven", "seats"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df[["torque_", "max_torque_rpm"]] = pd.DataFrame(
        df["torque"].map(extract_torque).tolist(), index=df.index
    )
    return df


def prepare_features(df, features):
    missing = [col for col in RAW if col not in df.columns]
    if missing:
        raise ValueError("Нет столбцов: " + ", ".join(missing))
    if df.empty:
        raise ValueError("CSV не содержит строк.")
    df = numeric_data(df[RAW])
    if not np.isfinite(df[NUM + ["seats"]].to_numpy(dtype=float)).all():
        raise ValueError("Заполните пропуски и исправьте некорректные числа.")
    df["engine"] = df["engine"].astype(int)
    if (df["seats"] % 1 != 0).any():
        raise ValueError("Количество мест должно быть целым.")
    df["seats"] = df["seats"].astype(int).astype(str)
    df["name"] = df["name"].astype("string").str.split().str[0]

    df[CAT] = df[CAT].apply(lambda col: col.astype("string").str.strip())

    X = pd.get_dummies(df[NUM + CAT], columns=CAT, dtype=int)
    return X.reindex(columns=features, fill_value=0)


def read_eda():
    local = BASE / "cars_train.csv"
    if local.exists():
        return pd.read_csv(local)
    with urlopen(TRAIN_URL, timeout=10) as response:
        return pd.read_csv(response)


def main():
    import streamlit as st
    import altair as alt

    alt.data_transformers.disable_max_rows()

    st.set_page_config(page_title="Прогноз стоимости автомобилей", layout="wide")
    st.title("Прогноз стоимости автомобилей")

    model, features = st.cache_resource(load_model)()
    ridge = model.named_steps["ridge"]

    st.sidebar.write(f"Ridge: alpha = {ridge.alpha:g}")
    st.sidebar.write(f"Количество признаков: {len(features)}")
    page = st.sidebar.radio("Раздел", ["EDA", "Прогноз", "Коэффициенты"])

    if page == "EDA":
        st.header("Исследование данных")
        try:
            try:
                data = st.cache_data(read_eda, ttl=3600)()
            except Exception:
                st.warning("Не удалось загрузить исходный датасет. "
                           "Положите cars_train.csv рядом с app.py.")
                return
            st.caption("Исходная обучающая выборка до удаления дубликатов.")
            missing = [col for col in RAW + ["selling_price"] if col not in data.columns]
            if missing:
                raise ValueError("Нет столбцов: " + ", ".join(missing))
            if data.empty:
                raise ValueError("CSV не содержит строк.")
            df = numeric_data(data)
        except Exception as e:
            st.error(str(e))
            return
        df["selling_price"] = pd.to_numeric(df["selling_price"], errors="coerce")
        a, b = st.columns(2)
        a.metric("Количество автомобилей", len(df))
        b.metric("Медианная стоимость", f'{df["selling_price"].median():,.0f}')

        col = st.selectbox("Распределение признака", ["selling_price"] + NUM)
        hist = alt.Chart(df[[col]].dropna()).mark_bar().encode(
            x=alt.X(f"{col}:Q", bin=alt.Bin(maxbins=35), title=col),
            y=alt.Y("count():Q", title="Количество")
        ).properties(height=280)
        st.altair_chart(hist, use_container_width=True)

        col = st.selectbox("Категориальный признак", ["fuel", "transmission", "owner", "seller_type"])
        st.bar_chart(df[col].value_counts())

        col = st.selectbox("Связь со стоимостью", NUM, index=4)
        chart = alt.Chart(df[[col, "selling_price"]].dropna()).mark_circle(
            size=22, opacity=0.35
        ).encode(x=f"{col}:Q", y="selling_price:Q",
                 tooltip=[col, "selling_price"]).properties(height=300)
        st.altair_chart(chart, use_container_width=True)
        st.dataframe(df[["selling_price"] + NUM].describe().T)

    elif page == "Прогноз":
        st.header("Прогноз по CSV")
        st.write("Загрузите CSV с исходными характеристиками автомобилей, без пропусков. "
                 "Столбец selling_price необязателен.")
        upload = st.file_uploader("Загрузите CSV", type="csv")
        st.caption("Обязательные столбцы: " + ", ".join(RAW))
        if upload is not None:
            try:
                raw = pd.read_csv(upload)
                X = prepare_features(raw, features)
                raw["predicted_price"] = model.predict(X)
                if (raw["predicted_price"] < 0).any():
                    st.warning("Модель выдала отрицательные значения")
                st.dataframe(raw)
                st.download_button("Скачать прогноз",
                                   raw.to_csv(index=False).encode("utf-8"),
                                   "predictions.csv", "text/csv")
            except Exception as e:
                st.error(str(e))

    else:
        st.header("Коэффициенты Ridge")
        coef = pd.DataFrame({"feature": features, "coefficient": ridge.coef_})
        coef["abs"] = coef["coefficient"].abs()
        coef = coef.sort_values("abs", ascending=False)
        top = st.slider("Количество признаков", 5, len(coef), 15)
        chart = alt.Chart(coef.head(top)).mark_bar().encode(
            x=alt.X("coefficient:Q", title="Коэффициент"),
            y=alt.Y("feature:N", sort=alt.SortField(field="abs", order="descending"),
                    title="Признак"),
            tooltip=["feature", "coefficient"]
        ).properties(height=max(300, top * 22))
        st.altair_chart(chart, use_container_width=True)
        st.caption("Коэффициенты относятся к стандартизированным признакам")
        st.dataframe(coef[["feature", "coefficient"]], hide_index=True)


if __name__ == "__main__":
    main()
