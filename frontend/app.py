import streamlit as st
import pandas as pd
import requests
import time
import plotly.express as px

# Конфігурація сторінки
st.set_page_config(page_title="Аналіз Тональності Відгуків", layout="wide")

API_URL = "http://127.0.0.1:8000/analyze"

st.title("🎭 Аналіз Емоційної Тональності Відгуків (Укр)")
st.write("Цей додаток підключається до локального FastAPI бекенду для визначення тональності тексту.")

# Розділяємо інтерфейс на дві логічні вкладки
tab1, tab2 = st.tabs(["Одиничний аналіз", "Пакетний аналіз (CSV)"])

# ==========================================
# ВКЛАДКА 1: ОДИНИЧНИЙ АНАЛІЗ
# ==========================================
with tab1:
    st.header("Одиничний аналіз тексту")
    user_text = st.text_area("Введіть текст відгуку українською:", height=150)
    
    if st.button("Аналізувати тональність"):
        if not user_text.strip():
            st.warning("Будь ласка, введіть текст.")
        else:
            try:
                # Вимірювання часу на стороні клієнта для підстраховки
                start_time = time.time()
                
                # Відправка POST запиту до FastAPI
                response = requests.post(API_URL, json={"text": user_text})
                response.raise_for_status()
                result = response.json()
                
                end_time = time.time()
                
                # Підтримка і нового формату користувача, і існуючого у main_api.py
                processing_time = result.get("processing_time_ms", round((end_time - start_time) * 1000))
                sentiment = result.get("sentiment_class", "")
                confidence = result.get("confidence_score", result.get("confidence", 0.0))
                is_sarcastic = result.get("is_sarcastic", False)
                sarcasm_score = result.get("sarcasm_score", 0.0)
                
                # Візуалізація результату
                if is_sarcastic or "сарказм" in sentiment.lower():
                    emoji = "🙃" if "негативний" in sentiment.lower() else "🤩"
                    st.warning(f"{emoji} Результат: **{sentiment}** (Виявлено сарказм з імовірністю {sarcasm_score:.0%})")
                elif sentiment.lower() in ["positive", "позитивний", "1"]:
                    st.success(f"✅ Результат: **Позитивний відгук**")
                else:
                    st.error(f"❌ Результат: **Негативний відгук**")
                
                # Відображення метрик
                col1, col2 = st.columns(2)
                col1.metric("Рівень впевненості", f"{confidence:.2%}")
                col2.metric("Час обробки", f"{processing_time} мс")
                
            except requests.exceptions.ConnectionError:
                st.error("Помилка з'єднання: Бекенд FastAPI не запущено. Будь ласка, запустіть його на http://127.0.0.1:8000")
            except Exception as e:
                st.error(f"Виникла помилка: {e}")

# ==========================================
# ВКЛАДКА 2: ПАКЕТНИЙ АНАЛІЗ (CSV)
# ==========================================
with tab2:
    st.header("Пакетний аналіз відгуків з CSV")
    uploaded_file = st.file_uploader("Завантажте CSV файл з відгуками", type=["csv"])
    
    if uploaded_file is not None:
        # Зчитуємо CSV
        df = pd.read_csv(uploaded_file)
        
        st.write("Попередній перегляд завантажених даних:")
        st.dataframe(df.head())
        
        # Вибір колонки, яка містить текст відгуку
        text_column = st.selectbox("Оберіть колонку з текстом відгуку:", df.columns)
        
        if st.button("Обробити файл"):
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            sentiments = []
            confidences = []
            times_ms = []
            sarcasm_flags = []
            sarcasm_scores = []
            
            total_rows = len(df)
            
            # Ітерація по кожному рядку і виклик API
            for index, row in df.iterrows():
                text = str(row[text_column])
                try:
                    start_t = time.time()
                    resp = requests.post(API_URL, json={"text": text})
                    
                    if resp.status_code == 200:
                        res = resp.json()
                        sentiment = res.get("sentiment_class", "unknown")
                        conf = res.get("confidence_score", res.get("confidence", 0.0))
                        proc_time = res.get("processing_time_ms", round((time.time() - start_t) * 1000))
                        is_sarc = res.get("is_sarcastic", False)
                        sarc_score = res.get("sarcasm_score", 0.0)
                    else:
                        sentiment = "error"
                        conf = 0.0
                        proc_time = 0
                        is_sarc = False
                        sarc_score = 0.0
                except requests.exceptions.ConnectionError:
                    st.error("Помилка з'єднання: Бекенд FastAPI не запущено.")
                    st.stop()
                except Exception:
                    sentiment = "error"
                    conf = 0.0
                    proc_time = 0
                    is_sarc = False
                    sarc_score = 0.0
                    
                sentiments.append(sentiment)
                confidences.append(conf)
                times_ms.append(proc_time)
                sarcasm_flags.append(is_sarc)
                sarcasm_scores.append(sarc_score)
                
                # Візуалізація прогресу
                progress_bar.progress((index + 1) / total_rows)
                status_text.text(f"Оброблено {index + 1} з {total_rows} рядків...")
                
            # Додаємо нові колонки до DataFrame
            df["sentiment"] = sentiments
            df["confidence"] = confidences
            df["time_ms"] = times_ms
            df["is_sarcastic"] = sarcasm_flags
            df["sarcasm_score"] = sarcasm_scores
            
            st.success("Пакетну обробку завершено!")
            
            # ==========================================
            # ДАШБОРД АНАЛІТИКИ
            # ==========================================
            st.subheader("📊 Дашборд Аналітики")
            
            pos_count = len(df[df["sentiment"].str.lower().isin(["positive", "позитивний", "1"])])
            neg_count = len(df[df["sentiment"].str.lower().isin(["negative", "негативний", "0"])])
            sarc_count = len(df[df["is_sarcastic"] == True])
            
            col1, col2, col3, col4 = st.columns(4)
            col1.metric("Всього оброблено відгуків", total_rows)
            col2.metric("Позитивних", pos_count)
            col3.metric("Негативних (Прямих)", neg_count)
            col4.metric("Сарказм", sarc_count)
            
            # Кругова діаграма
            sentiment_counts = df["sentiment"].value_counts().reset_index()
            sentiment_counts.columns = ["Тональність", "Кількість"]
            
            fig = px.pie(sentiment_counts, values="Кількість", names="Тональність", 
                         title="Співвідношення тональності відгуків",
                         color="Тональність",
                         color_discrete_map={
                             "Позитивний": "#00CC96", "positive": "#00CC96",
                             "Негативний": "#EF553B", "negative": "#EF553B",
                             "Сарказм (Негативний)": "#FFA500", "Сарказм (Позитивний)": "#20B2AA",
                             "sarcasm": "#FFA500",
                             "error": "#7F7F7F"
                         })
            st.plotly_chart(fig, use_container_width=True)
            
            # ==========================================
            # ЕКСПОРТ РЕЗУЛЬТАТІВ
            # ==========================================
            st.subheader("Результати обробки (перші 10 рядків)")
            st.dataframe(df.head(10))
            
            # Конвертація в CSV для завантаження
            csv_data = df.to_csv(index=False).encode('utf-8')
            st.download_button(
                label="📥 Завантажити результати у форматі CSV",
                data=csv_data,
                file_name="analyzed_reviews_results.csv",
                mime="text/csv",
            )
