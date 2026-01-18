import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

# --- 1. НАСТРОЙКА СТРАНИЦЫ ---
st.set_page_config(page_title="OilAI System", layout="wide")

# Стиль для красоты
st.markdown("""
    <style>
    .main { background-color: #f0f2f6; }
    .stMetric { background-color: #ffffff; padding: 10px; border-radius: 5px; }
    </style>
    """, unsafe_allow_html=True)

# --- 2. БОКОВАЯ ПАНЕЛЬ: ЗАГРУЗКА И НАВИГАЦИЯ ---
st.sidebar.title("🤖 ИИ Мониторинг")
menu = st.sidebar.radio("Разделы проекта:", ["Описание", "Методология", "Анализ и ИИ", "Ваши данные"])

st.sidebar.markdown("---")
st.sidebar.subheader("📥 Загрузка данных")
uploaded_file = st.sidebar.file_uploader("Загрузите CSV-файл (если есть)", type=["csv"])

# --- 3. ПОДГОТОВКА ДАННЫХ ---
def get_data():
    if uploaded_file is not None:
        # Загрузка данных пользователя
        data = pd.read_csv(uploaded_file)
        # Проверяем наличие нужных колонок, если их нет - переименовываем первые попавшиеся
        if len(data.columns) >= 4:
            data.columns = ['Время', 'Давление (атм)', 'Ток ЭЦН (А)', 'Температура (C)'] + list(data.columns[4:])
        return data
    else:
        # Демо-данные, если файл не загружен
        np.random.seed(42)
        rows = 400
        time = pd.date_range(start='2024-01-01', periods=rows, freq='15min')
        p = 100 + np.random.normal(0, 2, rows)
        c = 45 + np.random.normal(0, 1, rows)
        t = 65 + np.random.normal(0, 0.5, rows)
        
        # Добавляем искусственную аномалию
        p[250:270] -= 15
        c[250:270] += 7
        
        return pd.DataFrame({'Время': time, 'Давление (атм)': p, 'Ток ЭЦН (А)': c, 'Температура (C)': t})

df = get_data()

# --- 4. ЛОГИКА ИИ (ОБЩАЯ ДЛЯ ВСЕХ РАЗДЕЛОВ) ---
features = ['Давление (атм)', 'Ток ЭЦН (А)', 'Температура (C)']
X = df[features]
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Модель ИИ (Isolation Forest)
model = IsolationForest(contamination=0.05, random_state=42)
# ИСПРАВЛЕНО: используем fit_predict вместо fit_transform
df['anomaly_code'] = model.fit_predict(X_scaled)
df['is_anomaly'] = df['anomaly_code'].apply(lambda x: "⚠️ Отклонение" if x == -1 else "✅ Норма")

# --- 5. РАЗДЕЛЫ САЙТА ---

if menu == "Описание":
    st.title("🛢️ Систематизация показателей скважин с помощью ИИ")
    st.info("Данный проект демонстрирует, как искусственный интеллект может автоматически находить неисправности на основе телеметрии.")
    st.markdown("""
    ### Зачем это нужно?
    1. **Систематизация:** ИИ объединяет разрозненные данные (давление, ток, температуру) в единую систему анализа.
    2. **Скорость:** Обнаружение отклонений задолго до аварии.
    3. **Точность:** Исключение человеческого фактора при анализе тысяч скважин одновременно.
    """)
    st.image("https://images.unsplash.com/photo-1518709268805-4e9042af9f23?q=80&w=1000", caption="Цифровое месторождение будущего")

elif menu == "Методология":
    st.title("📚 Методология анализа")
    st.write("Для мониторинга мы используем систематизацию показателей по 3 категориям:")
    
    c1, c2, c3 = st.columns(3)
    c1.metric("Гидравлика", "Давление")
    c2.metric("Электрика", "Ток ЭЦН")
    c3.metric("Термика", "Температура")
    
    st.success("🤖 **Алгоритм Isolation Forest** — это метод ИИ, который изолирует аномалии в данных. Он ищет 'странные' сочетания параметров, которые не похожи на обычную работу скважины.")

elif menu == "Анализ и ИИ":
    st.title("📊 Интеллектуальный мониторинг")
    
    param = st.selectbox("Выберите параметр для просмотра:", features)
    
    fig = go.Figure()
    # Линия нормы
    fig.add_trace(go.Scatter(x=df['Время'], y=df[param], name='Показатель', line=dict(color='blue', width=1)))
    
    # Красные точки аномалий
    anomalies = df[df['anomaly_code'] == -1]
    fig.add_trace(go.Scatter(x=anomalies['Время'], y=anomalies[param], 
                             mode='markers', name='Аномалия (ИИ)', marker=dict(color='red', size=8)))
    
    st.plotly_chart(fig, use_container_width=True)
    st.write("💡 **Как читать график:** Синяя линия — работа скважины. Красные точки — моменты, когда ИИ зафиксировал аномальное поведение системы.")

elif menu == "Ваши данные":
    st.title("📂 Работа с данными")
    st.write("Ниже представлена таблица с результатами работы ИИ:")
    
    # Красим ячейки с аномалиями
    def highlight_anomalies(s):
        return ['background-color: #ffcccc' if v == "⚠️ Отклонение" else '' for v in s]
    
    st.dataframe(df.style.apply(highlight_anomalies, subset=['is_anomaly']), use_container_width=True)
    
    st.download_button("Скачать отчет в CSV", df.to_csv(index=False).encode('utf-8'), "well_report.csv")
