import os
import re
from typing import List, Literal, Optional
from dotenv import load_dotenv
from langfuse.decorators import observe
from openai import OpenAI
import pandas as pd
import plotly.express as px
from pydantic import BaseModel, Field
from pycaret.regression import load_model, predict_model
import streamlit as st

# 1. Wczytanie zmiennych środowiskowych z pliku .env
load_dotenv()


# 2. Funkcje pomocnicze do przeliczania czasu i analizy statystyk
def mmss_to_seconds(time_str: str) -> Optional[int]:
    """Przelicza czas podany jako tekst (np. '22:30', '22 30', '5 33', '22.30') na sekundy."""
    if not time_str or not time_str.strip():
        return None
    try:
        parts = re.split(r"[:\s\.]+", time_str.strip())
        if len(parts) == 2:
            minuty = int(parts[0])
            sekundy = int(parts[1])
            if 0 <= sekundy < 60 and minuty >= 0:
                return minuty * 60 + sekundy
    except ValueError:
        return None
    return None


def seconds_to_mmss(seconds: int) -> str:
    """Przelicza sekundy na czytelny napis w formacie MM:SS (np. 1350 sek -> '22:30', 333 sek -> '5:33')."""
    if seconds is None:
        return "-"
    minuty = int(seconds // 60)
    sekundy = int(seconds % 60)
    return f"{minuty}:{sekundy:02d}"


def generate_pacing_strategy(predykcja_sek: float):
    """Wylicza średnie tempo w min/km oraz kalkuluje tabelę międzyczasów dla półmaratonu."""
    dist_total = 21.0975
    pace_sek_km = predykcja_sek / dist_total

    pace_m = int(pace_sek_km // 60)
    pace_s = int(pace_sek_km % 60)
    pace_str = f"{pace_m}:{pace_s:02d} min/km"

    def format_split_time(seconds: float) -> str:
        h = int(seconds // 3600)
        m = int((seconds % 3600) // 60)
        s = int(seconds % 60)
        if h > 0:
            return f"{h:02d}:{m:02d}:{s:02d}"
        return f"{m:02d}:{s:02d}"

    checkpoints = [
        ("5 km", 5.0),
        ("10 km", 10.0),
        ("15 km", 15.0),
        ("20 km", 20.0),
        ("Meta (21.1 km)", 21.0975),
    ]

    splits_data = [
        {
            "Punkt kontrolny": point,
            "Czas na punkcie": format_split_time(pace_sek_km * km),
            "Średnie tempo": pace_str,
        }
        for point, km in checkpoints
    ]

    return pace_str, pd.DataFrame(splits_data)


@st.cache_data
def load_race_data() -> pd.DataFrame:
    """Wczytuje czasy ukończenia półmaratonu z pliku CSV i zapisuje w pamięci RAM."""
    df = pd.read_csv("halfmarathon_wroclaw_2024__final.csv", sep=";")
    df["Czas_sek"] = pd.to_timedelta(
        df["Czas"], errors="coerce"
    ).dt.total_seconds()
    return df.dropna(subset=["Czas_sek"])


def calculate_ranking(user_time_sek: float, plec: str, race_df: pd.DataFrame):
    """Oblicza pozycję użytkownika w klasyfikacji Open oraz w kategorii płci."""
    total_open = len(race_df)
    place_open = (race_df["Czas_sek"] < user_time_sek).sum() + 1
    percentile_open = (1 - (place_open / total_open)) * 100

    gender_df = race_df[race_df["Płeć"] == plec]
    total_gender = len(gender_df)
    place_gender = (gender_df["Czas_sek"] < user_time_sek).sum() + 1
    percentile_gender = (1 - (place_gender / total_gender)) * 100

    return (
        place_open,
        total_open,
        percentile_open,
        place_gender,
        total_gender,
        percentile_gender,
    )


def create_modern_distribution_chart(
    user_time_sek: float, historical_times: pd.Series
):
    """Generuje interaktywny i nowoczesny wykres rozkładu wyników za pomocą Plotly."""
    historical_min = historical_times / 60
    user_min = user_time_sek / 60

    fig = px.histogram(
        x=historical_min,
        nbins=50,
        title="Twój przewidywany czas na tle wyników Półmaratonu Wrocławskiego",
        labels={"x": "Czas ukończenia (w minutach)", "y": "Liczba biegaczy"},
        color_discrete_sequence=["#3B82F6"],
    )

    godziny = int(user_min // 60)
    minuty = int(user_min % 60)

    fig.add_vline(
        x=user_min,
        line_dash="dash",
        line_color="#EF4444",
        line_width=3,
        annotation_text=f"Twój wynik: {godziny}h {minuty:02d}m",
        annotation_position="top left",
        annotation_font_size=13,
        annotation_font_color="#EF4444",
    )

    fig.update_layout(
        template="plotly_white",
        bargap=0.08,
        xaxis_title="Czas ukończenia (w minutach)",
        yaxis_title="Liczba biegaczy",
        font=dict(family="Inter, sans-serif", size=12, color="#1E293B"),
        margin=dict(l=20, r=20, t=50, b=20),
    )

    return fig


# 3. Definicja schematu Pydantic dla struktury wyjściowej LLM
class BiegaczData(BaseModel):
    plec: Optional[Literal["M", "K"]] = Field(
        default=None,
        description="Płeć biegacza: 'M' dla mężczyzny, 'K' dla kobiety.",
    )
    wiek: Optional[int] = Field(
        default=None,
        description="Wiek biegacza w latach jako liczba całkowita.",
    )
    czas_5km_sekundy: Optional[int] = Field(
        default=None,
        description="Czas biegu na 5 km przeliczony na łączną liczbę sekund (np. 20 min = 1200 sek).",
    )
    czy_kompletne: bool = Field(
        description="True tylko wtedy, gdy w tekście podano wszystkie 3 wartości (płeć, wiek oraz czas na 5 km). W przeciwnym razie False."
    )
    brakujace_dane: List[str] = Field(
        default_factory=list,
        description="Lista czytelnych po polsku nazw brakujących informacji, np. ['wiek', 'czas na 5 km']. Pusta lista, jeśli czy_kompletne to True.",
    )


# 4. Wczytanie modelu ML wyeksportowanego z PyCaret
model = load_model("model_polmaraton")


# 5. Funkcja ekstrakcji danych tekstowych przez LLM (z obserwowalnością w Langfuse)
@observe()
def extract_runner_data(user_input: str, api_key: str) -> BiegaczData:
    client = OpenAI(api_key=api_key)
    system_prompt = (
        "Jesteś precyzyjnym asystentem przetwarzającym opisy biegaczy. "
        "Twoim zadaniem jest wyciągnięcie z tekstu płci ('M' lub 'K'), wieku (w latach) oraz czasu na 5 km (przeliczonego na sekundy). "
        "Jeśli użytkownik podał czas w formacie minut i sekund (np. 22 minuty 15 sekund, 5 33, 22:30), przelicz go dokładnie na sekundy. "
        "Jeśli którejś z tych informacji brakuje, ustaw dla niej None, ustaw czy_kompletne=False i wpisz brakującą cechę w brakujace_dane."
    )

    response = client.beta.chat.completions.parse(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_input},
        ],
        response_format=BiegaczData,
    )

    return response.choices[0].message.parsed


# 6. Konfiguracja głównego interfejsu Streamlit z redukcją górnego marginesu
st.set_page_config(page_title="Predyktor Półmaratonu", layout="wide")

st.markdown(
    """
    <style>
        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 1rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    "<h1 style='text-align: center;'>🏃 Predyktor Czasu Półmaratonu</h1>",
    unsafe_allow_html=True,
)
st.markdown(
    "<p style='text-align: center; color: #6B7280; font-size: 1.1em;'>Wprowadź dane w panelu bocznym (za pomocą opisu tekstowego lub formularza), aby poznać swój przewidywany czas oraz pozycję w Półmaratonie Wrocławskim.</p>",
    unsafe_allow_html=True,
)
st.markdown("---")

# 7. Budowa paska bocznego (st.sidebar)
st.sidebar.header("🔑 Konfiguracja API")

openai_key = st.sidebar.text_input(
    "OpenAI API Key:",
    type="password",
    help="Wklej swój klucz API OpenAI. Dopóki pole jest puste, aplikacja działa w trybie ręcznym.",
)

active_key = openai_key.strip()

st.sidebar.markdown("---")
st.sidebar.header("📋 Dane do symulacji czasu na mecie półmaratonu")

if active_key:
    st.sidebar.info("🤖 Aktywny tryb LLM")
    user_input = st.sidebar.text_area(
        "Opisz swój bieg pełnym zdaniem:",
        value="Cześć, mam 35 lat, jestem mężczyzną i biegałem 5 km w 22 minuty 30 sekund.",
        height=130,
    )
    btn_analyze = st.sidebar.button("Analizuj dane i przewidź czas")
    mode = "LLM"
else:
    st.sidebar.text_area(
        "Opisz swój bieg pełnym zdaniem (nieaktywne bez klucza API):",
        value="Jestem mężczyzną 40 lat, mój czas na 5 km to 5:33",
        disabled=True,
        height=100,
    )

    st.sidebar.warning("✏️ Aktywny tryb ręczny (użyj formularza poniżej):")
    # Zmieniono min_value z 16 na 1, aby Streamlit pozwalał przekazać wpisaną liczbę do Pythona
    wiek_input = st.sidebar.number_input(
        "Wprowadź wiek (od 16 do 80 lat):",
        min_value=1,
        max_value=120,
        value=35,
        step=1,
    )
    plec_input = st.sidebar.radio(
        "Zaznacz Kobieta, czy Mężczyzna:",
        options=["Mężczyzna", "Kobieta"],
    )
    czas_5km_str = st.sidebar.text_input(
        "Twój czas na 5 km (format mm:ss, mm ss itp.):",
        value="22:30",
        help="Możesz wpisać czas w formacie 22:30, 22 30, 5 33, 22.30",
    )
    btn_analyze = st.sidebar.button("Przejdź do analizy (tryb ręczny)")
    mode = "MANUAL"

# 8. Logika po kliknięciu przycisku z weryfikacją zakresu wieku
if btn_analyze:
    with st.spinner("Obliczam, potrzebuję paru sekund..."):
        plec = None
        wiek = None
        czas_5km_sek = None
        is_valid = False

        if mode == "LLM":
            if not user_input.strip():
                st.warning("Proszę wpisać tekst przed uruchomieniem analizy.")
            else:
                runner_data = extract_runner_data(user_input, active_key)
                if runner_data.czy_kompletne:
                    # Weryfikacja zakresu wieku
                    if (
                        runner_data.wiek is not None
                        and not (16 <= runner_data.wiek <= 80)
                    ):
                        st.error(
                            "Niepoprawny wiek! Wiek biegacza musi mieścić się w przedziale od 16 do 80 lat."
                        )
                    else:
                        plec = runner_data.plec
                        wiek = runner_data.wiek
                        czas_5km_sek = runner_data.czas_5km_sekundy
                        is_valid = True
                else:
                    st.error("Brak pełnych danych do wykonania predykcji!")
                    st.write("Wskazane brakujące informacje:")
                    for brak in runner_data.brakujace_dane:
                        st.write(f"- **{brak}**")

        elif mode == "MANUAL":
            # Weryfikacja zakresu wieku w trybie ręcznym
            if not (16 <= wiek_input <= 80):
                st.error(
                    "Niepoprawny wiek! Wiek biegacza musi mieścić się w przedziale od 16 do 80 lat."
                )
            else:
                parsed_seconds = mmss_to_seconds(czas_5km_str)
                if parsed_seconds is None:
                    st.error(
                        "Niepoprawny format czasu na 5 km! Wpisz np. '22:30', '22 30' lub '5 33'."
                    )
                else:
                    plec = "M" if plec_input == "Mężczyzna" else "K"
                    wiek = wiek_input
                    czas_5km_sek = parsed_seconds
                    is_valid = True

        if is_valid:
            st.success("Wszystkie dane zostały poprawnie przetworzone!")

            col1, col2, col3 = st.columns(3)
            col1.metric("Płeć", "Mężczyzna" if plec == "M" else "Kobieta")
            col2.metric("Wiek", f"{wiek} lat")
            col3.metric("Czas na 5 km", seconds_to_mmss(czas_5km_sek))

            # Przygotowanie ramki danych zgodnej z modelem PyCaret
            input_df = pd.DataFrame([{
                'Płeć': plec,
                'Wiek': wiek,
                '5_km_sekundy': czas_5km_sek
            }])

            # Predykcja ML
            predictions = predict_model(model, data=input_df)
            predykcja_sek = predictions['prediction_label'].iloc[0]

            # Formatowanie przewidywanego wyniku do HH:MM:SS
            godziny = int(predykcja_sek // 3600)
            minuty = int((predykcja_sek % 3600) // 60)
            sekundy = int(predykcja_sek % 60)
            czas_str = f"{godziny:02d}:{minuty:02d}:{sekundy:02d}"

            st.markdown("---")
            st.markdown(
                "<h3 style='text-align: center;'>🏁 Przewidywany czas ukończenia półmaratonu:</h3>",
                unsafe_allow_html=True,
            )
            st.markdown(
                f"<h1 style='text-align: center;'>⏱️ {czas_str}</h1>",
                unsafe_allow_html=True,
            )

            # Generowanie i wyświetlanie planu międzyczasów
            avg_pace, splits_df = generate_pacing_strategy(predykcja_sek)

            st.markdown(
                f"<p style='text-align: center; font-size: 1.15em; color: #374151;'>Wyliczone docelowe średnie tempo: <b>{avg_pace}</b></p>",
                unsafe_allow_html=True,
            )

            # Precyzyjne wyśrodkowanie tabeli za pomocą HTML Flexbox
            html_table = splits_df.to_html(index=False)
            centered_table_html = f"""
            <div style="display: flex; justify-content: center; margin-top: 10px; margin-bottom: 25px;">
                <style>
                    .split-table {{
                        border-collapse: collapse;
                        font-family: sans-serif;
                        font-size: 0.95em;
                        border-radius: 8px;
                        overflow: hidden;
                        box-shadow: 0 1px 3px rgba(0,0,0,0.1);
                    }}
                    .split-table th {{
                        background-color: #F3F4F6;
                        color: #1F2937;
                        text-align: center;
                        padding: 10px 22px;
                        border: 1px solid #E5E7EB;
                        font-weight: 600;
                    }}
                    .split-table td {{
                        padding: 8px 22px;
                        text-align: center;
                        border: 1px solid #E5E7EB;
                        color: #374151;
                    }}
                    .split-table tr:nth-of-type(even) {{
                        background-color: #F9FAFB;
                    }}
                </style>
                {html_table.replace('class="dataframe"', 'class="split-table"')}
            </div>
            """
            st.markdown(centered_table_html, unsafe_allow_html=True)

            # Wyliczenie szacowanej pozycji w Półmaratonie Wrocławskim
            race_df = load_race_data()
            (
                p_open,
                t_open,
                perc_open,
                p_gender,
                t_gender,
                perc_gender,
            ) = calculate_ranking(predykcja_sek, plec, race_df)

            st.markdown("---")
            st.subheader("📊 Twoja symulowana pozycja na Półmaratonie Wrocławskim:")

            rank_col1, rank_col2 = st.columns(2)
            rank_col1.info(
                f"**Klasyfikacja Open:**\n\n"
                f"Miejsce: **{p_open}** z **{t_open}** biegaczy\n\n"
                f"*(Lepszy czas niż **{perc_open:.1f}%** uczestników)*"
            )

            etykieta_plci = "Mężczyzn" if plec == "M" else "Kobiet"
            rank_col2.info(
                f"**Kategoria {etykieta_plci}:**\n\n"
                f"Miejsce: **{p_gender}** z **{t_gender}** {etykieta_plci.lower()}\n\n"
                f"*(Lepszy czas niż **{perc_gender:.1f}%** rywali)*"
            )

            # Generowanie i wyświetlanie interaktywnego wykresu Plotly
            fig = create_modern_distribution_chart(
                predykcja_sek, race_df["Czas_sek"]
            )
            st.plotly_chart(fig, width="stretch")