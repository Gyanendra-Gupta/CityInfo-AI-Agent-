import os
import streamlit as st
from dotenv import load_dotenv
from pydantic import BaseModel
from google import genai
from tavily import TavilyClient

load_dotenv()

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")
MODEL_NAME = "gemini-flash-latest"

st.set_page_config(
    page_title="City Weather & News Agent",
    page_icon="🏙️",
    layout="centered"
)

class CityReport(BaseModel):
    city: str
    weather: str
    latest_news: list[str]

@st.cache_resource
def get_clients(google_api_key: str, tavily_api_key: str):
    gemini = genai.Client(api_key=google_api_key)
    tavily = TavilyClient(api_key=tavily_api_key)
    return gemini, tavily

def get_city(gemini, user_input: str) -> str:
    prompt = f"""
    Extract only the city name from the user query.
    User Query: {user_input}
    Return only the city name.
    """
    response = gemini.models.generate_content(
        model=MODEL_NAME,
        contents=prompt
    )
    return response.text.strip()

def get_weather(tavily, city: str):
    return tavily.search(
        query=f"current weather in {city}",
        search_depth="advanced",
        max_results=3
    )

def get_news(tavily, city: str):
    return tavily.search(
        query=f"latest news in {city}",
        topic="news",
        search_depth="advanced",
        max_results=5
    )

def ai_agent(gemini, tavily, user_input: str, status=None) -> CityReport:
    city = get_city(gemini, user_input)

    if status:
        status.update(label=f"Searching information for **{city}**...")

    weather_data = get_weather(tavily, city)
    news_data = get_news(tavily, city)

    if status:
        status.update(label=f"Writing report for **{city}**...")

    prompt = f"""
    You are a city information AI agent.

    City:
    {city}

    Weather search results:
    {weather_data}

    Latest news search results:
    {news_data}

    Create a short and clear city report.

    Return JSON with exactly these fields:
    {{
        "city": "city name",
        "weather": "current weather summary",
        "latest_news": [
            "news 1",
            "news 2",
            "news 3"
        ]
    }}
    """

    response = gemini.models.generate_content(
        model=MODEL_NAME,
        contents=prompt,
        config={
            "response_mime_type": "application/json",
            "response_schema": CityReport
        }
    )

    return CityReport.model_validate_json(response.text)

with st.sidebar:
    st.header("🔑 API Keys")
    st.caption("Keys are only kept in this session, never stored.")

    google_api_key = st.text_input(
        "Google API Key",
        value=GOOGLE_API_KEY or "",
        type="password"
    )

    tavily_api_key = st.text_input(
        "Tavily API Key",
        value=TAVILY_API_KEY or "",
        type="password"
    )

    st.divider()

    st.markdown(
        "**About**\n\n"
        "This AI agent extracts a city from your question, "
        "searches current weather and latest news using Tavily, "
        "and generates a structured report using Gemini."
    )

    if "history" in st.session_state and st.session_state.history:
        if st.button("🗑️ Clear history"):
            st.session_state.history = []
            st.rerun()

st.title("🏙️ City Weather & News Agent")

st.write(
    'Ask about any city — for example: '
    '"What is the weather in Lucknow?" '
    'or "What is happening in Tokyo?"'
)

if "history" not in st.session_state:
    st.session_state.history = []

user_input = st.chat_input("Ask about a city's weather and news...")

if user_input:
    if not google_api_key or not tavily_api_key:
        st.error("Please enter both Google and Tavily API keys.")
    else:
        try:
            gemini, tavily = get_clients(
                google_api_key,
                tavily_api_key
            )

            with st.status(
                "Extracting city from your question...",
                expanded=True
            ) as status:
                result = ai_agent(
                    gemini,
                    tavily,
                    user_input,
                    status=status
                )

                status.update(
                    label="Done!",
                    state="complete",
                    expanded=False
                )

            st.session_state.history.append({
                "query": user_input,
                "report": result
            })

        except Exception as e:
            st.error(f"Something went wrong: {e}")

for entry in reversed(st.session_state.history):
    query = entry["query"]
    report: CityReport = entry["report"]

    with st.chat_message("user"):
        st.write(query)

    with st.chat_message("assistant"):
        st.subheader(f"📍 {report.city}")

        st.markdown("**☀️ Weather**")
        st.info(report.weather)

        st.markdown("**📰 Latest News**")

        for i, news in enumerate(report.latest_news, 1):
            st.markdown(f"{i}. {news}")

if not st.session_state.history:
    st.caption("No reports yet — ask a question above to get started.")