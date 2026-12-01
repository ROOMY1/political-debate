"""Two-LLM political debate: Government vs Opposition (Gradio + Groq + World Bank data)."""
import os

import gradio as gr
import requests
from dotenv import load_dotenv
from groq import Groq, GroqError

load_dotenv()  # reads GROQ_API_KEY from a local .env file (never committed)

MAX_ROUNDS = 10  # 1 round = one government turn + one opposition turn
HISTORY_TURNS = 4  # only the last turns are sent, to stay inside free-tier token limits
WORLD_BANK = "https://api.worldbank.org/v2"

# Two different free models on Groq. "extra" holds model-specific settings.
GOVERNMENT = {
    "name": "Government",
    "model": os.getenv("GOVERNMENT_MODEL", "openai/gpt-oss-120b"),
    "extra": {"reasoning_effort": "low", "include_reasoning": False},
    "goal": "Defend the current government's record and policies.",
}
OPPOSITION = {
    "name": "Opposition",
    "model": os.getenv("OPPOSITION_MODEL", "qwen/qwen3.8-27b"),
    "extra": {"reasoning_effort": "none"},
    "goal": "Criticize the current government's record and propose alternatives.",
}

INDICATORS = {
    "NY.GDP.MKTP.KD.ZG": "GDP growth (annual %)",
    "NY.GDP.PCAP.CD": "GDP per capita (current US$)",
    "FP.CPI.TOTL.ZG": "Inflation, consumer prices (annual %)",
    "SL.UEM.TOTL.ZS": "Unemployment (% of labor force)",
    "GC.DOD.TOTL.GD.ZS": "Central government debt (% of GDP)",
    "BX.KLT.DINV.WD.GD.ZS": "Foreign direct investment inflows (% of GDP)",
    "SP.DYN.LE00.IN": "Life expectancy at birth (years)",
    "EG.ELC.ACCS.ZS": "Access to electricity (% of population)",
    "IT.NET.USER.ZS": "Individuals using the Internet (% of population)",
}

# Common names that differ from the World Bank's official names.
ALIASES = {
    "egypt": "EGY", "usa": "USA", "us": "USA", "america": "USA", "uk": "GBR",
    "russia": "RUS", "turkey": "TUR", "iran": "IRN", "syria": "SYR",
    "yemen": "YEM", "venezuela": "VEN", "south korea": "KOR",
}


def world_bank_get(path, **params):
    params.update(format="json", per_page=400)
    response = requests.get(f"{WORLD_BANK}/{path}", params=params, timeout=20)
    response.raise_for_status()
    payload = response.json()
    # A normal reply is [metadata, rows]; errors come back as a single item.
    return payload[1] if len(payload) > 1 and payload[1] else []


def find_country(name):
    """Return (iso3_code, official_name) or None."""
    wanted = name.strip().lower()
    if not wanted:
        return None
    # region "NA" marks aggregates such as "World" or "Arab World".
    countries = [c for c in world_bank_get("country") if c["region"]["id"] != "NA"]
    code = ALIASES.get(wanted)
    for c in countries:
        if c["id"] == code or wanted in (c["name"].lower(), c["id"].lower(), c["iso2Code"].lower()):
            return c["id"], c["name"]
    return None


def fetch_statistics(code):
    """Latest value of each indicator, plus an older one so trends can be argued."""
    rows = []
    for indicator, label in INDICATORS.items():
        try:
            data = world_bank_get(f"country/{code}/indicator/{indicator}", date="2015:2026")
        except (requests.RequestException, ValueError):
            continue  # skip one failed indicator instead of failing the whole debate
        points = sorted(
            ((int(d["date"]), d["value"]) for d in data if d["value"] is not None),
            reverse=True,
        )
        if not points:
            continue
        year, value = points[0]
        older = next((p for p in points if p[0] <= year - 5), points[-1])
        rows.append([label, year, round(value, 2), older[0], round(older[1], 2)])
    return rows


def format_statistics(rows):
    return "\n".join(
        f"- {label}: {value} in {year} (was {old_value} in {old_year})"
        for label, year, value, old_year, old_value in rows
    )


def system_prompt(side, statistics):
    return f"""You are the {side['name']} speaker in a formal political debate.
Your goal: {side['goal']}

Rules:
1. Support every argument with figures from the DATA block, and always state the year.
2. Never invent statistics, quotes, events or sources. If the data does not cover a point, say so.
3. Do not claim a policy caused a change unless you present it as your interpretation.
4. Answer your opponent's latest points before adding a new one.
5. Be respectful: no insults or personal attacks.
6. Reply in at most 150 words, as plain paragraphs, without a title.

DATA (World Bank Open Data):
{statistics}"""


def build_messages(side, country, statistics, transcript, round_number, rounds):
    """transcript is a list of (speaker_name, text). The country goes in the user prompt."""
    recent = "\n\n".join(f"{who}: {text}" for who, text in transcript[-HISTORY_TURNS:])
    task = "Give your closing statement." if round_number == rounds else "Give your next statement."
    if not recent:
        task, recent = "Open the debate.", "(nothing yet)"
    user_prompt = (
        f"Country: {country}\nRound {round_number} of {rounds}.\n\n"
        f"Debate so far:\n{recent}\n\n{task}"
    )
    return [
        {"role": "system", "content": system_prompt(side, statistics)},
        {"role": "user", "content": user_prompt},
    ]


def ask_model(client, side, messages):
    response = client.chat.completions.create(
        model=side["model"],
        messages=messages,
        temperature=0.6,
        max_completion_tokens=900,
        **side["extra"],
    )
    text = (response.choices[0].message.content or "").strip()
    if not text:
        raise gr.Error(f"{side['model']} returned an empty reply. Please try again.")
    return text


def run_debate(country_input, rounds):
    """Generator: yields (chat, statistics table, status) after every turn."""
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise gr.Error("GROQ_API_KEY is missing. Copy .env.example to .env and add your key.")
    rounds = max(1, min(int(rounds), MAX_ROUNDS))  # enforce the limit in code, not only in the UI

    yield [], [], "Fetching World Bank data..."
    try:
        found = find_country(country_input or "")
    except (requests.RequestException, ValueError) as error:
        raise gr.Error(f"Could not reach the World Bank API: {error}")
    if not found:
        raise gr.Error("Country not found. Type its English name, e.g. Egypt, Japan, Brazil.")
    code, country = found
    rows = fetch_statistics(code)
    if not rows:
        raise gr.Error(f"No World Bank statistics available for {country}.")
    statistics = format_statistics(rows)

    # The client waits and retries automatically when the free tier returns 429.
    client = Groq(api_key=api_key, max_retries=6)
    transcript, chat = [], []
    for round_number in range(1, rounds + 1):
        for side, bubble in ((GOVERNMENT, "user"), (OPPOSITION, "assistant")):
            status = f"Round {round_number}/{rounds}: {side['name']} is thinking..."
            yield chat, rows, status
            messages = build_messages(side, country, statistics, transcript, round_number, rounds)
            try:
                text = ask_model(client, side, messages)
            except GroqError as error:
                yield chat, rows, f"Stopped: {error}"
                return
            transcript.append((side["name"], text))
            header = f"**{side['name']}** · round {round_number} · `{side['model']}`"
            chat = chat + [{"role": bubble, "content": f"{header}\n\n{text}"}]
            yield chat, rows, status
    yield chat, rows, f"Debate about {country} finished after {rounds} round(s)."


with gr.Blocks(title="Political Debate: Two LLMs") as demo:
    gr.Markdown("# Government vs Opposition\nTwo free LLMs debate a country using World Bank data.")
    with gr.Row():
        country_box = gr.Textbox(label="Country (in English)", placeholder="Egypt", scale=3)
        rounds_slider = gr.Slider(1, MAX_ROUNDS, value=3, step=1, label="Rounds", scale=2)
    with gr.Row():
        start_button = gr.Button("Start debate", variant="primary")
        stop_button = gr.Button("Stop")
    status_box = gr.Markdown()
    chatbot = gr.Chatbot(label="Debate", height=500)
    with gr.Accordion("Statistics given to both models (check their claims here)", open=False):
        table = gr.Dataframe(
            headers=["Indicator", "Latest year", "Value", "Earlier year", "Earlier value"],
            interactive=False,
        )

    debate_event = start_button.click(
        run_debate, [country_box, rounds_slider], [chatbot, table, status_box]
    )
    stop_button.click(None, cancels=[debate_event])

if __name__ == "__main__":
    demo.launch()
