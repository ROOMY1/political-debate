# Government vs Opposition: a two-LLM political debate

A Gradio app in which two free LLMs debate the politics of a country you choose.

| Side | Model (Groq free plan) |
| --- | --- |
| Government | `openai/gpt-oss-120b` |
| Opposition | `qwen/qwen3.8-27b` |

## Features
- The country is passed to both models in the user prompt.
- Real statistics are fetched from the World Bank API and placed in the system prompt.
- Both sides get the same data and the same rules.
- At most 10 rounds (one round = one turn per side), enforced in the UI and in code.
- The data table is shown so every claim can be checked.

## Run it
Requires Python 3.10+ and a free API key from https://console.groq.com/keys

```bash
pip install -r requirements.txt
cp .env.example .env      # Windows: copy .env.example .env
# edit .env and paste your key
python app.py
```
Open http://127.0.0.1:7860

## Limitations
- LLMs can still misread or over-interpret numbers; verify claims against the table.
- World Bank data may lag by a year or more, and some indicators are missing for some countries.
- Free-tier rate limits can make long debates pause while the app waits and retries.
- Model IDs change over time. Override them with `GOVERNMENT_MODEL` / `OPPOSITION_MODEL` in `.env`
  (the reasoning settings in `app.py` are model-specific).

## References
- Groq models: https://console.groq.com/docs/models
- Groq reasoning parameters: https://console.groq.com/docs/reasoning
- Gradio docs: https://www.gradio.app/docs
- World Bank Indicators API: https://datahelpdesk.worldbank.org/knowledgebase/articles/889392
