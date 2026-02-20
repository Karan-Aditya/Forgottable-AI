# Selective Unlearning Chatbot (No API Key)

A fully local Python chatbot with modern UI/UX that demonstrates **selective unlearning**:

- User teaches prompt-response pairs.
- Data is stored in SQLite.
- Bot retrains with a local token-based cosine matcher.
- Specific memories (or all data from a user) can be removed.
- Retraining happens instantly after unlearning.

## Run locally

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## Tests

```bash
pytest -q
```

## Architecture mapping (from your diagram)

- **User Interface** → `app.py`
- **Data Storage** → `data/memories.db` via SQLite in `chatbot_engine.py`
- **Train/fine-tune** → local vector rebuild in `retrain()`
- **Unlearn algorithm** → `unlearn_memory()` and `unlearn_user()`
- **Retrained model** → updated in-memory vector index after every change
