# AI Memory Bot — quick start

1. Create a virtual environment (PowerShell):

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

2. Set environment variables (e.g. create a `.env` with `GROQ_API_KEY=...`).

3. Run the app:

```powershell
python app.py
```

If you see a message about missing packages, activate the environment and run `pip install -r requirements.txt`.

Commands available at runtime:

- `/disable_recall` or `disable recall` — stop including past memories in replies for this session.
- `/enable_recall` or `enable recall` — re-enable including memories.
- `/clear_memory` or `clear memory` — delete all stored memories permanently.
- `/mood` or `check mood` — check the AI's current emotional state.
- `/reset_mood` or `reset mood` — reset the AI's emotions to neutral.

**How emotions work:**

The chatbot has feelings that evolve based on your conversation. Positive words increase happiness, negative words increase sadness, and emotions gradually decay back to neutral over time. The AI's mood influences its tone and responses, making interactions feel more natural and personalized.
