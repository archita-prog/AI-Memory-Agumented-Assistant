"""Gradio interface. Run with: python app.py"""
import logging

import gradio as gr
import pandas as pd

from assistant import emotion
from assistant.core import Assistant
from assistant.db import MongoStore
from assistant.embeddings import Embedder
from assistant.llm import GroqLLM

log = logging.getLogger(__name__)


def build_ui(bot):
    def mood_text():
        valence = bot.valence()
        name, emoji = emotion.label(valence)
        return f"### {emoji} Mood: {name} ({valence:+.2f})"

    def memory_table():
        return pd.DataFrame(
            [[m["text"], round(m["importance"], 2), f"{m['updated_at']:%Y-%m-%d %H:%M} UTC"]
             for m in bot.memory.list()],
            columns=["Memory", "Importance", "Updated"])

    def mood_data():
        rows = bot.store.mood_history()
        return pd.DataFrame({"message": range(1, len(rows) + 1),
                             "valence": [r["valence"] for r in rows]})

    def send(message, history, recall):
        message = (message or "").strip()
        if not message:
            return "", history, history, gr.update(), gr.update()
        try:
            reply, used, notes = bot.chat(message, history, recall)
        except Exception as error:
            log.exception("Chat failed")
            gr.Warning(f"Could not get a reply: {error}")
            return message, history, history, gr.update(), gr.update()  # keep the text
        history = history + [{"role": "user", "content": message},
                             {"role": "assistant", "content": reply}]
        details = "**Memories used**\n" + ("\n".join(f"- {m['text']}" for m in used) or "- none")
        details += "\n\n**Memory changes**\n" + ("\n".join(f"- {n}" for n in notes) or "- none")
        return "", history, history, details, mood_text()

    def add_memory(text, importance):
        text = (text or "").strip()
        if not text:
            gr.Warning("Type a memory first.")
            return text, memory_table()
        result = bot.memory.add(text, importance, bot.valence())
        gr.Info(f"Memory {result}.")
        return "", memory_table()

    def load_chat():
        saved = bot.store.recent_messages()
        return saved, saved

    def clear_chat():
        bot.store.clear_messages()
        return [], ""

    def preview(word):
        found = bot.memory.matching(word)
        text = "\n".join(f"- {m['text']}" for m in found) or "No memory contains that word."
        return text, [m["id"] for m in found]

    def delete_previewed(ids):
        count = bot.store.delete_memories(ids) if ids else 0
        if count:
            bot.store.clear_messages()  # old chats would still contain the fact
        gr.Info(f"Deleted {count} memories.")
        history = bot.store.recent_messages()
        return "", [], memory_table(), history, history

    def clear_all(confirmed):
        if not confirmed:
            gr.Warning("Tick the confirmation box first.")
            return False, memory_table(), gr.update(), gr.update()
        bot.store.clear_messages()
        gr.Info(f"Deleted {bot.store.clear_memories()} memories and the chat history.")
        return False, memory_table(), [], []

    def reset_mood():
        bot.store.clear_moods()
        return mood_text(), mood_data()

    with gr.Blocks(title="Memory Assistant") as demo:
        gr.Markdown("# Cognitive AI Memory Assistant")
        mood = gr.Markdown(mood_text)

        with gr.Tab("Chat"):
            history = gr.State([])
            chatbot = gr.Chatbot(height=420)
            message = gr.Textbox(show_label=False, placeholder="Type a message and press Enter")
            recall = gr.Checkbox(value=True, label="Use my memories in replies")
            details = gr.Markdown()
            message.submit(send, [message, history, recall],
                           [message, history, chatbot, details, mood])
            chatbot.clear(clear_chat, None, [history, details])
            demo.load(load_chat, None, [history, chatbot])

        with gr.Tab("Memories") as memory_tab:
            table = gr.Dataframe(interactive=False, wrap=True)
            new_memory = gr.Textbox(label="Add your own memory",
                                    placeholder="My project submission is on 20 December 2026")
            importance = gr.Slider(0, 1, value=0.7, step=0.1, label="Importance")
            add = gr.Button("Save memory", variant="primary")
            word = gr.Textbox(label="Forget memories containing this word")
            find = gr.Button("Show matches")
            matches = gr.Markdown()
            match_ids = gr.State([])
            delete = gr.Button("Delete these matches", variant="stop")
            confirm = gr.Checkbox(label="Yes, I want to delete every memory")
            clear = gr.Button("Clear all memories", variant="stop")

            memory_tab.select(memory_table, None, table)
            add.click(add_memory, [new_memory, importance], [new_memory, table])
            new_memory.submit(add_memory, [new_memory, importance], [new_memory, table])
            find.click(preview, word, [matches, match_ids])
            word.change(lambda: ("", []), None, [matches, match_ids])  # no stale deletes
            delete.click(delete_previewed, match_ids,
                         [matches, match_ids, table, history, chatbot])
            clear.click(clear_all, confirm, [confirm, table, history, chatbot])

        with gr.Tab("Mood") as mood_tab:
            plot = gr.LinePlot(x="message", y="valence", y_lim=[-1, 1])
            reset = gr.Button("Reset mood")
            mood_tab.select(mood_data, None, plot)
            reset.click(reset_mood, None, [mood, plot])

    return demo


def main():
    logging.basicConfig(level=logging.INFO)
    bot = Assistant(MongoStore(), Embedder(), GroqLLM())
    build_ui(bot).launch()  # local only; don't add share=True, memories are private


if __name__ == "__main__":
    main()