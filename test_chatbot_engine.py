from pathlib import Path

from chatbot_engine import SelectiveUnlearningChatbot


def test_selective_unlearning(tmp_path: Path) -> None:
    bot = SelectiveUnlearningChatbot(db_path=str(tmp_path / "test.db"))
    bot.add_memory("alice", "what is my city", "Your city is Paris")
    bot.add_memory("bob", "favorite color", "Blue")

    assert "Paris" in bot.answer("what is my city")

    removed = bot.unlearn_user("alice")
    assert removed == 1
    assert "not confident" in bot.answer("what is my city").lower()
    assert "Blue" in bot.answer("favorite color")
