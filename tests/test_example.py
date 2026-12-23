"""The whole example, through all three parts together."""
import runpy

from test_formats import EX


def test_replay_matches_the_stored_example():
    text = runpy.run_path(str(EX / "replay.py"))["main"]()
    assert "awaiting interview" in text.lower() and text == (EX / "walkthrough.md").read_text(encoding="utf-8")
