"""Word-sign demo - same program as demo_sentences.py, started in WORDS mode.

    python demo_words.py                   # sign whole words -> sentence
    python demo_words.py --sentence-test   # sign sentences, measures WER
    python demo_words.py --left-handed     # if you recorded with --left-handed

Editing: arrows, Backspace, Delete, Home/End, type to correct, Ctrl+Z undo, TAB other modes.
See demo_sentences.py for all keys.
"""
from demo_sentences import main

if __name__ == "__main__":
    main(default_mode="words")
