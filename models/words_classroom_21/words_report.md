# ASL word signs: evaluation report

256 clips from 48 data sources, 22 classes: HELLO, THANK-YOU, PLEASE, SORRY, YES, NO, HELP, MY, NAME, YOU, I, WHAT, GOOD, WANT, EAT, DRINK, LOVE, STUDY, NOODLES, BOOK, MORE, REST.

**unseen** = leave-one-signer-out; **seen** = random 20% of clips (same signers).


| Model | Parameters | File (KB) | p50 ms | p95 ms |
|---|---|---|---|---|
| tcn | 333,590 | 1326.7 | 1.615 | 2.201 |

Sentence-level word error rate: run `demo_words.py --sentence-test`.
