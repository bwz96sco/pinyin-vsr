# Pinyin VSR Code

Purpose: hold experiments for pinyin-guided Mandarin visual speech recognition.

First implementation target:

1. Reuse a Chinese VSR backbone or CNVSRC baseline.
2. Generate toneless pinyin labels from Hanzi transcripts.
3. Add a pinyin auxiliary decoder/head.
4. Report character error rate and pinyin error rate.
5. Test LLM correction with pinyin plus N-best character hypotheses.

No datasets or checkpoints belong in this repo.

Use `uv` for Python commands.
