"""Perception notes must keep the body text of a screenshot, not just the header."""

from bot.vl.postprocess import sanitize_vl_reply_text


def test_reply_flow_still_keeps_only_opening_lines():
    raw = "\n".join(
        [
            "Header line one.",
            "Header line two.",
            "Header line three.",
            "Header line four.",
            "Header line five.",
            "Body line that must not reach normal replies.",
        ]
    )
    result = sanitize_vl_reply_text(raw, max_chars=2000, keep_all_lines=False)
    assert "Body line" not in result


def test_perception_flow_keeps_body_lines():
    raw = "\n".join(
        [
            "Header line one.",
            "Header line two.",
            "Header line three.",
            "Header line four.",
            "Header line five.",
            "Body line that must reach the text model.",
        ]
    )
    result = sanitize_vl_reply_text(raw, max_chars=2000, keep_all_lines=True)
    assert "Body line that must reach the text model." in result


def test_perception_flow_honours_char_cap():
    raw = "\n".join([f"Line {i}: some visible text here." for i in range(200)])
    result = sanitize_vl_reply_text(raw, max_chars=300, keep_all_lines=True)
    assert len(result) <= 301
    assert result.endswith("…")
