"""测试 TTS 短句切块、字幕断行与时间对齐逻辑。"""

import re

from boxing_explain.tts import (
    _align_subtitles,
    _split_display_lines,
    _split_synth_chunks,
)


def test_split_synth_chunks_preserves_text_and_caps_length():
    text = (
        "近距离这一波三连击特别耐看。阿瓦雷兹先出一记左手刺拳点向头部高抱架，"
        "紧接着压低往腹部试探了一拳，最后抡出大后手重拳砸向肩膀。"
        "看比沃尔的防守有多冷静，双臂紧贴额头、两肘内收护住肋部。"
    )
    chunks = _split_synth_chunks(text, max_chars=48)
    assert len(chunks) >= 2
    assert "".join(chunks) == text


def test_split_display_lines_keeps_compact_lines():
    text = "第一回合开打。2022年拉斯维加斯这场，赛前赔率一边倒看好粉短裤阿瓦雷兹，大伙儿都以为他又来轻重量级顺手拿腰带。"
    lines = _split_display_lines(text, max_chars=22)
    assert len(lines) >= 3
    assert all(len(ln) <= 26 for ln in lines)


def test_align_subtitles_with_chunk_boundaries_is_monotonic():
    text = "第一句测试。第二句更长一点，包含一个逗号。第三句收尾。"
    boundaries = [
        (0.0, 2.0, "第一句测试。"),
        (2.18, 6.18, "第二句更长一点，包含一个逗号。"),
        (6.36, 8.5, "第三句收尾。"),
    ]
    spans = _align_subtitles(text, total_dur=8.7, boundaries=boundaries)
    assert len(spans) >= 3
    for a, b in zip(spans, spans[1:]):
        assert a.start < a.end <= b.start + 1e-6
    assert spans[-1].end >= 8.5
    # 确认文字无丢失
    clean_orig = re.sub(r"[，。、]", "", text)
    clean_subs = re.sub(r"[，。、]", "", "".join(s.text for s in spans))
    assert clean_subs == clean_orig


def test_align_subtitles_proportional_fallback():
    text = "先高拳虚招吊起抱架，再沉重心直拳击腹。"
    spans = _align_subtitles(text, total_dur=6.0, boundaries=[])
    assert len(spans) >= 1
    assert spans[0].start >= 0.0
    assert abs(spans[-1].end - 6.0) < 0.05
