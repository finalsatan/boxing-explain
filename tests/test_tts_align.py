"""测试 TTS 短句切块、字幕断行、时间对齐、静音切割与批量音色克隆逻辑。"""

import json
import re
import sys
import types
from pathlib import Path

import numpy as np

from boxing_explain import tts as tts_mod
from boxing_explain.tts import (
    _align_subtitles,
    _fingerprint,
    _ref_audio_fingerprint_part,
    _split_audio_by_silences,
    _split_display_lines,
    _split_synth_chunks,
    find_local_qwen_base_tts_model,
    synthesize_batch,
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


def _tone(sr: int, dur_s: float, freq: float = 220.0) -> np.ndarray:
    t = np.arange(int(round(sr * dur_s)), dtype=np.float32) / sr
    return 0.4 * np.sin(2 * np.pi * freq * t)


def test_split_audio_by_silences_exact_and_short_internal_pause():
    sr = 16000
    # 前导静音 + 段1(含0.12s短停顿，不应切分) + 0.50s静音 + 段2 + 0.50s静音 + 段3 + 尾静音
    wav = np.concatenate([
        np.zeros(int(0.10 * sr), dtype=np.float32),
        _tone(sr, 0.40),
        np.zeros(int(0.12 * sr), dtype=np.float32),
        _tone(sr, 0.40),
        np.zeros(int(0.50 * sr), dtype=np.float32),
        _tone(sr, 0.50),
        np.zeros(int(0.50 * sr), dtype=np.float32),
        _tone(sr, 0.45),
        np.zeros(int(0.15 * sr), dtype=np.float32),
    ])
    bounds = _split_audio_by_silences(wav, sr, expected_segments=3, min_silence_s=0.35)
    assert bounds is not None
    assert len(bounds) == 3
    for s, e in bounds:
        assert s < e
    # 段数不匹配时返回 None
    assert _split_audio_by_silences(wav, sr, expected_segments=2, min_silence_s=0.35) is None
    assert _split_audio_by_silences(wav, sr, expected_segments=4, min_silence_s=0.35) is None
    # 单段模式忽略内部静音，返回完整非静音起止范围
    single = _split_audio_by_silences(wav, sr, expected_segments=1, min_silence_s=0.35)
    assert single is not None and len(single) == 1
    assert single[0][0] < int(0.15 * sr)
    assert single[0][1] > len(wav) - int(0.20 * sr)


def test_split_audio_by_silences_handles_empty_and_pure_silence():
    sr = 16000
    assert _split_audio_by_silences(np.zeros(sr, dtype=np.float32), sr, 1) is None
    assert _split_audio_by_silences(np.array([], dtype=np.float32), sr, 1) is None


def test_find_local_qwen_base_tts_model_priority_and_env(tmp_path, monkeypatch):
    hub = tmp_path / ".cache" / "huggingface" / "hub"
    # 0.6B-Base 完整但优先级低于 1.7B-Base-8bit
    s_06 = hub / "models--mlx-community--Qwen3-TTS-12Hz-0.6B-Base-8bit" / "snapshots" / "rev1"
    s_06.mkdir(parents=True)
    (s_06 / "config.json").write_text("{}", encoding="utf-8")
    (s_06 / "model.safetensors").write_bytes(b"0")

    # 1.7B-Base-bf16 缺 safetensors，应跳过
    s_bf16 = hub / "models--mlx-community--Qwen3-TTS-12Hz-1.7B-Base-bf16" / "snapshots" / "rev1"
    s_bf16.mkdir(parents=True)
    (s_bf16 / "config.json").write_text("{}", encoding="utf-8")

    # 1.7B-Base-8bit 完整，应优先命中
    s_17 = hub / "models--mlx-community--Qwen3-TTS-12Hz-1.7B-Base-8bit" / "snapshots" / "rev1"
    s_17.mkdir(parents=True)
    (s_17 / "config.json").write_text("{}", encoding="utf-8")
    (s_17 / "model.safetensors").write_bytes(b"0")

    monkeypatch.delenv("BOXING_EXPLAIN_QWEN_BASE_TTS_MODEL", raising=False)
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    assert find_local_qwen_base_tts_model() == str(s_17)

    custom = tmp_path / "custom_base"
    custom.mkdir()
    monkeypatch.setenv("BOXING_EXPLAIN_QWEN_BASE_TTS_MODEL", str(custom))
    assert find_local_qwen_base_tts_model() == str(custom)


def test_ref_audio_fingerprint_changes_on_ref(tmp_path):
    ref = tmp_path / "ref.wav"
    ref.write_bytes(b"1234")
    fp_none = _fingerprint("qwen3", "测试文本", "uncle_fu", "instruct")
    fp_clone1 = _fingerprint(
        "qwen3", "测试文本", "clone", "instruct" + _ref_audio_fingerprint_part(ref, "参考词A")
    )
    fp_clone2 = _fingerprint(
        "qwen3", "测试文本", "clone", "instruct" + _ref_audio_fingerprint_part(ref, "参考词B")
    )
    assert fp_none != fp_clone1 != fp_clone2


def test_synthesize_batch_qwen3_clone_and_cache(tmp_path, monkeypatch):
    ref_audio = tmp_path / "ref.wav"
    ref_audio.write_bytes(b"fake-wav")

    fake_mlx = types.ModuleType("mlx")
    fake_mx = types.ModuleType("mlx.core")
    fake_mx.random = types.SimpleNamespace(seed=lambda s: None)
    fake_mlx.core = fake_mx
    monkeypatch.setitem(sys.modules, "mlx", fake_mlx)
    monkeypatch.setitem(sys.modules, "mlx.core", fake_mx)

    calls: list[dict] = []

    class FakeModel:
        def generate(self, **kwargs):
            calls.append(kwargs)
            sr = 24000
            lines = kwargs["text"].split("\n")
            for i, _ in enumerate(lines):
                yield types.SimpleNamespace(
                    audio=_tone(sr, 1.2, freq=200.0 + i * 40.0),
                    sample_rate=sr,
                )

    monkeypatch.setattr(tts_mod, "find_local_qwen_base_tts_model", lambda: str(tmp_path))
    monkeypatch.setattr(tts_mod, "_load_qwen_model", lambda p: FakeModel())

    items = [
        ("第一句测试解说，看前手刺拳试探。", tmp_path / "01.mp3"),
        ("第二句测试解说，注意脚步横移拉出角度。", tmp_path / "02.mp3"),
        ("第三句测试解说，后手直拳精准命中。", tmp_path / "03.mp3"),
    ]
    # max_batch_chars=36 会分成 2 批（前两句一组、第三句一组）
    clips = synthesize_batch(
        items,
        backend="qwen3",
        ref_audio=ref_audio,
        ref_text="参考音频文本",
        max_batch_chars=36,
    )
    assert len(clips) == 3
    assert len(calls) == 2
    assert calls[0]["split_pattern"] == "\n"
    assert calls[0]["lang_code"] == "chinese"
    assert calls[0]["ref_audio"] == str(ref_audio)
    assert calls[0]["ref_text"] == "参考音频文本"
    for clip in clips:
        assert clip.audio_path.exists()
        assert clip.audio_path.with_suffix(".subs.json").exists()
        assert clip.duration > 0.5
        assert len(clip.subtitles) >= 1

    # 第二次调用应全部命中缓存，不再触发模型推理
    calls.clear()
    clips2 = synthesize_batch(
        items,
        backend="qwen3",
        ref_audio=ref_audio,
        ref_text="参考音频文本",
        max_batch_chars=36,
    )
    assert len(calls) == 0
    assert [c.duration for c in clips2] == [c.duration for c in clips]

    # 修改第 3 句文本，仅重跑第 2 批（1 次调用），第 1 批继续命中缓存
    items_modified = [items[0], items[1], ("第三句改写：重炮迎击直接打穿抱架。", tmp_path / "03.mp3")]
    clips3 = synthesize_batch(
        items_modified,
        backend="qwen3",
        ref_audio=ref_audio,
        ref_text="参考音频文本",
        max_batch_chars=36,
    )
    assert len(calls) == 1
    assert json.loads((tmp_path / "03.subs.json").read_text(encoding="utf-8"))["text"] == items_modified[2][0]
    assert len(clips3) == 3


def test_synthesize_auto_backend_cache_respects_rate(tmp_path, monkeypatch):
    calls: list[str] = []

    async def fake_edge(text: str, out_mp3: Path, voice: str, rate: str):
        calls.append(rate)
        out_mp3.parent.mkdir(parents=True, exist_ok=True)
        out_mp3.write_bytes(b"mp3")
        return []

    monkeypatch.setattr(tts_mod, "find_local_qwen_tts_model", lambda: None)
    monkeypatch.setattr(tts_mod, "_edge_tts_synth", fake_edge)
    monkeypatch.setattr(tts_mod, "probe_duration", lambda _p: 1.0)
    monkeypatch.setattr(tts_mod, "_align_subtitles", lambda text, dur, _b, audio_path=None: [tts_mod.SubtitleSpan(0.0, dur, text)])

    out = tmp_path / "line.mp3"
    tts_mod.synthesize("测试语速缓存", out, backend="auto", rate="+0%")
    assert calls == ["+0%"]
    tts_mod.synthesize("测试语速缓存", out, backend="auto", rate="+0%")
    assert calls == ["+0%"]
    tts_mod.synthesize("测试语速缓存", out, backend="auto", rate="+20%")
    assert calls == ["+0%", "+20%"]


def test_synthesize_round_records_clone_voice_for_ref_audio(tmp_path, monkeypatch):
    from boxing_explain.schemas import RoundAnalysis

    ref_wav = tmp_path / "ref.wav"
    ref_wav.write_bytes(b"wav")
    analysis = RoundAnalysis(
        number=1,
        start=0.0,
        end=10.0,
        summary="测试",
        edge="红方",
        intro_narration="开场测试。",
        outro_narration="",
        lessons=[],
        moments=[],
    )
    monkeypatch.setattr(tts_mod, "find_local_qwen_base_tts_model", lambda: str(tmp_path))
    monkeypatch.setattr(
        tts_mod,
        "synthesize_batch",
        lambda items, **_kw: [
            tts_mod.NarrationClip(audio_path=p, duration=1.2, subtitles=[])
            for _, p in items
        ],
    )
    monkeypatch.setattr(tts_mod, "_probe_audio_metrics", lambda _p, d: (d, -40.0))

    manifest = tts_mod.synthesize_round(analysis, tmp_path, backend="auto", ref_audio=ref_wav, ref_text="参考")
    assert manifest.backend == "qwen3"
    assert manifest.voice == "clone"


def test_build_manifest_from_cache_avoids_duplicate_audio_decodes(tmp_path, monkeypatch):
    from boxing_explain.schemas import RoundAnalysis

    narr = tmp_path / "narration"
    narr.mkdir()
    mp3 = narr / "intro.mp3"
    mp3.write_bytes(b"mp3")
    meta = {
        "backend": "qwen3",
        "fingerprint": "fp",
        "voice": "uncle_fu",
        "text": "开场测试。",
        "duration": 1.2,
        "active_duration": 0.9,
        "tail_db": -55.0,
        "subtitles": [],
    }
    mp3.with_suffix(".subs.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    analysis = RoundAnalysis(
        number=1, start=0.0, end=10.0, summary="测试", edge="红方",
        intro_narration="开场测试。", outro_narration="", lessons=[], moments=[],
    )

    decode_calls = {"n": 0}

    def fake_decode(_path: Path):
        decode_calls["n"] += 1
        return np.concatenate([_tone(16000, 0.8), np.zeros(4000, dtype=np.float32)])

    monkeypatch.setattr(tts_mod, "_decode_pcm_16k", fake_decode)

    # 1) 命中缓存指标时 0 次解码
    m1 = tts_mod.build_manifest_from_cache(analysis, tmp_path)
    assert m1 is not None
    assert decode_calls["n"] == 0
    assert m1.items["intro"].tail_db == -55.0
    assert m1.items["intro"].cps > 0

    # 2) 旧缓存缺少指标时每条仅解码 1 次同时算出 cps 与 tail_db
    del meta["active_duration"]
    del meta["tail_db"]
    mp3.with_suffix(".subs.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    m2 = tts_mod.build_manifest_from_cache(analysis, tmp_path)
    assert m2 is not None
    assert decode_calls["n"] == 1
    assert m2.items["intro"].tail_db is not None
    assert m2.items["intro"].cps > 0


def test_align_chars_to_sentences_dp_and_valley_slicing():
    texts = [
        "泰森压低重心钻进内线。",
        "左右短摆拳连续抢攻。",
        "裁判果断挥手叫停。",
    ]
    # 模拟 Whisper 输出（故意含 1 处同音错字“拳→权”）
    hyp_str = "泰森压低重心钻进内线左右短摆权连续抢攻裁判果断挥手叫停"
    # 模拟三句之间有清晰时间间隔：[0.10..1.10], [1.45..2.35], [2.70..3.50]
    spans = [(0.10, 1.10, 10), (1.45, 2.35, 9), (2.70, 3.50, 8)]
    hyp_chars = []
    idx = 0
    for s0, s1, count in spans:
        step = (s1 - s0) / count
        for k in range(count):
            hyp_chars.append((hyp_str[idx], s0 + k * step, s0 + (k + 1) * step))
            idx += 1

    aligned = tts_mod._align_chars_to_sentences_dp(texts, hyp_chars, max_cer=0.25)
    assert aligned is not None
    bounds, cer = aligned
    assert len(bounds) == 3
    assert cer < 0.1
    assert bounds[0][0] < bounds[0][1] < bounds[1][0] < bounds[1][1] < bounds[2][0] < bounds[2][1]

    sr = 24000
    wav = np.concatenate([
        np.zeros(int(0.10 * sr), dtype=np.float32),
        _tone(sr, 1.00, 220.0),
        np.zeros(int(0.35 * sr), dtype=np.float32),
        _tone(sr, 0.90, 260.0),
        np.zeros(int(0.35 * sr), dtype=np.float32),
        _tone(sr, 0.80, 300.0),
        np.zeros(int(0.30 * sr), dtype=np.float32),
    ])
    slices = tts_mod._slice_paragraph_by_word_timestamps(wav, sr, bounds)
    assert slices is not None and len(slices) == 3
    for sl in slices:
        assert len(sl) > int(0.6 * sr)


def test_synthesize_batch_continuous_paragraph_uses_whisper_align(tmp_path, monkeypatch):
    ref_audio = tmp_path / "funny_uncle_ref.wav"
    ref_audio.write_bytes(b"fake-wav")

    fake_mlx = types.ModuleType("mlx")
    fake_mx = types.ModuleType("mlx.core")
    fake_mx.random = types.SimpleNamespace(seed=lambda s: None)
    fake_mlx.core = fake_mx
    monkeypatch.setitem(sys.modules, "mlx", fake_mlx)
    monkeypatch.setitem(sys.modules, "mlx.core", fake_mx)

    calls: list[dict] = []

    class FakeModel:
        def generate(self, **kwargs):
            calls.append(kwargs)
            sr = 24000
            full = np.concatenate([
                np.zeros(int(0.10 * sr), dtype=np.float32),
                _tone(sr, 1.10, 220.0),
                np.zeros(int(0.30 * sr), dtype=np.float32),
                _tone(sr, 1.10, 260.0),
                np.zeros(int(0.25 * sr), dtype=np.float32),
            ])
            yield types.SimpleNamespace(audio=full, sample_rate=sr)

    def fake_whisper_align(wav, sr, texts, **_kw):
        mid = len(wav) // 2
        return [wav[:mid], wav[mid:]], 0.02

    monkeypatch.setattr(tts_mod, "find_local_qwen_base_tts_model", lambda: str(tmp_path))
    monkeypatch.setattr(tts_mod, "_load_qwen_model", lambda p: FakeModel())
    monkeypatch.setattr(tts_mod, "_align_paragraph_with_whisper", fake_whisper_align)

    items = [
        ("泰森压低重心钻进内线。", tmp_path / "01.mp3"),
        ("左右短摆拳连续抢攻。", tmp_path / "02.mp3"),
    ]
    clips = synthesize_batch(
        items,
        backend="qwen3",
        ref_audio=ref_audio,
        ref_text="参考音频文本",
        continuous_paragraph=True,
    )
    assert len(clips) == 2
    assert len(calls) == 1
    assert calls[0]["split_pattern"] == "$^"
    assert calls[0]["temperature"] <= 0.30
    assert "泰森压低重心钻进内线。左右短摆拳连续抢攻。" in calls[0]["text"]
    for clip in clips:
        assert clip.audio_path.exists()
        assert clip.duration > 0.4
