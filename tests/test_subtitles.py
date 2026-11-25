"""测试 VTT 字幕解析/滚动去重以及音频能量峰值提取。"""

import importlib.util
from pathlib import Path

import numpy as np

from boxing_explain.download import load_subtitles, transcript_window
from boxing_explain.media import loud_peaks


SAMPLE_ROLLING_VTT = """WEBVTT

00:05:49.200 --> 00:05:51.500
<c>what's</c> the key here in the first round

00:05:51.500 --> 00:05:53.700
what's the key here in the first round
Sergio first rounds to get past that jab

00:05:53.700 --> 00:05:56.500
Sergio first rounds to get past that jab
that shotgun jab of Bivol
"""


def test_load_subtitles_and_window(tmp_path: Path):
    (tmp_path / "subs.en.vtt").write_text(SAMPLE_ROLLING_VTT, encoding="utf-8")
    cues = load_subtitles(tmp_path)
    assert len(cues) == 3
    assert cues[0].start == 349.2
    assert "<c>" not in cues[0].text
    window = transcript_window(cues, 350.0, 354.0)
    assert "shotgun jab" in window


def test_skill_extract_clean_subs_dedups_rolling_lines(tmp_path: Path):
    script = Path(".agents/skills/boxing-commentary-mining/scripts/extract_clean_subs.py")
    spec = importlib.util.spec_from_file_location("extract_clean_subs", script)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)

    vtt = tmp_path / "rolling.vtt"
    vtt.write_text(SAMPLE_ROLLING_VTT, encoding="utf-8")
    cleaned = mod.extract_clean_cues(vtt)
    texts = [t for _, _, t in cleaned]
    assert texts == [
        "what's the key here in the first round",
        "Sergio first rounds to get past that jab",
        "that shotgun jab of Bivol",
    ]


def test_loud_peaks_respects_spacing_and_top_k():
    # hop=0.5s，总长 20s；在 3s, 3.5s(太近应忽略), 10s, 16s 放峰值
    energy = np.full(40, -35.0, dtype=np.float32)
    energy[6] = -5.0    # 3.0s
    energy[7] = -6.0    # 3.5s (距离 3.0s < 4s，不应重复选中)
    energy[20] = -8.0   # 10.0s
    energy[32] = -9.0   # 16.0s
    peaks = loud_peaks(energy, 0.0, 20.0, hop=0.5, top=3)
    assert peaks == [3.0, 10.0, 16.0]
