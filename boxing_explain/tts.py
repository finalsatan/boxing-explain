"""中文配音合成（TTS）模块：统一输出音频文件与分句级时间戳。

支持两种后端（通过 backend 参数或环境变量 BOXING_EXPLAIN_TTS_BACKEND 选择）：
- qwen3（本地默认优先）：使用 Apple Silicon MLX 上的 Qwen3-TTS-12Hz-1.7B-CustomVoice，
  支持自然语言 instruct 控制“轻松看球聊天”语气，零 API 费用；
- edge（云端兜底）：使用微软 edge-tts（zh-CN-YunxiNeural）。

结果与文本/参数指纹缓存到磁盘，修改单个片段解说词时只重合成对应片段。
"""

from __future__ import annotations

import asyncio
import glob
import hashlib
import json
import os
import re
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .media import duration as probe_duration

DEFAULT_EDGE_VOICE = "zh-CN-YunxiNeural"
DEFAULT_EDGE_RATE = "+5%"
DEFAULT_QWEN_SPEAKER = "uncle_fu"
DEFAULT_QWEN_INSTRUCT = "沉稳温和的中国男声，像老朋友聊天一样平实自然地讲解，语气放松平稳，不夸张不抢词。"
DEFAULT_QWEN_TARGET_CPS = 4.6
DEFAULT_VOICE = DEFAULT_EDGE_VOICE
DEFAULT_RATE = DEFAULT_EDGE_RATE

_CLAUSE_SPLIT = re.compile(r"(?<=[。！？；，、：])")
_QWEN_MODEL = None
_QWEN_MODEL_PATH: str | None = None
_WHISPER_STT_MODEL = None
_WHISPER_STT_MODEL_PATH: str | None = None


@dataclass
class SubtitleSpan:
    start: float
    end: float
    text: str


@dataclass
class NarrationClip:
    audio_path: Path
    duration: float
    subtitles: list[SubtitleSpan]


def find_local_qwen_tts_model() -> str | None:
    """自动查找本机 HuggingFace 缓存中完整下载的 Qwen3-TTS CustomVoice 模型。"""
    env_path = os.environ.get("BOXING_EXPLAIN_QWEN_TTS_MODEL")
    if env_path and Path(env_path).exists():
        return env_path

    hub = Path.home() / ".cache" / "huggingface" / "hub"
    patterns = [
        "models--mlx-community--Qwen3-TTS-12Hz-1.7B-CustomVoice-8bit/snapshots/*",
        "models--mlx-community--Qwen3-TTS-12Hz-1.7B-CustomVoice-6bit/snapshots/*",
        "models--mlx-community--Qwen3-TTS-12Hz-1.7B-CustomVoice-4bit/snapshots/*",
    ]
    for pat in patterns:
        for snap in sorted(glob.glob(str(hub / pat))):
            p = Path(snap)
            if (p / "config.json").exists() and any(p.glob("*.safetensors")):
                return str(p)
    return None


def find_local_qwen_base_tts_model() -> str | None:
    """自动查找本机 HuggingFace 缓存中完整下载的 Qwen3-TTS Base 模型（用于音色克隆）。"""
    env_path = os.environ.get("BOXING_EXPLAIN_QWEN_BASE_TTS_MODEL")
    if env_path and Path(env_path).exists():
        return env_path

    hub = Path.home() / ".cache" / "huggingface" / "hub"
    patterns = [
        "models--mlx-community--Qwen3-TTS-12Hz-1.7B-Base-bf16/snapshots/*",
        "models--mlx-community--Qwen3-TTS-12Hz-1.7B-Base-8bit/snapshots/*",
        "models--mlx-community--Qwen3-TTS-12Hz-1.7B-Base-6bit/snapshots/*",
        "models--mlx-community--Qwen3-TTS-12Hz-1.7B-Base-4bit/snapshots/*",
        "models--mlx-community--Qwen3-TTS-12Hz-0.6B-Base-*/snapshots/*",
    ]
    for pat in patterns:
        for snap in sorted(glob.glob(str(hub / pat))):
            p = Path(snap)
            if (p / "config.json").exists() and any(p.glob("*.safetensors")):
                return str(p)
    return None


def find_local_whisper_stt_model() -> str | None:
    """自动查找本机 HuggingFace 缓存中完整下载的 MLX Whisper 模型（用于段落连续生成词级对齐）。"""
    env_path = os.environ.get("BOXING_EXPLAIN_WHISPER_STT_MODEL")
    if env_path and Path(env_path).exists():
        return env_path

    hub = Path.home() / ".cache" / "huggingface" / "hub"
    patterns = [
        "models--mlx-community--whisper-large-v3-turbo-asr-fp16/snapshots/*",
        "models--mlx-community--whisper-large-v3-turbo/snapshots/*",
        "models--mlx-community--whisper-small-mlx/snapshots/*",
    ]
    for pat in patterns:
        for snap in sorted(glob.glob(str(hub / pat))):
            p = Path(snap)
            if (
                (p / "config.json").exists()
                and (p / "preprocessor_config.json").exists()
                and (any(p.glob("*.safetensors")) or any(p.glob("*.npz")))
            ):
                return str(p)
    return None


def _load_whisper_stt_model(model_path: str):
    global _WHISPER_STT_MODEL, _WHISPER_STT_MODEL_PATH
    if _WHISPER_STT_MODEL is not None and _WHISPER_STT_MODEL_PATH == model_path:
        return _WHISPER_STT_MODEL
    from mlx_audio.stt import load_model as load_stt_model

    _WHISPER_STT_MODEL = load_stt_model(model_path)
    _WHISPER_STT_MODEL_PATH = model_path
    return _WHISPER_STT_MODEL


def _can_use_continuous_paragraph_align() -> bool:
    if not find_local_whisper_stt_model():
        return False
    try:
        import mlx_audio.stt  # noqa: F401
        return True
    except ImportError:
        return False


_ZH_DIGITS = "零一二三四五六七八九"


def _arabic_to_zh_for_align(text: str) -> str:
    """将 Whisper 输出中的阿拉伯数字转为中文数字，避免日期/比分/体重导致 CER 虚高。"""
    def _conv_num(m: re.Match[str]) -> str:
        s = m.group(0)
        if len(s) == 4 and s.startswith(("19", "20")):
            return "".join(_ZH_DIGITS[int(ch)] for ch in s)
        n = int(s)
        if n < 10:
            return _ZH_DIGITS[n]
        if n < 20:
            return "十" + ("" if n == 10 else _ZH_DIGITS[n % 10])
        if n < 100:
            tens, ones = divmod(n, 10)
            return _ZH_DIGITS[tens] + "十" + ("" if ones == 0 else _ZH_DIGITS[ones])
        return "".join(_ZH_DIGITS[int(ch)] for ch in s)

    return re.sub(r"\d+", _conv_num, text)


def _flatten_whisper_char_times(segments: list[dict]) -> list[tuple[str, float, float]]:
    """将 Whisper segment/word 输出展平为逐归一化汉字的 (char, start_s, end_s) 列表。"""
    out: list[tuple[str, float, float]] = []
    for seg in segments or []:
        words = seg.get("words") or []
        if words:
            for w in words:
                tok = _normalize_zh_for_cer(_arabic_to_zh_for_align(str(w.get("word", ""))))
                if not tok:
                    continue
                s = float(w.get("start", seg.get("start", 0.0)))
                e = max(s + 0.01, float(w.get("end", seg.get("end", s + 0.05))))
                step = (e - s) / len(tok)
                for k, ch in enumerate(tok):
                    out.append((ch, s + k * step, s + (k + 1) * step))
        else:
            tok = _normalize_zh_for_cer(_arabic_to_zh_for_align(str(seg.get("text", ""))))
            if not tok:
                continue
            s = float(seg.get("start", 0.0))
            e = max(s + 0.01, float(seg.get("end", s + 0.1)))
            step = (e - s) / len(tok)
            for k, ch in enumerate(tok):
                out.append((ch, s + k * step, s + (k + 1) * step))
    return out


def _align_chars_to_sentences_dp(
    texts: list[str],
    hyp_chars: list[tuple[str, float, float]],
    *,
    max_cer: float = 0.25,
) -> tuple[list[tuple[float, float]], float] | None:
    """用全局编辑距离动态规划将整段 Whisper 逐字时间戳对齐到已知分句边界。"""
    norm_sents = [_normalize_zh_for_cer(t) for t in texts]
    if not norm_sents or any(not s for s in norm_sents) or not hyp_chars:
        return None

    ref = "".join(norm_sents)
    hyp = "".join(c for c, _, _ in hyp_chars)
    n, m = len(ref), len(hyp)
    if n == 0 or m == 0:
        return None

    # 标准全局 Levenshtein DP + 回溯，将每个参考字映射到最匹配的识别字索引
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    bt = [[0] * (m + 1) for _ in range(n + 1)]  # 0=diag, 1=up(del ref), 2=left(ins hyp)
    for i in range(1, n + 1):
        dp[i][0] = i
        bt[i][0] = 1
    for j in range(1, m + 1):
        dp[0][j] = j
        bt[0][j] = 2

    for i in range(1, n + 1):
        rc = ref[i - 1]
        row_dp = dp[i]
        prev_dp = dp[i - 1]
        row_bt = bt[i]
        for j in range(1, m + 1):
            cost_sub = prev_dp[j - 1] + (0 if rc == hyp[j - 1] else 1)
            cost_del = prev_dp[j] + 1
            cost_ins = row_dp[j - 1] + 1
            if cost_sub <= cost_del and cost_sub <= cost_ins:
                row_dp[j] = cost_sub
                row_bt[j] = 0
            elif cost_del <= cost_ins:
                row_dp[j] = cost_del
                row_bt[j] = 1
            else:
                row_dp[j] = cost_ins
                row_bt[j] = 2

    cer = dp[n][m] / max(1, n)
    if cer > max_cer:
        return None

    ref_to_hyp: list[int | None] = [None] * n
    i, j = n, m
    while i > 0 or j > 0:
        move = bt[i][j]
        if move == 0 and i > 0 and j > 0:
            ref_to_hyp[i - 1] = j - 1
            i -= 1
            j -= 1
        elif move == 1 and i > 0:
            i -= 1
        else:
            j -= 1

    # 补齐被删除参考字的最近邻映射，确保每句首尾均有有效时间戳
    last_seen = 0
    for idx in range(n):
        if ref_to_hyp[idx] is not None:
            last_seen = ref_to_hyp[idx]  # type: ignore[assignment]
        else:
            ref_to_hyp[idx] = last_seen

    sent_bounds: list[tuple[float, float]] = []
    cursor = 0
    for s in norm_sents:
        s_end = cursor + len(s)
        mapped = [ref_to_hyp[k] for k in range(cursor, s_end) if ref_to_hyp[k] is not None]
        if not mapped:
            return None
        h_start = int(min(mapped))
        h_end = int(max(mapped))
        t0 = hyp_chars[h_start][1]
        t1 = hyp_chars[h_end][2]
        if t1 <= t0 + 0.08:
            return None
        if sent_bounds and t0 < sent_bounds[-1][1] - 0.12:
            return None
        sent_bounds.append((t0, t1))
        cursor = s_end
    return sent_bounds, round(cer, 3)


def _slice_paragraph_by_word_timestamps(
    wav: np.ndarray,
    sr: int,
    sent_bounds_s: list[tuple[float, float]],
) -> list[np.ndarray] | None:
    """结合 Whisper 分句边界与 10ms RMS 能量谷底吸附，把整段连续音频无损切分为各句波形。"""
    flat = np.asarray(wav, dtype=np.float32).reshape(-1)
    total_s = len(flat) / max(1, sr)
    if not sent_bounds_s or total_s <= 0.2:
        return None

    hop = max(1, int(0.01 * sr))
    n_frames = len(flat) // hop
    if n_frames < 4:
        return None
    frames = flat[: n_frames * hop].reshape(n_frames, hop)
    rms = np.sqrt(np.mean(frames ** 2, axis=1) + 1e-12)

    def _valley_time(lo_s: float, hi_s: float) -> float:
        lo_c = max(0.0, min(total_s, lo_s))
        hi_c = max(lo_c, min(total_s, hi_s))
        i0 = max(0, min(n_frames - 1, int(lo_c / 0.01)))
        i1 = max(i0, min(n_frames - 1, int(hi_c / 0.01)))
        if i1 <= i0:
            return 0.5 * (lo_c + hi_c)
        best_i = i0 + int(np.argmin(rms[i0 : i1 + 1]))
        return (best_i + 0.5) * 0.01

    cuts: list[float] = [max(0.0, sent_bounds_s[0][0] - 0.08)]
    for (s0, e0), (s1, e1) in zip(sent_bounds_s[:-1], sent_bounds_s[1:]):
        lo = min(e0, s1) - 0.03
        hi = max(e0, s1) + 0.03
        cut = _valley_time(lo, hi)
        if cut <= cuts[-1] + 0.12:
            return None
        cuts.append(cut)
    cuts.append(min(total_s, sent_bounds_s[-1][1] + 0.22))

    slices: list[np.ndarray] = []
    for c0, c1 in zip(cuts[:-1], cuts[1:]):
        i0 = max(0, min(len(flat), int(round(c0 * sr))))
        i1 = max(i0, min(len(flat), int(round(c1 * sr))))
        if i1 - i0 < int(0.15 * sr):
            return None
        slices.append(_trim_qwen_wav(flat[i0:i1], sr))
    return slices


def _align_paragraph_with_whisper(
    wav: np.ndarray,
    sr: int,
    texts: list[str],
    *,
    stt_model=None,
    max_cer: float = 0.25,
) -> tuple[list[np.ndarray], float] | None:
    """对连续生成的整段音频执行本地 Whisper 词级对齐并精准切分为单句波形。"""
    import tempfile
    import wave

    if stt_model is None:
        mpath = find_local_whisper_stt_model()
        if not mpath:
            return None
        stt_model = _load_whisper_stt_model(mpath)

    flat = np.asarray(wav, dtype=np.float32).reshape(-1)
    pcm16 = (np.clip(flat, -1.0, 1.0) * 32767.0).astype(np.int16)
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
            tmp_path = Path(tf.name)
        with wave.open(str(tmp_path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(int(sr))
            wf.writeframes(pcm16.tobytes())

        prompt = "".join(t.strip() for t in texts)[:220]
        res = stt_model.generate(
            str(tmp_path),
            language="zh",
            word_timestamps=True,
            initial_prompt=prompt,
        )
        segments = getattr(res, "segments", None)
        if segments is None and isinstance(res, dict):
            segments = res.get("segments")
        hyp_chars = _flatten_whisper_char_times(segments or [])
        aligned = _align_chars_to_sentences_dp(texts, hyp_chars, max_cer=max_cer)
        if aligned is None:
            return None
        sent_bounds_s, cer = aligned
        slices = _slice_paragraph_by_word_timestamps(flat, sr, sent_bounds_s)
        if slices is None or len(slices) != len(texts):
            return None
        return slices, cer
    except Exception as exc:
        print(f"  [tts] Whisper 段落对齐异常: {exc}")
        return None
    finally:
        if tmp_path is not None and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def _ref_audio_fingerprint_part(ref_audio: Path | str | None, ref_text: str | None) -> str:
    if ref_audio is None:
        return ""
    p = Path(ref_audio)
    if p.exists():
        st = p.stat()
        audio_id = f"{p.resolve()}:{st.st_size}:{st.st_mtime_ns}"
    else:
        audio_id = str(ref_audio)
    return f"|ref={audio_id}|ref_text={ref_text or ''}"


def _fingerprint(backend: str, text: str, voice: str, extra: str) -> str:
    return hashlib.sha256(f"{backend}|{voice}|{extra}|{text}".encode("utf-8")).hexdigest()[:16]


def _split_display_lines(text: str, max_chars: int = 22) -> list[str]:
    """把中文解说词切成适合屏幕单行显示的短句（尽量在标点处断开）。"""
    raw_clauses = [c.strip() for c in _CLAUSE_SPLIT.split(text.strip()) if c.strip()]
    lines: list[str] = []
    buf = ""
    for clause in raw_clauses:
        if buf and len(buf) + len(clause) > max_chars:
            lines.append(buf.rstrip("，、"))
            buf = clause
        else:
            buf += clause
        if buf and buf[-1] in "。！？；":
            lines.append(buf)
            buf = ""
    if buf:
        lines.append(buf.rstrip("，、"))

    final: list[str] = []
    for line in lines:
        while len(line) > max_chars + 4:
            final.append(line[:max_chars])
            line = line[max_chars:]
        if line:
            final.append(line)
    return final or [text.strip()]


def _snap_to_pauses(
    audio_path: Path | None,
    approx_cuts: list[float],
    total_dur: float,
    *,
    pcm_audio: tuple[np.ndarray, int] | None = None,
) -> list[float]:
    """用音频短时能量包络，把估算的字幕切换点吸附到真实的说话换气停顿处。"""
    if not approx_cuts:
        return []
    hop_s = 0.04
    if pcm_audio is not None:
        pcm, sr = pcm_audio
    else:
        if audio_path is None:
            return approx_cuts
        sr = 8000
        raw = subprocess.run(
            ["ffmpeg", "-v", "error", "-i", str(audio_path), "-ac", "1", "-ar", str(sr), "-f", "s16le", "-"],
            capture_output=True, check=True,
        ).stdout
        pcm = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    n = int(sr * hop_s)
    if len(pcm) < n * 4:
        return approx_cuts
    frames = pcm[: len(pcm) // n * n].reshape(-1, n)
    rms = np.sqrt((frames ** 2).mean(axis=1) + 1e-10)

    snapped: list[float] = []
    prev = 0.25
    for cut in approx_cuts:
        lo = max(prev + 0.35, cut - 0.70)
        hi = min(total_dur - 0.35, cut + 0.70)
        if hi <= lo:
            snapped.append(round(cut, 3))
            prev = cut
            continue
        i0 = max(0, int(lo / hop_s))
        i1 = min(len(rms) - 1, int(hi / hop_s))
        if i1 <= i0:
            snapped.append(round(cut, 3))
            prev = cut
            continue
        best_i = i0 + int(np.argmin(rms[i0 : i1 + 1]))
        t = (best_i + 0.5) * hop_s
        snapped.append(round(t, 3))
        prev = t
    return snapped


def _align_subtitles(
    text: str,
    total_dur: float,
    boundaries: list[tuple[float, float, str]],
    audio_path: Path | None = None,
    *,
    pcm_audio: tuple[np.ndarray, int] | None = None,
) -> list[SubtitleSpan]:
    """将短句列表与 TTS 时间边界对齐；无词级边界时结合标点权重与音频换气停顿吸附。"""
    lines = _split_display_lines(text)
    if not lines:
        return []

    if boundaries:
        flat_times: list[tuple[float, float]] = []
        for s, e, tok in boundaries:
            clean = re.sub(r"[\s，。！？；、：“”\"'（）()·—\-]", "", tok)
            if not clean:
                continue
            step = (e - s) / len(clean)
            for idx in range(len(clean)):
                flat_times.append((s + idx * step, s + (idx + 1) * step))

        total_chars = sum(len(re.sub(r"[\s，。！？；、：“”\"'（）()·—-]", "", ln)) for ln in lines)
        if flat_times and abs(len(flat_times) - total_chars) <= max(6, int(total_chars * 0.35)):
            spans: list[SubtitleSpan] = []
            cursor = 0
            for idx, ln in enumerate(lines):
                n = max(1, len(re.sub(r"[\s，。！？；、：“”\"'（）()·—-]", "", ln)))
                start_i = min(cursor, len(flat_times) - 1)
                end_i = min(cursor + n - 1, len(flat_times) - 1)
                if idx == len(lines) - 1:
                    end_i = len(flat_times) - 1
                s_t = flat_times[start_i][0]
                e_t = flat_times[end_i][1]
                if spans and s_t < spans[-1].end:
                    s_t = spans[-1].end
                spans.append(SubtitleSpan(start=round(s_t, 3), end=round(max(e_t, s_t + 0.3), 3), text=ln))
                cursor += n
            if spans:
                spans[-1].end = round(max(spans[-1].end, total_dur), 3)
            return spans

    # 按字数 + 标点停顿权重估算每句时长，再用真实停顿位置精修切点
    def _line_weight(ln: str) -> float:
        base = float(max(2, len(re.sub(r"\s+", "", ln))))
        base += ln.count("，") * 1.2 + ln.count("、") * 0.8 + ln.count("——") * 1.4
        if ln[-1] in "。！？；":
            base += 2.2
        return base

    weights = [_line_weight(ln) for ln in lines]
    total_w = sum(weights)
    usable = max(0.5, total_dur - 0.16)
    approx_cuts: list[float] = []
    acc = 0.08
    for w in weights[:-1]:
        acc += usable * (w / total_w)
        approx_cuts.append(acc)

    cuts = (
        _snap_to_pauses(audio_path, approx_cuts, total_dur, pcm_audio=pcm_audio)
        if (audio_path or pcm_audio is not None)
        else approx_cuts
    )
    points = [0.08, *cuts, round(total_dur, 3)]
    spans = []
    for ln, s_t, e_t in zip(lines, points[:-1], points[1:]):
        spans.append(SubtitleSpan(start=round(s_t, 3), end=round(max(e_t, s_t + 0.25), 3), text=ln))
    return spans


async def _edge_tts_synth(text: str, out_mp3: Path, voice: str, rate: str) -> list[tuple[float, float, str]]:
    import edge_tts

    comm = edge_tts.Communicate(text, voice=voice, rate=rate, boundary="WordBoundary")
    boundaries: list[tuple[float, float, str]] = []
    audio_chunks: list[bytes] = []
    async for chunk in comm.stream():
        ctype = chunk.get("type")
        if ctype == "audio":
            audio_chunks.append(chunk["data"])
        elif ctype in ("WordBoundary", "SentenceBoundary"):
            offset_s = chunk["offset"] / 10_000_000.0
            dur_s = chunk["duration"] / 10_000_000.0
            boundaries.append((offset_s, offset_s + dur_s, chunk.get("text", "")))
    if not audio_chunks:
        raise RuntimeError("edge-tts 未返回任何音频数据")
    out_mp3.parent.mkdir(parents=True, exist_ok=True)
    out_mp3.write_bytes(b"".join(audio_chunks))
    return boundaries


def _load_qwen_model(model_path: str):
    global _QWEN_MODEL, _QWEN_MODEL_PATH
    if _QWEN_MODEL is not None and _QWEN_MODEL_PATH == model_path:
        return _QWEN_MODEL
    from mlx_audio.tts.utils import load_model

    # 切换 CustomVoice / Base 模型时先释放旧引用，再按新路径加载并缓存
    _QWEN_MODEL = None
    _QWEN_MODEL_PATH = None
    _QWEN_MODEL = load_model(model_path)
    _QWEN_MODEL_PATH = model_path
    return _QWEN_MODEL


def _spoken_char_count(text: str) -> int:
    return max(1, len(re.sub(r"[\s，。！？；、：“”\"'（）()·—\-]", "", text)))


def _split_synth_chunks(text: str, max_chars: int = 48) -> list[str]:
    """把长解说按句号/分号拆成 25-48 字短块分段合成，彻底避免 Qwen3-TTS 长文本情绪漂移与大口吸气。"""
    sents = [s.strip() for s in re.split(r"(?<=[。！？；])", text.strip()) if s.strip()]
    if not sents:
        return [text.strip()]
    chunks: list[str] = []
    buf = ""
    for s in sents:
        if buf and len(buf) + len(s) > max_chars:
            chunks.append(buf)
            buf = s
        else:
            buf += s
    if buf:
        chunks.append(buf)
    return chunks


def _trim_qwen_wav(audio: np.ndarray, sr: int) -> np.ndarray:
    """温和裁剪首尾静音，尾部保留 280ms 保护区杜绝吞尾字。"""
    nz = np.flatnonzero(np.abs(audio) > 0.005)
    if len(nz) > 0:
        head_pad = int(0.06 * sr)
        tail_pad = int(0.28 * sr)
        return audio[max(0, int(nz[0]) - head_pad) : min(len(audio), int(nz[-1]) + tail_pad)]
    return audio


def _apply_atempo(wav: np.ndarray, sr: int, tempo: float) -> np.ndarray:
    """对音频做 atempo 变速，调用前强制保留 >= 250ms 尾部静音防止 WSOLA 吃尾字。"""
    if abs(tempo - 1.0) <= 0.02:
        return wav
    # 尾部追加 280ms 零静音（叠加已有余音确保 >= 250ms）再过 atempo，防止 WSOLA 窗口吃掉最后一个音节
    padded = np.concatenate([wav, np.zeros(int(0.28 * sr), dtype=np.float32)])
    pcm16 = (np.clip(padded, -1.0, 1.0) * 32767.0).astype(np.int16).tobytes()
    proc = subprocess.run(
        [
            "ffmpeg", "-v", "error",
            "-f", "s16le", "-ar", str(sr), "-ac", "1", "-i", "pipe:0",
            "-af", f"atempo={tempo:.3f}",
            "-f", "s16le", "-ar", str(sr), "-ac", "1", "pipe:1",
        ],
        input=pcm16,
        capture_output=True,
        check=True,
    )
    out = np.frombuffer(proc.stdout, dtype=np.int16).astype(np.float32) / 32768.0
    nz = np.flatnonzero(np.abs(out) > 0.004)
    if len(nz) > 0:
        out = out[: min(len(out), int(nz[-1]) + int(0.18 * sr))]
    return out


def _synth_qwen_one_chunk(
    model,
    chunk_text: str,
    speaker: str,
    instruct: str,
    temperature: float,
    top_p: float,
    seed: int,
    max_retries: int = 5,
    ref_audio: Path | str | None = None,
    ref_text: str | None = None,
) -> tuple[np.ndarray, int]:
    import mlx.core as mx

    chars = _spoken_char_count(chunk_text)
    best_audio = None
    best_sr = 24000
    best_err = 1e9

    for attempt in range(max_retries):
        mx.random.seed(seed + attempt * 17)
        temp = min(0.70, temperature + attempt * 0.06)
        if ref_audio is not None:
            parts = list(
                model.generate(
                    text=chunk_text,
                    lang_code="chinese",
                    ref_audio=str(ref_audio),
                    ref_text=ref_text,
                    temperature=temp,
                    top_p=top_p,
                    verbose=False,
                )
            )
        else:
            parts = list(
                model.generate_custom_voice(
                    text=chunk_text,
                    speaker=speaker,
                    language="Chinese",
                    instruct=instruct,
                    temperature=temp,
                    top_p=top_p,
                )
            )
        if not parts:
            continue
        sr = int(parts[0].sample_rate)
        audio = _trim_qwen_wav(
            np.concatenate([np.asarray(c.audio, dtype=np.float32).reshape(-1) for c in parts]),
            sr,
        )
        raw_dur = max(0.2, len(audio) / sr)
        actual_cps = chars / raw_dur
        err = abs(actual_cps - 3.7)
        if err < best_err:
            best_audio, best_sr, best_err = audio, sr, err
        if 2.5 <= actual_cps <= 4.7:
            best_audio, best_sr = audio, sr
            break

    if best_audio is None:
        raise RuntimeError(f"Qwen3-TTS 未返回音频数据: {chunk_text[:20]}")
    return best_audio, best_sr


def _qwen3_tts_synth(
    text: str,
    out_audio: Path,
    speaker: str,
    instruct: str,
    model_path: str,
    temperature: float = 0.45,
    top_p: float = 0.88,
    seed: int = 42,
    target_cps: float = DEFAULT_QWEN_TARGET_CPS,
    max_retries: int = 5,
    ref_audio: Path | str | None = None,
    ref_text: str | None = None,
) -> list[tuple[float, float, str]]:
    """按短句分段合成并拼接，同时返回精确的句块级时间边界供字幕对齐。"""
    model = _load_qwen_model(model_path)
    sub_texts = _split_synth_chunks(text, max_chars=48)

    gap_s = 0.18
    sr = 24000
    chunk_wavs: list[np.ndarray] = []
    chunk_meta: list[tuple[str, float]] = []

    for sub in sub_texts:
        wav, sr = _synth_qwen_one_chunk(
            model,
            sub,
            speaker,
            instruct,
            temperature,
            top_p,
            seed,
            max_retries=max_retries,
            ref_audio=ref_audio,
            ref_text=ref_text,
        )
        # 每块独立做轻微均速校正，保证块与块之间语速完全一致
        sub_chars = _spoken_char_count(sub)
        raw_dur = max(0.25, len(wav) / sr)
        actual_cps = sub_chars / raw_dur
        tempo = max(0.92, min(1.34, target_cps / actual_cps)) if target_cps > 0 else 1.0
        wav = _apply_atempo(wav, sr, tempo)
        # 统一每块 RMS，消除段内音量跳动
        rms = float(np.sqrt(np.mean(wav ** 2) + 1e-10))
        if rms > 1e-4:
            wav = wav * (0.12 / rms)
        chunk_wavs.append(wav)
        chunk_meta.append((sub, len(wav) / sr))

    # 拼接各短块 + 0.18s 自然气口 + 末尾 0.20s 保护尾音
    pieces: list[np.ndarray] = []
    boundaries: list[tuple[float, float, str]] = []
    cursor = 0.0
    gap = np.zeros(int(gap_s * sr), dtype=np.float32)
    for idx, (wav, (sub, d_s)) in enumerate(zip(chunk_wavs, chunk_meta)):
        pieces.append(wav)
        boundaries.append((cursor, cursor + d_s, sub))
        cursor += d_s
        if idx < len(chunk_wavs) - 1:
            pieces.append(gap)
            cursor += gap_s
    pieces.append(np.zeros(int(0.20 * sr), dtype=np.float32))

    full = np.concatenate(pieces)
    peak = float(np.max(np.abs(full))) if len(full) else 0.0
    if peak > 0.96:
        full = full * (0.94 / peak)

    out_audio.parent.mkdir(parents=True, exist_ok=True)
    pcm16 = (np.clip(full, -1.0, 1.0) * 32767.0).astype(np.int16).tobytes()
    proc = subprocess.run(
        [
            "ffmpeg", "-y", "-v", "error",
            "-f", "s16le", "-ar", str(sr), "-ac", "1", "-i", "pipe:0",
            "-af", "loudnorm=I=-16:TP=-1.5:LRA=8",
            "-ar", "44100", "-b:a", "192k", str(out_audio),
        ],
        input=pcm16,
        capture_output=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"Qwen3-TTS 音频转码失败: {proc.stderr.decode(errors='ignore')[-1000:]}")
    return boundaries


def _split_audio_by_silences(
    wav: np.ndarray,
    sr: int,
    expected_segments: int,
    min_silence_s: float = 0.35,
    thresh_ratio: float = 0.025,
) -> list[tuple[int, int]] | None:
    """按静音间隔将连续波形切分为指定段数；段数匹配时返回起止采样点列表，不匹配返回 None。"""
    if expected_segments <= 0 or sr <= 0:
        return None
    flat = np.asarray(wav, dtype=np.float32).reshape(-1)
    if len(flat) == 0:
        return None

    hop = max(1, int(0.01 * sr))
    n_frames = len(flat) // hop
    if n_frames == 0:
        peak = float(np.max(np.abs(flat)))
        return [(0, len(flat))] if (expected_segments == 1 and peak > 1e-6) else None

    frames = flat[: n_frames * hop].reshape(n_frames, hop)
    frame_rms = np.sqrt(np.mean(frames ** 2, axis=1))
    max_rms = float(np.max(frame_rms))
    if max_rms <= 1e-6:
        return None

    is_sil = frame_rms < (max_rms * thresh_ratio)
    sil_runs: list[tuple[int, int]] = []
    in_run = False
    run_start = 0
    for i, val in enumerate(is_sil):
        if val and not in_run:
            in_run = True
            run_start = i
        elif not val and in_run:
            in_run = False
            sil_runs.append((run_start, i))
    if in_run:
        sil_runs.append((run_start, n_frames))

    start_sample = sil_runs[0][1] * hop if (sil_runs and sil_runs[0][0] == 0) else 0
    end_sample = sil_runs[-1][0] * hop if (sil_runs and sil_runs[-1][1] == n_frames) else len(flat)
    if end_sample <= start_sample:
        return None

    if expected_segments == 1:
        return [(start_sample, end_sample)]

    min_sil_frames = max(1, int(round(min_silence_s / (hop / sr))))
    internal = [
        (s, e)
        for s, e in sil_runs
        if s > 0 and e < n_frames and (e - s) >= min_sil_frames
    ]
    if len(internal) != expected_segments - 1:
        return None

    bounds: list[int] = [start_sample]
    for s, e in internal:
        bounds.append(s * hop)
        bounds.append(e * hop)
    bounds.append(end_sample)

    tail_guard = int(0.10 * sr)
    segments = [
        (bounds[2 * i], min(len(flat), bounds[2 * i + 1] + tail_guard))
        for i in range(expected_segments)
    ]
    if any(e <= s for s, e in segments):
        return None
    return segments


def _resolve_qwen_voice_and_extra(
    voice: str | None,
    instruct: str,
    ref_audio: Path | str | None,
    ref_text: str | None,
) -> tuple[str, str]:
    if ref_audio is not None:
        actual_voice = voice if (voice and not voice.startswith("zh-")) else "clone"
    else:
        actual_voice = voice if (voice and not voice.startswith("zh-")) else DEFAULT_QWEN_SPEAKER
    extra = f"{instruct}{_ref_audio_fingerprint_part(ref_audio, ref_text)}"
    return actual_voice, extra


def _write_narration_meta(
    out_mp3: Path,
    *,
    backend: str,
    fp: str,
    voice: str,
    rate: str | None,
    instruct: str | None,
    text: str,
    dur: float,
    subs: list[SubtitleSpan],
    active_dur: float | None = None,
    tail_db: float | None = None,
) -> NarrationClip:
    meta_path = out_mp3.with_suffix(".subs.json")
    payload: dict = {
        "backend": backend,
        "fingerprint": fp,
        "voice": voice,
        "rate": rate if backend == "edge" else None,
        "instruct": instruct if backend == "qwen3" else None,
        "text": text,
        "duration": round(dur, 3),
        "subtitles": [asdict(s) for s in subs],
    }
    if active_dur is not None:
        payload["active_duration"] = round(active_dur, 4)
    if tail_db is not None:
        payload["tail_db"] = tail_db
    meta_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return NarrationClip(audio_path=out_mp3, duration=dur, subtitles=subs)


def _resolve_backend(backend: str | None, ref_audio: Path | str | None) -> str:
    req_backend = (backend or os.environ.get("BOXING_EXPLAIN_TTS_BACKEND", "auto")).lower()
    if req_backend == "auto":
        has_qwen = find_local_qwen_base_tts_model() if ref_audio is not None else find_local_qwen_tts_model()
        return "qwen3" if has_qwen else "edge"
    return req_backend


def _resolve_voice_and_extra(
    req_backend: str,
    voice: str | None,
    rate: str,
    instruct: str,
    ref_audio: Path | str | None,
    ref_text: str | None,
) -> tuple[str, str]:
    if req_backend == "qwen3":
        return _resolve_qwen_voice_and_extra(voice, instruct, ref_audio, ref_text)
    return (voice or DEFAULT_EDGE_VOICE), rate


def synthesize(
    text: str,
    out_mp3: Path,
    voice: str | None = None,
    rate: str = DEFAULT_EDGE_RATE,
    *,
    backend: str | None = None,
    instruct: str = DEFAULT_QWEN_INSTRUCT,
    ref_audio: Path | str | None = None,
    ref_text: str | None = None,
    force: bool = False,
) -> NarrationClip:
    """合成一段中文解说并缓存音频与时间戳。"""
    meta_path = out_mp3.with_suffix(".subs.json")
    raw_backend = (backend or os.environ.get("BOXING_EXPLAIN_TTS_BACKEND", "auto")).lower()

    # auto 模式下先用完整指纹核对既有缓存，避免跳过 rate / instruct 变更检测
    if raw_backend == "auto" and not force and ref_audio is None and out_mp3.exists() and meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        cached_backend = str(meta.get("backend", "edge")).lower()
        c_voice, c_extra = _resolve_voice_and_extra(cached_backend, voice, rate, instruct, ref_audio, ref_text)
        if meta.get("fingerprint") == _fingerprint(cached_backend, text, c_voice, c_extra):
            subs = [SubtitleSpan(**s) for s in meta["subtitles"]]
            return NarrationClip(audio_path=out_mp3, duration=float(meta["duration"]), subtitles=subs)

    req_backend = _resolve_backend(raw_backend, ref_audio)
    actual_voice, extra = _resolve_voice_and_extra(req_backend, voice, rate, instruct, ref_audio, ref_text)

    fp = _fingerprint(req_backend, text, actual_voice, extra)
    if not force and out_mp3.exists() and meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("fingerprint") == fp:
            subs = [SubtitleSpan(**s) for s in meta["subtitles"]]
            return NarrationClip(audio_path=out_mp3, duration=float(meta["duration"]), subtitles=subs)

    boundaries: list[tuple[float, float, str]] = []
    if req_backend == "qwen3":
        if ref_audio is not None:
            model_path = find_local_qwen_base_tts_model()
            if not model_path:
                raise RuntimeError(
                    "未在本机找到 Qwen3-TTS Base 模型，请设置 BOXING_EXPLAIN_QWEN_BASE_TTS_MODEL"
                )
        else:
            model_path = find_local_qwen_tts_model()
            if not model_path:
                raise RuntimeError("未在本机找到 Qwen3-TTS 模型，请设置 BOXING_EXPLAIN_QWEN_TTS_MODEL 或切换到 backend='edge'")
        boundaries = _qwen3_tts_synth(
            text,
            out_mp3,
            speaker=actual_voice,
            instruct=instruct,
            model_path=model_path,
            ref_audio=ref_audio,
            ref_text=ref_text,
        )
    else:
        boundaries = asyncio.run(_edge_tts_synth(text, out_mp3, actual_voice, rate))

    dur = probe_duration(out_mp3)
    subs = _align_subtitles(text, dur, boundaries, audio_path=out_mp3)
    active_dur, tail_db = _probe_audio_metrics(out_mp3, dur)
    return _write_narration_meta(
        out_mp3,
        backend=req_backend,
        fp=fp,
        voice=actual_voice,
        rate=rate,
        instruct=instruct,
        text=text,
        dur=dur,
        subs=subs,
        active_dur=active_dur,
        tail_db=tail_db,
    )


def _synth_qwen_batch_raw(
    model,
    texts: list[str],
    speaker: str,
    instruct: str,
    ref_audio: Path | str | None,
    ref_text: str | None,
    temperature: float = 0.45,
    top_p: float = 0.88,
    seed: int = 42,
    continuous_paragraph: bool | None = None,
    stt_model=None,
) -> tuple[list[np.ndarray], int]:
    """同一批次内合成各段原始波形。

    当存在 ref_audio（声纹克隆）且本地可用 Whisper STT（或显式开启 continuous_paragraph）时，
    将整批句子拼成一段连续文本一次性自回归生成（split_pattern='$^'），再通过 Whisper 词级时间戳
    + 能量谷底吸附精准切分，彻底锁死整段音色、音高与情绪连贯性。
    """
    import mlx.core as mx

    use_continuous = (
        bool(continuous_paragraph)
        if continuous_paragraph is not None
        else (ref_audio is not None and len(texts) > 1 and _can_use_continuous_paragraph_align())
    )

    if ref_audio is not None and use_continuous and len(texts) > 1:
        clean_texts = [re.sub(r"\s*\n+\s*", " ", t.strip()) for t in texts]
        paragraph = "".join(
            t if t[-1] in "。！？；" else f"{t}。"
            for t in clean_texts
            if t
        )
        para_temp = min(temperature, 0.30)
        para_top_p = min(top_p, 0.85)
        for attempt in range(3):
            mx.random.seed(seed + attempt * 23)
            parts = list(
                model.generate(
                    text=paragraph,
                    lang_code="chinese",
                    ref_audio=str(ref_audio),
                    ref_text=ref_text,
                    split_pattern="$^",
                    temperature=min(0.42, para_temp + attempt * 0.05),
                    top_p=para_top_p,
                    verbose=False,
                )
            )
            if not parts:
                continue
            sr = int(parts[0].sample_rate)
            full_raw = np.concatenate([np.asarray(p.audio, dtype=np.float32).reshape(-1) for p in parts])
            aligned = _align_paragraph_with_whisper(full_raw, sr, texts, stt_model=stt_model)
            if aligned is not None:
                slices, cer = aligned
                print(f"  [tts] 段落连续生成 + Whisper 词级对齐切分成功（{len(texts)} 句 / {len(paragraph)} 字 / CER={cer:.1%}）")
                return slices, sr
            print(f"  [tts] 段落连续对齐未达阈值（尝试 {attempt + 1}/3），重新采样...")

    if ref_audio is not None:
        clean_texts = [re.sub(r"\s*\n+\s*", " ", t.strip()) for t in texts]
        mx.random.seed(seed)
        parts = list(
            model.generate(
                text="\n".join(clean_texts),
                lang_code="chinese",
                ref_audio=str(ref_audio),
                ref_text=ref_text,
                split_pattern="\n",
                temperature=min(temperature, 0.32),
                top_p=min(top_p, 0.85),
                verbose=False,
            )
        )
        if parts:
            sr = int(parts[0].sample_rate)
            if len(parts) == len(texts):
                return [_trim_qwen_wav(np.asarray(p.audio, dtype=np.float32).reshape(-1), sr) for p in parts], sr
            full_raw = np.concatenate([np.asarray(p.audio, dtype=np.float32).reshape(-1) for p in parts])
            bounds = _split_audio_by_silences(full_raw, sr, len(texts))
            if bounds is not None:
                return [_trim_qwen_wav(full_raw[s:e], sr) for s, e in bounds], sr

    # CustomVoice 或 split_pattern 未精准对齐时，使用同一已加载模型逐段合成
    seg_wavs: list[np.ndarray] = []
    sr = 24000
    for text in texts:
        sub_texts = _split_synth_chunks(text, max_chars=48)
        sub_wavs: list[np.ndarray] = []
        for sub in sub_texts:
            w, sr = _synth_qwen_one_chunk(
                model, sub, speaker, instruct, temperature, top_p, seed,
                ref_audio=ref_audio, ref_text=ref_text,
            )
            sub_wavs.append(w)
        if len(sub_wavs) == 1:
            seg_wavs.append(sub_wavs[0])
        else:
            gap = np.zeros(int(0.18 * sr), dtype=np.float32)
            pieces: list[np.ndarray] = []
            for idx, w in enumerate(sub_wavs):
                pieces.append(w)
                if idx < len(sub_wavs) - 1:
                    pieces.append(gap)
            seg_wavs.append(np.concatenate(pieces))
    return seg_wavs, sr


def synthesize_batch(
    items: list[tuple[str, Path]],
    *,
    voice: str | None = None,
    rate: str = DEFAULT_EDGE_RATE,
    backend: str | None = None,
    instruct: str = DEFAULT_QWEN_INSTRUCT,
    ref_audio: Path | str | None = None,
    ref_text: str | None = None,
    force: bool = False,
    pause_seconds: float = 0.65,
    max_batch_chars: int = 240,
    continuous_paragraph: bool | None = None,
) -> list[NarrationClip]:
    """整回合批量连续合成：同批共享音色、全局语速校正与统一响度标准化后按段切割输出。"""
    if not items:
        return []

    req_backend = _resolve_backend(backend, ref_audio)

    if req_backend != "qwen3":
        return [
            synthesize(
                text,
                out_mp3,
                voice=voice,
                rate=rate,
                backend=req_backend,
                instruct=instruct,
                ref_audio=ref_audio,
                ref_text=ref_text,
                force=force,
            )
            for text, out_mp3 in items
        ]

    use_continuous = (
        bool(continuous_paragraph)
        if continuous_paragraph is not None
        else (ref_audio is not None and _can_use_continuous_paragraph_align())
    )
    eff_max_batch_chars = min(max_batch_chars, 135) if use_continuous else max_batch_chars

    actual_voice, extra = _resolve_qwen_voice_and_extra(voice, instruct, ref_audio, ref_text)
    if use_continuous:
        extra = f"{extra}|para=whisper_v1"
    fps = [_fingerprint(req_backend, text, actual_voice, extra) for text, _ in items]

    # 按 eff_max_batch_chars 分组
    batches: list[list[int]] = []
    cur_batch: list[int] = []
    cur_chars = 0
    for idx, (text, _) in enumerate(items):
        t_len = len(text.strip())
        if cur_batch and cur_chars + t_len > eff_max_batch_chars:
            batches.append(cur_batch)
            cur_batch = []
            cur_chars = 0
        cur_batch.append(idx)
        cur_chars += t_len
    if cur_batch:
        batches.append(cur_batch)

    results: list[NarrationClip | None] = [None] * len(items)
    model = None

    for batch_indices in batches:
        # 保留指纹缓存：整批全部命中则直接返回，任意段缺失或指纹变更则重跑该批次
        all_cached = True
        if not force:
            for idx in batch_indices:
                _, out_mp3 = items[idx]
                meta_path = out_mp3.with_suffix(".subs.json")
                if not (out_mp3.exists() and meta_path.exists()):
                    all_cached = False
                    break
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                if meta.get("fingerprint") != fps[idx]:
                    all_cached = False
                    break
        else:
            all_cached = False

        if all_cached:
            for idx in batch_indices:
                _, out_mp3 = items[idx]
                meta = json.loads(out_mp3.with_suffix(".subs.json").read_text(encoding="utf-8"))
                subs = [SubtitleSpan(**s) for s in meta["subtitles"]]
                results[idx] = NarrationClip(audio_path=out_mp3, duration=float(meta["duration"]), subtitles=subs)
            continue

        if model is None:
            if ref_audio is not None:
                model_path = find_local_qwen_base_tts_model()
                if not model_path:
                    raise RuntimeError(
                        "未在本机找到 Qwen3-TTS Base 模型，请设置 BOXING_EXPLAIN_QWEN_BASE_TTS_MODEL"
                    )
            else:
                model_path = find_local_qwen_tts_model()
                if not model_path:
                    raise RuntimeError(
                        "未在本机找到 Qwen3-TTS 模型，请设置 BOXING_EXPLAIN_QWEN_TTS_MODEL 或切换到 backend='edge'"
                    )
            model = _load_qwen_model(model_path)

        batch_texts = [items[idx][0] for idx in batch_indices]
        seg_wavs, sr = _synth_qwen_batch_raw(
            model, batch_texts, actual_voice, instruct, ref_audio, ref_text,
            continuous_paragraph=use_continuous,
        )

        # 全局统一目标语速校正；连续段落模式下将每句发声语速温和收敛到同一基线（保留 >= 250ms 尾静音防吞字）
        total_chars = sum(_spoken_char_count(t) for t in batch_texts)
        total_dur = sum(max(0.25, len(w) / sr) for w in seg_wavs)
        global_cps = total_chars / max(0.25, total_dur)
        global_tempo = max(0.92, min(1.34, DEFAULT_QWEN_TARGET_CPS / global_cps))
        target_active_cps = 5.50

        tempo_wavs: list[np.ndarray] = []
        for seg_text, wav in zip(batch_texts, seg_wavs):
            seg_tempo = global_tempo
            if use_continuous:
                active_s = _active_speech_duration_from_pcm(wav, max(0.25, len(wav) / sr), sr=sr)
                seg_active_cps = _spoken_char_count(seg_text) / max(0.25, active_s)
                if abs(seg_active_cps * global_tempo - target_active_cps) / target_active_cps > 0.06:
                    seg_tempo = max(0.88, min(1.34, target_active_cps / max(1.0, seg_active_cps)))
            w = _apply_atempo(wav, sr, seg_tempo)
            rms = float(np.sqrt(np.mean(w ** 2) + 1e-10))
            if rms > 1e-4:
                w = w * (0.12 / rms)
            tempo_wavs.append(w)

        # 插入 pause_seconds 静音拼成整轨，记录精确段边界（秒）
        pause_n = max(0, int(round(pause_seconds * sr)))
        pause_arr = np.zeros(pause_n, dtype=np.float32)
        pieces: list[np.ndarray] = []
        exact_bounds_s: list[tuple[float, float]] = []
        cursor_n = 0
        for i, w in enumerate(tempo_wavs):
            pieces.append(w)
            exact_bounds_s.append((cursor_n / sr, (cursor_n + len(w)) / sr))
            cursor_n += len(w)
            if i < len(tempo_wavs) - 1 and pause_n > 0:
                pieces.append(pause_arr)
                cursor_n += pause_n

        full = np.concatenate(pieces)
        peak = float(np.max(np.abs(full))) if len(full) else 0.0
        if peak > 0.96:
            full = full * (0.94 / peak)

        # 整轨统一响度标准化（loudnorm=I=-16:TP=-1.5:LRA=8）
        out_sr = 44100
        pcm16 = (np.clip(full, -1.0, 1.0) * 32767.0).astype(np.int16).tobytes()
        proc = subprocess.run(
            [
                "ffmpeg", "-v", "error",
                "-f", "s16le", "-ar", str(sr), "-ac", "1", "-i", "pipe:0",
                "-af", "loudnorm=I=-16:TP=-1.5:LRA=8",
                "-f", "s16le", "-ar", str(out_sr), "-ac", "1", "pipe:1",
            ],
            input=pcm16,
            capture_output=True,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"Qwen3-TTS 批量响度标准化失败: {proc.stderr.decode(errors='ignore')[-1000:]}")
        norm_wav = np.frombuffer(proc.stdout, dtype=np.int16).astype(np.float32) / 32768.0

        # 优先按静音间隔精准切割，段数不匹配时回退到精确段边界切割
        cut_bounds = _split_audio_by_silences(
            norm_wav,
            out_sr,
            len(batch_indices),
            min_silence_s=max(0.25, pause_seconds * 0.6),
        )
        if cut_bounds is None:
            cut_bounds = [
                (
                    max(0, min(len(norm_wav), int(round(s_t * out_sr)))),
                    max(0, min(len(norm_wav), int(round(e_t * out_sr)))),
                )
                for s_t, e_t in exact_bounds_s
            ]

        tail_sil = np.zeros(int(0.16 * out_sr), dtype=np.float32)
        for idx, (s_i, e_i) in zip(batch_indices, cut_bounds):
            text, out_mp3 = items[idx]
            seg = np.concatenate([norm_wav[s_i:e_i], tail_sil])
            out_mp3.parent.mkdir(parents=True, exist_ok=True)
            seg_pcm = (np.clip(seg, -1.0, 1.0) * 32767.0).astype(np.int16).tobytes()
            enc = subprocess.run(
                [
                    "ffmpeg", "-y", "-v", "error",
                    "-f", "s16le", "-ar", str(out_sr), "-ac", "1", "-i", "pipe:0",
                    "-ar", str(out_sr), "-b:a", "192k", str(out_mp3),
                ],
                input=seg_pcm,
                capture_output=True,
            )
            if enc.returncode != 0:
                raise RuntimeError(f"Qwen3-TTS 分段转码失败: {enc.stderr.decode(errors='ignore')[-1000:]}")
            dur = probe_duration(out_mp3)
            subs = _align_subtitles(text, dur, [], pcm_audio=(seg, out_sr))
            active_dur = _active_speech_duration_from_pcm(seg, dur, sr=out_sr)
            tail_db = _tail_db_from_pcm(seg, sr=out_sr)
            results[idx] = _write_narration_meta(
                out_mp3,
                backend=req_backend,
                fp=fps[idx],
                voice=actual_voice,
                rate=rate,
                instruct=instruct,
                text=text,
                dur=dur,
                subs=subs,
                active_dur=active_dur,
                tail_db=tail_db,
            )

    return [r for r in results if r is not None]


# ---------- TTS Stage 独立封装（NarrationManifest + 可选 ASR 回译校验） ----------

def _decode_pcm_16k(audio_path: Path) -> np.ndarray:
    sr = 16000
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(audio_path), "-ac", "1", "-ar", str(sr), "-f", "s16le", "-"],
        capture_output=True,
        check=True,
    ).stdout
    return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0


def _tail_db_from_pcm(pcm: np.ndarray, *, sr: int = 16000, window_ms: int = 80) -> float:
    n = max(1, int(sr * window_ms / 1000.0))
    tail = pcm[-n:] if len(pcm) >= n else pcm
    if len(tail) == 0:
        return -100.0
    rms = float(np.sqrt(np.mean(tail ** 2) + 1e-12))
    return round(float(20.0 * np.log10(rms)), 2)


def _active_speech_duration_from_pcm(
    pcm: np.ndarray,
    fallback_dur: float,
    *,
    sr: int = 16000,
    silence_db: float = -40.0,
) -> float:
    hop = int(sr * 0.02)  # 20ms 帧长
    n_frames = len(pcm) // hop
    if n_frames < 2:
        return max(0.2, fallback_dur)
    frames = pcm[: n_frames * hop].reshape(n_frames, hop)
    frame_db = 20.0 * np.log10(np.sqrt(np.mean(frames ** 2, axis=1) + 1e-12))
    voiced = frame_db > silence_db
    idx = np.where(voiced)[0]
    if len(idx) < 2:
        return max(0.2, fallback_dur)
    bridged = voiced.copy()
    for a_i, b_i in zip(idx[:-1], idx[1:]):
        if b_i - a_i <= 8:  # 桥接 <= 160ms 辅音闭塞间隙，排除句间停顿与首尾静音垫
            bridged[a_i:b_i] = True
    return max(0.2, float(np.sum(bridged)) * 0.02)


def _probe_audio_metrics(
    audio_path: Path,
    fallback_dur: float,
    *,
    window_ms: int = 80,
    silence_db: float = -40.0,
) -> tuple[float, float | None]:
    """单次 16kHz 解码同时提取有效发声时长与末尾响度，避免重复拉起 ffmpeg。"""
    if not audio_path.exists():
        return max(0.2, fallback_dur), None
    try:
        pcm = _decode_pcm_16k(audio_path)
    except Exception:
        return max(0.2, fallback_dur), None
    active = _active_speech_duration_from_pcm(pcm, fallback_dur, sr=16000, silence_db=silence_db)
    tail_db = _tail_db_from_pcm(pcm, sr=16000, window_ms=window_ms)
    return active, tail_db


def _probe_tail_db(audio_path: Path, window_ms: int = 80) -> float:
    """计算音频末尾 window_ms 的 RMS 响度（dB），用于自动拦截吞尾字截断。"""
    return _tail_db_from_pcm(_decode_pcm_16k(audio_path), sr=16000, window_ms=window_ms)


def _probe_active_speech_duration(
    audio_path: Path,
    fallback_dur: float,
    silence_db: float = -40.0,
) -> float:
    """测量剥离首尾静音保护垫（Redline #4 ≥250ms 尾静音）后的真实发声跨度（秒）。"""
    if not audio_path.exists():
        return max(0.2, fallback_dur)
    try:
        pcm = _decode_pcm_16k(audio_path)
    except Exception:
        return max(0.2, fallback_dur)
    return _active_speech_duration_from_pcm(pcm, fallback_dur, sr=16000, silence_db=silence_db)


def collect_round_narration_tasks(
    analysis,
    round_dir: Path,
    *,
    min_confidence: str = "medium",
) -> list[tuple[str, str, Path]]:
    """按统一语义键收集整回合待合成配音任务：(key, text, out_mp3)。"""
    conf_rank = {"low": 0, "medium": 1, "high": 2}
    min_rank = conf_rank.get(min_confidence, 1)
    moments = sorted(
        (m for m in analysis.moments if m.enabled and conf_rank[m.confidence] >= min_rank),
        key=lambda m: m.end,
    )
    narr_dir = round_dir / "narration"
    tasks: list[tuple[str, str, Path]] = []

    if analysis.commentary:
        for i, line in enumerate(analysis.commentary, 1):
            tasks.append((f"live_{i:02d}", line.text, narr_dir / f"live_{i:02d}.mp3"))
    else:
        tasks.append(("intro", analysis.intro_narration, narr_dir / "intro.mp3"))

    for i, m in enumerate(moments, 1):
        if m.beats:
            for j, b in enumerate(m.beats, 1):
                tasks.append((f"moment_{i:02d}_b{j:02d}", b.text, narr_dir / f"moment_{i:02d}_b{j:02d}.mp3"))
        else:
            tasks.append((f"moment_{i:02d}", m.narration, narr_dir / f"moment_{i:02d}.mp3"))

    if analysis.outro_narration and analysis.outro_narration.strip():
        tasks.append(("outro", analysis.outro_narration, narr_dir / "outro.mp3"))
    return tasks


def _build_narration_item(
    key: str,
    text: str,
    audio_path: Path,
    dur: float,
    subtitles: list[SubtitleSpan] | list[dict],
    round_dir: Path,
    *,
    meta: dict | None = None,
):
    from .schemas import NarrationItem, SubtitleSpanModel

    cached_active = meta.get("active_duration") if meta else None
    cached_tail = meta.get("tail_db") if meta else None
    if cached_active is not None and cached_tail is not None:
        active_dur = max(0.2, float(cached_active))
        tail_db: float | None = float(cached_tail)
    else:
        active_dur, tail_db = _probe_audio_metrics(audio_path, dur)

    chars = _spoken_char_count(text)
    cps = round(chars / active_dur, 2)
    try:
        rel_path = str(audio_path.resolve().relative_to(round_dir.resolve()))
    except ValueError:
        rel_path = str(audio_path)

    sub_models = [
        SubtitleSpanModel(start=s.start, end=s.end, text=s.text)
        if isinstance(s, SubtitleSpan)
        else SubtitleSpanModel(**s)
        for s in subtitles
    ]
    return NarrationItem(
        key=key,
        text=text,
        audio_path=rel_path,
        duration=round(dur, 3),
        cps=cps,
        tail_db=tail_db,
        needs_human_listen=bool(tail_db is not None and tail_db > -22.0),
        subtitles=sub_models,
    )


def synthesize_round(
    analysis,
    round_dir: Path,
    *,
    voice: str | None = None,
    rate: str = DEFAULT_EDGE_RATE,
    backend: str | None = None,
    instruct: str = DEFAULT_QWEN_INSTRUCT,
    ref_audio: Path | str | None = None,
    ref_text: str | None = None,
    min_confidence: str = "medium",
    force: bool = False,
    asr_check: bool = False,
):
    """独立 TTS Stage：用 synthesize_batch 批量合成整回合配音并输出 narration/manifest.json。"""
    from .schemas import NarrationManifest

    tasks = collect_round_narration_tasks(analysis, round_dir, min_confidence=min_confidence)
    clips = synthesize_batch(
        [(text, out_mp3) for _, text, out_mp3 in tasks],
        voice=voice,
        rate=rate,
        backend=backend,
        instruct=instruct,
        ref_audio=ref_audio,
        ref_text=ref_text,
        force=force,
    )

    req_backend = _resolve_backend(backend, ref_audio)
    resolved_voice, _ = _resolve_voice_and_extra(req_backend, voice, rate, instruct, ref_audio, ref_text)

    items = {}
    for (key, text, _out_mp3), clip in zip(tasks, clips):
        meta_path = clip.audio_path.with_suffix(".subs.json")
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else None
        items[key] = _build_narration_item(
            key, text, clip.audio_path, clip.duration, clip.subtitles, round_dir, meta=meta
        )

    manifest = NarrationManifest(
        round_number=analysis.number,
        backend=req_backend,
        voice=resolved_voice,
        items=items,
    )
    if asr_check:
        manifest = verify_manifest_with_asr(manifest, round_dir)

    manifest_path = round_dir / "narration" / "manifest.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
    return manifest


def load_narration_manifest(round_dir: Path):
    """读取 cache/<slug>/round_XX/narration/manifest.json；不存在时返回 None。"""
    from .schemas import NarrationManifest

    manifest_path = round_dir / "narration" / "manifest.json"
    if not manifest_path.exists():
        return None
    return NarrationManifest.model_validate_json(manifest_path.read_text(encoding="utf-8"))


def build_manifest_from_cache(
    analysis,
    round_dir: Path,
    *,
    min_confidence: str = "medium",
):
    """若整回合 *.mp3 与 *.subs.json 已完整缓存且文本一致，零 GPU 耗时生成 narration/manifest.json。"""
    from .schemas import NarrationManifest

    tasks = collect_round_narration_tasks(analysis, round_dir, min_confidence=min_confidence)
    items = {}
    backend = "cached"
    voice = "cached"
    for key, text, out_mp3 in tasks:
        meta_path = out_mp3.with_suffix(".subs.json")
        if not (out_mp3.exists() and meta_path.exists()):
            return None
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("text") != text:
            return None
        backend = str(meta.get("backend", backend))
        voice = str(meta.get("voice", voice))
        dur = float(meta["duration"])
        items[key] = _build_narration_item(
            key, text, out_mp3, dur, meta.get("subtitles", []), round_dir, meta=meta
        )

    manifest = NarrationManifest(
        round_number=analysis.number,
        backend=backend,
        voice=voice,
        items=items,
    )
    manifest_path = round_dir / "narration" / "manifest.json"
    manifest_path.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
    return manifest


def manifest_item_to_clip(item, round_dir: Path) -> NarrationClip:
    """将 NarrationItem 转为渲染器所需的 NarrationClip。"""
    p = Path(item.audio_path)
    if not p.is_absolute():
        p = round_dir / p
    subs = [SubtitleSpan(start=s.start, end=s.end, text=s.text) for s in item.subtitles]
    return NarrationClip(audio_path=p, duration=item.duration, subtitles=subs)


def _normalize_zh_for_cer(text: str) -> str:
    return re.sub(r"[\s，。！？；、：“”\"'（）()·—\-,.!?;:]", "", text).lower()


def _char_error_rate(ref: str, hyp: str) -> float:
    """计算中文归一化字符错误率（Levenshtein CER）。"""
    r = _normalize_zh_for_cer(ref)
    h = _normalize_zh_for_cer(hyp)
    if not r:
        return 0.0 if not h else 1.0
    prev = list(range(len(h) + 1))
    for i, rc in enumerate(r, 1):
        cur = [i] + [0] * len(h)
        for j, hc in enumerate(h, 1):
            cost = 0 if rc == hc else 1
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
        prev = cur
    return round(prev[-1] / len(r), 3)


def verify_manifest_with_asr(
    manifest,
    round_dir: Path,
    *,
    model_repo: str = "mlx-community/whisper-small-mlx",
    max_cer: float = 0.22,
):
    """可选 P2 闭环：用本地 mlx-whisper 对配音回译校验 CER 与尾字完整性。

    若当前环境未安装 mlx_whisper，则优雅跳过并保持原 manifest 不变。
    """
    try:
        import mlx_whisper  # type: ignore
    except ImportError:
        return manifest

    for item in manifest.items.values():
        audio_p = Path(item.audio_path)
        if not audio_p.is_absolute():
            audio_p = round_dir / audio_p
        if not audio_p.exists():
            continue
        res = mlx_whisper.transcribe(str(audio_p), path_or_hf_repo=model_repo, language="zh")
        hyp = str(res.get("text", "")).strip()
        cer = _char_error_rate(item.text, hyp)
        ref_norm = _normalize_zh_for_cer(item.text)
        hyp_norm = _normalize_zh_for_cer(hyp)
        tail_ok = True
        if len(ref_norm) >= 2:
            tail_ok = ref_norm[-1] in hyp_norm[-3:] if len(hyp_norm) >= 1 else False
        item.asr_cer = cer
        item.asr_tail_ok = tail_ok
        if cer > max_cer or not tail_ok:
            item.needs_human_listen = True
    return manifest
