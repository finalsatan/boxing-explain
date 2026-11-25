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


def _snap_to_pauses(audio_path: Path, approx_cuts: list[float], total_dur: float) -> list[float]:
    """用音频短时能量包络，把估算的字幕切换点吸附到真实的说话换气停顿处。"""
    if not approx_cuts:
        return []
    sr = 8000
    hop_s = 0.04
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

    cuts = _snap_to_pauses(audio_path, approx_cuts, total_dur) if audio_path else approx_cuts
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


def _synth_qwen_one_chunk(
    model,
    chunk_text: str,
    speaker: str,
    instruct: str,
    temperature: float,
    top_p: float,
    seed: int,
    max_retries: int = 5,
) -> tuple[np.ndarray, int]:
    import mlx.core as mx

    chars = _spoken_char_count(chunk_text)
    best_audio = None
    best_sr = 24000
    best_err = 1e9

    for attempt in range(max_retries):
        mx.random.seed(seed + attempt * 17)
        temp = min(0.70, temperature + attempt * 0.06)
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
        audio = np.concatenate([np.asarray(c.audio, dtype=np.float32).reshape(-1) for c in parts])
        # 温和裁剪首尾静音，尾部保留 280ms 保护区杜绝吞尾字
        nz = np.flatnonzero(np.abs(audio) > 0.005)
        if len(nz) > 0:
            head_pad = int(0.06 * sr)
            tail_pad = int(0.28 * sr)
            audio = audio[max(0, int(nz[0]) - head_pad) : min(len(audio), int(nz[-1]) + tail_pad)]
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
            model, sub, speaker, instruct, temperature, top_p, seed, max_retries=max_retries,
        )
        # 每块独立做轻微均速校正，保证块与块之间语速完全一致
        sub_chars = _spoken_char_count(sub)
        raw_dur = max(0.25, len(wav) / sr)
        actual_cps = sub_chars / raw_dur
        tempo = max(0.92, min(1.34, target_cps / actual_cps)) if target_cps > 0 else 1.0
        if abs(tempo - 1.0) > 0.02:
            # 尾部追加 180ms 零静音再过 atempo，防止 WSOLA 窗口吃掉最后一个音节
            padded = np.concatenate([wav, np.zeros(int(0.18 * sr), dtype=np.float32)])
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
            wav = np.frombuffer(proc.stdout, dtype=np.int16).astype(np.float32) / 32768.0
            # 只轻度去掉多余的尾部零填充，保留 160ms 自然尾音
            nz = np.flatnonzero(np.abs(wav) > 0.004)
            if len(nz) > 0:
                wav = wav[: min(len(wav), int(nz[-1]) + int(0.16 * sr))]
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


def synthesize(
    text: str,
    out_mp3: Path,
    voice: str | None = None,
    rate: str = DEFAULT_EDGE_RATE,
    *,
    backend: str | None = None,
    instruct: str = DEFAULT_QWEN_INSTRUCT,
    force: bool = False,
) -> NarrationClip:
    """合成一段中文解说并缓存音频与时间戳。"""
    meta_path = out_mp3.with_suffix(".subs.json")
    req_backend = (backend or os.environ.get("BOXING_EXPLAIN_TTS_BACKEND", "auto")).lower()

    # 解析实际后端：如未显式指定，优先看缓存是否已存在或本地 Qwen3-TTS 是否可用
    if req_backend == "auto":
        if not force and out_mp3.exists() and meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            cached_backend = meta.get("backend", "edge")
            if meta.get("text") == text and (voice is None or meta.get("voice") == voice):
                subs = [SubtitleSpan(**s) for s in meta["subtitles"]]
                return NarrationClip(audio_path=out_mp3, duration=float(meta["duration"]), subtitles=subs)
            req_backend = cached_backend
        if req_backend == "auto":
            req_backend = "qwen3" if find_local_qwen_tts_model() else "edge"

    if req_backend == "qwen3":
        actual_voice = voice if (voice and not voice.startswith("zh-")) else DEFAULT_QWEN_SPEAKER
        extra = instruct
    else:
        actual_voice = voice or DEFAULT_EDGE_VOICE
        extra = rate

    fp = _fingerprint(req_backend, text, actual_voice, extra)
    if not force and out_mp3.exists() and meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("fingerprint") == fp:
            subs = [SubtitleSpan(**s) for s in meta["subtitles"]]
            return NarrationClip(audio_path=out_mp3, duration=float(meta["duration"]), subtitles=subs)

    boundaries: list[tuple[float, float, str]] = []
    if req_backend == "qwen3":
        model_path = find_local_qwen_tts_model()
        if not model_path:
            raise RuntimeError("未在本机找到 Qwen3-TTS 模型，请设置 BOXING_EXPLAIN_QWEN_TTS_MODEL 或切换到 backend='edge'")
        boundaries = _qwen3_tts_synth(text, out_mp3, speaker=actual_voice, instruct=instruct, model_path=model_path)
    else:
        boundaries = asyncio.run(_edge_tts_synth(text, out_mp3, actual_voice, rate))

    dur = probe_duration(out_mp3)
    subs = _align_subtitles(text, dur, boundaries, audio_path=out_mp3)

    meta_path.write_text(
        json.dumps(
            {
                "backend": req_backend,
                "fingerprint": fp,
                "voice": actual_voice,
                "rate": rate if req_backend == "edge" else None,
                "instruct": instruct if req_backend == "qwen3" else None,
                "text": text,
                "duration": round(dur, 3),
                "subtitles": [asdict(s) for s in subs],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return NarrationClip(audio_path=out_mp3, duration=dur, subtitles=subs)
