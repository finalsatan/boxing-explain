"""离线契约测试：boxing-taxonomy@1 / 静态知识库 / Vision 适配层 / 候选发现。

纯离线零网络：HTTP 全部通过注入的 ``http_post`` 模拟；Claude SDK 从不导入。
运行：
``uv run --offline --no-project --python 3.12 --with pytest --with pydantic --with pillow --with numpy \
python -m pytest tests/test_vision_and_discovery.py -v``
"""

from __future__ import annotations

import base64
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image
from pydantic import ValidationError

from boxing_explain.discovery import (
    CandidateSignals,
    MergeProvenance,
    MergedCandidate,
    build_scan_windows,
    hamming_distance,
    image_dhash,
    mark_suspected_replays,
    merge_candidate_drafts,
    rank_and_select_candidates,
    temporal_iou,
)
from boxing_explain.knowledge import (
    TAXONOMY_VERSION,
    CandidateDraft,
    ObservationResult,
    ObservedFact,
    SuggestedReobserve,
    WindowDiscoveryResult,
    get_knowledge_by_id,
    load_knowledge_entries,
    search_knowledge,
    validate_observation_against_manifest,
)
from boxing_explain.vision_adapter import (
    BudgetExceededError,
    BudgetLedger,
    CapabilityUnsupportedError,
    ClaudeVisionAdapter,
    FakeVisionModel,
    GeminiVisionAdapter,
    ImageInput,
    ModelCapabilities,
    QwenOpenAIVisionAdapter,
    Usage,
    VisionCallError,
    VisionFormatError,
    VisionRequest,
    chunk_images_deterministically,
    compute_cache_key,
    create_vision_model,
)

# ---------------------------------------------------------------- 测试夹具


def _gradient_image(shift: int = 0, size: tuple[int, int] = (40, 24)) -> Image.Image:
    width, height = size
    xs = np.arange(width)
    row = ((xs + shift) * 5) % 256
    arr = np.tile(row, (height, 1)).astype(np.uint8)
    return Image.fromarray(arr, mode="L").convert("RGB")


def _images(count: int = 2) -> list[ImageInput]:
    return [
        ImageInput(
            alias=f"F{index + 1:03d}",
            image=_gradient_image(shift=index),
            source_ms=1_000 + 400 * index,
        )
        for index in range(count)
    ]


def _request(count: int = 2, **overrides) -> VisionRequest:
    payload = {
        "request_id": "req-1",
        "stage": "discover_window",
        "system_prompt": "你是体育视频观察助手。",
        "user_text": "寻找具有教学价值的拳击片段。",
        "images": _images(count),
        "manifest_id": "man-1",
    }
    payload.update(overrides)
    return VisionRequest(**payload)


ALIASES = {"F001": 1_250, "F002": 1_600, "F003": 1_900, "F010": 5_500}


def _fact(**overrides) -> dict:
    payload = {
        "fact_id": "fact-1",
        "start_ms": 1_200,
        "end_ms": 1_700,
        "actor_label": "boxer_A",
        "hand": "left",
        "action": "jab",
        "description": "前手从护架直线打出并回到眉骨。",
        "visibility": "clear",
        "certainty": "supported",
        "evidence_aliases": ["F001", "F002"],
    }
    payload.update(overrides)
    return payload


def _observation(**overrides) -> ObservationResult:
    return ObservationResult(facts=[ObservedFact(**_fact(**overrides))])


# ---------------------------------------------------------------- 1. 词典 & 证据校验


def test_taxonomy_version_and_action_vocabulary() -> None:
    assert TAXONOMY_VERSION == "boxing-taxonomy@2"
    with pytest.raises(ValidationError):
        ObservedFact(**_fact(action="superman_punch"))
    with pytest.raises(ValidationError):  # extra="forbid"
        ObservedFact(**_fact(), unexpected="x")


def test_candidate_draft_contract() -> None:
    draft = CandidateDraft(
        start_ms=0,
        end_ms=4_000,
        topic_tags=["punch", "combination"],
        potential="high",
        visibility="clear",
        evidence_aliases=["F001"],
        reason="刺拳接后手直拳。",
    )
    assert draft.replay_suspected is False
    with pytest.raises(ValidationError):  # 证据别名格式
        CandidateDraft(
            start_ms=0,
            end_ms=1_000,
            topic_tags=["punch"],
            potential="low",
            visibility="partial",
            evidence_aliases=["X001"],
            reason="bad alias",
        )
    with pytest.raises(ValidationError):  # 每窗口最多 3 个候选
        WindowDiscoveryResult(candidates=[draft] * 4)
    assert WindowDiscoveryResult(candidates=[]).candidates == []


def test_suggested_reobserve_limits() -> None:
    SuggestedReobserve(
        reason="FAST_MOTION", start_ms=0, end_ms=4_500, target_fps=16, crop_norm_bbox=(0.1, 0.1, 0.5, 0.5)
    )
    with pytest.raises(ValidationError):  # 跨度 > 4500ms
        SuggestedReobserve(reason="FAST_MOTION", start_ms=0, end_ms=4_501, target_fps=16)
    with pytest.raises(ValidationError):  # FPS 越界
        SuggestedReobserve(reason="OCCLUSION", start_ms=0, end_ms=2_000, target_fps=5)
    with pytest.raises(ValidationError):  # 裁剪框过窄
        SuggestedReobserve(
            reason="OCCLUSION", start_ms=0, end_ms=2_000, target_fps=16, crop_norm_bbox=(0.0, 0.0, 0.1, 0.5)
        )


def test_observation_result_capacity() -> None:
    facts = [ObservedFact(**_fact(fact_id=f"fact-{i}")) for i in range(12)]
    assert len(ObservationResult(facts=facts).facts) == 12
    with pytest.raises(ValidationError):
        ObservationResult(facts=facts + [ObservedFact(**_fact(fact_id="fact-13"))])


def test_observation_validation_rejects_out_of_window_time() -> None:
    obs = _observation(start_ms=5_500, end_ms=5_800, evidence_aliases=["F010", "F001"])
    errors = validate_observation_against_manifest(obs, 1_000, 2_000, ALIASES)
    assert errors, "越界事实必须报错"
    assert any("超出观察窗口" in error for error in errors)
    # 绝不静默 clamp：报错时必须保留原始时间值
    assert any("5500" in error for error in errors)


def test_observation_validation_rejects_unknown_alias() -> None:
    obs = _observation(evidence_aliases=["F001", "F999"])
    errors = validate_observation_against_manifest(obs, 1_000, 2_000, ALIASES)
    assert len(errors) == 1
    assert "F999" in errors[0]


def test_observation_validation_requires_two_timed_frames_for_sustained_action() -> None:
    single = _observation(start_ms=1_000, end_ms=1_400, evidence_aliases=["F001"])
    errors = validate_observation_against_manifest(single, 1_000, 2_000, ALIASES)
    assert errors and "2 张" in errors[0]

    # 两张证据但都落在事实区间之外（仅容差内不算）→ 仍然拒绝
    far = _observation(start_ms=1_000, end_ms=1_200, evidence_aliases=["F003", "F010"])
    errors = validate_observation_against_manifest(far, 1_000, 2_000, ALIASES)
    assert errors

    # 静态姿势（< 200ms）单帧即可
    static = _observation(start_ms=1_500, end_ms=1_600, evidence_aliases=["F002"])
    assert validate_observation_against_manifest(static, 1_000, 2_000, ALIASES) == []


def test_observation_validation_accepts_supported_fact() -> None:
    obs = _observation()
    assert validate_observation_against_manifest(obs, 1_000, 2_000, ALIASES) == []


def test_observation_antihallucination_rule() -> None:
    with pytest.raises(ValidationError) as excinfo:
        ObservedFact(**_fact(visibility="poor", action="lead_hook", certainty="supported"))
    assert "反幻觉" in str(excinfo.value)

    with pytest.raises(ValidationError):
        ObservedFact(**_fact(visibility="unknown", action="rear_uppercut", certainty="supported"))

    # 遮挡时可以标 uncertain，或退化为 unspecified / unknown
    ObservedFact(**_fact(visibility="poor", action="lead_hook", certainty="uncertain"))
    ObservedFact(**_fact(visibility="poor", action="punch_unspecified", certainty="supported"))
    ObservedFact(**_fact(visibility="unknown", action="unknown", certainty="unknown"))


# ---------------------------------------------------------------- 2. 静态知识库


def test_knowledge_entries_load_and_cover_core_techniques() -> None:
    entries = load_knowledge_entries()
    assert 14 <= len(entries) <= 24
    assert all(entry.reviewed for entry in entries)
    ids = [entry.knowledge_id for entry in entries]
    assert len(ids) == len(set(ids))
    assert all(entry.knowledge_id.startswith("kb-") for entry in entries)

    covered_codes = {code for entry in entries for code in entry.action_codes}
    assert {
        "jab",
        "cross",
        "lead_hook",
        "rear_hook",
        "lead_uppercut",
        "rear_uppercut",
        "block",
        "parry",
        "slip",
        "duck",
        "step_back",
        "pivot",
        "lateral_step",
    } <= covered_codes

    terms = " ".join(entry.term_en.lower() for entry in entries)
    for keyword in ("jab", "cross", "hook", "uppercut", "parry", "duck", "pivot", "feint"):
        assert keyword in terms

    assert all(entry.definition and entry.amateur_mistake and entry.drill_tip for entry in entries)


def test_knowledge_lookup_and_search() -> None:
    jab = get_knowledge_by_id("kb-jab-001")
    assert jab is not None and jab.term_zh == "刺拳"
    assert get_knowledge_by_id("kb-does-not-exist") is None

    assert search_knowledge(["jab"], limit=1)[0].knowledge_id == "kb-jab-001"
    alias_hits = search_knowledge(["刺拳"])
    assert alias_hits and alias_hits[0].knowledge_id == "kb-jab-001"

    tag_hits = search_knowledge(["body_work"], limit=3)
    assert tag_hits and all("body_work" in entry.topic_tags for entry in tag_hits)
    assert len(tag_hits) <= 3

    assert search_knowledge(["完全不存在的术语zzz"]) == []
    assert search_knowledge(["punch"], limit=0) == []
    assert len(search_knowledge(["punch"], limit=2)) == 2


# ---------------------------------------------------------------- 3. Vision 适配层


class _Recorder:
    """记录请求并顺序回放响应的假 HTTP 传输层。"""

    def __init__(self, responses: list[dict]) -> None:
        self.responses = list(responses)
        self.calls: list[tuple[str, dict, dict]] = []

    def __call__(self, url: str, headers: dict, payload: dict) -> dict:
        self.calls.append((url, dict(headers), payload))
        return self.responses.pop(0)


def _gemini_reply(text: str, request_id: str = "resp-1") -> dict:
    return {
        "candidates": [{"content": {"parts": [{"text": text}]}}],
        "usageMetadata": {"promptTokenCount": 1_500, "candidatesTokenCount": 120},
        "responseId": request_id,
    }


def _qwen_reply(text: str) -> dict:
    return {
        "id": "chatcmpl-1",
        "choices": [{"message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 900, "completion_tokens": 50},
    }


def test_fake_model_parses_dict_and_rule_function() -> None:
    model = FakeVisionModel(
        responses=[{"candidates": [{"start_ms": 0, "end_ms": 5_000, "topic_tags": ["punch"],
                                    "potential": "high", "visibility": "clear",
                                    "evidence_aliases": ["F001"], "reason": "组合拳"}]}]
    )
    result = model.analyze_structured(_request(), WindowDiscoveryResult)
    assert isinstance(result.parsed, WindowDiscoveryResult)
    assert result.cached is False
    assert result.model_id == "fake-vision"
    assert result.provider_request_id == "fake-1"
    assert result.usage.input_tokens and result.usage.estimated is True
    assert model.ledger.calls_used == 1
    assert model.ledger.frames_submitted == 2

    seen: list[tuple[str, str]] = []

    def rule(req: VisionRequest, schema: type) -> dict:
        seen.append((req.request_id, schema.__name__))
        return {"candidates": []}

    rule_model = FakeVisionModel(rule=rule)
    rule_result = rule_model.analyze_structured(_request(), WindowDiscoveryResult)
    assert rule_result.parsed.candidates == []
    assert seen == [("req-1", "WindowDiscoveryResult")]


def test_fake_model_repairs_broken_json_once() -> None:
    model = FakeVisionModel(responses=["{not valid json", {"candidates": []}])
    result = model.analyze_structured(_request(), WindowDiscoveryResult)
    assert result.parsed.candidates == []
    assert model.call_count == 2
    assert model.ledger.calls_used == 2
    assert model.ledger.unknown_usage_calls == 1
    assert model.repair_notes[0] is None
    assert model.repair_notes[1] and "Schema" in model.repair_notes[1]


def test_fake_model_raises_after_second_format_failure() -> None:
    model = FakeVisionModel(responses=["{bad", "[still bad"])
    with pytest.raises(VisionFormatError):
        model.analyze_structured(_request(), WindowDiscoveryResult)
    assert model.call_count == 2
    assert model.ledger.unknown_usage_calls == 2


def test_fake_model_timeout_marks_usage_unknown() -> None:
    model = FakeVisionModel(responses=[TimeoutError("provider deadline exceeded")])
    with pytest.raises(VisionCallError) as excinfo:
        model.analyze_structured(_request(), WindowDiscoveryResult)
    assert "超时" in str(excinfo.value)
    assert model.ledger.unknown_usage_calls == 1
    assert model.ledger.calls_used == 1
    assert model.ledger.tokens_used > 0  # 保守预留不退回


def test_disk_cache_hit_does_not_consume_budget(tmp_path: Path) -> None:
    cache_dir = tmp_path / "vision-cache"
    budget = BudgetLedger()
    model = FakeVisionModel(responses=[{"candidates": []}], cache_dir=cache_dir, budget=budget)
    request = _request()

    first = model.analyze_structured(request, WindowDiscoveryResult)
    second = model.analyze_structured(request, WindowDiscoveryResult)

    assert first.cached is False
    assert second.cached is True
    assert first.cache_key == second.cache_key
    assert budget.calls_used == 1
    assert budget.frames_submitted == 2
    assert budget.cache_hits == 1
    assert budget.unknown_usage_calls == 0
    assert len(list(cache_dir.glob("*.json"))) == 1
    assert isinstance(second.parsed, WindowDiscoveryResult)


def test_cache_key_is_deterministic_and_input_sensitive() -> None:
    request = _request()
    key = compute_cache_key("fake-vision", request, WindowDiscoveryResult)
    assert key == compute_cache_key("fake-vision", request, WindowDiscoveryResult)
    assert len(key) == 64

    other_text = request.model_copy(update={"user_text": "换一个任务描述"})
    assert compute_cache_key("fake-vision", other_text, WindowDiscoveryResult) != key
    assert compute_cache_key("other-model", request, WindowDiscoveryResult) != key
    other_stage = request.model_copy(update={"stage": "inspect_candidate"})
    assert compute_cache_key("fake-vision", other_stage, WindowDiscoveryResult) != key


def test_budget_ledger_hard_limits() -> None:
    ledger = BudgetLedger(max_model_calls=1, max_submitted_frames=4, max_total_tokens=5_000)
    reservation = ledger.check_and_reserve(4, 4_000)
    assert (ledger.calls_used, ledger.frames_submitted, ledger.tokens_used) == (1, 4, 4_000)

    with pytest.raises(BudgetExceededError) as call_error:
        ledger.check_and_reserve(0, 0)
    assert "调用预算" in str(call_error.value)

    with pytest.raises(BudgetExceededError) as frame_error:
        BudgetLedger(max_submitted_frames=2).check_and_reserve(3, 10)
    assert "帧预算" in str(frame_error.value)

    with pytest.raises(BudgetExceededError) as token_error:
        BudgetLedger(max_total_tokens=100).check_and_reserve(0, 101)
    assert "token" in str(token_error.value)

    # 结算：实际用量小于预留时退回
    ledger.settle(reservation, Usage(input_tokens=1_000, output_tokens=200, estimated=False))
    assert ledger.tokens_used == 1_200
    assert ledger.unknown_usage_calls == 0

    # 未知用量：保留预留并计数
    unknown_ledger = BudgetLedger()
    unknown_reservation = unknown_ledger.check_and_reserve(2, 3_000)
    unknown_ledger.settle(unknown_reservation, Usage(usage_unknown=True))
    assert unknown_ledger.tokens_used == 3_000
    assert unknown_ledger.unknown_usage_calls == 1


def test_adapter_stops_at_budget_limit() -> None:
    budget = BudgetLedger(max_model_calls=1)
    model = FakeVisionModel(responses=[{"candidates": []}, {"candidates": []}], budget=budget)
    model.analyze_structured(_request(), WindowDiscoveryResult)
    with pytest.raises(BudgetExceededError):
        model.analyze_structured(_request(), WindowDiscoveryResult)
    assert budget.calls_used == 1


def test_capability_checks_never_drop_frames() -> None:
    model = FakeVisionModel(
        responses=[{"candidates": []}], capabilities=ModelCapabilities(max_images=1)
    )
    with pytest.raises(CapabilityUnsupportedError) as excinfo:
        model.analyze_structured(_request(count=2), WindowDiscoveryResult)
    assert "chunk_images_deterministically" in str(excinfo.value)
    assert model.ledger.calls_used == 0  # 能力不足不消耗预算

    images = _images(10)
    chunks = chunk_images_deterministically(images, max_images=4, overlap=2)
    assert all(len(chunk) <= 4 for chunk in chunks)
    assert chunks[0] == images[:4]
    flattened = [image.alias for chunk in chunks for image in chunk]
    assert set(flattened) == {image.alias for image in images}  # 一帧不丢
    # 每片内部有序、片首索引单调递增（保留重叠而不是乱序重组）
    order = {image.alias: index for index, image in enumerate(images)}
    starts = [order[chunk[0].alias] for chunk in chunks]
    assert starts == sorted(starts)
    for chunk in chunks:
        indexes = [order[image.alias] for image in chunk]
        assert indexes == sorted(indexes)
    assert starts[1] == 2  # max_images=4, overlap=2 → 步长 2
    assert chunk_images_deterministically([], 4) == []


class _StubClaudeMessages:
    """模拟 anthropic Messages 客户端（parse / create 两种入口）。"""

    def __init__(self, response: object) -> None:
        self.response = response
        self.calls: list[dict] = []

    def parse(self, **kwargs):
        self.calls.append({"mode": "parse", **kwargs})
        if isinstance(self.response, BaseException):
            raise self.response
        return self.response

    def create(self, **kwargs):
        self.calls.append({"mode": "create", **kwargs})
        if isinstance(self.response, BaseException):
            raise self.response
        return self.response


def _claude_client(messages: _StubClaudeMessages) -> SimpleNamespace:
    return SimpleNamespace(messages=messages)


def test_claude_adapter_uses_injected_client_and_real_usage() -> None:
    parsed = WindowDiscoveryResult(candidates=[])
    response = SimpleNamespace(
        parsed_output=parsed,
        usage=SimpleNamespace(input_tokens=2_400, output_tokens=150),
        stop_reason="end_turn",
        content=[],
        _request_id="req_claude_1",
    )
    messages = _StubClaudeMessages(response)
    adapter = ClaudeVisionAdapter(
        model_id="claude-sonnet-4-5", client=_claude_client(messages), budget=BudgetLedger()
    )
    result = adapter.analyze_structured(_request(), WindowDiscoveryResult)

    assert result.parsed == parsed
    assert result.provider_request_id == "req_claude_1"
    assert result.usage.input_tokens == 2_400
    assert result.usage.output_tokens == 150
    assert result.usage.estimated is False
    assert adapter.ledger.calls_used == 1

    call = messages.calls[0]
    assert call["mode"] == "parse"
    assert call["model"] == "claude-sonnet-4-5"
    assert call["output_format"] is WindowDiscoveryResult
    content = call["messages"][0]["content"]
    assert content[0]["type"] == "text" and "F001" in content[0]["text"]
    assert [block["type"] for block in content[1:]] == ["image", "image"]
    assert content[1]["source"]["media_type"] == "image/jpeg"


def test_claude_adapter_falls_back_to_text_blocks_without_parse() -> None:
    response = SimpleNamespace(
        content=[SimpleNamespace(text=json.dumps({"candidates": []}))],
        usage={"input_tokens": 800, "output_tokens": 60},
        stop_reason="end_turn",
        _request_id="req_claude_2",
    )
    messages = _StubClaudeMessages(response)
    # 只提供 create 的客户端：模拟没有 parse 入口的 SDK 版本
    create_only = SimpleNamespace(messages=SimpleNamespace(create=messages.create))
    adapter = ClaudeVisionAdapter(client=create_only)
    result = adapter.analyze_structured(_request(), WindowDiscoveryResult)

    assert messages.calls[0]["mode"] == "create"
    assert result.parsed.candidates == []
    assert result.usage.input_tokens == 800


def test_claude_adapter_refusal_is_call_error() -> None:
    response = SimpleNamespace(
        parsed_output=None,
        usage=SimpleNamespace(input_tokens=10, output_tokens=0),
        stop_reason="refusal",
        content=[],
        _request_id="req_claude_3",
    )
    adapter = ClaudeVisionAdapter(client=_claude_client(_StubClaudeMessages(response)))
    with pytest.raises(VisionCallError) as excinfo:
        adapter.analyze_structured(_request(), WindowDiscoveryResult)
    assert "拒绝" in str(excinfo.value)
    assert adapter.ledger.unknown_usage_calls == 1


def test_gemini_adapter_payload_and_parse() -> None:
    recorder = _Recorder([_gemini_reply(json.dumps({"candidates": []}))])
    adapter = GeminiVisionAdapter(
        model_id="gemini-2.5-flash", api_key="test-key", http_post=recorder
    )
    result = adapter.analyze_structured(_request(), WindowDiscoveryResult)

    url, headers, payload = recorder.calls[0]
    assert "gemini-2.5-flash" in url and url.endswith(":generateContent")
    assert headers["x-goog-api-key"] == "test-key"

    parts = payload["contents"][0]["parts"]
    prompt_text = parts[0]["text"]
    assert "F001" in prompt_text and "source_ms=1000" in prompt_text
    assert "F002" in prompt_text and "source_ms=1400" in prompt_text
    assert [part["inline_data"]["mime_type"] for part in parts[1:]] == ["image/jpeg", "image/jpeg"]
    assert base64.b64decode(parts[1]["inline_data"]["data"])[:2] == b"\xff\xd8"
    assert parts[1]["inline_data"]["data"] != parts[2]["inline_data"]["data"]

    config = payload["generationConfig"]
    assert config["responseMimeType"] == "application/json"
    dumped_schema = json.dumps(config["responseSchema"])
    assert "$defs" not in dumped_schema
    assert "additionalProperties" not in dumped_schema
    assert "candidates" in dumped_schema

    assert result.parsed.candidates == []
    assert result.provider_request_id == "resp-1"
    assert result.usage.input_tokens == 1_500
    assert result.usage.output_tokens == 120
    assert result.usage.estimated is False


def test_gemini_adapter_repairs_invalid_json_once() -> None:
    recorder = _Recorder(
        [
            _gemini_reply("这不是 JSON"),
            _gemini_reply(json.dumps({"candidates": []}), request_id="resp-2"),
        ]
    )
    adapter = GeminiVisionAdapter(api_key="test-key", http_post=recorder)
    result = adapter.analyze_structured(_request(), WindowDiscoveryResult)

    assert len(recorder.calls) == 2
    assert adapter.call_count == 2
    retry_prompt = recorder.calls[1][2]["contents"][0]["parts"][0]["text"]
    assert "未通过校验" in retry_prompt
    assert result.provider_request_id == "resp-2"


def test_gemini_requires_key_or_injected_transport() -> None:
    adapter = GeminiVisionAdapter(api_key="")
    with pytest.raises(VisionCallError) as excinfo:
        adapter.analyze_structured(_request(), WindowDiscoveryResult)
    assert "GEMINI_API_KEY" in str(excinfo.value)
    assert adapter.ledger.unknown_usage_calls == 1


def test_qwen_adapter_payload_and_parse() -> None:
    recorder = _Recorder([_qwen_reply(json.dumps({"candidates": []}))])
    adapter = QwenOpenAIVisionAdapter(
        model_id="Qwen3-VL-8B-Instruct", base_url="http://127.0.0.1:9999", http_post=recorder
    )
    result = adapter.analyze_structured(_request(), WindowDiscoveryResult)

    url, _, payload = recorder.calls[0]
    assert url == "http://127.0.0.1:9999/v1/chat/completions"
    assert payload["model"] == "Qwen3-VL-8B-Instruct"
    assert payload["messages"][0] == {
        "role": "system",
        "content": "你是体育视频观察助手。",
    }
    content = payload["messages"][1]["content"]
    image_parts = [part for part in content if part["type"] == "image_url"]
    assert len(image_parts) == 2
    assert image_parts[0]["image_url"]["url"].startswith("data:image/jpeg;base64,")
    assert image_parts[0]["image_url"]["url"] != image_parts[1]["image_url"]["url"]
    text_parts = " ".join(part["text"] for part in content if part["type"] == "text")
    assert "F001" in text_parts and "source_ms=1000" in text_parts
    assert "JSON Schema" in text_parts

    response_format = payload["response_format"]
    assert response_format["type"] == "json_schema"
    assert response_format["json_schema"]["name"] == "WindowDiscoveryResult"
    dumped = json.dumps(response_format)
    assert "additionalProperties" not in dumped and "$defs" not in dumped

    assert result.parsed.candidates == []
    assert result.usage.input_tokens == 900
    assert result.usage.output_tokens == 50
    assert result.provider_request_id == "chatcmpl-1"


def test_qwen_base_url_with_v1_suffix() -> None:
    recorder = _Recorder([_qwen_reply(json.dumps({"candidates": []}))])
    adapter = QwenOpenAIVisionAdapter(base_url="http://localhost:8000/v1/", http_post=recorder)
    adapter.analyze_structured(_request(), WindowDiscoveryResult)
    assert recorder.calls[0][0] == "http://localhost:8000/v1/chat/completions"


def test_create_vision_model_factory() -> None:
    fake = create_vision_model("fake", responses=[{"candidates": []}])
    assert isinstance(fake, FakeVisionModel)
    assert fake.analyze_structured(_request(), WindowDiscoveryResult).parsed.candidates == []

    recorder = _Recorder([_gemini_reply(json.dumps({"candidates": []}))])
    gemini = create_vision_model(
        "gemini", model_id="gemini-2.5-pro", api_key="k", http_post=recorder
    )
    assert isinstance(gemini, GeminiVisionAdapter) and gemini.model_id == "gemini-2.5-pro"

    qwen = create_vision_model("qwen", model_id="Qwen3-VL-2B-Instruct")
    assert isinstance(qwen, QwenOpenAIVisionAdapter) and qwen.model_id == "Qwen3-VL-2B-Instruct"

    with pytest.raises(ValueError):
        create_vision_model("gpt-vision")  # type: ignore[arg-type]


# ---------------------------------------------------------------- 4. 候选发现


def _draft(
    start_ms: int,
    end_ms: int,
    *,
    tags: tuple[str, ...] = ("punch",),
    aliases: tuple[str, ...] = ("F001",),
    potential: str = "high",
    visibility: str = "clear",
    replay: bool = False,
) -> CandidateDraft:
    return CandidateDraft(
        start_ms=start_ms,
        end_ms=end_ms,
        topic_tags=list(tags),  # type: ignore[arg-type]
        potential=potential,  # type: ignore[arg-type]
        visibility=visibility,  # type: ignore[arg-type]
        evidence_aliases=list(aliases),
        reason="测试候选",
        replay_suspected=replay,
    )


def test_build_scan_windows_covers_whole_range_without_gaps() -> None:
    windows = build_scan_windows(0, 30_000)
    assert windows == [(0, 10_000), (8_000, 18_000), (16_000, 26_000), (24_000, 30_000)]

    cursor = 0
    for start, end in windows:
        assert end > start, "不得产生空窗口"
        assert start <= cursor, "不得出现覆盖空洞"
        cursor = max(cursor, end)
    assert cursor == 30_000

    for previous, current in zip(windows, windows[1:]):
        assert not (current[0] >= previous[0] and current[1] <= previous[1]), "不得有被完全包含的尾窗"

    assert build_scan_windows(0, 10_000) == [(0, 10_000)]
    assert build_scan_windows(0, 12_000) == [(0, 10_000), (8_000, 12_000)]
    assert build_scan_windows(500, 30_000, window_ms=10_000, stride_ms=8_000)[0] == (500, 10_500)

    with pytest.raises(ValueError):
        build_scan_windows(0, 10_000, stride_ms=11_000)  # 会产生空洞
    with pytest.raises(ValueError):
        build_scan_windows(5, 5)


def test_temporal_iou_formula() -> None:
    assert temporal_iou(0, 1_000, 0, 1_000) == 1.0
    assert temporal_iou(0, 1_000, 1_000, 2_000) == 0.0
    assert temporal_iou(0, 1_000, 500, 1_500) == pytest.approx(1 / 3)
    assert temporal_iou(0, 2_000, 1_000, 1_500) == pytest.approx(0.25)
    with pytest.raises(ValueError):
        temporal_iou(1_000, 1_000, 0, 10)


def test_merge_candidate_drafts_by_iou_and_topics() -> None:
    a = _draft(0, 6_000, tags=("punch", "combination"))
    b = _draft(1_000, 8_000, tags=("punch",), aliases=("F002",))
    merged = merge_candidate_drafts([b, a])  # 乱序输入同样稳定
    assert len(merged) == 1
    candidate = merged[0]
    assert (candidate.start_ms, candidate.end_ms) == (0, 8_000)
    assert candidate.topic_tags == ["punch", "combination"]
    assert candidate.evidence_aliases == ["F001", "F002"]
    assert candidate.merge_provenance.draft_indices == [1, 0]
    assert candidate.merge_provenance.spans == [(0, 6_000), (1_000, 8_000)]
    assert candidate.merge_provenance.merge_iou == 0.5

    # 主题不相容 → 不合并（即使 IoU = 1.0）
    punch = _draft(0, 4_000, tags=("punch",))
    defense = _draft(0, 4_000, tags=("defense",))
    assert len(merge_candidate_drafts([punch, defense])) == 2


def test_merge_respects_max_span_protection() -> None:
    short = _draft(0, 12_000)
    long = _draft(0, 16_000)
    assert temporal_iou(short.start_ms, short.end_ms, long.start_ms, long.end_ms) >= 0.5
    split = merge_candidate_drafts([short, long])
    assert len(split) == 2, "合并后跨度 16000ms > 15000ms 必须拆分"
    assert all(len(candidate.merge_provenance.draft_indices) == 1 for candidate in split)

    joined = merge_candidate_drafts([short, long], max_span_ms=20_000)
    assert len(joined) == 1
    assert (joined[0].start_ms, joined[0].end_ms) == (0, 16_000)

    with pytest.raises(ValueError):
        merge_candidate_drafts([short], merge_iou=1.5)


def test_dhash_and_replay_detection() -> None:
    base = _gradient_image(shift=0)
    near = _gradient_image(shift=1)
    flipped = Image.fromarray(np.fliplr(np.asarray(base.convert("L")))).convert("RGB")

    assert hamming_distance(image_dhash(base), image_dhash(base)) == 0
    assert hamming_distance(image_dhash(base), image_dhash(flipped)) > 8
    assert hamming_distance(image_dhash(base), image_dhash(near)) <= 8

    early = _draft(0, 3_000, aliases=("F001",))
    late = _draft(20_000, 23_000, aliases=("F002",))
    marked = mark_suspected_replays([early, late], {0: base, 1: base.copy()})
    assert marked[0].replay_suspected is False
    assert marked[1].replay_suspected is True
    assert late.replay_suspected is False, "原始草稿不应被就地修改"

    # 也支持按首个证据别名提供关键帧
    alias_marked = mark_suspected_replays([early, late], {"F001": base, "F002": base.copy()})
    assert alias_marked[1].replay_suspected is True

    # 间隔不足 15 秒的相似关键帧不标记
    close = _draft(14_000, 16_000, aliases=("F003",))
    not_marked = mark_suspected_replays([early, close], {0: base, 1: base.copy()})
    assert not_marked[1].replay_suspected is False

    # 画面明显不同则不标记
    distinct = mark_suspected_replays([early, late], {0: base, 1: flipped})
    assert distinct[1].replay_suspected is False


def _merged(
    candidate_id: str,
    start_ms: int,
    end_ms: int,
    tags: tuple[str, ...],
    *,
    visibility: str = "clear",
    potential: str = "high",
    aliases: tuple[str, ...] = ("F001", "F002"),
    replay: bool = False,
) -> MergedCandidate:
    return MergedCandidate(
        candidate_id=candidate_id,
        start_ms=start_ms,
        end_ms=end_ms,
        topic_tags=list(tags),  # type: ignore[arg-type]
        potential=potential,  # type: ignore[arg-type]
        visibility=visibility,  # type: ignore[arg-type]
        evidence_aliases=list(aliases),
        reasons=["测试"],
        replay_suspected=replay,
        merge_provenance=MergeProvenance(
            draft_indices=[0], spans=[(start_ms, end_ms)], merge_iou=0.5, max_span_ms=15_000
        ),
    )


def test_rank_filters_replays_and_requires_evidence() -> None:
    replay = _merged("cand-replay", 0, 5_000, ("punch",), replay=True)
    assert rank_and_select_candidates([replay], max_clips=4) == []

    no_evidence = _merged("cand-empty", 0, 5_000, ("punch",), aliases=())
    assert rank_and_select_candidates([no_evidence], max_clips=4) == []

    unsupported = _merged("cand-unsupported", 0, 5_000, ("punch",))
    signals = {"cand-unsupported": CandidateSignals(expected_facts=2, supported_facts=0)}
    assert rank_and_select_candidates([unsupported], signals=signals) == []


def test_rank_suppresses_overlapping_candidates() -> None:
    first = _merged("cand-a", 0, 5_000, ("punch",))
    overlapping = _merged("cand-b", 2_000, 7_000, ("defense",))
    assert temporal_iou(0, 5_000, 2_000, 7_000) > 0.3
    selected = rank_and_select_candidates([first, overlapping], max_clips=4, suppress_iou=0.3)
    assert len(selected) == 1
    assert selected[0].candidate_id == "cand-a"

    generous = rank_and_select_candidates([first, overlapping], max_clips=4, suppress_iou=0.6)
    assert len(generous) == 2


def test_rank_rewards_topic_diversity() -> None:
    punch = _merged("cand-x", 0, 5_000, ("punch",))
    combo = _merged("cand-y", 20_000, 25_000, ("combination",))  # 同一个 offense 家族
    defense = _merged("cand-z", 40_000, 45_000, ("defense",))
    selected = rank_and_select_candidates([punch, combo, defense], max_clips=3)
    assert [item.candidate_id for item in selected] == ["cand-x", "cand-z", "cand-y"]
    assert selected[1].diversity == 1.0
    assert selected[2].diversity == 0.0


def test_rank_returns_fewer_than_requested() -> None:
    single = _merged("cand-only", 0, 5_000, ("punch",))
    assert len(rank_and_select_candidates([single], max_clips=4)) == 1
    assert rank_and_select_candidates([], max_clips=4) == []
    assert rank_and_select_candidates([single], max_clips=0) == []


def test_rank_stable_tie_break_by_start_time() -> None:
    late = _merged("cand-p", 30_000, 35_000, ("footwork",))
    early = _merged("cand-q", 10_000, 15_000, ("footwork",))
    selected = rank_and_select_candidates([late, early], max_clips=2)
    # 首轮两者同分同家族 → 按 start_ms 升序取 cand-q；第二轮同家族多样性降到 0
    assert [item.candidate_id for item in selected] == ["cand-q", "cand-p"]
    assert selected[0].diversity == 1.0 and selected[1].diversity == 0.0
    assert selected[0].score > selected[1].score


def test_rank_score_formula_matches_weights() -> None:
    candidate = _merged(
        "cand-formula", 0, 5_000, ("punch",), visibility="partial", potential="medium"
    )
    scored = rank_and_select_candidates([candidate], max_clips=1)[0]
    assert scored.visibility == 0.75
    expected = (
        0.30 * scored.visibility
        + 0.25 * scored.evidence_coverage
        + 0.20 * scored.teaching_value
        + 0.15 * scored.completeness
        + 0.10 * scored.diversity
    )
    assert scored.score == pytest.approx(round(expected, 6))
    assert scored.diversity == 1.0  # 首轮无已选项
    assert scored.topic_families == ["offense"]
    assert 0.0 <= scored.score <= 1.0


def test_rank_signal_boosts_evidence_coverage() -> None:
    weak = _merged("cand-weak", 0, 5_000, ("punch",))
    strong = _merged("cand-strong", 20_000, 25_000, ("punch",), visibility="partial")
    signals = {
        "cand-weak": CandidateSignals(expected_facts=2, supported_facts=1),
        "cand-strong": CandidateSignals(expected_facts=2, supported_facts=2),
    }
    selected = rank_and_select_candidates([weak, strong], max_clips=2, signals=signals)
    assert selected[0].candidate_id == "cand-strong"
    assert selected[0].evidence_coverage == 1.0
    assert selected[1].evidence_coverage == 0.5


def test_rank_weight_and_threshold_validation() -> None:
    candidate = _merged("cand-v", 0, 5_000, ("punch",))
    with pytest.raises(ValueError):
        rank_and_select_candidates([candidate], weights={"unknown_dimension": 1.0})
    with pytest.raises(ValueError):
        rank_and_select_candidates([candidate], weights={"diversity": -1.0})
    with pytest.raises(ValueError):
        rank_and_select_candidates([candidate], suppress_iou=1.5)

    custom = rank_and_select_candidates(
        [candidate], weights={"visibility": 1.0, "evidence_coverage": 0.0,
                              "teaching_value": 0.0, "completeness": 0.0, "diversity": 0.0}
    )
    assert custom[0].score == pytest.approx(1.0)


def test_merge_then_rank_pipeline() -> None:
    drafts = [
        _draft(0, 6_000, tags=("punch",), aliases=("F001",)),
        _draft(1_000, 7_000, tags=("punch",), aliases=("F002",)),
        _draft(20_000, 26_000, tags=("defense",), aliases=("F003",)),
        _draft(40_000, 44_000, tags=("footwork",), aliases=("F004",), replay=True),
    ]
    merged = merge_candidate_drafts(drafts)
    assert len(merged) == 3
    selected = rank_and_select_candidates(merged, max_clips=4)
    assert len(selected) == 2, "replay 候选被过滤，不足 4 个时如实返回更少"
    assert {item.candidate_id for item in selected} == {
        candidate.candidate_id for candidate in merged if not candidate.replay_suspected
    }
    assert all(not item.merged.replay_suspected for item in selected)


def test_rank_temporal_spread_prevents_early_round_clustering() -> None:
    """长回合启用 temporal_spread_ms 后，同分候选应分散到回合前/中/后段而非挤在开头。"""
    c_early_1 = _merged("cand-01", 10_000, 14_000, ("punch", "footwork", "distance"))
    c_early_2 = _merged("cand-02", 16_000, 19_000, ("defense", "punch"))
    c_early_3 = _merged("cand-03", 22_000, 25_000, ("punch", "defense"))
    c_mid = _merged("cand-04", 90_000, 93_000, ("punch", "defense"))
    c_late = _merged("cand-05", 160_000, 163_000, ("punch", "defense"))

    spread = rank_and_select_candidates(
        [c_early_1, c_early_2, c_early_3, c_mid, c_late],
        max_clips=3,
        temporal_spread_ms=35_000,
    )
    chosen_ids = {item.candidate_id for item in spread}
    assert "cand-01" in chosen_ids
    assert "cand-04" in chosen_ids
    assert "cand-05" in chosen_ids
    assert "cand-03" not in chosen_ids, "紧邻前段的 cand-03 不应挤掉中后段候选"


def test_cache_hit_with_precomputed_sha256_skips_jpeg_encoding(tmp_path: Path, monkeypatch) -> None:
    from pydantic import BaseModel
    from boxing_explain import vision_adapter as va

    img = Image.new("RGB", (64, 64), (10, 20, 30))
    req = VisionRequest(
        request_id="req-fast-cache",
        stage="P01",
        system_prompt="sys",
        user_text="user",
        images=[ImageInput(alias="F001", image=img, source_ms=0, sha256="a" * 64)],
        manifest_id="m01",
    )
    model = FakeVisionModel(
        cache_dir=tmp_path,
        budget=BudgetLedger(),
        rule=lambda _r, _s: {"value": 42},
    )

    class OutSchema(BaseModel):
        value: int

    first = model.analyze_structured(req, OutSchema)
    assert first.cached is False

    monkeypatch.setattr(va, "encode_jpeg", lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("should not encode")))
    second = model.analyze_structured(req, OutSchema)
    assert second.cached is True
    assert second.parsed.value == 42
    assert second.cache_key == first.cache_key
