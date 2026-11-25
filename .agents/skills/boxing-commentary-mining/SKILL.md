---
name: boxing-commentary-mining
description: >-
  Use this skill to clean YouTube rolling VTT subtitles and mine expert insights
  (commentator analysis, CompuBox stats, pre-fight corner interviews, punch calls,
  and cross-round reflections) from original English broadcast commentary before
  writing Chinese boxing breakdown scripts.
---

# 原英文专业解说挖掘与利用（Boxing Commentary Mining）

转播方（如 DAZN / ESPN / Showtime / HBO）的原英文解说团队通常由前世界拳王和一线拳击记者组成，包含大量纯看画面无法获知的**赛前团队专访、出拳统计、实战亲历者判断和回合战术复盘**。本 skill 用于清洗字幕并系统性提炼这些专家干货，供中文陪看与教学精讲使用。

## 输入与输出

- **输入**：`fights/<slug>/subs*.vtt`（下载的英文人工或自动字幕）以及目标回合时间范围 `[start, end]`。
- **输出**：`fights/<slug>/rounds/round_XX/commentary_notes.json`（该回合提炼出的专家洞察清单）。

## 执行步骤

1. **运行字幕清洗脚本**：使用 [extract_clean_subs.py](./scripts/extract_clean_subs.py) 去除 YouTube 自动字幕的两行滚动重复和内联标签，提取目标回合（**并额外向后多看下一回合开头 40 秒**，因为解说员常在回合间或下回合初点评上回合末的关键细节）：
   ```bash
   python3 .agents/skills/boxing-commentary-mining/scripts/extract_clean_subs.py \
     fights/<slug>/subs.en.vtt --start <round_start - 15> --end <next_round_start + 45>
   ```
2. **识别解说员身份与常见 ASR 误拼**：
   - 从开场字幕确认解说阵容（例如前拳王嘉宾是否与场上某位选手交过手，这能极大增强解说可信度）。
   - 修正自动字幕常见音近错词（例如 `Bivol` 常被误识别为 `people / beble / beetle / bible`，`Canelo` 误识别为 `canoe / canal`，`Kovalev` 误识别为 `Copeland / koflev`）。
3. **按 5 类高价值维度提炼专家笔记**：
   - `stats`：出拳统计与历史数据（如上一场刺拳占比 76%、CompuBox 命中对比）。
   - `camp_intel`：记者赛前采访双方教练/团队得到的战术意图与备战细节。
   - `expert_take`：前拳王嘉宾对节奏、心理、体能、距离控制的专业判断。
   - `punch_call`：带精确时间戳的关键招式口播（用于与 1 fps / 6 fps 抽帧交叉印证）。
   - `foreshadowing`：回合间或下回合初对本回合的补充回溯（如伏笔招式）。
4. **落盘 `fights/<slug>/rounds/round_XX/commentary_notes.json`**：
   ```json
   {
     "round": 1,
     "commentators": ["Todd Grisham (主持)", "Daniel Jacobs (前世界拳王，曾与阿瓦雷兹打满12回合)", "Sergio Mora (前世界拳王)", "Chris Mannix (记者)"],
     "notes": [
       {
         "t": 384.7,
         "type": "stats",
         "speaker": "Chris Mannix",
         "raw_gist": "Bivol threw 76% jabs in his previous fight; camp wants right hand to be unpredictable unlike Kovalev.",
         "chinese_chat_angle": "赛前数据挺夸张，比沃尔上一场七成以上出拳全是刺拳；而且他们团队专门研究过科瓦列夫那场，这场要让阿瓦雷兹时刻提防他的后手直拳。",
         "verified_on_video": false
       }
     ]
   }
   ```

## 使用铁律（防止翻车）

1. **绝不生硬直译英文字幕**：提炼出观点、数据和爆料后，转写成“老朋友看球聊天”的自然中文融入伴随解说或精讲，而不是逐句翻译原声。
2. **画面永远高于字幕**：原英文解说可能口误、延迟 2–3 秒或带有倾向性；所有涉及具体拳种、是否命中的 `punch_call` 必须对照 6 fps 抽帧核实，核实后把 `verified_on_video` 标为 `true`，画面看不清或与字幕矛盾时以画面为准。
3. **控制信息密度**：每回合伴随解说挑选 2–4 条最有嚼头的专家洞察穿插进去即可，保留留白让观众听清拳声和场上节奏。
