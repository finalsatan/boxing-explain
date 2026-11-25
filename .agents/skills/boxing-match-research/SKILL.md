---
name: boxing-match-research
description: >-
  Use this skill before analyzing or scripting any boxing match video to research
  pre-fight background, fighter physical profiles, boxing styles, historical bout
  comparisons, and tactical storylines, producing a structured context.json file
  under fights/<slug>/context.json.
---

# 拳击比赛背景知识调研（Boxing Match Research）

在开始回合分析或撰写伴随解说脚本之前，先系统性收集本场比赛与两位选手的背景信息，避免解说停留在“只看画面报招式”的表层，让教学解读具备战术因果和观赛故事性。

## 输入与输出

- **输入**：视频元数据（`fights/<slug>/info.json` 的标题、简介、上传者）及赛前开场字幕（如有）。
- **输出**：`fights/<slug>/context.json`（UTF-8 JSON，纳入 Git 跟踪）。

## 执行步骤

1. **识别核心实体**：从 `info.json` 确认两位选手全名、比赛日期/大致年份、头衔与级别。
2. **联网调研（使用 `search_web`）**：按以下 5 个维度检索并交叉核实（严禁凭记忆编造身高、臂展、战绩或历史比分）：
   - **赛事基本信息**：比赛日期、场馆、量级（磅/公斤）、争夺头衔、赛前赔率或舆论预期。
   - **双方体格与站架档案**：身高、臂展、正架（Orthodox）/ 反架（Southpaw）、年龄、跨级挑战还是主场卫冕。
   - **技术流派与标志习惯**：
     - 体系出身（如苏联/东欧业余步法体系、墨西哥压迫打法、美式肩滚反击等）；
     - 典型进攻与防守习惯（如高抱架压迫、高频刺拳控距、钟摆步、砸手臂/打身体、慢热型或抢开局型）。
   - **关键历史参照战**：双方近期最具代表性的对手或同类型对手战例（例如：阿瓦雷兹此前如何应对同级别俄罗斯长臂拳手科瓦列夫），提炼对本场有直接解释力的战术对照。
   - **本场赛前战术焦点与聊天切入点**：总结 3–5 个适合在“轻松看球聊天”解说中自然带出的话题钩子（每个钩子 1–2 句大白话，不念百科简历）。
3. **落盘结构化档案**：将调研结果写入 `fights/<slug>/context.json`，格式如下：

```json
{
  "match": {
    "title": "Canelo Alvarez vs. Dmitry Bivol",
    "date": "2022-05-07",
    "venue": "T-Mobile Arena, Las Vegas",
    "weight_class": "轻重量级 (175 lbs)",
    "titles": "WBA (Super) 轻重量级世界拳王金腰带",
    "scheduled_rounds": 12
  },
  "fighters": [
    {
      "name": "阿瓦雷兹 (Canelo Alvarez)",
      "stance": "正架 (Orthodox)",
      "height_cm": 173,
      "reach_cm": 179,
      "pre_fight_record": "57-1-2 (39 KO)",
      "role": "168 磅四冠王跨级挑战者",
      "style_summary": "墨西哥压迫反击流，严密高抱架、擅长上下变线打身体、重拳砸手臂、习惯开局慢热后程发力",
      "reference_bouts": ["2019 年 11 回合 KO 科瓦列夫，同样面对高大长臂俄罗斯拳手"]
    }
  ],
  "tactical_storylines": [
    "体格与臂展差：比沃尔高 10 厘米，如何用刺拳和步法锁死距离",
    "节奏博弈：阿瓦雷兹慢热重单发 vs 比沃尔高频成串出拳"
  ],
  "chat_hooks": [
    "阿瓦雷兹是从超中量级跨级上来挑战的，身高比比沃尔矮了整整十厘米，一开场就能看出体格差。"
  ],
  "sources": ["核实来源 URL 或说明"]
}
```

## 质量校验

- 确认所有数字（身高、臂展、战绩、日期）均有检索结果支撑，未核实的数据填 `null` 并注明，绝不猜测。
- 确认 `chat_hooks` 口语自然，读起来像老朋友看球随口聊到的背景，而不是念维基百科。
- 使用 `python3 -m json.tool fights/<slug>/context.json > /dev/null` 验证 JSON 合法性。
