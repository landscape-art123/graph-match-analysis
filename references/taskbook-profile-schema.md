# 任务书画像JSON规范

## 使用方式

先用 `scripts/extract_taskbook.py` 提取原始段落和表格，再由代理完整阅读并生成画像。不要把原始提取 JSON 直接当作评分画像。

## 最小模板

```json
{
  "profile_version": "2.0",
  "project": {
    "name": "项目名称",
    "project_type": "综合体育馆/田径足球场等",
    "target_scope": "目标CSV对应的任务书范围",
    "taskbook_path": "绝对路径",
    "gross_area_m2": 32000,
    "above_area_m2": 22500,
    "below_area_m2": 9500,
    "seats": 3600,
    "storeys": "地上3层、地下1层",
    "site_outline_status": "无可计算轮廓/有可计算轮廓/仅文字描述"
  },
  "semantics": {
    "target_root_semantics": "playing_field",
    "candidate_root_semantics": "buffer_proxy",
    "compare_root_area": false,
    "csv_area_unit": "m2",
    "target_csv_scope_matches_taskbook_gfa": false
  },
  "required_functions": {
    "Athlete": {
      "min_nodes": 2,
      "weight": 13,
      "evidence": "任务书章节/表格与原文摘要",
      "constraint": "hard",
      "computability": "direct"
    }
  },
  "critical_root_relations": {
    "Athlete": {
      "min_direct": 1,
      "weight": 14,
      "evidence": "FOP外围缓冲应连续联系运动员区"
    }
  },
  "flow_depth_requirements": {
    "Athlete": {
      "max_depth": 1,
      "weight": 14,
      "evidence": "运动员流线应短捷独立"
    }
  },
  "operation_functions": [
    "Spectator",
    "VIP",
    "Security",
    "Horizontal Circulation",
    "Ancillary",
    "Commercial",
    "Venue Operations"
  ],
  "requirements_evidence": [
    {
      "category": "项目规模",
      "requirement": "总建筑面积约32000㎡",
      "constraint": "hard",
      "source": "任务书第三章/面积表",
      "computability": "record_only",
      "scoring_note": "目标CSV为局部范围，不直接按总建面评分"
    }
  ],
  "noncomputable_constraints": [
    "座席视线",
    "消防疏散",
    "专项照明"
  ],
  "weights": {
    "area": 0.35,
    "function": 0.28,
    "topology": 0.23,
    "depth": 0.09,
    "global": 0.05
  }
}
```

## 约束

- 功能名称必须与 CSV `function` 规范标签一致。
- `weight` 为正数，只用于同类要求内部加权。
- `computability` 使用 `direct`、`proxy` 或 `record_only`。
- `compare_root_area=true` 仅在目标与候选根节点表示同一物理对象时允许。
- `target_csv_scope_matches_taskbook_gfa=false` 时，任务书总建筑面积不得直接进入候选面积得分。
- 无法确认的值使用 `null`，不要填0。
