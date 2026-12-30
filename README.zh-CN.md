# 修真界涌现模拟器 (Xianxia Emergence)

<p align="left">
  <a href="README.md"><img src="https://img.shields.io/badge/Language-English-334155.svg?style=for-the-badge" alt="English"></a>
  <a href="README.zh-CN.md"><img src="https://img.shields.io/badge/%E8%AF%AD%E8%A8%80-%E7%AE%80%E4%BD%93%E4%B8%AD%E6%96%87-0f7b82.svg?style=for-the-badge" alt="简体中文"></a>
</p>

> **当前状态：** 研究原型（探索性人工生命实验；已停留在稳定里程碑归档，后续不定期维护）。
>
> **200 年演化交互回放 Demo（早期原型）：** https://abgiant.github.io/xianxia-emergence/

[![License: MIT No Claude](https://img.shields.io/badge/License-MIT%20No%20Claude-c93b3b.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB.svg)](pyproject.toml)
[![No LLM](https://img.shields.io/badge/Brain-No%20LLM%20%7C%20Pure%20ALife-0f7b82.svg)](#1-设计理念)

一个基于人工生命（ALife）与神经演化的多智能体沙盒：**只写物理规则，不写剧本**，探索一个修仙世界在不预设人类三观的情况下，究竟会自发涌现出怎样的社会现象。

---

## 1. 设计理念

网文中的修仙世界，往往因为人类作者的既有三观（正魔对立、宗门制度、因果报应、结盟剧本）而失去了它本可能演化出的真实社会形态。**Xianxia Emergence** 把这些预设全部剥离：

- **禁用 LLM**：纯 Python + NumPy（以及可选的轻量级 GPU 世界模型路线）。
- **引擎里不写任何社会概念**：没有宗门、派系、道德、交易协议或固定任务。如果聚集、传道、领地争夺或杀伐出现，只能从个体的存活、繁殖与能量物理中涌现。
- **严格能量守恒**：唯一守恒量元气 `qi` 在地块、气血 `vit`、修为 `cult` 与灵石之间流转，全程可审计到 `1e-12 ~ 1e-15`。
- **纯拓扑判定功法与秘法（无类型标签）**：每个世界生成一张 12 节点有向经脉图（含死穴与极性）。技能只是一条穴位路径 `[n_0 ... n_L]`：
  - **首尾闭合（`n_L == n_0`）→ 功法**：向内周天循环，产出修为。
  - **首尾不闭合（`n_L != n_0`）→ 秘法**：向外喷出能量，造成方向性/范围伤害。
  - 引擎里**没有任何标签**区分某条序列是功法还是秘法；一次末端单穴变异，就能把功法翻转成秘法（或反之）。

---

## 2. 已验证的涌现现象 vs 诚实的局限

### 已通过里程碑与观测现象
- **M1a / M1b（经脉实验室）**：多条有效周天（最长 7 步）稳定共存、形成功法谱系 DAG、多射程秘法（`R=0/1/2`）并存，并出现单穴变异触发的**同源功/秘翻转**。
- **M2（摇篮期，20,000 回合 × 3 种子）**：修行经济闭环（气 → 修为 → 境界）稳定运行，自发突破至**境界 1 与境界 2**（后续世界模型版本中自然诞生金丹老祖遗泽），支持跨代传授（`teach`）、断点续跑逐位一致，能量守恒误差 `~4e-12`。
- **M3（大荒期，2,000 个体）**：多盆地迁移、95+ 种在用功法与 420+ 种秘法共存，呈现显著血缘/师门空间聚集（`Moran's I` 达 `0.78–0.84`）。
- **世界模型路线（`configs/m2_route_a.yaml`）**：12,000 轮 GPU 演进，引入可演化欲望向量、五山谷灵脉地貌与老祖灵石遗泽，并产出独立单文件 HTML5 回放查看器（`docs/index.html`）。

### 开放问题与已知限制
- **符号语言尚未真正涌现**：听者能稳定听见并识别发声者身份（互信息 `0.273` vs 随机化对照 `0.017`），2 万回合内指代度呈单调上升趋势（`0.5% → 2.7%`），但离 `10%` 的约定门槛仍差一个数量级。根因记录在 [`HANDOFF_LANGUAGE.md`](HANDOFF_LANGUAGE.md)：*当前物理世界里，还没有任何一件事非说话不可。*
- **性能**：M3 大荒期实测 `15.9 ticks/s @ 2,000 体`（规格目标为 `20 ticks/s`）。

完整验收表、工程决策与阴性结果均保留在文档中：
- [`MILESTONES.md`](MILESTONES.md) — 里程碑验收指标与实测数据
- [`DECISIONS.md`](DECISIONS.md) — 按时间记录的物理与工程决策（`D-001+`）
- [`HANDOFF_LANGUAGE.md`](HANDOFF_LANGUAGE.md) — 语言涌现卡点的独立研究交接文档
- [`SUMMARY_AND_MIGRATION.md`](SUMMARY_AND_MIGRATION.md) — 项目全景总结与后续路线图

---

## 3. 快速开始

```bash
git clone https://github.com/Abgiant/xianxia-emergence.git
cd xianxia-emergence
python3 -m pip install -r requirements.txt

# 验证能量守恒与核心物理测试
python3 -m pytest tests/ -q

# 运行摇篮期模拟（M2）
python3 -m sim run --config configs/m2_cradle.yaml --seed 42 --ticks 20000 --out runs/m2_s42

# 运行经脉实验室（M1a / M1b）
python3 -m sim lab m1a --seed 1 --ticks 12000 --out runs/m1a
python3 -m sim lab m1b --seed 1 --ticks 12000 --out runs/m1b
```

想直接预览预录制的 200 年早期原型回放，可以用浏览器打开本地 [`docs/index.html`](docs/index.html)，或直接访问 [GitHub Pages 在线 Demo](https://abgiant.github.io/xianxia-emergence/)。

---

## 4. 目录结构

```text
xianxia-emergence/
├── body/          # 个体状态、60 维感知向量、技能槽
├── brain/         # 轻量 MLP 基因组库 & GPU 世界模型
├── configs/       # 实验配置（M2 摇篮期、M3 大荒期、世界模型路线）
├── docs/          # GitHub Pages 独立 HTML5 回放器（index.html）
├── meridian/      # 12 节点有向经脉图与拓扑路径判定
├── obs/           # 普查统计、事件日志、守恒自检
├── sim/           # 回合引擎、物理结算、境界表、gzip 断点存档
├── tests/         # 物理守恒、复现性与系统测试
├── tools/         # 数据分析、盆地报告、语言探针、回放录制与构建
└── world/         # 地形生成与元气扩散网格
```

---

## 5. 许可证

本项目采用 **[MIT No Claude（MITNC）](LICENSE)** 许可证 © 2026 Abgiant。
*（提示：由于包含对 Anthropic / Claude 产品及自动化工作流的明确排除条款，MITNC 属于 source-available 许可，而非 OSI 认证的标准开源协议。）*
