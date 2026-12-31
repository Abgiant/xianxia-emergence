# 修真界涌现模拟器 (Xianxia Emergence)

<p align="left">
  <a href="README.md"><img src="https://img.shields.io/badge/Language-English-334155.svg?style=for-the-badge" alt="English"></a>
  <a href="README.zh-CN.md"><img src="https://img.shields.io/badge/%E8%AF%AD%E8%A8%80-%E7%AE%80%E4%BD%93%E4%B8%AD%E6%96%87-0f7b82.svg?style=for-the-badge" alt="简体中文"></a>
</p>

一个我用来满足好奇心的小实验：如果世界上真的存在修仙，社会规则会怎么自己长出来？

顺手挂了个早期版本的 200 年演化回放 Demo，点开就能看：[在线回放](https://abgiant.github.io/xianxia-emergence/)

---

## 为什么做这个

看修仙网文的时候我一直在想一个问题：小说里的宗门、正魔对立、结盟背叛，说到底还是作者按人类社会的三观写出来的。如果真的有一个存在灵气和境界的世界，里面的人（或者说生命）在只有物理规则、没人写剧本的情况下，到底会演化成什么样？

我没用 LLM 来当大脑，原因也很简单——LLM 本身就是人类语料喂出来的，自带人类的三观和先验习惯。就算提示词工程做得再细，也很难真的摆脱人类社会那一套思维惯性。所以干脆从 0 开始，用纯 Python + NumPy 搭了一个人工生命沙盒：不写宗门、不写道德、不写剧情，只把能量、空间、身体和信息传递的物理规则定好。

## 世界里有什么

尽量只放最基础的物理设定：

- **元气守恒**：整个世界只有元气 `qi` 这一个守恒量，在地块、气血 `vit`、修为 `cult` 和灵石之间流转（自检精度能到 `1e-12 ~ 1e-15`）。
- **经脉和技能不贴标签**：每个世界会随机生成一张 12 节点的有向经脉图。技能就是一条沿着经脉走的穴位路径 `[n_0 ... n_L]`——
  - 首尾能闭上的（`n_L == n_0`），就是向内循环、涨修为的**功法**；
  - 首尾闭不上的（`n_L != n_0`），就是往外喷能量打人的**秘法**。
  引擎里没有任何变量标明「这是功法」还是「这是秘法」。有时候末端只变异了一个穴位，功法就自己翻成秘法了。
- **三代大脑演进**：从早期的个体极简 MLP（< 4k 参数）、轻量 GPU 独立世界模型（`configs/m2_route_a.yaml`），最新升级到了 **共享实体关系 Transformer 皮层**（~30 万参数 GPU 并行，`configs/m2_entity_cortex_plan.yaml`）——严格隔离每个个体的局部视野、私有 GRU 记忆与可演化 9 维驱动基因，引入因果残差世界模型、死亡终局样本学习（`done` 掩码 + Target Q）、零作弊 1 阶心智理论（ToM）与合法动作 2 步潜空间前瞻推演（Latent Rollout）。

## 目前跑到了哪一步

做了几轮实验，也算跑出了一点有意思的东西：

- **经脉与功法**：多条不同长度的周天（最长 7 步）能共存，出现了功法谱系，也能看到单穴变异导致的「功法 ↔ 秘法」翻转。
- **修行经济与境界**：20,000 回合的摇篮期实验里，能自发跑通「吸气 → 涨修为 → 破境」的闭环，自然跨入境界 1、境界 2（后来的世界模型长跑里还出现过金丹老祖留下的灵石遗泽），并且能跨代传授技能。
- **空间聚集**：放到 2,000 个体的大荒地图里，会出现明显按血缘和师门扎堆的现象（`Moran's I` 最高到 `0.78–0.84`）。

- **非 LLM 关系推理与潜空间推演（Stage 1–3.1 新进展）**：在单卡 RTX 3060 上将大脑底座升级为「共享实体 Transformer + 因果残差 + 死亡终局学习 + 1 阶 ToM + 2 步潜空间 Rollout」（`configs/m2_entity_cortex_plan.yaml`），并修复了近战能耗与非法动作掩码后，物理预测误差 `MSE` 相比旧版下降 48 倍（`0.205 → 0.00422`，潜空间转移误差 `0.00250`，运行速度 `46.7 ticks/s`）。在 15,000 轮实测中（严格元气守恒），**金丹期（Realm 3）修士正式诞生**（名人堂前五修为 `[8668.8, 6839.6, 5216.4, 5086.1, 4251.0]`），15 个动作全部自然觉醒（传道 `5.0%`、闭关 `10.4%`、盲目乱杀近战从 `10.4%` 降至 `0.8%`）；在**零手写偏置**前提下，个体在威胁下主动丢弃/交出灵石的比例达到基线的 **`1.49×`**（`48.50%` vs `32.48%`，`437/901`）。

更具体的实验数据和过程记录都在这几份文档里：
- [`DEVLOG.md`](DEVLOG.md) — 实体 Transformer、心智理论与潜空间推演的完整开发与排障日志
- [`MILESTONES.md`](MILESTONES.md) — 各个里程碑的验收结果和数字
- [`DECISIONS.md`](DECISIONS.md) — 当时改物理规则和调参数的记录
- [`HANDOFF_LANGUAGE.md`](HANDOFF_LANGUAGE.md) — 语言涌现卡点复盘
- [`SUMMARY_AND_MIGRATION.md`](SUMMARY_AND_MIGRATION.md) — 整体总结

## 为什么暂时封存

项目做到这里，卡在了**「语言涌现」**这一关。

个体之间确实能听见彼此、也能分辨是谁在叫（互信息比随机对照高不少），2 万回合里指代度也在一点点往上涨（`0.5% → 2.7%`），但离真正形成稳定符号约定的门槛（`10%`）还差得很远。根本原因其实挺直白的：在这个世界里，**还没有哪件事是非得说话才能活下去的**。

后来去查了不少资料，发现谷歌前几年也做过类似方向的研究，但在看不到什么实际价值之后，好像也就放下了。我自认为现阶段也没有足够的能力在短期内推动这个领域往前走一步，所以就先把它封存在这里了。

如果你对人工生命、涌现现象或者这个点子本身感兴趣，也有能力和精力接着往下推，非常欢迎你拿去继续做。想交流或者联系我的话，可以直接发邮件给我：**zl2628428766@gmail.com**

## 想自己跑一下试试

```bash
git clone https://github.com/Abgiant/xianxia-emergence.git
cd xianxia-emergence
python3 -m pip install -r requirements.txt

# 跑一遍物理守恒和测试
python3 -m pytest tests/ -q

# 共享实体 Transformer + 1 阶 ToM + 2 步潜空间推演（Stage 3.1，推荐 GPU）
python3 -m sim run --config configs/m2_entity_cortex_plan.yaml --seed 42 --ticks 15000 --out runs/stage3_s42

# 摇篮期模拟（M2）
python3 -m sim run --config configs/m2_cradle.yaml --seed 42 --ticks 20000 --out runs/m2_s42

# 经脉实验室（M1a / M1b）
python3 -m sim lab m1a --seed 1 --ticks 12000 --out runs/m1a
python3 -m sim lab m1b --seed 1 --ticks 12000 --out runs/m1b
```

只想看效果的话，直接打开本地的 [`docs/index.html`](docs/index.html)，或者点上面的 [在线回放](https://abgiant.github.io/xianxia-emergence/) 就行。

## 目录大概是这样

```text
xianxia-emergence/
├── body/          # 个体状态、感知、技能槽
├── brain/         # 极简 MLP 基因组 & GPU 世界模型
├── configs/       # 实验配置
├── docs/          # GitHub Pages 静态回放页面
├── meridian/      # 12 节点经脉图和拓扑判定
├── obs/           # 统计、事件日志、守恒检查
├── sim/           # 回合引擎与存档
├── tests/         # 守恒和系统测试
├── tools/         # 分析脚本与回放生成
└── world/         # 地形与元气扩散
```

## 许可

采用 **[MIT No Claude（MITNC）](LICENSE)** © 2026 Abgiant（在 MIT 基础上排除了 Anthropic / Claude 相关产品及自动化工作流的使用权，属于 source-available 许可，不是标准 OSI 开源协议）。
