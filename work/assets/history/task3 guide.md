# Task 3：工具增强的视觉感知智能体（Agent + SAM 3）

## 1. 项目目标与实现路径

在已经完成的 SAM3 单模型基线（Task 1）和直接 VLM 基线（Task 2）之上，构建一个能够自主选择视觉工具、检查工具结果并迭代修正预测的智能体。

主任务为 FSC147 物体计数，使用已冻结的 200 张测试图片。目标检测作为 Extra，独立报告结果。

建议选择路径 A：自建 Python mini-agent，复用 Task 1 的 SAM3 推理及 Task 2 的 VLM API，不引入 LangChain、MCP 等非必需框架。Task 3 使用 Task 2 已评估的同一个 VLM（根据实际效果与预算选定），保持模型版本与解码配置一致。

### 作业验收要求

- [ ] 将 SAM3 流水线封装为智能体可调用工具。
- [ ] 实现多轮工具调用、视觉反馈、提示词加载和上下文管理。
- [ ] 明确步数、工具调用与费用预算，以及停止条件。
- [ ] 在完整的固定测试集上运行 Agent。
- [ ] 完成至少一项受控消融实验。
- [ ] 提供系统架构图、工具接口和提示词设计。
- [ ] 输出统一对比表并分析准确率、成本与延迟。
- [ ] 保存代表性成功轨迹、中间叠加图及裁剪图，并讨论剩余失败模式。
- [ ] 说明官方代码复用部分和自研部分。

路径 A 可以使用普通提示词文件替代 SKILL.md，无须构建通用编程智能体，也无须训练或微调模型。

## 2. 失败模式与改进方向

| 基线 | 已观察或待核验的问题 | 对应改进 |
|---|---|---|
| SAM3 | 密集小目标漏检 | 局部裁剪、放大、重新检测 |
| SAM3 | 整组物体被预测为额外的大框 | 包含关系分析与 VLM 核验 |
| SAM3 | 相邻候选可能被严格 NMS 误删 | 局部调整阈值并重新核验 |
| SAM3 | 部分图像完全漏检 | 类别提示改写、局部搜索 |
| VLM | 计数错误、坐标定位漂移 | 由 SAM3 提供实例级定位 |
| VLM | 推理延迟、输出长度和成本较高 | 限制调用次数，仅对可疑区域开展核验 |

具体失败原因应结合实际图像和掩码确认，不能仅通过计数差异断定。

## 3. 系统架构

```mermaid
flowchart TD
    A[原图 + 目标类别] --> B[SAM3 初始检测]
    B --> C[候选编号与可视化]
    C --> D[VLM 判断]
    D --> E{选择操作}
    E -->|裁剪搜索| F[局部 SAM3 推理]
    E -->|过滤误报| G[删除指定候选]
    E -->|调整阈值或提示| H[重新检测]
    F --> I[坐标映射与跨区域去重]
    G --> I
    H --> I
    I --> J{预算是否耗尽}
    J -->|否| C
    J -->|是| K[最终实例与计数]
    E -->|确认完成| K
```

核心思想：VLM 负责判断和选择工具，SAM3 负责实际定位。每轮工具执行后返回更新的编号图和必要的候选信息，形成视觉反馈闭环。最终计数来自有效实例数量，而不是让 VLM 任意修改数字。

初始全图 SAM3 沿用 Task 1 冻结配置：Confidence = 0.21，NMS IoU = 0.16。Task 1 基线保持不变。

## 4. 工具接口

| 工具 | 输入 | 输出 |
|---|---|---|
| segment(image, category, confidence, nms_t) | 图像、类别、检测阈值 | 实例框、分数、掩码 |
| annotate(image, instances) | 原图及候选集合 | 编号叠加图 |
| crop(image, region) | 原图及裁剪区域 xyxy | 局部图像 |
| remove(instances, ids) | 候选集合及需要删除的编号 | 更新后的候选集合 |

内部辅助函数：

- map_coordinates：将局部预测映射回原图坐标。
- merge_instances：将全局和局部候选合并并去重。
- find_group_candidates：通过包含关系筛查疑似整组大框，交给 VLM 核验。

### 4.1 编号视觉核验

每个候选实例具有稳定的 ID；同一候选在后续决策中应保持编号一致。绘制冷色随机边框（绿色、青色、蓝色）及编号，必要时叠加半透明掩码。VLM 同时接收原图和带编号的结果图，用于识别错误候选、整体大框和未覆盖区域。

示例决策：

```json
{
    "action": "remove",
    "ids": [16],
    "reason": "The box encloses multiple already detected instances."
}
```

### 4.2 自适应裁剪与放大

VLM 选取疑似漏检区域，调用 crop 和 segment，在局部坐标系下重新检测。设裁剪区域左上角为 (a, b)，裁剪图放大倍率为 s，则：

- x = x' / s + a
- y = y' / s + b

若 x/y 缩放倍率不同，分别使用实际倍率；若 PIL crop 后未额外缩放，s = 1。掩码同样映射至原图区域。重叠裁剪有助于减少边界截断，但必须去重，不能直接累加各局部计数。

```json
{
    "action": "crop",
    "region": [180, 60, 335, 125],
    "reason": "Several small instances appear uncovered."
}
```

### 4.3 整组候选框过滤

面积差异较大的嵌套框可能具有很低的 IoU，因而无法通过常规 NMS 去除。可使用交集面积除以较小框面积的包含率（IoS），筛查包含多个小框的疑似整体候选。

包含关系只用于发现可疑候选，不直接作为删除依据；真实物体也可能重叠、遮挡或嵌套。

### 4.4 阈值或提示词调整（可选扩展）

当出现完全漏检、相邻目标误抑制等现象时，可以允许 VLM 在验证集确定的有限范围内调整置信度/NMS，或改写目标名词短语。重新检测后需核验新结果，不能仅因为候选数量增加就接受更新。

## 5. 智能体工作流

下面是控制循环的伪代码，仅说明结构，并非可直接运行的完整实现。

```python
def agent(image, category, max_steps = 3):
    instances = segment(image, category)

    for step in range(max_steps):
        annotated_image = annotate(image, instances)
        decision = request_vlm(image, annotated_image, category)
        action = decision["action"]

        if action == "finish":
            break
        elif action == "crop":
            region = decision["region"]
            cropped = crop(image, region)
            new_instances = segment(cropped, category)
            instances = merge_instances(instances, new_instances, region)
        elif action == "remove":
            instances = remove(instances, decision["ids"])
        elif action == "adjust_threshold":
            instances = refine(image, category, decision, instances)

    return len(instances), instances
```

正式实现还需要：

- 每轮向 VLM 提供当前候选、最新编号图、已经执行的操作及剩余预算。
- 检查 JSON、操作类型、编号和裁剪坐标是否合法。
- 禁止重复调用相同工具及相同区域，或对无效操作做有限处理。
- 对改变检测结果的操作保留必要的前后对比，以便核验和复盘。
- 达到预算或 API 失败时，返回最后一个有效候选集合并记录停止原因。
- 不允许 VLM 或工具看到 GT 数量、GT 点标注及测试集评估指标。

### VLM 系统提示词建议

```text
You are an object-counting agent assisted by SAM3.
Inspect the original image and the current numbered detection overlay.
Identify missing instances, duplicate/group-level detections, and other
incorrect detections. Choose one available action: crop, remove,
adjust_threshold (if enabled), or finish.
Use original-image pixel coordinates for crop regions and existing
instance IDs for removal. Respect the remaining step and tool budgets.
Return only valid JSON containing the action, its arguments, and a short
observable justification. Do not invent instance IDs or report a count
without corresponding detected instances.
```

## 6. 预算与停止策略

以下为初始建议，先在少量验证集样本上调试，再冻结用于正式测试。

| 项目 | 建议值 |
|---|---:|
| 每张图最大 VLM 调用次数 | 3 |
| 每张图最大 SAM3 调用次数（含初始检测） | 5 |
| 最大裁剪次数 | 3 |
| 最大 Agent 决策步数 | 3 |
| 图像间并发 | 不超过已验证的 8 并发；根据实际网关和本地 GPU 调整 |

停止条件：VLM 返回 finish、预算耗尽、连续无有效进展或工具无法继续执行。除步数外，还应设置整体 API 预算，避免超过可用额度。并发不等同于更低的平均延迟；报告实际并发配置。

## 7. 受控消融实验

推荐选择裁剪放大工具作为消融对象。

| 变体 | 编号视觉核验 | 候选过滤 | 裁剪搜索 |
|---|---|---|---|
| 完整 Agent | 开启 | 开启 | 开启 |
| Agent without Crop | 开启 | 开启 | 关闭 |

两组使用相同的固定 200 张测试图、同一 VLM、模型版本、初始 SAM3 配置、解码设置以及最大预算。仅改变裁剪工具的可用性；提示词仅相应调整工具说明。各组实际调用次数可能不同，应如实记录。

不需要再次调优 Task 1，也不要选择性移除极端密集样本。预算不足时，先开展验证集小规模调试，并明确区分未完成的正式评估与完整测试结果。

## 8. 评价指标与统一结果表

| Method | MAE ↓ | RMSE ↓ | MAPE ↓ | Accuracy ↑ | Tools/image | Latency (s/image) ↓ | API Cost ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| SAM3 | 待填实测 | 待填实测 | 待填实测 | 待填实测 | 0 | 待填实测 | 0 |
| DeepSeek | 待填实测 | 待填实测 | 待填实测 | 待填实测 | 0 | 待填实测 | 待填实测 |
| GPT-6.3 Astra | 待填实测 | 待填实测 | 待填实测 | 待填实测 | 0 | 待填实测 | 待填实测 |
| Agent + SAM3 | — | — | — | — | — | — | — |
| Agent without Crop | — | — | — | — | — | — | — |

- MAE：平均绝对误差；RMSE：均方根误差；MAPE：平均绝对相对误差；Accuracy：精确匹配比例。
- 平均工具调用次数采用一致口径，例如仅计算 Agent 发起的工具动作，并另外注明初始 SAM3 调用与各类模型调用次数。
- Latency 统计每张图完整工作流的运行时间；标注模型请求时间与端到端时间的区别，以及并发配置。
- 成本根据实际账单和 Token 用量核算，纳入已知失败请求的费用；缺失值应注明，不能默认为零。
- 断点续跑与失败样本处理沿用现有缓存逻辑；正式比较必须覆盖完全相同的测试样本。

Extra 检测实验如需 Precision、Recall、F1@IoU=0.5，必须另有完整实例 GT 包围盒，不能用 FSC147 的计数点标注替代。

## 9. 代表性成功轨迹与失败分析

每个典型案例建议展示：

1. 原图、类别与 GT（仅在离线评估阶段加入）。
2. Task 1 的初始检测结果。
3. Task 2 的预测与定位参考（若已有）。
4. Agent 每步的编号叠加图、裁剪图、工具操作与简短判断依据。
5. 最终检测结果及计数对比。

优先选择 Task 1 和 Task 2 均存在明显错误、Agent 通过多步工具操作改善的实际案例。如果没有此类案例，应如实报告，不虚构成功轨迹。也应保留代表性的 Agent 失败案例。

## 10. 代码组织与实现顺序

```text
work/
├── task1.py
├── task2.py
├── task3.py
├── tools.py
├── visualize.py
└── utils.py
```

- tools.py：SAM3 调用、裁剪、坐标映射、候选合并与过滤。
- visualize.py：编号框及掩码叠加绘制，复用已有对比图。
- task3.py：VLM 决策、工具调用循环、预算、评估及缓存。
- utils.py：已有路径与公共配置。

代码沿用现有风格：路径拼接 / 不加空格，= 与 == 两侧加空格（含传参），不计缩进少于 80 字符的简单表达式不强制换行，字典逐项换行，统计量通过循环累加。避免额外框架和重复保存中间变量。

推荐顺序：

1. 封装 SAM3 工具与实例数据结构。
2. 实现编号叠加、裁剪映射和候选去重。
3. 实现 VLM 决策及有预算约束的闭环。
4. 少量验证集样本调试，确定并冻结配置。
5. 完整测试集评估及受控消融。
6. 整理结果、成功轨迹和局限性。

---

本方案为开发设计，工具效果、预算适用性及 Task 3 指标尚未实测。正式报告须使用真实实验记录，不使用示例数值代替结果。
