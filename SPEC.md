# DAIE 规格：单音频盲检测（Single-Recording Blind DAI Detection）

## 1. 目标定义

**输入**：一集已经过 DAI（Dynamic Ad Insertion）处理的完整播客音频。

**输出**：该集内第三方预录广告的起止时间、时长、置信度和广告位类型。

**运行时不依赖任何外部信息**：

- 不请求该集的原始/无广告版本；
- 不请求同一节目的其他剧集；
- 不读取外部文字稿；允许对**输入音频本身**运行一个固定的、离线的、非 LLM 的语音识别模型，仅用于产生词级时间以计算内容线索特征（`speech_cues`）；
- 不依赖逐集人工提供的参考素材、关键词表或品牌库；
- 不联网查询广告库。

唯一允许的运行时输入是这一份音频文件本身（本地路径或音频 URL）。离线 ASR 是运行时特征提取的一部分：与声学特征一样，它只看这一份音频，不引入任何外部信息；模型产物必须声明是否使用该视图，缺少词级时间时拒绝评分而不是静默降级。

训练期可以使用其他音频、人工标注、LLM 弱标注和曝光增强数据；但这些内容不得进入部署时的推理路径。模型文件（`models/*.json`）属于程序的一部分，可以随仓库分发。

## 2. 非目标

- 不以主播口播（host-read）广告为检测目标：它与正文同源，按当前产品目标排除。若仍被检出，计入 `separate_predictions`，既不算命中也不算误报。
- 不检测 App 内插入（如 Spotify SAI）：这些广告不在 RSS/下载文件里。
- 不做实时跳过，仅做离线分析。
- 不追求识别广告主品牌；只判断“这一段是否是第三方预录广告插入”。

## 3. 技术路线

核心判断：**DAI 广告检测 ≠ 音频拼接检测**。广告可以被平滑混入，节目正文也存在正常剪辑点。因此系统同时使用四类信息，并由学习模型融合：

| 信息 | 作用 |
| --- | --- |
| 拼接/编码取证 | 定位独立插入音频的进入/退出点，识别重编码、噪声底和立体声变化 |
| 声学环境 | 录音房间、混音、响度、背景音乐和声道结构的变化 |
| 广告制作风格 | 音乐床、压缩/限幅、音色、语速与节目正文的生产方式差异 |
| 时间上下文 | 广告通常成段出现，有典型时长和位置先验，普通剪辑点不具备同样的持续结构 |

架构（全部运行时可离线执行，纯 NumPy）：

```
单集音频（MP3/AAC/WAV/URL）
  └─ audio.py        48 kHz 立体声解码（取证） + 3:1 下混 16 kHz 单声道（声学模型）
      ├─ forensic.py        拼接/编码取证帧（10 ms）
      └─ features.py        16 kHz 声学帧（10 ms，Log-Mel/MFCC/响度/频谱平坦度/通量）
          └─ single_features.py   1.0 s 窗口 / 0.5 s 步长 + 2 s / 4 s 上下文特征
              ├─ ad_classifier.py      逐窗广告概率（学习式；无模型时启发式兜底）
              ├─ temporal_decoder.py   时序解码：平滑、滞回、合并、时长约束
              ├─ boundary_model.py     帧级 onset / offset 双头边界模型
              └─ refinement.py         在 ±2.5 s 内把起止精修到帧级
                  └─ 时间轴 JSON
```

### 3.1 音频层

- 取证层：保留原始双声道，48 kHz 解码，保留 12–20 kHz 高频残差、立体声相关性和编码截止特征。
- 模型层：由同一解码流下混为 16 kHz 单声道，供声学特征使用。
- 只解码一次，两个视图由同一 PCM 流派生，避免两次拉流导致内容不一致。

### 3.2 取证与声学特征

- 帧级：响度、频谱平坦度、频谱通量、MFCC、频谱熵、95% 滚降频率、高频能量占比、高频底噪、立体声 L/R 相关、Side/Mid 能量比、削波比例、相位跳变、16 个对数频带能量。
- 窗口级：上述统计量的均值/标准差/低分位、相对全集基线的偏移（响度、音乐性、高频、相关、宽度、噪声底、频带轮廓距离）、相邻窗口差分、MFCC 偏移。
- 上下文级：同一时间点的 ±4 s / ±12 s / ±30 s 滚动均值，用于判断持续制作风格差异，而不是只看 1 s 局部变化。
- 内容线索级：词级时间派生的 5 维特征（当前窗口内的赞助商标记、附近标记密度、距上/下一个标记的秒数、附近优惠码词数）。它只描述措辞，不替代声学判断。
- 明确不以“有音乐/音量变大/换说话人”单独判定广告，这些只是特征。

### 3.3 学习模型（第一阶段为纯 NumPy）

- 广告分类器：标准化 + MLP（64×32，sklearn 离线训练、导出为 NumPy 权重），输入为 368 维“窗口特征 + 上下文均值 + 内容线索”；模型文件记录特征名与顺序，运行时按名对齐。无 sklearn 依赖，前向纯 NumPy。
- 边界模型：onset 与 offset 两个独立逻辑回归头，特征同时包含绝对变化量和带方向的有符号变化量（`models/boundary_model.json`）；旧版单头模型仍可加载。
- 边界精修：用 onset 头搜开始、offset 头搜结束；先对约 0.2 s 的取证分数做平滑以覆盖淡入淡出，再在 ±0.35 s 内回到原始峰值；内部变化强度显著高于两端时拒绝这组边界。
- 时间解码：滑动中值/均值平滑后做滞回状态机，合并短间隙、过滤过短事件、拆分超长事件。
- 模型文件记录 `model_version`、`data_version`（标注与音频身份的哈希）和 `git_commit`；时间轴分别输出分类器和边界模型的元信息。严格模式要求两者 `data_version` 非空且完全一致。
- 运行模式显式区分：`trained`（两个模型都已加载并通过版本校验）、`heuristic`（调试兜底）、`invalid`（模型缺失/损坏/版本冲突时报错退出）。`--require-models` 或工作流训练模式必须走 `trained`，不得静默降级。
- 预留升级位：可用预训练音频编码器（PANNs/AST/WavLM/HuBERT）+ TCN/BiGRU 替换分类器，只要保持窗口特征接口和“单音频输入”约束即可。

### 3.4 训练与弱监督

- 训练数据来自人工标注（`datasets/annotations.jsonl`）和 LLM 候选标注（`feedback/labels.jsonl` + 音频清单）。
- 数据划分必须按节目（feed）分组，禁止同一节目跨训练/测试集。分组交叉验证为留一节目：每折的测试集是该节目的全部剧集，训练集是其余节目；不足两个节目时训练直接拒绝，避免过于乐观的单节目评测。
- 阈值选择采用嵌套分组交叉验证：外层留出节目只参与最终评估，阈值只用外层训练集内部的内层折选择；内层训练折必须同时包含正负样本，但内层测试折允许全正、全负或混合。外层训练集只有一个 feed 时退化为按剧集拆分，并标记为 `within_feed_fallback`，不报告成严格分组验证。
- 阈值优化目标为内层留出剧集**完整 decode → refine → evaluate** 后的事件 F1（并参考每小时误报），而不是窗口 F1；onset/offset 阈值按最终边界误差 P95 校准，帧级 F1 只作辅助诊断。没有事件标注时才回退窗口 F1。
- 分类阈值与边界阈值必须交替校准，不能各自独立选择：每轮先用当前边界阈值选分类阈值，再用该分类阈值解码出的片段选 onset/offset 阈值，如此循环，直到各阈值变化不超过 `THRESHOLD_TOLERANCE`（0.01）或达到 `MAX_CALIBRATION_ROUNDS`（5）；每轮结果写入 `calibration.history`。达到最大轮数仍未收敛时，必须用最终 onset/offset 阈值再校准一次分类阈值。无论是否收敛，最终三阈值都要固定后重新执行一次完整的内层 OOF `decode → refine → evaluate`，`final_calibration_metrics` 和部署验收只使用这次联合结果；最后一轮中间指标不能代替它。
- 边界阈值坐标下降结束后，也必须用最终 onset/offset 组合重新计算一次 P95、Recall、FP/hour，不能把分别在不同另一侧阈值下测得的 onset/offset 结果拼成最终校准记录。
- 事件分类阈值同样必须有独立的 FP/hour 硬约束（默认 15，可用 `--max-event-fp-per-hour` 配置）；最终三阈值联合验证时超过上限即 `final_pipeline_valid=false`。
- 边界搜索先粗后细；P95 只在事件匹配覆盖率不低于最优候选 `min_recall_ratio`（默认 0.8）、达到绝对最低事件召回 `min_event_recall`（默认 0.80，可用 `--min-boundary-event-recall` 配置）且每小时误报不超过 `max_false_positives_per_hour`（默认 15，可用 `--max-boundary-fp-per-hour` 配置，`<=0` 关闭）的候选之间比较。没有候选达到绝对召回或误报上限时分别标记 `recall_valid=false` / `false_positive_rate_valid=false`，整体 `boundary_calibration_valid=false`，不能把该 P95 当作有效校准。解码不出事件的留出集仍计入真值事件分母。
- 训练评估和实际推理共用同一 enter/exit 阈值函数。交叉验证的窗口与边界 P/R/F1 使用各外层折自己的阈值；AUC 同时报告 fold-wise 宏平均与 pooled 值；主 AUC 使用宏平均，没有有效混合折时为 null，pooled 仅作诊断。最终部署阈值及对应校准结果单独记录为 `deployment_calibration`，不得用于回算交叉验证指标。
- 校准覆盖信息必须分别记录 `classifier_folds_completed`、`onset_folds_completed`、`offset_folds_completed`、`pipeline_folds_completed` 与 `folds_attempted`；跳过折不能算作已完成折。完整流水线折指分类器与 onset/offset 头均训练成功，并对该折**全部有标签留出集**（包括 `ads=[]` 的无广告节目）完成预测。另需分别记录 `positive_boundary_episodes` 与 `negative_control_episodes`：无广告节目没有真实边界误差，不能进入 P95 分母，但必须参与边界精修和误报检查。需要边界模型时，学习型边界头缺失不得静默回退启发式精修，该折不计入完整流水线覆盖。
- 最终部署参数必须有一个组合级验收记录，至少包含 `valid`、`calibration_process_valid`、`deployment_eligible`、`cv_quality`、`converged`、`event_threshold_valid`、`event_false_positive_rate_valid`、`final_coverage_valid`、`onset_threshold_valid`、`offset_threshold_valid`、`final_pipeline_valid` 和 `final_recalibrated`。这些字段必须基于最终返回的参数组合重新运行完整检测链路，而不是拼接各参数单独选择时的结果；`deployment_eligible` 还要求 `cv_quality=strict_nested_grouped_cv`。`valid=false` 时不禁止写出模型，但禁止宣称校准验收通过。
- ASR + LLM 全集转写生成的广告区间必须标记 `labels_source=llm_weak`，只能作为弱监督训练或人工预标注，禁止当作人工真值。盲测真值必须显式标记 `labels_source=human` 才能写 `performance_targets_met=true`；缺失或非 human 时只能用于流程验证。
- `labels_source=human` 表示"逐条裁决过边界"的真值级别，有两种可追溯方法，必须用 `label_method` 区分并逐条记录：`human_audio_review`（听过音频，`listened=true`）与 `agent_transcript_review`（逐条对照带时间戳的转写裁决起止与前后文，但**没有**听音频，必须 `listened=false`、`review_basis=transcript`）。两种方法都要求 `reviewer`、`reviewed_at`、绑定 `source_sha256`、`start_verified`、`end_verified`，并且不得用 `listened=true` 冒充听审。
- 音频可以从 GitHub Release asset 获取，但必须先快照并记录 `source_sha256`、`audio_id`、`audio_id_kind`；同一 release asset 视为同一 DAI 变体。训练和盲测用的 feed 必须分开，盲测清单中的 feed 不能出现在 `training_identity.feeds`。
- `calibration_process_valid` 只表示阈值校准流程有效；产品性能目标必须单独由独立盲测判定。训练输出 `performance_targets_met=null`、`performance_targets_source="independent_blind_test_required"`；盲测脚本按事件 precision ≥0.90、recall ≥0.90、边界 P95 ≤0.50 s 写入 `performance_targets_met`。
- 严格部署模式必须支持 `--require-calibrated-models`：分类模型和边界模型都要求 `calibration_process_valid`、`deployment_eligible`、`final_pipeline_valid`、`converged` 为 true，`cv_quality=strict_nested_grouped_cv`，且两个模型的 onset/offset 阈值一致；任一条件失败时拒绝部署。训练 workflow 默认启用该检查，只有显式 `allow_uncalibrated_models=true` 的调试运行可以放行，并必须保留警告。
- 模型文件必须保存 `training_identity`（训练用过的 `audio_ids`、`source_sha256`、`feeds`）。盲测必须用 `--feed` 检查输入 feed，并把 `same_feed_holdout`、`unseen_feed_blind_test` 和 `unknown_feed` 区分开；输入音频的 audio_id/source_sha256 命中训练集，或 feed 命中训练集时，默认拒绝独立验收。`performance_targets_met` 只允许在未见 feed 且音频未参与训练时为 true。
- 训练入口必须拒绝同一 audio_id/source_sha256 跨多个 feed、重复的 feed/episode 标识、广告区间 start≥end、start<0、end 超出音频时长以及区间重叠；调试覆盖必须显式使用 `--allow-cross-feed-duplicates` 或 `--allow-invalid-annotations`。
- 完整监督标注可以携带 `type`/`ad_type`；启用 `--require-ad-type` 时只接受 `third_party_inserted`。没有该字段时，输出中的 `third_party_inserted` 只是未经验证的假设，不能当作已确认标签。
- 当前特征使用整集统计基线和未来上下文，属于离线整集检测架构；若未来支持边播边检测，必须单独建立因果特征与有限 look-ahead 流程，不能直接复用当前离线模型。
- 训练数据少于 3 个独立 feed，或任一内层折的完整流水线未完成时，结果等级标记为 `limited_nested_cv`；只有 3 个及以上 feed 且内层分类器、onset、offset 全部有效才可报告 `strict_nested_grouped_cv`。
- 要求训练边界模型时，未生成边界模型必须返回非零退出码；只有 `--skip-boundary` 或弱监督模式允许缺少边界模型。
- 每个外层训练折必须同时包含正负窗口，否则中止训练；边界 onset/offset 训练折同样独立检查类别。
- 事件级评估必须使用该折模型对**完整窗口序列**的预测，不能把筛选后的窗口概率与完整时间轴混用。不同 episode 的时间戳都从 0 开始，因此**必须逐集调用事件匹配后再汇总 TP/FP/FN 和边界误差 P95**，禁止把多集预测与真值放进同一个匹配器。没有广告的留出集仍统计误报和每小时误报，recall 记为未定义。
- 需要边界模型时，外层留出集的每个 episode（包括确认无广告、但可能产生误报的节目）都必须绑定该折学习型 onset/offset 头；无广告节目出现待精修事件时同样禁止回退启发式。
- 事件匹配使用最大基数二分图匹配，再在最大基数下最大化总 IoU；不使用贪心 IoU 排序。
- 边界评估使用同一折的 onset/offset 边界头对留出集精修，并分别报告两个头的帧级 P/R/AUC 与事件边界误差 P95，而不是只看启发式变化分数。
- 音频增强：多次 MP3/AAC 重编码、响度归一化、混响与底噪叠加、音乐床混合、交叉淡入淡出、不同拼接边界类型。
- 训练脚本输出模型 JSON 与分组交叉验证指标；不把 LLM 标签当人工真值。

### 3.5 事件粒度

一个事件 = **一条赞助商创意（sponsor creative）**，不是整个广告位。同一个广告位里连读多家赞助商时必须输出多条事件，标注、训练、解码与评测共用这一粒度（`event_granularity=sponsor_creative`）。切分依据优先级：赞助商开场话术（`this message comes from…`）> 边界模型给出的强内部变化点；没有强证据时不切分，宁可留一条偏长的事件。

评测口径与粒度一致：

- 只评 `ad_production_style=produced` 的广告（`--target-scope produced`）；主播口播（`host_read`）的检出单独计入 `separate_predictions`，**不计入误报分母**；制作风格未知（`unknown`）的区间作为 `ignored` 屏蔽，既不进 TP 也不进 FP。
- 事件匹配为 IoU ≥ 0.3 的最大基数二分图匹配，并在最大基数下最大化总 IoU。
- 时长 < 10 s 的真值不计入召回分母（与解码 `min_ad_s` 同源）。

### 3.6 内容规则层（推理期、确定性）

窗口概率只描述声学证据。盲测归因显示，漏检与误报大量来自「文本证据与声学证据不同步」：广告明说“this message comes from…”，但声学分数低于进入阈值；而台标、节目预告、台内自我推广在声学上很像广告。因此在 decode → refine 之后、输出时间轴之前，按固定顺序执行七条确定性规则。它们只读**本集音频的转写**，不读标签、不联网，也不改变模型：

| 顺序 | 规则 | 触发条件 |
| --- | --- | --- |
| 1 | 台标抑制 `suppress_bumper_reads` | 事件起点 −3 s / +6 s 内出现 `we'll be back` / `from npr and` / `you're listening to` / `here's your host` / `coming up next` / `this is npr` / `sponsor free` / `listen to wait` / `npr plus`，且事件内部没有任何赞助商话术时丢弃 |
| 2 | 话术兜底 `rescue_missed_sponsor_reads` | 未被任何事件覆盖的赞助商锚点（`this message comes from` / `sponsored by` / `brought to you by` / `supported by` / `our sponsors` / `support for`），其后 30 s 内平滑概率峰值 ≥ 0.35，且延伸后 ≥ `min_ad_s` 时补一条事件 |
| 3 | 无锚点抑制 `suppress_unanchored_events` | 整集赞助商锚点 ≥ 3 个时，丢弃与最近锚点距离 > 40 s 的检出（公告型节目里的台标、推广混入） |
| 4 | 重复文案兜底 `repeated_phrase_times` + 兜底 | 锚点数为 1–2 的集：同集内重复 ≥ 3 次、间隔 ≥ 120 s 的 10 词段落作锚点，证据门槛提高到 0.45 |
| 5 | 商业措辞门槛 `suppress_uncommercial_events` | 整集没有任何赞助商话术时，只保留文本含商业域名（`.com/.net/.co/.io/.fm/.tv`）或优惠码/价格类词的检出 |
| 6 | 品牌切分 `split_events_by_brand` | 事件区间内逐段品牌（`results[i].brand`，仅计 `is_ad=true` 且非 `host_read` 的段）出现两次以上变化时，按品牌组切成多条创意；品牌名做大小写归一与前缀包含（`Mitty` = `Mitty Health`），空品牌算上一条的延续，短于 `min_ad_s` 的组并回相邻组，已被另一条解码事件覆盖 ≥ 80% 的片段直接丢弃 |
| 7 | 尾部收缩 `trim_event_tails` | 事件内部有台标起点且其后无反赞助话术，或事件末尾存在 > 8 s 的无转写空白时，把终点收回到该处；收缩后仍须 ≥ `min_ad_s` |

设计约束：

- 规则只在存在词级转写时生效；模型声明需要内容线索而运行时没有转写时仍然拒绝评分，不静默降级。
- 每条规则都有独立的单元测试；规则顺序不可随意调整（台标抑制要在兜底之前，避免台标被重新补回）。
- 规则的效果必须用独立盲测验证，不能只依据离线重放：离线重放只能覆盖纯文本规则，概率相关的兜底要等真实解码结果。

### 3.7 模型集成

模型文件可以是 `kind=ensemble`：`members` 内嵌多个同口径窗口分类器，运行时输出成员概率的均值。成员必须满足同一特征名列表、`feature_schema`、`input_schema`、`context_spans`、`speech_cues` 与 `data_version`，否则拒绝加载。`scripts/merge_models.py` 负责合并与校验，并把成员 `training_identity` 的 `audio_ids`/`source_sha256`/`feeds` 取并集写入集成文件——盲测的“音频未参与训练”检查依赖该字段。

为什么需要集成：同数据、同超参、同 `random_state` 的两次重训权重逐位一致（可复现），但特征只要出现 ~2e-6 的偏移（不同音频快照/解码环境），MLP 就会落到另一条轨迹，独立盲测的事件 F1 可摆动约 0.07。单轮训练的盲测差异因此**不能**当作模型改进的证据；集成本身也不能保证超过最强成员，它的价值是把部署结果从“一次抽样”变成“多次抽样的均值”。


## 4. 输出格式

```json
{
  "version": 1,
  "mode": "single_recording_blind",
  "source": "episode.mp3",
  "duration_s": 3600.0,
  "ads": [
    {
      "start": 1200.42,
      "end": 1231.08,
      "start_s": 1200.42,
      "end_s": 1231.08,
      "duration_s": 30.66,
      "confidence": 0.96,
      "type": "third_party_inserted",
      "slot": "mid_roll",
      "evidence": {"mean_probability": 0.94, "boundary_start": 0.81}
    }
  ]
}
```

`slot` 取值：`pre_roll`（开始 < 120 s）、`post_roll`（结束 > 时长 − 150 s）、其余 `mid_roll`。

## 4.5 音频同一性（标注 / 训练 / 评测必须绑定同一份音频）

DAI 会在同一 URL 背后按请求替换广告，因此 URL、文件名、RSS GUID 都不能作为音频身份。同一集两次请求可能是不同变体，广告时间轴只对其中一份有效。

系统用三个标识绑定音频：

| 标识 | 计算方式 | 保证 |
| --- | --- | --- |
| `source_sha256` | 原始字节 SHA-256 | 同一个文件 |
| `audio_id` | 解码后 16 kHz PCM（16-bit 量化）SHA-256 | 同一条录音内容；广告变体不同则必然不同 |
| `audio_id_kind` | 生成 `audio_id` 的解码路径 | 禁止跨路径误比 |

规则：

1. 标注前必须用 `scripts/snapshot_audio.py` 把被标注的那一次音频按字节归档，快照文件名即 `source_sha256`。
2. 标注、训练、盲测只使用快照文件；真值 JSON 必须包含 `source_sha256`、`audio_id` 与 `audio_id_kind`。
3. 训练默认强制校验，缺失或冲突即中止；`--allow-unverified-audio` / `--allow-audio-mismatch` 只用于调试。
4. 盲测在生成时间轴后校验身份：真值必须提供 `audio_id` 与 `audio_id_kind`，本地输入还必须提供 `source_sha256`；身份缺失或冲突都返回非零退出码且不评分。`--allow-audio-mismatch` 不能绕过身份缺失，只能绕过值不一致。
5. 不能从 URL 重新下载替代快照；重新下载得到的可能是另一个广告变体。
6. 内容身份 `(feed, episode, source_sha256)` 必须贯穿续跑缓存、分片合并、覆盖率门禁与人工复核；重新下载得到的哈希与清单不一致时，该集记为不可用并阻断发布。
7. 人工边界复核结果必须绑定所复核音频的 `source_sha256`；无广告集需要 `reviewer`、`reviewed_at`、`listened` 与 `no_ads_confirmed` 的整集确认，`ambiguous_boundary=true` 的复核不能作为真值。

## 5. 验收标准

以下为研发目标，不是当前系统已经达到的性能。验收必须使用独立人工真值，且检测器在评测时看不到标注。

| 指标 | 目标 | 说明 |
| --- | --- | --- |
| 广告事件 Precision | ≥ 0.90 | 事件级匹配（IoU ≥ 0.3） |
| 广告事件 Recall | ≥ 0.90 | 同上 |
| 边界误差 P95 | ≤ 0.5 s | 起止边界绝对误差合并统计 |
| 每小时误报 | 单独验收 | 越低越好，不与召回互相抵消 |
| 外部音频依赖 | 0 | 运行时只读目标音频 |
| 外部文字稿依赖 | 0 | 不读取任何已存在的转写文件 |
| 运行时 ASR | 1 个固定离线模型 | 只处理输入音频、非 LLM、不联网；仅用于内容线索 |

检测范围：只检测 **时长 ≥ 10 秒**的第三方插入广告。训练标签、`min_ad_s` 解码下限与评测分母必须使用同一阈值，短于 10 秒的广告不计入召回分母。

标签维度：每条广告同时记录 `ad_content_type`（第三方广告 / 自我推广 / 正文）、`ad_production_style`（预录制作 / 主播口播 / 不确定）与 `insertion_mechanism`（DAI / 原生剪辑 / 不确定）。单份音频的声学证据无法证明广告是通过 DAI 动态插入的，因此 `insertion_mechanism` 默认 `unknown`，不能把“第三方广告”直接当作“已确认的动态插入”。

盲测集：曾经公开过标签的 episode 及其所属 feed 一律降级为开发集，可用于训练但不计入最终验收。正式盲测必须来自从未公开过真值的新 feed；`blind_manifest` 与 `blind_generated` 的 episode 集合必须完全一致，且每个 GT 的 `source_sha256` 与清单一致。

盲测协议：把完整一集音频交给检测器，隐藏所有人工广告标注；检测器输出时间轴后再用真值评估。盲测脚本 `scripts/blind_test.py` 强制先检测、后评估。

验收前置条件（缺一不可）：

1. `labels_source=human` 的每条广告都带 `label_method`（`human_audio_review` 或 `agent_transcript_review`）、`start_verified=true`、`end_verified=true`，并保留原始 AI 候选边界；`agent_transcript_review` 必须如实记录 `listened=false`。
2. 盲测真值与盲测转录不进入公开仓库，只存在于私有 artifact / 独立评测仓库。
3. 数据发布必须通过覆盖率门禁：清单每一行都有成功标注或显式不可用记录，且所有分片成功。
4. 模型通过严格嵌套分组 CV 校准；本次盲测启用了 `--require-calibrated-models`。诊断运行（关闭校准门禁或使用非人工真值）永远不会写 `performance_targets_met=true`。
5. 置信区间使用 feed→episode 两级 cluster bootstrap，不以事件独立假设的 Wilson 区间作为最终结论。
6. 隔离以规范化 `feed_key`（RSS URL 哈希）判定，不以显示名判定。

## 6. 已知风险

- 如果广告与正文的制作风格、房间声学和响度完全一致，纯声学方法无法保证 100% 识别；这是问题的信息论上限，不是实现缺陷。
- 无训练数据时只能使用启发式兜底，指标显著低于验收目标；必须先积累分组标注。
- 共享片头/片尾、节目自宣和章节音乐可能产生误报，需由训练数据学习区分。
- 平台/地区定向会改变广告内容；评测集的采集地区必须与使用场景一致。

### 6.5 当前基线（诊断性，非验收）

以下是开发期 holdout 上最近一次完整盲测（artifact `dai-release-blind-80`，代码 `017f62b`）的实测值，用于回归对照，**不是**验收结论：该批真值 `labels_source` 非 `human`（新 feed 为 `ai_reviewed`），模型也未启用 `--require-calibrated-models`，因此 `performance_targets_met=false`。

| 项 | 值 |
| --- | --- |
| 规模 | 17 集 / 8 个未见 feed / 65 条 produced 真值 |
| 事件 TP / FP / FN | 56 / 10 / 9 |
| Precision / Recall / F1 | 0.849 / 0.862 / 0.855 |
| 每小时误报 | 0.62 |
| 边界误差 P50 / P90 / P95 | 0.64 s / 8.31 s / 11.65 s |
| 屏蔽（unknown）预测 | 9 |
| host_read 单独计数 | 13 |
| 模型 | `kind=ensemble`，成员为 run 46（11-25 重训）与 run 42（11-18）的分类器 |

这一版把盲测真值升级为「长空白切分」修复后的版本（`annotation_run_id=47682626509`）：广告位内部转写缺失超过 20 s 时强制切成两条创意。修复前 The Moth 的两条创意被并成一条 100 s 广告，导致该 feed 的 TP 恒为 0。修复后 GT 条数 105 → 106，其余 16 集逐条不变。

规则 6（品牌切分）相对上一版 `dai-release-blind-70` 只改动了 3 集，且三集在每个指标上都不劣：This American Life 897 `TP 5→6 / FN 1→0 / p95 23.2→8.1`，Wait Wait 的连播广告位 `TP 11→12 / FN 1→0 / p95 15.2→7.9`，另一集 `p95 13.5→11.7`。其余 14 集逐条完全一致。这个改动是结构性的（按品牌变化把一条长解码切成创意），不是阈值搜索，但仍应视为**方向性证据**：F1 增量 0.018 小于 0.05 的抽样噪声。

**抽样误差**（17 集口径，事件级 95% CI）：P [0.817, 0.963]，R [0.709, 0.893]；按 feed 的 cluster bootstrap：F1 [0.650, 0.912]。因此单轮 F1 差异 **< 0.05 视为噪声**，只有跨轮同向或规则命中可定向解释时才计入基线。11 集旧基线（P .915 / R .844 / F1 .878）比 17 集高约 0.014，属于抽样偏差：新增的 6 集里 5 集只有 host_read 口播（非目标），唯一贡献 produced 真值的 Radio Atlantic 两条全漏。

演进（同一批真值、同一解码配置，仅逐项叠加改动）：

| 阶段 | 关键改动 | F1 |
| --- | --- | --- |
| 初始 | logistic + 窗口特征 | 0.098 |
| MLP + 上下文 | 92 维 → 368 维 | 0.375 |
| host_read 屏蔽 | 主播口播不进监督 | 0.492 |
| unknown 屏蔽修正 | 屏蔽区间不进误报分母 | 0.513 |
| 赞助商短语切分 | 广告位切成创意 | 0.653 |
| host_read 单独计数 | 口播检出不算误报 | 0.718 |
| 端点固定 | 短语切出的端点不再让声学峰改动 | 0.721 |
| 模型集成 | 两份权重做概率平均 | 0.677（介于两成员之间） |
| 话术规则（台标抑制 + 话术兜底） | 3.6 规则 1–2 | 0.773 |
| 无锚点抑制 | 规则 3 | 0.785 |
| 重复文案兜底 | 规则 4 | 0.812 |
| 商业措辞门槛 | 规则 5 | 0.864 |
| 台标窗口放宽 + 台内推广词 | 规则 1 扩表 | 0.878（11 集口径） |
| 盲测集扩到 17 集 / 8 feed | 抽样误差校正 | 0.864（真实基线） |
| 尾部收缩 | 规则 7：台标起点 / 尾部空白 | 0.896 |
| 真值长空白切分修复 | 转写缺失 >20 s 强制切创意 | 0.846（新尺基线） |
| 品牌切分 | 规则 6：品牌变化处切创意 + 去重复片段 | 0.864 |
| 起点对齐到转写段 | `align_to_segment_starts`（边界层，非规则层） | 0.855（P50 0.82→0.64、P95 12.08→11.65，代价 −1 TP） |

已否决的改动（勿重复尝试）：解码阈值扫描（概率饱和，无变化）；退出阈值放宽到 0.40（TP 56→57，但 FP 3→7、P .949→.892、F1 .896→.886，WWDTM 新增 3 个误报）；按话术把广告位切细（+1 TP 但 +2 FP，F1 下降）；「锚点落在外事件尾部」兜底（13 个触发点仅 1 个命中真值，收紧后收益 +0.01 F1，落在单轮噪声内）；尾部接管 + 去重组合（0.773 → 0.760）；**不区分来源的全局重叠去重**（run 70 里 3 对高度重叠的预测中，1 对是两个不同真值的匹配对、1 对是「长误报盖住短命中」，按覆盖率统一去重会净亏 TP，只允许对品牌切分产出的片段做覆盖判定）。

**训练集扩到 109 集（+19 集 ai_reviewed）无收益**：在四种配置下都没有超过 90 集 human 基线——produced-only 标注 F1 .779、补回 host_read 后 .740、再加长空白切分修复 GT 后 .827，均低于 90 集在同尺 GT 上的 .846（run 70）。新增集以访谈/科技类为主（host_read 占广告段 60% 以上），与盲测的 NPR 新闻杂志风格差异过大，模型泛化没有受益。若要重试扩集，必须按风格筛选（新闻杂志类），而不是按 feed 轮询每档取一集。

复现方式：`release-train-blind` 工作流，`annotation_run_id=47682626509`、`classifier=mlp`、`context=1`、`host_read=ignore`、`target_scope=produced`、`allow_weak_blind_labels=true`、`require_calibrated_models=false`、`models_run_id=45663886508,45193940806`（逗号分隔多个 run 时会合并为 ensemble）、`enter_threshold=0.75`、`exit_threshold=0.6`。

### 6.6 规则层已冻结

七条规则是「文本证据与声学证据不同步」这一失效形态的确定性补丁，到此为止**冻结**：不再往规则层加新规则，也不再针对 17 集 holdout 调参数。理由是继续叠加会开始拟合抽样噪声——单轮 F1 的 95% CI 宽度约 0.25，任何小于 0.05 的增益都无法与噪声区分，而每次改规则都会重新消耗一次 holdout 的独立性。

同时记录一个架构性上限：**边界 P95 ≤ 0.5 s 在当前架构下不可达**。起点对齐前的盲测 73 里，57 个匹配对的边界误差中位数 1.85 s，22 对超过 5 s、12 对超过 10 s（最大 15.49 s）。长尾都来自「解码区间本身错」：事件粒度是创意级，而声学解码看不出一条长广告位内部的创意切口，文本规则只能事后切片或收缩，无法把预测终点向前补足（详见 6.7 的实测归因）。

**校准门禁（`calibrated_models`）当前不可达，且瓶颈不在口径**：`deployment_calibration` 判严格的前提是边界阈值校准的内层 CV 上事件召回 ≥ 0.80。实测（run 46，90 集 / 34 feed）：纯声学重放召回 0.533；让校准重放补齐文本规则后（run 76）召回反而降到 0.317~0.567，因为抑制类规则（台标、无锚点、商业措辞）是按 NPR 风格调的，在访谈/科技为主的训练语料上净伤召回。两次都只产出 `cv_quality=limited_nested_cv`、`calibration_process_valid=false`，严格门禁启动即拒绝盲测（run 76 未产出 `blind_summary.json`）。结论：要让门禁通过，必须先提升训练语料上的事件召回（模型侧或按风格筛语料），继续改校准代码无效；该重放改动已回退，以免训练产物记录一个未经验证的阈值选择口径。另一处已知缺口：`merge_models` 会丢成员的 `metrics`，ensemble 路线永远过不了这个门禁。

### 6.7 边界长尾的实测归因（盲测 79/80）

用 `--debug-dump-dir`（`scripts/blind_test.py`）导出每集的窗口概率曲线与每条事件终点前后 25 s 的 onset/offset 分数后，三条结论取代了「终点是被精修拉回来的」这一猜测：

1. **终点提前不是精修造成的，是窗口解码器提前退出**：13 个「终点提前 5–15 s」的样本里，`decoded_end` 与最终终点完全一致。
2. **offset 头其实指认对了位置**：这 13 个样本的真终点 ±1 s 内都有 offset 峰（0.71–1.00）；够不到是因为精修搜索半径随事件长度自适应、上限 15 s。但把它放开延长会崩（两种门控下 p95 从 13.5 s 恶化到 21–22 s），因为 offset 头在**每个创意切换点**都出峰，声学上分不清「同一创意的报价/免责尾段」与「下一条创意开始」。
3. **起点的系统性偏差是吸附锚点选错**：真值起点就是那句话的开始（与 ASR 段起点距离中位数 0.00 s），而 `_cue_start` 吸附的是话术短语的词级中点（中位差 2.00 s）。改成对齐段起点（`align_to_segment_starts`）后，起点 ≤0.5 s 的匹配对从 6/45 升到 37/45，P50 0.77 → 0.00；整体 P50 0.82 → 0.64、P95 12.08 → 11.65。代价是 WWDTM 一集里一条事件被精修改短 6.4 s，IoU 掉到 0.197 而丢了一个 TP（TP 57→56），F1 变化落在噪声内。

误差分解（57 个匹配对）：只算起点 P95 = 7.31 s，只算终点 P95 = 13.50 s，**即使终点全对，P95 也只能到 7.31 s**。因此要把 P95 压到 1–2 s，必须在**转写段粒度**上重建事件范围（段级「创意归属」分类器，用 90 集标注里的逐段 `is_ad`/`brand` 训练，运行时只需 ASR 文本），而不是继续调声学端点的搜索与阈值。

段级方案的离线验证已经做完，**结论是当前信号不足以支撑**，三种做法都没有收益：

| 方案 | 做法 | 结果 |
| --- | --- | --- |
| 段级广告分类器 | 文本+时间特征（域名/优惠词/数字/段长/±2 段上下文），109 集逐段标注、留 feed 交叉验证 | 全量段上 P 0.11 / R 0.38 / F1 0.17（正样本占比 2.1%）；类别加权后没有质变 |
| 品牌连续性延长 | 从事件核心抽品牌词根，向后并入仍提到同一品牌的连续段（≤25 s） | 改好 6 例、改坏 7 例，P50 1.83 → 3.14，P95 13.50 → 13.62 |
| 声学 offset 延长 | 放开精修终点半径 + 两种门控 | P95 13.50 → 21–22 s |

共同原因：广告尾段（报价、免责、域名）经常**不重复品牌名**，而相邻创意/台内推广又常含相同的商业词，纯文本连续性分不开；声学 offset 头则在每个创意切换点都出峰。要越过这一步，需要段级的**声学连续性**（例如音乐床是否延续），这需要新的特征与训练，且无法用现有产物离线验证——目前未实施。

### 6.8 后续优化方向（按证据强度排序）

当前基线：**P .849 / R .862 / F1 .855，FP/h 0.62，边界 P50 0.64 s / P95 11.65 s**（artifact `dai-release-blind-80`）。验收门禁（P/R ≥ 0.90、P95 ≤ 0.50 s）未达标，`performance_targets_met=false`。剩余方向与各自的前提条件：

| 优先级 | 方向 | 已知证据 | 前提 / 风险 |
| --- | --- | --- | --- |
| 1 | **按风格筛选扩集**（新闻杂志类） | 109 集混风格扩集在四组配置下全部低于 90 集基线（.779/.740/.827 vs .846）；规则层在 34 feed 训练语料上净伤召回（run 76） | 需要新采集与标注；这是唯一未验证过的训练侧假设。若重试，必须按风格筛选，不能按 feed 轮询取集 |
| 2 | **段级声学连续性特征**（音乐床/制作床是否延续） | 6.7 的三种文本/声学端点方案全部失败，共同缺口是「同一创意内尾段的声学连续性」 | 需要新特征 + 重训；无法用现有 artifact 离线验证，只能整轮训练后盲测 |
| 3 | **人工复核盲测真值** | 当前 GT 的 `labels_source` 为 `ai_reviewed`（新 feed），边界由标注流水线从转写切出；96.5% 的真值边界正好落在 ASR 段边界 | 人工听音频复核后，`labels_source=human` 才允许 `performance_targets_met=true`；同时能验证「P95 ≤ 0.5 s」这个门禁是否本身就与标注口径匹配 |
| 4 | **校准门禁（`calibrated_models`）** | 卡点在内层 CV 事件召回 0.53（纯声学）/ 0.32~0.57（含规则）vs 要求 0.80；`merge_models` 还会丢 `metrics` | 必须先抬训练语料召回，属于方向 1/2 的下游；单独改校准代码无效（已验证并回退） |

不建议继续做的事，均有实测否决记录：规则层加规则或调参（6.6，已冻结）；声学端点搜索半径与阈值（6.7 三组实验）；纯文本的段级创意归属（6.7 表格）；不区分来源的全局重叠去重（6.5 否决清单）。


## 7. 代码地图

| 文件 | 职责 |
| --- | --- |
| `dai_detect/audio.py` | 单次解码、48 kHz 立体声、16 kHz 单声道下混 |
| `dai_detect/features.py` | 16 kHz 帧级声学特征 |
| `dai_detect/forensic.py` | 48 kHz 立体声取证帧 |
| `dai_detect/single_features.py` | 多尺度窗口特征与训练样本构造 |
| `dai_detect/ad_classifier.py` | 窗口广告概率模型（含 `kind=ensemble` 的概率平均） |
| `dai_detect/mlp_model.py` | MLP 训练/导出/前向（纯 NumPy） |
| `dai_detect/speech_cues.py` | 词级时间 → 内容线索；赞助商话术、台标语、重复段落锚点 |
| `dai_detect/cue_rules.py` | 推理期七条文本规则（3.6） |
| `dai_detect/boundary_model.py` | 帧级边界变化特征与模型 |
| `dai_detect/temporal_decoder.py` | 时序解码 |
| `dai_detect/refinement.py` | 边界精修 |
| `dai_detect/decode_config.py` | 训练评估与推理共用的 enter/exit 阈值 |
| `dai_detect/single_episode.py` | 单音频端到端检测（解码 → 规则 → 时间轴） |
| `dai_detect/evaluation.py` | 事件级最大匹配指标 |
| `scripts/train_single_episode.py` | 训练广告/边界模型 |
| `scripts/merge_models.py` | 合并多个分类器为 ensemble 模型 |
| `scripts/blind_test.py` | 盲测与真值评估 |
| `scripts/snapshot_audio.py` | 按字节归档音频快照，产出身份清单 |
| `models/*.json` | 运行时模型 |
| `datasets/annotations.jsonl` | 人工标注清单 |
