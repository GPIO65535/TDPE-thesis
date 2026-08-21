# 项目进度

## 重要决定
- [x] TDPE 的原始二维模式前处理保留到概率矩阵 `P`。
- [x] **SCR-TDPE 定义定为 V1（2026-08-16 用户确认）**：对 P 的 n×n 网格概率降序排序 → 一维累积 F → 累积残差 R=1-F → 归一化 Q → Shannon 熵（`1/(2 ln n)` 归一化）。早期四方向二维前缀和（V0）因熵饱和被废弃。
- [x] **CSDEn 对照结论（2026-08-16）**：V1 的核心公式（F→R→Q→H）与 CSDEn 论文 Eq.8–Eq.10 同构，但有三处**有意的结构性改编**——①输入对象是 TDPE 的二维模式分布 P（非频谱功率）；②多了按概率降序排序步骤（CSDEn 按频率顺序累积）；③无 bin 内聚合。结论：**保留 V1**，论文表述用"借鉴 CSDEn 的累积残差熵框架（累积分布→累积残差→归一化→Shannon熵），应用于 TDPE 的二维模式概率分布，并按概率降序建立累积顺序"。完整对照见文档 2.4 节。
- [x] 当前唯一主入口为 `C:\Users\weichengbing\Desktop\论文\scr_tdpe_unified.py`。
- [x] 当前说明文档为 `D:\bj\论文\SCR-TDPE二维模式熵.md`（V1 + 2.4 方法溯源）。
- [x] 用户确认仿真范围：只按 TDPE 论文 Section 3/4 执行（不加 CSDEn 论文补充实验）。
- [x] 已通读两篇论文并核对实验清单：CSDEn（MSSP 206(2024)110905）、TDPE（CSF 209(2026)118558）。

## 已完成事项
- [x] 统一脚本 `scr_tdpe_unified.py` 切换为 V1：`scr_tdpe_from_probability` 标量返回、删除四方向常量与 `--include-directions`。自检：TDPE=0.032158768769310（不变），SCR-TDPE=0.397609070827102，特征形状 (2,2)。
- [x] 重新生成三个数据集 10 维 SCR-TDPE 特征：cwru (1258,10)、hust (1000,10)、seu (1000,10)，全部有限值；旧 50 维备份在 `tmp/scr_50d_old_definition_backup/`。
- [x] 新增 `comparison_entropies.py`：AE(m=2,r=0.15)/SE(m=2,r=0.15)/PE(m=4)/DE(c=6,m=4)，参数同 TDPE 论文 Table 1；AE/SE 分块 cdist 控制内存。
- [x] 新增 `reproduce_section3_all_metrics.py`：六指标 Section 3.1-3.4 全套仿真；结果与图在 `section3_results/`；旧 TDPE-only 备份在 `tmp/section3_results_tdpe_only_backup/`。
- [x] V1 版六指标 Section 3 仿真验证通过（50 样本、8 并行）：
  - 3.1 n=15：SCR=[0.622, 0.633, 0.665, 0.689] 单调正确（TDPE=[0.539,0.594,0.648,0.703]）；
  - 3.2 长度 CV：L=400 → 0.0076，L=5000 → 0.0017（与 TDPE 同级，优于 AE/SE）；
  - 3.3 MIX 0.45→0.86、AR1 0.86→0.46、Chirp 0.28→0.66（趋势正确）；
  - 3.4 MIX 间距：SNR=10 → 0.0923，SNR=-10 → 0.0094（与 TDPE 同量级，MIX 排序保持）。
- [x] 说明文档 `D:\bj\论文\SCR-TDPE二维模式熵.md` 全面整理（713 行 → 追加 2.4 节后约 770 行）：2.3 定义演进、**2.4 方法溯源（CSDEn 逐条对照与改编说明）**、3.2 对比熵模块、3.3 仿真脚本、8.3 六指标验证、10 论文实验对照表；**第 9 节论文表述改为准确措辞**（"借鉴 CSDEn 的累积残差熵框架…按概率降序建立累积顺序"）。
- [x] 创建 V1 验证与回滚工件：`SCR_TDPE_V1_UPDATE.diff`、`SCR_TDPE_V1_UPDATE_VERIFICATION.txt`、`ROLLBACK_SCR_TDPE_V1_UPDATE.sh`（V0 备份 `tmp/scr_tdpe_unified_v0.py` 行为等价已自检验证）。
- [x] 数值演示脚本：`tmp/demo_scr_tdpe_steps.py`（P 之后分支逐步）、`tmp/demo_scr_tdpe_full_flow.py`（从原始信号到 10 维特征的完整流程）。
- [x] P1 KNN 诊断协议已完成：命令 `python -X utf8 scr_tdpe_unified.py evaluate ... --neighbors 1 --repeats 30`，50/50 分层划分、seed=42+i；HUST TDPE `Maximum=98.20%, Mean=96.75%, Std=0.59%, Minimum=95.40%`，SCR-TDPE `94.60%, 92.45%, 1.11%, 89.80%`；SEU TDPE `97.60%, 96.20%, 0.75%, 94.40%`，SCR-TDPE `95.60%, 94.10%, 0.98%, 92.00%`。表格写入 `results/hust_scr_tdpe_knn_table.csv`、`results/seu_scr_tdpe_knn_table.csv`，原入口的逐次 CSV 也写入 `results/{hust,seu}_{tdpe,scr_tdpe}_knn_summary.csv`。CWRU 补充结果：TDPE `98.57%, 97.22%, 0.68%, 95.71%`；SCR-TDPE `96.34%, 94.17%, 0.66%, 93.00%`。
- [x] P1 混淆矩阵已完成：seed=42 的单次 50/50 分层 KNN，HUST TDPE/SCR-TDPE=`97.40%/90.80%`，SEU=`95.80%/94.00%`；CSV 为 `results/hust_scr_tdpe_confusion.csv`、`results/seu_scr_tdpe_confusion.csv`，图为 `figures/hust_scr_tdpe_confusion.png`、`figures/seu_scr_tdpe_confusion.png`。
- [x] P1 多分类器对比已完成：新增 `run_diagnosis_experiments.py`，按论文参数运行 KNN/BP(30 ReLU)/ELM(100 sigmoid)/DT(30 splits)/LDA/RF(30 trees)，30 次分层 50/50，输出 `results/hust_scr_tdpe_multi_classifier_table.csv`、`results/seu_scr_tdpe_multi_classifier_table.csv` 及逐分类器 CSV，图为 `figures/hust_scr_tdpe_multi_classifier.png`、`figures/seu_scr_tdpe_multi_classifier.png`。HUST TDPE 均值 KNN/BP/ELM/DT/LDA/RF=`96.75/94.42/96.65/94.35/96.54/96.86%`，SCR-TDPE=`92.45/78.44/92.66/88.21/90.17/92.67%`；SEU TDPE=`96.20/89.69/96.13/93.73/88.87/95.87%`，SCR-TDPE=`94.10/83.25/94.67/93.44/86.48/95.27%`。BP 的 1000 次迭代上限产生过 `ConvergenceWarning`，命令退出状态仍为 0，结果已保留。
- [x] P1 代码/回滚工件已验证：`run_diagnosis_experiments.py` 是从 `evaluate_repeated_knn.py` 复制后修改的实验分支，TDPE/SCR-TDPE 核心未改；配套 `RUN_DIAGNOSIS_EXPERIMENTS.diff`、`RUN_DIAGNOSIS_EXPERIMENTS_VERIFICATION.txt`、`ROLLBACK_RUN_DIAGNOSIS_EXPERIMENTS.sh` 已创建，独立副本回滚后恢复基线 SHA-256，活动修改文件保持不变。
- [x] P2 六指标 t-SNE 已完成：`run_p2_experiments.py` 对 HUST/SEU 的 TDPE、AE、SE、PE、DE、SCR-TDPE 10-D 特征执行标准化 t-SNE（perplexity=30、seed=42），每个坐标 CSV 1000 行；图为 `figures/hust_six_metric_tsne.png`、`figures/seu_six_metric_tsne.png`，坐标在 `results/{hust,seu}_{tdpe,ae,se,pe,de,scr_tdpe}_tsne_coordinates.csv`。
- [x] P2 Case 3 已完成：按 Table 4 参数 CRSDE(m=4)、LDE(m=4,c=6)、EDE(m=4,c=6)、FDivE(m=4,c=100)，KNN K=1、30 次、50/50 分层；HUST 均值 TDPE/CRSDE/LDE/EDE/FDivE=`96.75/98.17/98.03/99.00/46.90%`，SEU=`96.20/81.66/83.45/89.14/20.33%`。汇总为 `results/advanced_entropy_case3_summary.csv`，图为 `figures/advanced_entropy_case3_comparison.png`。
- [x] P2 特征 bundle 已验证：`results/hust_p2_feature_bundle.npz`、`results/seu_p2_feature_bundle.npz` 均包含十个 1000×10、有限值特征矩阵；形状记录在 `results/{hust,seu}_p2_feature_shapes.csv`。
- [x] `D:\bj\论文\SCR-TDPE二维模式熵.md` 已同步 P1/P2：新增 3.6、6.7、7.4、8.4，更新第 10/11 节、实验表格、Case 3 数值与输出路径；原文备份为 `D:\bj\论文\SCR-TDPE二维模式熵.before_p2_update.md`。
- [x] P2 验证/回滚工件已完成：`RUN_P2_EXPERIMENTS.diff`、`RUN_P2_EXPERIMENTS_VERIFICATION.txt`、`ROLLBACK_RUN_P2_EXPERIMENTS.sh`；文档对应 `SCR_TDPE_P2_DOCUMENT_UPDATE.diff`、`ROLLBACK_SCR_TDPE_P2_DOCUMENT_UPDATE.sh`，副本回滚后基线哈希恢复，活动文件保持更新。

## 未完成待办
- [x] [P1] 按 TDPE 论文协议（KNN K=1、30次重复、50/50 分层）评估 HUST/SEU 的 TDPE-10D 与 SCR-TDPE-10D，产出 Table 2/3 风格统计；结果见 `results/*_scr_tdpe_knn_table.csv`。
- [x] [P1] 生成混淆矩阵图（对应 TDPE 论文 Fig.11/16）；结果见 `figures/*_scr_tdpe_confusion.png` 与 `results/*_scr_tdpe_confusion.csv`。
- [x] [P1] 多分类器对比 KNN/BP/ELM/DT/LDA/RF（对应 Fig.12/17）；结果见 `figures/*_scr_tdpe_multi_classifier.png` 与 `results/*_scr_tdpe_multi_classifier_table.csv`。
- [x] [P2] 多指标并排 t-SNE 图（对应 Fig.10/15，TDPE vs AE/SE/PE/DE/SCR-TDPE）；结果见 `figures/{hust,seu}_six_metric_tsne.png`。
- [x] [P2] 高级熵对比 CRSDE/LDE/EDE/FDivE（对应 Fig.18，Case 3）；结果见 `results/advanced_entropy_case3_summary.csv` 与 `figures/advanced_entropy_case3_comparison.png`。
- [x] [P2] 论文方法部分写作素材：SCR-TDPE 公式、流程图、与 CSDEn/TDPE 的关系论述；2.4、3.6、7.4、9、10、11 节已同步。

## 当前上下文
- 当前问题：把 CSDEn 方法应用到 TDPE 中形成改进熵（已定稿为 V1 并完成 CSDEn 对照说明），按 TDPE 论文做相同的仿真（Section 3 已完成）与故障诊断实验（Section 4，进行中）。
- 最近一步操作：完成 HUST/SEU P2 六指标 t-SNE 与 Case 3 高级熵对比；更新 D:\bj\论文\SCR-TDPE二维模式熵.md，并完成单元测试、核心回归、CSV/PNG 检查和代码/文档副本回滚验证。
- 下一步：P1/P2 实验与文档同步已完成，后续仅需论文排版、引用核对和独立复现实验；可复现实验入口：
  - `python -X utf8 run_p2_experiments.py --datasets hust seu --repeats 30 --n-jobs 8 --seed 42 --perplexity 30`
  - `python -X utf8 run_diagnosis_experiments.py --datasets hust seu --repeats 30 --neighbors 1 --test-size 0.5 --seed 42 --confusion-seed 42`
  - CWRU 为额外数据集已完成补充评估。
- 已知参数：`segment_length=2048`、`max_scale=10`、`grid_density=15`、每类200样本；HUST/SEU 与论文协议一致。
- 上下文容量：按字符数/2 估算，剩余充足（>40%）；本次为重要节点进度保存。

## 给 Codex 的下一步指令（可直接复制）

```
项目：把 CSDEn（MSSP 206(2024)110905）的累积残差熵思想融合进 TDPE（CSF 209(2026)118558），
得到改进熵 SCR-TDPE，并按 TDPE 论文做相同的仿真与轴承故障诊断实验。

当前状态（已由主 agent 完成，勿重做）：
1. SCR-TDPE 已定稿为 V1：对 TDPE 的 15x15 概率矩阵 P 的正值降序排序 →
   一维累积 F → 残差 R=1-F → 归一化 Q → Shannon 熵（1/(2 ln 15) 归一化），
   实现在 scr_tdpe_unified.py 的 scr_tdpe_from_probability()。
   注意：早期 V0（四方向二维前缀和）已废弃，勿恢复。
2. 三个数据集分段与 10 维特征已就绪：processed/{cwru,hust,seu}_{segments,tdpe_features,scr_tdpe_features}.npz
   （CWRU 1258×10、HUST 1000×10、SEU 1000×10）。
3. 对比熵模块 comparison_entropies.py（AE/SE/PE/DE，参数同 TDPE 论文 Table 1）。
4. Section 3 六指标仿真已完成（reproduce_section3_all_metrics.py，结果在 section3_results/）。
5. 方法说明与 CSDEn 对照在 D:\bj\论文\SCR-TDPE二维模式熵.md（2.3 定义演进、2.4 方法溯源、10 实验对照）。

下一步任务：
1. P1/P2 实验与结果文件已完成。
2. 后续进行论文正文排版、引用核对和独立复现实验。

约束与注意：
- 不要改动 TDPE 前处理（probability_matrix/tdpe）与 SCR-TDPE 核心公式，除非有实验证据；
- 论文协议：HUST/SEU 每类 200 样本、2048 点、10 尺度、网格 15×15；
- 结果写回 results/ 与 figures/，完成后同步更新 progress.md。
```

## 容量记录
- total / used / remaining：当前接口未提供精确上下文计量。
- 来源：`conservative-approximation`；本次完成重要节点进度保存。

## 更新时间
2026-08-17 11:39 Asia/Shanghai
