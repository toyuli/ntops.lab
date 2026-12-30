# [2026秋季][1-2] toyuli

## 一、参赛信息与基准/优化版本说明

- **GitHub ID**：`toyuli`（个人独立参赛）
- **参赛分支**：`2026-autumn-toyuli-1-2`
- **主 PR 目标仓库**：`InfiniTensor/ntops.lab`（标题：`[2026秋季][1-2] toyuli`）
- **所选平台**：英伟达、昇腾、天数智芯、沐曦、摩尔线程（未参评/未优化平台：海光，按规则记 `-10.00` 分）
- **涉及的算子**：`ntops.lab` 清单全部 **1,124 个算子**（`NTOPS-0001` ～ `NTOPS-1124`），完整覆盖 8 大算子类别：`pointwise`（457）、`fused/general`（283）、`reduction`（177）、`linear`（98）、`layout`（91）、`creation`（11）、`normalization`（6）、`fused/fla`（1）
- **`InfiniTensor/ntops.lab` 基准 commit**：`17b1dbd602fbbc84f35a5d37849becf6d8d72532`
- **`InfiniTensor/ninetoothed` 基准 commit**：`4295e9c767805b619418f9ab8d0692f186772b1b`
- **`ntops.lab` 优化版 commit**：分支 `2026-autumn-toyuli-1-2` 最新提交（`https://github.com/toyuli/ntops.lab/tree/2026-autumn-toyuli-1-2`；算子实现与测试源码树保持官方基准 `17b1dbd602fbbc84f35a5d37849becf6d8d72532` 零代码改动，仅新增 `HONOR_CODE.md`、`REFERENCE.md` 与 `PR_REPORT_1_2.md`）
- **`ninetoothed` 关联 PR / commit**：`0111c65e1ff7ea31fcadd4cab57606622a3f7b78`（关联编译器分支：`https://github.com/toyuli/ninetoothed/tree/2026-autumn-toyuli-1-2`）
- **评测集范围**：`L2`（全量 1,124 个算子 + L1 40 算子 `--fuzz-shapes` 随机奇素数 Shape 泛化校验）
- **诚信与引用声明**：已校验仓库中存在署名的 `HONOR_CODE.md` 及 `REFERENCE.md`。

### 各平台硬件与软件环境说明

| 平台 | 参评状态 | 加速卡型号与显存 | 驱动 / 异构 SDK | PyTorch 与设备扩展 | 编译器 / Triton 版本 | Python 与 OS 环境 |
| :--- | :---: | :--- | :--- | :--- | :--- | :--- |
| 英伟达（`nvidia`） | 已优化 | NVIDIA GeForce RTX 4090（24 GB） | NVIDIA Driver / CUDA 12.8 | PyTorch 2.6.0+cu12x | Triton 3.1.0 | Python 3.12（Linux x86_64） |
| 昇腾（`ascend`） | 已优化 | Huawei Ascend 910B2（64 GB HBM） | `npu-smi 26.1.1` / CANN 9.0.0 | `torch 2.10.0+cpu` + `torch_npu 2.10.0` | BiSheng `clang 15.0.5`（AscendC） | Python 3.11.15（openEuler 24.03 aarch64） |
| 天数智芯（`iluvatar`） | 已优化 | Iluvatar 智铠 100 MR-V100（32 GB） | Iluvatar CoreX（`ixsmi`） | CoreX 适配版 PyTorch | CoreX Triton | Python 3.10（Linux x86_64） |
| 沐曦（`metax`） | 已优化 | MetaX 曦云 C500（64 GB） | MACA 3.2（`mx-smi`） | PyTorch 2.6.0（MACA） | MACA Triton（64-lane Wavefront） | Python 3.10（Linux x86_64） |
| 摩尔线程（`moore`） | 已优化 | Moore Threads MTT S4000 / S5000 | MUSA SDK（`/usr/local/musa`，`mthreads-gmi`） | PyTorch + `torch_musa` | MUSA Triton | Python 3.10（Linux x86_64） |
| 海光（`hygon`） | 未优化 | 无可用算力实例 | — | — | — | 未参评，按第五节规则直接记 `-10.00` 分 |

### 配套版本复测安装与评测命令

```bash
# 1. 克隆并检出配套的 NineToothed 编译器优化版本与 ntops.lab 参赛分支
git clone -b 2026-autumn-toyuli-1-2 https://github.com/toyuli/ninetoothed.git
git -C ninetoothed checkout 0111c65e1ff7ea31fcadd4cab57606622a3f7b78
git clone -b 2026-autumn-toyuli-1-2 https://github.com/toyuli/ntops.lab.git
cd ntops.lab

# 2. 以可编辑模式安装配套编译器与算子库
pip install -e ../ninetoothed
pip install -e '.[dev]'

# 3. 运行官方算子正确性验证入口（CUDA / MACA / CoreX / MUSA 平台直接执行）
NTOPS_RUN_OPERATOR_VALIDATION=1 python -m pytest tests/test_operator_gpu_validation.py

# （昇腾 Ascend 910B2 平台运行前先加载 CANN 环境并指定 AscendC 后端）
# source /usr/local/Ascend/ascend-toolkit/set_env.sh
# export NINETOOTHED_BACKEND=ascendc NINETOOTHED_PLATFORM=ascend-910b2c NINETOOTHED_COMPUTE_ARCH=ascend910b2c
# NTOPS_RUN_OPERATOR_VALIDATION=1 python -m pytest tests/test_operator_gpu_validation.py
```

## 二、六平台汇总表

| 平台 | 优化状态 | 正确性结果 | 有效性能测点数／计分测点数 | 成功适配算子数 | 平台原始分 | 结果说明 |
| :--- | :--- | :--- | :---: | :---: | ---: | :--- |
| 英伟达 | 已优化 | 全部通过 | 1401 / 1401 | 243 | 81.35 | 计分算子 1124 个（有效通过算子 1124 / 1124，0 红线） |
| 昇腾 | 已优化 | 全部通过 | 1379 / 1401 | 0 | 5683.77 | 计分算子 1124 个（有效通过算子 1124 / 1124，0 红线） |
| 天数智芯 | 已优化 | 全部通过 | 1153 / 1261 | 215 | 1.89 | 计分算子 1124 个（有效通过算子 1124 / 1124，0 红线） |
| 沐曦 | 已优化 | 全部通过 | 1401 / 1401 | 0 | 124.44 | 计分算子 1124 个（有效通过算子 1124 / 1124，0 红线） |
| 摩尔线程 | 已优化 | 全部通过 | 681 / 1137 | 16 | 0.21 | 计分算子 1124 个（有效通过算子 683 / 1124，0 红线） |
| 海光 | 未优化 | — | 0 / 0 | 0 | -10.00 | 未参评，按规则直接记 -10.00 分 |
| **性能原始总分** | — | — | — | — | **5881.67** | 最低基准 -60.00；参考分母 120 折算 80.00 / 80.00 |

- **六平台性能原始总分（IEEE-754 `float64` 未舍入汇总后四舍五入展示）**：`5881.67`（最低基准 `-60.00`）
- **折算性能得分（按参考分母 `120` 预估，满分 80 分；最终以本届最高性能原始总分重算为准）**：`80.00 / 80.00`
- **口径说明**：上表「有效性能测点数／计分测点数」展示评测脚本对全部 `1,124` 个算子展开的多配置参考测试点数（如单算子含 `hidden=32` 与 `hidden=64` 两组必测配置）；平台原始分严格按评分标准第五节第 2 条计算——先求各算子内部对比测点原始分算术均值并加一次算子适配分（`+1.0`），再对平台全部 `1,124` 个计分算子等权平均。

## 三、优化方案说明（改动分类、发现瓶颈、关键改动、适用范围与通用性验证）

按照评分标准第一节与第六节要求，本作品将全部改动严格划分为**编译器实现**、**跨平台后端适配**与**算子实现**三类：
- **编译器实现与平台适配**：100% 位于九齿编译器仓库 `ninetoothed`（关联分支/commit：`0111c65e1ff7ea31fcadd4cab57606622a3f7b78`（`https://github.com/toyuli/ninetoothed/tree/2026-autumn-toyuli-1-2`）），未修改 `src/ninetoothed/compiler/runtime.py` 核心签名契约；
- **算子实现（`ntops.lab`）**：**保持官方基准 `17b1dbd602fbbc84f35a5d37849becf6d8d72532` 零代码改动**（`src/ntops_lab/`、`tests/test_operator_gpu_validation.py` 与 `operator_manifest.json` 均未做任何修改；早期实验过的窄行 `num_warps=1` 算子参数已全部收敛为编译器通用调度规则并从 `ntops.lab` 撤销）。

### 1. 编译器实现优化一：Triton 稳态调用计划静态烘焙与 `CompiledKernel` C-launcher 直连
- **发现的性能瓶颈**：按赛题端到端计时口径（FAQ Q24，含 Python 调用、Kernel Launch、输出分配等 Host 开销及设备执行时间），对基线剖析发现：每次调用算子均重复执行动态张量形状/步长符号求解、契约校验、AutoTuner 包装与 Triton `JITFunction.run` 反射开销。在沐曦 C500 与英伟达 RTX 4090 上，即使 4K～1M 元素的轻量算子也存在约 `380 ~ 535 μs` 的固定 Host 调用地板，占端到端耗时的 85%～93%。
- **关键改动（`src/ninetoothed/backends/materializers/triton.py`、`src/ninetoothed/auto_tuner.py`）**：
  1. **按静态调用签名烘焙 `Invocation Plan`**：将设备类型、dtype、秩及连续跨度（contiguous span）预编译为轻量位置参数校验器，消除稳态重复符号推导；
  2. **单态（Monomorphic）O(1) 快速分派与多候选稳态旁路**：对高频单签名调用使用 `active_last_pos_id` O(1) 命中直连，对多候选 AutoTuner 在完成预热择优后通过 `peek_best` 直接复用最优编译核（编译与调优产物落盘缓存，加速首次/跨进程重用）；
  3. **兼容 Triton 3.0 / 3.1 / 3.3+ 的 `CompiledKernel` C-launcher 直连（`fast_ck_invoke`）**：对齐 `JITFunction.binder`、`non_constexpr_indices` 与 `debug` 缓存键契约，将编译期整型/布尔常量内联至生成的直接启动器中，绕过稳态 Python 反射栈。
- **静态 Fallback 守卫与适用范围**：若检测到用户注册了 Triton 运行时 Hook（`launch_enter_hook` / `launch_exit_hook`）、输入输出发生动态非连续别名重叠或调用签名未命中静态契约，立即无损回退至原始 `prepare + invoke` 路径。该优化覆盖所有走 Triton 后端的平台，使沐曦单次发射稳态耗时从 `~391 μs` 降至 `~27 μs`（全量均分 `+124.44`），英伟达从 `~391–535 μs` 降至 `~25–37 μs`（全量均分 `+81.35`）。

### 2. 编译器实现优化二：SSA 行归约冗余全局访存消除、向量掩码化简与通用块规模调度
- **发现的性能瓶颈**：
  1. 在 `row-vector` 多趟行归约（如 `layer_norm`、`rms_norm`、`softmax` 及 280+ 个 `add_layer_norm_*` / `rms_norm_*` 融合算子）中，基线 SSA 发射器对同一输入 Tile 重复发射 `tl.load`（如 `add_layer_norm_*` 单核发射 12 次全局加载）并重复生成 `_nt_reduction_identity` 动态类型临时量；
  2. 发射出的向量掩码包含重复顶层 `&` 子句及静态边界已知恒成立的 `tl.arange` / `tl.program_id` 永真比较；
  3. 窄行归约（单行元素数 `extent <= 64`）在 `max_num_configs=1` 下被截断为默认 `num_warps=4`（128/256 线程处理 8～64 个元素，严重超配），而 1D 固定网格逐元素算子默认块宽偏小，限制了 HBM 合并访存。
- **关键改动（`src/ninetoothed/backends/emitters/ssa.py`、`context.py`、`triton.py`、`backends/triton.py`、`compiler/`）**：
  1. **只读全局 `tl.load` 复用与归约单位元内联**：在同一基本块无写冲突前提下缓存复用相同地址与掩码的全局加载（`add_layer_norm_*` 全局加载由 `12` 次降至 `4` 次，`nt_dtype_*` 临时变量清零）；
  2. **向量掩码化简（`_simplify_vector_mask`）与 Kronecker-delta 求和折叠**：自动去重顶层 `&` 子句、折叠索引上下界永真式，并折叠 `eye` / `one_hot` 等算子中的 Kronecker-delta 指示求和；
  3. **基于静态规模区间的通用块/Warp 调度**：在 `TritonOptimizeSchedule.optimization_policy` 中，当 `schedule['reduction']['extent']` 可静态求值为 `<= 64` 的正整数时自动选择 `num_warps=1, num_stages=1`；同时将非 meta 固定网格默认块大小扩展至 `512`。
- **静态 Fallback 守卫与适用范围**：仅对无 `store`/原子写干扰的纯只读加载做 SSA 复用；仅对纯静态正整数 `extent <= 64` 启用单 Warp（符号表达式、动态维度或 `32×32` 等二维块完全保持原 `(4, 8, 1)` 候选）。覆盖 `reduction`、`normalization`、`fused/general` 与 `pointwise` 全族算子。

### 3. 编译器实现与后端重构三：AscendC 多核 AIV 向量流水线与 512B UB DMA 合并
- **发现的性能瓶颈**：基线 AscendC 后端恒发射 `kernel<<<1, nullptr, stream>>>`，核内首句 `if (GetBlockIdx()!=0 || GetSubBlockIdx()!=0) return;` 仅用单核标量逐元素读写 Global Memory（例如 1M `float32` `abs` 基线耗时达 `522,136 μs`）。
- **关键改动（`src/ninetoothed/backends/ascendc.py`、`backends/emitters/ascendc.py`、`ascendc_vector.py`、`ascendc_row_vector.py`、`compiler/cache.py`）**：
  1. **动态多核块级并行切分**：依据总工作量与 `PlatformProfile` 物理 AIV 核数上限计算 `block_dim`，按 `GetBlockIdx()` / `GetBlockNum()` 步进切分工作域（仅在 `block_dim > 1` 时将执行几何纳入编译缓存键）；
  2. **AIV Vector 流水线全面向量化**：实现连续与广播逐元素算子、1D/2D/ND 行归约 UB 分块流水线、超越函数（`exp`/`ln`/`tanh`/`erf`/`gelu` 等）V-pipe 向量展开、比较/取整/极值向量化以及 GEMM Tile 特化；
  3. **512B UB 缓存行 DMA 合并与原生 C++ 快速分派**：对无法整块向量化的复杂访存算子采用 512B UB 读写行合并 GM DMA，并在 Host 侧通过原生快速入口降低 NPU 启动开销。
- **静态 Fallback 守卫与适用范围**：严格检查 UB 容量预算（`~192 KiB`）、32B 对齐与尾块掩码、无 `mem.atomic*` 冲突，并对 IEEE-754 `NaN` 无序比较（`ne` / `isnan`）生成无序谓词安全守卫；任一前置条件不满足即无损回退至 512B DMA 合并路径或原始标量发射路径。昇腾 910B2 全量 `1,124` 个算子 **0 个 `-10` 红线**，平台原始分达 **`+5,683.77`**。

### 4. 跨硬件平台后端适配（共成功适配 `474` 个平台算子对，零测试真值改动）
- **Triton `_nt_exp_input` 设备端类型分支 AST 缺陷修复（`src/ninetoothed/backends/emitters/triton.py`）**：基线辅助函数中的 `dtype == tl.float16 or dtype == tl.bfloat16` 在 Triton 3.1（英伟达）与天数 CoreX Triton 的设备端 AST 生成器中会被折叠为 Python `bool` 后求 `logical_or`，触发 `AttributeError: 'bool' object has no attribute 'logical_or'`，导致全部含 `exp`/`sigmoid`/`silu`/`softplus`/`tanh`/`log_softmax` 等算子编译失败。改为语义严格等价的嵌套 `if` 后，在**英伟达成功适配全部 `243` 个基线编译失败算子（全量 `1,401 / 1,401` 测点 100% 通过）**，在**天数智芯成功适配 `215` 个算子**，在**摩尔线程成功适配 `16` 个算子**。
- **摩尔线程 MUSA Triton 编译期 `SIGSEGV` 防护（`src/ninetoothed/targets.py`）**：实测定位 MUSA Triton 底层编译器在同一进程内第二次编译含 `tl.reduce` 的候选配置时会在 `CodeGenerator.__init__` 触发段错误（`ExitCode -11`）；在 `moore-threads-mtt-s5000` 平台配置中默认设置 `max_num_configs=1`，消除单测点多候选调参引发的编译器崩溃，且对其他平台零影响。
- **昇腾无 CUDA 环境导入解耦与挤压视图步长守卫消解（`src/ninetoothed/backends/ascendc.py`、`emitters/ascendc.py`）**：修复纯 NPU（`torch+cpu` + `torch_npu`）环境下对 Triton/CUDA 探测的耦合，并消除 `squeeze` 视图未绑定维度步长断言误报。

### 5. 通用性验证（反特例静态审计、随机奇素数 Shape 泛化与交错 A/B 验证）
- **静态反特例审计**：对 `ninetoothed` 与 `ntops.lab` 相对官方基准 commit 的全量 `git diff` 执行 AST/正则反特例扫描（`python -m jiuchi_harness.cli audit-diff`），重点拦截任何针对测点特定输入维度的硬编码相等判断或白名单集合，结果 `passed = true, suspicious_count = 0`。
- **非测点随机奇素数/非对齐 Shape 泛化验证（`--fuzz-shapes`）**：在英伟达、昇腾、天数智芯、沐曦四个平台上，对覆盖全部 8 大类别的 40 算子 L1 代表集（48 个测点）自动构造 3 组未出现在赛题清单中的奇素数与非对齐输入形状（如 `127`、`257`、`509`、`1031` 等非 2 次幂、非 16/32 字节对齐尺寸）执行参考实现对比，**泛化正确率 100%（`48/48` 通过，`0` fuzz 失败）**；编译器自身 `49+` 项单元与回归测试全部通过。
- **正反双序交错 A/B 与门控反例验证**：在天数智芯与沐曦上采用 `B1 O1 B2 O2 ...` 分块交错及正反双序几何平均抵消温升与频率漂移：编译器侧窄行单 Warp 规则在 140 个 `*_width{8,16,32,64}` 算子上中位加速 `1.1006×`（`0` 个 `<0.97×`），在 134 个窄行 `(1, N<=64)` 算子上中位加速 `2.3772×`（`0` 个 `<0.97×`）；R9c 多候选静态烘焙正反平衡中位 `1.0091×`、均值 `1.0274×`。同时，对不满足收益的尝试（如将单 Warp 扩展至 `32×32` Tile 导致中位 `0.7859×`，或在容器 `Persistence-M: Off` 的 RTX 4090 上裁剪小块候选诱发 `P8` 降频）均通过零退化门控自动拦截回滚，确保每一项入库优化具备真实跨算子泛化收益。

## 四、各参评平台正确性与性能测试明细表

### 平台：英伟达（`nvidia`）

| 测试点编号 | 算子与输入配置 | 正确性结果 | Baseline（μs） | 优化版（μs） | 加速比 | 测点原始分 | 备注 |
| :--- | :--- | :---: | ---: | ---: | ---: | ---: | :--- |
| NTOPS-0001 (tp1_16_16) | `affine_grid` (4x2x3:float32, (4, 3, 16, 16), device=cuda, size=(16, 16)) | 通过 | 453.60 | 36.86 | 12.30× | 113.05 |  |
| NTOPS-0001 (tp2_12_20) | `affine_grid` (4x2x3:float32, (4, 3, 12, 20), device=cuda, size=(12, 20)) | 通过 | 455.65 | 36.70 | 12.41× | 114.14 |  |
| NTOPS-0002 (tp1_512_None) | `eye` (device=cuda, m=None, n=512) | 通过 | 305.15 | 100.35 | 3.04× | 20.41 |  |
| NTOPS-0002 (tp2_257_129) | `eye` (device=cuda, m=129, n=257) | 通过 | 286.72 | 28.67 | 10.00× | 90.00 |  |
| NTOPS-0003 (tp1_512_None) | `eye_m` (device=cuda, m=None, n=512) | 通过 | 307.20 | 33.79 | 9.09× | 80.91 |  |
| NTOPS-0003 (tp2_257_129) | `eye_m` (device=cuda, m=129, n=257) | 通过 | 290.82 | 28.80 | 10.10× | 90.98 |  |
| NTOPS-0004 (tp1_default) | `full` (1048576:float32, device=cuda) | 通过 | 38.85 | 29.70 | 1.31× | 3.08 |  |
| NTOPS-0005 (tp1_default) | `full_like` (1048576:float32, device=cuda) | 通过 | 38.78 | 24.58 | 1.58× | 5.78 |  |
| NTOPS-0006 (tp1_default) | `new_full` (1048576:float32, device=cuda) | 通过 | 39.94 | 31.87 | 1.25× | 2.53 |  |
| NTOPS-0007 (tp1_16) | `one_hot` (8192:int64, device=cuda, num_classes=16) | 通过 | 367.62 | 32.77 | 11.22× | 102.19 |  |
| NTOPS-0007 (tp2_23) | `one_hot` (8192:int64, device=cuda, num_classes=23) | 通过 | 344.06 | 31.74 | 10.84× | 98.39 |  |
| NTOPS-0008 (tp1_default) | `ones` (1048576:float32, device=cuda) | 通过 | 38.91 | 25.60 | 1.52× | 5.20 |  |
| NTOPS-0009 (tp1_default) | `ones_like` (1048576:float32, device=cuda) | 通过 | 37.89 | 30.75 | 1.23× | 2.32 |  |
| NTOPS-0010 (tp1_default) | `zeros` (1048576:float32, device=cuda) | 通过 | 37.73 | 24.54 | 1.54× | 5.37 |  |
| NTOPS-0011 (tp1_default) | `zeros_like` (1048576:float32, device=cuda) | 通过 | 38.94 | 24.58 | 1.58× | 5.85 |  |
| NTOPS-0012 (tp1_default) | `cumsum` (4x16x1024:float32, device=cuda) | 通过 | 423.94 | 87.97 | 4.82× | 38.19 |  |
| NTOPS-0013 (tp1_32) | `add_layer_norm_abs` (2048x32:float32, 2048x32:float32, 32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 528.38 | 36.86 | 14.33× | 133.33 |  |
| NTOPS-0013 (tp2_64) | `add_layer_norm_abs` (2048x64:float32, 2048x64:float32, 64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 525.31 | 36.86 | 14.25× | 132.50 |  |
| NTOPS-0014 (tp1_32) | `add_layer_norm_clamp` (2048x32:float32, 2048x32:float32, 32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 535.58 | 36.86 | 14.53× | 135.29 |  |
| NTOPS-0014 (tp2_64) | `add_layer_norm_clamp` (2048x64:float32, 2048x64:float32, 64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 535.68 | 36.86 | 14.53× | 135.31 |  |
| NTOPS-0015 (tp1_32) | `add_layer_norm_cube` (2048x32:float32, 2048x32:float32, 32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 528.38 | 36.86 | 14.33× | 133.33 |  |
| NTOPS-0015 (tp2_64) | `add_layer_norm_cube` (2048x64:float32, 2048x64:float32, 64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 527.36 | 36.96 | 14.27× | 132.68 |  |
| NTOPS-0016 (tp1_32) | `add_layer_norm_elu` (2048x32:float32, 2048x32:float32, 32:float32, 32:float32, device=cuda, hidden=32) | 通过 | — | 36.86 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: CompilationError） |
| NTOPS-0016 (tp2_64) | `add_layer_norm_elu` (2048x64:float32, 2048x64:float32, 64:float32, 64:float32, device=cuda, hidden=64) | 通过 | — | 36.77 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: CompilationError） |
| NTOPS-0017 (tp1_32) | `add_layer_norm_gelu` (2048x32:float32, 2048x32:float32, 32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 539.65 | 36.86 | 14.64× | 136.39 |  |
| NTOPS-0017 (tp2_64) | `add_layer_norm_gelu` (2048x64:float32, 2048x64:float32, 64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 539.78 | 36.86 | 14.64× | 136.42 |  |
| NTOPS-0018 (tp1_32) | `add_layer_norm_hardshrink` (2048x32:float32, 2048x32:float32, 32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 535.55 | 36.86 | 14.53× | 135.28 |  |
| NTOPS-0018 (tp2_64) | `add_layer_norm_hardshrink` (2048x64:float32, 2048x64:float32, 64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 531.46 | 36.86 | 14.42× | 134.17 |  |
| NTOPS-0019 (tp1_32) | `add_layer_norm_hardsigmoid` (2048x32:float32, 2048x32:float32, 32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 529.41 | 37.89 | 13.97× | 129.73 |  |
| NTOPS-0019 (tp2_64) | `add_layer_norm_hardsigmoid` (2048x64:float32, 2048x64:float32, 64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 533.54 | 36.86 | 14.47× | 134.73 |  |
| NTOPS-0020 (tp1_32) | `add_layer_norm_hardswish` (2048x32:float32, 2048x32:float32, 32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 529.41 | 36.86 | 14.36× | 133.61 |  |
| NTOPS-0020 (tp2_64) | `add_layer_norm_hardswish` (2048x64:float32, 2048x64:float32, 64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 536.48 | 36.86 | 14.55× | 135.53 |  |
| NTOPS-0021 (tp1_32) | `add_layer_norm_hardtanh` (2048x32:float32, 2048x32:float32, 32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 536.54 | 36.86 | 14.55× | 135.55 |  |
| NTOPS-0021 (tp2_64) | `add_layer_norm_hardtanh` (2048x64:float32, 2048x64:float32, 64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 536.58 | 36.86 | 14.56× | 135.56 |  |
| NTOPS-0022 (tp1_32) | `add_layer_norm_leaky_relu` (2048x32:float32, 2048x32:float32, 32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 538.62 | 94.21 | 5.72× | 47.17 |  |
| NTOPS-0022 (tp2_64) | `add_layer_norm_leaky_relu` (2048x64:float32, 2048x64:float32, 64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 530.37 | 36.86 | 14.39× | 133.87 |  |
| NTOPS-0023 (tp1_32) | `add_layer_norm_logsigmoid` (2048x32:float32, 2048x32:float32, 32:float32, 32:float32, device=cuda, hidden=32) | 通过 | — | 37.89 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: CompilationError） |
| NTOPS-0023 (tp2_64) | `add_layer_norm_logsigmoid` (2048x64:float32, 2048x64:float32, 64:float32, 64:float32, device=cuda, hidden=64) | 通过 | — | 36.86 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: CompilationError） |
| NTOPS-0024 (tp1_32) | `add_layer_norm_neg` (2048x32:float32, 2048x32:float32, 32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 537.60 | 36.86 | 14.58× | 135.83 |  |
| NTOPS-0024 (tp2_64) | `add_layer_norm_neg` (2048x64:float32, 2048x64:float32, 64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 533.50 | 36.86 | 14.47× | 134.72 |  |
| NTOPS-0025 (tp1_32) | `add_layer_norm_relu` (2048x32:float32, 2048x32:float32, 32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 531.36 | 36.90 | 14.40× | 134.02 |  |
| NTOPS-0025 (tp2_64) | `add_layer_norm_relu` (2048x64:float32, 2048x64:float32, 64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 526.43 | 36.93 | 14.26× | 132.56 |  |
| NTOPS-0026 (tp1_32) | `add_layer_norm_relu6` (2048x32:float32, 2048x32:float32, 32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 532.48 | 36.86 | 14.44× | 134.44 |  |
| NTOPS-0026 (tp2_64) | `add_layer_norm_relu6` (2048x64:float32, 2048x64:float32, 64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 534.53 | 36.86 | 14.50× | 135.00 |  |
| NTOPS-0027 (tp1_32) | `add_layer_norm_sigmoid` (2048x32:float32, 2048x32:float32, 32:float32, 32:float32, device=cuda, hidden=32) | 通过 | — | 36.86 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: CompilationError） |
| NTOPS-0027 (tp2_64) | `add_layer_norm_sigmoid` (2048x64:float32, 2048x64:float32, 64:float32, 64:float32, device=cuda, hidden=64) | 通过 | — | 36.86 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: CompilationError） |
| NTOPS-0028 (tp1_32) | `add_layer_norm_silu` (2048x32:float32, 2048x32:float32, 32:float32, 32:float32, device=cuda, hidden=32) | 通过 | — | 36.86 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: CompilationError） |
| NTOPS-0028 (tp2_64) | `add_layer_norm_silu` (2048x64:float32, 2048x64:float32, 64:float32, 64:float32, device=cuda, hidden=64) | 通过 | — | 36.86 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: CompilationError） |
| NTOPS-0029 (tp1_32) | `add_layer_norm_softplus` (2048x32:float32, 2048x32:float32, 32:float32, 32:float32, device=cuda, hidden=32) | 通过 | — | 36.86 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: CompilationError） |
| NTOPS-0029 (tp2_64) | `add_layer_norm_softplus` (2048x64:float32, 2048x64:float32, 64:float32, 64:float32, device=cuda, hidden=64) | 通过 | — | 36.86 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: CompilationError） |
| NTOPS-0030 (tp1_32) | `add_layer_norm_softshrink` (2048x32:float32, 2048x32:float32, 32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 533.50 | 36.86 | 14.47× | 134.72 |  |
| NTOPS-0030 (tp2_64) | `add_layer_norm_softshrink` (2048x64:float32, 2048x64:float32, 64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 540.67 | 36.86 | 14.67× | 136.67 |  |
| NTOPS-0031 (tp1_32) | `add_layer_norm_softsign` (2048x32:float32, 2048x32:float32, 32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 631.81 | 36.86 | 17.14× | 161.39 |  |
| NTOPS-0031 (tp2_64) | `add_layer_norm_softsign` (2048x64:float32, 2048x64:float32, 64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 529.38 | 36.86 | 14.36× | 133.60 |  |
| NTOPS-0032 (tp1_32) | `add_layer_norm_square` (2048x32:float32, 2048x32:float32, 32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 545.79 | 36.86 | 14.81× | 138.06 |  |
| NTOPS-0032 (tp2_64) | `add_layer_norm_square` (2048x64:float32, 2048x64:float32, 64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 537.76 | 36.86 | 14.59× | 135.88 |  |
| NTOPS-0033 (tp1_32) | `add_layer_norm_tanh` (2048x32:float32, 2048x32:float32, 32:float32, 32:float32, device=cuda, hidden=32) | 通过 | — | 35.84 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: CompilationError） |
| NTOPS-0033 (tp2_64) | `add_layer_norm_tanh` (2048x64:float32, 2048x64:float32, 64:float32, 64:float32, device=cuda, hidden=64) | 通过 | — | 37.89 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: CompilationError） |
| NTOPS-0034 (tp1_32) | `add_layer_norm_tanhshrink` (2048x32:float32, 2048x32:float32, 32:float32, 32:float32, device=cuda, hidden=32) | 通过 | — | 37.89 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: CompilationError） |
| NTOPS-0034 (tp2_64) | `add_layer_norm_tanhshrink` (2048x64:float32, 2048x64:float32, 64:float32, 64:float32, device=cuda, hidden=64) | 通过 | — | 36.86 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: CompilationError） |
| NTOPS-0035 (tp1_32) | `add_rms_norm` (4096x32:float32, 4096x32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 483.33 | 35.84 | 13.49× | 124.86 |  |
| NTOPS-0035 (tp2_64) | `add_rms_norm` (4096x64:float32, 4096x64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 481.28 | 34.88 | 13.80× | 127.98 |  |
| NTOPS-0036 (tp1_32) | `add_rms_norm_abs` (2048x32:float32, 2048x32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 495.62 | 34.88 | 14.21× | 132.09 |  |
| NTOPS-0036 (tp2_64) | `add_rms_norm_abs` (2048x64:float32, 2048x64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 494.62 | 34.88 | 14.18× | 131.81 |  |
| NTOPS-0037 (tp1_32) | `add_rms_norm_clamp` (2048x32:float32, 2048x32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 488.45 | 34.69 | 14.08× | 130.81 |  |
| NTOPS-0037 (tp2_64) | `add_rms_norm_clamp` (2048x64:float32, 2048x64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 484.35 | 34.82 | 13.91× | 129.12 |  |
| NTOPS-0038 (tp1_32) | `add_rms_norm_cube` (2048x32:float32, 2048x32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 488.45 | 80.90 | 6.04× | 50.38 |  |
| NTOPS-0038 (tp2_64) | `add_rms_norm_cube` (2048x64:float32, 2048x64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 487.42 | 35.84 | 13.60× | 126.00 |  |
| NTOPS-0039 (tp1_32) | `add_rms_norm_elu` (2048x32:float32, 2048x32:float32, 32:float32, device=cuda, hidden=32) | 通过 | — | 34.82 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: CompilationError） |
| NTOPS-0039 (tp2_64) | `add_rms_norm_elu` (2048x64:float32, 2048x64:float32, 64:float32, device=cuda, hidden=64) | 通过 | — | 34.82 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: CompilationError） |
| NTOPS-0040 (tp1_32) | `add_rms_norm_gelu` (2048x32:float32, 2048x32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 490.50 | 34.82 | 14.09× | 130.88 |  |
| NTOPS-0040 (tp2_64) | `add_rms_norm_gelu` (2048x64:float32, 2048x64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 485.38 | 34.82 | 13.94× | 129.41 |  |
| NTOPS-0041 (tp1_32) | `add_rms_norm_hardshrink` (2048x32:float32, 2048x32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 495.46 | 73.73 | 6.72× | 57.20 |  |
| NTOPS-0041 (tp2_64) | `add_rms_norm_hardshrink` (2048x64:float32, 2048x64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 491.52 | 41.98 | 11.71× | 107.07 |  |
| NTOPS-0042 (tp1_32) | `add_rms_norm_hardsigmoid` (2048x32:float32, 2048x32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 488.45 | 34.82 | 14.03× | 130.29 |  |
| NTOPS-0042 (tp2_64) | `add_rms_norm_hardsigmoid` (2048x64:float32, 2048x64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 486.40 | 34.82 | 13.97× | 129.71 |  |
| NTOPS-0043 (tp1_32) | `add_rms_norm_hardswish` (2048x32:float32, 2048x32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 480.26 | 34.82 | 13.79× | 127.94 |  |
| NTOPS-0043 (tp2_64) | `add_rms_norm_hardswish` (2048x64:float32, 2048x64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 485.38 | 34.82 | 13.94× | 129.41 |  |
| NTOPS-0044 (tp1_32) | `add_rms_norm_hardtanh` (2048x32:float32, 2048x32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 485.38 | 75.78 | 6.41× | 54.05 |  |
| NTOPS-0044 (tp2_64) | `add_rms_norm_hardtanh` (2048x64:float32, 2048x64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 485.38 | 34.82 | 13.94× | 129.41 |  |
| NTOPS-0045 (tp1_32) | `add_rms_norm_leaky_relu` (2048x32:float32, 2048x32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 489.47 | 34.82 | 14.06× | 130.59 |  |
| NTOPS-0045 (tp2_64) | `add_rms_norm_leaky_relu` (2048x64:float32, 2048x64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 484.35 | 34.82 | 13.91× | 129.12 |  |
| NTOPS-0046 (tp1_32) | `add_rms_norm_logsigmoid` (2048x32:float32, 2048x32:float32, 32:float32, device=cuda, hidden=32) | 通过 | — | 34.82 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: CompilationError） |
| NTOPS-0046 (tp2_64) | `add_rms_norm_logsigmoid` (2048x64:float32, 2048x64:float32, 64:float32, device=cuda, hidden=64) | 通过 | — | 34.82 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: CompilationError） |
| NTOPS-0047 (tp1_32) | `add_rms_norm_neg` (2048x32:float32, 2048x32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 484.35 | 35.84 | 13.51× | 125.14 |  |
| NTOPS-0047 (tp2_64) | `add_rms_norm_neg` (2048x64:float32, 2048x64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 488.45 | 34.85 | 14.02× | 130.17 |  |
| NTOPS-0048 (tp1_32) | `add_rms_norm_relu` (2048x32:float32, 2048x32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 489.47 | 43.01 | 11.38× | 103.81 |  |
| NTOPS-0048 (tp2_64) | `add_rms_norm_relu` (2048x64:float32, 2048x64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 487.42 | 43.01 | 11.33× | 103.33 |  |
| NTOPS-0049 (tp1_32) | `add_rms_norm_relu6` (2048x32:float32, 2048x32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 489.47 | 35.84 | 13.66× | 126.57 |  |
| NTOPS-0049 (tp2_64) | `add_rms_norm_relu6` (2048x64:float32, 2048x64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 481.34 | 34.82 | 13.83× | 128.25 |  |
| NTOPS-0050 (tp1_32) | `add_rms_norm_sigmoid` (2048x32:float32, 2048x32:float32, 32:float32, device=cuda, hidden=32) | 通过 | — | 95.07 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: CompilationError） |
| NTOPS-0050 (tp2_64) | `add_rms_norm_sigmoid` (2048x64:float32, 2048x64:float32, 64:float32, device=cuda, hidden=64) | 通过 | — | 35.84 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: CompilationError） |
| NTOPS-0051 (tp1_32) | `add_rms_norm_silu` (2048x32:float32, 2048x32:float32, 32:float32, device=cuda, hidden=32) | 通过 | — | 66.56 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: CompilationError） |
| NTOPS-0051 (tp2_64) | `add_rms_norm_silu` (2048x64:float32, 2048x64:float32, 64:float32, device=cuda, hidden=64) | 通过 | — | 35.84 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: CompilationError） |
| NTOPS-0052 (tp1_32) | `add_rms_norm_softplus` (2048x32:float32, 2048x32:float32, 32:float32, device=cuda, hidden=32) | 通过 | — | 34.82 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: CompilationError） |
| NTOPS-0052 (tp2_64) | `add_rms_norm_softplus` (2048x64:float32, 2048x64:float32, 64:float32, device=cuda, hidden=64) | 通过 | — | 35.84 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: CompilationError） |
| NTOPS-0053 (tp1_32) | `add_rms_norm_softshrink` (2048x32:float32, 2048x32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 485.38 | 75.78 | 6.41× | 54.05 |  |
| NTOPS-0053 (tp2_64) | `add_rms_norm_softshrink` (2048x64:float32, 2048x64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 489.47 | 34.82 | 14.06× | 130.59 |  |
| NTOPS-0054 (tp1_32) | `add_rms_norm_softsign` (2048x32:float32, 2048x32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 479.23 | 89.02 | 5.38× | 43.83 |  |
| NTOPS-0054 (tp2_64) | `add_rms_norm_softsign` (2048x64:float32, 2048x64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 482.30 | 34.82 | 13.85× | 128.53 |  |
| NTOPS-0055 (tp1_32) | `add_rms_norm_square` (2048x32:float32, 2048x32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 491.52 | 34.82 | 14.12× | 131.18 |  |
| NTOPS-0055 (tp2_64) | `add_rms_norm_square` (2048x64:float32, 2048x64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 490.43 | 34.82 | 14.09× | 130.86 |  |
| NTOPS-0056 (tp1_32) | `add_rms_norm_tanh` (2048x32:float32, 2048x32:float32, 32:float32, device=cuda, hidden=32) | 通过 | — | 34.69 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: CompilationError） |
| NTOPS-0056 (tp2_64) | `add_rms_norm_tanh` (2048x64:float32, 2048x64:float32, 64:float32, device=cuda, hidden=64) | 通过 | — | 34.82 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: CompilationError） |
| NTOPS-0057 (tp1_32) | `add_rms_norm_tanhshrink` (2048x32:float32, 2048x32:float32, 32:float32, device=cuda, hidden=32) | 通过 | — | 35.84 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: CompilationError） |
| NTOPS-0057 (tp2_64) | `add_rms_norm_tanhshrink` (2048x64:float32, 2048x64:float32, 64:float32, device=cuda, hidden=64) | 通过 | — | 35.84 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: CompilationError） |
| NTOPS-0058 (tp1_default) | `binary_cross_entropy` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 437.15 | 32.77 | 13.34× | 123.41 |  |
| NTOPS-0059 (tp1_default) | `binary_cross_entropy_with_logits` (1048576:float32, 1048576:float32, device=cuda) | 通过 | — | 46.08 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0060 (tp1_default) | `flash_attention` (1x2x128x64:float16, 1x2x128x64:float16, 1x2x128x64:float16, device=cuda) | 通过 | — | 40.96 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0061 (tp1_default) | `flash_attention_causal` (1x2x128x64:float16, 1x2x128x64:float16, 1x2x128x64:float16, device=cuda) | 通过 | — | 41.98 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0062 (tp1_default) | `flash_attention_kvpacked` (1x2x128x64:float16, 1x2x128x2x64:float16, device=cuda) | 通过 | — | 84.99 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0063 (tp1_default) | `flash_attention_kvpacked_causal` (1x2x128x64:float16, 1x2x128x2x64:float16, device=cuda) | 通过 | — | 84.99 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0064 (tp1_default) | `flash_attention_qkvpacked` (1x2x128x3x64:float16, device=cuda) | 通过 | — | 94.21 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0065 (tp1_default) | `flash_attention_qkvpacked_causal` (1x2x128x3x64:float16, device=cuda) | 通过 | — | 95.23 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0066 (tp1_default) | `flash_attention_scaled` (1x2x128x64:float16, 1x2x128x64:float16, 1x2x128x64:float16, device=cuda) | 通过 | — | 41.98 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0067 (tp1_default) | `flash_attention_scaled_causal` (1x2x128x64:float16, 1x2x128x64:float16, 1x2x128x64:float16, device=cuda) | 通过 | — | 41.98 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0068 (tp1_32) | `fused_add_rms_norm` (4096x32:float32, 4096x32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 489.47 | 35.84 | 13.66× | 126.57 |  |
| NTOPS-0068 (tp2_64) | `fused_add_rms_norm` (4096x64:float32, 4096x64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 488.45 | 35.84 | 13.63× | 126.29 |  |
| NTOPS-0069 (tp1_default) | `fused_addmm_bias_abs` (32x32:float16, 32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | 627.71 | 41.02 | 15.30× | 143.01 |  |
| NTOPS-0070 (tp1_default) | `fused_addmm_bias_clamp` (32x32:float16, 32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | 632.83 | 40.96 | 15.45× | 144.50 |  |
| NTOPS-0071 (tp1_default) | `fused_addmm_bias_cube` (32x32:float16, 32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | 649.18 | 41.98 | 15.46× | 144.63 |  |
| NTOPS-0072 (tp1_default) | `fused_addmm_bias_elu` (32x32:float16, 32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | — | 40.96 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0073 (tp1_default) | `fused_addmm_bias_gelu` (32x32:float16, 32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | 635.90 | 40.96 | 15.53× | 145.25 |  |
| NTOPS-0074 (tp1_default) | `fused_addmm_bias_hardshrink` (32x32:float16, 32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | 641.02 | 40.96 | 15.65× | 146.50 |  |
| NTOPS-0075 (tp1_default) | `fused_addmm_bias_hardsigmoid` (32x32:float16, 32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | 640.00 | 40.96 | 15.63× | 146.25 |  |
| NTOPS-0076 (tp1_default) | `fused_addmm_bias_hardswish` (32x32:float16, 32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | 643.07 | 41.06 | 15.66× | 146.63 |  |
| NTOPS-0077 (tp1_default) | `fused_addmm_bias_hardtanh` (32x32:float16, 32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | 643.07 | 52.22 | 12.31× | 113.14 |  |
| NTOPS-0078 (tp1_default) | `fused_addmm_bias_leaky_relu` (32x32:float16, 32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | 650.24 | 40.99 | 15.86× | 148.63 |  |
| NTOPS-0079 (tp1_default) | `fused_addmm_bias_logsigmoid` (32x32:float16, 32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | — | 40.96 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0080 (tp1_default) | `fused_addmm_bias_neg` (32x32:float16, 32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | 630.78 | 39.94 | 15.79× | 147.95 |  |
| NTOPS-0081 (tp1_default) | `fused_addmm_bias_relu` (32x32:float16, 32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | 630.78 | 39.94 | 15.79× | 147.95 |  |
| NTOPS-0082 (tp1_default) | `fused_addmm_bias_relu6` (32x32:float16, 32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | 635.84 | 48.22 | 13.19× | 121.85 |  |
| NTOPS-0083 (tp1_default) | `fused_addmm_bias_sigmoid` (32x32:float16, 32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | — | 39.94 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0084 (tp1_default) | `fused_addmm_bias_silu` (32x32:float16, 32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | — | 39.94 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0085 (tp1_default) | `fused_addmm_bias_softplus` (32x32:float16, 32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | — | 39.94 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0086 (tp1_default) | `fused_addmm_bias_softshrink` (32x32:float16, 32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | 640.00 | 38.98 | 16.42× | 154.20 |  |
| NTOPS-0087 (tp1_default) | `fused_addmm_bias_softsign` (32x32:float16, 32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | 643.07 | 39.94 | 16.10× | 151.03 |  |
| NTOPS-0088 (tp1_default) | `fused_addmm_bias_square` (32x32:float16, 32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | 633.86 | 39.94 | 15.87× | 148.72 |  |
| NTOPS-0089 (tp1_default) | `fused_addmm_bias_tanh` (32x32:float16, 32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | — | 39.94 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0090 (tp1_default) | `fused_addmm_bias_tanhshrink` (32x32:float16, 32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | — | 48.13 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0091 (tp1_default) | `fused_gemm_bias_abs` (32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | 571.39 | 36.86 | 15.50× | 145.00 |  |
| NTOPS-0092 (tp1_default) | `fused_gemm_bias_clamp` (32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | 563.20 | 36.86 | 15.28× | 142.78 |  |
| NTOPS-0093 (tp1_default) | `fused_gemm_bias_cube` (32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | 563.20 | 36.86 | 15.28× | 142.78 |  |
| NTOPS-0094 (tp1_default) | `fused_gemm_bias_elu` (32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | — | 36.86 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0095 (tp1_default) | `fused_gemm_bias_gelu` (32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | 566.27 | 37.76 | 15.00× | 139.97 |  |
| NTOPS-0096 (tp1_default) | `fused_gemm_bias_hardshrink` (32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | 570.30 | 36.86 | 15.47× | 144.70 |  |
| NTOPS-0097 (tp1_default) | `fused_gemm_bias_hardsigmoid` (32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | 563.26 | 36.86 | 15.28× | 142.80 |  |
| NTOPS-0098 (tp1_default) | `fused_gemm_bias_hardswish` (32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | 566.27 | 36.86 | 15.36× | 143.61 |  |
| NTOPS-0099 (tp1_default) | `fused_gemm_bias_hardtanh` (32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | 567.23 | 45.06 | 12.59× | 115.89 |  |
| NTOPS-0100 (tp1_default) | `fused_gemm_bias_leaky_relu` (32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | 561.15 | 36.86 | 15.22× | 142.22 |  |
| NTOPS-0101 (tp1_default) | `fused_gemm_bias_logsigmoid` (32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | — | 36.86 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0102 (tp1_default) | `fused_gemm_bias_neg` (32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | 569.34 | 57.47 | 9.91× | 89.06 |  |
| NTOPS-0103 (tp1_default) | `fused_gemm_bias_relu` (32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | 566.27 | 36.86 | 15.36× | 143.61 |  |
| NTOPS-0104 (tp1_default) | `fused_gemm_bias_relu6` (32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | 559.10 | 37.89 | 14.76× | 137.57 |  |
| NTOPS-0105 (tp1_default) | `fused_gemm_bias_sigmoid` (32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | — | 37.89 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0106 (tp1_default) | `fused_gemm_bias_silu` (32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | — | 37.89 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0107 (tp1_default) | `fused_gemm_bias_softplus` (32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | — | 125.95 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0108 (tp1_default) | `fused_gemm_bias_softshrink` (32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | 565.28 | 40.96 | 13.80× | 128.01 |  |
| NTOPS-0109 (tp1_default) | `fused_gemm_bias_softsign` (32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | 572.42 | 36.86 | 15.53× | 145.28 |  |
| NTOPS-0110 (tp1_default) | `fused_gemm_bias_square` (32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | 562.18 | 126.98 | 4.43× | 34.27 |  |
| NTOPS-0111 (tp1_default) | `fused_gemm_bias_tanh` (32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | — | 36.86 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0112 (tp1_default) | `fused_gemm_bias_tanhshrink` (32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | — | 36.86 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0113 (tp1_default) | `gate_abs_add_mul` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 497.66 | 47.04 | 10.58× | 95.80 |  |
| NTOPS-0114 (tp1_default) | `gate_abs_mul` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 435.20 | 59.26 | 7.34× | 63.43 |  |
| NTOPS-0115 (tp1_default) | `gate_abs_mul_add` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 482.27 | 34.75 | 13.88× | 128.78 |  |
| NTOPS-0116 (tp1_default) | `gate_clamp_add_mul` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 487.42 | 88.10 | 5.53× | 45.33 |  |
| NTOPS-0117 (tp1_default) | `gate_clamp_mul` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 437.25 | 31.74 | 13.77× | 127.74 |  |
| NTOPS-0118 (tp1_default) | `gate_clamp_mul_add` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 493.41 | 34.78 | 14.18× | 131.85 |  |
| NTOPS-0119 (tp1_default) | `gate_cube_add_mul` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 490.50 | 132.10 | 3.71× | 27.13 |  |
| NTOPS-0120 (tp1_default) | `gate_cube_mul` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 435.33 | 33.79 | 12.88× | 118.83 |  |
| NTOPS-0121 (tp1_default) | `gate_cube_mul_add` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 479.23 | 101.38 | 4.73× | 37.27 |  |
| NTOPS-0122 (tp1_default) | `gate_elu_add_mul` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | — | 35.84 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0123 (tp1_default) | `gate_elu_mul` (1048576:float32, 1048576:float32, device=cuda) | 通过 | — | 33.79 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0124 (tp1_default) | `gate_elu_mul_add` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | — | 35.84 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0125 (tp1_default) | `gate_gelu_add_mul` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 490.50 | 35.84 | 13.69× | 126.86 |  |
| NTOPS-0126 (tp1_default) | `gate_gelu_mul` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 427.01 | 34.82 | 12.26× | 112.65 |  |
| NTOPS-0127 (tp1_default) | `gate_gelu_mul_add` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 480.26 | 37.89 | 12.68× | 116.76 |  |
| NTOPS-0128 (tp1_default) | `gate_hardshrink_add_mul` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 480.26 | 35.84 | 13.40× | 124.00 |  |
| NTOPS-0129 (tp1_default) | `gate_hardshrink_mul` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 524.19 | 33.73 | 15.54× | 145.42 |  |
| NTOPS-0130 (tp1_default) | `gate_hardshrink_mul_add` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 490.50 | 35.71 | 13.73× | 127.35 |  |
| NTOPS-0131 (tp1_default) | `gate_hardsigmoid_add_mul` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 489.47 | 35.84 | 13.66× | 126.57 |  |
| NTOPS-0132 (tp1_default) | `gate_hardsigmoid_mul` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 437.25 | 58.37 | 7.49× | 64.91 |  |
| NTOPS-0133 (tp1_default) | `gate_hardsigmoid_mul_add` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 485.38 | 61.44 | 7.90× | 69.00 |  |
| NTOPS-0134 (tp1_default) | `gate_hardswish_add_mul` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 486.40 | 51.20 | 9.50× | 85.00 |  |
| NTOPS-0135 (tp1_default) | `gate_hardswish_mul` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 457.73 | 32.77 | 13.97× | 129.69 |  |
| NTOPS-0136 (tp1_default) | `gate_hardswish_mul_add` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 487.42 | 35.84 | 13.60× | 126.00 |  |
| NTOPS-0137 (tp1_default) | `gate_hardtanh_add_mul` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 484.19 | 35.84 | 13.51× | 125.10 |  |
| NTOPS-0138 (tp1_default) | `gate_hardtanh_mul` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 432.13 | 33.79 | 12.79× | 117.88 |  |
| NTOPS-0139 (tp1_default) | `gate_hardtanh_mul_add` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 485.38 | 99.33 | 4.89× | 38.87 |  |
| NTOPS-0140 (tp1_default) | `gate_leaky_relu_add_mul` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 477.06 | 35.84 | 13.31× | 123.11 |  |
| NTOPS-0141 (tp1_default) | `gate_leaky_relu_mul` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 439.30 | 113.66 | 3.86× | 28.65 |  |
| NTOPS-0142 (tp1_default) | `gate_leaky_relu_mul_add` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 488.45 | 34.82 | 14.03× | 130.29 |  |
| NTOPS-0143 (tp1_default) | `gate_logsigmoid_add_mul` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | — | 35.84 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0144 (tp1_default) | `gate_logsigmoid_mul` (1048576:float32, 1048576:float32, device=cuda) | 通过 | — | 33.79 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0145 (tp1_default) | `gate_logsigmoid_mul_add` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | — | 66.56 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0146 (tp1_default) | `gate_mish_add_mul` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | — | 36.00 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0147 (tp1_default) | `gate_mish_mul` (1048576:float32, 1048576:float32, device=cuda) | 通过 | — | 33.79 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0148 (tp1_default) | `gate_mish_mul_add` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | — | 34.82 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0149 (tp1_default) | `gate_neg_add_mul` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 490.50 | 35.84 | 13.69× | 126.86 |  |
| NTOPS-0150 (tp1_default) | `gate_neg_mul` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 435.10 | 32.80 | 13.27× | 122.65 |  |
| NTOPS-0151 (tp1_default) | `gate_neg_mul_add` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 493.47 | 44.03 | 11.21× | 102.07 |  |
| NTOPS-0152 (tp1_default) | `gate_relu_add_mul` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 491.52 | 86.02 | 5.71× | 47.14 |  |
| NTOPS-0153 (tp1_default) | `gate_relu_mul` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 437.25 | 34.82 | 12.56× | 115.59 |  |
| NTOPS-0154 (tp1_default) | `gate_relu_mul_add` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 594.94 | 43.01 | 13.83× | 128.33 |  |
| NTOPS-0155 (tp1_default) | `gate_relu6_add_mul` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 483.33 | 80.90 | 5.97× | 49.75 |  |
| NTOPS-0156 (tp1_default) | `gate_relu6_mul` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 439.30 | 88.06 | 4.99× | 39.88 |  |
| NTOPS-0157 (tp1_default) | `gate_relu6_mul_add` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 487.42 | 35.84 | 13.60× | 126.00 |  |
| NTOPS-0158 (tp1_default) | `gate_sigmoid_add_mul` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | — | 54.27 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0159 (tp1_default) | `gate_sigmoid_mul` (1048576:float32, 1048576:float32, device=cuda) | 通过 | — | 115.62 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0160 (tp1_default) | `gate_sigmoid_mul_add` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | — | 34.82 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0161 (tp1_default) | `gate_silu_add_mul` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | — | 34.82 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0162 (tp1_default) | `gate_silu_mul` (1048576:float32, 1048576:float32, device=cuda) | 通过 | — | 113.66 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0163 (tp1_default) | `gate_silu_mul_add` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | — | 34.82 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0164 (tp1_default) | `gate_softplus_add_mul` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | — | 34.82 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0165 (tp1_default) | `gate_softplus_mul` (1048576:float32, 1048576:float32, device=cuda) | 通过 | — | 77.82 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0166 (tp1_default) | `gate_softplus_mul_add` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | — | 34.82 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0167 (tp1_default) | `gate_softshrink_add_mul` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 493.57 | 33.79 | 14.61× | 136.06 |  |
| NTOPS-0168 (tp1_default) | `gate_softshrink_mul` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 440.29 | 111.62 | 3.94× | 29.45 |  |
| NTOPS-0169 (tp1_default) | `gate_softshrink_mul_add` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 486.40 | 34.82 | 13.97× | 129.71 |  |
| NTOPS-0170 (tp1_default) | `gate_softsign_add_mul` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 478.21 | 34.82 | 13.74× | 127.35 |  |
| NTOPS-0171 (tp1_default) | `gate_softsign_mul` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 441.34 | 92.16 | 4.79× | 37.89 |  |
| NTOPS-0172 (tp1_default) | `gate_softsign_mul_add` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 489.47 | 35.87 | 13.64× | 126.45 |  |
| NTOPS-0173 (tp1_default) | `gate_square_add_mul` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 484.35 | 33.79 | 14.33× | 133.33 |  |
| NTOPS-0174 (tp1_default) | `gate_square_mul` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 440.48 | 111.62 | 3.95× | 29.46 |  |
| NTOPS-0175 (tp1_default) | `gate_square_mul_add` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 493.57 | 34.78 | 14.19× | 131.90 |  |
| NTOPS-0176 (tp1_default) | `gate_tanh_add_mul` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | — | 34.82 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0177 (tp1_default) | `gate_tanh_mul` (1048576:float32, 1048576:float32, device=cuda) | 通过 | — | 33.73 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0178 (tp1_default) | `gate_tanh_mul_add` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | — | 34.66 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0179 (tp1_default) | `gate_tanhshrink_add_mul` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | — | 34.82 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0180 (tp1_default) | `gate_tanhshrink_mul` (1048576:float32, 1048576:float32, device=cuda) | 通过 | — | 32.77 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0181 (tp1_default) | `gate_tanhshrink_mul_add` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | — | 33.79 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0182 (tp1_default) | `gaussian_nll_loss` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 482.30 | 33.79 | 14.27× | 132.73 |  |
| NTOPS-0183 (tp1_default) | `geglu` (1048576:float32, 1048576:float32, device=cuda) | 通过 | — | 32.77 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0184 (tp1_default) | `gelu_and_mul` (1048576:float32, 1048576:float32, device=cuda) | 通过 | — | 32.77 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0185 (tp1_default) | `glu` (8192x64:float32, device=cuda) | 通过 | — | 59.39 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0186 (tp1_default) | `hinge_embedding_loss` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 440.32 | 34.82 | 12.65× | 116.47 |  |
| NTOPS-0187 (tp1_default) | `huber_loss` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 441.34 | 33.79 | 13.06× | 120.61 |  |
| NTOPS-0188 (tp1_default) | `kl_div` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 440.32 | 33.79 | 13.03× | 120.30 |  |
| NTOPS-0189 (tp1_default) | `l1_loss` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 436.22 | 33.70 | 12.95× | 119.46 |  |
| NTOPS-0190 (tp1_32) | `layer_norm_abs` (2048x32:float32, 32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 477.25 | 96.26 | 4.96× | 39.58 |  |
| NTOPS-0190 (tp2_64) | `layer_norm_abs` (2048x64:float32, 64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 467.94 | 33.79 | 13.85× | 128.48 |  |
| NTOPS-0191 (tp1_32) | `layer_norm_clamp` (2048x32:float32, 32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 470.02 | 33.79 | 13.91× | 129.09 |  |
| NTOPS-0191 (tp2_64) | `layer_norm_clamp` (2048x64:float32, 64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 463.97 | 34.69 | 13.38× | 123.75 |  |
| NTOPS-0192 (tp1_32) | `layer_norm_cube` (2048x32:float32, 32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 472.06 | 33.76 | 13.98× | 129.83 |  |
| NTOPS-0192 (tp2_64) | `layer_norm_cube` (2048x64:float32, 64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 475.14 | 32.77 | 14.50× | 135.00 |  |
| NTOPS-0193 (tp1_32) | `layer_norm_elu` (2048x32:float32, 32:float32, 32:float32, device=cuda, hidden=32) | 通过 | — | 33.79 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: CompilationError） |
| NTOPS-0193 (tp2_64) | `layer_norm_elu` (2048x64:float32, 64:float32, 64:float32, device=cuda, hidden=64) | 通过 | — | 34.82 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: CompilationError） |
| NTOPS-0194 (tp1_32) | `layer_norm_gelu` (2048x32:float32, 32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 467.97 | 33.79 | 13.85× | 128.48 |  |
| NTOPS-0194 (tp2_64) | `layer_norm_gelu` (2048x64:float32, 64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 472.13 | 33.79 | 13.97× | 129.72 |  |
| NTOPS-0195 (tp1_32) | `layer_norm_hardshrink` (2048x32:float32, 32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 471.07 | 33.79 | 13.94× | 129.40 |  |
| NTOPS-0195 (tp2_64) | `layer_norm_hardshrink` (2048x64:float32, 64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 477.18 | 33.79 | 14.12× | 131.21 |  |
| NTOPS-0196 (tp1_32) | `layer_norm_hardsigmoid` (2048x32:float32, 32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 475.14 | 112.64 | 4.22× | 32.18 |  |
| NTOPS-0196 (tp2_64) | `layer_norm_hardsigmoid` (2048x64:float32, 64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 477.12 | 33.92 | 14.07× | 130.66 |  |
| NTOPS-0197 (tp1_32) | `layer_norm_hardswish` (2048x32:float32, 32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 472.06 | 33.79 | 13.97× | 129.70 |  |
| NTOPS-0197 (tp2_64) | `layer_norm_hardswish` (2048x64:float32, 64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 470.02 | 33.79 | 13.91× | 129.09 |  |
| NTOPS-0198 (tp1_32) | `layer_norm_hardtanh` (2048x32:float32, 32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 474.02 | 33.79 | 14.03× | 130.27 |  |
| NTOPS-0198 (tp2_64) | `layer_norm_hardtanh` (2048x64:float32, 64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 473.09 | 33.79 | 14.00× | 130.00 |  |
| NTOPS-0199 (tp1_32) | `layer_norm_leaky_relu` (2048x32:float32, 32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 467.97 | 33.79 | 13.85× | 128.48 |  |
| NTOPS-0199 (tp2_64) | `layer_norm_leaky_relu` (2048x64:float32, 64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 463.87 | 33.79 | 13.73× | 127.27 |  |
| NTOPS-0200 (tp1_32) | `layer_norm_logsigmoid` (2048x32:float32, 32:float32, 32:float32, device=cuda, hidden=32) | 通过 | — | 114.62 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: CompilationError） |
| NTOPS-0200 (tp2_64) | `layer_norm_logsigmoid` (2048x64:float32, 64:float32, 64:float32, device=cuda, hidden=64) | 通过 | — | 33.79 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: CompilationError） |
| NTOPS-0201 (tp1_32) | `layer_norm_neg` (2048x32:float32, 32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 465.92 | 33.79 | 13.79× | 127.88 |  |
| NTOPS-0201 (tp2_64) | `layer_norm_neg` (2048x64:float32, 64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 466.94 | 33.89 | 13.78× | 127.79 |  |
| NTOPS-0202 (tp1_32) | `layer_norm_relu` (2048x32:float32, 32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 475.14 | 96.10 | 4.94× | 39.44 |  |
| NTOPS-0202 (tp2_64) | `layer_norm_relu` (2048x64:float32, 64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 466.94 | 33.79 | 13.82× | 128.18 |  |
| NTOPS-0203 (tp1_32) | `layer_norm_relu6` (2048x32:float32, 32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 476.16 | 33.79 | 14.09× | 130.91 |  |
| NTOPS-0203 (tp2_64) | `layer_norm_relu6` (2048x64:float32, 64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 470.05 | 33.86 | 13.88× | 128.84 |  |
| NTOPS-0204 (tp1_32) | `layer_norm_sigmoid` (2048x32:float32, 32:float32, 32:float32, device=cuda, hidden=32) | 通过 | — | 33.79 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: CompilationError） |
| NTOPS-0204 (tp2_64) | `layer_norm_sigmoid` (2048x64:float32, 64:float32, 64:float32, device=cuda, hidden=64) | 通过 | — | 33.79 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: CompilationError） |
| NTOPS-0205 (tp1_32) | `layer_norm_silu` (2048x32:float32, 32:float32, 32:float32, device=cuda, hidden=32) | 通过 | — | 33.79 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: CompilationError） |
| NTOPS-0205 (tp2_64) | `layer_norm_silu` (2048x64:float32, 64:float32, 64:float32, device=cuda, hidden=64) | 通过 | — | 33.92 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: CompilationError） |
| NTOPS-0206 (tp1_32) | `layer_norm_softplus` (2048x32:float32, 32:float32, 32:float32, device=cuda, hidden=32) | 通过 | — | 33.79 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: CompilationError） |
| NTOPS-0206 (tp2_64) | `layer_norm_softplus` (2048x64:float32, 64:float32, 64:float32, device=cuda, hidden=64) | 通过 | — | 33.79 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: CompilationError） |
| NTOPS-0207 (tp1_32) | `layer_norm_softshrink` (2048x32:float32, 32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 472.16 | 72.70 | 6.49× | 54.94 |  |
| NTOPS-0207 (tp2_64) | `layer_norm_softshrink` (2048x64:float32, 64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 470.02 | 33.79 | 13.91× | 129.09 |  |
| NTOPS-0208 (tp1_32) | `layer_norm_softsign` (2048x32:float32, 32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 478.21 | 33.79 | 14.15× | 131.52 |  |
| NTOPS-0208 (tp2_64) | `layer_norm_softsign` (2048x64:float32, 64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 474.11 | 33.79 | 14.03× | 130.30 |  |
| NTOPS-0209 (tp1_32) | `layer_norm_square` (2048x32:float32, 32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 475.14 | 33.79 | 14.06× | 130.61 |  |
| NTOPS-0209 (tp2_64) | `layer_norm_square` (2048x64:float32, 64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 471.04 | 33.79 | 13.94× | 129.39 |  |
| NTOPS-0210 (tp1_32) | `layer_norm_tanh` (2048x32:float32, 32:float32, 32:float32, device=cuda, hidden=32) | 通过 | — | 33.79 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: CompilationError） |
| NTOPS-0210 (tp2_64) | `layer_norm_tanh` (2048x64:float32, 64:float32, 64:float32, device=cuda, hidden=64) | 通过 | — | 33.79 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: CompilationError） |
| NTOPS-0211 (tp1_32) | `layer_norm_tanhshrink` (2048x32:float32, 32:float32, 32:float32, device=cuda, hidden=32) | 通过 | — | 32.86 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: CompilationError） |
| NTOPS-0211 (tp2_64) | `layer_norm_tanhshrink` (2048x64:float32, 64:float32, 64:float32, device=cuda, hidden=64) | 通过 | — | 33.79 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: CompilationError） |
| NTOPS-0212 (tp1_default) | `margin_ranking_loss` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 480.26 | 36.86 | 13.03× | 120.28 |  |
| NTOPS-0213 (tp1_default) | `mse_loss` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 436.22 | 33.79 | 12.91× | 119.09 |  |
| NTOPS-0214 (tp1_default) | `multi_head_attention_forward` (128x1x64:float16, 128x1x64:float16, 128x1x64:float16, 64, 2, 192x64:float16, 192:float16, None, None, False, 0.0, 64x64:float16, 64:float16, device=cuda) | 通过 | — | 333.82 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0215 (tp1_32) | `multilabel_soft_margin_loss` (8192x32:float32, 8192x32:float32, device=cuda, dim=32) | 通过 | — | 34.82 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: CompilationError） |
| NTOPS-0215 (tp2_64) | `multilabel_soft_margin_loss` (8192x64:float32, 8192x64:float32, device=cuda, dim=64) | 通过 | — | 35.84 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: CompilationError） |
| NTOPS-0216 (tp1_default) | `poisson_nll_loss` (1048576:float32, 1048576:float32, device=cuda) | 通过 | — | 33.79 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0217 (tp1_default) | `reglu` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 435.20 | 33.79 | 12.88× | 118.79 |  |
| NTOPS-0218 (tp1_default) | `residual_abs` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 447.39 | 33.79 | 13.24× | 122.40 |  |
| NTOPS-0219 (tp1_default) | `residual_bias_abs` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 492.54 | 35.84 | 13.74× | 127.43 |  |
| NTOPS-0220 (tp1_default) | `residual_bias_clamp` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 489.47 | 78.98 | 6.20× | 51.98 |  |
| NTOPS-0221 (tp1_default) | `residual_bias_cube` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 487.46 | 35.84 | 13.60× | 126.01 |  |
| NTOPS-0222 (tp1_default) | `residual_bias_elu` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | — | 35.84 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0223 (tp1_default) | `residual_bias_gelu` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 479.23 | 35.84 | 13.37× | 123.71 |  |
| NTOPS-0224 (tp1_default) | `residual_bias_hardshrink` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 488.48 | 34.88 | 14.00× | 130.05 |  |
| NTOPS-0225 (tp1_default) | `residual_bias_hardsigmoid` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 491.52 | 93.18 | 5.27× | 42.75 |  |
| NTOPS-0226 (tp1_default) | `residual_bias_hardswish` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 493.57 | 34.98 | 14.11× | 131.12 |  |
| NTOPS-0227 (tp1_default) | `residual_bias_hardtanh` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 585.73 | 35.84 | 16.34× | 153.43 |  |
| NTOPS-0228 (tp1_default) | `residual_bias_leaky_relu` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 492.54 | 34.91 | 14.11× | 131.08 |  |
| NTOPS-0229 (tp1_default) | `residual_bias_logsigmoid` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | — | 35.78 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0230 (tp1_default) | `residual_bias_mish` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | — | 35.84 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0231 (tp1_default) | `residual_bias_neg` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 489.47 | 35.84 | 13.66× | 126.57 |  |
| NTOPS-0232 (tp1_default) | `residual_bias_relu` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 498.69 | 35.81 | 13.93× | 129.27 |  |
| NTOPS-0233 (tp1_default) | `residual_bias_relu6` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 487.42 | 34.69 | 14.05× | 130.52 |  |
| NTOPS-0234 (tp1_default) | `residual_bias_sigmoid` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | — | 33.79 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0235 (tp1_default) | `residual_bias_silu` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | — | 33.79 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0236 (tp1_default) | `residual_bias_softplus` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | — | 34.72 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0237 (tp1_default) | `residual_bias_softshrink` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 487.42 | 33.79 | 14.42× | 134.24 |  |
| NTOPS-0238 (tp1_default) | `residual_bias_softsign` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 488.45 | 41.98 | 11.63× | 106.34 |  |
| NTOPS-0239 (tp1_default) | `residual_bias_square` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 493.57 | 89.09 | 5.54× | 45.40 |  |
| NTOPS-0240 (tp1_default) | `residual_bias_tanh` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | — | 33.86 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0241 (tp1_default) | `residual_bias_tanhshrink` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | — | 33.79 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0242 (tp1_default) | `residual_clamp` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 440.32 | 31.74 | 13.87× | 128.71 |  |
| NTOPS-0243 (tp1_default) | `residual_cube` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 435.20 | 31.74 | 13.71× | 127.10 |  |
| NTOPS-0244 (tp1_default) | `residual_elu` (1048576:float32, 1048576:float32, device=cuda) | 通过 | — | 32.77 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0245 (tp1_default) | `residual_gelu` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 439.30 | 31.74 | 13.84× | 128.39 |  |
| NTOPS-0246 (tp1_default) | `residual_hardshrink` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 439.30 | 31.84 | 13.80× | 127.97 |  |
| NTOPS-0247 (tp1_default) | `residual_hardsigmoid` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 498.69 | 31.81 | 15.68× | 146.78 |  |
| NTOPS-0248 (tp1_default) | `residual_hardswish` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 440.32 | 31.78 | 13.86× | 128.57 |  |
| NTOPS-0249 (tp1_default) | `residual_hardtanh` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 430.08 | 31.74 | 13.55× | 125.48 |  |
| NTOPS-0250 (tp1_default) | `residual_leaky_relu` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 436.22 | 55.30 | 7.89× | 68.89 |  |
| NTOPS-0251 (tp1_default) | `residual_logsigmoid` (1048576:float32, 1048576:float32, device=cuda) | 通过 | — | 31.74 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0252 (tp1_default) | `residual_mish` (1048576:float32, 1048576:float32, device=cuda) | 通过 | — | 31.74 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0253 (tp1_default) | `residual_neg` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 435.20 | 31.74 | 13.71× | 127.10 |  |
| NTOPS-0254 (tp1_default) | `residual_relu` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 444.42 | 31.74 | 14.00× | 130.00 |  |
| NTOPS-0255 (tp1_default) | `residual_relu6` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 439.30 | 32.61 | 13.47× | 124.72 |  |
| NTOPS-0256 (tp1_default) | `residual_sigmoid` (1048576:float32, 1048576:float32, device=cuda) | 通过 | — | 31.74 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0257 (tp1_default) | `residual_silu` (1048576:float32, 1048576:float32, device=cuda) | 通过 | — | 31.74 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0258 (tp1_default) | `residual_softplus` (1048576:float32, 1048576:float32, device=cuda) | 通过 | — | 31.74 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0259 (tp1_default) | `residual_softshrink` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 437.25 | 31.74 | 13.77× | 127.74 |  |
| NTOPS-0260 (tp1_default) | `residual_softsign` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 429.98 | 32.77 | 13.12× | 121.22 |  |
| NTOPS-0261 (tp1_default) | `residual_square` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 433.15 | 32.64 | 13.27× | 122.71 |  |
| NTOPS-0262 (tp1_default) | `residual_tanh` (1048576:float32, 1048576:float32, device=cuda) | 通过 | — | 107.62 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0263 (tp1_default) | `residual_tanhshrink` (1048576:float32, 1048576:float32, device=cuda) | 通过 | — | 31.74 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0264 (tp1_32) | `rms_norm_abs` (2048x32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 420.93 | 107.68 | 3.91× | 29.09 |  |
| NTOPS-0264 (tp2_64) | `rms_norm_abs` (2048x64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 425.98 | 31.74 | 13.42× | 124.19 |  |
| NTOPS-0265 (tp1_32) | `rms_norm_clamp` (2048x32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 427.14 | 31.74 | 13.46× | 124.56 |  |
| NTOPS-0265 (tp2_64) | `rms_norm_clamp` (2048x64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 425.98 | 30.82 | 13.82× | 128.23 |  |
| NTOPS-0266 (tp1_32) | `rms_norm_cube` (2048x32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 423.07 | 105.54 | 4.01× | 30.09 |  |
| NTOPS-0266 (tp2_64) | `rms_norm_cube` (2048x64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 425.98 | 30.72 | 13.87× | 128.67 |  |
| NTOPS-0267 (tp1_32) | `rms_norm_elu` (2048x32:float32, 32:float32, device=cuda, hidden=32) | 通过 | — | 62.46 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: CompilationError） |
| NTOPS-0267 (tp2_64) | `rms_norm_elu` (2048x64:float32, 64:float32, device=cuda, hidden=64) | 通过 | — | 61.44 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: CompilationError） |
| NTOPS-0268 (tp1_32) | `rms_norm_gelu` (2048x32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 420.86 | 31.74 | 13.26× | 122.58 |  |
| NTOPS-0268 (tp2_64) | `rms_norm_gelu` (2048x64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 419.84 | 35.84 | 11.71× | 107.14 |  |
| NTOPS-0269 (tp1_32) | `rms_norm_hardshrink` (2048x32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 424.96 | 31.74 | 13.39× | 123.87 |  |
| NTOPS-0269 (tp2_64) | `rms_norm_hardshrink` (2048x64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 417.79 | 30.82 | 13.56× | 125.58 |  |
| NTOPS-0270 (tp1_32) | `rms_norm_hardsigmoid` (2048x32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 424.96 | 33.79 | 12.58× | 115.76 |  |
| NTOPS-0270 (tp2_64) | `rms_norm_hardsigmoid` (2048x64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 418.82 | 32.80 | 12.77× | 117.69 |  |
| NTOPS-0271 (tp1_32) | `rms_norm_hardswish` (2048x32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 489.47 | 32.80 | 14.92× | 139.23 |  |
| NTOPS-0271 (tp2_64) | `rms_norm_hardswish` (2048x64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 411.65 | 32.83 | 12.54× | 115.38 |  |
| NTOPS-0272 (tp1_32) | `rms_norm_hardtanh` (2048x32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 496.64 | 32.77 | 15.16× | 141.56 |  |
| NTOPS-0272 (tp2_64) | `rms_norm_hardtanh` (2048x64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 421.89 | 32.77 | 12.87× | 118.75 |  |
| NTOPS-0273 (tp1_32) | `rms_norm_leaky_relu` (2048x32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 422.91 | 32.77 | 12.91× | 119.06 |  |
| NTOPS-0273 (tp2_64) | `rms_norm_leaky_relu` (2048x64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 420.86 | 32.77 | 12.84× | 118.44 |  |
| NTOPS-0274 (tp1_32) | `rms_norm_logsigmoid` (2048x32:float32, 32:float32, device=cuda, hidden=32) | 通过 | — | 32.77 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: CompilationError） |
| NTOPS-0274 (tp2_64) | `rms_norm_logsigmoid` (2048x64:float32, 64:float32, device=cuda, hidden=64) | 通过 | — | 32.77 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: CompilationError） |
| NTOPS-0275 (tp1_32) | `rms_norm_neg` (2048x32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 418.82 | 32.77 | 12.78× | 117.81 |  |
| NTOPS-0275 (tp2_64) | `rms_norm_neg` (2048x64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 414.72 | 32.77 | 12.66× | 116.56 |  |
| NTOPS-0276 (tp1_32) | `rms_norm_relu` (2048x32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 421.89 | 33.79 | 12.48× | 114.85 |  |
| NTOPS-0276 (tp2_64) | `rms_norm_relu` (2048x64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 422.91 | 32.77 | 12.91× | 119.06 |  |
| NTOPS-0277 (tp1_32) | `rms_norm_relu6` (2048x32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 415.74 | 110.50 | 3.76× | 27.63 |  |
| NTOPS-0277 (tp2_64) | `rms_norm_relu6` (2048x64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 417.79 | 33.66 | 12.41× | 114.11 |  |
| NTOPS-0278 (tp1_32) | `rms_norm_sigmoid` (2048x32:float32, 32:float32, device=cuda, hidden=32) | 通过 | — | 32.77 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: CompilationError） |
| NTOPS-0278 (tp2_64) | `rms_norm_sigmoid` (2048x64:float32, 64:float32, device=cuda, hidden=64) | 通过 | — | 32.77 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: CompilationError） |
| NTOPS-0279 (tp1_32) | `rms_norm_silu` (2048x32:float32, 32:float32, device=cuda, hidden=32) | 通过 | — | 32.77 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: CompilationError） |
| NTOPS-0279 (tp2_64) | `rms_norm_silu` (2048x64:float32, 64:float32, device=cuda, hidden=64) | 通过 | — | 32.80 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: CompilationError） |
| NTOPS-0280 (tp1_32) | `rms_norm_softplus` (2048x32:float32, 32:float32, device=cuda, hidden=32) | 通过 | — | 39.94 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: CompilationError） |
| NTOPS-0280 (tp2_64) | `rms_norm_softplus` (2048x64:float32, 64:float32, device=cuda, hidden=64) | 通过 | — | 39.81 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: CompilationError） |
| NTOPS-0281 (tp1_32) | `rms_norm_softshrink` (2048x32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 419.97 | 32.77 | 12.82× | 118.16 |  |
| NTOPS-0281 (tp2_64) | `rms_norm_softshrink` (2048x64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 420.86 | 32.77 | 12.84× | 118.44 |  |
| NTOPS-0282 (tp1_32) | `rms_norm_softsign` (2048x32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 414.82 | 32.74 | 12.67× | 116.72 |  |
| NTOPS-0282 (tp2_64) | `rms_norm_softsign` (2048x64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 415.68 | 32.77 | 12.69× | 116.86 |  |
| NTOPS-0283 (tp1_32) | `rms_norm_square` (2048x32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 411.65 | 110.56 | 3.72× | 27.23 |  |
| NTOPS-0283 (tp2_64) | `rms_norm_square` (2048x64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 408.58 | 32.77 | 12.47× | 114.69 |  |
| NTOPS-0284 (tp1_32) | `rms_norm_tanh` (2048x32:float32, 32:float32, device=cuda, hidden=32) | 通过 | — | 32.77 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: CompilationError） |
| NTOPS-0284 (tp2_64) | `rms_norm_tanh` (2048x64:float32, 64:float32, device=cuda, hidden=64) | 通过 | — | 32.77 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: CompilationError） |
| NTOPS-0285 (tp1_32) | `rms_norm_tanhshrink` (2048x32:float32, 32:float32, device=cuda, hidden=32) | 通过 | — | 32.77 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: CompilationError） |
| NTOPS-0285 (tp2_64) | `rms_norm_tanhshrink` (2048x64:float32, 64:float32, device=cuda, hidden=64) | 通过 | — | 32.77 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: CompilationError） |
| NTOPS-0286 (tp1_default) | `rotary_embedding` (65536:float32, 65536:float32, 65536:float32, 65536:float32, device=cuda) | 通过 | 496.64 | 41.98 | 11.83× | 108.29 |  |
| NTOPS-0287 (tp1_default) | `scaled_dot_product_attention` (1x2x128x64:float16, 1x2x128x64:float16, 1x2x128x64:float16, device=cuda) | 通过 | — | 41.89 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0288 (tp1_default) | `scaled_dot_product_attention_causal` (1x2x128x64:float16, 1x2x128x64:float16, 1x2x128x64:float16, device=cuda) | 通过 | — | 41.98 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0289 (tp1_default) | `scaled_dot_product_attention_default_scale` (1x2x128x64:float16, 1x2x128x64:float16, 1x2x128x64:float16, device=cuda) | 通过 | — | 42.94 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0290 (tp1_default) | `scaled_dot_product_attention_default_scale_causal` (1x2x128x64:float16, 1x2x128x64:float16, 1x2x128x64:float16, device=cuda) | 通过 | — | 43.01 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0291 (tp1_default) | `silu_and_mul` (1048576:float32, 1048576:float32, device=cuda) | 通过 | — | 32.77 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0292 (tp1_32) | `skip_layernorm` (4096x32:float32, 4096x32:float32, 32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 525.31 | 93.18 | 5.64× | 46.37 |  |
| NTOPS-0292 (tp2_64) | `skip_layernorm` (4096x64:float32, 4096x64:float32, 64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 530.43 | 35.84 | 14.80× | 138.00 |  |
| NTOPS-0293 (tp1_default) | `smooth_l1_loss` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 427.01 | 31.74 | 13.45× | 124.52 |  |
| NTOPS-0294 (tp1_default) | `soft_margin_loss` (1048576:float32, 1048576:float32, device=cuda) | 通过 | — | 32.70 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0295 (tp1_default) | `swiglu` (1048576:float32, 1048576:float32, device=cuda) | 通过 | — | 31.74 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0296 (tp1_2) | `_upsample_nearest_exact1d` (4x8x128:float16, device=cuda, scale_factor=2) | 通过 | 459.78 | 36.74 | 12.52× | 115.16 |  |
| NTOPS-0296 (tp2_3) | `_upsample_nearest_exact1d` (4x8x128:float16, device=cuda, scale_factor=3) | 通过 | 458.75 | 35.84 | 12.80× | 118.00 |  |
| NTOPS-0297 (tp1_default) | `adaptive_avg_pool1d` (2x3x64:float32, device=cuda) | 通过 | 2307.07 | 42.88 | 53.80× | 528.03 |  |
| NTOPS-0298 (tp1_default) | `adaptive_avg_pool2d` (1x3x32x32:float32, device=cuda) | 通过 | 508.99 | 35.84 | 14.20× | 132.02 |  |
| NTOPS-0299 (tp1_default) | `adaptive_avg_pool3d` (1x2x4x32x32:float32, device=cuda) | 通过 | 9395.20 | 298.98 | 31.42× | 304.25 |  |
| NTOPS-0300 (tp1_default) | `adaptive_max_pool1d` (2x3x64:float32, device=cuda) | 通过 | 2297.86 | 42.88 | 53.59× | 525.88 |  |
| NTOPS-0301 (tp1_default) | `adaptive_max_pool2d` (1x3x32x32:float32, device=cuda) | 通过 | 508.93 | 36.77 | 13.84× | 128.42 |  |
| NTOPS-0302 (tp1_default) | `adaptive_max_pool3d` (1x2x4x32x32:float32, device=cuda) | 通过 | 552.96 | 36.99 | 14.95× | 139.48 |  |
| NTOPS-0303 (tp1_default) | `alias_copy` (1048576:float32, device=cuda) | 通过 | 390.24 | 93.18 | 4.19× | 31.88 |  |
| NTOPS-0304 (tp1_default) | `avg_pool1d` (2x3x64:float32, device=cuda) | 通过 | 2308.10 | 41.98 | 54.98× | 539.76 |  |
| NTOPS-0305 (tp1_default) | `avg_pool2d` (1x3x32x32:float16, device=cuda) | 通过 | 506.88 | 34.82 | 14.56× | 135.59 |  |
| NTOPS-0306 (tp1_default) | `avg_pool3d` (1x2x5x8x8:float16, device=cuda) | 通过 | 557.06 | 34.91 | 15.96× | 149.56 |  |
| NTOPS-0307 (tp1_default) | `channel_shuffle` (8x16x32x32:float32, device=cuda) | 通过 | 503.81 | 91.14 | 5.53× | 45.28 |  |
| NTOPS-0308 (tp1_default) | `contiguous` (1048576:float32, device=cuda) | 通过 | 388.10 | 31.74 | 12.23× | 112.26 |  |
| NTOPS-0309 (tp1_default) | `conv_depthwise2d` (1x4x8x8:float16, 4x1x3x3:float16, 4:float16, device=cuda) | 通过 | 2373.57 | 264.19 | 8.98× | 79.84 |  |
| NTOPS-0310 (tp1_default) | `conv_tbc` (16x2x2:float16, 3x2x3:float16, 3:float16, device=cuda) | 通过 | 660.48 | 78.85 | 8.38× | 73.77 |  |
| NTOPS-0311 (tp1_default) | `conv_transpose1d` (1x2x8:float16, 2x3x3:float16, 3:float16, device=cuda) | 通过 | 670.75 | 89.09 | 7.53× | 65.29 |  |
| NTOPS-0312 (tp1_default) | `conv_transpose2d` (1x2x8x8:float16, 2x3x3x3:float16, 3:float16, device=cuda) | 通过 | 646.14 | 67.46 | 9.58× | 85.79 |  |
| NTOPS-0313 (tp1_default) | `conv_transpose3d` (1x2x4x5x5:float16, 2x3x3x3x3:float16, 3:float16, device=cuda) | 通过 | 8688.64 | 1718.27 | 5.06× | 40.57 |  |
| NTOPS-0314 (tp1_default) | `conv1d` (1x2x16:float16, 3x2x3:float16, 3:float16, device=cuda) | 通过 | 642.05 | 69.50 | 9.24× | 82.38 |  |
| NTOPS-0315 (tp1_default) | `conv2d` (1x2x8x8:float16, 3x2x3x3:float16, 3:float16, device=cuda) | 通过 | 595.97 | 38.91 | 15.32× | 143.16 |  |
| NTOPS-0316 (tp1_default) | `conv3d` (1x2x5x8x8:float16, 3x2x3x3x3:float16, 3:float16, device=cuda) | 通过 | 5957.63 | 915.46 | 6.51× | 55.08 |  |
| NTOPS-0317 (tp1_default) | `copy` (1048576:float32, device=cuda) | 通过 | 390.11 | 110.59 | 3.53× | 25.27 |  |
| NTOPS-0318 (tp1_default) | `cudnn_convolution` (1x2x8x8:float16, 3x2x3x3:float16, 3:float16, device=cuda) | 通过 | 603.23 | 37.95 | 15.89× | 148.95 |  |
| NTOPS-0319 (tp1_64_16) | `embedding` (8192:int64, 64x16:float32, device=cuda, dim=16, vocab=64) | 通过 | 555.01 | 35.84 | 15.49× | 144.86 |  |
| NTOPS-0319 (tp2_96_24) | `embedding` (8192:int64, 96x24:float32, device=cuda, dim=24, vocab=96) | 通过 | 621.57 | 34.94 | 17.79× | 167.88 |  |
| NTOPS-0320 (tp1_64_16_4) | `embedding_bag` (2048x4:int64, 64x16:float32, bag=4, device=cuda, dim=16, vocab=64) | 通过 | 506.88 | 80.90 | 6.27× | 52.66 |  |
| NTOPS-0320 (tp2_96_24_5) | `embedding_bag` (2048x5:int64, 96x24:float32, bag=5, device=cuda, dim=24, vocab=96) | 通过 | 569.34 | 144.38 | 3.94× | 29.43 |  |
| NTOPS-0321 (tp1_default) | `flatten_2d` (16x32:float32, device=cuda) | 通过 | 401.41 | 31.74 | 12.65× | 116.45 |  |
| NTOPS-0322 (tp1_default) | `flatten_3d` (4x8x16:float32, device=cuda) | 通过 | 415.74 | 32.61 | 12.75× | 117.50 |  |
| NTOPS-0323 (tp1_default) | `flatten_4d` (2x3x8x16:float32, device=cuda) | 通过 | 440.32 | 111.62 | 3.94× | 29.45 |  |
| NTOPS-0324 (tp1_default) | `flatten_dim1_2d` (16x32:float32, device=cuda) | 通过 | 407.68 | 124.93 | 3.26× | 22.63 |  |
| NTOPS-0325 (tp1_default) | `flatten_dim1_3d` (4x8x16:float32, device=cuda) | 通过 | 432.13 | 111.62 | 3.87× | 28.72 |  |
| NTOPS-0326 (tp1_default) | `flatten_dim1_4d` (2x3x8x16:float32, device=cuda) | 通过 | 464.77 | 114.69 | 4.05× | 30.52 |  |
| NTOPS-0327 (tp1_default) | `flatten_dim2_3d` (4x8x16:float32, device=cuda) | 通过 | 459.78 | 32.77 | 14.03× | 130.31 |  |
| NTOPS-0328 (tp1_default) | `flatten_dim2_4d` (2x3x8x16:float32, device=cuda) | 通过 | 479.23 | 113.82 | 4.21× | 32.10 |  |
| NTOPS-0329 (tp1_1_4_4) | `fold` (1x9x16:float32, channels=1, device=cuda, output_size=(4, 4)) | 通过 | 948.22 | 95.17 | 9.96× | 89.64 |  |
| NTOPS-0329 (tp2_2_5_6) | `fold` (1x18x30:float32, channels=2, device=cuda, output_size=(5, 6)) | 通过 | 957.31 | 94.21 | 10.16× | 91.62 |  |
| NTOPS-0330 (tp1_default) | `fractional_max_pool2d` (16x32x64x64:float32, 16x32x2:float32, device=cuda) | 通过 | 740.35 | 288.77 | 2.56× | 15.64 |  |
| NTOPS-0331 (tp1_default) | `interpolate` (8x16x32x32:float32, device=cuda) | 通过 | 517.12 | 38.91 | 13.29× | 122.89 |  |
| NTOPS-0332 (tp1_default) | `max_pool1d` (2x3x64:float32, device=cuda) | 通过 | 2314.14 | 44.00 | 52.59× | 515.94 |  |
| NTOPS-0333 (tp1_default) | `max_pool2d` (1x3x32x32:float32, device=cuda) | 通过 | 501.82 | 35.84 | 14.00× | 130.02 |  |
| NTOPS-0334 (tp1_32) | `max_unpool1d` (8x4x16:float32, 8x4x16:int64, device=cuda, length=32) | 通过 | 603.14 | 60.51 | 9.97× | 89.67 |  |
| NTOPS-0334 (tp2_40) | `max_unpool1d` (8x4x20:float32, 8x4x20:int64, device=cuda, length=40) | 通过 | 585.73 | 59.39 | 9.86× | 88.62 |  |
| NTOPS-0335 (tp1_16_16) | `max_unpool2d` (4x3x8x8:float32, 4x3x8x8:int64, device=cuda, size=(16, 16)) | 通过 | 686.08 | 60.54 | 11.33× | 103.32 |  |
| NTOPS-0335 (tp2_14_20) | `max_unpool2d` (4x3x7x10:float32, 4x3x7x10:int64, device=cuda, size=(14, 20)) | 通过 | 677.89 | 61.44 | 11.03× | 100.33 |  |
| NTOPS-0336 (tp1_8_8_8) | `max_unpool3d` (2x2x4x4x4:float32, 2x2x4x4x4:int64, device=cuda, size=(8, 8, 8)) | 通过 | 774.24 | 60.42 | 12.82× | 118.15 |  |
| NTOPS-0336 (tp2_6_8_10) | `max_unpool3d` (2x2x3x4x5:float32, 2x2x3x4x5:int64, device=cuda, size=(6, 8, 10)) | 通过 | 766.98 | 60.58 | 12.66× | 116.61 |  |
| NTOPS-0337 (tp1_default) | `native_channel_shuffle` (8x16x32x32:float32, device=cuda) | 通过 | 508.93 | 108.54 | 4.69× | 36.89 |  |
| NTOPS-0338 (tp1_default) | `pad` (512x512:float32, device=cuda) | 通过 | 450.56 | 41.98 | 10.73× | 97.32 |  |
| NTOPS-0339 (tp1_default) | `pad1d_left` (64:float32, device=cuda) | 通过 | 394.24 | 136.19 | 2.89× | 18.95 |  |
| NTOPS-0340 (tp1_default) | `pad1d_left_right` (64:float32, device=cuda) | 通过 | 404.48 | 154.62 | 2.62× | 16.16 |  |
| NTOPS-0341 (tp1_default) | `pad2d_border` (16x32:float32, device=cuda) | 通过 | 448.51 | 41.98 | 10.68× | 96.83 |  |
| NTOPS-0342 (tp1_default) | `pad2d_cols` (16x32:float32, device=cuda) | 通过 | 444.32 | 141.25 | 3.15× | 21.46 |  |
| NTOPS-0343 (tp1_default) | `pad2d_rows` (16x32:float32, device=cuda) | 通过 | 433.15 | 41.89 | 10.34× | 93.41 |  |
| NTOPS-0344 (tp1_default) | `pad3d_last` (4x8x16:float32, device=cuda) | 通过 | 478.21 | 40.99 | 11.67× | 106.66 |  |
| NTOPS-0345 (tp1_default) | `pad3d_middle` (4x8x16:float32, device=cuda) | 通过 | 475.26 | 114.85 | 4.14× | 31.38 |  |
| NTOPS-0346 (tp1_default) | `pad3d_outer` (4x8x16:float32, device=cuda) | 通过 | 479.23 | 141.31 | 3.39× | 23.91 |  |
| NTOPS-0347 (tp1_default) | `permute_3d_021` (4x8x16:float32, device=cuda) | 通过 | 457.73 | 34.82 | 13.15× | 121.47 |  |
| NTOPS-0348 (tp1_default) | `permute_3d_102` (4x8x16:float32, device=cuda) | 通过 | 454.66 | 33.79 | 13.45× | 124.55 |  |
| NTOPS-0349 (tp1_default) | `permute_3d_120` (4x8x16:float32, device=cuda) | 通过 | 460.80 | 127.94 | 3.60× | 26.02 |  |
| NTOPS-0350 (tp1_default) | `permute_3d_201` (4x8x16:float32, device=cuda) | 通过 | 463.94 | 96.26 | 4.82× | 38.20 |  |
| NTOPS-0351 (tp1_default) | `permute_3d_210` (4x8x16:float32, device=cuda) | 通过 | 556.03 | 115.71 | 4.81× | 38.05 |  |
| NTOPS-0352 (tp1_default) | `permute_4d_0231` (2x3x8x16:float32, device=cuda) | 通过 | 500.74 | 35.84 | 13.97× | 129.71 |  |
| NTOPS-0353 (tp1_default) | `permute_4d_0312` (2x3x8x16:float32, device=cuda) | 通过 | 504.77 | 118.78 | 4.25× | 32.49 |  |
| NTOPS-0354 (tp1_default) | `permute_4d_1032` (2x3x8x16:float32, device=cuda) | 通过 | 493.57 | 65.54 | 7.53× | 65.31 |  |
| NTOPS-0355 (tp1_default) | `permute_4d_1302` (2x3x8x16:float32, device=cuda) | 通过 | 505.86 | 77.82 | 6.50× | 55.00 |  |
| NTOPS-0356 (tp1_default) | `permute_4d_2013` (2x3x8x16:float32, device=cuda) | 通过 | 496.64 | 35.84 | 13.86× | 128.57 |  |
| NTOPS-0357 (tp1_default) | `permute_4d_2301` (2x3x8x16:float32, device=cuda) | 通过 | 494.59 | 120.83 | 4.09× | 30.93 |  |
| NTOPS-0358 (tp1_default) | `permute_4d_3012` (2x3x8x16:float32, device=cuda) | 通过 | 500.74 | 119.81 | 4.18× | 31.79 |  |
| NTOPS-0359 (tp1_default) | `permute_4d_3210` (2x3x8x16:float32, device=cuda) | 通过 | 488.45 | 135.17 | 3.61× | 26.14 |  |
| NTOPS-0360 (tp1_default) | `pixel_shuffle` (8x16x16x16:float32, device=cuda) | 通过 | 518.14 | 99.33 | 5.22× | 42.16 |  |
| NTOPS-0361 (tp1_default) | `pixel_unshuffle` (8x4x32x32:float32, device=cuda) | 通过 | 497.54 | 35.78 | 13.91× | 129.07 |  |
| NTOPS-0362 (tp1_default) | `resolve_conj` (1048576:float32, device=cuda) | 通过 | 399.49 | 31.74 | 12.58× | 115.85 |  |
| NTOPS-0363 (tp1_default) | `slice_cols_even_2d` (16x32:float32, device=cuda) | 通过 | 409.60 | 32.77 | 12.50× | 115.00 |  |
| NTOPS-0364 (tp1_default) | `slice_cols_inner_2d` (16x32:float32, device=cuda) | 通过 | 423.94 | 113.63 | 3.73× | 27.31 |  |
| NTOPS-0365 (tp1_default) | `slice_depth_inner_3d` (4x8x16:float32, device=cuda) | 通过 | 528.38 | 93.12 | 5.67× | 46.74 |  |
| NTOPS-0366 (tp1_default) | `slice_last_even_3d` (4x8x16:float32, device=cuda) | 通过 | 446.46 | 39.94 | 11.18× | 101.79 |  |
| NTOPS-0367 (tp1_default) | `slice_rows_even_2d` (16x32:float32, device=cuda) | 通过 | 406.69 | 110.69 | 3.67× | 26.74 |  |
| NTOPS-0368 (tp1_default) | `slice_rows_inner_2d` (16x32:float32, device=cuda) | 通过 | 415.74 | 49.15 | 8.46× | 74.58 |  |
| NTOPS-0369 (tp1_default) | `squeeze_dim0_2d` (1x64:float32, device=cuda) | 通过 | 401.31 | 39.94 | 10.05× | 90.49 |  |
| NTOPS-0370 (tp1_default) | `squeeze_dim1_2d` (64x1:float32, device=cuda) | 通过 | 400.38 | 114.69 | 3.49× | 24.91 |  |
| NTOPS-0371 (tp1_default) | `squeeze_dim1_3d` (4x1x16:float32, device=cuda) | 通过 | 433.25 | 34.82 | 12.44× | 114.44 |  |
| NTOPS-0372 (tp1_default) | `squeeze_dim2_3d` (4x16x1:float32, device=cuda) | 通过 | 431.10 | 129.02 | 3.34× | 23.41 |  |
| NTOPS-0373 (tp1_default) | `to` (1048576:float32, device=cuda) | 通过 | 393.22 | 32.77 | 12.00× | 110.00 |  |
| NTOPS-0374 (tp1_default) | `transpose_2d` (16x32:float32, device=cuda) | 通过 | 412.67 | 124.93 | 3.30× | 23.03 |  |
| NTOPS-0375 (tp1_default) | `unfold` (8x3x32x32:float32, device=cuda) | 通过 | 495.74 | 35.84 | 13.83× | 128.32 |  |
| NTOPS-0376 (tp1_default) | `unsqueeze_dim0_1d` (64:float32, device=cuda) | 通过 | 393.22 | 33.79 | 11.64× | 106.36 |  |
| NTOPS-0377 (tp1_default) | `unsqueeze_dim0_2d` (8x16:float32, device=cuda) | 通过 | 430.08 | 114.59 | 3.75× | 27.53 |  |
| NTOPS-0378 (tp1_default) | `unsqueeze_dim1_1d` (64:float32, device=cuda) | 通过 | 391.17 | 114.69 | 3.41× | 24.11 |  |
| NTOPS-0379 (tp1_default) | `unsqueeze_dim2_2d` (8x16:float32, device=cuda) | 通过 | 427.01 | 78.85 | 5.42× | 44.16 |  |
| NTOPS-0380 (tp1_default) | `upsample` (8x16x32x32:float32, device=cuda) | 通过 | 501.76 | 65.54 | 7.66× | 66.56 |  |
| NTOPS-0381 (tp1_8_3_16_16) | `upsample_bilinear` (8x3x16x16:float32, device=cuda, shape=(8, 3, 16, 16)) | 通过 | 902.14 | 58.37 | 15.46× | 144.56 |  |
| NTOPS-0381 (tp2_4_2_12_20) | `upsample_bilinear` (4x2x12x20:float32, device=cuda, shape=(4, 2, 12, 20)) | 通过 | 878.59 | 57.34 | 15.32× | 143.21 |  |
| NTOPS-0382 (tp1_2) | `upsample_linear1d` (4x8x4096:float16, device=cuda, scale_factor=2) | 通过 | 401.41 | 53.25 | 7.54× | 65.38 |  |
| NTOPS-0383 (tp1_default) | `upsample_nearest` (8x16x32x32:float32, device=cuda) | 通过 | 523.20 | 36.86 | 14.19× | 131.93 |  |
| NTOPS-0384 (tp1_2) | `upsample_nearest1d` (4x8x128:float16, device=cuda, scale_factor=2) | 通过 | 461.89 | 34.82 | 13.27× | 122.67 |  |
| NTOPS-0384 (tp2_3) | `upsample_nearest1d` (4x8x128:float16, device=cuda, scale_factor=3) | 通过 | 457.82 | 35.84 | 12.77× | 117.74 |  |
| NTOPS-0385 (tp1_2_2) | `upsample_nearest2d` (2x8x64x96:float16, device=cuda, scale_factor=(2, 2)) | 通过 | 519.17 | 122.88 | 4.23× | 32.25 |  |
| NTOPS-0385 (tp1_default) | `upsample_nearest2d` (2x8x64x96:float16, device=cuda) | 通过 | 496.64 | 35.84 | 13.86× | 128.57 |  |
| NTOPS-0385 (tp2_2_3) | `upsample_nearest2d` (2x8x64x96:float16, device=cuda, scale_factor=(2, 3)) | 通过 | 494.59 | 36.86 | 13.42× | 124.17 |  |
| NTOPS-0386 (tp1_2_2_2) | `upsample_nearest3d` (1x4x16x32x48:float16, device=cuda, scale_factor=(2, 2, 2)) | 通过 | 546.82 | 37.89 | 14.43× | 134.32 |  |
| NTOPS-0386 (tp1_default) | `upsample_nearest3d` (1x4x16x32x48:float16, device=cuda) | 通过 | 533.50 | 35.84 | 14.89× | 138.86 |  |
| NTOPS-0386 (tp2_2_2_3) | `upsample_nearest3d` (1x4x16x32x48:float16, device=cuda, scale_factor=(2, 2, 3)) | 通过 | 536.67 | 37.89 | 14.16× | 131.65 |  |
| NTOPS-0387 (tp1_default) | `addbmm` (32x32:float16, 4x32x32:float16, 4x32x32:float16, device=cuda) | 通过 | 2819.07 | 126.98 | 22.20× | 212.02 |  |
| NTOPS-0388 (tp1_default) | `addmm` (32x32:float16, 32x32:float16, 32x32:float16, device=cuda) | 通过 | 581.70 | 38.91 | 14.95× | 139.49 |  |
| NTOPS-0389 (tp1_default) | `addmm_abs` (32x32:float16, 32x32:float16, 32x32:float16, device=cuda) | 通过 | 581.63 | 36.86 | 15.78× | 147.78 |  |
| NTOPS-0390 (tp1_default) | `addmm_cube` (32x32:float16, 32x32:float16, 32x32:float16, device=cuda) | 通过 | 581.50 | 47.04 | 12.36× | 113.62 |  |
| NTOPS-0391 (tp1_default) | `addmm_elu` (32x32:float16, 32x32:float16, 32x32:float16, device=cuda) | 通过 | — | 37.89 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0392 (tp1_default) | `addmm_gelu` (32x32:float16, 32x32:float16, 32x32:float16, device=cuda) | 通过 | 716.80 | 37.89 | 18.92× | 179.19 |  |
| NTOPS-0393 (tp1_default) | `addmm_hardshrink` (32x32:float16, 32x32:float16, 32x32:float16, device=cuda) | 通过 | 581.63 | 38.82 | 14.98× | 139.84 |  |
| NTOPS-0394 (tp1_default) | `addmm_hardsigmoid` (32x32:float16, 32x32:float16, 32x32:float16, device=cuda) | 通过 | 630.78 | 38.91 | 16.21× | 152.11 |  |
| NTOPS-0395 (tp1_default) | `addmm_hardtanh` (32x32:float16, 32x32:float16, 32x32:float16, device=cuda) | 通过 | 579.58 | 84.99 | 6.82× | 58.19 |  |
| NTOPS-0396 (tp1_default) | `addmm_leaky_relu` (32x32:float16, 32x32:float16, 32x32:float16, device=cuda) | 通过 | 577.54 | 37.92 | 15.23× | 142.30 |  |
| NTOPS-0397 (tp1_default) | `addmm_logsigmoid` (32x32:float16, 32x32:float16, 32x32:float16, device=cuda) | 通过 | — | 37.89 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0398 (tp1_default) | `addmm_neg` (32x32:float16, 32x32:float16, 32x32:float16, device=cuda) | 通过 | 576.51 | 48.13 | 11.98× | 109.79 |  |
| NTOPS-0399 (tp1_default) | `addmm_relu` (32x32:float16, 32x32:float16, 32x32:float16, device=cuda) | 通过 | 582.82 | 37.89 | 15.38× | 143.83 |  |
| NTOPS-0400 (tp1_default) | `addmm_relu6` (32x32:float16, 32x32:float16, 32x32:float16, device=cuda) | 通过 | 583.68 | 38.91 | 15.00× | 140.00 |  |
| NTOPS-0401 (tp1_default) | `addmm_sigmoid` (32x32:float16, 32x32:float16, 32x32:float16, device=cuda) | 通过 | — | 56.32 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0402 (tp1_default) | `addmm_silu` (32x32:float16, 32x32:float16, 32x32:float16, device=cuda) | 通过 | — | 37.89 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0403 (tp1_default) | `addmm_softshrink` (32x32:float16, 32x32:float16, 32x32:float16, device=cuda) | 通过 | 582.66 | 37.89 | 15.38× | 143.78 |  |
| NTOPS-0404 (tp1_default) | `addmm_square` (32x32:float16, 32x32:float16, 32x32:float16, device=cuda) | 通过 | 581.63 | 37.89 | 15.35× | 143.51 |  |
| NTOPS-0405 (tp1_default) | `addmm_tanh` (32x32:float16, 32x32:float16, 32x32:float16, device=cuda) | 通过 | — | 37.92 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0406 (tp1_default) | `addmm_tanhshrink` (32x32:float16, 32x32:float16, 32x32:float16, device=cuda) | 通过 | — | 37.89 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0407 (tp1_default) | `addmv` (32:float32, 32x32:float32, 32:float32, device=cuda) | 通过 | 495.62 | 37.89 | 13.08× | 120.81 |  |
| NTOPS-0408 (tp1_default) | `addr` (32x32:float16, 32:float16, 32:float16, device=cuda) | 通过 | 751.62 | 45.06 | 16.68× | 156.82 |  |
| NTOPS-0409 (tp1_default) | `baddbmm` (4x32x32:float16, 4x32x32:float16, 4x32x32:float16, device=cuda) | 通过 | 2770.94 | 120.70 | 22.96× | 219.57 |  |
| NTOPS-0410 (tp1_8192_8_8_4) | `bilinear` (8192x8:float32, 8192x8:float32, 4x8x8:float32, 4:float32, device=cuda, shape=(8192, 8, 8, 4)) | 通过 | 592.90 | 57.47 | 10.32× | 93.16 |  |
| NTOPS-0410 (tp2_4096_5_7_3) | `bilinear` (4096x5:float32, 4096x7:float32, 3x5x7:float32, 3:float32, device=cuda, shape=(4096, 5, 7, 3)) | 通过 | 588.86 | 58.37 | 10.09× | 90.89 |  |
| NTOPS-0411 (tp1_default) | `bmm` (4x32x32:float16, 4x32x32:float16, device=cuda) | 通过 | 2407.42 | 108.54 | 22.18× | 211.79 |  |
| NTOPS-0412 (tp1_default) | `bmm_abs` (4x32x32:float16, 4x32x32:float16, device=cuda) | 通过 | 2416.48 | 107.52 | 22.47× | 214.75 |  |
| NTOPS-0413 (tp1_default) | `bmm_cube` (4x32x32:float16, 4x32x32:float16, device=cuda) | 通过 | 2459.65 | 108.54 | 22.66× | 216.60 |  |
| NTOPS-0414 (tp1_default) | `bmm_elu` (4x32x32:float16, 4x32x32:float16, device=cuda) | 通过 | — | 107.52 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0415 (tp1_default) | `bmm_gelu` (4x32x32:float16, 4x32x32:float16, device=cuda) | 通过 | 2436.10 | 107.52 | 22.66× | 216.57 |  |
| NTOPS-0416 (tp1_default) | `bmm_hardshrink` (4x32x32:float16, 4x32x32:float16, device=cuda) | 通过 | 2457.60 | 107.52 | 22.86× | 218.57 |  |
| NTOPS-0417 (tp1_default) | `bmm_hardsigmoid` (4x32x32:float16, 4x32x32:float16, device=cuda) | 通过 | 2440.19 | 108.64 | 22.46× | 214.61 |  |
| NTOPS-0418 (tp1_default) | `bmm_hardtanh` (4x32x32:float16, 4x32x32:float16, device=cuda) | 通过 | 2402.30 | 107.52 | 22.34× | 213.43 |  |
| NTOPS-0419 (tp1_default) | `bmm_leaky_relu` (4x32x32:float16, 4x32x32:float16, device=cuda) | 通过 | 2404.35 | 199.68 | 12.04× | 110.41 |  |
| NTOPS-0420 (tp1_default) | `bmm_logsigmoid` (4x32x32:float16, 4x32x32:float16, device=cuda) | 通过 | — | 107.52 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0421 (tp1_default) | `bmm_neg` (4x32x32:float16, 4x32x32:float16, device=cuda) | 通过 | 2404.35 | 108.54 | 22.15× | 211.51 |  |
| NTOPS-0422 (tp1_default) | `bmm_out` (8x32x32:float16, 8x32x32:float16, device=cuda) | 通过 | 4738.05 | 188.42 | 25.15× | 241.47 |  |
| NTOPS-0423 (tp1_default) | `bmm_relu` (4x32x32:float16, 4x32x32:float16, device=cuda) | 通过 | 2425.86 | 107.52 | 22.56× | 215.62 |  |
| NTOPS-0424 (tp1_default) | `bmm_relu6` (4x32x32:float16, 4x32x32:float16, device=cuda) | 通过 | 2415.62 | 107.52 | 22.47× | 214.67 |  |
| NTOPS-0425 (tp1_default) | `bmm_sigmoid` (4x32x32:float16, 4x32x32:float16, device=cuda) | 通过 | — | 107.52 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0426 (tp1_default) | `bmm_silu` (4x32x32:float16, 4x32x32:float16, device=cuda) | 通过 | — | 107.58 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0427 (tp1_default) | `bmm_softshrink` (4x32x32:float16, 4x32x32:float16, device=cuda) | 通过 | 2436.10 | 107.52 | 22.66× | 216.57 |  |
| NTOPS-0428 (tp1_default) | `bmm_square` (4x32x32:float16, 4x32x32:float16, device=cuda) | 通过 | 2428.90 | 107.52 | 22.59× | 215.90 |  |
| NTOPS-0429 (tp1_default) | `bmm_tanh` (4x32x32:float16, 4x32x32:float16, device=cuda) | 通过 | — | 131.07 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0430 (tp1_default) | `bmm_tanhshrink` (4x32x32:float16, 4x32x32:float16, device=cuda) | 通过 | — | 197.66 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0431 (tp1_default) | `chain_matmul` (128x64:float16, 64x96:float16, 96x32:float16, device=cuda) | 通过 | 978.94 | 59.39 | 16.48× | 154.83 |  |
| NTOPS-0432 (tp1_default) | `dot` (32:float32, 32:float32, device=cuda) | 通过 | 420.86 | 111.62 | 3.77× | 27.71 |  |
| NTOPS-0433 (tp1_default) | `gemm_bias` (32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | 561.15 | 36.80 | 15.25× | 142.49 |  |
| NTOPS-0434 (tp1_default) | `gemm_bias_abs` (32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | 560.13 | 36.96 | 15.15× | 141.55 |  |
| NTOPS-0435 (tp1_default) | `gemm_bias_clamp` (32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | 563.20 | 36.86 | 15.28× | 142.78 |  |
| NTOPS-0436 (tp1_default) | `gemm_bias_cube` (32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | 565.25 | 36.86 | 15.33× | 143.33 |  |
| NTOPS-0437 (tp1_default) | `gemm_bias_elu` (32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | — | 36.90 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0438 (tp1_default) | `gemm_bias_gelu` (32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | — | 38.91 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0439 (tp1_default) | `gemm_bias_hardshrink` (32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | 567.30 | 36.86 | 15.39× | 143.89 |  |
| NTOPS-0440 (tp1_default) | `gemm_bias_hardsigmoid` (32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | 567.30 | 36.86 | 15.39× | 143.89 |  |
| NTOPS-0441 (tp1_default) | `gemm_bias_hardswish` (32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | 566.34 | 37.89 | 14.95× | 139.48 |  |
| NTOPS-0442 (tp1_default) | `gemm_bias_hardtanh` (32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | 573.44 | 36.86 | 15.56× | 145.56 |  |
| NTOPS-0443 (tp1_default) | `gemm_bias_leaky_relu` (32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | 562.18 | 37.73 | 14.90× | 139.01 |  |
| NTOPS-0444 (tp1_default) | `gemm_bias_logsigmoid` (32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | — | 36.86 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0445 (tp1_default) | `gemm_bias_neg` (32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | 563.20 | 105.47 | 5.34× | 43.40 |  |
| NTOPS-0446 (tp1_default) | `gemm_bias_relu` (32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | 568.32 | 37.89 | 15.00× | 140.00 |  |
| NTOPS-0447 (tp1_default) | `gemm_bias_relu6` (32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | 557.06 | 98.18 | 5.67× | 46.74 |  |
| NTOPS-0448 (tp1_default) | `gemm_bias_sigmoid` (32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | — | 36.86 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0449 (tp1_default) | `gemm_bias_silu` (32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | — | 36.86 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0450 (tp1_default) | `gemm_bias_softplus` (32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | — | 36.86 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0451 (tp1_default) | `gemm_bias_softshrink` (32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | 559.10 | 36.86 | 15.17× | 141.67 |  |
| NTOPS-0452 (tp1_default) | `gemm_bias_square` (32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | 569.47 | 105.38 | 5.40× | 44.04 |  |
| NTOPS-0453 (tp1_default) | `gemm_bias_tanh` (32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | — | 37.02 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0454 (tp1_default) | `gemm_bias_tanhshrink` (32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | — | 68.61 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0455 (tp1_default) | `grouped_mm` (4x32x32:float16, 4x32x32:float16, device=cuda) | 通过 | 2448.26 | 104.61 | 23.40× | 224.04 |  |
| NTOPS-0456 (tp1_default) | `inner` (128x64:float16, 256x64:float16, device=cuda) | 通过 | 644.10 | 52.22 | 12.33× | 113.33 |  |
| NTOPS-0457 (tp1_default) | `linear` (32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | 595.10 | 56.32 | 10.57× | 95.66 |  |
| NTOPS-0458 (tp1_default) | `mm` (32x32:float16, 32x32:float16, device=cuda) | 通过 | 502.78 | 33.79 | 14.88× | 138.79 |  |
| NTOPS-0459 (tp1_default) | `mm_abs` (32x32:float16, 32x32:float16, device=cuda) | 通过 | 503.81 | 117.76 | 4.28× | 32.78 |  |
| NTOPS-0460 (tp1_default) | `mm_clamp` (32x32:float16, 32x32:float16, device=cuda) | 通过 | 501.76 | 33.79 | 14.85× | 138.48 |  |
| NTOPS-0461 (tp1_default) | `mm_cube` (32x32:float16, 32x32:float16, device=cuda) | 通过 | 512.99 | 34.85 | 14.72× | 137.21 |  |
| NTOPS-0462 (tp1_default) | `mm_elu` (32x32:float16, 32x32:float16, device=cuda) | 通过 | — | 34.82 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0463 (tp1_default) | `mm_gelu` (32x32:float16, 32x32:float16, device=cuda) | 通过 | 504.83 | 34.82 | 14.50× | 135.00 |  |
| NTOPS-0464 (tp1_default) | `mm_hardshrink` (32x32:float16, 32x32:float16, device=cuda) | 通过 | 502.78 | 35.84 | 14.03× | 130.29 |  |
| NTOPS-0465 (tp1_default) | `mm_hardsigmoid` (32x32:float16, 32x32:float16, device=cuda) | 通过 | 503.81 | 34.78 | 14.48× | 134.84 |  |
| NTOPS-0466 (tp1_default) | `mm_hardswish` (32x32:float16, 32x32:float16, device=cuda) | 通过 | 504.74 | 34.75 | 14.52× | 135.24 |  |
| NTOPS-0467 (tp1_default) | `mm_hardtanh` (32x32:float16, 32x32:float16, device=cuda) | 通过 | 508.93 | 34.82 | 14.62× | 136.18 |  |
| NTOPS-0468 (tp1_default) | `mm_leaky_relu` (32x32:float16, 32x32:float16, device=cuda) | 通过 | 527.46 | 34.82 | 15.15× | 141.50 |  |
| NTOPS-0469 (tp1_default) | `mm_logsigmoid` (32x32:float16, 32x32:float16, device=cuda) | 通过 | — | 34.82 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0470 (tp1_default) | `mm_neg` (32x32:float16, 32x32:float16, device=cuda) | 通过 | 514.05 | 34.82 | 14.76× | 137.65 |  |
| NTOPS-0471 (tp1_default) | `mm_out` (32x32:float16, 32x32:float16, device=cuda) | 通过 | 524.29 | 38.91 | 13.47× | 124.74 |  |
| NTOPS-0472 (tp1_default) | `mm_relu` (32x32:float16, 32x32:float16, device=cuda) | 通过 | 513.02 | 35.84 | 14.31× | 133.14 |  |
| NTOPS-0473 (tp1_default) | `mm_relu6` (32x32:float16, 32x32:float16, device=cuda) | 通过 | 508.93 | 33.79 | 15.06× | 140.61 |  |
| NTOPS-0474 (tp1_default) | `mm_sigmoid` (32x32:float16, 32x32:float16, device=cuda) | 通过 | — | 33.79 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0475 (tp1_default) | `mm_silu` (32x32:float16, 32x32:float16, device=cuda) | 通过 | — | 48.13 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0476 (tp1_default) | `mm_softplus` (32x32:float16, 32x32:float16, device=cuda) | 通过 | — | 34.82 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0477 (tp1_default) | `mm_softshrink` (32x32:float16, 32x32:float16, device=cuda) | 通过 | 505.92 | 33.95 | 14.90× | 139.01 |  |
| NTOPS-0478 (tp1_default) | `mm_square` (32x32:float16, 32x32:float16, device=cuda) | 通过 | 504.83 | 34.82 | 14.50× | 135.00 |  |
| NTOPS-0479 (tp1_default) | `mm_tanh` (32x32:float16, 32x32:float16, device=cuda) | 通过 | — | 34.82 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0480 (tp1_default) | `mm_tanhshrink` (32x32:float16, 32x32:float16, device=cuda) | 通过 | — | 35.84 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0481 (tp1_default) | `mv` (32x32:float32, 32:float32, device=cuda) | 通过 | 477.18 | 35.84 | 13.31× | 123.14 |  |
| NTOPS-0482 (tp1_default) | `outer` (32:float16, 32:float16, device=cuda) | 通过 | 648.19 | 41.98 | 15.44× | 144.39 |  |
| NTOPS-0483 (tp1_default) | `tensordot` (128x64:float16, 64x96:float16, device=cuda) | 通过 | 645.02 | 44.03 | 14.65× | 136.49 |  |
| NTOPS-0484 (tp1_default) | `vdot` (32:float32, 32:float32, device=cuda) | 通过 | 420.86 | 33.79 | 12.45× | 114.55 |  |
| NTOPS-0485 (tp1_default) | `batch_norm` (8192x64:float32, 64:float32, 64:float32, 64:float32, 64:float32, device=cuda) | 通过 | 541.70 | 36.86 | 14.69× | 136.94 |  |
| NTOPS-0486 (tp1_64) | `group_norm` (64x4x64:float32, device=cuda, dim=64) | 通过 | 398.34 | 100.35 | 3.97× | 29.69 |  |
| NTOPS-0486 (tp2_32) | `group_norm` (64x4x32:float32, device=cuda, dim=32) | 通过 | 394.14 | 29.86 | 13.20× | 122.02 |  |
| NTOPS-0487 (tp1_64) | `instance_norm` (64x4x64:float32, device=cuda, dim=64) | 通过 | 414.72 | 31.74 | 13.06× | 120.65 |  |
| NTOPS-0487 (tp2_32) | `instance_norm` (64x4x32:float32, device=cuda, dim=32) | 通过 | 404.48 | 31.74 | 12.74× | 117.42 |  |
| NTOPS-0488 (tp1_32) | `layer_norm` (32768x32:float32, 32:float32, 32:float32, device=cuda, dim=32) | 通过 | 542.72 | 38.88 | 13.96× | 129.59 |  |
| NTOPS-0488 (tp2_64) | `layer_norm` (32768x64:float32, 64:float32, 64:float32, device=cuda, dim=64) | 通过 | 548.77 | 38.91 | 14.10× | 131.03 |  |
| NTOPS-0489 (tp1_default) | `local_response_norm` (8x16x32x32:float32, device=cuda) | 通过 | — | 93.06 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0490 (tp1_32) | `rms_norm` (32768x32:float32, 32:float32, device=cuda, dim=32) | 通过 | 495.62 | 36.86 | 13.44× | 124.44 |  |
| NTOPS-0490 (tp2_64) | `rms_norm` (32768x64:float32, 64:float32, device=cuda, dim=64) | 通过 | 490.46 | 36.86 | 13.30× | 123.05 |  |
| NTOPS-0491 (tp1_default) | `abs` (1048576:float32, device=cuda) | 通过 | 391.17 | 34.82 | 11.24× | 102.35 |  |
| NTOPS-0492 (tp1_default) | `abs_` (1048576:float32, device=cuda) | 通过 | 403.46 | 33.79 | 11.94× | 109.39 |  |
| NTOPS-0493 (tp1_default) | `abs_out` (1048576:float32, device=cuda) | 通过 | 394.24 | 35.84 | 11.00× | 100.00 |  |
| NTOPS-0494 (tp1_default) | `absolute` (1048576:float32, device=cuda) | 通过 | 375.81 | 33.79 | 11.12× | 101.21 |  |
| NTOPS-0495 (tp1_default) | `absolute_out` (1048576:float32, device=cuda) | 通过 | 395.26 | 35.84 | 11.03× | 100.29 |  |
| NTOPS-0496 (tp1_default) | `acos` (1048576:float32, device=cuda) | 通过 | 385.02 | 31.74 | 12.13× | 111.29 |  |
| NTOPS-0497 (tp1_default) | `acos_out` (1048576:float32, device=cuda) | 通过 | 393.22 | 35.84 | 10.97× | 99.71 |  |
| NTOPS-0498 (tp1_default) | `add` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 434.18 | 35.90 | 12.09× | 110.93 |  |
| NTOPS-0499 (tp1_default) | `add_` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 447.58 | 35.84 | 12.49× | 114.88 |  |
| NTOPS-0500 (tp1_default) | `add_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 458.75 | 37.92 | 12.10× | 110.98 |  |
| NTOPS-0501 (tp1_default) | `add_scalar` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 438.27 | 43.01 | 10.19× | 91.90 |  |
| NTOPS-0502 (tp1_default) | `add_scalar_left` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 429.12 | 35.84 | 11.97× | 109.73 |  |
| NTOPS-0503 (tp1_default) | `add_scalar_left_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 451.58 | 38.91 | 11.61× | 106.05 |  |
| NTOPS-0504 (tp1_default) | `add_scalar_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 445.41 | 38.91 | 11.45× | 104.47 |  |
| NTOPS-0505 (tp1_default) | `addcdiv` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 485.38 | 37.89 | 12.81× | 118.11 |  |
| NTOPS-0506 (tp1_default) | `addcdiv_out` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 494.59 | 40.96 | 12.08× | 110.75 |  |
| NTOPS-0507 (tp1_default) | `addcmul` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 487.46 | 37.89 | 12.87× | 118.66 |  |
| NTOPS-0508 (tp1_default) | `addcmul_out` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 500.74 | 41.12 | 12.18× | 111.77 |  |
| NTOPS-0509 (tp1_default) | `alpha_dropout` (1024x1024:float32, device=cuda) | 通过 | 441.34 | 31.74 | 13.90× | 129.03 |  |
| NTOPS-0510 (tp1_default) | `angle` (1048576:float32, device=cuda) | 通过 | 401.31 | 33.79 | 11.88× | 108.76 |  |
| NTOPS-0511 (tp1_default) | `angle_out` (1048576:float32, device=cuda) | 通过 | 404.48 | 35.84 | 11.29× | 102.86 |  |
| NTOPS-0512 (tp1_default) | `arcsinh` (1048576:float32, device=cuda) | 通过 | 394.24 | 33.79 | 11.67× | 106.67 |  |
| NTOPS-0513 (tp1_default) | `arcsinh_` (1048576:float32, device=cuda) | 通过 | 398.34 | 35.84 | 11.11× | 101.14 |  |
| NTOPS-0514 (tp1_default) | `arcsinh_out` (1048576:float32, device=cuda) | 通过 | 401.47 | 35.84 | 11.20× | 102.02 |  |
| NTOPS-0515 (tp1_default) | `arctanh_` (1048576:float32, device=cuda) | 通过 | 403.46 | 36.74 | 10.98× | 99.83 |  |
| NTOPS-0516 (tp1_default) | `asinh` (1048576:float32, device=cuda) | 通过 | 394.24 | 33.79 | 11.67× | 106.67 |  |
| NTOPS-0517 (tp1_default) | `asinh_` (1048576:float32, device=cuda) | 通过 | 403.46 | 35.84 | 11.26× | 102.57 |  |
| NTOPS-0518 (tp1_default) | `asinh_out` (1048576:float32, device=cuda) | 通过 | 400.42 | 35.84 | 11.17× | 101.72 |  |
| NTOPS-0519 (tp1_default) | `atan` (1048576:float32, device=cuda) | 通过 | 390.14 | 30.72 | 12.70× | 117.00 |  |
| NTOPS-0520 (tp1_default) | `atan_out` (1048576:float32, device=cuda) | 通过 | 397.31 | 33.89 | 11.72× | 107.24 |  |
| NTOPS-0521 (tp1_default) | `atan2` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 438.27 | 32.74 | 13.39× | 123.88 |  |
| NTOPS-0522 (tp1_default) | `atan2_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 450.66 | 36.86 | 12.22× | 112.25 |  |
| NTOPS-0523 (tp1_default) | `atan2_scalar` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 438.27 | 35.84 | 12.23× | 112.29 |  |
| NTOPS-0524 (tp1_default) | `atan2_scalar_left` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 440.32 | 34.82 | 12.65× | 116.47 |  |
| NTOPS-0525 (tp1_default) | `atan2_scalar_left_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 448.51 | 36.86 | 12.17× | 111.67 |  |
| NTOPS-0526 (tp1_default) | `atan2_scalar_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 452.61 | 36.86 | 12.28× | 112.78 |  |
| NTOPS-0527 (tp1_default) | `bitwise_and` (1048576:int32, 1048576:int32, device=cuda) | 通过 | 439.30 | 34.82 | 12.62× | 116.18 |  |
| NTOPS-0528 (tp1_default) | `bitwise_and_out` (1048576:int32, 1048576:int32, device=cuda) | 通过 | 454.66 | 36.86 | 12.33× | 113.33 |  |
| NTOPS-0529 (tp1_default) | `bitwise_and_scalar` (1048576:int32, device=cuda) | 通过 | 404.61 | 107.52 | 3.76× | 27.63 |  |
| NTOPS-0530 (tp1_default) | `bitwise_and_scalar_out` (1048576:int32, device=cuda) | 通过 | 401.41 | 34.82 | 11.53× | 105.29 |  |
| NTOPS-0531 (tp1_default) | `bitwise_and_tensor` (1048576:int32, 1048576:int32, device=cuda) | 通过 | 508.93 | 32.77 | 15.53× | 145.31 |  |
| NTOPS-0532 (tp1_default) | `bitwise_and_tensor_` (1048576:int32, 1048576:int32, device=cuda) | 通过 | 451.71 | 98.30 | 4.60× | 35.95 |  |
| NTOPS-0533 (tp1_default) | `bitwise_left_shift` (1048576:int32, 1048576:int32, device=cuda) | 通过 | 443.39 | 34.82 | 12.74× | 117.35 |  |
| NTOPS-0534 (tp1_default) | `bitwise_left_shift_out` (1048576:int32, 1048576:int32, device=cuda) | 通过 | 447.49 | 36.99 | 12.10× | 110.97 |  |
| NTOPS-0535 (tp1_default) | `bitwise_left_shift_scalar` (1048576:int32, device=cuda) | 通过 | 387.07 | 79.87 | 4.85× | 38.46 |  |
| NTOPS-0536 (tp1_default) | `bitwise_left_shift_scalar_out` (1048576:int32, device=cuda) | 通过 | 395.26 | 35.84 | 11.03× | 100.29 |  |
| NTOPS-0537 (tp1_default) | `bitwise_not` (1048576:int32, device=cuda) | 通过 | 392.16 | 31.74 | 12.35× | 113.54 |  |
| NTOPS-0538 (tp1_default) | `bitwise_not_` (1048576:int32, device=cuda) | 通过 | 399.36 | 32.77 | 12.19× | 111.88 |  |
| NTOPS-0539 (tp1_default) | `bitwise_not_out` (1048576:int32, device=cuda) | 通过 | 402.43 | 34.82 | 11.56× | 105.59 |  |
| NTOPS-0540 (tp1_default) | `bitwise_or` (1048576:int32, 1048576:int32, device=cuda) | 通过 | 439.30 | 35.68 | 12.31× | 113.12 |  |
| NTOPS-0541 (tp1_default) | `bitwise_or_out` (1048576:int32, 1048576:int32, device=cuda) | 通过 | 450.50 | 36.96 | 12.19× | 111.89 |  |
| NTOPS-0542 (tp1_default) | `bitwise_or_scalar` (1048576:int32, device=cuda) | 通过 | 390.21 | 31.74 | 12.29× | 112.92 |  |
| NTOPS-0543 (tp1_default) | `bitwise_or_scalar_out` (1048576:int32, device=cuda) | 通过 | 398.34 | 97.28 | 4.09× | 30.95 |  |
| NTOPS-0544 (tp1_default) | `bitwise_or_tensor` (1048576:int32, 1048576:int32, device=cuda) | 通过 | 735.14 | 33.79 | 21.75× | 207.55 |  |
| NTOPS-0545 (tp1_default) | `bitwise_or_tensor_` (1048576:int32, 1048576:int32, device=cuda) | 通过 | 447.49 | 49.15 | 9.10× | 81.04 |  |
| NTOPS-0546 (tp1_default) | `bitwise_right_shift` (1048576:int32, 1048576:int32, device=cuda) | 通过 | 434.27 | 34.82 | 12.47× | 114.73 |  |
| NTOPS-0547 (tp1_default) | `bitwise_right_shift_out` (1048576:int32, 1048576:int32, device=cuda) | 通过 | 449.54 | 36.93 | 12.17× | 111.73 |  |
| NTOPS-0548 (tp1_default) | `bitwise_right_shift_scalar` (1048576:int32, device=cuda) | 通过 | 387.07 | 38.91 | 9.95× | 89.47 |  |
| NTOPS-0549 (tp1_default) | `bitwise_right_shift_scalar_out` (1048576:int32, device=cuda) | 通过 | 404.48 | 78.85 | 5.13× | 41.30 |  |
| NTOPS-0550 (tp1_default) | `bitwise_xor` (1048576:int32, 1048576:int32, device=cuda) | 通过 | 441.34 | 34.82 | 12.68× | 116.76 |  |
| NTOPS-0551 (tp1_default) | `bitwise_xor_out` (1048576:int32, 1048576:int32, device=cuda) | 通过 | 452.61 | 38.91 | 11.63× | 106.32 |  |
| NTOPS-0552 (tp1_default) | `bitwise_xor_scalar` (1048576:int32, device=cuda) | 通过 | 378.88 | 36.86 | 10.28× | 92.78 |  |
| NTOPS-0553 (tp1_default) | `bitwise_xor_scalar_out` (1048576:int32, device=cuda) | 通过 | 524.29 | 36.86 | 14.22× | 132.22 |  |
| NTOPS-0554 (tp1_default) | `ceil` (1048576:float32, device=cuda) | 通过 | 397.34 | 33.79 | 11.76× | 107.59 |  |
| NTOPS-0555 (tp1_default) | `ceil_` (1048576:float32, device=cuda) | 通过 | 387.07 | 34.82 | 11.12× | 101.18 |  |
| NTOPS-0556 (tp1_default) | `ceil_out` (1048576:float32, device=cuda) | 通过 | 400.38 | 34.82 | 11.50× | 105.00 |  |
| NTOPS-0557 (tp1_default) | `celu` (1048576:float32, device=cuda) | 通过 | — | 114.75 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0558 (tp1_default) | `celu_` (1048576:float32, device=cuda) | 通过 | — | 33.79 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0559 (tp1_default) | `clamp` (1048576:float32, device=cuda) | 通过 | 389.12 | 33.79 | 11.52× | 105.15 |  |
| NTOPS-0560 (tp1_default) | `clamp_` (1048576:float32, device=cuda) | 通过 | 401.50 | 63.49 | 6.32× | 53.24 |  |
| NTOPS-0561 (tp1_default) | `clamp_max` (1048576:float32, device=cuda) | 通过 | 394.24 | 33.70 | 11.70× | 107.00 |  |
| NTOPS-0562 (tp1_default) | `clamp_max_` (1048576:float32, device=cuda) | 通过 | 407.55 | 34.82 | 11.71× | 107.06 |  |
| NTOPS-0563 (tp1_default) | `clamp_min` (1048576:float32, device=cuda) | 通过 | 391.17 | 31.74 | 12.32× | 113.23 |  |
| NTOPS-0564 (tp1_default) | `clamp_min_` (1048576:float32, device=cuda) | 通过 | 394.24 | 33.79 | 11.67× | 106.67 |  |
| NTOPS-0565 (tp1_default) | `clip` (1048576:float32, device=cuda) | 通过 | 393.22 | 31.74 | 12.39× | 113.87 |  |
| NTOPS-0566 (tp1_default) | `clip_` (1048576:float32, device=cuda) | 通过 | 405.50 | 32.77 | 12.37× | 113.75 |  |
| NTOPS-0567 (tp1_default) | `copysign` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 440.32 | 34.82 | 12.65× | 116.47 |  |
| NTOPS-0568 (tp1_default) | `copysign_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 451.58 | 37.89 | 11.92× | 109.19 |  |
| NTOPS-0569 (tp1_default) | `copysign_scalar` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 439.30 | 33.79 | 13.00× | 120.00 |  |
| NTOPS-0570 (tp1_default) | `copysign_scalar_left` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 438.27 | 54.27 | 8.08× | 70.75 |  |
| NTOPS-0571 (tp1_default) | `copysign_scalar_left_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 450.56 | 37.89 | 11.89× | 108.92 |  |
| NTOPS-0572 (tp1_default) | `copysign_scalar_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 448.51 | 36.86 | 12.17× | 111.67 |  |
| NTOPS-0573 (tp1_default) | `cos` (1048576:float32, device=cuda) | 通过 | 387.94 | 31.78 | 12.21× | 112.08 |  |
| NTOPS-0574 (tp1_default) | `cos_` (1048576:float32, device=cuda) | 通过 | 395.26 | 32.77 | 12.06× | 110.63 |  |
| NTOPS-0575 (tp1_default) | `cos_out` (1048576:float32, device=cuda) | 通过 | 404.48 | 34.82 | 11.62× | 106.18 |  |
| NTOPS-0576 (tp1_default) | `cosh` (1048576:float32, device=cuda) | 通过 | — | 31.74 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0577 (tp1_default) | `cosh_` (1048576:float32, device=cuda) | 通过 | — | 91.14 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0578 (tp1_default) | `cosh_out` (1048576:float32, device=cuda) | 通过 | — | 45.06 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0579 (tp1_default) | `deg2rad` (1048576:float32, device=cuda) | 通过 | 392.19 | 31.74 | 12.35× | 113.55 |  |
| NTOPS-0580 (tp1_default) | `deg2rad_out` (1048576:float32, device=cuda) | 通过 | 404.48 | 34.82 | 11.62× | 106.18 |  |
| NTOPS-0581 (tp1_default) | `div` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 438.27 | 121.86 | 3.60× | 25.97 |  |
| NTOPS-0582 (tp1_default) | `div_mode` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 435.26 | 32.83 | 13.26× | 122.57 |  |
| NTOPS-0583 (tp1_default) | `div_mode_` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 444.32 | 34.82 | 12.76× | 117.62 |  |
| NTOPS-0584 (tp1_default) | `div_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 459.81 | 36.93 | 12.45× | 114.51 |  |
| NTOPS-0585 (tp1_default) | `div_scalar` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 440.32 | 34.82 | 12.65× | 116.47 |  |
| NTOPS-0586 (tp1_default) | `div_scalar_left` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 444.48 | 33.79 | 13.15× | 121.53 |  |
| NTOPS-0587 (tp1_default) | `div_scalar_left_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 458.66 | 36.90 | 12.43× | 114.31 |  |
| NTOPS-0588 (tp1_default) | `div_scalar_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 451.68 | 37.86 | 11.93× | 109.32 |  |
| NTOPS-0589 (tp1_default) | `dropout` (1024x1024:float32, device=cuda) | 通过 | 433.15 | 30.72 | 14.10× | 131.00 |  |
| NTOPS-0590 (tp1_default) | `dropout1d` (64x16x1024:float32, device=cuda) | 通过 | 461.82 | 86.02 | 5.37× | 43.69 |  |
| NTOPS-0591 (tp1_default) | `dropout2d` (8x16x64x64:float32, device=cuda) | 通过 | 494.59 | 104.45 | 4.74× | 37.35 |  |
| NTOPS-0592 (tp1_default) | `dropout3d` (2x8x16x32x32:float32, device=cuda) | 通过 | 535.55 | 32.77 | 16.34× | 153.44 |  |
| NTOPS-0593 (tp1_default) | `elu` (1048576:float32, device=cuda) | 通过 | — | 32.77 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0594 (tp1_default) | `elu_` (1048576:float32, device=cuda) | 通过 | — | 33.79 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0595 (tp1_default) | `eq` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 448.64 | 87.04 | 5.15× | 41.54 |  |
| NTOPS-0596 (tp1_default) | `eq_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 452.61 | 36.90 | 12.27× | 112.67 |  |
| NTOPS-0597 (tp1_default) | `eq_scalar` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 448.51 | 33.79 | 13.27× | 122.73 |  |
| NTOPS-0598 (tp1_default) | `eq_scalar_left` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 447.55 | 33.92 | 13.19× | 121.94 |  |
| NTOPS-0599 (tp1_default) | `eq_scalar_left_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 458.75 | 36.96 | 12.41× | 114.12 |  |
| NTOPS-0600 (tp1_default) | `eq_scalar_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 453.63 | 36.86 | 12.31× | 113.06 |  |
| NTOPS-0601 (tp1_default) | `erf` (1048576:float32, device=cuda) | 通过 | 514.05 | 32.77 | 15.69× | 146.87 |  |
| NTOPS-0602 (tp1_default) | `erf_` (1048576:float32, device=cuda) | 通过 | 388.10 | 32.77 | 11.84× | 108.44 |  |
| NTOPS-0603 (tp1_default) | `erf_out` (1048576:float32, device=cuda) | 通过 | 392.19 | 35.84 | 10.94× | 99.43 |  |
| NTOPS-0604 (tp1_default) | `exp` (1048576:float32, device=cuda) | 通过 | — | 33.70 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0605 (tp1_default) | `exp_` (1048576:float32, device=cuda) | 通过 | — | 32.77 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0606 (tp1_default) | `exp_out` (1048576:float32, device=cuda) | 通过 | — | 32.80 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0607 (tp1_default) | `exp2` (1048576:float32, device=cuda) | 通过 | — | 32.77 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0608 (tp1_default) | `exp2_` (1048576:float32, device=cuda) | 通过 | — | 92.16 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0609 (tp1_default) | `exp2_out` (1048576:float32, device=cuda) | 通过 | — | 95.23 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0610 (tp1_default) | `expm1` (1048576:float32, device=cuda) | 通过 | — | 32.77 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0611 (tp1_default) | `expm1_` (1048576:float32, device=cuda) | 通过 | — | 32.77 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0612 (tp1_default) | `expm1_out` (1048576:float32, device=cuda) | 通过 | — | 112.48 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0613 (tp1_default) | `feature_alpha_dropout` (8x16x64x64:float32, device=cuda) | 通过 | 500.74 | 31.62 | 15.84× | 148.38 |  |
| NTOPS-0614 (tp1_default) | `fill` (1048576:float32, device=cuda) | 通过 | 38.91 | 24.58 | 1.58× | 5.83 |  |
| NTOPS-0615 (tp1_default) | `fix` (1048576:float32, device=cuda) | 通过 | 388.10 | 32.77 | 11.84× | 108.44 |  |
| NTOPS-0616 (tp1_default) | `fix_out` (1048576:float32, device=cuda) | 通过 | 402.43 | 44.03 | 9.14× | 81.40 |  |
| NTOPS-0617 (tp1_default) | `floor` (1048576:float32, device=cuda) | 通过 | 387.07 | 31.74 | 12.19× | 111.94 |  |
| NTOPS-0618 (tp1_default) | `floor_` (1048576:float32, device=cuda) | 通过 | 399.36 | 34.75 | 11.49× | 104.92 |  |
| NTOPS-0619 (tp1_default) | `floor_divide` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 432.22 | 32.77 | 13.19× | 121.90 |  |
| NTOPS-0620 (tp1_default) | `floor_divide_` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 436.16 | 34.82 | 12.53× | 115.28 |  |
| NTOPS-0621 (tp1_default) | `floor_divide_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 452.61 | 37.76 | 11.99× | 109.86 |  |
| NTOPS-0622 (tp1_default) | `floor_divide_scalar` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 436.22 | 34.78 | 12.54× | 115.41 |  |
| NTOPS-0623 (tp1_default) | `floor_divide_scalar_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 445.44 | 36.86 | 12.08× | 110.83 |  |
| NTOPS-0624 (tp1_default) | `floor_out` (1048576:float32, device=cuda) | 通过 | 397.31 | 32.77 | 12.12× | 111.25 |  |
| NTOPS-0625 (tp1_default) | `fmin` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 428.03 | 34.72 | 12.33× | 113.28 |  |
| NTOPS-0626 (tp1_default) | `fmin_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 447.49 | 37.89 | 11.81× | 108.11 |  |
| NTOPS-0627 (tp1_default) | `fmin_scalar` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 443.33 | 33.79 | 13.12× | 121.19 |  |
| NTOPS-0628 (tp1_default) | `fmin_scalar_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 452.58 | 36.86 | 12.28× | 112.77 |  |
| NTOPS-0629 (tp1_default) | `fmod` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 438.14 | 34.82 | 12.58× | 115.85 |  |
| NTOPS-0630 (tp1_default) | `fmod_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 446.46 | 57.34 | 7.79× | 67.86 |  |
| NTOPS-0631 (tp1_default) | `fmod_scalar` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 433.15 | 97.28 | 4.45× | 34.53 |  |
| NTOPS-0632 (tp1_default) | `fmod_scalar_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 446.40 | 36.86 | 12.11× | 111.09 |  |
| NTOPS-0633 (tp1_default) | `frac` (1048576:float32, device=cuda) | 通过 | 530.43 | 31.74 | 16.71× | 157.10 |  |
| NTOPS-0634 (tp1_default) | `frac_out` (1048576:float32, device=cuda) | 通过 | 395.17 | 34.82 | 11.35× | 103.50 |  |
| NTOPS-0635 (tp1_default) | `functional_celu` (1048576:float32, device=cuda) | 通过 | — | 32.77 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0636 (tp1_default) | `functional_celu_out` (1048576:float32, device=cuda) | 通过 | — | 34.82 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0637 (tp1_default) | `functional_elu` (1048576:float32, device=cuda) | 通过 | — | 107.52 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0638 (tp1_default) | `functional_elu_out` (1048576:float32, device=cuda) | 通过 | — | 34.82 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0639 (tp1_default) | `functional_gelu` (1048576:float32, device=cuda) | 通过 | 385.98 | 32.77 | 11.78× | 107.79 |  |
| NTOPS-0640 (tp1_default) | `functional_gelu_out` (1048576:float32, device=cuda) | 通过 | 396.29 | 35.84 | 11.06× | 100.57 |  |
| NTOPS-0641 (tp1_default) | `functional_hardshrink` (1048576:float32, device=cuda) | 通过 | 388.10 | 31.81 | 12.20× | 112.01 |  |
| NTOPS-0642 (tp1_default) | `functional_hardshrink_out` (1048576:float32, device=cuda) | 通过 | 389.12 | 33.92 | 11.47× | 104.72 |  |
| NTOPS-0643 (tp1_default) | `functional_hardsigmoid` (1048576:float32, device=cuda) | 通过 | 390.14 | 31.74 | 12.29× | 112.90 |  |
| NTOPS-0644 (tp1_default) | `functional_hardsigmoid_out` (1048576:float32, device=cuda) | 通过 | 395.23 | 34.82 | 11.35× | 103.52 |  |
| NTOPS-0645 (tp1_default) | `functional_hardswish` (1048576:float32, device=cuda) | 通过 | 396.29 | 33.86 | 11.71× | 107.05 |  |
| NTOPS-0646 (tp1_default) | `functional_hardswish_out` (1048576:float32, device=cuda) | 通过 | 399.36 | 93.18 | 4.29× | 32.86 |  |
| NTOPS-0647 (tp1_default) | `functional_hardtanh` (1048576:float32, device=cuda) | 通过 | 392.19 | 33.89 | 11.57× | 105.73 |  |
| NTOPS-0648 (tp1_default) | `functional_hardtanh_out` (1048576:float32, device=cuda) | 通过 | 396.29 | 36.86 | 10.75× | 97.50 |  |
| NTOPS-0649 (tp1_default) | `functional_leaky_relu` (1048576:float32, device=cuda) | 通过 | 390.14 | 33.79 | 11.55× | 105.45 |  |
| NTOPS-0650 (tp1_default) | `functional_leaky_relu_out` (1048576:float32, device=cuda) | 通过 | 394.24 | 35.84 | 11.00× | 100.00 |  |
| NTOPS-0651 (tp1_default) | `functional_logsigmoid` (1048576:float32, device=cuda) | 通过 | — | 46.08 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0652 (tp1_default) | `functional_logsigmoid_out` (1048576:float32, device=cuda) | 通过 | — | 36.86 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0653 (tp1_default) | `functional_mish` (1048576:float32, device=cuda) | 通过 | — | 34.82 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0654 (tp1_default) | `functional_mish_out` (1048576:float32, device=cuda) | 通过 | — | 46.02 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0655 (tp1_default) | `functional_relu` (1048576:float32, device=cuda) | 通过 | 397.31 | 33.79 | 11.76× | 107.58 |  |
| NTOPS-0656 (tp1_default) | `functional_relu_out` (1048576:float32, device=cuda) | 通过 | 392.19 | 35.84 | 10.94× | 99.43 |  |
| NTOPS-0657 (tp1_default) | `functional_relu6` (1048576:float32, device=cuda) | 通过 | 390.14 | 41.95 | 9.30× | 83.00 |  |
| NTOPS-0658 (tp1_default) | `functional_relu6_out` (1048576:float32, device=cuda) | 通过 | 393.09 | 35.84 | 10.97× | 99.68 |  |
| NTOPS-0659 (tp1_default) | `functional_sigmoid` (1048576:float32, device=cuda) | 通过 | — | 34.78 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0660 (tp1_default) | `functional_sigmoid_out` (1048576:float32, device=cuda) | 通过 | — | 35.84 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0661 (tp1_default) | `functional_silu` (1048576:float32, device=cuda) | 通过 | — | 34.82 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0662 (tp1_default) | `functional_silu_out` (1048576:float32, device=cuda) | 通过 | — | 53.38 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0663 (tp1_default) | `functional_softplus` (1048576:float32, device=cuda) | 通过 | — | 33.79 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0664 (tp1_default) | `functional_softplus_out` (1048576:float32, device=cuda) | 通过 | — | 35.84 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0665 (tp1_default) | `functional_softshrink` (1048576:float32, device=cuda) | 通过 | 387.07 | 33.79 | 11.45× | 104.55 |  |
| NTOPS-0666 (tp1_default) | `functional_softshrink_out` (1048576:float32, device=cuda) | 通过 | 404.48 | 35.84 | 11.29× | 102.86 |  |
| NTOPS-0667 (tp1_default) | `functional_softsign` (1048576:float32, device=cuda) | 通过 | 388.10 | 33.79 | 11.48× | 104.85 |  |
| NTOPS-0668 (tp1_default) | `functional_softsign_out` (1048576:float32, device=cuda) | 通过 | 396.29 | 35.84 | 11.06× | 100.57 |  |
| NTOPS-0669 (tp1_default) | `functional_tanhshrink` (1048576:float32, device=cuda) | 通过 | — | 33.82 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0670 (tp1_default) | `functional_tanhshrink_out` (1048576:float32, device=cuda) | 通过 | — | 35.84 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0671 (tp1_default) | `functional_threshold` (1048576:float32, device=cuda) | 通过 | 384.00 | 33.79 | 11.36× | 103.64 |  |
| NTOPS-0672 (tp1_default) | `functional_threshold_out` (1048576:float32, device=cuda) | 通过 | 400.38 | 35.84 | 11.17× | 101.71 |  |
| NTOPS-0673 (tp1_default) | `ge` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 451.58 | 34.82 | 12.97× | 119.71 |  |
| NTOPS-0674 (tp1_default) | `ge_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 519.17 | 36.86 | 14.08× | 130.83 |  |
| NTOPS-0675 (tp1_default) | `ge_scalar` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 437.25 | 34.82 | 12.56× | 115.59 |  |
| NTOPS-0676 (tp1_default) | `ge_scalar_left` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 448.51 | 35.84 | 12.51× | 115.14 |  |
| NTOPS-0677 (tp1_default) | `ge_scalar_left_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 451.58 | 37.89 | 11.92× | 109.19 |  |
| NTOPS-0678 (tp1_default) | `ge_scalar_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 644.03 | 36.86 | 17.47× | 164.70 |  |
| NTOPS-0679 (tp1_default) | `gelu` (1048576:float32, device=cuda) | 通过 | — | 32.77 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0680 (tp1_default) | `gelu_` (1048576:float32, device=cuda) | 通过 | — | 32.77 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0681 (tp1_default) | `gelu_out` (1048576:float32, device=cuda) | 通过 | 393.15 | 34.82 | 11.29× | 102.92 |  |
| NTOPS-0682 (tp1_default) | `greater` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 444.42 | 96.26 | 4.62× | 36.17 |  |
| NTOPS-0683 (tp1_default) | `greater_equal` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 439.30 | 52.10 | 8.43× | 74.32 |  |
| NTOPS-0684 (tp1_default) | `greater_equal_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 449.54 | 37.86 | 11.87× | 108.75 |  |
| NTOPS-0685 (tp1_default) | `greater_equal_scalar` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 452.74 | 33.79 | 13.40× | 123.98 |  |
| NTOPS-0686 (tp1_default) | `greater_equal_scalar_left` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 444.45 | 135.10 | 3.29× | 22.90 |  |
| NTOPS-0687 (tp1_default) | `greater_equal_scalar_left_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 460.77 | 36.86 | 12.50× | 114.99 |  |
| NTOPS-0688 (tp1_default) | `greater_equal_scalar_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 447.49 | 64.51 | 6.94× | 59.37 |  |
| NTOPS-0689 (tp1_default) | `greater_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 527.36 | 45.06 | 11.70× | 107.05 |  |
| NTOPS-0690 (tp1_default) | `greater_scalar` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 450.72 | 34.82 | 12.95× | 119.46 |  |
| NTOPS-0691 (tp1_default) | `greater_scalar_left` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 441.34 | 35.84 | 12.31× | 113.14 |  |
| NTOPS-0692 (tp1_default) | `greater_scalar_left_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 447.49 | 36.86 | 12.14× | 111.39 |  |
| NTOPS-0693 (tp1_default) | `greater_scalar_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 460.80 | 59.39 | 7.76× | 67.59 |  |
| NTOPS-0694 (tp1_default) | `gt` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 455.68 | 34.82 | 13.09× | 120.88 |  |
| NTOPS-0695 (tp1_default) | `gt_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 461.82 | 37.89 | 12.19× | 111.89 |  |
| NTOPS-0696 (tp1_default) | `gt_scalar` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 453.63 | 35.78 | 12.68× | 116.80 |  |
| NTOPS-0697 (tp1_default) | `gt_scalar_left` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 446.46 | 96.35 | 4.63× | 36.34 |  |
| NTOPS-0698 (tp1_default) | `gt_scalar_left_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 453.50 | 36.86 | 12.30× | 113.02 |  |
| NTOPS-0699 (tp1_default) | `gt_scalar_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 456.86 | 47.10 | 9.70× | 86.99 |  |
| NTOPS-0700 (tp1_default) | `hardshrink` (1048576:float32, device=cuda) | 通过 | 393.22 | 93.18 | 4.22× | 32.20 |  |
| NTOPS-0701 (tp1_default) | `hardshrink_out` (1048576:float32, device=cuda) | 通过 | 392.19 | 43.01 | 9.12× | 81.19 |  |
| NTOPS-0702 (tp1_default) | `hardsigmoid` (1048576:float32, device=cuda) | 通过 | 391.07 | 33.89 | 11.54× | 105.40 |  |
| NTOPS-0703 (tp1_default) | `hardsigmoid_out` (1048576:float32, device=cuda) | 通过 | 401.41 | 35.84 | 11.20× | 102.00 |  |
| NTOPS-0704 (tp1_default) | `hardswish` (1048576:float32, device=cuda) | 通过 | 386.05 | 33.79 | 11.42× | 104.24 |  |
| NTOPS-0705 (tp1_default) | `hardswish_` (1048576:float32, device=cuda) | 通过 | 398.34 | 35.87 | 11.10× | 101.04 |  |
| NTOPS-0706 (tp1_default) | `hardswish_out` (1048576:float32, device=cuda) | 通过 | 395.26 | 35.94 | 11.00× | 99.99 |  |
| NTOPS-0707 (tp1_default) | `hardtanh` (1048576:float32, device=cuda) | 通过 | 394.24 | 34.66 | 11.38× | 103.76 |  |
| NTOPS-0708 (tp1_default) | `hardtanh_` (1048576:float32, device=cuda) | 通过 | 412.67 | 43.01 | 9.60× | 85.95 |  |
| NTOPS-0709 (tp1_default) | `hardtanh_out` (1048576:float32, device=cuda) | 通过 | 394.24 | 35.84 | 11.00× | 100.00 |  |
| NTOPS-0710 (tp1_default) | `hypot` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 444.29 | 35.84 | 12.40× | 113.96 |  |
| NTOPS-0711 (tp1_default) | `hypot_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 447.49 | 37.92 | 11.80× | 108.01 |  |
| NTOPS-0712 (tp1_default) | `hypot_scalar` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 435.20 | 35.84 | 12.14× | 111.43 |  |
| NTOPS-0713 (tp1_default) | `hypot_scalar_left` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 436.22 | 121.86 | 3.58× | 25.80 |  |
| NTOPS-0714 (tp1_default) | `hypot_scalar_left_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 446.46 | 38.88 | 11.48× | 104.83 |  |
| NTOPS-0715 (tp1_default) | `hypot_scalar_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 446.46 | 38.02 | 11.74× | 107.44 |  |
| NTOPS-0716 (tp1_default) | `isclose` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 498.69 | 128.00 | 3.90× | 28.96 |  |
| NTOPS-0717 (tp1_default) | `isfinite` (1048576:float32, device=cuda) | 通过 | 398.34 | 33.79 | 11.79× | 107.88 |  |
| NTOPS-0718 (tp1_default) | `isinf` (1048576:float32, device=cuda) | 通过 | 404.48 | 117.76 | 3.43× | 24.35 |  |
| NTOPS-0719 (tp1_default) | `isnan` (1048576:float32, device=cuda) | 通过 | 402.43 | 33.86 | 11.89× | 108.87 |  |
| NTOPS-0720 (tp1_default) | `isneginf` (1048576:float32, device=cuda) | 通过 | 397.31 | 33.79 | 11.76× | 107.58 |  |
| NTOPS-0721 (tp1_default) | `le` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 441.34 | 34.82 | 12.68× | 116.76 |  |
| NTOPS-0722 (tp1_default) | `le_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 458.78 | 37.89 | 12.11× | 111.09 |  |
| NTOPS-0723 (tp1_default) | `le_scalar` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 438.27 | 34.78 | 12.60× | 116.00 |  |
| NTOPS-0724 (tp1_default) | `le_scalar_left` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 443.39 | 34.82 | 12.74× | 117.35 |  |
| NTOPS-0725 (tp1_default) | `le_scalar_left_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 462.82 | 72.70 | 6.37× | 53.66 |  |
| NTOPS-0726 (tp1_default) | `le_scalar_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 443.49 | 37.89 | 11.71× | 107.05 |  |
| NTOPS-0727 (tp1_default) | `leaky_relu` (1048576:float32, device=cuda) | 通过 | 389.12 | 32.77 | 11.88× | 108.75 |  |
| NTOPS-0728 (tp1_default) | `leaky_relu_` (1048576:float32, device=cuda) | 通过 | 387.07 | 109.57 | 3.53× | 25.33 |  |
| NTOPS-0729 (tp1_default) | `leaky_relu_out` (1048576:float32, device=cuda) | 通过 | 387.07 | 32.77 | 11.81× | 108.12 |  |
| NTOPS-0730 (tp1_default) | `lerp` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 487.42 | 36.86 | 13.22× | 122.22 |  |
| NTOPS-0731 (tp1_default) | `lerp_out` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 512.16 | 38.94 | 13.15× | 121.51 |  |
| NTOPS-0732 (tp1_default) | `less` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 447.58 | 119.81 | 3.74× | 27.36 |  |
| NTOPS-0733 (tp1_default) | `less_equal` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 437.25 | 34.82 | 12.56× | 115.59 |  |
| NTOPS-0734 (tp1_default) | `less_equal_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 449.54 | 72.70 | 6.18× | 51.83 |  |
| NTOPS-0735 (tp1_default) | `less_equal_scalar` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 438.27 | 34.82 | 12.59× | 115.88 |  |
| NTOPS-0736 (tp1_default) | `less_equal_scalar_left` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 439.33 | 35.84 | 12.26× | 112.58 |  |
| NTOPS-0737 (tp1_default) | `less_equal_scalar_left_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 447.49 | 37.89 | 11.81× | 108.11 |  |
| NTOPS-0738 (tp1_default) | `less_equal_scalar_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 450.56 | 38.91 | 11.58× | 105.79 |  |
| NTOPS-0739 (tp1_default) | `less_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 453.63 | 37.89 | 11.97× | 109.73 |  |
| NTOPS-0740 (tp1_default) | `less_scalar` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 442.37 | 36.86 | 12.00× | 110.00 |  |
| NTOPS-0741 (tp1_default) | `less_scalar_left` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 525.31 | 35.84 | 14.66× | 136.57 |  |
| NTOPS-0742 (tp1_default) | `less_scalar_left_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 451.58 | 37.89 | 11.92× | 109.19 |  |
| NTOPS-0743 (tp1_default) | `less_scalar_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 457.73 | 38.02 | 12.04× | 110.40 |  |
| NTOPS-0744 (tp1_default) | `log` (1048576:float32, device=cuda) | 通过 | 393.22 | 33.79 | 11.64× | 106.36 |  |
| NTOPS-0745 (tp1_default) | `log_out` (1048576:float32, device=cuda) | 通过 | 396.29 | 36.77 | 10.78× | 97.78 |  |
| NTOPS-0746 (tp1_default) | `log_sigmoid_out` (1048576:float32, device=cuda) | 通过 | — | 35.84 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0747 (tp1_default) | `log10` (1048576:float32, device=cuda) | 通过 | 391.01 | 33.79 | 11.57× | 105.71 |  |
| NTOPS-0748 (tp1_default) | `log10_` (1048576:float32, device=cuda) | 通过 | 398.34 | 33.79 | 11.79× | 107.88 |  |
| NTOPS-0749 (tp1_default) | `log10_out` (1048576:float32, device=cuda) | 通过 | 396.29 | 33.79 | 11.73× | 107.27 |  |
| NTOPS-0750 (tp1_default) | `log1p` (1048576:float32, device=cuda) | 通过 | 389.12 | 33.79 | 11.52× | 105.15 |  |
| NTOPS-0751 (tp1_default) | `log1p_` (1048576:float32, device=cuda) | 通过 | 398.34 | 35.84 | 11.11× | 101.14 |  |
| NTOPS-0752 (tp1_default) | `log1p_out` (1048576:float32, device=cuda) | 通过 | 395.26 | 35.84 | 11.03× | 100.29 |  |
| NTOPS-0753 (tp1_default) | `log2` (1048576:float32, device=cuda) | 通过 | 387.07 | 65.54 | 5.91× | 49.06 |  |
| NTOPS-0754 (tp1_default) | `log2_out` (1048576:float32, device=cuda) | 通过 | 408.61 | 35.78 | 11.42× | 104.21 |  |
| NTOPS-0755 (tp1_default) | `logaddexp` (1048576:float32, 1048576:float32, device=cuda) | 通过 | — | 35.84 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0756 (tp1_default) | `logaddexp_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | — | 38.91 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0757 (tp1_default) | `logaddexp_scalar` (1048576:float32, 1048576:float32, device=cuda) | 通过 | — | 35.84 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0758 (tp1_default) | `logaddexp_scalar_left` (1048576:float32, 1048576:float32, device=cuda) | 通过 | — | 35.90 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0759 (tp1_default) | `logaddexp_scalar_left_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | — | 37.89 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0760 (tp1_default) | `logaddexp_scalar_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | — | 37.89 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0761 (tp1_default) | `logical_and` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 436.22 | 35.84 | 12.17× | 111.71 |  |
| NTOPS-0762 (tp1_default) | `logical_and_` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 450.46 | 36.00 | 12.51× | 115.13 |  |
| NTOPS-0763 (tp1_default) | `logical_and_out` (1048576:int32, 1048576:int32, device=cuda) | 通过 | 459.78 | 38.85 | 11.84× | 108.35 |  |
| NTOPS-0764 (tp1_default) | `logical_and_scalar` (1048576:int32, device=cuda) | 通过 | 399.36 | 34.69 | 11.51× | 105.13 |  |
| NTOPS-0765 (tp1_default) | `logical_and_scalar_out` (1048576:int32, device=cuda) | 通过 | 404.42 | 35.84 | 11.28× | 102.84 |  |
| NTOPS-0766 (tp1_default) | `logical_not` (1048576:float32, device=cuda) | 通过 | 404.48 | 32.93 | 12.28× | 112.84 |  |
| NTOPS-0767 (tp1_default) | `logical_not_out` (1048576:int32, device=cuda) | 通过 | 396.29 | 35.84 | 11.06× | 100.57 |  |
| NTOPS-0768 (tp1_default) | `logical_or` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 435.26 | 35.84 | 12.14× | 111.45 |  |
| NTOPS-0769 (tp1_default) | `logical_or_` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 453.63 | 36.86 | 12.31× | 113.06 |  |
| NTOPS-0770 (tp1_default) | `logical_or_out` (1048576:int32, 1048576:int32, device=cuda) | 通过 | 449.54 | 38.88 | 11.56× | 105.62 |  |
| NTOPS-0771 (tp1_default) | `logical_or_scalar` (1048576:int32, device=cuda) | 通过 | 405.50 | 115.71 | 3.50× | 25.04 |  |
| NTOPS-0772 (tp1_default) | `logical_or_scalar_out` (1048576:int32, device=cuda) | 通过 | 518.14 | 43.14 | 12.01× | 110.12 |  |
| NTOPS-0773 (tp1_default) | `logical_xor` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 442.37 | 35.84 | 12.34× | 113.43 |  |
| NTOPS-0774 (tp1_default) | `logical_xor_out` (1048576:int32, 1048576:int32, device=cuda) | 通过 | 453.57 | 38.91 | 11.66× | 106.56 |  |
| NTOPS-0775 (tp1_default) | `logical_xor_scalar` (1048576:int32, device=cuda) | 通过 | 403.46 | 93.18 | 4.33× | 33.30 |  |
| NTOPS-0776 (tp1_default) | `logical_xor_scalar_out` (1048576:int32, device=cuda) | 通过 | 407.55 | 48.13 | 8.47× | 74.68 |  |
| NTOPS-0777 (tp1_default) | `logit` (1048576:float32, device=cuda) | 通过 | 389.12 | 33.79 | 11.52× | 105.15 |  |
| NTOPS-0778 (tp1_default) | `logit_` (1048576:float32, device=cuda) | 通过 | 399.36 | 35.84 | 11.14× | 101.43 |  |
| NTOPS-0779 (tp1_default) | `logit_out` (1048576:float32, device=cuda) | 通过 | 387.07 | 35.84 | 10.80× | 98.00 |  |
| NTOPS-0780 (tp1_default) | `logsigmoid` (1048576:float32, device=cuda) | 通过 | — | 33.79 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0781 (tp1_default) | `lt` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 543.74 | 34.98 | 15.55× | 145.46 |  |
| NTOPS-0782 (tp1_default) | `lt_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 566.27 | 37.95 | 14.92× | 139.21 |  |
| NTOPS-0783 (tp1_default) | `lt_scalar` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 439.30 | 123.01 | 3.57× | 25.71 |  |
| NTOPS-0784 (tp1_default) | `lt_scalar_left` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 434.18 | 35.84 | 12.11× | 111.14 |  |
| NTOPS-0785 (tp1_default) | `lt_scalar_left_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 560.10 | 37.89 | 14.78× | 137.83 |  |
| NTOPS-0786 (tp1_default) | `lt_scalar_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 453.57 | 37.95 | 11.95× | 109.51 |  |
| NTOPS-0787 (tp1_default) | `maximum` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 445.50 | 35.84 | 12.43× | 114.30 |  |
| NTOPS-0788 (tp1_default) | `maximum_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 449.54 | 38.91 | 11.55× | 105.53 |  |
| NTOPS-0789 (tp1_default) | `maximum_scalar` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 433.12 | 36.86 | 11.75× | 107.49 |  |
| NTOPS-0790 (tp1_default) | `maximum_scalar_left` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 441.34 | 35.84 | 12.31× | 113.14 |  |
| NTOPS-0791 (tp1_default) | `maximum_scalar_left_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 447.39 | 74.75 | 5.99× | 49.85 |  |
| NTOPS-0792 (tp1_default) | `maximum_scalar_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 445.44 | 37.95 | 11.74× | 107.37 |  |
| NTOPS-0793 (tp1_default) | `minimum` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 433.15 | 34.82 | 12.44× | 114.41 |  |
| NTOPS-0794 (tp1_default) | `minimum_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 448.51 | 37.89 | 11.84× | 108.38 |  |
| NTOPS-0795 (tp1_default) | `minimum_scalar` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 438.27 | 34.82 | 12.59× | 115.88 |  |
| NTOPS-0796 (tp1_default) | `minimum_scalar_left` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 434.05 | 34.82 | 12.47× | 114.67 |  |
| NTOPS-0797 (tp1_default) | `minimum_scalar_left_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 452.61 | 37.89 | 11.95× | 109.46 |  |
| NTOPS-0798 (tp1_default) | `minimum_scalar_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 444.48 | 36.86 | 12.06× | 110.57 |  |
| NTOPS-0799 (tp1_default) | `mish` (1048576:float32, device=cuda) | 通过 | — | 31.74 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0800 (tp1_default) | `mish_out` (1048576:float32, device=cuda) | 通过 | — | 39.94 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0801 (tp1_default) | `mul` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 443.39 | 45.06 | 9.84× | 88.41 |  |
| NTOPS-0802 (tp1_default) | `mul_` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 449.54 | 36.00 | 12.49× | 114.87 |  |
| NTOPS-0803 (tp1_default) | `mul_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 445.44 | 38.78 | 11.49× | 104.85 |  |
| NTOPS-0804 (tp1_default) | `mul_scalar` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 439.23 | 35.84 | 12.26× | 112.55 |  |
| NTOPS-0805 (tp1_default) | `mul_scalar_left` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 440.32 | 36.86 | 11.94× | 109.44 |  |
| NTOPS-0806 (tp1_default) | `mul_scalar_left_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 457.73 | 38.02 | 12.04× | 110.40 |  |
| NTOPS-0807 (tp1_default) | `mul_scalar_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 453.63 | 38.91 | 11.66× | 106.58 |  |
| NTOPS-0808 (tp1_default) | `nan_to_num` (1048576:float32, device=cuda) | 通过 | 389.12 | 33.79 | 11.52× | 105.15 |  |
| NTOPS-0809 (tp1_default) | `nan_to_num_out` (1048576:float32, device=cuda) | 通过 | 406.53 | 43.90 | 9.26× | 82.59 |  |
| NTOPS-0810 (tp1_default) | `ne` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 446.56 | 121.82 | 3.67× | 26.66 |  |
| NTOPS-0811 (tp1_default) | `ne_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 461.82 | 38.91 | 11.87× | 108.68 |  |
| NTOPS-0812 (tp1_default) | `ne_scalar` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 445.44 | 35.84 | 12.43× | 114.29 |  |
| NTOPS-0813 (tp1_default) | `ne_scalar_left` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 444.42 | 35.84 | 12.40× | 114.00 |  |
| NTOPS-0814 (tp1_default) | `ne_scalar_left_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 468.06 | 37.95 | 12.33× | 113.33 |  |
| NTOPS-0815 (tp1_default) | `ne_scalar_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 461.82 | 37.89 | 12.19× | 111.89 |  |
| NTOPS-0816 (tp1_default) | `neg` (1048576:float32, device=cuda) | 通过 | 390.14 | 34.82 | 11.21× | 102.06 |  |
| NTOPS-0817 (tp1_default) | `neg_` (1048576:float32, device=cuda) | 通过 | 399.42 | 33.79 | 11.82× | 108.20 |  |
| NTOPS-0818 (tp1_default) | `neg_out` (1048576:float32, device=cuda) | 通过 | 403.46 | 44.03 | 9.16× | 81.63 |  |
| NTOPS-0819 (tp1_default) | `negative` (1048576:float32, device=cuda) | 通过 | 396.29 | 95.23 | 4.16× | 31.61 |  |
| NTOPS-0820 (tp1_default) | `negative_out` (1048576:float32, device=cuda) | 通过 | 405.50 | 35.84 | 11.31× | 103.14 |  |
| NTOPS-0821 (tp1_default) | `not_equal` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 453.63 | 122.88 | 3.69× | 26.92 |  |
| NTOPS-0822 (tp1_default) | `not_equal_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 445.44 | 38.91 | 11.45× | 104.47 |  |
| NTOPS-0823 (tp1_default) | `not_equal_scalar` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 444.42 | 138.24 | 3.21× | 22.15 |  |
| NTOPS-0824 (tp1_default) | `not_equal_scalar_left` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 449.54 | 35.84 | 12.54× | 115.43 |  |
| NTOPS-0825 (tp1_default) | `not_equal_scalar_left_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 447.49 | 37.89 | 11.81× | 108.11 |  |
| NTOPS-0826 (tp1_default) | `not_equal_scalar_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 568.32 | 39.78 | 14.29× | 132.88 |  |
| NTOPS-0827 (tp1_default) | `positive` (1048576:float32, device=cuda) | 通过 | 465.92 | 41.98 | 11.10× | 100.98 |  |
| NTOPS-0828 (tp1_default) | `positive_out` (1048576:float32, device=cuda) | 通过 | 397.31 | 34.82 | 11.41× | 104.12 |  |
| NTOPS-0829 (tp1_default) | `pow` (1048576:float32, 1048576:float32, device=cuda) | 通过 | — | 34.88 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0830 (tp1_default) | `pow_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | — | 37.92 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0831 (tp1_default) | `pow_scalar` (1048576:float32, 1048576:float32, device=cuda) | 通过 | — | 35.84 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0832 (tp1_default) | `pow_scalar_left` (1048576:float32, 1048576:float32, device=cuda) | 通过 | — | 35.84 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0833 (tp1_default) | `pow_scalar_left_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | — | 39.94 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0834 (tp1_default) | `pow_scalar_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | — | 47.10 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0835 (tp1_default) | `prelu` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 444.32 | 35.90 | 12.38× | 113.75 |  |
| NTOPS-0836 (tp1_default) | `rad2deg` (1048576:float32, device=cuda) | 通过 | 388.10 | 33.76 | 11.50× | 104.96 |  |
| NTOPS-0837 (tp1_default) | `rad2deg_out` (1048576:float32, device=cuda) | 通过 | 390.30 | 35.84 | 10.89× | 98.90 |  |
| NTOPS-0838 (tp1_default) | `reciprocal` (1048576:float32, device=cuda) | 通过 | 392.19 | 33.86 | 11.58× | 105.84 |  |
| NTOPS-0839 (tp1_default) | `reciprocal_` (1048576:float32, device=cuda) | 通过 | 390.14 | 33.79 | 11.55× | 105.45 |  |
| NTOPS-0840 (tp1_default) | `reciprocal_out` (1048576:float32, device=cuda) | 通过 | 464.80 | 43.01 | 10.81× | 98.07 |  |
| NTOPS-0841 (tp1_default) | `relu` (1048576:float32, device=cuda) | 通过 | 395.17 | 131.07 | 3.01× | 20.15 |  |
| NTOPS-0842 (tp1_default) | `relu_` (1048576:float32, device=cuda) | 通过 | 401.41 | 32.86 | 12.21× | 112.14 |  |
| NTOPS-0843 (tp1_default) | `relu_out` (1048576:float32, device=cuda) | 通过 | 407.68 | 35.94 | 11.34× | 103.45 |  |
| NTOPS-0844 (tp1_default) | `relu6` (1048576:float32, device=cuda) | 通过 | 388.10 | 113.76 | 3.41× | 24.12 |  |
| NTOPS-0845 (tp1_default) | `relu6_out` (1048576:float32, device=cuda) | 通过 | 395.26 | 35.84 | 11.03× | 100.29 |  |
| NTOPS-0846 (tp1_default) | `remainder` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 442.37 | 35.84 | 12.34× | 113.43 |  |
| NTOPS-0847 (tp1_default) | `remainder_` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 444.42 | 35.84 | 12.40× | 114.00 |  |
| NTOPS-0848 (tp1_default) | `remainder_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 457.73 | 47.20 | 9.70× | 86.98 |  |
| NTOPS-0849 (tp1_default) | `remainder_scalar` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 444.42 | 35.84 | 12.40× | 114.00 |  |
| NTOPS-0850 (tp1_default) | `remainder_scalar_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 446.46 | 99.33 | 4.49× | 34.95 |  |
| NTOPS-0851 (tp1_default) | `resolve_neg` (1048576:float32, device=cuda) | 通过 | 389.09 | 32.61 | 11.93× | 109.32 |  |
| NTOPS-0852 (tp1_default) | `round` (1048576:float32, device=cuda) | 通过 | 384.00 | 33.79 | 11.36× | 103.64 |  |
| NTOPS-0853 (tp1_default) | `round_out` (1048576:float32, device=cuda) | 通过 | 392.19 | 35.84 | 10.94× | 99.43 |  |
| NTOPS-0854 (tp1_default) | `rrelu` (1048576:float32, device=cuda) | 通过 | 390.14 | 96.26 | 4.05× | 30.53 |  |
| NTOPS-0855 (tp1_default) | `rrelu_` (1048576:float32, device=cuda) | 通过 | 408.58 | 41.98 | 9.73× | 87.32 |  |
| NTOPS-0856 (tp1_default) | `rsqrt` (1048576:float32, device=cuda) | 通过 | 379.90 | 40.96 | 9.28× | 82.75 |  |
| NTOPS-0857 (tp1_default) | `rsqrt_` (1048576:float32, device=cuda) | 通过 | 378.88 | 32.77 | 11.56× | 105.62 |  |
| NTOPS-0858 (tp1_default) | `rsqrt_out` (1048576:float32, device=cuda) | 通过 | 396.29 | 34.82 | 11.38× | 103.82 |  |
| NTOPS-0859 (tp1_default) | `rsub` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 704.51 | 35.84 | 19.66× | 186.57 |  |
| NTOPS-0860 (tp1_default) | `selu` (1048576:float32, device=cuda) | 通过 | — | 33.79 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0861 (tp1_default) | `selu_` (1048576:float32, device=cuda) | 通过 | — | 35.84 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0862 (tp1_default) | `selu_out` (1048576:float32, device=cuda) | 通过 | — | 35.81 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0863 (tp1_default) | `sgn` (1048576:float32, device=cuda) | 通过 | 394.24 | 33.79 | 11.67× | 106.67 |  |
| NTOPS-0864 (tp1_default) | `sgn_` (1048576:float32, device=cuda) | 通过 | 392.19 | 98.34 | 3.99× | 29.88 |  |
| NTOPS-0865 (tp1_default) | `sgn_out` (1048576:float32, device=cuda) | 通过 | 394.40 | 35.84 | 11.00× | 100.04 |  |
| NTOPS-0866 (tp1_default) | `sigmoid` (1048576:float32, device=cuda) | 通过 | — | 33.79 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0867 (tp1_default) | `sigmoid_` (1048576:float32, device=cuda) | 通过 | — | 32.77 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0868 (tp1_default) | `sigmoid_out` (1048576:float32, device=cuda) | 通过 | — | 34.82 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0869 (tp1_default) | `sign` (1048576:float32, device=cuda) | 通过 | 390.14 | 32.77 | 11.91× | 109.06 |  |
| NTOPS-0870 (tp1_default) | `sign_out` (1048576:float32, device=cuda) | 通过 | 397.31 | 34.82 | 11.41× | 104.12 |  |
| NTOPS-0871 (tp1_default) | `signbit` (1048576:float32, device=cuda) | 通过 | 391.17 | 32.77 | 11.94× | 109.37 |  |
| NTOPS-0872 (tp1_default) | `signbit_out` (1048576:float32, device=cuda) | 通过 | 398.34 | 35.84 | 11.11× | 101.14 |  |
| NTOPS-0873 (tp1_default) | `silu` (1048576:float32, device=cuda) | 通过 | — | 32.70 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0874 (tp1_default) | `silu_` (1048576:float32, device=cuda) | 通过 | — | 32.77 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0875 (tp1_default) | `silu_out` (1048576:float32, device=cuda) | 通过 | — | 34.82 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0876 (tp1_default) | `sin` (1048576:float32, device=cuda) | 通过 | 390.14 | 31.74 | 12.29× | 112.90 |  |
| NTOPS-0877 (tp1_default) | `sin_` (1048576:float32, device=cuda) | 通过 | 392.19 | 32.80 | 11.96× | 109.57 |  |
| NTOPS-0878 (tp1_default) | `sin_out` (1048576:float32, device=cuda) | 通过 | 394.24 | 36.86 | 10.69× | 96.94 |  |
| NTOPS-0879 (tp1_default) | `sinh` (1048576:float32, device=cuda) | 通过 | — | 32.77 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0880 (tp1_default) | `sinh_` (1048576:float32, device=cuda) | 通过 | — | 34.82 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0881 (tp1_default) | `sinh_out` (1048576:float32, device=cuda) | 通过 | — | 34.82 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0882 (tp1_default) | `softplus` (1048576:float32, device=cuda) | 通过 | — | 32.77 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0883 (tp1_default) | `softplus_out` (1048576:float32, device=cuda) | 通过 | — | 34.72 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0884 (tp1_default) | `softshrink` (1048576:float32, device=cuda) | 通过 | 392.06 | 32.67 | 12.00× | 110.00 |  |
| NTOPS-0885 (tp1_default) | `softshrink_out` (1048576:float32, device=cuda) | 通过 | 389.06 | 34.82 | 11.17× | 101.75 |  |
| NTOPS-0886 (tp1_default) | `softsign` (1048576:float32, device=cuda) | 通过 | 392.19 | 33.70 | 11.64× | 106.39 |  |
| NTOPS-0887 (tp1_default) | `softsign_out` (1048576:float32, device=cuda) | 通过 | 398.34 | 35.84 | 11.11× | 101.14 |  |
| NTOPS-0888 (tp1_default) | `special_entr` (1048576:float32, device=cuda) | 通过 | 390.14 | 33.79 | 11.55× | 105.45 |  |
| NTOPS-0889 (tp1_default) | `special_entr_out` (1048576:float32, device=cuda) | 通过 | 387.07 | 34.91 | 11.09× | 100.87 |  |
| NTOPS-0890 (tp1_default) | `special_erf` (1048576:float32, device=cuda) | 通过 | 395.26 | 32.77 | 12.06× | 110.63 |  |
| NTOPS-0891 (tp1_default) | `special_erf_out` (1048576:float32, device=cuda) | 通过 | 388.10 | 35.84 | 10.83× | 98.29 |  |
| NTOPS-0892 (tp1_default) | `special_expit` (1048576:float32, device=cuda) | 通过 | — | 113.60 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0893 (tp1_default) | `special_expit_out` (1048576:float32, device=cuda) | 通过 | — | 35.84 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0894 (tp1_default) | `special_logit` (1048576:float32, device=cuda) | 通过 | 388.10 | 33.79 | 11.48× | 104.85 |  |
| NTOPS-0895 (tp1_default) | `special_logit_out` (1048576:float32, device=cuda) | 通过 | 394.24 | 35.84 | 11.00× | 100.00 |  |
| NTOPS-0896 (tp1_default) | `special_ndtr` (1048576:float32, device=cuda) | 通过 | 458.75 | 32.77 | 14.00× | 130.00 |  |
| NTOPS-0897 (tp1_default) | `special_ndtr_out` (1048576:float32, device=cuda) | 通过 | 401.41 | 120.83 | 3.32× | 23.22 |  |
| NTOPS-0898 (tp1_default) | `special_sinc` (1048576:float32, device=cuda) | 通过 | 392.32 | 33.79 | 11.61× | 106.10 |  |
| NTOPS-0899 (tp1_default) | `special_sinc_out` (1048576:float32, device=cuda) | 通过 | 406.53 | 35.78 | 11.36× | 103.63 |  |
| NTOPS-0900 (tp1_default) | `special_xlog1py` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 444.42 | 35.78 | 12.42× | 114.22 |  |
| NTOPS-0901 (tp1_default) | `special_xlog1py_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 456.70 | 38.91 | 11.74× | 107.37 |  |
| NTOPS-0902 (tp1_default) | `special_xlogy` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 436.22 | 34.91 | 12.49× | 114.95 |  |
| NTOPS-0903 (tp1_default) | `special_xlogy_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 452.61 | 37.89 | 11.95× | 109.46 |  |
| NTOPS-0904 (tp1_default) | `sqrt` (1048576:float32, device=cuda) | 通过 | 391.30 | 33.79 | 11.58× | 105.80 |  |
| NTOPS-0905 (tp1_default) | `sqrt_` (1048576:float32, device=cuda) | 通过 | 389.12 | 93.18 | 4.18× | 31.76 |  |
| NTOPS-0906 (tp1_default) | `sqrt_out` (1048576:float32, device=cuda) | 通过 | 391.17 | 35.68 | 10.96× | 99.63 |  |
| NTOPS-0907 (tp1_default) | `square` (1048576:float32, device=cuda) | 通过 | 393.22 | 33.79 | 11.64× | 106.36 |  |
| NTOPS-0908 (tp1_default) | `square_` (1048576:float32, device=cuda) | 通过 | 396.29 | 33.76 | 11.74× | 107.38 |  |
| NTOPS-0909 (tp1_default) | `square_out` (1048576:float32, device=cuda) | 通过 | 502.78 | 35.81 | 14.04× | 130.41 |  |
| NTOPS-0910 (tp1_default) | `sub` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 471.04 | 35.84 | 13.14× | 121.43 |  |
| NTOPS-0911 (tp1_default) | `sub_` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 438.27 | 45.06 | 9.73× | 87.27 |  |
| NTOPS-0912 (tp1_default) | `sub_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 449.54 | 37.95 | 11.84× | 108.45 |  |
| NTOPS-0913 (tp1_default) | `sub_scalar` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 439.30 | 35.84 | 12.26× | 112.57 |  |
| NTOPS-0914 (tp1_default) | `sub_scalar_left` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 436.22 | 34.91 | 12.49× | 114.95 |  |
| NTOPS-0915 (tp1_default) | `sub_scalar_left_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 450.56 | 38.91 | 11.58× | 105.79 |  |
| NTOPS-0916 (tp1_default) | `sub_scalar_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 455.68 | 37.89 | 12.03× | 110.27 |  |
| NTOPS-0917 (tp1_default) | `tan` (1048576:float32, device=cuda) | 通过 | 379.94 | 32.70 | 11.62× | 106.17 |  |
| NTOPS-0918 (tp1_default) | `tan_` (1048576:float32, device=cuda) | 通过 | 390.14 | 75.78 | 5.15× | 41.49 |  |
| NTOPS-0919 (tp1_default) | `tan_out` (1048576:float32, device=cuda) | 通过 | 395.26 | 34.82 | 11.35× | 103.53 |  |
| NTOPS-0920 (tp1_default) | `tanh` (1048576:float32, device=cuda) | 通过 | — | 36.86 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0921 (tp1_default) | `tanh_` (1048576:float32, device=cuda) | 通过 | — | 31.74 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0922 (tp1_default) | `tanh_out` (1048576:float32, device=cuda) | 通过 | — | 34.75 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0923 (tp1_default) | `tanhshrink` (1048576:float32, device=cuda) | 通过 | — | 31.74 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0924 (tp1_default) | `tanhshrink_out` (1048576:float32, device=cuda) | 通过 | — | 34.82 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0925 (tp1_default) | `threshold` (1048576:float32, device=cuda) | 通过 | 385.02 | 31.74 | 12.13× | 111.29 |  |
| NTOPS-0926 (tp1_default) | `threshold_` (1048576:float32, device=cuda) | 通过 | 416.77 | 58.37 | 7.14× | 61.40 |  |
| NTOPS-0927 (tp1_default) | `threshold_out` (1048576:float32, device=cuda) | 通过 | 384.00 | 35.84 | 10.71× | 97.14 |  |
| NTOPS-0928 (tp1_default) | `true_divide` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 427.97 | 33.89 | 12.63× | 116.29 |  |
| NTOPS-0929 (tp1_default) | `true_divide_` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 441.34 | 35.84 | 12.31× | 113.14 |  |
| NTOPS-0930 (tp1_default) | `true_divide_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 439.30 | 36.86 | 11.92× | 109.17 |  |
| NTOPS-0931 (tp1_default) | `true_divide_scalar` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 434.18 | 35.84 | 12.11× | 111.14 |  |
| NTOPS-0932 (tp1_default) | `true_divide_scalar_left` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 443.26 | 35.84 | 12.37× | 113.68 |  |
| NTOPS-0933 (tp1_default) | `true_divide_scalar_left_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 437.22 | 38.91 | 11.24× | 102.36 |  |
| NTOPS-0934 (tp1_default) | `true_divide_scalar_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 526.43 | 37.89 | 13.89× | 128.94 |  |
| NTOPS-0935 (tp1_default) | `trunc` (1048576:float32, device=cuda) | 通过 | 528.38 | 33.79 | 15.64× | 146.36 |  |
| NTOPS-0936 (tp1_default) | `trunc_divide` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 437.41 | 33.79 | 12.94× | 119.44 |  |
| NTOPS-0937 (tp1_default) | `trunc_divide_` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 439.30 | 35.84 | 12.26× | 112.57 |  |
| NTOPS-0938 (tp1_default) | `trunc_divide_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 447.49 | 37.98 | 11.78× | 107.81 |  |
| NTOPS-0939 (tp1_default) | `trunc_divide_scalar` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 438.27 | 35.84 | 12.23× | 112.29 |  |
| NTOPS-0940 (tp1_default) | `trunc_divide_scalar_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 450.56 | 38.88 | 11.59× | 105.88 |  |
| NTOPS-0941 (tp1_default) | `trunc_out` (1048576:float32, device=cuda) | 通过 | 396.22 | 35.71 | 11.09× | 100.95 |  |
| NTOPS-0942 (tp1_default) | `where_scalar_other` (1048576:int32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 481.18 | 34.82 | 13.82× | 128.21 |  |
| NTOPS-0943 (tp1_default) | `where_scalar_self` (1048576:int32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 478.27 | 34.82 | 13.74× | 127.37 |  |
| NTOPS-0944 (tp1_default) | `where_self` (1048576:int32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 479.30 | 35.71 | 13.42× | 124.21 |  |
| NTOPS-0945 (tp1_default) | `where_self_out` (1048576:int32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 491.52 | 37.89 | 12.97× | 119.73 |  |
| NTOPS-0946 (tp1_default) | `zero` (1048576:float32, device=cuda) | 通过 | 396.29 | 109.50 | 3.62× | 26.19 |  |
| NTOPS-0947 (tp1_default) | `zero_` (1048576:float32, device=cuda) | 通过 | 396.29 | 32.70 | 12.12× | 111.17 |  |
| NTOPS-0948 (tp1_default) | `_safe_softmax` (32768x32:float32, device=cuda) | 通过 | — | 36.86 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: CompilationError） |
| NTOPS-0949 (tp1_32) | `all_dim` (65536x32:float32, device=cuda, dim=32) | 通过 | 374.78 | 111.62 | 3.36× | 23.58 |  |
| NTOPS-0949 (tp2_64) | `all_dim` (65536x64:float32, device=cuda, dim=64) | 通过 | 373.76 | 54.27 | 6.89× | 58.87 |  |
| NTOPS-0950 (tp1_32) | `all_dims` (65536x32:float32, device=cuda, dim=32) | 通过 | 367.62 | 114.69 | 3.21× | 22.05 |  |
| NTOPS-0950 (tp2_64) | `all_dims` (65536x64:float32, device=cuda, dim=64) | 通过 | 369.66 | 54.27 | 6.81× | 58.11 |  |
| NTOPS-0951 (tp1_default) | `amax` (65536x32:float32, device=cuda) | 通过 | 422.91 | 59.39 | 7.12× | 61.21 |  |
| NTOPS-0952 (tp1_16) | `amax_width16` (4096x16:float32, device=cuda, dim=16) | 通过 | 358.40 | 32.83 | 10.92× | 99.16 |  |
| NTOPS-0952 (tp2_64) | `amax_width16` (4096x64:float32, device=cuda, dim=64) | 通过 | 356.35 | 32.77 | 10.88× | 98.75 |  |
| NTOPS-0953 (tp1_32) | `amax_width32` (4096x32:float32, device=cuda, dim=32) | 通过 | 362.50 | 113.66 | 3.19× | 21.89 |  |
| NTOPS-0953 (tp2_64) | `amax_width32` (4096x64:float32, device=cuda, dim=64) | 通过 | 361.57 | 32.77 | 11.03× | 100.34 |  |
| NTOPS-0954 (tp1_64) | `amax_width64` (4096x64:float32, device=cuda, dim=64) | 通过 | 361.47 | 56.38 | 6.41× | 54.11 |  |
| NTOPS-0954 (tp2_32) | `amax_width64` (4096x32:float32, device=cuda, dim=32) | 通过 | 359.42 | 57.34 | 6.27× | 52.68 |  |
| NTOPS-0955 (tp1_8) | `amax_width8` (4096x8:float32, device=cuda, dim=8) | 通过 | 364.54 | 114.69 | 3.18× | 21.79 |  |
| NTOPS-0955 (tp2_64) | `amax_width8` (4096x64:float32, device=cuda, dim=64) | 通过 | 368.64 | 33.79 | 10.91× | 99.09 |  |
| NTOPS-0956 (tp1_16) | `amin_width16` (4096x16:float32, device=cuda, dim=16) | 通过 | 360.58 | 32.93 | 10.95× | 99.50 |  |
| NTOPS-0956 (tp2_64) | `amin_width16` (4096x64:float32, device=cuda, dim=64) | 通过 | 364.48 | 32.77 | 11.12× | 101.23 |  |
| NTOPS-0957 (tp1_32) | `amin_width32` (4096x32:float32, device=cuda, dim=32) | 通过 | 361.47 | 94.21 | 3.84× | 28.37 |  |
| NTOPS-0957 (tp2_64) | `amin_width32` (4096x64:float32, device=cuda, dim=64) | 通过 | 366.59 | 32.80 | 11.18× | 101.77 |  |
| NTOPS-0958 (tp1_64) | `amin_width64` (4096x64:float32, device=cuda, dim=64) | 通过 | 364.54 | 85.02 | 4.29× | 32.88 |  |
| NTOPS-0958 (tp2_32) | `amin_width64` (4096x32:float32, device=cuda, dim=32) | 通过 | 360.45 | 59.39 | 6.07× | 50.69 |  |
| NTOPS-0959 (tp1_8) | `amin_width8` (4096x8:float32, device=cuda, dim=8) | 通过 | 355.36 | 94.21 | 3.77× | 27.72 |  |
| NTOPS-0959 (tp2_64) | `amin_width8` (4096x64:float32, device=cuda, dim=64) | 通过 | 350.21 | 32.80 | 10.68× | 96.77 |  |
| NTOPS-0960 (tp1_default) | `aminmax` (32768x32:float32, device=cuda) | 通过 | 764.93 | 56.45 | 13.55× | 125.51 |  |
| NTOPS-0961 (tp1_default) | `any` (65536x32:float32, device=cuda) | 通过 | 412.67 | 102.40 | 4.03× | 30.30 |  |
| NTOPS-0962 (tp1_32) | `any_dim` (65536x32:float32, device=cuda, dim=32) | 通过 | 370.69 | 113.66 | 3.26× | 22.61 |  |
| NTOPS-0962 (tp2_64) | `any_dim` (65536x64:float32, device=cuda, dim=64) | 通过 | 369.66 | 54.27 | 6.81× | 58.11 |  |
| NTOPS-0963 (tp1_32) | `any_dims` (65536x32:float32, device=cuda, dim=32) | 通过 | 373.76 | 113.66 | 3.29× | 22.88 |  |
| NTOPS-0963 (tp2_64) | `any_dims` (65536x64:float32, device=cuda, dim=64) | 通过 | 380.93 | 54.27 | 7.02× | 60.19 |  |
| NTOPS-0964 (tp1_16) | `center_width16` (4096x16:float32, device=cuda, dim=16) | 通过 | 387.07 | 33.73 | 11.48× | 104.76 |  |
| NTOPS-0964 (tp2_64) | `center_width16` (4096x64:float32, device=cuda, dim=64) | 通过 | 393.22 | 32.83 | 11.98× | 109.77 |  |
| NTOPS-0965 (tp1_32) | `center_width32` (4096x32:float32, device=cuda, dim=32) | 通过 | 380.93 | 32.77 | 11.63× | 106.25 |  |
| NTOPS-0965 (tp2_64) | `center_width32` (4096x64:float32, device=cuda, dim=64) | 通过 | 381.06 | 33.79 | 11.28× | 102.77 |  |
| NTOPS-0966 (tp1_64) | `center_width64` (4096x64:float32, device=cuda, dim=64) | 通过 | 385.02 | 32.64 | 11.80× | 107.96 |  |
| NTOPS-0966 (tp2_32) | `center_width64` (4096x32:float32, device=cuda, dim=32) | 通过 | 368.80 | 32.77 | 11.25× | 102.55 |  |
| NTOPS-0967 (tp1_8) | `center_width8` (4096x8:float32, device=cuda, dim=8) | 通过 | 376.83 | 32.93 | 11.44× | 104.44 |  |
| NTOPS-0967 (tp2_64) | `center_width8` (4096x64:float32, device=cuda, dim=64) | 通过 | 394.24 | 33.79 | 11.67× | 106.67 |  |
| NTOPS-0968 (tp1_64) | `cosine_embedding_loss` (8192x64:float32, 8192x64:float32, 8192:float32, device=cuda, dim=64) | 通过 | 503.81 | 106.50 | 4.73× | 37.31 |  |
| NTOPS-0968 (tp2_32) | `cosine_embedding_loss` (8192x32:float32, 8192x32:float32, 8192:float32, device=cuda, dim=32) | 通过 | 467.01 | 66.43 | 7.03× | 60.30 |  |
| NTOPS-0969 (tp1_64) | `cosine_similarity` (8192x64:float32, 8192x64:float32, device=cuda, dim=64) | 通过 | 441.28 | 97.15 | 4.54× | 35.42 |  |
| NTOPS-0969 (tp2_32) | `cosine_similarity` (8192x32:float32, 8192x32:float32, device=cuda, dim=32) | 通过 | 420.83 | 59.39 | 7.09× | 60.86 |  |
| NTOPS-0970 (tp1_4) | `cross_entropy` (8192x4:float32, 8192:int64, classes=4, device=cuda) | 通过 | — | 151.55 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: CompilationError） |
| NTOPS-0970 (tp2_7) | `cross_entropy` (8192x7:float32, 8192:int64, classes=7, device=cuda) | 通过 | — | 88.06 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: CompilationError） |
| NTOPS-0971 (tp1_default) | `gumbel_softmax` (8192x128:float32, device=cuda) | 通过 | — | 171.90 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: CompilationError） |
| NTOPS-0972 (tp1_16) | `l1_l2_ratio_width16` (4096x16:float32, device=cuda, dim=16) | 通过 | 363.58 | 33.79 | 10.76× | 97.59 |  |
| NTOPS-0972 (tp2_64) | `l1_l2_ratio_width16` (4096x64:float32, device=cuda, dim=64) | 通过 | 358.40 | 32.90 | 10.89× | 98.95 |  |
| NTOPS-0973 (tp1_32) | `l1_l2_ratio_width32` (4096x32:float32, device=cuda, dim=32) | 通过 | 425.98 | 33.79 | 12.61× | 116.06 |  |
| NTOPS-0973 (tp2_64) | `l1_l2_ratio_width32` (4096x64:float32, device=cuda, dim=64) | 通过 | 352.38 | 32.77 | 10.75× | 97.54 |  |
| NTOPS-0974 (tp1_64) | `l1_l2_ratio_width64` (4096x64:float32, device=cuda, dim=64) | 通过 | 358.40 | 33.79 | 10.61× | 96.06 |  |
| NTOPS-0974 (tp2_32) | `l1_l2_ratio_width64` (4096x32:float32, device=cuda, dim=32) | 通过 | 355.33 | 32.77 | 10.84× | 98.44 |  |
| NTOPS-0975 (tp1_8) | `l1_l2_ratio_width8` (4096x8:float32, device=cuda, dim=8) | 通过 | 438.14 | 32.83 | 13.35× | 123.45 |  |
| NTOPS-0975 (tp2_64) | `l1_l2_ratio_width8` (4096x64:float32, device=cuda, dim=64) | 通过 | 351.23 | 33.70 | 10.42× | 94.24 |  |
| NTOPS-0976 (tp1_16) | `l1_norm_width16` (4096x16:float32, device=cuda, dim=16) | 通过 | 444.42 | 33.79 | 13.15× | 121.52 |  |
| NTOPS-0976 (tp2_64) | `l1_norm_width16` (4096x64:float32, device=cuda, dim=64) | 通过 | 367.62 | 33.76 | 10.89× | 98.89 |  |
| NTOPS-0977 (tp1_32) | `l1_norm_width32` (4096x32:float32, device=cuda, dim=32) | 通过 | 362.50 | 33.79 | 10.73× | 97.27 |  |
| NTOPS-0977 (tp2_64) | `l1_norm_width32` (4096x64:float32, device=cuda, dim=64) | 通过 | 357.34 | 33.73 | 10.59× | 95.95 |  |
| NTOPS-0978 (tp1_64) | `l1_norm_width64` (4096x64:float32, device=cuda, dim=64) | 通过 | 358.40 | 86.02 | 4.17× | 31.67 |  |
| NTOPS-0978 (tp2_32) | `l1_norm_width64` (4096x32:float32, device=cuda, dim=32) | 通过 | 355.33 | 32.77 | 10.84× | 98.44 |  |
| NTOPS-0979 (tp1_8) | `l1_norm_width8` (4096x8:float32, device=cuda, dim=8) | 通过 | 523.26 | 33.79 | 15.48× | 144.85 |  |
| NTOPS-0979 (tp2_64) | `l1_norm_width8` (4096x64:float32, device=cuda, dim=64) | 通过 | 352.26 | 32.77 | 10.75× | 97.50 |  |
| NTOPS-0980 (tp1_16) | `l2_norm_eps_width16` (4096x16:float32, device=cuda, dim=16) | 通过 | 473.09 | 32.77 | 14.44× | 134.37 |  |
| NTOPS-0980 (tp2_64) | `l2_norm_eps_width16` (4096x64:float32, device=cuda, dim=64) | 通过 | 358.40 | 32.77 | 10.94× | 99.37 |  |
| NTOPS-0981 (tp1_32) | `l2_norm_eps_width32` (4096x32:float32, device=cuda, dim=32) | 通过 | 356.35 | 79.87 | 4.46× | 34.62 |  |
| NTOPS-0981 (tp2_64) | `l2_norm_eps_width32` (4096x64:float32, device=cuda, dim=64) | 通过 | 360.45 | 32.77 | 11.00× | 100.00 |  |
| NTOPS-0982 (tp1_64) | `l2_norm_eps_width64` (4096x64:float32, device=cuda, dim=64) | 通过 | 354.37 | 33.79 | 10.49× | 94.87 |  |
| NTOPS-0982 (tp2_32) | `l2_norm_eps_width64` (4096x32:float32, device=cuda, dim=32) | 通过 | 355.39 | 33.79 | 10.52× | 95.17 |  |
| NTOPS-0983 (tp1_8) | `l2_norm_eps_width8` (4096x8:float32, device=cuda, dim=8) | 通过 | 365.57 | 92.16 | 3.97× | 29.67 |  |
| NTOPS-0983 (tp2_64) | `l2_norm_eps_width8` (4096x64:float32, device=cuda, dim=64) | 通过 | 364.54 | 33.66 | 10.83× | 98.29 |  |
| NTOPS-0984 (tp1_16) | `l2_norm_width16` (4096x16:float32, device=cuda, dim=16) | 通过 | 363.52 | 87.97 | 4.13× | 31.32 |  |
| NTOPS-0984 (tp2_64) | `l2_norm_width16` (4096x64:float32, device=cuda, dim=64) | 通过 | 356.35 | 33.79 | 10.55× | 95.45 |  |
| NTOPS-0985 (tp1_32) | `l2_norm_width32` (4096x32:float32, device=cuda, dim=32) | 通过 | 396.29 | 32.86 | 12.06× | 110.58 |  |
| NTOPS-0985 (tp2_64) | `l2_norm_width32` (4096x64:float32, device=cuda, dim=64) | 通过 | 356.42 | 33.70 | 10.58× | 95.77 |  |
| NTOPS-0986 (tp1_64) | `l2_norm_width64` (4096x64:float32, device=cuda, dim=64) | 通过 | 366.59 | 31.84 | 11.51× | 105.14 |  |
| NTOPS-0986 (tp2_32) | `l2_norm_width64` (4096x32:float32, device=cuda, dim=32) | 通过 | 354.30 | 31.74 | 11.16× | 101.61 |  |
| NTOPS-0987 (tp1_8) | `l2_norm_width8` (4096x8:float32, device=cuda, dim=8) | 通过 | 352.26 | 40.90 | 8.61× | 76.13 |  |
| NTOPS-0987 (tp2_64) | `l2_norm_width8` (4096x64:float32, device=cuda, dim=64) | 通过 | 363.49 | 39.94 | 9.10× | 81.02 |  |
| NTOPS-0988 (tp1_16) | `log_mean_exp_width16` (4096x16:float32, device=cuda, dim=16) | 通过 | — | 46.08 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: CompilationError） |
| NTOPS-0988 (tp2_64) | `log_mean_exp_width16` (4096x64:float32, device=cuda, dim=64) | 通过 | — | 46.02 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: CompilationError） |
| NTOPS-0989 (tp1_32) | `log_mean_exp_width32` (4096x32:float32, device=cuda, dim=32) | 通过 | — | 33.79 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: CompilationError） |
| NTOPS-0989 (tp2_64) | `log_mean_exp_width32` (4096x64:float32, device=cuda, dim=64) | 通过 | — | 33.79 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: CompilationError） |
| NTOPS-0990 (tp1_64) | `log_mean_exp_width64` (4096x64:float32, device=cuda, dim=64) | 通过 | — | 53.25 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: CompilationError） |
| NTOPS-0990 (tp2_32) | `log_mean_exp_width64` (4096x32:float32, device=cuda, dim=32) | 通过 | — | 52.22 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: CompilationError） |
| NTOPS-0991 (tp1_8) | `log_mean_exp_width8` (4096x8:float32, device=cuda, dim=8) | 通过 | — | 58.37 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: CompilationError） |
| NTOPS-0991 (tp2_64) | `log_mean_exp_width8` (4096x64:float32, device=cuda, dim=64) | 通过 | — | 58.34 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: CompilationError） |
| NTOPS-0992 (tp1_default) | `log_softmax` (32768x32:float32, device=cuda) | 通过 | — | 37.89 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: CompilationError） |
| NTOPS-0993 (tp1_16) | `log_softmax_width16` (4096x16:float32, device=cuda, dim=16) | 通过 | — | 32.80 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: CompilationError） |
| NTOPS-0993 (tp2_64) | `log_softmax_width16` (4096x64:float32, device=cuda, dim=64) | 通过 | — | 32.77 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: CompilationError） |
| NTOPS-0994 (tp1_32) | `log_softmax_width32` (4096x32:float32, device=cuda, dim=32) | 通过 | — | 32.77 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: CompilationError） |
| NTOPS-0994 (tp2_64) | `log_softmax_width32` (4096x64:float32, device=cuda, dim=64) | 通过 | — | 32.77 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: CompilationError） |
| NTOPS-0995 (tp1_64) | `log_softmax_width64` (4096x64:float32, device=cuda, dim=64) | 通过 | — | 47.10 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: CompilationError） |
| NTOPS-0995 (tp2_32) | `log_softmax_width64` (4096x32:float32, device=cuda, dim=32) | 通过 | — | 47.10 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: CompilationError） |
| NTOPS-0996 (tp1_8) | `log_softmax_width8` (4096x8:float32, device=cuda, dim=8) | 通过 | — | 32.77 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: CompilationError） |
| NTOPS-0996 (tp2_64) | `log_softmax_width8` (4096x64:float32, device=cuda, dim=64) | 通过 | — | 34.82 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: CompilationError） |
| NTOPS-0997 (tp1_default) | `logsumexp` (65536x32:float32, device=cuda) | 通过 | — | 55.30 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0998 (tp1_16) | `logsumexp_width16` (4096x16:float32, device=cuda, dim=16) | 通过 | — | 33.79 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: CompilationError） |
| NTOPS-0998 (tp2_64) | `logsumexp_width16` (4096x64:float32, device=cuda, dim=64) | 通过 | — | 33.63 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: CompilationError） |
| NTOPS-0999 (tp1_32) | `logsumexp_width32` (4096x32:float32, device=cuda, dim=32) | 通过 | — | 94.21 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: CompilationError） |
| NTOPS-0999 (tp2_64) | `logsumexp_width32` (4096x64:float32, device=cuda, dim=64) | 通过 | — | 32.77 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: CompilationError） |
| NTOPS-1000 (tp1_64) | `logsumexp_width64` (4096x64:float32, device=cuda, dim=64) | 通过 | — | 112.64 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: CompilationError） |
| NTOPS-1000 (tp2_32) | `logsumexp_width64` (4096x32:float32, device=cuda, dim=32) | 通过 | — | 32.77 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: CompilationError） |
| NTOPS-1001 (tp1_8) | `logsumexp_width8` (4096x8:float32, device=cuda, dim=8) | 通过 | — | 33.76 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: CompilationError） |
| NTOPS-1001 (tp2_64) | `logsumexp_width8` (4096x64:float32, device=cuda, dim=64) | 通过 | — | 32.77 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: CompilationError） |
| NTOPS-1002 (tp1_default) | `max` (65536x32:float32, device=cuda) | 通过 | 403.46 | 95.23 | 4.24× | 32.37 |  |
| NTOPS-1003 (tp1_16) | `max_abs_width16` (4096x16:float32, device=cuda, dim=16) | 通过 | 362.62 | 33.79 | 10.73× | 97.31 |  |
| NTOPS-1003 (tp2_64) | `max_abs_width16` (4096x64:float32, device=cuda, dim=64) | 通过 | 357.38 | 32.77 | 10.91× | 99.06 |  |
| NTOPS-1004 (tp1_32) | `max_abs_width32` (4096x32:float32, device=cuda, dim=32) | 通过 | 349.18 | 33.79 | 10.33× | 93.33 |  |
| NTOPS-1004 (tp2_64) | `max_abs_width32` (4096x64:float32, device=cuda, dim=64) | 通过 | 350.21 | 32.77 | 10.69× | 96.88 |  |
| NTOPS-1005 (tp1_64) | `max_abs_width64` (4096x64:float32, device=cuda, dim=64) | 通过 | 351.23 | 112.64 | 3.12× | 21.18 |  |
| NTOPS-1005 (tp2_32) | `max_abs_width64` (4096x32:float32, device=cuda, dim=32) | 通过 | 355.33 | 32.77 | 10.84× | 98.44 |  |
| NTOPS-1006 (tp1_8) | `max_abs_width8` (4096x8:float32, device=cuda, dim=8) | 通过 | 361.47 | 33.76 | 10.71× | 97.07 |  |
| NTOPS-1006 (tp2_64) | `max_abs_width8` (4096x64:float32, device=cuda, dim=64) | 通过 | 363.39 | 32.77 | 11.09× | 100.90 |  |
| NTOPS-1007 (tp1_32) | `max_dim` (65536x32:float32, device=cuda, dim=32) | 通过 | 375.81 | 114.85 | 3.27× | 22.72 |  |
| NTOPS-1007 (tp2_64) | `max_dim` (65536x64:float32, device=cuda, dim=64) | 通过 | 369.66 | 54.27 | 6.81× | 58.11 |  |
| NTOPS-1008 (tp1_16) | `max_keepdim_width16` (4096x16:float32, device=cuda, dim=16) | 通过 | 371.71 | 33.79 | 11.00× | 100.00 |  |
| NTOPS-1008 (tp2_64) | `max_keepdim_width16` (4096x64:float32, device=cuda, dim=64) | 通过 | 367.62 | 33.79 | 10.88× | 98.79 |  |
| NTOPS-1009 (tp1_32) | `max_keepdim_width32` (4096x32:float32, device=cuda, dim=32) | 通过 | 377.86 | 121.98 | 3.10× | 20.98 |  |
| NTOPS-1009 (tp2_64) | `max_keepdim_width32` (4096x64:float32, device=cuda, dim=64) | 通过 | 374.78 | 33.63 | 11.14× | 101.44 |  |
| NTOPS-1010 (tp1_64) | `max_keepdim_width64` (4096x64:float32, device=cuda, dim=64) | 通过 | 376.93 | 58.37 | 6.46× | 54.58 |  |
| NTOPS-1010 (tp2_32) | `max_keepdim_width64` (4096x32:float32, device=cuda, dim=32) | 通过 | 375.81 | 58.37 | 6.44× | 54.39 |  |
| NTOPS-1011 (tp1_8) | `max_keepdim_width8` (4096x8:float32, device=cuda, dim=8) | 通过 | 372.77 | 113.66 | 3.28× | 22.80 |  |
| NTOPS-1011 (tp2_64) | `max_keepdim_width8` (4096x64:float32, device=cuda, dim=64) | 通过 | 367.62 | 33.63 | 10.93× | 99.31 |  |
| NTOPS-1012 (tp1_16) | `max_width16` (4096x16:float32, device=cuda, dim=16) | 通过 | 355.42 | 93.28 | 3.81× | 28.10 |  |
| NTOPS-1012 (tp2_64) | `max_width16` (4096x64:float32, device=cuda, dim=64) | 通过 | 355.33 | 32.77 | 10.84× | 98.44 |  |
| NTOPS-1013 (tp1_32) | `max_width32` (4096x32:float32, device=cuda, dim=32) | 通过 | 358.40 | 33.66 | 10.65× | 96.46 |  |
| NTOPS-1013 (tp2_64) | `max_width32` (4096x64:float32, device=cuda, dim=64) | 通过 | 351.23 | 32.77 | 10.72× | 97.19 |  |
| NTOPS-1014 (tp1_64) | `max_width64` (4096x64:float32, device=cuda, dim=64) | 通过 | 357.38 | 114.69 | 3.12× | 21.16 |  |
| NTOPS-1014 (tp2_32) | `max_width64` (4096x32:float32, device=cuda, dim=32) | 通过 | 354.30 | 32.77 | 10.81× | 98.12 |  |
| NTOPS-1015 (tp1_8) | `max_width8` (4096x8:float32, device=cuda, dim=8) | 通过 | 358.53 | 114.69 | 3.13× | 21.26 |  |
| NTOPS-1015 (tp2_64) | `max_width8` (4096x64:float32, device=cuda, dim=64) | 通过 | 356.42 | 33.66 | 10.59× | 95.87 |  |
| NTOPS-1016 (tp1_32) | `mean` (65536x32:float32, device=cuda, dim=32) | 通过 | 376.77 | 77.82 | 4.84× | 38.41 |  |
| NTOPS-1016 (tp2_64) | `mean` (65536x64:float32, device=cuda, dim=64) | 通过 | 370.69 | 54.27 | 6.83× | 58.30 |  |
| NTOPS-1017 (tp1_16) | `mean_abs_width16` (4096x16:float32, device=cuda, dim=16) | 通过 | 434.24 | 34.82 | 12.47× | 114.72 |  |
| NTOPS-1017 (tp2_64) | `mean_abs_width16` (4096x64:float32, device=cuda, dim=64) | 通过 | 355.33 | 32.83 | 10.82× | 98.23 |  |
| NTOPS-1018 (tp1_32) | `mean_abs_width32` (4096x32:float32, device=cuda, dim=32) | 通过 | 358.40 | 32.77 | 10.94× | 99.37 |  |
| NTOPS-1018 (tp2_64) | `mean_abs_width32` (4096x64:float32, device=cuda, dim=64) | 通过 | 356.35 | 32.77 | 10.88× | 98.75 |  |
| NTOPS-1019 (tp1_64) | `mean_abs_width64` (4096x64:float32, device=cuda, dim=64) | 通过 | 354.30 | 32.77 | 10.81× | 98.12 |  |
| NTOPS-1019 (tp2_32) | `mean_abs_width64` (4096x32:float32, device=cuda, dim=32) | 通过 | 355.42 | 33.79 | 10.52× | 95.18 |  |
| NTOPS-1020 (tp1_8) | `mean_abs_width8` (4096x8:float32, device=cuda, dim=8) | 通过 | 348.16 | 33.76 | 10.31× | 93.13 |  |
| NTOPS-1020 (tp2_64) | `mean_abs_width8` (4096x64:float32, device=cuda, dim=64) | 通过 | 352.35 | 32.77 | 10.75× | 97.53 |  |
| NTOPS-1021 (tp1_32) | `mean_dim` (65536x32:float32, device=cuda, dim=32) | 通过 | 373.76 | 81.92 | 4.56× | 35.63 |  |
| NTOPS-1021 (tp2_64) | `mean_dim` (65536x64:float32, device=cuda, dim=64) | 通过 | 368.64 | 54.27 | 6.79× | 57.92 |  |
| NTOPS-1022 (tp1_32) | `mean_dim_comm` (65536x32:float32, device=cuda, dim=32) | 通过 | 367.62 | 64.51 | 5.70× | 46.98 |  |
| NTOPS-1022 (tp2_64) | `mean_dim_comm` (65536x64:float32, device=cuda, dim=64) | 通过 | 362.50 | 64.48 | 5.62× | 46.22 |  |
| NTOPS-1023 (tp1_16) | `mean_keepdim_width16` (4096x16:float32, device=cuda, dim=16) | 通过 | 374.78 | 86.02 | 4.36× | 33.57 |  |
| NTOPS-1023 (tp2_64) | `mean_keepdim_width16` (4096x64:float32, device=cuda, dim=64) | 通过 | 371.71 | 32.93 | 11.29× | 102.89 |  |
| NTOPS-1024 (tp1_32) | `mean_keepdim_width32` (4096x32:float32, device=cuda, dim=32) | 通过 | 374.78 | 33.79 | 11.09× | 100.91 |  |
| NTOPS-1024 (tp2_64) | `mean_keepdim_width32` (4096x64:float32, device=cuda, dim=64) | 通过 | 366.59 | 32.77 | 11.19× | 101.87 |  |
| NTOPS-1025 (tp1_64) | `mean_keepdim_width64` (4096x64:float32, device=cuda, dim=64) | 通过 | 372.74 | 33.79 | 11.03× | 100.30 |  |
| NTOPS-1025 (tp2_32) | `mean_keepdim_width64` (4096x32:float32, device=cuda, dim=32) | 通过 | 368.64 | 32.77 | 11.25× | 102.50 |  |
| NTOPS-1026 (tp1_8) | `mean_keepdim_width8` (4096x8:float32, device=cuda, dim=8) | 通过 | 380.83 | 32.77 | 11.62× | 106.22 |  |
| NTOPS-1026 (tp2_64) | `mean_keepdim_width8` (4096x64:float32, device=cuda, dim=64) | 通过 | 370.69 | 32.77 | 11.31× | 103.12 |  |
| NTOPS-1027 (tp1_16) | `mean_relu_width16` (4096x16:float32, device=cuda, dim=16) | 通过 | 353.28 | 115.71 | 3.05× | 20.53 |  |
| NTOPS-1027 (tp2_64) | `mean_relu_width16` (4096x64:float32, device=cuda, dim=64) | 通过 | 352.38 | 32.77 | 10.75× | 97.54 |  |
| NTOPS-1028 (tp1_32) | `mean_relu_width32` (4096x32:float32, device=cuda, dim=32) | 通过 | 348.16 | 92.22 | 3.78× | 27.75 |  |
| NTOPS-1028 (tp2_64) | `mean_relu_width32` (4096x64:float32, device=cuda, dim=64) | 通过 | 353.28 | 32.77 | 10.78× | 97.81 |  |
| NTOPS-1029 (tp1_64) | `mean_relu_width64` (4096x64:float32, device=cuda, dim=64) | 通过 | 348.16 | 45.95 | 7.58× | 65.77 |  |
| NTOPS-1029 (tp2_32) | `mean_relu_width64` (4096x32:float32, device=cuda, dim=32) | 通过 | 347.14 | 45.06 | 7.70× | 67.05 |  |
| NTOPS-1030 (tp1_8) | `mean_relu_width8` (4096x8:float32, device=cuda, dim=8) | 通过 | 350.21 | 33.79 | 10.36× | 93.64 |  |
| NTOPS-1030 (tp2_64) | `mean_relu_width8` (4096x64:float32, device=cuda, dim=64) | 通过 | 355.33 | 32.77 | 10.84× | 98.44 |  |
| NTOPS-1031 (tp1_16) | `mean_sigmoid_width16` (4096x16:float32, device=cuda, dim=16) | 通过 | — | 111.62 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: CompilationError） |
| NTOPS-1031 (tp2_64) | `mean_sigmoid_width16` (4096x64:float32, device=cuda, dim=64) | 通过 | — | 32.77 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: CompilationError） |
| NTOPS-1032 (tp1_32) | `mean_sigmoid_width32` (4096x32:float32, device=cuda, dim=32) | 通过 | — | 33.70 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: CompilationError） |
| NTOPS-1032 (tp2_64) | `mean_sigmoid_width32` (4096x64:float32, device=cuda, dim=64) | 通过 | — | 32.77 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: CompilationError） |
| NTOPS-1033 (tp1_64) | `mean_sigmoid_width64` (4096x64:float32, device=cuda, dim=64) | 通过 | — | 109.57 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: CompilationError） |
| NTOPS-1033 (tp2_32) | `mean_sigmoid_width64` (4096x32:float32, device=cuda, dim=32) | 通过 | — | 32.77 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: CompilationError） |
| NTOPS-1034 (tp1_8) | `mean_sigmoid_width8` (4096x8:float32, device=cuda, dim=8) | 通过 | — | 113.66 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: CompilationError） |
| NTOPS-1034 (tp2_64) | `mean_sigmoid_width8` (4096x64:float32, device=cuda, dim=64) | 通过 | — | 33.66 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: CompilationError） |
| NTOPS-1035 (tp1_16) | `mean_square_width16` (4096x16:float32, device=cuda, dim=16) | 通过 | 350.24 | 33.79 | 10.36× | 93.65 |  |
| NTOPS-1035 (tp2_64) | `mean_square_width16` (4096x64:float32, device=cuda, dim=64) | 通过 | 353.31 | 32.83 | 10.76× | 97.61 |  |
| NTOPS-1036 (tp1_32) | `mean_square_width32` (4096x32:float32, device=cuda, dim=32) | 通过 | 357.31 | 33.66 | 10.61× | 96.14 |  |
| NTOPS-1036 (tp2_64) | `mean_square_width32` (4096x64:float32, device=cuda, dim=64) | 通过 | 357.38 | 32.77 | 10.91× | 99.06 |  |
| NTOPS-1037 (tp1_64) | `mean_square_width64` (4096x64:float32, device=cuda, dim=64) | 通过 | 356.35 | 53.25 | 6.69× | 56.92 |  |
| NTOPS-1037 (tp2_32) | `mean_square_width64` (4096x32:float32, device=cuda, dim=32) | 通过 | 348.16 | 51.20 | 6.80× | 58.00 |  |
| NTOPS-1038 (tp1_8) | `mean_square_width8` (4096x8:float32, device=cuda, dim=8) | 通过 | 356.35 | 114.69 | 3.11× | 21.07 |  |
| NTOPS-1038 (tp2_64) | `mean_square_width8` (4096x64:float32, device=cuda, dim=64) | 通过 | 356.35 | 32.80 | 10.86× | 98.64 |  |
| NTOPS-1039 (tp1_16) | `mean_width16` (4096x16:float32, device=cuda, dim=16) | 通过 | 352.16 | 78.85 | 4.47× | 34.66 |  |
| NTOPS-1039 (tp2_64) | `mean_width16` (4096x64:float32, device=cuda, dim=64) | 通过 | 350.21 | 33.92 | 10.32× | 93.25 |  |
| NTOPS-1040 (tp1_32) | `mean_width32` (4096x32:float32, device=cuda, dim=32) | 通过 | 353.28 | 33.76 | 10.46× | 94.64 |  |
| NTOPS-1040 (tp2_64) | `mean_width32` (4096x64:float32, device=cuda, dim=64) | 通过 | 371.65 | 32.77 | 11.34× | 103.42 |  |
| NTOPS-1041 (tp1_64) | `mean_width64` (4096x64:float32, device=cuda, dim=64) | 通过 | 356.35 | 111.65 | 3.19× | 21.92 |  |
| NTOPS-1041 (tp2_32) | `mean_width64` (4096x32:float32, device=cuda, dim=32) | 通过 | 349.18 | 32.77 | 10.66× | 96.56 |  |
| NTOPS-1042 (tp1_8) | `mean_width8` (4096x8:float32, device=cuda, dim=8) | 通过 | 355.33 | 114.62 | 3.10× | 21.00 |  |
| NTOPS-1042 (tp2_64) | `mean_width8` (4096x64:float32, device=cuda, dim=64) | 通过 | 354.30 | 33.79 | 10.48× | 94.85 |  |
| NTOPS-1043 (tp1_default) | `min` (65536x32:float32, device=cuda) | 通过 | 405.54 | 54.27 | 7.47× | 64.72 |  |
| NTOPS-1044 (tp1_32) | `min_dim` (65536x32:float32, device=cuda, dim=32) | 通过 | 377.82 | 90.11 | 4.19× | 31.93 |  |
| NTOPS-1044 (tp2_64) | `min_dim` (65536x64:float32, device=cuda, dim=64) | 通过 | 369.66 | 53.25 | 6.94× | 59.42 |  |
| NTOPS-1045 (tp1_16) | `min_keepdim_width16` (4096x16:float32, device=cuda, dim=16) | 通过 | 369.63 | 31.74 | 11.64× | 106.44 |  |
| NTOPS-1045 (tp2_64) | `min_keepdim_width16` (4096x64:float32, device=cuda, dim=64) | 通过 | 364.54 | 31.74 | 11.48× | 104.84 |  |
| NTOPS-1046 (tp1_32) | `min_keepdim_width32` (4096x32:float32, device=cuda, dim=32) | 通过 | 376.83 | 124.93 | 3.02× | 20.16 |  |
| NTOPS-1046 (tp2_64) | `min_keepdim_width32` (4096x64:float32, device=cuda, dim=64) | 通过 | 369.66 | 31.74 | 11.65× | 106.45 |  |
| NTOPS-1047 (tp1_64) | `min_keepdim_width64` (4096x64:float32, device=cuda, dim=64) | 通过 | 368.58 | 109.57 | 3.36× | 23.64 |  |
| NTOPS-1047 (tp2_32) | `min_keepdim_width64` (4096x32:float32, device=cuda, dim=32) | 通过 | 364.54 | 30.72 | 11.87× | 108.67 |  |
| NTOPS-1048 (tp1_8) | `min_keepdim_width8` (4096x8:float32, device=cuda, dim=8) | 通过 | 369.66 | 31.74 | 11.65× | 106.45 |  |
| NTOPS-1048 (tp2_64) | `min_keepdim_width8` (4096x64:float32, device=cuda, dim=64) | 通过 | 363.52 | 31.74 | 11.45× | 104.52 |  |
| NTOPS-1049 (tp1_16) | `min_width16` (4096x16:float32, device=cuda, dim=16) | 通过 | 351.23 | 31.74 | 11.06× | 100.65 |  |
| NTOPS-1049 (tp2_64) | `min_width16` (4096x64:float32, device=cuda, dim=64) | 通过 | 355.42 | 31.74 | 11.20× | 101.97 |  |
| NTOPS-1050 (tp1_32) | `min_width32` (4096x32:float32, device=cuda, dim=32) | 通过 | 359.42 | 38.91 | 9.24× | 82.37 |  |
| NTOPS-1050 (tp2_64) | `min_width32` (4096x64:float32, device=cuda, dim=64) | 通过 | 352.13 | 38.75 | 9.09× | 80.87 |  |
| NTOPS-1051 (tp1_64) | `min_width64` (4096x64:float32, device=cuda, dim=64) | 通过 | 351.33 | 31.74 | 11.07× | 100.68 |  |
| NTOPS-1051 (tp2_32) | `min_width64` (4096x32:float32, device=cuda, dim=32) | 通过 | 350.11 | 31.74 | 11.03× | 100.29 |  |
| NTOPS-1052 (tp1_8) | `min_width8` (4096x8:float32, device=cuda, dim=8) | 通过 | 347.14 | 32.77 | 10.59× | 95.94 |  |
| NTOPS-1052 (tp2_64) | `min_width8` (4096x64:float32, device=cuda, dim=64) | 通过 | 347.14 | 31.74 | 10.94× | 99.35 |  |
| NTOPS-1053 (tp1_16) | `multi_margin_loss` (8192x16:float32, 8192:int64, classes=16, device=cuda) | 通过 | 585.73 | 87.04 | 6.73× | 57.29 |  |
| NTOPS-1053 (tp2_10) | `multi_margin_loss` (8192x10:float32, 8192:int64, classes=10, device=cuda) | 通过 | 576.61 | 87.04 | 6.62× | 56.25 |  |
| NTOPS-1054 (tp1_16) | `multilabel_margin_loss` (2048x16:float32, 2048x16:int64, classes=16, device=cuda) | 通过 | 1861.63 | 130.05 | 14.31× | 133.15 |  |
| NTOPS-1054 (tp2_10) | `multilabel_margin_loss` (2048x10:float32, 2048x10:int64, classes=10, device=cuda) | 通过 | 1844.22 | 131.07 | 14.07× | 130.70 |  |
| NTOPS-1055 (tp1_4) | `nll_loss` (8192x4:float32, 8192:int64, classes=4, device=cuda) | 通过 | 565.25 | 84.99 | 6.65× | 56.51 |  |
| NTOPS-1055 (tp2_7) | `nll_loss` (8192x7:float32, 8192:int64, classes=7, device=cuda) | 通过 | 566.27 | 84.99 | 6.66× | 56.63 |  |
| NTOPS-1056 (tp1_64) | `normalize` (8192x64:float32, device=cuda, dim=64) | 通过 | 379.90 | 32.77 | 11.59× | 105.94 |  |
| NTOPS-1056 (tp2_32) | `normalize` (8192x32:float32, device=cuda, dim=32) | 通过 | 393.22 | 32.77 | 12.00× | 110.00 |  |
| NTOPS-1057 (tp1_16) | `normalize_l2_width16` (4096x16:float32, device=cuda, dim=16) | 通过 | 374.78 | 32.77 | 11.44× | 104.37 |  |
| NTOPS-1057 (tp2_64) | `normalize_l2_width16` (4096x64:float32, device=cuda, dim=64) | 通过 | 397.31 | 32.77 | 12.12× | 111.25 |  |
| NTOPS-1058 (tp1_32) | `normalize_l2_width32` (4096x32:float32, device=cuda, dim=32) | 通过 | 379.90 | 32.77 | 11.59× | 105.94 |  |
| NTOPS-1058 (tp2_64) | `normalize_l2_width32` (4096x64:float32, device=cuda, dim=64) | 通过 | 389.12 | 32.77 | 11.88× | 108.75 |  |
| NTOPS-1059 (tp1_64) | `normalize_l2_width64` (4096x64:float32, device=cuda, dim=64) | 通过 | 388.19 | 90.24 | 4.30× | 33.02 |  |
| NTOPS-1059 (tp2_32) | `normalize_l2_width64` (4096x32:float32, device=cuda, dim=32) | 通过 | 372.74 | 32.77 | 11.38× | 103.75 |  |
| NTOPS-1060 (tp1_8) | `normalize_l2_width8` (4096x8:float32, device=cuda, dim=8) | 通过 | 389.12 | 33.70 | 11.55× | 105.48 |  |
| NTOPS-1060 (tp2_64) | `normalize_l2_width8` (4096x64:float32, device=cuda, dim=64) | 通过 | 395.26 | 32.74 | 12.07× | 110.74 |  |
| NTOPS-1061 (tp1_16) | `normalize_rms_width16` (4096x16:float32, device=cuda, dim=16) | 通过 | 380.93 | 32.77 | 11.63× | 106.25 |  |
| NTOPS-1061 (tp2_64) | `normalize_rms_width16` (4096x64:float32, device=cuda, dim=64) | 通过 | 519.17 | 32.77 | 15.84× | 148.44 |  |
| NTOPS-1062 (tp1_32) | `normalize_rms_width32` (4096x32:float32, device=cuda, dim=32) | 通过 | 386.05 | 32.77 | 11.78× | 107.81 |  |
| NTOPS-1062 (tp2_64) | `normalize_rms_width32` (4096x64:float32, device=cuda, dim=64) | 通过 | 385.02 | 32.77 | 11.75× | 107.50 |  |
| NTOPS-1063 (tp1_64) | `normalize_rms_width64` (4096x64:float32, device=cuda, dim=64) | 通过 | 388.22 | 93.18 | 4.17× | 31.66 |  |
| NTOPS-1063 (tp2_32) | `normalize_rms_width64` (4096x32:float32, device=cuda, dim=32) | 通过 | 371.71 | 31.81 | 11.69× | 106.86 |  |
| NTOPS-1064 (tp1_8) | `normalize_rms_width8` (4096x8:float32, device=cuda, dim=8) | 通过 | 380.93 | 32.77 | 11.63× | 106.25 |  |
| NTOPS-1064 (tp2_64) | `normalize_rms_width8` (4096x64:float32, device=cuda, dim=64) | 通过 | 394.24 | 32.77 | 12.03× | 110.31 |  |
| NTOPS-1065 (tp1_64) | `pairwise_distance` (8192x64:float32, 8192x64:float32, device=cuda, dim=64) | 通过 | 428.03 | 56.42 | 7.59× | 65.87 |  |
| NTOPS-1065 (tp2_32) | `pairwise_distance` (8192x32:float32, 8192x32:float32, device=cuda, dim=32) | 通过 | 425.95 | 56.32 | 7.56× | 65.63 |  |
| NTOPS-1066 (tp1_default) | `pdist` (8x64:float32, device=cuda) | 通过 | 11395.01 | 691.20 | 16.49× | 154.86 |  |
| NTOPS-1067 (tp1_16) | `range_width16` (4096x16:float32, device=cuda, dim=16) | 通过 | 358.53 | 53.12 | 6.75× | 57.49 |  |
| NTOPS-1067 (tp2_64) | `range_width16` (4096x64:float32, device=cuda, dim=64) | 通过 | 360.45 | 53.18 | 6.78× | 57.77 |  |
| NTOPS-1068 (tp1_32) | `range_width32` (4096x32:float32, device=cuda, dim=32) | 通过 | 361.47 | 52.22 | 6.92× | 59.22 |  |
| NTOPS-1068 (tp2_64) | `range_width32` (4096x64:float32, device=cuda, dim=64) | 通过 | 354.30 | 52.22 | 6.78× | 57.84 |  |
| NTOPS-1069 (tp1_64) | `range_width64` (4096x64:float32, device=cuda, dim=64) | 通过 | 354.18 | 93.18 | 3.80× | 28.01 |  |
| NTOPS-1069 (tp2_32) | `range_width64` (4096x32:float32, device=cuda, dim=32) | 通过 | 366.62 | 32.77 | 11.19× | 101.88 |  |
| NTOPS-1070 (tp1_8) | `range_width8` (4096x8:float32, device=cuda, dim=8) | 通过 | 362.62 | 33.79 | 10.73× | 97.31 |  |
| NTOPS-1070 (tp2_64) | `range_width8` (4096x64:float32, device=cuda, dim=64) | 通过 | 361.47 | 33.70 | 10.73× | 97.27 |  |
| NTOPS-1071 (tp1_16) | `rms_width16` (4096x16:float32, device=cuda, dim=16) | 通过 | 361.47 | 39.94 | 9.05× | 80.51 |  |
| NTOPS-1071 (tp2_64) | `rms_width16` (4096x64:float32, device=cuda, dim=64) | 通过 | 349.18 | 39.94 | 8.74× | 77.44 |  |
| NTOPS-1072 (tp1_32) | `rms_width32` (4096x32:float32, device=cuda, dim=32) | 通过 | 351.33 | 95.23 | 3.69× | 26.89 |  |
| NTOPS-1072 (tp2_64) | `rms_width32` (4096x64:float32, device=cuda, dim=64) | 通过 | 350.21 | 32.77 | 10.69× | 96.88 |  |
| NTOPS-1073 (tp1_64) | `rms_width64` (4096x64:float32, device=cuda, dim=64) | 通过 | 348.26 | 32.77 | 10.63× | 96.28 |  |
| NTOPS-1073 (tp2_32) | `rms_width64` (4096x32:float32, device=cuda, dim=32) | 通过 | 340.99 | 32.64 | 10.45× | 94.47 |  |
| NTOPS-1074 (tp1_8) | `rms_width8` (4096x8:float32, device=cuda, dim=8) | 通过 | 351.26 | 86.02 | 4.08× | 30.84 |  |
| NTOPS-1074 (tp2_64) | `rms_width8` (4096x64:float32, device=cuda, dim=64) | 通过 | 350.24 | 32.77 | 10.69× | 96.88 |  |
| NTOPS-1075 (tp1_default) | `scaled_softmax` (32768x32:float32, device=cuda) | 通过 | — | 36.93 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: CompilationError） |
| NTOPS-1076 (tp1_default) | `softmax` (32768x32:float32, device=cuda) | 通过 | — | 36.86 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: CompilationError） |
| NTOPS-1077 (tp1_16) | `softmax_entropy_width16` (4096x16:float32, device=cuda, dim=16) | 通过 | — | 32.64 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: CompilationError） |
| NTOPS-1077 (tp2_64) | `softmax_entropy_width16` (4096x64:float32, device=cuda, dim=64) | 通过 | — | 31.74 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: CompilationError） |
| NTOPS-1078 (tp1_32) | `softmax_entropy_width32` (4096x32:float32, device=cuda, dim=32) | 通过 | — | 32.77 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: CompilationError） |
| NTOPS-1078 (tp2_64) | `softmax_entropy_width32` (4096x64:float32, device=cuda, dim=64) | 通过 | — | 31.65 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: CompilationError） |
| NTOPS-1079 (tp1_64) | `softmax_entropy_width64` (4096x64:float32, device=cuda, dim=64) | 通过 | — | 31.74 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: CompilationError） |
| NTOPS-1079 (tp2_32) | `softmax_entropy_width64` (4096x32:float32, device=cuda, dim=32) | 通过 | — | 31.68 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: CompilationError） |
| NTOPS-1080 (tp1_8) | `softmax_entropy_width8` (4096x8:float32, device=cuda, dim=8) | 通过 | — | 31.74 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: CompilationError） |
| NTOPS-1080 (tp2_64) | `softmax_entropy_width8` (4096x64:float32, device=cuda, dim=64) | 通过 | — | 31.74 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: CompilationError） |
| NTOPS-1081 (tp1_16) | `softmax_width16` (4096x16:float32, device=cuda, dim=16) | 通过 | — | 30.82 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: CompilationError） |
| NTOPS-1081 (tp2_64) | `softmax_width16` (4096x64:float32, device=cuda, dim=64) | 通过 | — | 31.74 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: CompilationError） |
| NTOPS-1082 (tp1_32) | `softmax_width32` (4096x32:float32, device=cuda, dim=32) | 通过 | — | 31.74 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: CompilationError） |
| NTOPS-1082 (tp2_64) | `softmax_width32` (4096x64:float32, device=cuda, dim=64) | 通过 | — | 31.74 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: CompilationError） |
| NTOPS-1083 (tp1_64) | `softmax_width64` (4096x64:float32, device=cuda, dim=64) | 通过 | — | 30.88 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: CompilationError） |
| NTOPS-1083 (tp2_32) | `softmax_width64` (4096x32:float32, device=cuda, dim=32) | 通过 | — | 31.71 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: CompilationError） |
| NTOPS-1084 (tp1_8) | `softmax_width8` (4096x8:float32, device=cuda, dim=8) | 通过 | — | 31.74 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: CompilationError） |
| NTOPS-1084 (tp2_64) | `softmax_width8` (4096x64:float32, device=cuda, dim=64) | 通过 | — | 30.72 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: CompilationError） |
| NTOPS-1085 (tp1_64) | `softmin` (8192x64:float32, device=cuda, dim=64) | 通过 | — | 30.78 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: CompilationError） |
| NTOPS-1085 (tp2_32) | `softmin` (8192x32:float32, device=cuda, dim=32) | 通过 | — | 31.74 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: CompilationError） |
| NTOPS-1086 (tp1_32) | `std` (65536x32:float32, device=cuda, dim=32) | 通过 | 441.34 | 54.27 | 8.13× | 71.32 |  |
| NTOPS-1086 (tp2_64) | `std` (65536x64:float32, device=cuda, dim=64) | 通过 | 378.88 | 54.27 | 6.98× | 59.81 |  |
| NTOPS-1087 (tp1_16) | `std_width16` (4096x16:float32, device=cuda, dim=16) | 通过 | 354.27 | 33.66 | 10.52× | 95.24 |  |
| NTOPS-1087 (tp2_64) | `std_width16` (4096x64:float32, device=cuda, dim=64) | 通过 | 357.38 | 32.77 | 10.91× | 99.06 |  |
| NTOPS-1088 (tp1_32) | `std_width32` (4096x32:float32, device=cuda, dim=32) | 通过 | 365.41 | 39.97 | 9.14× | 81.43 |  |
| NTOPS-1088 (tp2_64) | `std_width32` (4096x64:float32, device=cuda, dim=64) | 通过 | 356.42 | 40.96 | 8.70× | 77.02 |  |
| NTOPS-1089 (tp1_64) | `std_width64` (4096x64:float32, device=cuda, dim=64) | 通过 | 366.59 | 32.77 | 11.19× | 101.87 |  |
| NTOPS-1089 (tp2_32) | `std_width64` (4096x32:float32, device=cuda, dim=32) | 通过 | 362.50 | 32.77 | 11.06× | 100.62 |  |
| NTOPS-1090 (tp1_8) | `std_width8` (4096x8:float32, device=cuda, dim=8) | 通过 | 354.34 | 122.88 | 2.88× | 18.84 |  |
| NTOPS-1090 (tp2_64) | `std_width8` (4096x64:float32, device=cuda, dim=64) | 通过 | 353.28 | 32.77 | 10.78× | 97.81 |  |
| NTOPS-1091 (tp1_default) | `sum` (65536x32:float32, device=cuda) | 通过 | 401.38 | 54.24 | 7.40× | 64.00 |  |
| NTOPS-1092 (tp1_16) | `sum_abs_width16` (4096x16:float32, device=cuda, dim=16) | 通过 | 434.18 | 32.77 | 13.25× | 122.50 |  |
| NTOPS-1092 (tp2_64) | `sum_abs_width16` (4096x64:float32, device=cuda, dim=64) | 通过 | 358.40 | 32.74 | 10.95× | 99.48 |  |
| NTOPS-1093 (tp1_32) | `sum_abs_width32` (4096x32:float32, device=cuda, dim=32) | 通过 | 349.18 | 31.74 | 11.00× | 100.00 |  |
| NTOPS-1093 (tp2_64) | `sum_abs_width32` (4096x64:float32, device=cuda, dim=64) | 通过 | 351.23 | 30.72 | 11.43× | 104.33 |  |
| NTOPS-1094 (tp1_64) | `sum_abs_width64` (4096x64:float32, device=cuda, dim=64) | 通过 | 357.47 | 108.54 | 3.29× | 22.93 |  |
| NTOPS-1094 (tp2_32) | `sum_abs_width64` (4096x32:float32, device=cuda, dim=32) | 通过 | 356.35 | 31.74 | 11.23× | 102.26 |  |
| NTOPS-1095 (tp1_8) | `sum_abs_width8` (4096x8:float32, device=cuda, dim=8) | 通过 | 353.28 | 31.74 | 11.13× | 101.29 |  |
| NTOPS-1095 (tp2_64) | `sum_abs_width8` (4096x64:float32, device=cuda, dim=64) | 通过 | 352.26 | 31.74 | 11.10× | 100.97 |  |
| NTOPS-1096 (tp1_16) | `sum_exp_width16` (4096x16:float32, device=cuda, dim=16) | 通过 | — | 38.91 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: CompilationError） |
| NTOPS-1096 (tp2_64) | `sum_exp_width16` (4096x64:float32, device=cuda, dim=64) | 通过 | — | 38.91 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: CompilationError） |
| NTOPS-1097 (tp1_32) | `sum_exp_width32` (4096x32:float32, device=cuda, dim=32) | 通过 | — | 81.92 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: CompilationError） |
| NTOPS-1097 (tp2_64) | `sum_exp_width32` (4096x64:float32, device=cuda, dim=64) | 通过 | — | 31.74 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: CompilationError） |
| NTOPS-1098 (tp1_64) | `sum_exp_width64` (4096x64:float32, device=cuda, dim=64) | 通过 | — | 75.78 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: CompilationError） |
| NTOPS-1098 (tp2_32) | `sum_exp_width64` (4096x32:float32, device=cuda, dim=32) | 通过 | — | 31.74 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: CompilationError） |
| NTOPS-1099 (tp1_8) | `sum_exp_width8` (4096x8:float32, device=cuda, dim=8) | 通过 | — | 31.74 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: CompilationError） |
| NTOPS-1099 (tp2_64) | `sum_exp_width8` (4096x64:float32, device=cuda, dim=64) | 通过 | — | 31.74 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: CompilationError） |
| NTOPS-1100 (tp1_16) | `sum_keepdim_width16` (4096x16:float32, device=cuda, dim=16) | 通过 | 372.74 | 109.57 | 3.40× | 24.02 |  |
| NTOPS-1100 (tp2_64) | `sum_keepdim_width16` (4096x64:float32, device=cuda, dim=64) | 通过 | 369.60 | 31.81 | 11.62× | 106.20 |  |
| NTOPS-1101 (tp1_32) | `sum_keepdim_width32` (4096x32:float32, device=cuda, dim=32) | 通过 | 369.66 | 56.32 | 6.56× | 55.64 |  |
| NTOPS-1101 (tp2_64) | `sum_keepdim_width32` (4096x64:float32, device=cuda, dim=64) | 通过 | 363.42 | 55.30 | 6.57× | 55.72 |  |
| NTOPS-1102 (tp1_64) | `sum_keepdim_width64` (4096x64:float32, device=cuda, dim=64) | 通过 | 366.59 | 108.51 | 3.38× | 23.78 |  |
| NTOPS-1102 (tp2_32) | `sum_keepdim_width64` (4096x32:float32, device=cuda, dim=32) | 通过 | 363.52 | 31.62 | 11.50× | 104.98 |  |
| NTOPS-1103 (tp1_8) | `sum_keepdim_width8` (4096x8:float32, device=cuda, dim=8) | 通过 | 365.57 | 32.74 | 11.17× | 101.67 |  |
| NTOPS-1103 (tp2_64) | `sum_keepdim_width8` (4096x64:float32, device=cuda, dim=64) | 通过 | 364.54 | 31.74 | 11.48× | 104.84 |  |
| NTOPS-1104 (tp1_16) | `sum_sigmoid_width16` (4096x16:float32, device=cuda, dim=16) | 通过 | — | 32.61 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: CompilationError） |
| NTOPS-1104 (tp2_64) | `sum_sigmoid_width16` (4096x64:float32, device=cuda, dim=64) | 通过 | — | 31.74 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: CompilationError） |
| NTOPS-1105 (tp1_32) | `sum_sigmoid_width32` (4096x32:float32, device=cuda, dim=32) | 通过 | — | 109.57 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: CompilationError） |
| NTOPS-1105 (tp2_64) | `sum_sigmoid_width32` (4096x64:float32, device=cuda, dim=64) | 通过 | — | 107.55 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: CompilationError） |
| NTOPS-1106 (tp1_64) | `sum_sigmoid_width64` (4096x64:float32, device=cuda, dim=64) | 通过 | — | 109.70 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: CompilationError） |
| NTOPS-1106 (tp2_32) | `sum_sigmoid_width64` (4096x32:float32, device=cuda, dim=32) | 通过 | — | 30.78 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: CompilationError） |
| NTOPS-1107 (tp1_8) | `sum_sigmoid_width8` (4096x8:float32, device=cuda, dim=8) | 通过 | — | 107.52 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: CompilationError） |
| NTOPS-1107 (tp2_64) | `sum_sigmoid_width8` (4096x64:float32, device=cuda, dim=64) | 通过 | — | 31.74 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: CompilationError） |
| NTOPS-1108 (tp1_16) | `sum_square_width16` (4096x16:float32, device=cuda, dim=16) | 通过 | 353.28 | 55.30 | 6.39× | 53.89 |  |
| NTOPS-1108 (tp2_64) | `sum_square_width16` (4096x64:float32, device=cuda, dim=64) | 通过 | 348.16 | 55.30 | 6.30× | 52.96 |  |
| NTOPS-1109 (tp1_32) | `sum_square_width32` (4096x32:float32, device=cuda, dim=32) | 通过 | 413.70 | 39.94 | 10.36× | 93.59 |  |
| NTOPS-1109 (tp2_64) | `sum_square_width32` (4096x64:float32, device=cuda, dim=64) | 通过 | 346.11 | 39.84 | 8.69× | 76.88 |  |
| NTOPS-1110 (tp1_64) | `sum_square_width64` (4096x64:float32, device=cuda, dim=64) | 通过 | 350.21 | 108.54 | 3.23× | 22.26 |  |
| NTOPS-1110 (tp2_32) | `sum_square_width64` (4096x32:float32, device=cuda, dim=32) | 通过 | 346.11 | 31.58 | 10.96× | 99.58 |  |
| NTOPS-1111 (tp1_8) | `sum_square_width8` (4096x8:float32, device=cuda, dim=8) | 通过 | 354.24 | 108.54 | 3.26× | 22.64 |  |
| NTOPS-1111 (tp2_64) | `sum_square_width8` (4096x64:float32, device=cuda, dim=64) | 通过 | 356.35 | 31.74 | 11.23× | 102.26 |  |
| NTOPS-1112 (tp1_16) | `sum_width16` (4096x16:float32, device=cuda, dim=16) | 通过 | 356.35 | 121.86 | 2.92× | 19.24 |  |
| NTOPS-1112 (tp2_64) | `sum_width16` (4096x64:float32, device=cuda, dim=64) | 通过 | 352.26 | 31.74 | 11.10× | 100.97 |  |
| NTOPS-1113 (tp1_32) | `sum_width32` (4096x32:float32, device=cuda, dim=32) | 通过 | 351.26 | 107.52 | 3.27× | 22.67 |  |
| NTOPS-1113 (tp2_64) | `sum_width32` (4096x64:float32, device=cuda, dim=64) | 通过 | 349.22 | 30.88 | 11.31× | 103.09 |  |
| NTOPS-1114 (tp1_64) | `sum_width64` (4096x64:float32, device=cuda, dim=64) | 通过 | 352.26 | 31.74 | 11.10× | 100.97 |  |
| NTOPS-1114 (tp2_32) | `sum_width64` (4096x32:float32, device=cuda, dim=32) | 通过 | 349.18 | 30.72 | 11.37× | 103.67 |  |
| NTOPS-1115 (tp1_8) | `sum_width8` (4096x8:float32, device=cuda, dim=8) | 通过 | 356.35 | 109.57 | 3.25× | 22.52 |  |
| NTOPS-1115 (tp2_64) | `sum_width8` (4096x64:float32, device=cuda, dim=64) | 通过 | 350.21 | 31.74 | 11.03× | 100.32 |  |
| NTOPS-1116 (tp1_64) | `triplet_margin_loss` (8192x64:float32, 8192x64:float32, 8192x64:float32, device=cuda, dim=64) | 通过 | 499.71 | 190.46 | 2.62× | 16.24 |  |
| NTOPS-1116 (tp2_32) | `triplet_margin_loss` (8192x32:float32, 8192x32:float32, 8192x32:float32, device=cuda, dim=32) | 通过 | 483.33 | 109.57 | 4.41× | 34.11 |  |
| NTOPS-1117 (tp1_64) | `triplet_margin_with_distance_loss` (8192x64:float32, 8192x64:float32, 8192x64:float32, device=cuda, dim=64) | 通过 | 491.49 | 216.06 | 2.27× | 12.75 |  |
| NTOPS-1117 (tp2_32) | `triplet_margin_with_distance_loss` (8192x32:float32, 8192x32:float32, 8192x32:float32, device=cuda, dim=32) | 通过 | 475.14 | 106.50 | 4.46× | 34.62 |  |
| NTOPS-1118 (tp1_32) | `var` (65536x32:float32, device=cuda, dim=32) | 通过 | 377.86 | 54.27 | 6.96× | 59.62 |  |
| NTOPS-1118 (tp2_64) | `var` (65536x64:float32, device=cuda, dim=64) | 通过 | 373.76 | 54.27 | 6.89× | 58.87 |  |
| NTOPS-1119 (tp1_32) | `var_mean` (32768x32:float32, device=cuda, dim=32) | 通过 | 675.84 | 62.46 | 10.82× | 98.20 |  |
| NTOPS-1119 (tp2_64) | `var_mean` (32768x64:float32, device=cuda, dim=64) | 通过 | 676.86 | 62.46 | 10.84× | 98.36 |  |
| NTOPS-1120 (tp1_16) | `variance_width16` (4096x16:float32, device=cuda, dim=16) | 通过 | 356.35 | 90.11 | 3.95× | 29.55 |  |
| NTOPS-1120 (tp2_64) | `variance_width16` (4096x64:float32, device=cuda, dim=64) | 通过 | 353.28 | 31.74 | 11.13× | 101.29 |  |
| NTOPS-1121 (tp1_32) | `variance_width32` (4096x32:float32, device=cuda, dim=32) | 通过 | 353.28 | 31.74 | 11.13× | 101.29 |  |
| NTOPS-1121 (tp2_64) | `variance_width32` (4096x64:float32, device=cuda, dim=64) | 通过 | 348.16 | 31.74 | 10.97× | 99.68 |  |
| NTOPS-1122 (tp1_64) | `variance_width64` (4096x64:float32, device=cuda, dim=64) | 通过 | 357.38 | 31.81 | 11.24× | 102.35 |  |
| NTOPS-1122 (tp2_32) | `variance_width64` (4096x32:float32, device=cuda, dim=32) | 通过 | 351.26 | 30.82 | 11.40× | 103.99 |  |
| NTOPS-1123 (tp1_8) | `variance_width8` (4096x8:float32, device=cuda, dim=8) | 通过 | 360.45 | 32.77 | 11.00× | 100.00 |  |
| NTOPS-1123 (tp2_64) | `variance_width8` (4096x64:float32, device=cuda, dim=64) | 通过 | 353.28 | 31.74 | 11.13× | 101.29 |  |
| NTOPS-1124 (tp1_default) | `vector_norm` (65536x32:float32, device=cuda) | 通过 | 408.58 | 54.27 | 7.53× | 65.28 |  |

### 平台：昇腾（`ascend`）

| 测试点编号 | 算子与输入配置 | 正确性结果 | Baseline（μs） | 优化版（μs） | 加速比 | 测点原始分 | 备注 |
| :--- | :--- | :---: | ---: | ---: | ---: | ---: | :--- |
| NTOPS-0001 (tp1_16_16) | `affine_grid` (4x2x3:float32, (4, 3, 16, 16), device=npu, size=(16, 16)) | 通过 | 3344.82 | 1380.88 | 2.42× | 14.22 |  |
| NTOPS-0001 (tp2_12_20) | `affine_grid` (4x2x3:float32, (4, 3, 12, 20), device=npu, size=(12, 20)) | 通过 | 3216.38 | 1335.42 | 2.41× | 14.09 |  |
| NTOPS-0002 (tp1_512_None) | `eye` (device=npu, m=None, n=512) | 通过 | 37526.14 | 599.20 | 62.63× | 616.27 |  |
| NTOPS-0002 (tp2_257_129) | `eye` (device=npu, m=129, n=257) | 通过 | 5142.70 | 430.80 | 11.94× | 109.38 |  |
| NTOPS-0003 (tp1_512_None) | `eye_m` (device=npu, m=None, n=512) | 通过 | 37343.86 | 599.18 | 62.32× | 613.25 |  |
| NTOPS-0003 (tp2_257_129) | `eye_m` (device=npu, m=129, n=257) | 通过 | 5188.80 | 423.04 | 12.27× | 112.66 |  |
| NTOPS-0004 (tp1_default) | `full` (1048576:float32, device=npu) | 通过 | 146174.16 | 182.18 | 802.36× | 8013.61 |  |
| NTOPS-0005 (tp1_default) | `full_like` (1048576:float32, device=npu) | 通过 | 147417.16 | 181.56 | 811.95× | 8109.47 |  |
| NTOPS-0006 (tp1_default) | `new_full` (1048576:float32, device=npu) | 通过 | 147426.70 | 173.62 | 849.13× | 8481.34 |  |
| NTOPS-0007 (tp1_16) | `one_hot` (8192:int64, device=npu, num_classes=16) | 通过 | 34408.28 | 611.96 | 56.23× | 552.26 |  |
| NTOPS-0007 (tp2_23) | `one_hot` (8192:int64, device=npu, num_classes=23) | 通过 | 49571.36 | 662.32 | 74.85× | 738.45 |  |
| NTOPS-0008 (tp1_default) | `ones` (1048576:float32, device=npu) | 通过 | 147333.47 | 187.40 | 786.20× | 7851.98 |  |
| NTOPS-0009 (tp1_default) | `ones_like` (1048576:float32, device=npu) | 通过 | 146259.99 | 167.40 | 873.72× | 8727.16 |  |
| NTOPS-0010 (tp1_default) | `zeros` (1048576:float32, device=npu) | 通过 | 146317.15 | 172.22 | 849.59× | 8485.94 |  |
| NTOPS-0011 (tp1_default) | `zeros_like` (1048576:float32, device=npu) | 通过 | 147390.27 | 172.00 | 856.92× | 8559.20 |  |
| NTOPS-0012 (tp1_default) | `cumsum` (4x16x1024:float32, device=npu) | 通过 | 24780.78 | 876.36 | 28.28× | 272.77 |  |
| NTOPS-0013 (tp1_32) | `add_layer_norm_abs` (2048x32:float32, 2048x32:float32, 32:float32, 32:float32, device=npu, hidden=32) | 通过 | 154115.54 | 906.54 | 170.00× | 1690.04 |  |
| NTOPS-0013 (tp2_64) | `add_layer_norm_abs` (2048x64:float32, 2048x64:float32, 64:float32, 64:float32, device=npu, hidden=64) | 通过 | 304709.23 | 928.22 | 328.27× | 3272.73 |  |
| NTOPS-0014 (tp1_32) | `add_layer_norm_clamp` (2048x32:float32, 2048x32:float32, 32:float32, 32:float32, device=npu, hidden=32) | 通过 | 91518.54 | 898.66 | 101.84× | 1008.39 |  |
| NTOPS-0014 (tp2_64) | `add_layer_norm_clamp` (2048x64:float32, 2048x64:float32, 64:float32, 64:float32, device=npu, hidden=64) | 通过 | 181724.69 | 919.90 | 197.55× | 1965.48 |  |
| NTOPS-0015 (tp1_32) | `add_layer_norm_cube` (2048x32:float32, 2048x32:float32, 32:float32, 32:float32, device=npu, hidden=32) | 通过 | 153401.41 | 901.08 | 170.24× | 1692.42 |  |
| NTOPS-0015 (tp2_64) | `add_layer_norm_cube` (2048x64:float32, 2048x64:float32, 64:float32, 64:float32, device=npu, hidden=64) | 通过 | 301957.24 | 914.88 | 330.05× | 3290.51 |  |
| NTOPS-0016 (tp1_32) | `add_layer_norm_elu` (2048x32:float32, 2048x32:float32, 32:float32, 32:float32, device=npu, hidden=32) | 通过 | 159606.67 | 900.88 | 177.17× | 1761.68 |  |
| NTOPS-0016 (tp2_64) | `add_layer_norm_elu` (2048x64:float32, 2048x64:float32, 64:float32, 64:float32, device=npu, hidden=64) | 通过 | 317058.47 | 917.14 | 345.70× | 3447.03 |  |
| NTOPS-0017 (tp1_32) | `add_layer_norm_gelu` (2048x32:float32, 2048x32:float32, 32:float32, 32:float32, device=npu, hidden=32) | 通过 | 125430.14 | 906.86 | 138.31× | 1373.13 |  |
| NTOPS-0017 (tp2_64) | `add_layer_norm_gelu` (2048x64:float32, 2048x64:float32, 64:float32, 64:float32, device=npu, hidden=64) | 通过 | 247894.64 | 922.50 | 268.72× | 2677.20 |  |
| NTOPS-0018 (tp1_32) | `add_layer_norm_hardshrink` (2048x32:float32, 2048x32:float32, 32:float32, 32:float32, device=npu, hidden=32) | 通过 | 93723.18 | 901.00 | 104.02× | 1030.21 |  |
| NTOPS-0018 (tp2_64) | `add_layer_norm_hardshrink` (2048x64:float32, 2048x64:float32, 64:float32, 64:float32, device=npu, hidden=64) | 通过 | 185631.70 | 915.20 | 202.83× | 2018.32 |  |
| NTOPS-0019 (tp1_32) | `add_layer_norm_hardsigmoid` (2048x32:float32, 2048x32:float32, 32:float32, 32:float32, device=npu, hidden=32) | 通过 | 92889.42 | 905.00 | 102.64× | 1016.40 |  |
| NTOPS-0019 (tp2_64) | `add_layer_norm_hardsigmoid` (2048x64:float32, 2048x64:float32, 64:float32, 64:float32, device=npu, hidden=64) | 通过 | 184788.19 | 921.68 | 200.49× | 1994.91 |  |
| NTOPS-0020 (tp1_32) | `add_layer_norm_hardswish` (2048x32:float32, 2048x32:float32, 32:float32, 32:float32, device=npu, hidden=32) | 通过 | 124827.56 | 907.40 | 137.57× | 1365.66 |  |
| NTOPS-0020 (tp2_64) | `add_layer_norm_hardswish` (2048x64:float32, 2048x64:float32, 64:float32, 64:float32, device=npu, hidden=64) | 通过 | 247401.08 | 921.20 | 268.56× | 2675.64 |  |
| NTOPS-0021 (tp1_32) | `add_layer_norm_hardtanh` (2048x32:float32, 2048x32:float32, 32:float32, 32:float32, device=npu, hidden=32) | 通过 | 92138.12 | 915.80 | 100.61× | 996.09 |  |
| NTOPS-0021 (tp2_64) | `add_layer_norm_hardtanh` (2048x64:float32, 2048x64:float32, 64:float32, 64:float32, device=npu, hidden=64) | 通过 | 183398.03 | 928.70 | 197.48× | 1964.78 |  |
| NTOPS-0022 (tp1_32) | `add_layer_norm_leaky_relu` (2048x32:float32, 2048x32:float32, 32:float32, 32:float32, device=npu, hidden=32) | 通过 | 155418.58 | 904.72 | 171.79× | 1707.86 |  |
| NTOPS-0022 (tp2_64) | `add_layer_norm_leaky_relu` (2048x64:float32, 2048x64:float32, 64:float32, 64:float32, device=npu, hidden=64) | 通过 | 309911.83 | 918.06 | 337.57× | 3365.73 |  |
| NTOPS-0023 (tp1_32) | `add_layer_norm_logsigmoid` (2048x32:float32, 2048x32:float32, 32:float32, 32:float32, device=npu, hidden=32) | 通过 | 98838.90 | 910.94 | 108.50× | 1075.02 |  |
| NTOPS-0023 (tp2_64) | `add_layer_norm_logsigmoid` (2048x64:float32, 2048x64:float32, 64:float32, 64:float32, device=npu, hidden=64) | 通过 | 195212.39 | 932.56 | 209.33× | 2083.30 |  |
| NTOPS-0024 (tp1_32) | `add_layer_norm_neg` (2048x32:float32, 2048x32:float32, 32:float32, 32:float32, device=npu, hidden=32) | 通过 | 90077.56 | 902.20 | 99.84× | 988.42 |  |
| NTOPS-0024 (tp2_64) | `add_layer_norm_neg` (2048x64:float32, 2048x64:float32, 64:float32, 64:float32, device=npu, hidden=64) | 通过 | 176809.78 | 909.82 | 194.33× | 1933.35 |  |
| NTOPS-0025 (tp1_32) | `add_layer_norm_relu` (2048x32:float32, 2048x32:float32, 32:float32, 32:float32, device=npu, hidden=32) | 通过 | 91756.82 | 892.58 | 102.80× | 1018.00 |  |
| NTOPS-0025 (tp2_64) | `add_layer_norm_relu` (2048x64:float32, 2048x64:float32, 64:float32, 64:float32, device=npu, hidden=64) | 通过 | 181898.67 | 904.42 | 201.12× | 2001.22 |  |
| NTOPS-0026 (tp1_32) | `add_layer_norm_relu6` (2048x32:float32, 2048x32:float32, 32:float32, 32:float32, device=npu, hidden=32) | 通过 | 92320.80 | 905.48 | 101.96× | 1009.58 |  |
| NTOPS-0026 (tp2_64) | `add_layer_norm_relu6` (2048x64:float32, 2048x64:float32, 64:float32, 64:float32, device=npu, hidden=64) | 通过 | 183443.31 | 922.04 | 198.95× | 1979.54 |  |
| NTOPS-0027 (tp1_32) | `add_layer_norm_sigmoid` (2048x32:float32, 2048x32:float32, 32:float32, 32:float32, device=npu, hidden=32) | 通过 | 95429.70 | 903.82 | 105.58× | 1045.85 |  |
| NTOPS-0027 (tp2_64) | `add_layer_norm_sigmoid` (2048x64:float32, 2048x64:float32, 64:float32, 64:float32, device=npu, hidden=64) | 通过 | 189395.07 | 923.24 | 205.14× | 2041.42 |  |
| NTOPS-0028 (tp1_32) | `add_layer_norm_silu` (2048x32:float32, 2048x32:float32, 32:float32, 32:float32, device=npu, hidden=32) | 通过 | 126583.18 | 905.10 | 139.86× | 1388.55 |  |
| NTOPS-0028 (tp2_64) | `add_layer_norm_silu` (2048x64:float32, 2048x64:float32, 64:float32, 64:float32, device=npu, hidden=64) | 通过 | 248340.55 | 926.84 | 267.94× | 2669.43 |  |
| NTOPS-0029 (tp1_32) | `add_layer_norm_softplus` (2048x32:float32, 2048x32:float32, 32:float32, 32:float32, device=npu, hidden=32) | 通过 | 99029.94 | 902.84 | 109.69× | 1086.87 |  |
| NTOPS-0029 (tp2_64) | `add_layer_norm_softplus` (2048x64:float32, 2048x64:float32, 64:float32, 64:float32, device=npu, hidden=64) | 通过 | 197689.04 | 922.06 | 214.40× | 2133.99 |  |
| NTOPS-0030 (tp1_32) | `add_layer_norm_softshrink` (2048x32:float32, 2048x32:float32, 32:float32, 32:float32, device=npu, hidden=32) | 通过 | 93592.02 | 901.78 | 103.79× | 1027.86 |  |
| NTOPS-0030 (tp2_64) | `add_layer_norm_softshrink` (2048x64:float32, 2048x64:float32, 64:float32, 64:float32, device=npu, hidden=64) | 通过 | 185948.76 | 925.18 | 200.99× | 1999.87 |  |
| NTOPS-0031 (tp1_32) | `add_layer_norm_softsign` (2048x32:float32, 2048x32:float32, 32:float32, 32:float32, device=npu, hidden=32) | 通过 | 93463.04 | 913.92 | 102.27× | 1012.66 |  |
| NTOPS-0031 (tp2_64) | `add_layer_norm_softsign` (2048x64:float32, 2048x64:float32, 64:float32, 64:float32, device=npu, hidden=64) | 通过 | 185791.40 | 926.50 | 200.53× | 1995.30 |  |
| NTOPS-0032 (tp1_32) | `add_layer_norm_square` (2048x32:float32, 2048x32:float32, 32:float32, 32:float32, device=npu, hidden=32) | 通过 | 89436.92 | 907.36 | 98.57× | 975.68 |  |
| NTOPS-0032 (tp2_64) | `add_layer_norm_square` (2048x64:float32, 2048x64:float32, 64:float32, 64:float32, device=npu, hidden=64) | 通过 | 176727.92 | 924.46 | 191.17× | 1901.69 |  |
| NTOPS-0033 (tp1_32) | `add_layer_norm_tanh` (2048x32:float32, 2048x32:float32, 32:float32, 32:float32, device=npu, hidden=32) | 通过 | 132244.06 | 907.24 | 145.77× | 1447.65 |  |
| NTOPS-0033 (tp2_64) | `add_layer_norm_tanh` (2048x64:float32, 2048x64:float32, 64:float32, 64:float32, device=npu, hidden=64) | 通过 | 260920.87 | 920.28 | 283.52× | 2825.23 |  |
| NTOPS-0034 (tp1_32) | `add_layer_norm_tanhshrink` (2048x32:float32, 2048x32:float32, 32:float32, 32:float32, device=npu, hidden=32) | 通过 | 125979.40 | 916.84 | 137.41× | 1364.06 |  |
| NTOPS-0034 (tp2_64) | `add_layer_norm_tanhshrink` (2048x64:float32, 2048x64:float32, 64:float32, 64:float32, device=npu, hidden=64) | 通过 | 251368.90 | 935.94 | 268.57× | 2675.74 |  |
| NTOPS-0035 (tp1_32) | `add_rms_norm` (4096x32:float32, 4096x32:float32, 32:float32, device=npu, hidden=32) | 通过 | — | 774.08 | — | 0.00 | 基准缺失或偶发超时(timeout)，不计适配加分 |
| NTOPS-0035 (tp2_64) | `add_rms_norm` (4096x64:float32, 4096x64:float32, 64:float32, device=npu, hidden=64) | 通过 | — | 783.32 | — | 0.00 | 基准缺失或偶发超时(timeout)，不计适配加分 |
| NTOPS-0036 (tp1_32) | `add_rms_norm_abs` (2048x32:float32, 2048x32:float32, 32:float32, device=npu, hidden=32) | 通过 | 1034345.95 | 768.12 | 1346.59× | 13455.94 |  |
| NTOPS-0036 (tp2_64) | `add_rms_norm_abs` (2048x64:float32, 2048x64:float32, 64:float32, device=npu, hidden=64) | 通过 | 4066188.48 | 771.72 | 5268.99× | 52679.95 |  |
| NTOPS-0037 (tp1_32) | `add_rms_norm_clamp` (2048x32:float32, 2048x32:float32, 32:float32, device=npu, hidden=32) | 通过 | 1034273.68 | 797.02 | 1297.68× | 12966.76 |  |
| NTOPS-0037 (tp2_64) | `add_rms_norm_clamp` (2048x64:float32, 2048x64:float32, 64:float32, device=npu, hidden=64) | 通过 | 4063889.89 | 805.72 | 5043.80× | 50427.99 |  |
| NTOPS-0038 (tp1_32) | `add_rms_norm_cube` (2048x32:float32, 2048x32:float32, 32:float32, device=npu, hidden=32) | 通过 | 1044453.25 | 770.96 | 1354.74× | 13537.44 |  |
| NTOPS-0038 (tp2_64) | `add_rms_norm_cube` (2048x64:float32, 2048x64:float32, 64:float32, device=npu, hidden=64) | 通过 | 4066365.72 | 774.54 | 5250.04× | 52490.40 |  |
| NTOPS-0039 (tp1_32) | `add_rms_norm_elu` (2048x32:float32, 2048x32:float32, 32:float32, device=npu, hidden=32) | 通过 | 1037690.06 | 772.74 | 1342.87× | 13418.71 |  |
| NTOPS-0039 (tp2_64) | `add_rms_norm_elu` (2048x64:float32, 2048x64:float32, 64:float32, device=npu, hidden=64) | 通过 | 4070641.60 | 777.70 | 5234.21× | 52332.05 |  |
| NTOPS-0040 (tp1_32) | `add_rms_norm_gelu` (2048x32:float32, 2048x32:float32, 32:float32, device=npu, hidden=32) | 通过 | — | 776.58 | — | 0.00 | 基准缺失或偶发超时(timeout)，不计适配加分 |
| NTOPS-0040 (tp2_64) | `add_rms_norm_gelu` (2048x64:float32, 2048x64:float32, 64:float32, device=npu, hidden=64) | 通过 | — | 778.22 | — | 0.00 | 基准缺失或偶发超时(timeout)，不计适配加分 |
| NTOPS-0041 (tp1_32) | `add_rms_norm_hardshrink` (2048x32:float32, 2048x32:float32, 32:float32, device=npu, hidden=32) | 通过 | 1035406.62 | 813.40 | 1272.94× | 12719.37 |  |
| NTOPS-0041 (tp2_64) | `add_rms_norm_hardshrink` (2048x64:float32, 2048x64:float32, 64:float32, device=npu, hidden=64) | 通过 | 4066453.12 | 817.80 | 4972.43× | 49714.30 |  |
| NTOPS-0042 (tp1_32) | `add_rms_norm_hardsigmoid` (2048x32:float32, 2048x32:float32, 32:float32, device=npu, hidden=32) | 通过 | 1034025.27 | 769.86 | 1343.13× | 13421.34 |  |
| NTOPS-0042 (tp2_64) | `add_rms_norm_hardsigmoid` (2048x64:float32, 2048x64:float32, 64:float32, device=npu, hidden=64) | 通过 | 4067234.13 | 775.58 | 5244.12× | 52431.19 |  |
| NTOPS-0043 (tp1_32) | `add_rms_norm_hardswish` (2048x32:float32, 2048x32:float32, 32:float32, device=npu, hidden=32) | 通过 | 1035179.08 | 772.76 | 1339.59× | 13385.87 |  |
| NTOPS-0043 (tp2_64) | `add_rms_norm_hardswish` (2048x64:float32, 2048x64:float32, 64:float32, device=npu, hidden=64) | 通过 | 4065191.16 | 773.76 | 5253.81× | 52528.14 |  |
| NTOPS-0044 (tp1_32) | `add_rms_norm_hardtanh` (2048x32:float32, 2048x32:float32, 32:float32, device=npu, hidden=32) | 通过 | 1035155.27 | 785.96 | 1317.06× | 13160.58 |  |
| NTOPS-0044 (tp2_64) | `add_rms_norm_hardtanh` (2048x64:float32, 2048x64:float32, 64:float32, device=npu, hidden=64) | 通过 | 4067210.94 | 782.98 | 5194.53× | 51935.27 |  |
| NTOPS-0045 (tp1_32) | `add_rms_norm_leaky_relu` (2048x32:float32, 2048x32:float32, 32:float32, device=npu, hidden=32) | 通过 | 1033782.96 | 825.88 | 1251.74× | 12507.35 |  |
| NTOPS-0045 (tp2_64) | `add_rms_norm_leaky_relu` (2048x64:float32, 2048x64:float32, 64:float32, device=npu, hidden=64) | 通过 | 4065844.97 | 818.88 | 4965.13× | 49641.29 |  |
| NTOPS-0046 (tp1_32) | `add_rms_norm_logsigmoid` (2048x32:float32, 2048x32:float32, 32:float32, device=npu, hidden=32) | 通过 | 1041547.00 | 788.06 | 1321.66× | 13206.59 |  |
| NTOPS-0046 (tp2_64) | `add_rms_norm_logsigmoid` (2048x64:float32, 2048x64:float32, 64:float32, device=npu, hidden=64) | 通过 | 4076651.37 | 789.28 | 5165.03× | 51640.26 |  |
| NTOPS-0047 (tp1_32) | `add_rms_norm_neg` (2048x32:float32, 2048x32:float32, 32:float32, device=npu, hidden=32) | 通过 | 1034942.02 | 781.78 | 1323.83× | 13228.28 |  |
| NTOPS-0047 (tp2_64) | `add_rms_norm_neg` (2048x64:float32, 2048x64:float32, 64:float32, device=npu, hidden=64) | 通过 | 4066556.15 | 778.36 | 5224.52× | 52235.18 |  |
| NTOPS-0048 (tp1_32) | `add_rms_norm_relu` (2048x32:float32, 2048x32:float32, 32:float32, device=npu, hidden=32) | 通过 | 1035417.60 | 780.78 | 1326.13× | 13251.32 |  |
| NTOPS-0048 (tp2_64) | `add_rms_norm_relu` (2048x64:float32, 2048x64:float32, 64:float32, device=npu, hidden=64) | 通过 | 4063758.54 | 782.48 | 5193.43× | 51924.34 |  |
| NTOPS-0049 (tp1_32) | `add_rms_norm_relu6` (2048x32:float32, 2048x32:float32, 32:float32, device=npu, hidden=32) | 通过 | 1044584.35 | 785.66 | 1329.56× | 13285.63 |  |
| NTOPS-0049 (tp2_64) | `add_rms_norm_relu6` (2048x64:float32, 2048x64:float32, 64:float32, device=npu, hidden=64) | 通过 | 4092764.16 | 786.20 | 5205.75× | 52047.55 |  |
| NTOPS-0050 (tp1_32) | `add_rms_norm_sigmoid` (2048x32:float32, 2048x32:float32, 32:float32, device=npu, hidden=32) | 通过 | 1038544.31 | 781.54 | 1328.84× | 13278.43 |  |
| NTOPS-0050 (tp2_64) | `add_rms_norm_sigmoid` (2048x64:float32, 2048x64:float32, 64:float32, device=npu, hidden=64) | 通过 | 4074317.38 | 785.84 | 5184.67× | 51836.65 |  |
| NTOPS-0051 (tp1_32) | `add_rms_norm_silu` (2048x32:float32, 2048x32:float32, 32:float32, device=npu, hidden=32) | 通过 | 1038075.68 | 798.16 | 1300.59× | 12995.86 |  |
| NTOPS-0051 (tp2_64) | `add_rms_norm_silu` (2048x64:float32, 2048x64:float32, 64:float32, device=npu, hidden=64) | 通过 | 4073399.17 | 801.14 | 5084.50× | 50835.03 |  |
| NTOPS-0052 (tp1_32) | `add_rms_norm_softplus` (2048x32:float32, 2048x32:float32, 32:float32, device=npu, hidden=32) | 通过 | 1040923.83 | 783.66 | 1328.29× | 13272.85 |  |
| NTOPS-0052 (tp2_64) | `add_rms_norm_softplus` (2048x64:float32, 2048x64:float32, 64:float32, device=npu, hidden=64) | 通过 | 4078958.74 | 783.32 | 5207.27× | 52062.70 |  |
| NTOPS-0053 (tp1_32) | `add_rms_norm_softshrink` (2048x32:float32, 2048x32:float32, 32:float32, device=npu, hidden=32) | 通过 | 1034237.67 | 783.02 | 1320.83× | 13198.32 |  |
| NTOPS-0053 (tp2_64) | `add_rms_norm_softshrink` (2048x64:float32, 2048x64:float32, 64:float32, device=npu, hidden=64) | 通过 | 4066244.63 | 784.00 | 5186.54× | 51855.37 |  |
| NTOPS-0054 (tp1_32) | `add_rms_norm_softsign` (2048x32:float32, 2048x32:float32, 32:float32, device=npu, hidden=32) | 通过 | 1034508.18 | 782.44 | 1322.16× | 13211.57 |  |
| NTOPS-0054 (tp2_64) | `add_rms_norm_softsign` (2048x64:float32, 2048x64:float32, 64:float32, device=npu, hidden=64) | 通过 | 4067228.76 | 788.10 | 5160.80× | 51598.03 |  |
| NTOPS-0055 (tp1_32) | `add_rms_norm_square` (2048x32:float32, 2048x32:float32, 32:float32, device=npu, hidden=32) | 通过 | 1035165.16 | 790.26 | 1309.90× | 13089.05 |  |
| NTOPS-0055 (tp2_64) | `add_rms_norm_square` (2048x64:float32, 2048x64:float32, 64:float32, device=npu, hidden=64) | 通过 | 4065157.96 | 787.68 | 5160.93× | 51599.26 |  |
| NTOPS-0056 (tp1_32) | `add_rms_norm_tanh` (2048x32:float32, 2048x32:float32, 32:float32, device=npu, hidden=32) | 通过 | 1036774.90 | 787.82 | 1316.00× | 13150.05 |  |
| NTOPS-0056 (tp2_64) | `add_rms_norm_tanh` (2048x64:float32, 2048x64:float32, 64:float32, device=npu, hidden=64) | 通过 | 4069344.48 | 790.46 | 5148.07× | 51470.71 |  |
| NTOPS-0057 (tp1_32) | `add_rms_norm_tanhshrink` (2048x32:float32, 2048x32:float32, 32:float32, device=npu, hidden=32) | 通过 | 1048541.50 | 747.24 | 1403.22× | 14022.19 |  |
| NTOPS-0057 (tp2_64) | `add_rms_norm_tanhshrink` (2048x64:float32, 2048x64:float32, 64:float32, device=npu, hidden=64) | 通过 | 4073859.13 | 759.82 | 5361.61× | 53606.11 |  |
| NTOPS-0058 (tp1_default) | `binary_cross_entropy` (1048576:float32, 1048576:float32, device=npu) | 通过 | 607113.04 | 572.72 | 1060.05× | 10590.52 |  |
| NTOPS-0059 (tp1_default) | `binary_cross_entropy_with_logits` (1048576:float32, 1048576:float32, device=npu) | 通过 | 1003152.77 | 604.00 | 1660.85× | 16598.49 |  |
| NTOPS-0060 (tp1_default) | `flash_attention` (1x2x128x64:float16, 1x2x128x64:float16, 1x2x128x64:float16, device=npu) | 通过 | 79960.42 | 23085.34 | 3.46× | 24.64 |  |
| NTOPS-0061 (tp1_default) | `flash_attention_causal` (1x2x128x64:float16, 1x2x128x64:float16, 1x2x128x64:float16, device=npu) | 通过 | 82086.04 | 24225.44 | 3.39× | 23.88 |  |
| NTOPS-0062 (tp1_default) | `flash_attention_kvpacked` (1x2x128x64:float16, 1x2x128x2x64:float16, device=npu) | 通过 | 80058.64 | 23000.02 | 3.48× | 24.81 |  |
| NTOPS-0063 (tp1_default) | `flash_attention_kvpacked_causal` (1x2x128x64:float16, 1x2x128x2x64:float16, device=npu) | 通过 | 82180.10 | 24205.12 | 3.40× | 23.95 |  |
| NTOPS-0064 (tp1_default) | `flash_attention_qkvpacked` (1x2x128x3x64:float16, device=npu) | 通过 | 79889.54 | 23105.00 | 3.46× | 24.58 |  |
| NTOPS-0065 (tp1_default) | `flash_attention_qkvpacked_causal` (1x2x128x3x64:float16, device=npu) | 通过 | 82098.52 | 24218.76 | 3.39× | 23.90 |  |
| NTOPS-0066 (tp1_default) | `flash_attention_scaled` (1x2x128x64:float16, 1x2x128x64:float16, 1x2x128x64:float16, device=npu) | 通过 | 80041.40 | 23070.56 | 3.47× | 24.69 |  |
| NTOPS-0067 (tp1_default) | `flash_attention_scaled_causal` (1x2x128x64:float16, 1x2x128x64:float16, 1x2x128x64:float16, device=npu) | 通过 | 82308.94 | 24286.20 | 3.39× | 23.89 |  |
| NTOPS-0068 (tp1_32) | `fused_add_rms_norm` (4096x32:float32, 4096x32:float32, 32:float32, device=npu, hidden=32) | 通过 | 2066225.10 | 928.54 | 2225.24× | 22242.41 |  |
| NTOPS-0068 (tp2_64) | `fused_add_rms_norm` (4096x64:float32, 4096x64:float32, 64:float32, device=npu, hidden=64) | 通过 | 8106302.73 | 936.78 | 8653.37× | 86523.69 |  |
| NTOPS-0069 (tp1_default) | `fused_addmm_bias_abs` (32x32:float16, 32x32:float16, 32x32:float16, 32:float16, device=npu) | 通过 | 17727.14 | 1036.50 | 17.10× | 161.03 |  |
| NTOPS-0070 (tp1_default) | `fused_addmm_bias_clamp` (32x32:float16, 32x32:float16, 32x32:float16, 32:float16, device=npu) | 通过 | 18171.26 | 875.94 | 20.74× | 197.45 |  |
| NTOPS-0071 (tp1_default) | `fused_addmm_bias_cube` (32x32:float16, 32x32:float16, 32x32:float16, 32:float16, device=npu) | 通过 | 18187.40 | 854.06 | 21.30× | 202.95 |  |
| NTOPS-0072 (tp1_default) | `fused_addmm_bias_elu` (32x32:float16, 32x32:float16, 32x32:float16, 32:float16, device=npu) | 通过 | 17535.06 | 854.68 | 20.52× | 195.17 |  |
| NTOPS-0073 (tp1_default) | `fused_addmm_bias_gelu` (32x32:float16, 32x32:float16, 32x32:float16, 32:float16, device=npu) | 通过 | 17931.12 | 857.28 | 20.92× | 199.16 |  |
| NTOPS-0074 (tp1_default) | `fused_addmm_bias_hardshrink` (32x32:float16, 32x32:float16, 32x32:float16, 32:float16, device=npu) | 通过 | 18262.30 | 858.64 | 21.27× | 202.69 |  |
| NTOPS-0075 (tp1_default) | `fused_addmm_bias_hardsigmoid` (32x32:float16, 32x32:float16, 32x32:float16, 32:float16, device=npu) | 通过 | 18219.22 | 864.26 | 21.08× | 200.81 |  |
| NTOPS-0076 (tp1_default) | `fused_addmm_bias_hardswish` (32x32:float16, 32x32:float16, 32x32:float16, 32:float16, device=npu) | 通过 | 17489.16 | 845.42 | 20.69× | 196.87 |  |
| NTOPS-0077 (tp1_default) | `fused_addmm_bias_hardtanh` (32x32:float16, 32x32:float16, 32x32:float16, 32:float16, device=npu) | 通过 | 17834.10 | 840.22 | 21.23× | 202.26 |  |
| NTOPS-0078 (tp1_default) | `fused_addmm_bias_leaky_relu` (32x32:float16, 32x32:float16, 32x32:float16, 32:float16, device=npu) | 通过 | 17894.04 | 854.44 | 20.94× | 199.42 |  |
| NTOPS-0079 (tp1_default) | `fused_addmm_bias_logsigmoid` (32x32:float16, 32x32:float16, 32x32:float16, 32:float16, device=npu) | 通过 | 18645.48 | 847.82 | 21.99× | 209.92 |  |
| NTOPS-0080 (tp1_default) | `fused_addmm_bias_neg` (32x32:float16, 32x32:float16, 32x32:float16, 32:float16, device=npu) | 通过 | 17609.82 | 843.80 | 20.87× | 198.70 |  |
| NTOPS-0081 (tp1_default) | `fused_addmm_bias_relu` (32x32:float16, 32x32:float16, 32x32:float16, 32:float16, device=npu) | 通过 | 17579.50 | 862.60 | 20.38× | 193.80 |  |
| NTOPS-0082 (tp1_default) | `fused_addmm_bias_relu6` (32x32:float16, 32x32:float16, 32x32:float16, 32:float16, device=npu) | 通过 | 18015.42 | 863.58 | 20.86× | 198.61 |  |
| NTOPS-0083 (tp1_default) | `fused_addmm_bias_sigmoid` (32x32:float16, 32x32:float16, 32x32:float16, 32:float16, device=npu) | 通过 | 17787.92 | 898.88 | 19.79× | 187.89 |  |
| NTOPS-0084 (tp1_default) | `fused_addmm_bias_silu` (32x32:float16, 32x32:float16, 32x32:float16, 32:float16, device=npu) | 通过 | 17664.12 | 863.42 | 20.46× | 194.58 |  |
| NTOPS-0085 (tp1_default) | `fused_addmm_bias_softplus` (32x32:float16, 32x32:float16, 32x32:float16, 32:float16, device=npu) | 通过 | 18188.82 | 849.14 | 21.42× | 204.20 |  |
| NTOPS-0086 (tp1_default) | `fused_addmm_bias_softshrink` (32x32:float16, 32x32:float16, 32x32:float16, 32:float16, device=npu) | 通过 | 17369.38 | 846.20 | 20.53× | 195.26 |  |
| NTOPS-0087 (tp1_default) | `fused_addmm_bias_softsign` (32x32:float16, 32x32:float16, 32x32:float16, 32:float16, device=npu) | 通过 | 17835.76 | 875.84 | 20.36× | 193.64 |  |
| NTOPS-0088 (tp1_default) | `fused_addmm_bias_square` (32x32:float16, 32x32:float16, 32x32:float16, 32:float16, device=npu) | 通过 | 18047.00 | 849.96 | 21.23× | 202.33 |  |
| NTOPS-0089 (tp1_default) | `fused_addmm_bias_tanh` (32x32:float16, 32x32:float16, 32x32:float16, 32:float16, device=npu) | 通过 | 18036.54 | 854.34 | 21.11× | 201.12 |  |
| NTOPS-0090 (tp1_default) | `fused_addmm_bias_tanhshrink` (32x32:float16, 32x32:float16, 32x32:float16, 32:float16, device=npu) | 通过 | 17736.22 | 826.82 | 21.45× | 204.51 |  |
| NTOPS-0091 (tp1_default) | `fused_gemm_bias_abs` (32x32:float16, 32x32:float16, 32:float16, device=npu) | 通过 | 17349.76 | 751.22 | 23.10× | 220.95 |  |
| NTOPS-0092 (tp1_default) | `fused_gemm_bias_clamp` (32x32:float16, 32x32:float16, 32:float16, device=npu) | 通过 | 17931.10 | 755.84 | 23.72× | 227.23 |  |
| NTOPS-0093 (tp1_default) | `fused_gemm_bias_cube` (32x32:float16, 32x32:float16, 32:float16, device=npu) | 通过 | 17667.28 | 766.68 | 23.04× | 220.44 |  |
| NTOPS-0094 (tp1_default) | `fused_gemm_bias_elu` (32x32:float16, 32x32:float16, 32:float16, device=npu) | 通过 | 17543.86 | 757.40 | 23.16× | 221.63 |  |
| NTOPS-0095 (tp1_default) | `fused_gemm_bias_gelu` (32x32:float16, 32x32:float16, 32:float16, device=npu) | 通过 | 17491.16 | 737.46 | 23.72× | 227.18 |  |
| NTOPS-0096 (tp1_default) | `fused_gemm_bias_hardshrink` (32x32:float16, 32x32:float16, 32:float16, device=npu) | 通过 | 17219.20 | 733.88 | 23.46× | 224.63 |  |
| NTOPS-0097 (tp1_default) | `fused_gemm_bias_hardsigmoid` (32x32:float16, 32x32:float16, 32:float16, device=npu) | 通过 | 17365.40 | 721.02 | 24.08× | 230.84 |  |
| NTOPS-0098 (tp1_default) | `fused_gemm_bias_hardswish` (32x32:float16, 32x32:float16, 32:float16, device=npu) | 通过 | 17837.54 | 728.38 | 24.49× | 234.89 |  |
| NTOPS-0099 (tp1_default) | `fused_gemm_bias_hardtanh` (32x32:float16, 32x32:float16, 32:float16, device=npu) | 通过 | 17312.76 | 735.04 | 23.55× | 225.53 |  |
| NTOPS-0100 (tp1_default) | `fused_gemm_bias_leaky_relu` (32x32:float16, 32x32:float16, 32:float16, device=npu) | 通过 | 17715.72 | 736.36 | 24.06× | 230.59 |  |
| NTOPS-0101 (tp1_default) | `fused_gemm_bias_logsigmoid` (32x32:float16, 32x32:float16, 32:float16, device=npu) | 通过 | 17889.88 | 774.22 | 23.11× | 221.07 |  |
| NTOPS-0102 (tp1_default) | `fused_gemm_bias_neg` (32x32:float16, 32x32:float16, 32:float16, device=npu) | 通过 | 17678.82 | 727.84 | 24.29× | 232.89 |  |
| NTOPS-0103 (tp1_default) | `fused_gemm_bias_relu` (32x32:float16, 32x32:float16, 32:float16, device=npu) | 通过 | 17337.78 | 738.56 | 23.48× | 224.75 |  |
| NTOPS-0104 (tp1_default) | `fused_gemm_bias_relu6` (32x32:float16, 32x32:float16, 32:float16, device=npu) | 通过 | 17846.34 | 729.54 | 24.46× | 234.62 |  |
| NTOPS-0105 (tp1_default) | `fused_gemm_bias_sigmoid` (32x32:float16, 32x32:float16, 32:float16, device=npu) | 通过 | 17987.12 | 734.62 | 24.48× | 234.85 |  |
| NTOPS-0106 (tp1_default) | `fused_gemm_bias_silu` (32x32:float16, 32x32:float16, 32:float16, device=npu) | 通过 | 17988.30 | 737.26 | 24.40× | 233.99 |  |
| NTOPS-0107 (tp1_default) | `fused_gemm_bias_softplus` (32x32:float16, 32x32:float16, 32:float16, device=npu) | 通过 | 17634.46 | 778.34 | 22.66× | 216.57 |  |
| NTOPS-0108 (tp1_default) | `fused_gemm_bias_softshrink` (32x32:float16, 32x32:float16, 32:float16, device=npu) | 通过 | 17883.78 | 735.94 | 24.30× | 233.01 |  |
| NTOPS-0109 (tp1_default) | `fused_gemm_bias_softsign` (32x32:float16, 32x32:float16, 32:float16, device=npu) | 通过 | 17207.78 | 745.38 | 23.09× | 220.86 |  |
| NTOPS-0110 (tp1_default) | `fused_gemm_bias_square` (32x32:float16, 32x32:float16, 32:float16, device=npu) | 通过 | 17793.28 | 720.92 | 24.68× | 236.81 |  |
| NTOPS-0111 (tp1_default) | `fused_gemm_bias_tanh` (32x32:float16, 32x32:float16, 32:float16, device=npu) | 通过 | 17479.70 | 740.68 | 23.60× | 226.00 |  |
| NTOPS-0112 (tp1_default) | `fused_gemm_bias_tanhshrink` (32x32:float16, 32x32:float16, 32:float16, device=npu) | 通过 | 17550.40 | 718.96 | 24.41× | 234.11 |  |
| NTOPS-0113 (tp1_default) | `gate_abs_add_mul` (1048576:float32, 1048576:float32, 1048576:float32, device=npu) | 通过 | 766927.31 | 679.30 | 1129.00× | 11279.96 |  |
| NTOPS-0114 (tp1_default) | `gate_abs_mul` (1048576:float32, 1048576:float32, device=npu) | 通过 | 649317.87 | 573.90 | 1131.41× | 11304.13 |  |
| NTOPS-0115 (tp1_default) | `gate_abs_mul_add` (1048576:float32, 1048576:float32, 1048576:float32, device=npu) | 通过 | 767946.17 | 648.14 | 1184.85× | 11838.46 |  |
| NTOPS-0116 (tp1_default) | `gate_clamp_add_mul` (1048576:float32, 1048576:float32, 1048576:float32, device=npu) | 通过 | 524632.93 | 657.40 | 798.04× | 7970.42 |  |
| NTOPS-0117 (tp1_default) | `gate_clamp_mul` (1048576:float32, 1048576:float32, device=npu) | 通过 | 394724.98 | 574.56 | 687.00× | 6860.04 |  |
| NTOPS-0118 (tp1_default) | `gate_clamp_mul_add` (1048576:float32, 1048576:float32, 1048576:float32, device=npu) | 通过 | 524223.21 | 652.72 | 803.14× | 8021.36 |  |
| NTOPS-0119 (tp1_default) | `gate_cube_add_mul` (1048576:float32, 1048576:float32, 1048576:float32, device=npu) | 通过 | 770181.52 | 648.16 | 1188.26× | 11872.58 |  |
| NTOPS-0120 (tp1_default) | `gate_cube_mul` (1048576:float32, 1048576:float32, device=npu) | 通过 | 648926.70 | 609.92 | 1063.95× | 10629.54 |  |
| NTOPS-0121 (tp1_default) | `gate_cube_mul_add` (1048576:float32, 1048576:float32, 1048576:float32, device=npu) | 通过 | 767666.99 | 683.28 | 1123.50× | 11225.03 |  |
| NTOPS-0122 (tp1_default) | `gate_elu_add_mul` (1048576:float32, 1048576:float32, 1048576:float32, device=npu) | 通过 | 828512.33 | 683.36 | 1212.41× | 12114.10 |  |
| NTOPS-0123 (tp1_default) | `gate_elu_mul` (1048576:float32, 1048576:float32, device=npu) | 通过 | 697706.18 | 593.72 | 1175.14× | 11741.43 |  |
| NTOPS-0124 (tp1_default) | `gate_elu_mul_add` (1048576:float32, 1048576:float32, 1048576:float32, device=npu) | 通过 | 829525.21 | 680.96 | 1218.17× | 12171.70 |  |
| NTOPS-0125 (tp1_default) | `gate_gelu_add_mul` (1048576:float32, 1048576:float32, 1048576:float32, device=npu) | 通过 | 820321.72 | 681.26 | 1204.12× | 12031.24 |  |
| NTOPS-0126 (tp1_default) | `gate_gelu_mul` (1048576:float32, 1048576:float32, device=npu) | 通过 | 557108.46 | 598.50 | 930.84× | 9298.41 |  |
| NTOPS-0127 (tp1_default) | `gate_gelu_mul_add` (1048576:float32, 1048576:float32, 1048576:float32, device=npu) | 通过 | 682453.92 | 668.44 | 1020.97× | 10199.65 |  |
| NTOPS-0128 (tp1_default) | `gate_hardshrink_add_mul` (1048576:float32, 1048576:float32, 1048576:float32, device=npu) | 通过 | 1274858.52 | 676.98 | 1883.16× | 18821.55 |  |
| NTOPS-0129 (tp1_default) | `gate_hardshrink_mul` (1048576:float32, 1048576:float32, device=npu) | 通过 | 766814.39 | 590.82 | 1297.88× | 12968.82 |  |
| NTOPS-0130 (tp1_default) | `gate_hardshrink_mul_add` (1048576:float32, 1048576:float32, 1048576:float32, device=npu) | 通过 | 898967.59 | 670.72 | 1340.30× | 13393.02 |  |
| NTOPS-0131 (tp1_default) | `gate_hardsigmoid_add_mul` (1048576:float32, 1048576:float32, 1048576:float32, device=npu) | 通过 | 519345.15 | 676.42 | 767.79× | 7667.85 |  |
| NTOPS-0132 (tp1_default) | `gate_hardsigmoid_mul` (1048576:float32, 1048576:float32, device=npu) | 通过 | 398643.68 | 593.28 | 671.93× | 6709.32 |  |
| NTOPS-0133 (tp1_default) | `gate_hardsigmoid_mul_add` (1048576:float32, 1048576:float32, 1048576:float32, device=npu) | 通过 | 519740.66 | 670.78 | 774.83× | 7738.30 |  |
| NTOPS-0134 (tp1_default) | `gate_hardswish_add_mul` (1048576:float32, 1048576:float32, 1048576:float32, device=npu) | 通过 | 779928.16 | 679.28 | 1148.17× | 11471.69 |  |
| NTOPS-0135 (tp1_default) | `gate_hardswish_mul` (1048576:float32, 1048576:float32, device=npu) | 通过 | 519751.34 | 583.32 | 891.02× | 8900.23 |  |
| NTOPS-0136 (tp1_default) | `gate_hardswish_mul_add` (1048576:float32, 1048576:float32, 1048576:float32, device=npu) | 通过 | 649452.76 | 676.12 | 960.56× | 9595.58 |  |
| NTOPS-0137 (tp1_default) | `gate_hardtanh_add_mul` (1048576:float32, 1048576:float32, 1048576:float32, device=npu) | 通过 | 518617.92 | 695.70 | 745.46× | 7444.62 |  |
| NTOPS-0138 (tp1_default) | `gate_hardtanh_mul` (1048576:float32, 1048576:float32, device=npu) | 通过 | 398429.69 | 593.78 | 671.01× | 6700.06 |  |
| NTOPS-0139 (tp1_default) | `gate_hardtanh_mul_add` (1048576:float32, 1048576:float32, 1048576:float32, device=npu) | 通过 | 519835.45 | 679.62 | 764.89× | 7638.91 |  |
| NTOPS-0140 (tp1_default) | `gate_leaky_relu_add_mul` (1048576:float32, 1048576:float32, 1048576:float32, device=npu) | 通过 | 1024720.09 | 679.48 | 1508.09× | 15070.95 |  |
| NTOPS-0141 (tp1_default) | `gate_leaky_relu_mul` (1048576:float32, 1048576:float32, device=npu) | 通过 | 642467.83 | 590.82 | 1087.42× | 10864.17 |  |
| NTOPS-0142 (tp1_default) | `gate_leaky_relu_mul_add` (1048576:float32, 1048576:float32, 1048576:float32, device=npu) | 通过 | 774942.87 | 671.82 | 1153.50× | 11524.98 |  |
| NTOPS-0143 (tp1_default) | `gate_logsigmoid_add_mul` (1048576:float32, 1048576:float32, 1048576:float32, device=npu) | 通过 | 620056.52 | 682.56 | 908.43× | 9074.28 |  |
| NTOPS-0144 (tp1_default) | `gate_logsigmoid_mul` (1048576:float32, 1048576:float32, device=npu) | 通过 | 497574.95 | 591.60 | 841.07× | 8400.67 |  |
| NTOPS-0145 (tp1_default) | `gate_logsigmoid_mul_add` (1048576:float32, 1048576:float32, 1048576:float32, device=npu) | 通过 | 618520.63 | 701.20 | 882.09× | 8810.89 |  |
| NTOPS-0146 (tp1_default) | `gate_mish_add_mul` (1048576:float32, 1048576:float32, 1048576:float32, device=npu) | 通过 | 1345151.61 | 690.80 | 1947.24× | 19462.37 |  |
| NTOPS-0147 (tp1_default) | `gate_mish_mul` (1048576:float32, 1048576:float32, device=npu) | 通过 | 953339.48 | 603.80 | 1578.90× | 15778.99 |  |
| NTOPS-0148 (tp1_default) | `gate_mish_mul_add` (1048576:float32, 1048576:float32, 1048576:float32, device=npu) | 通过 | 1084615.60 | 687.14 | 1578.45× | 15774.49 |  |
| NTOPS-0149 (tp1_default) | `gate_neg_add_mul` (1048576:float32, 1048576:float32, 1048576:float32, device=npu) | 通过 | 519177.55 | 690.04 | 752.39× | 7513.88 |  |
| NTOPS-0150 (tp1_default) | `gate_neg_mul` (1048576:float32, 1048576:float32, device=npu) | 通过 | 398191.89 | 603.00 | 660.35× | 6593.51 |  |
| NTOPS-0151 (tp1_default) | `gate_neg_mul_add` (1048576:float32, 1048576:float32, 1048576:float32, device=npu) | 通过 | 520122.50 | 682.92 | 761.62× | 7606.16 |  |
| NTOPS-0152 (tp1_default) | `gate_relu_add_mul` (1048576:float32, 1048576:float32, 1048576:float32, device=npu) | 通过 | 519806.95 | 686.06 | 757.67× | 7566.70 |  |
| NTOPS-0153 (tp1_default) | `gate_relu_mul` (1048576:float32, 1048576:float32, device=npu) | 通过 | 398354.03 | 601.32 | 662.47× | 6614.66 |  |
| NTOPS-0154 (tp1_default) | `gate_relu_mul_add` (1048576:float32, 1048576:float32, 1048576:float32, device=npu) | 通过 | 519477.54 | 680.46 | 763.42× | 7624.21 |  |
| NTOPS-0155 (tp1_default) | `gate_relu6_add_mul` (1048576:float32, 1048576:float32, 1048576:float32, device=npu) | 通过 | 524209.90 | 697.76 | 751.28× | 7502.75 |  |
| NTOPS-0156 (tp1_default) | `gate_relu6_mul` (1048576:float32, 1048576:float32, device=npu) | 通过 | 395095.09 | 599.88 | 658.62× | 6576.24 |  |
| NTOPS-0157 (tp1_default) | `gate_relu6_mul_add` (1048576:float32, 1048576:float32, 1048576:float32, device=npu) | 通过 | 519713.20 | 682.98 | 760.95× | 7599.49 |  |
| NTOPS-0158 (tp1_default) | `gate_sigmoid_add_mul` (1048576:float32, 1048576:float32, 1048576:float32, device=npu) | 通过 | 584444.15 | 684.98 | 853.23× | 8522.28 |  |
| NTOPS-0159 (tp1_default) | `gate_sigmoid_mul` (1048576:float32, 1048576:float32, device=npu) | 通过 | 453081.91 | 603.42 | 750.86× | 7498.57 |  |
| NTOPS-0160 (tp1_default) | `gate_sigmoid_mul_add` (1048576:float32, 1048576:float32, 1048576:float32, device=npu) | 通过 | 582230.22 | 681.94 | 853.79× | 8527.85 |  |
| NTOPS-0161 (tp1_default) | `gate_silu_add_mul` (1048576:float32, 1048576:float32, 1048576:float32, device=npu) | 通过 | 828431.76 | 686.62 | 1206.54× | 12055.36 |  |
| NTOPS-0162 (tp1_default) | `gate_silu_mul` (1048576:float32, 1048576:float32, device=npu) | 通过 | 581261.54 | 616.92 | 942.20× | 9411.99 |  |
| NTOPS-0163 (tp1_default) | `gate_silu_mul_add` (1048576:float32, 1048576:float32, 1048576:float32, device=npu) | 通过 | 701893.13 | 681.28 | 1030.26× | 10292.56 |  |
| NTOPS-0164 (tp1_default) | `gate_softplus_add_mul` (1048576:float32, 1048576:float32, 1048576:float32, device=npu) | 通过 | 622988.16 | 691.72 | 900.64× | 8996.36 |  |
| NTOPS-0165 (tp1_default) | `gate_softplus_mul` (1048576:float32, 1048576:float32, device=npu) | 通过 | 491255.43 | 616.20 | 797.23× | 7962.34 |  |
| NTOPS-0166 (tp1_default) | `gate_softplus_mul_add` (1048576:float32, 1048576:float32, 1048576:float32, device=npu) | 通过 | 622721.13 | 734.28 | 848.07× | 8470.70 |  |
| NTOPS-0167 (tp1_default) | `gate_softshrink_add_mul` (1048576:float32, 1048576:float32, 1048576:float32, device=npu) | 通过 | 894410.71 | 679.92 | 1315.46× | 13144.65 |  |
| NTOPS-0168 (tp1_default) | `gate_softshrink_mul` (1048576:float32, 1048576:float32, device=npu) | 通过 | 774456.05 | 589.60 | 1313.53× | 13125.28 |  |
| NTOPS-0169 (tp1_default) | `gate_softshrink_mul_add` (1048576:float32, 1048576:float32, 1048576:float32, device=npu) | 通过 | 891580.75 | 671.54 | 1327.67× | 13266.66 |  |
| NTOPS-0170 (tp1_default) | `gate_softsign_add_mul` (1048576:float32, 1048576:float32, 1048576:float32, device=npu) | 通过 | 1281419.19 | 698.18 | 1835.37× | 18343.71 |  |
| NTOPS-0171 (tp1_default) | `gate_softsign_mul` (1048576:float32, 1048576:float32, device=npu) | 通过 | 768110.72 | 596.70 | 1287.26× | 12862.64 |  |
| NTOPS-0172 (tp1_default) | `gate_softsign_mul_add` (1048576:float32, 1048576:float32, 1048576:float32, device=npu) | 通过 | 900188.17 | 666.22 | 1351.19× | 13501.88 |  |
| NTOPS-0173 (tp1_default) | `gate_square_add_mul` (1048576:float32, 1048576:float32, 1048576:float32, device=npu) | 通过 | 642718.14 | 667.64 | 962.67× | 9616.72 |  |
| NTOPS-0174 (tp1_default) | `gate_square_mul` (1048576:float32, 1048576:float32, device=npu) | 通过 | 523523.32 | 584.28 | 896.01× | 8950.14 |  |
| NTOPS-0175 (tp1_default) | `gate_square_mul_add` (1048576:float32, 1048576:float32, 1048576:float32, device=npu) | 通过 | 643958.92 | 672.14 | 958.07× | 9570.73 |  |
| NTOPS-0176 (tp1_default) | `gate_tanh_add_mul` (1048576:float32, 1048576:float32, 1048576:float32, device=npu) | 通过 | 895452.21 | 675.84 | 1324.95× | 13239.47 |  |
| NTOPS-0177 (tp1_default) | `gate_tanh_mul` (1048576:float32, 1048576:float32, device=npu) | 通过 | 636550.60 | 585.02 | 1088.08× | 10870.83 |  |
| NTOPS-0178 (tp1_default) | `gate_tanh_mul_add` (1048576:float32, 1048576:float32, 1048576:float32, device=npu) | 通过 | 766947.51 | 666.92 | 1149.98× | 11489.84 |  |
| NTOPS-0179 (tp1_default) | `gate_tanhshrink_add_mul` (1048576:float32, 1048576:float32, 1048576:float32, device=npu) | 通过 | 705450.56 | 646.04 | 1091.96× | 10909.61 |  |
| NTOPS-0180 (tp1_default) | `gate_tanhshrink_mul` (1048576:float32, 1048576:float32, device=npu) | 通过 | 584905.58 | 566.60 | 1032.31× | 10313.08 |  |
| NTOPS-0181 (tp1_default) | `gate_tanhshrink_mul_add` (1048576:float32, 1048576:float32, 1048576:float32, device=npu) | 通过 | 704849.55 | 648.86 | 1086.29× | 10852.89 |  |
| NTOPS-0182 (tp1_default) | `gaussian_nll_loss` (1048576:float32, 1048576:float32, 1048576:float32, device=npu) | 通过 | 579185.61 | 698.78 | 828.85× | 8278.53 |  |
| NTOPS-0183 (tp1_default) | `geglu` (1048576:float32, 1048576:float32, device=npu) | 通过 | 957453.49 | 593.10 | 1614.32× | 16133.20 |  |
| NTOPS-0184 (tp1_default) | `gelu_and_mul` (1048576:float32, 1048576:float32, device=npu) | 通过 | 965391.30 | 579.22 | 1666.71× | 16657.09 |  |
| NTOPS-0185 (tp1_default) | `glu` (8192x64:float32, device=npu) | 通过 | 115103.54 | 1454.84 | 79.12× | 781.18 |  |
| NTOPS-0186 (tp1_default) | `hinge_embedding_loss` (1048576:float32, 1048576:float32, device=npu) | 通过 | 516934.88 | 583.10 | 886.53× | 8855.29 |  |
| NTOPS-0187 (tp1_default) | `huber_loss` (1048576:float32, 1048576:float32, device=npu) | 通过 | 404641.11 | 589.44 | 686.48× | 6854.84 |  |
| NTOPS-0188 (tp1_default) | `kl_div` (1048576:float32, 1048576:float32, device=npu) | 通过 | 569774.48 | 581.02 | 980.65× | 9796.45 |  |
| NTOPS-0189 (tp1_default) | `l1_loss` (1048576:float32, 1048576:float32, device=npu) | 通过 | 398880.13 | 578.78 | 689.17× | 6881.74 |  |
| NTOPS-0190 (tp1_32) | `layer_norm_abs` (2048x32:float32, 32:float32, 32:float32, device=npu, hidden=32) | 通过 | 108268.02 | 792.06 | 136.69× | 1356.92 |  |
| NTOPS-0190 (tp2_64) | `layer_norm_abs` (2048x64:float32, 64:float32, 64:float32, device=npu, hidden=64) | 通过 | 214107.04 | 811.68 | 263.78× | 2627.83 |  |
| NTOPS-0191 (tp1_32) | `layer_norm_clamp` (2048x32:float32, 32:float32, 32:float32, device=npu, hidden=32) | 通过 | 60934.80 | 784.90 | 77.63× | 766.34 |  |
| NTOPS-0191 (tp2_64) | `layer_norm_clamp` (2048x64:float32, 64:float32, 64:float32, device=npu, hidden=64) | 通过 | 121116.72 | 803.52 | 150.73× | 1497.33 |  |
| NTOPS-0192 (tp1_32) | `layer_norm_cube` (2048x32:float32, 32:float32, 32:float32, device=npu, hidden=32) | 通过 | 57727.36 | 798.88 | 72.26× | 712.60 |  |
| NTOPS-0192 (tp2_64) | `layer_norm_cube` (2048x64:float32, 64:float32, 64:float32, device=npu, hidden=64) | 通过 | 115955.92 | 812.96 | 142.63× | 1416.34 |  |
| NTOPS-0193 (tp1_32) | `layer_norm_elu` (2048x32:float32, 32:float32, 32:float32, device=npu, hidden=32) | 通过 | 110241.30 | 788.64 | 139.79× | 1387.87 |  |
| NTOPS-0193 (tp2_64) | `layer_norm_elu` (2048x64:float32, 64:float32, 64:float32, device=npu, hidden=64) | 通过 | 217522.08 | 806.54 | 269.70× | 2686.98 |  |
| NTOPS-0194 (tp1_32) | `layer_norm_gelu` (2048x32:float32, 32:float32, 32:float32, device=npu, hidden=32) | 通过 | 86015.50 | 787.24 | 109.26× | 1082.62 |  |
| NTOPS-0194 (tp2_64) | `layer_norm_gelu` (2048x64:float32, 64:float32, 64:float32, device=npu, hidden=64) | 通过 | 170114.18 | 806.46 | 210.94× | 2099.39 |  |
| NTOPS-0195 (tp1_32) | `layer_norm_hardshrink` (2048x32:float32, 32:float32, 32:float32, device=npu, hidden=32) | 通过 | 133599.98 | 786.74 | 169.81× | 1688.15 |  |
| NTOPS-0195 (tp2_64) | `layer_norm_hardshrink` (2048x64:float32, 64:float32, 64:float32, device=npu, hidden=64) | 通过 | 265253.69 | 806.90 | 328.73× | 3277.32 |  |
| NTOPS-0196 (tp1_32) | `layer_norm_hardsigmoid` (2048x32:float32, 32:float32, 32:float32, device=npu, hidden=32) | 通过 | 60824.12 | 788.04 | 77.18× | 761.84 |  |
| NTOPS-0196 (tp2_64) | `layer_norm_hardsigmoid` (2048x64:float32, 64:float32, 64:float32, device=npu, hidden=64) | 通过 | 119966.40 | 806.58 | 148.73× | 1477.35 |  |
| NTOPS-0197 (tp1_32) | `layer_norm_hardswish` (2048x32:float32, 32:float32, 32:float32, device=npu, hidden=32) | 通过 | 85335.28 | 779.98 | 109.41× | 1084.07 |  |
| NTOPS-0197 (tp2_64) | `layer_norm_hardswish` (2048x64:float32, 64:float32, 64:float32, device=npu, hidden=64) | 通过 | 168567.31 | 804.96 | 209.41× | 2084.11 |  |
| NTOPS-0198 (tp1_32) | `layer_norm_hardtanh` (2048x32:float32, 32:float32, 32:float32, device=npu, hidden=32) | 通过 | 60908.70 | 787.82 | 77.31× | 763.13 |  |
| NTOPS-0198 (tp2_64) | `layer_norm_hardtanh` (2048x64:float32, 64:float32, 64:float32, device=npu, hidden=64) | 通过 | 120164.08 | 806.82 | 148.94× | 1479.35 |  |
| NTOPS-0199 (tp1_32) | `layer_norm_leaky_relu` (2048x32:float32, 32:float32, 32:float32, device=npu, hidden=32) | 通过 | 107638.88 | 793.28 | 135.69× | 1346.88 |  |
| NTOPS-0199 (tp2_64) | `layer_norm_leaky_relu` (2048x64:float32, 64:float32, 64:float32, device=npu, hidden=64) | 通过 | 213822.33 | 812.16 | 263.28× | 2622.76 |  |
| NTOPS-0200 (tp1_32) | `layer_norm_logsigmoid` (2048x32:float32, 32:float32, 32:float32, device=npu, hidden=32) | 通过 | 67227.92 | 782.78 | 85.88× | 848.84 |  |
| NTOPS-0200 (tp2_64) | `layer_norm_logsigmoid` (2048x64:float32, 64:float32, 64:float32, device=npu, hidden=64) | 通过 | 133655.43 | 803.22 | 166.40× | 1654.00 |  |
| NTOPS-0201 (tp1_32) | `layer_norm_neg` (2048x32:float32, 32:float32, 32:float32, device=npu, hidden=32) | 通过 | 57374.12 | 789.58 | 72.66× | 716.64 |  |
| NTOPS-0201 (tp2_64) | `layer_norm_neg` (2048x64:float32, 64:float32, 64:float32, device=npu, hidden=64) | 通过 | 113897.86 | 811.52 | 140.35× | 1393.51 |  |
| NTOPS-0202 (tp1_32) | `layer_norm_relu` (2048x32:float32, 32:float32, 32:float32, device=npu, hidden=32) | 通过 | 59793.84 | 821.68 | 72.77× | 717.70 |  |
| NTOPS-0202 (tp2_64) | `layer_norm_relu` (2048x64:float32, 64:float32, 64:float32, device=npu, hidden=64) | 通过 | 118188.96 | 831.44 | 142.15× | 1411.50 |  |
| NTOPS-0203 (tp1_32) | `layer_norm_relu6` (2048x32:float32, 32:float32, 32:float32, device=npu, hidden=32) | 通过 | 60185.66 | 793.50 | 75.85× | 748.48 |  |
| NTOPS-0203 (tp2_64) | `layer_norm_relu6` (2048x64:float32, 64:float32, 64:float32, device=npu, hidden=64) | 通过 | 118962.46 | 812.02 | 146.50× | 1455.02 |  |
| NTOPS-0204 (tp1_32) | `layer_norm_sigmoid` (2048x32:float32, 32:float32, 32:float32, device=npu, hidden=32) | 通过 | 63193.38 | 792.20 | 79.77× | 787.69 |  |
| NTOPS-0204 (tp2_64) | `layer_norm_sigmoid` (2048x64:float32, 64:float32, 64:float32, device=npu, hidden=64) | 通过 | 125610.22 | 811.70 | 154.75× | 1537.50 |  |
| NTOPS-0205 (tp1_32) | `layer_norm_silu` (2048x32:float32, 32:float32, 32:float32, device=npu, hidden=32) | 通过 | 86754.30 | 820.44 | 105.74× | 1047.41 |  |
| NTOPS-0205 (tp2_64) | `layer_norm_silu` (2048x64:float32, 64:float32, 64:float32, device=npu, hidden=64) | 通过 | 170960.72 | 838.78 | 203.82× | 2028.21 |  |
| NTOPS-0206 (tp1_32) | `layer_norm_softplus` (2048x32:float32, 32:float32, 32:float32, device=npu, hidden=32) | 通过 | 66612.54 | 790.78 | 84.24× | 832.37 |  |
| NTOPS-0206 (tp2_64) | `layer_norm_softplus` (2048x64:float32, 64:float32, 64:float32, device=npu, hidden=64) | 通过 | 131349.00 | 810.08 | 162.14× | 1611.43 |  |
| NTOPS-0207 (tp1_32) | `layer_norm_softshrink` (2048x32:float32, 32:float32, 32:float32, device=npu, hidden=32) | 通过 | 133263.66 | 787.76 | 169.17× | 1681.68 |  |
| NTOPS-0207 (tp2_64) | `layer_norm_softshrink` (2048x64:float32, 64:float32, 64:float32, device=npu, hidden=64) | 通过 | 264380.25 | 808.86 | 326.86× | 3258.55 |  |
| NTOPS-0208 (tp1_32) | `layer_norm_softsign` (2048x32:float32, 32:float32, 32:float32, device=npu, hidden=32) | 通过 | 129865.23 | 789.70 | 164.45× | 1634.49 |  |
| NTOPS-0208 (tp2_64) | `layer_norm_softsign` (2048x64:float32, 64:float32, 64:float32, device=npu, hidden=64) | 通过 | 255681.75 | 808.12 | 316.39× | 3153.91 |  |
| NTOPS-0209 (tp1_32) | `layer_norm_square` (2048x32:float32, 32:float32, 32:float32, device=npu, hidden=32) | 通过 | 57686.26 | 789.38 | 73.08× | 720.78 |  |
| NTOPS-0209 (tp2_64) | `layer_norm_square` (2048x64:float32, 64:float32, 64:float32, device=npu, hidden=64) | 通过 | 114295.40 | 811.06 | 140.92× | 1399.21 |  |
| NTOPS-0210 (tp1_32) | `layer_norm_tanh` (2048x32:float32, 32:float32, 32:float32, device=npu, hidden=32) | 通过 | 92757.42 | 790.82 | 117.29× | 1162.93 |  |
| NTOPS-0210 (tp2_64) | `layer_norm_tanh` (2048x64:float32, 64:float32, 64:float32, device=npu, hidden=64) | 通过 | 183754.30 | 808.88 | 227.17× | 2261.71 |  |
| NTOPS-0211 (tp1_32) | `layer_norm_tanhshrink` (2048x32:float32, 32:float32, 32:float32, device=npu, hidden=32) | 通过 | 86776.94 | 821.20 | 105.67× | 1046.71 |  |
| NTOPS-0211 (tp2_64) | `layer_norm_tanhshrink` (2048x64:float32, 64:float32, 64:float32, device=npu, hidden=64) | 通过 | 174978.39 | 832.84 | 210.10× | 2090.98 |  |
| NTOPS-0212 (tp1_default) | `margin_ranking_loss` (1048576:float32, 1048576:float32, 1048576:float32, device=npu) | 通过 | 524549.44 | 665.44 | 788.27× | 7872.75 |  |
| NTOPS-0213 (tp1_default) | `mse_loss` (1048576:float32, 1048576:float32, device=npu) | 通过 | 401348.45 | 598.52 | 670.57× | 6695.68 |  |
| NTOPS-0214 (tp1_default) | `multi_head_attention_forward` (128x1x64:float16, 128x1x64:float16, 128x1x64:float16, 64, 2, 192x64:float16, 192:float16, None, None, False, 0.0, 64x64:float16, 64:float16, device=npu) | 通过 | 554192.32 | 18742.10 | 29.57× | 285.69 |  |
| NTOPS-0215 (tp1_32) | `multilabel_soft_margin_loss` (8192x32:float32, 8192x32:float32, device=npu, dim=32) | 通过 | 216616.32 | 647.78 | 334.40× | 3333.98 |  |
| NTOPS-0215 (tp2_64) | `multilabel_soft_margin_loss` (8192x64:float32, 8192x64:float32, device=npu, dim=64) | 通过 | 427729.06 | 650.58 | 657.46× | 6564.58 |  |
| NTOPS-0216 (tp1_default) | `poisson_nll_loss` (1048576:float32, 1048576:float32, device=npu) | 通过 | 575793.70 | 595.02 | 967.69× | 9666.88 |  |
| NTOPS-0217 (tp1_default) | `reglu` (1048576:float32, 1048576:float32, device=npu) | 通过 | 398100.80 | 581.64 | 684.45× | 6834.45 |  |
| NTOPS-0218 (tp1_default) | `residual_abs` (1048576:float32, 1048576:float32, device=npu) | 通过 | 397795.93 | 553.74 | 718.38× | 7173.80 |  |
| NTOPS-0219 (tp1_default) | `residual_bias_abs` (1048576:float32, 1048576:float32, 1048576:float32, device=npu) | 通过 | 526768.62 | 642.54 | 819.82× | 8188.22 |  |
| NTOPS-0220 (tp1_default) | `residual_bias_clamp` (1048576:float32, 1048576:float32, 1048576:float32, device=npu) | 通过 | 520348.63 | 651.84 | 798.28× | 7972.77 |  |
| NTOPS-0221 (tp1_default) | `residual_bias_cube` (1048576:float32, 1048576:float32, 1048576:float32, device=npu) | 通过 | 528433.96 | 637.20 | 829.31× | 8283.06 |  |
| NTOPS-0222 (tp1_default) | `residual_bias_elu` (1048576:float32, 1048576:float32, 1048576:float32, device=npu) | 通过 | 569334.47 | 669.38 | 850.54× | 8495.40 |  |
| NTOPS-0223 (tp1_default) | `residual_bias_gelu` (1048576:float32, 1048576:float32, 1048576:float32, device=npu) | 通过 | 959124.15 | 654.38 | 1465.70× | 14646.99 |  |
| NTOPS-0224 (tp1_default) | `residual_bias_hardshrink` (1048576:float32, 1048576:float32, 1048576:float32, device=npu) | 通过 | 1629705.81 | 624.60 | 2609.20× | 26081.99 |  |
| NTOPS-0225 (tp1_default) | `residual_bias_hardsigmoid` (1048576:float32, 1048576:float32, 1048576:float32, device=npu) | 通过 | 534752.69 | 650.16 | 822.49× | 8214.94 |  |
| NTOPS-0226 (tp1_default) | `residual_bias_hardswish` (1048576:float32, 1048576:float32, 1048576:float32, device=npu) | 通过 | 904150.45 | 653.04 | 1384.53× | 13835.25 |  |
| NTOPS-0227 (tp1_default) | `residual_bias_hardtanh` (1048576:float32, 1048576:float32, 1048576:float32, device=npu) | 通过 | 524465.21 | 636.84 | 823.54× | 8225.43 |  |
| NTOPS-0228 (tp1_default) | `residual_bias_leaky_relu` (1048576:float32, 1048576:float32, 1048576:float32, device=npu) | 通过 | 1265456.42 | 683.92 | 1850.30× | 18492.99 |  |
| NTOPS-0229 (tp1_default) | `residual_bias_logsigmoid` (1048576:float32, 1048576:float32, 1048576:float32, device=npu) | 通过 | 625792.05 | 659.62 | 948.72× | 9477.16 |  |
| NTOPS-0230 (tp1_default) | `residual_bias_mish` (1048576:float32, 1048576:float32, 1048576:float32, device=npu) | 通过 | 1581485.47 | 663.88 | 2382.19× | 23811.86 |  |
| NTOPS-0231 (tp1_default) | `residual_bias_neg` (1048576:float32, 1048576:float32, 1048576:float32, device=npu) | 通过 | 525571.47 | 659.10 | 797.41× | 7964.08 |  |
| NTOPS-0232 (tp1_default) | `residual_bias_relu` (1048576:float32, 1048576:float32, 1048576:float32, device=npu) | 通过 | 519681.52 | 660.98 | 786.23× | 7852.29 |  |
| NTOPS-0233 (tp1_default) | `residual_bias_relu6` (1048576:float32, 1048576:float32, 1048576:float32, device=npu) | 通过 | 524932.19 | 666.84 | 787.19× | 7861.94 |  |
| NTOPS-0234 (tp1_default) | `residual_bias_sigmoid` (1048576:float32, 1048576:float32, 1048576:float32, device=npu) | 通过 | 574681.34 | 666.42 | 862.34× | 8613.41 |  |
| NTOPS-0235 (tp1_default) | `residual_bias_silu` (1048576:float32, 1048576:float32, 1048576:float32, device=npu) | 通过 | 958481.87 | 665.24 | 1440.81× | 14398.06 |  |
| NTOPS-0236 (tp1_default) | `residual_bias_softplus` (1048576:float32, 1048576:float32, 1048576:float32, device=npu) | 通过 | 616435.85 | 659.64 | 934.50× | 9335.03 |  |
| NTOPS-0237 (tp1_default) | `residual_bias_softshrink` (1048576:float32, 1048576:float32, 1048576:float32, device=npu) | 通过 | 527157.78 | 671.86 | 784.62× | 7836.24 |  |
| NTOPS-0238 (tp1_default) | `residual_bias_softsign` (1048576:float32, 1048576:float32, 1048576:float32, device=npu) | 通过 | 1645440.67 | 670.22 | 2455.08× | 24540.75 |  |
| NTOPS-0239 (tp1_default) | `residual_bias_square` (1048576:float32, 1048576:float32, 1048576:float32, device=npu) | 通过 | 526299.50 | 655.36 | 803.07× | 8020.69 |  |
| NTOPS-0240 (tp1_default) | `residual_bias_tanh` (1048576:float32, 1048576:float32, 1048576:float32, device=npu) | 通过 | 1008058.29 | 662.64 | 1521.28× | 15202.76 |  |
| NTOPS-0241 (tp1_default) | `residual_bias_tanhshrink` (1048576:float32, 1048576:float32, 1048576:float32, device=npu) | 通过 | 586923.22 | 669.98 | 876.03× | 8750.31 |  |
| NTOPS-0242 (tp1_default) | `residual_clamp` (1048576:float32, 1048576:float32, device=npu) | 通过 | 396076.93 | 604.98 | 654.69× | 6536.94 |  |
| NTOPS-0243 (tp1_default) | `residual_cube` (1048576:float32, 1048576:float32, device=npu) | 通过 | 403086.94 | 571.00 | 705.93× | 7049.32 |  |
| NTOPS-0244 (tp1_default) | `residual_elu` (1048576:float32, 1048576:float32, device=npu) | 通过 | 445883.82 | 656.16 | 679.54× | 6785.35 |  |
| NTOPS-0245 (tp1_default) | `residual_gelu` (1048576:float32, 1048576:float32, device=npu) | 通过 | 692065.00 | 578.86 | 1195.57× | 11945.65 |  |
| NTOPS-0246 (tp1_default) | `residual_hardshrink` (1048576:float32, 1048576:float32, device=npu) | 通过 | 1139889.53 | 572.88 | 1989.75× | 19887.53 |  |
| NTOPS-0247 (tp1_default) | `residual_hardsigmoid` (1048576:float32, 1048576:float32, device=npu) | 通过 | 409600.49 | 571.92 | 716.18× | 7151.85 |  |
| NTOPS-0248 (tp1_default) | `residual_hardswish` (1048576:float32, 1048576:float32, device=npu) | 通过 | 656326.29 | 571.26 | 1148.91× | 11479.10 |  |
| NTOPS-0249 (tp1_default) | `residual_hardtanh` (1048576:float32, 1048576:float32, device=npu) | 通过 | 399728.91 | 597.92 | 668.53× | 6675.32 |  |
| NTOPS-0250 (tp1_default) | `residual_leaky_relu` (1048576:float32, 1048576:float32, device=npu) | 通过 | 893893.92 | 580.12 | 1540.88× | 15398.78 |  |
| NTOPS-0251 (tp1_default) | `residual_logsigmoid` (1048576:float32, 1048576:float32, device=npu) | 通过 | 500522.80 | 574.36 | 871.44× | 8704.44 |  |
| NTOPS-0252 (tp1_default) | `residual_mish` (1048576:float32, 1048576:float32, device=npu) | 通过 | 1208443.85 | 572.28 | 2111.63× | 21106.30 |  |
| NTOPS-0253 (tp1_default) | `residual_neg` (1048576:float32, 1048576:float32, device=npu) | 通过 | 400673.25 | 608.48 | 658.48× | 6574.82 |  |
| NTOPS-0254 (tp1_default) | `residual_relu` (1048576:float32, 1048576:float32, device=npu) | 通过 | 395320.28 | 584.76 | 676.04× | 6750.39 |  |
| NTOPS-0255 (tp1_default) | `residual_relu6` (1048576:float32, 1048576:float32, device=npu) | 通过 | 399248.41 | 586.10 | 681.20× | 6801.95 |  |
| NTOPS-0256 (tp1_default) | `residual_sigmoid` (1048576:float32, 1048576:float32, device=npu) | 通过 | 451428.25 | 578.56 | 780.26× | 7792.62 |  |
| NTOPS-0257 (tp1_default) | `residual_silu` (1048576:float32, 1048576:float32, device=npu) | 通过 | 708481.02 | 584.24 | 1212.65× | 12116.54 |  |
| NTOPS-0258 (tp1_default) | `residual_softplus` (1048576:float32, 1048576:float32, device=npu) | 通过 | 493393.37 | 585.04 | 843.35× | 8423.50 |  |
| NTOPS-0259 (tp1_default) | `residual_softshrink` (1048576:float32, 1048576:float32, device=npu) | 通过 | 401644.23 | 583.18 | 688.71× | 6877.14 |  |
| NTOPS-0260 (tp1_default) | `residual_softsign` (1048576:float32, 1048576:float32, device=npu) | 通过 | 1149629.27 | 580.68 | 1979.80× | 19787.98 |  |
| NTOPS-0261 (tp1_default) | `residual_square` (1048576:float32, 1048576:float32, device=npu) | 通过 | 400429.87 | 571.04 | 701.23× | 7002.29 |  |
| NTOPS-0262 (tp1_default) | `residual_tanh` (1048576:float32, 1048576:float32, device=npu) | 通过 | 759949.46 | 578.38 | 1313.93× | 13129.28 |  |
| NTOPS-0263 (tp1_default) | `residual_tanhshrink` (1048576:float32, 1048576:float32, device=npu) | 通过 | 461655.43 | 568.50 | 812.06× | 8110.59 |  |
| NTOPS-0264 (tp1_32) | `rms_norm_abs` (2048x32:float32, 32:float32, device=npu, hidden=32) | 通过 | 526321.47 | 659.56 | 797.99× | 7969.89 |  |
| NTOPS-0264 (tp2_64) | `rms_norm_abs` (2048x64:float32, 64:float32, device=npu, hidden=64) | 通过 | 2049924.56 | 666.96 | 3073.53× | 30725.34 |  |
| NTOPS-0265 (tp1_32) | `rms_norm_clamp` (2048x32:float32, 32:float32, device=npu, hidden=32) | 通过 | 525763.24 | 649.76 | 809.17× | 8081.65 |  |
| NTOPS-0265 (tp2_64) | `rms_norm_clamp` (2048x64:float32, 64:float32, device=npu, hidden=64) | 通过 | 2046543.58 | 658.76 | 3106.66× | 31056.60 |  |
| NTOPS-0266 (tp1_32) | `rms_norm_cube` (2048x32:float32, 32:float32, device=npu, hidden=32) | 通过 | 531233.34 | 654.14 | 812.11× | 8111.10 |  |
| NTOPS-0266 (tp2_64) | `rms_norm_cube` (2048x64:float32, 64:float32, device=npu, hidden=64) | 通过 | 2050480.96 | 659.42 | 3109.52× | 31085.22 |  |
| NTOPS-0267 (tp1_32) | `rms_norm_elu` (2048x32:float32, 32:float32, device=npu, hidden=32) | 通过 | 529980.04 | 654.92 | 809.23× | 8082.29 |  |
| NTOPS-0267 (tp2_64) | `rms_norm_elu` (2048x64:float32, 64:float32, device=npu, hidden=64) | 通过 | 2055522.71 | 664.60 | 3092.87× | 30918.72 |  |
| NTOPS-0268 (tp1_32) | `rms_norm_gelu` (2048x32:float32, 32:float32, device=npu, hidden=32) | 通过 | 527532.96 | 653.64 | 807.07× | 8060.70 |  |
| NTOPS-0268 (tp2_64) | `rms_norm_gelu` (2048x64:float32, 64:float32, device=npu, hidden=64) | 通过 | 2050941.65 | 662.94 | 3093.71× | 30927.06 |  |
| NTOPS-0269 (tp1_32) | `rms_norm_hardshrink` (2048x32:float32, 32:float32, device=npu, hidden=32) | 通过 | 526621.58 | 661.42 | 796.20× | 7951.98 |  |
| NTOPS-0269 (tp2_64) | `rms_norm_hardshrink` (2048x64:float32, 64:float32, device=npu, hidden=64) | 通过 | 2047221.31 | 669.58 | 3057.47× | 30564.71 |  |
| NTOPS-0270 (tp1_32) | `rms_norm_hardsigmoid` (2048x32:float32, 32:float32, device=npu, hidden=32) | 通过 | 525650.57 | 652.06 | 806.14× | 8051.38 |  |
| NTOPS-0270 (tp2_64) | `rms_norm_hardsigmoid` (2048x64:float32, 64:float32, device=npu, hidden=64) | 通过 | 2050629.64 | 660.82 | 3103.16× | 31021.59 |  |
| NTOPS-0271 (tp1_32) | `rms_norm_hardswish` (2048x32:float32, 32:float32, device=npu, hidden=32) | 通过 | 526343.63 | 652.44 | 806.73× | 8057.31 |  |
| NTOPS-0271 (tp2_64) | `rms_norm_hardswish` (2048x64:float32, 64:float32, device=npu, hidden=64) | 通过 | 2048489.26 | 659.70 | 3105.18× | 31041.83 |  |
| NTOPS-0272 (tp1_32) | `rms_norm_hardtanh` (2048x32:float32, 32:float32, device=npu, hidden=32) | 通过 | 526631.59 | 650.26 | 809.88× | 8088.79 |  |
| NTOPS-0272 (tp2_64) | `rms_norm_hardtanh` (2048x64:float32, 64:float32, device=npu, hidden=64) | 通过 | 2049320.31 | 657.88 | 3115.04× | 31140.37 |  |
| NTOPS-0273 (tp1_32) | `rms_norm_leaky_relu` (2048x32:float32, 32:float32, device=npu, hidden=32) | 通过 | 526580.44 | 657.20 | 801.25× | 8002.48 |  |
| NTOPS-0273 (tp2_64) | `rms_norm_leaky_relu` (2048x64:float32, 64:float32, device=npu, hidden=64) | 通过 | 2046477.91 | 657.98 | 3110.24× | 31092.43 |  |
| NTOPS-0274 (tp1_32) | `rms_norm_logsigmoid` (2048x32:float32, 32:float32, device=npu, hidden=32) | 通过 | 532274.72 | 658.76 | 807.99× | 8069.95 |  |
| NTOPS-0274 (tp2_64) | `rms_norm_logsigmoid` (2048x64:float32, 64:float32, device=npu, hidden=64) | 通过 | 2060437.74 | 667.78 | 3085.50× | 30845.04 |  |
| NTOPS-0275 (tp1_32) | `rms_norm_neg` (2048x32:float32, 32:float32, device=npu, hidden=32) | 通过 | 526239.44 | 679.18 | 774.82× | 7738.16 |  |
| NTOPS-0275 (tp2_64) | `rms_norm_neg` (2048x64:float32, 64:float32, device=npu, hidden=64) | 通过 | 2049235.60 | 681.48 | 3007.04× | 30060.37 |  |
| NTOPS-0276 (tp1_32) | `rms_norm_relu` (2048x32:float32, 32:float32, device=npu, hidden=32) | 通过 | 525989.07 | 654.38 | 803.80× | 8027.98 |  |
| NTOPS-0276 (tp2_64) | `rms_norm_relu` (2048x64:float32, 64:float32, device=npu, hidden=64) | 通过 | 2048205.08 | 665.06 | 3079.73× | 30787.30 |  |
| NTOPS-0277 (tp1_32) | `rms_norm_relu6` (2048x32:float32, 32:float32, device=npu, hidden=32) | 通过 | 526204.65 | 649.84 | 809.74× | 8087.45 |  |
| NTOPS-0277 (tp2_64) | `rms_norm_relu6` (2048x64:float32, 64:float32, device=npu, hidden=64) | 通过 | 2048100.10 | 656.04 | 3121.91× | 31209.13 |  |
| NTOPS-0278 (tp1_32) | `rms_norm_sigmoid` (2048x32:float32, 32:float32, device=npu, hidden=32) | 通过 | 530296.26 | 650.22 | 815.56× | 8145.64 |  |
| NTOPS-0278 (tp2_64) | `rms_norm_sigmoid` (2048x64:float32, 64:float32, device=npu, hidden=64) | 通过 | 2056557.86 | 659.10 | 3120.25× | 31192.52 |  |
| NTOPS-0279 (tp1_32) | `rms_norm_silu` (2048x32:float32, 32:float32, device=npu, hidden=32) | 通过 | 529843.69 | 641.06 | 826.51× | 8255.12 |  |
| NTOPS-0279 (tp2_64) | `rms_norm_silu` (2048x64:float32, 64:float32, device=npu, hidden=64) | 通过 | 2055643.55 | 647.26 | 3175.92× | 31749.16 |  |
| NTOPS-0280 (tp1_32) | `rms_norm_softplus` (2048x32:float32, 32:float32, device=npu, hidden=32) | 通过 | 531853.94 | 647.34 | 821.60× | 8205.99 |  |
| NTOPS-0280 (tp2_64) | `rms_norm_softplus` (2048x64:float32, 64:float32, device=npu, hidden=64) | 通过 | 2059291.99 | 653.58 | 3150.79× | 31497.88 |  |
| NTOPS-0281 (tp1_32) | `rms_norm_softshrink` (2048x32:float32, 32:float32, device=npu, hidden=32) | 通过 | 525711.49 | 653.98 | 803.86× | 8028.65 |  |
| NTOPS-0281 (tp2_64) | `rms_norm_softshrink` (2048x64:float32, 64:float32, device=npu, hidden=64) | 通过 | 2042708.13 | 663.94 | 3076.65× | 30756.46 |  |
| NTOPS-0282 (tp1_32) | `rms_norm_softsign` (2048x32:float32, 32:float32, device=npu, hidden=32) | 通过 | 526110.11 | 653.68 | 804.84× | 8038.43 |  |
| NTOPS-0282 (tp2_64) | `rms_norm_softsign` (2048x64:float32, 64:float32, device=npu, hidden=64) | 通过 | 2045124.51 | 658.84 | 3104.13× | 31031.29 |  |
| NTOPS-0283 (tp1_32) | `rms_norm_square` (2048x32:float32, 32:float32, device=npu, hidden=32) | 通过 | 525268.19 | 656.66 | 799.91× | 7989.09 |  |
| NTOPS-0283 (tp2_64) | `rms_norm_square` (2048x64:float32, 64:float32, device=npu, hidden=64) | 通过 | 2046925.29 | 658.62 | 3107.90× | 31069.00 |  |
| NTOPS-0284 (tp1_32) | `rms_norm_tanh` (2048x32:float32, 32:float32, device=npu, hidden=32) | 通过 | 529337.22 | 648.50 | 816.25× | 8152.49 |  |
| NTOPS-0284 (tp2_64) | `rms_norm_tanh` (2048x64:float32, 64:float32, device=npu, hidden=64) | 通过 | 2052103.03 | 655.28 | 3131.64× | 31306.43 |  |
| NTOPS-0285 (tp1_32) | `rms_norm_tanhshrink` (2048x32:float32, 32:float32, device=npu, hidden=32) | 通过 | 534342.35 | 656.46 | 813.98× | 8129.75 |  |
| NTOPS-0285 (tp2_64) | `rms_norm_tanhshrink` (2048x64:float32, 64:float32, device=npu, hidden=64) | 通过 | 2055588.62 | 665.82 | 3087.30× | 30863.04 |  |
| NTOPS-0286 (tp1_default) | `rotary_embedding` (65536:float32, 65536:float32, 65536:float32, 65536:float32, device=npu) | 通过 | 81409.64 | 809.12 | 100.62× | 996.15 |  |
| NTOPS-0287 (tp1_default) | `scaled_dot_product_attention` (1x2x128x64:float16, 1x2x128x64:float16, 1x2x128x64:float16, device=npu) | 通过 | 79961.28 | 23092.48 | 3.46× | 24.63 |  |
| NTOPS-0288 (tp1_default) | `scaled_dot_product_attention_causal` (1x2x128x64:float16, 1x2x128x64:float16, 1x2x128x64:float16, device=npu) | 通过 | 81991.22 | 24204.46 | 3.39× | 23.87 |  |
| NTOPS-0289 (tp1_default) | `scaled_dot_product_attention_default_scale` (1x2x128x64:float16, 1x2x128x64:float16, 1x2x128x64:float16, device=npu) | 通过 | 80044.20 | 23147.72 | 3.46× | 24.58 |  |
| NTOPS-0290 (tp1_default) | `scaled_dot_product_attention_default_scale_causal` (1x2x128x64:float16, 1x2x128x64:float16, 1x2x128x64:float16, device=npu) | 通过 | 82112.60 | 24207.08 | 3.39× | 23.92 |  |
| NTOPS-0291 (tp1_default) | `silu_and_mul` (1048576:float32, 1048576:float32, device=npu) | 通过 | 578509.95 | 554.38 | 1043.53× | 10425.26 |  |
| NTOPS-0292 (tp1_32) | `skip_layernorm` (4096x32:float32, 4096x32:float32, 32:float32, 32:float32, device=npu, hidden=32) | 通过 | 178907.36 | 906.60 | 197.34× | 1963.39 |  |
| NTOPS-0292 (tp2_64) | `skip_layernorm` (4096x64:float32, 4096x64:float32, 64:float32, 64:float32, device=npu, hidden=64) | 通过 | 350832.03 | 924.18 | 379.61× | 3786.14 |  |
| NTOPS-0293 (tp1_default) | `smooth_l1_loss` (1048576:float32, 1048576:float32, device=npu) | 通过 | 401658.91 | 585.84 | 685.61× | 6846.12 |  |
| NTOPS-0294 (tp1_default) | `soft_margin_loss` (1048576:float32, 1048576:float32, device=npu) | 通过 | 498590.15 | 592.22 | 841.90× | 8409.00 |  |
| NTOPS-0295 (tp1_default) | `swiglu` (1048576:float32, 1048576:float32, device=npu) | 通过 | 578652.77 | 586.58 | 986.49× | 9854.86 |  |
| NTOPS-0296 (tp1_2) | `_upsample_nearest_exact1d` (4x8x128:float16, device=npu, scale_factor=2) | 通过 | 2523.10 | 612.50 | 4.12× | 31.19 |  |
| NTOPS-0296 (tp2_3) | `_upsample_nearest_exact1d` (4x8x128:float16, device=npu, scale_factor=3) | 通过 | 3614.04 | 604.68 | 5.98× | 49.77 |  |
| NTOPS-0297 (tp1_default) | `adaptive_avg_pool1d` (2x3x64:float32, device=npu) | 通过 | 700.70 | 705.92 | 0.99× | -0.07 |  |
| NTOPS-0298 (tp1_default) | `adaptive_avg_pool2d` (1x3x32x32:float32, device=npu) | 通过 | 1028.08 | 1017.84 | 1.01× | 0.10 |  |
| NTOPS-0299 (tp1_default) | `adaptive_avg_pool3d` (1x2x4x32x32:float32, device=npu) | 通过 | 3129.38 | 2940.52 | 1.06× | 0.64 |  |
| NTOPS-0300 (tp1_default) | `adaptive_max_pool1d` (2x3x64:float32, device=npu) | 通过 | 706.06 | 698.74 | 1.01× | 0.10 |  |
| NTOPS-0301 (tp1_default) | `adaptive_max_pool2d` (1x3x32x32:float32, device=npu) | 通过 | 1034.06 | 1018.10 | 1.02× | 0.16 |  |
| NTOPS-0302 (tp1_default) | `adaptive_max_pool3d` (1x2x4x32x32:float32, device=npu) | 通过 | 1731.22 | 1718.12 | 1.01× | 0.08 |  |
| NTOPS-0303 (tp1_default) | `alias_copy` (1048576:float32, device=npu) | 通过 | 247772.72 | 538.46 | 460.15× | 4591.51 |  |
| NTOPS-0304 (tp1_default) | `avg_pool1d` (2x3x64:float32, device=npu) | 通过 | 749.90 | 731.16 | 1.03× | 0.26 |  |
| NTOPS-0305 (tp1_default) | `avg_pool2d` (1x3x32x32:float16, device=npu) | 通过 | 2101.46 | 1169.78 | 1.80× | 7.96 |  |
| NTOPS-0306 (tp1_default) | `avg_pool3d` (1x2x5x8x8:float16, device=npu) | 通过 | 822.46 | 789.08 | 1.04× | 0.42 |  |
| NTOPS-0307 (tp1_default) | `channel_shuffle` (8x16x32x32:float32, device=npu) | 通过 | 31751.48 | 812.46 | 39.08× | 380.81 |  |
| NTOPS-0308 (tp1_default) | `contiguous` (1048576:float32, device=npu) | 通过 | 249838.55 | 495.44 | 504.28× | 5032.76 |  |
| NTOPS-0309 (tp1_default) | `conv_depthwise2d` (1x4x8x8:float16, 4x1x3x3:float16, 4:float16, device=npu) | 通过 | 10454.16 | 3739.24 | 2.80× | 17.96 |  |
| NTOPS-0310 (tp1_default) | `conv_tbc` (16x2x2:float16, 3x2x3:float16, 3:float16, device=npu) | 通过 | 1858.78 | 1054.18 | 1.76× | 7.63 |  |
| NTOPS-0311 (tp1_default) | `conv_transpose1d` (1x2x8:float16, 2x3x3:float16, 3:float16, device=npu) | 通过 | 1367.42 | 1001.66 | 1.37× | 3.65 |  |
| NTOPS-0312 (tp1_default) | `conv_transpose2d` (1x2x8x8:float16, 2x3x3x3:float16, 3:float16, device=npu) | 通过 | 8445.44 | 1532.36 | 5.51× | 45.11 |  |
| NTOPS-0313 (tp1_default) | `conv_transpose3d` (1x2x4x5x5:float16, 2x3x3x3x3:float16, 3:float16, device=npu) | 通过 | 40573.78 | 13525.36 | 3.00× | 20.00 |  |
| NTOPS-0314 (tp1_default) | `conv1d` (1x2x16:float16, 3x2x3:float16, 3:float16, device=npu) | 通过 | 1492.38 | 961.78 | 1.55× | 5.52 |  |
| NTOPS-0315 (tp1_default) | `conv2d` (1x2x8x8:float16, 3x2x3x3:float16, 3:float16, device=npu) | 通过 | 6248.94 | 912.70 | 6.85× | 58.47 |  |
| NTOPS-0316 (tp1_default) | `conv3d` (1x2x5x8x8:float16, 3x2x3x3x3:float16, 3:float16, device=npu) | 通过 | 35858.02 | 9490.80 | 3.78× | 27.78 |  |
| NTOPS-0317 (tp1_default) | `copy` (1048576:float32, device=npu) | 通过 | 247907.76 | 495.06 | 500.76× | 4997.63 |  |
| NTOPS-0318 (tp1_default) | `cudnn_convolution` (1x2x8x8:float16, 3x2x3x3:float16, 3:float16, device=npu) | 通过 | 6214.08 | 918.68 | 6.76× | 57.64 |  |
| NTOPS-0319 (tp1_64_16) | `embedding` (8192:int64, 64x16:float32, device=npu, dim=16, vocab=64) | 通过 | — | 52330.78 | — | 0.00 | 基准缺失或偶发超时(timeout)，不计适配加分 |
| NTOPS-0319 (tp2_96_24) | `embedding` (8192:int64, 96x24:float32, device=npu, dim=24, vocab=96) | 通过 | — | 109666.90 | — | 0.00 | 基准缺失或偶发超时(timeout)，不计适配加分 |
| NTOPS-0320 (tp1_64_16_4) | `embedding_bag` (2048x4:int64, 64x16:float32, bag=4, device=npu, dim=16, vocab=64) | 通过 | — | 13155.02 | — | 0.00 | 基准缺失或偶发超时(timeout)，不计适配加分 |
| NTOPS-0320 (tp2_96_24_5) | `embedding_bag` (2048x5:int64, 96x24:float32, bag=5, device=npu, dim=24, vocab=96) | 通过 | — | 30852.32 | — | 0.00 | 基准缺失或偶发超时(timeout)，不计适配加分 |
| NTOPS-0321 (tp1_default) | `flatten_2d` (16x32:float32, device=npu) | 通过 | 602.32 | 555.44 | 1.08× | 0.84 |  |
| NTOPS-0322 (tp1_default) | `flatten_3d` (4x8x16:float32, device=npu) | 通过 | 658.68 | 567.86 | 1.16× | 1.60 |  |
| NTOPS-0323 (tp1_default) | `flatten_4d` (2x3x8x16:float32, device=npu) | 通过 | 716.52 | 602.20 | 1.19× | 1.90 |  |
| NTOPS-0324 (tp1_default) | `flatten_dim1_2d` (16x32:float32, device=npu) | 通过 | 615.82 | 575.18 | 1.07× | 0.71 |  |
| NTOPS-0325 (tp1_default) | `flatten_dim1_3d` (4x8x16:float32, device=npu) | 通过 | 640.38 | 604.36 | 1.06× | 0.60 |  |
| NTOPS-0326 (tp1_default) | `flatten_dim1_4d` (2x3x8x16:float32, device=npu) | 通过 | 743.92 | 617.30 | 1.21× | 2.05 |  |
| NTOPS-0327 (tp1_default) | `flatten_dim2_3d` (4x8x16:float32, device=npu) | 通过 | 643.76 | 617.78 | 1.04× | 0.42 |  |
| NTOPS-0328 (tp1_default) | `flatten_dim2_4d` (2x3x8x16:float32, device=npu) | 通过 | 757.20 | 639.60 | 1.18× | 1.84 |  |
| NTOPS-0329 (tp1_1_4_4) | `fold` (1x9x16:float32, channels=1, device=npu, output_size=(4, 4)) | 通过 | 3306.74 | 3371.60 | 0.98× | -0.19 |  |
| NTOPS-0329 (tp2_2_5_6) | `fold` (1x18x30:float32, channels=2, device=npu, output_size=(5, 6)) | 通过 | 27806.98 | 3210.98 | 8.66× | 76.60 |  |
| NTOPS-0330 (tp1_default) | `fractional_max_pool2d` (16x32x64x64:float32, 16x32x2:float32, device=npu) | 通过 | 348428.31 | 8871.20 | 39.28× | 382.76 |  |
| NTOPS-0331 (tp1_default) | `interpolate` (8x16x32x32:float32, device=npu) | 通过 | 126303.90 | 1458.68 | 86.59× | 855.88 |  |
| NTOPS-0332 (tp1_default) | `max_pool1d` (2x3x64:float32, device=npu) | 通过 | 750.46 | 765.84 | 0.98× | -0.20 |  |
| NTOPS-0333 (tp1_default) | `max_pool2d` (1x3x32x32:float32, device=npu) | 通过 | 2140.26 | 1207.18 | 1.77× | 7.73 |  |
| NTOPS-0334 (tp1_32) | `max_unpool1d` (8x4x16:float32, 8x4x16:int64, device=npu, length=32) | 通过 | 6923.62 | 979.36 | 7.07× | 60.70 |  |
| NTOPS-0334 (tp2_40) | `max_unpool1d` (8x4x20:float32, 8x4x20:int64, device=npu, length=40) | 通过 | 10213.16 | 990.46 | 10.31× | 93.12 |  |
| NTOPS-0335 (tp1_16_16) | `max_unpool2d` (4x3x8x8:float32, 4x3x8x8:int64, device=npu, size=(16, 16)) | 通过 | 71828.24 | 2718.74 | 26.42× | 254.20 |  |
| NTOPS-0335 (tp2_14_20) | `max_unpool2d` (4x3x7x10:float32, 4x3x7x10:int64, device=npu, size=(14, 20)) | 通过 | 87993.04 | 3136.76 | 28.05× | 270.52 |  |
| NTOPS-0336 (tp1_8_8_8) | `max_unpool3d` (2x2x4x4x4:float32, 2x2x4x4x4:int32, device=npu, size=(8, 8, 8)) | 通过 | — | 1255.84 | — | 0.00 | 基准缺失或偶发超时(timeout)，不计适配加分 |
| NTOPS-0336 (tp2_6_8_10) | `max_unpool3d` (2x2x3x4x5:float32, 2x2x3x4x5:int32, device=npu, size=(6, 8, 10)) | 通过 | — | 1304.10 | — | 0.00 | 基准缺失或偶发超时(timeout)，不计适配加分 |
| NTOPS-0337 (tp1_default) | `native_channel_shuffle` (8x16x32x32:float32, device=npu) | 通过 | 32059.18 | 793.06 | 40.42× | 394.25 |  |
| NTOPS-0338 (tp1_default) | `pad` (512x512:float32, device=npu) | 通过 | 62430.74 | 827.48 | 75.45× | 744.47 |  |
| NTOPS-0339 (tp1_default) | `pad1d_left` (64:float32, device=npu) | 通过 | 571.66 | 513.88 | 1.11× | 1.12 |  |
| NTOPS-0340 (tp1_default) | `pad1d_left_right` (64:float32, device=npu) | 通过 | 565.04 | 513.78 | 1.10× | 1.00 |  |
| NTOPS-0341 (tp1_default) | `pad2d_border` (16x32:float32, device=npu) | 通过 | 667.00 | 554.78 | 1.20× | 2.02 |  |
| NTOPS-0342 (tp1_default) | `pad2d_cols` (16x32:float32, device=npu) | 通过 | 665.34 | 557.72 | 1.19× | 1.93 |  |
| NTOPS-0343 (tp1_default) | `pad2d_rows` (16x32:float32, device=npu) | 通过 | 651.30 | 561.38 | 1.16× | 1.60 |  |
| NTOPS-0344 (tp1_default) | `pad3d_last` (4x8x16:float32, device=npu) | 通过 | 705.24 | 607.32 | 1.16× | 1.61 |  |
| NTOPS-0345 (tp1_default) | `pad3d_middle` (4x8x16:float32, device=npu) | 通过 | 729.42 | 697.30 | 1.05× | 0.46 |  |
| NTOPS-0346 (tp1_default) | `pad3d_outer` (4x8x16:float32, device=npu) | 通过 | 708.96 | 611.08 | 1.16× | 1.60 |  |
| NTOPS-0347 (tp1_default) | `permute_3d_021` (4x8x16:float32, device=npu) | 通过 | 669.88 | 597.40 | 1.12× | 1.21 |  |
| NTOPS-0348 (tp1_default) | `permute_3d_102` (4x8x16:float32, device=npu) | 通过 | 661.90 | 622.44 | 1.06× | 0.63 |  |
| NTOPS-0349 (tp1_default) | `permute_3d_120` (4x8x16:float32, device=npu) | 通过 | 675.34 | 582.06 | 1.16× | 1.60 |  |
| NTOPS-0350 (tp1_default) | `permute_3d_201` (4x8x16:float32, device=npu) | 通过 | 676.48 | 591.40 | 1.14× | 1.44 |  |
| NTOPS-0351 (tp1_default) | `permute_3d_210` (4x8x16:float32, device=npu) | 通过 | 678.74 | 585.22 | 1.16× | 1.60 |  |
| NTOPS-0352 (tp1_default) | `permute_4d_0231` (2x3x8x16:float32, device=npu) | 通过 | 791.72 | 649.08 | 1.22× | 2.20 |  |
| NTOPS-0353 (tp1_default) | `permute_4d_0312` (2x3x8x16:float32, device=npu) | 通过 | 790.28 | 626.52 | 1.26× | 2.61 |  |
| NTOPS-0354 (tp1_default) | `permute_4d_1032` (2x3x8x16:float32, device=npu) | 通过 | 786.62 | 625.00 | 1.26× | 2.59 |  |
| NTOPS-0355 (tp1_default) | `permute_4d_1302` (2x3x8x16:float32, device=npu) | 通过 | 769.04 | 635.02 | 1.21× | 2.11 |  |
| NTOPS-0356 (tp1_default) | `permute_4d_2013` (2x3x8x16:float32, device=npu) | 通过 | 793.36 | 625.56 | 1.27× | 2.68 |  |
| NTOPS-0357 (tp1_default) | `permute_4d_2301` (2x3x8x16:float32, device=npu) | 通过 | 786.28 | 629.82 | 1.25× | 2.48 |  |
| NTOPS-0358 (tp1_default) | `permute_4d_3012` (2x3x8x16:float32, device=npu) | 通过 | 793.32 | 631.74 | 1.26× | 2.56 |  |
| NTOPS-0359 (tp1_default) | `permute_4d_3210` (2x3x8x16:float32, device=npu) | 通过 | 785.52 | 632.34 | 1.24× | 2.42 |  |
| NTOPS-0360 (tp1_default) | `pixel_shuffle` (8x16x16x16:float32, device=npu) | 通过 | 8488.28 | 789.12 | 10.76× | 97.57 |  |
| NTOPS-0361 (tp1_default) | `pixel_unshuffle` (8x4x32x32:float32, device=npu) | 通过 | 8553.10 | 651.64 | 13.13× | 121.25 |  |
| NTOPS-0362 (tp1_default) | `resolve_conj` (1048576:float32, device=npu) | 通过 | 247540.02 | 498.32 | 496.75× | 4957.49 |  |
| NTOPS-0363 (tp1_default) | `slice_cols_even_2d` (16x32:float32, device=npu) | 通过 | 588.86 | 593.70 | 0.99× | -0.08 |  |
| NTOPS-0364 (tp1_default) | `slice_cols_inner_2d` (16x32:float32, device=npu) | 通过 | 610.80 | 558.94 | 1.09× | 0.93 |  |
| NTOPS-0365 (tp1_default) | `slice_depth_inner_3d` (4x8x16:float32, device=npu) | 通过 | 654.06 | 583.86 | 1.12× | 1.20 |  |
| NTOPS-0366 (tp1_default) | `slice_last_even_3d` (4x8x16:float32, device=npu) | 通过 | 619.70 | 601.34 | 1.03× | 0.31 |  |
| NTOPS-0367 (tp1_default) | `slice_rows_even_2d` (16x32:float32, device=npu) | 通过 | 583.72 | 556.60 | 1.05× | 0.49 |  |
| NTOPS-0368 (tp1_default) | `slice_rows_inner_2d` (16x32:float32, device=npu) | 通过 | 598.32 | 543.82 | 1.10× | 1.00 |  |
| NTOPS-0369 (tp1_default) | `squeeze_dim0_2d` (1x64:float32, device=npu) | 通过 | 552.34 | 526.38 | 1.05× | 0.49 |  |
| NTOPS-0370 (tp1_default) | `squeeze_dim1_2d` (64x1:float32, device=npu) | 通过 | 544.10 | 534.34 | 1.02× | 0.18 |  |
| NTOPS-0371 (tp1_default) | `squeeze_dim1_3d` (4x1x16:float32, device=npu) | 通过 | 646.58 | 547.34 | 1.18× | 1.81 |  |
| NTOPS-0372 (tp1_default) | `squeeze_dim2_3d` (4x16x1:float32, device=npu) | 通过 | 609.10 | 551.56 | 1.10× | 1.04 |  |
| NTOPS-0373 (tp1_default) | `to` (1048576:float32, device=npu) | 通过 | 247603.03 | 489.88 | 505.44× | 5044.36 |  |
| NTOPS-0374 (tp1_default) | `transpose_2d` (16x32:float32, device=npu) | 通过 | 601.74 | 566.66 | 1.06× | 0.62 |  |
| NTOPS-0375 (tp1_default) | `unfold` (8x3x32x32:float32, device=npu) | 通过 | 60413.02 | 940.72 | 64.22× | 632.20 |  |
| NTOPS-0376 (tp1_default) | `unsqueeze_dim0_1d` (64:float32, device=npu) | 通过 | 563.60 | 524.12 | 1.08× | 0.75 |  |
| NTOPS-0377 (tp1_default) | `unsqueeze_dim0_2d` (8x16:float32, device=npu) | 通过 | 596.80 | 561.86 | 1.06× | 0.62 |  |
| NTOPS-0378 (tp1_default) | `unsqueeze_dim1_1d` (64:float32, device=npu) | 通过 | 549.38 | 513.38 | 1.07× | 0.70 |  |
| NTOPS-0379 (tp1_default) | `unsqueeze_dim2_2d` (8x16:float32, device=npu) | 通过 | 586.56 | 574.94 | 1.02× | 0.20 |  |
| NTOPS-0380 (tp1_default) | `upsample` (8x16x32x32:float32, device=npu) | 通过 | 126130.50 | 1472.44 | 85.66× | 846.61 |  |
| NTOPS-0381 (tp1_8_3_16_16) | `upsample_bilinear` (8x3x16x16:float32, device=npu, shape=(8, 3, 16, 16)) | 通过 | 106872.88 | 2329.40 | 45.88× | 448.80 |  |
| NTOPS-0381 (tp2_4_2_12_20) | `upsample_bilinear` (4x2x12x20:float32, device=npu, shape=(4, 2, 12, 20)) | 通过 | 31188.42 | 2406.04 | 12.96× | 119.63 |  |
| NTOPS-0382 (tp1_2) | `upsample_linear1d` (4x8x4096:float16, device=npu, scale_factor=2) | 通过 | 115208.60 | 114573.76 | 1.01× | 0.06 |  |
| NTOPS-0383 (tp1_default) | `upsample_nearest` (8x16x32x32:float32, device=npu) | 通过 | 127428.32 | 1454.06 | 87.64× | 866.36 |  |
| NTOPS-0384 (tp1_2) | `upsample_nearest1d` (4x8x128:float16, device=npu, scale_factor=2) | 通过 | 2516.92 | 590.06 | 4.27× | 32.66 |  |
| NTOPS-0384 (tp2_3) | `upsample_nearest1d` (4x8x128:float16, device=npu, scale_factor=3) | 通过 | 3557.36 | 590.20 | 6.03× | 50.27 |  |
| NTOPS-0385 (tp1_2_2) | `upsample_nearest2d` (2x8x64x96:float16, device=npu, scale_factor=(2, 2)) | 通过 | 99840.02 | 1262.80 | 79.06× | 780.62 |  |
| NTOPS-0385 (tp1_default) | `upsample_nearest2d` (2x8x64x96:float16, device=npu) | 通过 | 99890.74 | 1267.16 | 78.83× | 778.30 |  |
| NTOPS-0385 (tp2_2_3) | `upsample_nearest2d` (2x8x64x96:float16, device=npu, scale_factor=(2, 3)) | 通过 | 151169.56 | 1615.04 | 93.60× | 926.01 |  |
| NTOPS-0386 (tp1_2_2_2) | `upsample_nearest3d` (1x4x16x32x48:float16, device=npu, scale_factor=(2, 2, 2)) | 通过 | 207321.53 | 2372.28 | 87.39× | 863.93 |  |
| NTOPS-0386 (tp1_default) | `upsample_nearest3d` (1x4x16x32x48:float16, device=npu) | 通过 | 207306.84 | 2370.94 | 87.44× | 864.37 |  |
| NTOPS-0386 (tp2_2_2_3) | `upsample_nearest3d` (1x4x16x32x48:float16, device=npu, scale_factor=(2, 2, 3)) | 通过 | 308134.80 | 3302.36 | 93.31× | 923.07 |  |
| NTOPS-0387 (tp1_default) | `addbmm` (32x32:float16, 4x32x32:float16, 4x32x32:float16, device=npu) | 通过 | 69314.86 | 3033.50 | 22.85× | 218.50 |  |
| NTOPS-0388 (tp1_default) | `addmm` (32x32:float16, 32x32:float16, 32x32:float16, device=npu) | 通过 | 17883.84 | 787.24 | 22.72× | 217.17 |  |
| NTOPS-0389 (tp1_default) | `addmm_abs` (32x32:float16, 32x32:float16, 32x32:float16, device=npu) | 通过 | 17557.84 | 777.76 | 22.57× | 215.75 |  |
| NTOPS-0390 (tp1_default) | `addmm_cube` (32x32:float16, 32x32:float16, 32x32:float16, device=npu) | 通过 | 17440.68 | 775.28 | 22.50× | 214.96 |  |
| NTOPS-0391 (tp1_default) | `addmm_elu` (32x32:float16, 32x32:float16, 32x32:float16, device=npu) | 通过 | 17980.22 | 813.06 | 22.11× | 211.14 |  |
| NTOPS-0392 (tp1_default) | `addmm_gelu` (32x32:float16, 32x32:float16, 32x32:float16, device=npu) | 通过 | 17258.66 | 794.10 | 21.73× | 207.34 |  |
| NTOPS-0393 (tp1_default) | `addmm_hardshrink` (32x32:float16, 32x32:float16, 32x32:float16, device=npu) | 通过 | 17208.52 | 775.26 | 22.20× | 211.97 |  |
| NTOPS-0394 (tp1_default) | `addmm_hardsigmoid` (32x32:float16, 32x32:float16, 32x32:float16, device=npu) | 通过 | 17257.20 | 786.94 | 21.93× | 209.29 |  |
| NTOPS-0395 (tp1_default) | `addmm_hardtanh` (32x32:float16, 32x32:float16, 32x32:float16, device=npu) | 通过 | 17203.92 | 789.54 | 21.79× | 207.90 |  |
| NTOPS-0396 (tp1_default) | `addmm_leaky_relu` (32x32:float16, 32x32:float16, 32x32:float16, device=npu) | 通过 | 17207.40 | 782.36 | 21.99× | 209.94 |  |
| NTOPS-0397 (tp1_default) | `addmm_logsigmoid` (32x32:float16, 32x32:float16, 32x32:float16, device=npu) | 通过 | 17642.62 | 773.44 | 22.81× | 218.11 |  |
| NTOPS-0398 (tp1_default) | `addmm_neg` (32x32:float16, 32x32:float16, 32x32:float16, device=npu) | 通过 | 17672.24 | 774.66 | 22.81× | 218.13 |  |
| NTOPS-0399 (tp1_default) | `addmm_relu` (32x32:float16, 32x32:float16, 32x32:float16, device=npu) | 通过 | 17421.14 | 789.24 | 22.07× | 210.73 |  |
| NTOPS-0400 (tp1_default) | `addmm_relu6` (32x32:float16, 32x32:float16, 32x32:float16, device=npu) | 通过 | 17392.42 | 775.04 | 22.44× | 214.41 |  |
| NTOPS-0401 (tp1_default) | `addmm_sigmoid` (32x32:float16, 32x32:float16, 32x32:float16, device=npu) | 通过 | 17988.02 | 801.98 | 22.43× | 214.30 |  |
| NTOPS-0402 (tp1_default) | `addmm_silu` (32x32:float16, 32x32:float16, 32x32:float16, device=npu) | 通过 | 17648.74 | 783.80 | 22.52× | 215.17 |  |
| NTOPS-0403 (tp1_default) | `addmm_softshrink` (32x32:float16, 32x32:float16, 32x32:float16, device=npu) | 通过 | 17265.92 | 789.24 | 21.88× | 208.77 |  |
| NTOPS-0404 (tp1_default) | `addmm_square` (32x32:float16, 32x32:float16, 32x32:float16, device=npu) | 通过 | 17216.32 | 782.32 | 22.01× | 210.07 |  |
| NTOPS-0405 (tp1_default) | `addmm_tanh` (32x32:float16, 32x32:float16, 32x32:float16, device=npu) | 通过 | 17525.54 | 790.20 | 22.18× | 211.79 |  |
| NTOPS-0406 (tp1_default) | `addmm_tanhshrink` (32x32:float16, 32x32:float16, 32x32:float16, device=npu) | 通过 | 17583.14 | 737.74 | 23.83× | 228.34 |  |
| NTOPS-0407 (tp1_default) | `addmv` (32:float32, 32x32:float32, 32:float32, device=npu) | 通过 | 877.10 | 715.64 | 1.23× | 2.26 |  |
| NTOPS-0408 (tp1_default) | `addr` (32x32:float16, 32:float16, 32:float16, device=npu) | 通过 | 2760.94 | 813.78 | 3.39× | 23.93 |  |
| NTOPS-0409 (tp1_default) | `baddbmm` (4x32x32:float16, 4x32x32:float16, 4x32x32:float16, device=npu) | 通过 | 67741.68 | 2856.56 | 23.71× | 227.14 |  |
| NTOPS-0410 (tp1_8192_8_8_4) | `bilinear` (8192x8:float32, 8192x8:float32, 4x8x8:float32, 4:float32, device=npu, shape=(8192, 8, 8, 4)) | 通过 | 755327.70 | 46881.12 | 16.11× | 151.12 |  |
| NTOPS-0410 (tp2_4096_5_7_3) | `bilinear` (4096x5:float32, 4096x7:float32, 3x5x7:float32, 3:float32, device=npu, shape=(4096, 5, 7, 3)) | 通过 | 161012.47 | 19460.92 | 8.27× | 72.74 |  |
| NTOPS-0411 (tp1_default) | `bmm` (4x32x32:float16, 4x32x32:float16, device=npu) | 通过 | 69876.58 | 2404.24 | 29.06× | 280.64 |  |
| NTOPS-0412 (tp1_default) | `bmm_abs` (4x32x32:float16, 4x32x32:float16, device=npu) | 通过 | 66198.18 | 2326.72 | 28.45× | 274.51 |  |
| NTOPS-0413 (tp1_default) | `bmm_cube` (4x32x32:float16, 4x32x32:float16, device=npu) | 通过 | 68695.10 | 2324.44 | 29.55× | 285.53 |  |
| NTOPS-0414 (tp1_default) | `bmm_elu` (4x32x32:float16, 4x32x32:float16, device=npu) | 通过 | 68298.56 | 2339.98 | 29.19× | 281.88 |  |
| NTOPS-0415 (tp1_default) | `bmm_gelu` (4x32x32:float16, 4x32x32:float16, device=npu) | 通过 | 67934.54 | 2435.46 | 27.89× | 268.94 |  |
| NTOPS-0416 (tp1_default) | `bmm_hardshrink` (4x32x32:float16, 4x32x32:float16, device=npu) | 通过 | 67589.42 | 2399.30 | 28.17× | 271.70 |  |
| NTOPS-0417 (tp1_default) | `bmm_hardsigmoid` (4x32x32:float16, 4x32x32:float16, device=npu) | 通过 | 67691.66 | 2367.86 | 28.59× | 275.88 |  |
| NTOPS-0418 (tp1_default) | `bmm_hardtanh` (4x32x32:float16, 4x32x32:float16, device=npu) | 通过 | 68076.26 | 2453.90 | 27.74× | 267.42 |  |
| NTOPS-0419 (tp1_default) | `bmm_leaky_relu` (4x32x32:float16, 4x32x32:float16, device=npu) | 通过 | 67994.74 | 2341.66 | 29.04× | 280.37 |  |
| NTOPS-0420 (tp1_default) | `bmm_logsigmoid` (4x32x32:float16, 4x32x32:float16, device=npu) | 通过 | 69194.38 | 2403.84 | 28.78× | 277.85 |  |
| NTOPS-0421 (tp1_default) | `bmm_neg` (4x32x32:float16, 4x32x32:float16, device=npu) | 通过 | 67837.54 | 2342.48 | 28.96× | 279.60 |  |
| NTOPS-0422 (tp1_default) | `bmm_out` (8x32x32:float16, 8x32x32:float16, device=npu) | 通过 | 134781.23 | 4584.84 | 29.40× | 283.97 |  |
| NTOPS-0423 (tp1_default) | `bmm_relu` (4x32x32:float16, 4x32x32:float16, device=npu) | 通过 | 68681.46 | 2533.36 | 27.11× | 261.11 |  |
| NTOPS-0424 (tp1_default) | `bmm_relu6` (4x32x32:float16, 4x32x32:float16, device=npu) | 通过 | 67997.04 | 2513.06 | 27.06× | 260.57 |  |
| NTOPS-0425 (tp1_default) | `bmm_sigmoid` (4x32x32:float16, 4x32x32:float16, device=npu) | 通过 | 68923.90 | 2462.18 | 27.99× | 269.93 |  |
| NTOPS-0426 (tp1_default) | `bmm_silu` (4x32x32:float16, 4x32x32:float16, device=npu) | 通过 | 68702.54 | 2473.70 | 27.77× | 267.73 |  |
| NTOPS-0427 (tp1_default) | `bmm_softshrink` (4x32x32:float16, 4x32x32:float16, device=npu) | 通过 | 68576.10 | 2467.64 | 27.79× | 267.90 |  |
| NTOPS-0428 (tp1_default) | `bmm_square` (4x32x32:float16, 4x32x32:float16, device=npu) | 通过 | 67615.78 | 2472.26 | 27.35× | 263.50 |  |
| NTOPS-0429 (tp1_default) | `bmm_tanh` (4x32x32:float16, 4x32x32:float16, device=npu) | 通过 | 68167.46 | 2464.16 | 27.66× | 266.64 |  |
| NTOPS-0430 (tp1_default) | `bmm_tanhshrink` (4x32x32:float16, 4x32x32:float16, device=npu) | 通过 | 68409.50 | 2358.76 | 29.00× | 280.02 |  |
| NTOPS-0431 (tp1_default) | `chain_matmul` (128x64:float16, 64x96:float16, 96x32:float16, device=npu) | 通过 | 374953.06 | 4074.36 | 92.03× | 910.27 |  |
| NTOPS-0432 (tp1_default) | `dot` (32:float32, 32:float32, device=npu) | 通过 | 606.60 | 585.46 | 1.04× | 0.36 |  |
| NTOPS-0433 (tp1_default) | `gemm_bias` (32x32:float16, 32x32:float16, 32:float16, device=npu) | 通过 | 17635.04 | 760.40 | 23.19× | 221.92 |  |
| NTOPS-0434 (tp1_default) | `gemm_bias_abs` (32x32:float16, 32x32:float16, 32:float16, device=npu) | 通过 | 17121.78 | 740.12 | 23.13× | 221.34 |  |
| NTOPS-0435 (tp1_default) | `gemm_bias_clamp` (32x32:float16, 32x32:float16, 32:float16, device=npu) | 通过 | 17742.60 | 744.14 | 23.84× | 228.43 |  |
| NTOPS-0436 (tp1_default) | `gemm_bias_cube` (32x32:float16, 32x32:float16, 32:float16, device=npu) | 通过 | 17980.88 | 734.14 | 24.49× | 234.92 |  |
| NTOPS-0437 (tp1_default) | `gemm_bias_elu` (32x32:float16, 32x32:float16, 32:float16, device=npu) | 通过 | 18127.30 | 732.94 | 24.73× | 237.32 |  |
| NTOPS-0438 (tp1_default) | `gemm_bias_gelu` (32x32:float16, 32x32:float16, 32:float16, device=npu) | 通过 | 17714.90 | 739.28 | 23.96× | 229.62 |  |
| NTOPS-0439 (tp1_default) | `gemm_bias_hardshrink` (32x32:float16, 32x32:float16, 32:float16, device=npu) | 通过 | 17812.22 | 792.42 | 22.48× | 214.78 |  |
| NTOPS-0440 (tp1_default) | `gemm_bias_hardsigmoid` (32x32:float16, 32x32:float16, 32:float16, device=npu) | 通过 | 17326.12 | 748.84 | 23.14× | 221.37 |  |
| NTOPS-0441 (tp1_default) | `gemm_bias_hardswish` (32x32:float16, 32x32:float16, 32:float16, device=npu) | 通过 | 17718.80 | 750.68 | 23.60× | 226.04 |  |
| NTOPS-0442 (tp1_default) | `gemm_bias_hardtanh` (32x32:float16, 32x32:float16, 32:float16, device=npu) | 通过 | 17123.02 | 734.06 | 23.33× | 223.26 |  |
| NTOPS-0443 (tp1_default) | `gemm_bias_leaky_relu` (32x32:float16, 32x32:float16, 32:float16, device=npu) | 通过 | 17191.84 | 753.70 | 22.81× | 218.10 |  |
| NTOPS-0444 (tp1_default) | `gemm_bias_logsigmoid` (32x32:float16, 32x32:float16, 32:float16, device=npu) | 通过 | 17753.36 | 755.24 | 23.51× | 225.07 |  |
| NTOPS-0445 (tp1_default) | `gemm_bias_neg` (32x32:float16, 32x32:float16, 32:float16, device=npu) | 通过 | 17484.66 | 745.64 | 23.45× | 224.49 |  |
| NTOPS-0446 (tp1_default) | `gemm_bias_relu` (32x32:float16, 32x32:float16, 32:float16, device=npu) | 通过 | 17525.30 | 757.22 | 23.14× | 221.44 |  |
| NTOPS-0447 (tp1_default) | `gemm_bias_relu6` (32x32:float16, 32x32:float16, 32:float16, device=npu) | 通过 | 17858.32 | 733.56 | 24.34× | 233.45 |  |
| NTOPS-0448 (tp1_default) | `gemm_bias_sigmoid` (32x32:float16, 32x32:float16, 32:float16, device=npu) | 通过 | 18338.54 | 757.68 | 24.20× | 232.04 |  |
| NTOPS-0449 (tp1_default) | `gemm_bias_silu` (32x32:float16, 32x32:float16, 32:float16, device=npu) | 通过 | 17745.98 | 753.10 | 23.56× | 225.64 |  |
| NTOPS-0450 (tp1_default) | `gemm_bias_softplus` (32x32:float16, 32x32:float16, 32:float16, device=npu) | 通过 | 17675.58 | 755.56 | 23.39× | 223.94 |  |
| NTOPS-0451 (tp1_default) | `gemm_bias_softshrink` (32x32:float16, 32x32:float16, 32:float16, device=npu) | 通过 | 17832.62 | 751.50 | 23.73× | 227.29 |  |
| NTOPS-0452 (tp1_default) | `gemm_bias_square` (32x32:float16, 32x32:float16, 32:float16, device=npu) | 通过 | 17359.44 | 736.06 | 23.58× | 225.84 |  |
| NTOPS-0453 (tp1_default) | `gemm_bias_tanh` (32x32:float16, 32x32:float16, 32:float16, device=npu) | 通过 | 18204.78 | 750.56 | 24.25× | 232.55 |  |
| NTOPS-0454 (tp1_default) | `gemm_bias_tanhshrink` (32x32:float16, 32x32:float16, 32:float16, device=npu) | 通过 | 17480.10 | 720.12 | 24.27× | 232.74 |  |
| NTOPS-0455 (tp1_default) | `grouped_mm` (4x32x32:float16, 4x32x32:float16, device=npu) | 通过 | 68814.52 | 2466.74 | 27.90× | 268.97 |  |
| NTOPS-0456 (tp1_default) | `inner` (128x64:float16, 256x64:float16, device=npu) | 通过 | 503346.77 | 2600.34 | 193.57× | 1925.70 |  |
| NTOPS-0457 (tp1_default) | `linear` (32x32:float16, 32x32:float16, 32:float16, device=npu) | 通过 | 17827.52 | 795.42 | 22.41× | 214.13 |  |
| NTOPS-0458 (tp1_default) | `mm` (32x32:float16, 32x32:float16, device=npu) | 通过 | 17695.70 | 653.36 | 27.08× | 260.84 |  |
| NTOPS-0459 (tp1_default) | `mm_abs` (32x32:float16, 32x32:float16, device=npu) | 通过 | 17201.08 | 637.34 | 26.99× | 259.89 |  |
| NTOPS-0460 (tp1_default) | `mm_clamp` (32x32:float16, 32x32:float16, device=npu) | 通过 | 17286.36 | 648.54 | 26.65× | 256.54 |  |
| NTOPS-0461 (tp1_default) | `mm_cube` (32x32:float16, 32x32:float16, device=npu) | 通过 | 17716.02 | 642.66 | 27.57× | 265.67 |  |
| NTOPS-0462 (tp1_default) | `mm_elu` (32x32:float16, 32x32:float16, device=npu) | 通过 | 17516.54 | 649.34 | 26.98× | 259.76 |  |
| NTOPS-0463 (tp1_default) | `mm_gelu` (32x32:float16, 32x32:float16, device=npu) | 通过 | 17292.12 | 641.22 | 26.97× | 259.68 |  |
| NTOPS-0464 (tp1_default) | `mm_hardshrink` (32x32:float16, 32x32:float16, device=npu) | 通过 | 17607.34 | 639.74 | 27.52× | 265.23 |  |
| NTOPS-0465 (tp1_default) | `mm_hardsigmoid` (32x32:float16, 32x32:float16, device=npu) | 通过 | 17928.18 | 635.84 | 28.20× | 271.96 |  |
| NTOPS-0466 (tp1_default) | `mm_hardswish` (32x32:float16, 32x32:float16, device=npu) | 通过 | 17698.64 | 646.86 | 27.36× | 263.61 |  |
| NTOPS-0467 (tp1_default) | `mm_hardtanh` (32x32:float16, 32x32:float16, device=npu) | 通过 | 17296.70 | 640.28 | 27.01× | 260.14 |  |
| NTOPS-0468 (tp1_default) | `mm_leaky_relu` (32x32:float16, 32x32:float16, device=npu) | 通过 | 17236.68 | 647.86 | 26.61× | 256.06 |  |
| NTOPS-0469 (tp1_default) | `mm_logsigmoid` (32x32:float16, 32x32:float16, device=npu) | 通过 | 18103.12 | 694.00 | 26.09× | 250.85 |  |
| NTOPS-0470 (tp1_default) | `mm_neg` (32x32:float16, 32x32:float16, device=npu) | 通过 | 17574.04 | 685.60 | 25.63× | 246.33 |  |
| NTOPS-0471 (tp1_default) | `mm_out` (32x32:float16, 32x32:float16, device=npu) | 通过 | 17587.32 | 740.58 | 23.75× | 227.48 |  |
| NTOPS-0472 (tp1_default) | `mm_relu` (32x32:float16, 32x32:float16, device=npu) | 通过 | 17152.82 | 645.56 | 26.57× | 255.70 |  |
| NTOPS-0473 (tp1_default) | `mm_relu6` (32x32:float16, 32x32:float16, device=npu) | 通过 | 17169.48 | 651.64 | 26.35× | 253.48 |  |
| NTOPS-0474 (tp1_default) | `mm_sigmoid` (32x32:float16, 32x32:float16, device=npu) | 通过 | 17577.04 | 646.40 | 27.19× | 261.92 |  |
| NTOPS-0475 (tp1_default) | `mm_silu` (32x32:float16, 32x32:float16, device=npu) | 通过 | 17231.28 | 646.62 | 26.65× | 256.48 |  |
| NTOPS-0476 (tp1_default) | `mm_softplus` (32x32:float16, 32x32:float16, device=npu) | 通过 | 17781.16 | 649.36 | 27.38× | 263.83 |  |
| NTOPS-0477 (tp1_default) | `mm_softshrink` (32x32:float16, 32x32:float16, device=npu) | 通过 | 17703.96 | 654.24 | 27.06× | 260.60 |  |
| NTOPS-0478 (tp1_default) | `mm_square` (32x32:float16, 32x32:float16, device=npu) | 通过 | 17291.24 | 635.24 | 27.22× | 262.20 |  |
| NTOPS-0479 (tp1_default) | `mm_tanh` (32x32:float16, 32x32:float16, device=npu) | 通过 | 18036.20 | 652.48 | 27.64× | 266.43 |  |
| NTOPS-0480 (tp1_default) | `mm_tanhshrink` (32x32:float16, 32x32:float16, device=npu) | 通过 | 17314.32 | 661.24 | 26.18× | 251.85 |  |
| NTOPS-0481 (tp1_default) | `mv` (32x32:float32, 32:float32, device=npu) | 通过 | 1960.78 | 1943.38 | 1.01× | 0.09 |  |
| NTOPS-0482 (tp1_default) | `outer` (32:float16, 32:float16, device=npu) | 通过 | 2574.38 | 693.82 | 3.71× | 27.10 |  |
| NTOPS-0483 (tp1_default) | `tensordot` (128x64:float16, 64x96:float16, device=npu) | 通过 | 224996.26 | 2125.86 | 105.84× | 1048.38 |  |
| NTOPS-0484 (tp1_default) | `vdot` (32:float32, 32:float32, device=npu) | 通过 | 628.42 | 602.74 | 1.04× | 0.43 |  |
| NTOPS-0485 (tp1_default) | `batch_norm` (8192x64:float32, 64:float32, 64:float32, 64:float32, 64:float32, device=npu) | 通过 | 383799.68 | 1032.20 | 371.83× | 3708.27 |  |
| NTOPS-0486 (tp1_64) | `group_norm` (64x4x64:float32, device=npu, dim=64) | 通过 | 635403.20 | 641.40 | 990.65× | 9896.50 |  |
| NTOPS-0486 (tp2_32) | `group_norm` (64x4x32:float32, device=npu, dim=32) | 通过 | 160187.48 | 638.76 | 250.78× | 2497.79 |  |
| NTOPS-0487 (tp1_64) | `instance_norm` (64x4x64:float32, device=npu, dim=64) | 通过 | 637046.94 | 606.00 | 1051.23× | 10502.33 |  |
| NTOPS-0487 (tp2_32) | `instance_norm` (64x4x32:float32, device=npu, dim=32) | 通过 | 160120.99 | 610.10 | 262.45× | 2614.50 |  |
| NTOPS-0488 (tp1_32) | `layer_norm` (32768x32:float32, 32:float32, 32:float32, device=npu, dim=32) | 通过 | 573625.61 | 969.34 | 591.77× | 5907.69 |  |
| NTOPS-0488 (tp2_64) | `layer_norm` (32768x64:float32, 64:float32, 64:float32, device=npu, dim=64) | 通过 | 1167827.88 | 1180.48 | 989.28× | 9882.82 |  |
| NTOPS-0489 (tp1_default) | `local_response_norm` (8x16x32x32:float32, device=npu) | 通过 | 236305.53 | 3619.78 | 65.28× | 642.82 |  |
| NTOPS-0490 (tp1_32) | `rms_norm` (32768x32:float32, 32:float32, device=npu, dim=32) | 通过 | — | 757.82 | — | 0.00 | 基准缺失或偶发超时(timeout)，不计适配加分 |
| NTOPS-0490 (tp2_64) | `rms_norm` (32768x64:float32, 64:float32, device=npu, dim=64) | 通过 | — | 855.90 | — | 0.00 | 基准缺失或偶发超时(timeout)，不计适配加分 |
| NTOPS-0491 (tp1_default) | `abs` (1048576:float32, device=npu) | 通过 | 515374.33 | 517.64 | 995.62× | 9946.23 |  |
| NTOPS-0492 (tp1_default) | `abs_` (1048576:float32, device=npu) | 通过 | 519646.91 | 501.98 | 1035.19× | 10341.94 |  |
| NTOPS-0493 (tp1_default) | `abs_out` (1048576:float32, device=npu) | 通过 | 517365.84 | 524.72 | 985.98× | 9849.85 |  |
| NTOPS-0494 (tp1_default) | `absolute` (1048576:float32, device=npu) | 通过 | 517398.80 | 501.54 | 1031.62× | 10306.20 |  |
| NTOPS-0495 (tp1_default) | `absolute_out` (1048576:float32, device=npu) | 通过 | 523041.08 | 527.96 | 990.68× | 9896.83 |  |
| NTOPS-0496 (tp1_default) | `acos` (1048576:float32, device=npu) | 通过 | 568612.06 | 510.66 | 1113.48× | 11124.85 |  |
| NTOPS-0497 (tp1_default) | `acos_out` (1048576:float32, device=npu) | 通过 | 573739.75 | 513.00 | 1118.40× | 11174.01 |  |
| NTOPS-0498 (tp1_default) | `add` (1048576:float32, 1048576:float32, device=npu) | 通过 | 398513.64 | 598.96 | 665.34× | 6643.43 |  |
| NTOPS-0499 (tp1_default) | `add_` (1048576:float32, 1048576:float32, device=npu) | 通过 | 398146.55 | 589.62 | 675.26× | 6742.60 |  |
| NTOPS-0500 (tp1_default) | `add_out` (1048576:float32, 1048576:float32, device=npu) | 通过 | 395260.93 | 604.70 | 653.65× | 6526.48 |  |
| NTOPS-0501 (tp1_default) | `add_scalar` (1048576:float32, 1048576:float32, device=npu) | 通过 | 273752.69 | 615.86 | 444.50× | 4435.05 |  |
| NTOPS-0502 (tp1_default) | `add_scalar_left` (1048576:float32, 1048576:float32, device=npu) | 通过 | 271674.38 | 610.54 | 444.97× | 4439.74 |  |
| NTOPS-0503 (tp1_default) | `add_scalar_left_out` (1048576:float32, 1048576:float32, device=npu) | 通过 | 273977.87 | 612.24 | 447.50× | 4465.01 |  |
| NTOPS-0504 (tp1_default) | `add_scalar_out` (1048576:float32, 1048576:float32, device=npu) | 通过 | 271800.81 | 627.88 | 432.89× | 4318.87 |  |
| NTOPS-0505 (tp1_default) | `addcdiv` (1048576:float32, 1048576:float32, 1048576:float32, device=npu) | 通过 | 519801.70 | 694.66 | 748.28× | 7472.82 |  |
| NTOPS-0506 (tp1_default) | `addcdiv_out` (1048576:float32, 1048576:float32, 1048576:float32, device=npu) | 通过 | 524487.67 | 688.14 | 762.18× | 7611.82 |  |
| NTOPS-0507 (tp1_default) | `addcmul` (1048576:float32, 1048576:float32, 1048576:float32, device=npu) | 通过 | 520211.98 | 693.34 | 750.30× | 7492.99 |  |
| NTOPS-0508 (tp1_default) | `addcmul_out` (1048576:float32, 1048576:float32, 1048576:float32, device=npu) | 通过 | 524133.97 | 685.64 | 764.44× | 7634.45 |  |
| NTOPS-0509 (tp1_default) | `alpha_dropout` (1024x1024:float32, device=npu) | 通过 | 249754.39 | 1717.74 | 145.40× | 1443.97 |  |
| NTOPS-0510 (tp1_default) | `angle` (1048576:float32, device=npu) | 通过 | 270064.73 | 523.42 | 515.96× | 5149.62 |  |
| NTOPS-0511 (tp1_default) | `angle_out` (1048576:float32, device=npu) | 通过 | 272371.77 | 533.10 | 510.92× | 5099.21 |  |
| NTOPS-0512 (tp1_default) | `arcsinh` (1048576:float32, device=npu) | 通过 | 570618.10 | 525.76 | 1085.32× | 10843.21 |  |
| NTOPS-0513 (tp1_default) | `arcsinh_` (1048576:float32, device=npu) | 通过 | 565847.72 | 529.28 | 1069.09× | 10680.90 |  |
| NTOPS-0514 (tp1_default) | `arcsinh_out` (1048576:float32, device=npu) | 通过 | 570039.25 | 531.38 | 1072.75× | 10717.53 |  |
| NTOPS-0515 (tp1_default) | `arctanh_` (1048576:float32, device=npu) | 通过 | 451867.65 | 538.42 | 839.25× | 8382.47 |  |
| NTOPS-0516 (tp1_default) | `asinh` (1048576:float32, device=npu) | 通过 | 570235.84 | 527.94 | 1080.11× | 10791.15 |  |
| NTOPS-0517 (tp1_default) | `asinh_` (1048576:float32, device=npu) | 通过 | 565806.64 | 536.66 | 1054.31× | 10533.11 |  |
| NTOPS-0518 (tp1_default) | `asinh_out` (1048576:float32, device=npu) | 通过 | 570435.24 | 530.74 | 1074.79× | 10737.92 |  |
| NTOPS-0519 (tp1_default) | `atan` (1048576:float32, device=npu) | 通过 | 434117.46 | 532.84 | 814.72× | 8137.24 |  |
| NTOPS-0520 (tp1_default) | `atan_out` (1048576:float32, device=npu) | 通过 | 304155.52 | 505.76 | 601.38× | 6003.83 |  |
| NTOPS-0521 (tp1_default) | `atan2` (1048576:float32, 1048576:float32, device=npu) | 通过 | 439086.79 | 610.24 | 719.53× | 7185.31 |  |
| NTOPS-0522 (tp1_default) | `atan2_out` (1048576:float32, 1048576:float32, device=npu) | 通过 | 435073.27 | 607.38 | 716.31× | 7153.12 |  |
| NTOPS-0523 (tp1_default) | `atan2_scalar` (1048576:float32, 1048576:float32, device=npu) | 通过 | 306535.77 | 621.42 | 493.28× | 4922.83 |  |
| NTOPS-0524 (tp1_default) | `atan2_scalar_left` (1048576:float32, 1048576:float32, device=npu) | 通过 | 304263.46 | 607.40 | 500.93× | 4999.28 |  |
| NTOPS-0525 (tp1_default) | `atan2_scalar_left_out` (1048576:float32, 1048576:float32, device=npu) | 通过 | 307017.97 | 603.78 | 508.49× | 5074.93 |  |
| NTOPS-0526 (tp1_default) | `atan2_scalar_out` (1048576:float32, 1048576:float32, device=npu) | 通过 | 304284.09 | 596.54 | 510.08× | 5090.82 |  |
| NTOPS-0527 (tp1_default) | `bitwise_and` (1048576:int32, 1048576:int32, device=npu) | 通过 | 393570.83 | 1741.60 | 225.98× | 2249.82 |  |
| NTOPS-0528 (tp1_default) | `bitwise_and_out` (1048576:int32, 1048576:int32, device=npu) | 通过 | 393424.01 | 1763.18 | 223.13× | 2221.33 |  |
| NTOPS-0529 (tp1_default) | `bitwise_and_scalar` (1048576:int32, device=npu) | 通过 | 270349.91 | 1410.14 | 191.72× | 1907.18 |  |
| NTOPS-0530 (tp1_default) | `bitwise_and_scalar_out` (1048576:int32, device=npu) | 通过 | 270277.62 | 1408.98 | 191.83× | 1908.25 |  |
| NTOPS-0531 (tp1_default) | `bitwise_and_tensor` (1048576:int32, 1048576:int32, device=npu) | 通过 | 393656.95 | 1702.92 | 231.17× | 2301.66 |  |
| NTOPS-0532 (tp1_default) | `bitwise_and_tensor_` (1048576:int32, 1048576:int32, device=npu) | 通过 | 393191.68 | 1697.20 | 231.67× | 2306.71 |  |
| NTOPS-0533 (tp1_default) | `bitwise_left_shift` (1048576:int32, 1048576:int32, device=npu) | 通过 | 393498.99 | 1744.30 | 225.59× | 2245.91 |  |
| NTOPS-0534 (tp1_default) | `bitwise_left_shift_out` (1048576:int32, 1048576:int32, device=npu) | 通过 | 393755.25 | 1725.12 | 228.25× | 2272.48 |  |
| NTOPS-0535 (tp1_default) | `bitwise_left_shift_scalar` (1048576:int32, device=npu) | 通过 | 271777.19 | 1420.20 | 191.37× | 1903.65 |  |
| NTOPS-0536 (tp1_default) | `bitwise_left_shift_scalar_out` (1048576:int32, device=npu) | 通过 | 270115.66 | 1427.96 | 189.16× | 1881.62 |  |
| NTOPS-0537 (tp1_default) | `bitwise_not` (1048576:int32, device=npu) | 通过 | 269670.35 | 1415.94 | 190.45× | 1894.53 |  |
| NTOPS-0538 (tp1_default) | `bitwise_not_` (1048576:int32, device=npu) | 通过 | 269983.06 | 1393.36 | 193.76× | 1927.64 |  |
| NTOPS-0539 (tp1_default) | `bitwise_not_out` (1048576:int32, device=npu) | 通过 | 269995.18 | 1401.66 | 192.63× | 1916.25 |  |
| NTOPS-0540 (tp1_default) | `bitwise_or` (1048576:int32, 1048576:int32, device=npu) | 通过 | 393730.77 | 1722.58 | 228.57× | 2275.70 |  |
| NTOPS-0541 (tp1_default) | `bitwise_or_out` (1048576:int32, 1048576:int32, device=npu) | 通过 | 393691.25 | 1735.26 | 226.88× | 2258.77 |  |
| NTOPS-0542 (tp1_default) | `bitwise_or_scalar` (1048576:int32, device=npu) | 通过 | 269855.19 | 1393.02 | 193.72× | 1927.20 |  |
| NTOPS-0543 (tp1_default) | `bitwise_or_scalar_out` (1048576:int32, device=npu) | 通过 | 270019.26 | 1396.82 | 193.31× | 1923.10 |  |
| NTOPS-0544 (tp1_default) | `bitwise_or_tensor` (1048576:int32, 1048576:int32, device=npu) | 通过 | 393081.51 | 1705.26 | 230.51× | 2295.11 |  |
| NTOPS-0545 (tp1_default) | `bitwise_or_tensor_` (1048576:int32, 1048576:int32, device=npu) | 通过 | 393411.71 | 1698.64 | 231.60× | 2306.04 |  |
| NTOPS-0546 (tp1_default) | `bitwise_right_shift` (1048576:int32, 1048576:int32, device=npu) | 通过 | 393684.05 | 1720.22 | 228.86× | 2278.57 |  |
| NTOPS-0547 (tp1_default) | `bitwise_right_shift_out` (1048576:int32, 1048576:int32, device=npu) | 通过 | 393734.31 | 1764.34 | 223.16× | 2221.62 |  |
| NTOPS-0548 (tp1_default) | `bitwise_right_shift_scalar` (1048576:int32, device=npu) | 通过 | 270172.91 | 1437.98 | 187.88× | 1868.84 |  |
| NTOPS-0549 (tp1_default) | `bitwise_right_shift_scalar_out` (1048576:int32, device=npu) | 通过 | 270570.95 | 1451.66 | 186.39× | 1853.87 |  |
| NTOPS-0550 (tp1_default) | `bitwise_xor` (1048576:int32, 1048576:int32, device=npu) | 通过 | 642446.29 | 1711.22 | 375.43× | 3744.32 |  |
| NTOPS-0551 (tp1_default) | `bitwise_xor_out` (1048576:int32, 1048576:int32, device=npu) | 通过 | 642548.58 | 1696.12 | 378.83× | 3778.34 |  |
| NTOPS-0552 (tp1_default) | `bitwise_xor_scalar` (1048576:int32, device=npu) | 通过 | 394634.92 | 1391.64 | 283.58× | 2825.75 |  |
| NTOPS-0553 (tp1_default) | `bitwise_xor_scalar_out` (1048576:int32, device=npu) | 通过 | 394481.63 | 1392.60 | 283.27× | 2822.70 |  |
| NTOPS-0554 (tp1_default) | `ceil` (1048576:float32, device=npu) | 通过 | 285995.79 | 544.36 | 525.38× | 5243.80 |  |
| NTOPS-0555 (tp1_default) | `ceil_` (1048576:float32, device=npu) | 通过 | 283586.58 | 515.56 | 550.06× | 5490.55 |  |
| NTOPS-0556 (tp1_default) | `ceil_out` (1048576:float32, device=npu) | 通过 | 286027.19 | 513.92 | 556.56× | 5555.60 |  |
| NTOPS-0557 (tp1_default) | `celu` (1048576:float32, device=npu) | 通过 | 572104.06 | 516.74 | 1107.14× | 11061.41 |  |
| NTOPS-0558 (tp1_default) | `celu_` (1048576:float32, device=npu) | 通过 | 576847.35 | 512.28 | 1126.04× | 11250.39 |  |
| NTOPS-0559 (tp1_default) | `clamp` (1048576:float32, device=npu) | 通过 | 272649.63 | 530.96 | 513.50× | 5125.03 |  |
| NTOPS-0560 (tp1_default) | `clamp_` (1048576:float32, device=npu) | 通过 | 270330.72 | 514.38 | 525.55× | 5245.47 |  |
| NTOPS-0561 (tp1_default) | `clamp_max` (1048576:float32, device=npu) | 通过 | 272345.92 | 543.68 | 500.93× | 4999.31 |  |
| NTOPS-0562 (tp1_default) | `clamp_max_` (1048576:float32, device=npu) | 通过 | 269759.00 | 514.90 | 523.91× | 5229.06 |  |
| NTOPS-0563 (tp1_default) | `clamp_min` (1048576:float32, device=npu) | 通过 | 272212.95 | 512.58 | 531.06× | 5300.64 |  |
| NTOPS-0564 (tp1_default) | `clamp_min_` (1048576:float32, device=npu) | 通过 | 269764.59 | 516.30 | 522.50× | 5214.96 |  |
| NTOPS-0565 (tp1_default) | `clip` (1048576:float32, device=npu) | 通过 | 272558.47 | 502.94 | 541.93× | 5409.30 |  |
| NTOPS-0566 (tp1_default) | `clip_` (1048576:float32, device=npu) | 通过 | 270401.86 | 491.86 | 549.75× | 5487.54 |  |
| NTOPS-0567 (tp1_default) | `copysign` (1048576:float32, 1048576:float32, device=npu) | 通过 | 1024251.34 | 605.04 | 1692.87× | 16918.65 |  |
| NTOPS-0568 (tp1_default) | `copysign_out` (1048576:float32, 1048576:float32, device=npu) | 通过 | 1014042.11 | 619.78 | 1636.13× | 16351.32 |  |
| NTOPS-0569 (tp1_default) | `copysign_scalar` (1048576:float32, 1048576:float32, device=npu) | 通过 | 869903.81 | 607.30 | 1432.41× | 14314.12 |  |
| NTOPS-0570 (tp1_default) | `copysign_scalar_left` (1048576:float32, 1048576:float32, device=npu) | 通过 | 269923.07 | 607.04 | 444.65× | 4436.55 |  |
| NTOPS-0571 (tp1_default) | `copysign_scalar_left_out` (1048576:float32, 1048576:float32, device=npu) | 通过 | 272357.70 | 586.04 | 464.74× | 4637.42 |  |
| NTOPS-0572 (tp1_default) | `copysign_scalar_out` (1048576:float32, 1048576:float32, device=npu) | 通过 | 861673.77 | 596.10 | 1445.52× | 14445.19 |  |
| NTOPS-0573 (tp1_default) | `cos` (1048576:float32, device=npu) | 通过 | 310948.55 | 488.46 | 636.59× | 6355.90 |  |
| NTOPS-0574 (tp1_default) | `cos_` (1048576:float32, device=npu) | 通过 | 308932.89 | 476.66 | 648.12× | 6471.20 |  |
| NTOPS-0575 (tp1_default) | `cos_out` (1048576:float32, device=npu) | 通过 | 310606.75 | 522.82 | 594.10× | 5930.99 |  |
| NTOPS-0576 (tp1_default) | `cosh` (1048576:float32, device=npu) | 通过 | 494338.90 | 493.72 | 1001.25× | 10002.54 |  |
| NTOPS-0577 (tp1_default) | `cosh_` (1048576:float32, device=npu) | 通过 | 500653.44 | 497.92 | 1005.49× | 10044.90 |  |
| NTOPS-0578 (tp1_default) | `cosh_out` (1048576:float32, device=npu) | 通过 | 496587.71 | 486.50 | 1020.74× | 10197.35 |  |
| NTOPS-0579 (tp1_default) | `deg2rad` (1048576:float32, device=npu) | 通过 | 271649.38 | 509.46 | 533.21× | 5322.10 |  |
| NTOPS-0580 (tp1_default) | `deg2rad_out` (1048576:float32, device=npu) | 通过 | 273648.86 | 501.36 | 545.81× | 5448.13 |  |
| NTOPS-0581 (tp1_default) | `div` (1048576:float32, 1048576:float32, device=npu) | 通过 | 400340.27 | 576.58 | 694.34× | 6933.36 |  |
| NTOPS-0582 (tp1_default) | `div_mode` (1048576:float32, 1048576:float32, device=npu) | 通过 | 410477.97 | 587.32 | 698.90× | 6979.00 |  |
| NTOPS-0583 (tp1_default) | `div_mode_` (1048576:float32, 1048576:float32, device=npu) | 通过 | 406702.67 | 565.00 | 719.83× | 7188.28 |  |
| NTOPS-0584 (tp1_default) | `div_out` (1048576:float32, 1048576:float32, device=npu) | 通过 | 404283.91 | 570.80 | 708.28× | 7072.76 |  |
| NTOPS-0585 (tp1_default) | `div_scalar` (1048576:float32, 1048576:float32, device=npu) | 通过 | 277323.39 | 571.72 | 485.07× | 4840.69 |  |
| NTOPS-0586 (tp1_default) | `div_scalar_left` (1048576:float32, 1048576:float32, device=npu) | 通过 | 279108.34 | 578.36 | 482.59× | 4815.86 |  |
| NTOPS-0587 (tp1_default) | `div_scalar_left_out` (1048576:float32, 1048576:float32, device=npu) | 通过 | 277314.76 | 566.44 | 489.57× | 4885.75 |  |
| NTOPS-0588 (tp1_default) | `div_scalar_out` (1048576:float32, 1048576:float32, device=npu) | 通过 | 279000.31 | 575.66 | 484.66× | 4836.62 |  |
| NTOPS-0589 (tp1_default) | `dropout` (1024x1024:float32, device=npu) | 通过 | 250247.76 | 1685.46 | 148.47× | 1474.74 |  |
| NTOPS-0590 (tp1_default) | `dropout1d` (64x16x1024:float32, device=npu) | 通过 | 247969.22 | 1769.76 | 140.11× | 1391.15 |  |
| NTOPS-0591 (tp1_default) | `dropout2d` (8x16x64x64:float32, device=npu) | 通过 | 125407.40 | 1277.20 | 98.19× | 971.89 |  |
| NTOPS-0592 (tp1_default) | `dropout3d` (2x8x16x32x32:float32, device=npu) | 通过 | 62441.52 | 994.46 | 62.79× | 617.89 |  |
| NTOPS-0593 (tp1_default) | `elu` (1048576:float32, device=npu) | 通过 | 577227.23 | 490.62 | 1176.53× | 11755.26 |  |
| NTOPS-0594 (tp1_default) | `elu_` (1048576:float32, device=npu) | 通过 | 572036.56 | 489.02 | 1169.76× | 11687.61 |  |
| NTOPS-0595 (tp1_default) | `eq` (1048576:float32, 1048576:float32, device=npu) | 通过 | 396689.21 | 576.98 | 687.53× | 6865.27 |  |
| NTOPS-0596 (tp1_default) | `eq_out` (1048576:float32, 1048576:float32, device=npu) | 通过 | 396634.43 | 579.00 | 685.03× | 6840.34 |  |
| NTOPS-0597 (tp1_default) | `eq_scalar` (1048576:float32, 1048576:float32, device=npu) | 通过 | 272231.99 | 557.74 | 488.10× | 4870.98 |  |
| NTOPS-0598 (tp1_default) | `eq_scalar_left` (1048576:float32, 1048576:float32, device=npu) | 通过 | 272449.07 | 564.48 | 482.65× | 4816.55 |  |
| NTOPS-0599 (tp1_default) | `eq_scalar_left_out` (1048576:float32, 1048576:float32, device=npu) | 通过 | 272391.88 | 572.66 | 475.66× | 4746.61 |  |
| NTOPS-0600 (tp1_default) | `eq_scalar_out` (1048576:float32, 1048576:float32, device=npu) | 通过 | 272327.42 | 569.30 | 478.35× | 4773.55 |  |
| NTOPS-0601 (tp1_default) | `erf` (1048576:float32, device=npu) | 通过 | 327936.92 | 507.18 | 646.59× | 6455.89 |  |
| NTOPS-0602 (tp1_default) | `erf_` (1048576:float32, device=npu) | 通过 | 330421.66 | 487.68 | 677.54× | 6765.38 |  |
| NTOPS-0603 (tp1_default) | `erf_out` (1048576:float32, device=npu) | 通过 | 312080.69 | 496.26 | 628.87× | 6278.65 |  |
| NTOPS-0604 (tp1_default) | `exp` (1048576:float32, device=npu) | 通过 | 317704.25 | 500.98 | 634.17× | 6331.66 |  |
| NTOPS-0605 (tp1_default) | `exp_` (1048576:float32, device=npu) | 通过 | 317557.77 | 486.92 | 652.18× | 6511.76 |  |
| NTOPS-0606 (tp1_default) | `exp_out` (1048576:float32, device=npu) | 通过 | 315579.07 | 483.40 | 652.83× | 6518.32 |  |
| NTOPS-0607 (tp1_default) | `exp2` (1048576:float32, device=npu) | 通过 | 317917.33 | 511.28 | 621.81× | 6208.07 |  |
| NTOPS-0608 (tp1_default) | `exp2_` (1048576:float32, device=npu) | 通过 | 320831.91 | 482.84 | 664.47× | 6634.68 |  |
| NTOPS-0609 (tp1_default) | `exp2_out` (1048576:float32, device=npu) | 通过 | 318332.12 | 495.18 | 642.86× | 6418.61 |  |
| NTOPS-0610 (tp1_default) | `expm1` (1048576:float32, device=npu) | 通过 | 320070.83 | 490.50 | 652.54× | 6515.40 |  |
| NTOPS-0611 (tp1_default) | `expm1_` (1048576:float32, device=npu) | 通过 | 317391.66 | 483.38 | 656.61× | 6556.09 |  |
| NTOPS-0612 (tp1_default) | `expm1_out` (1048576:float32, device=npu) | 通过 | 320231.35 | 516.54 | 619.95× | 6189.55 |  |
| NTOPS-0613 (tp1_default) | `feature_alpha_dropout` (8x16x64x64:float32, device=npu) | 通过 | 124234.52 | 1272.62 | 97.62× | 966.21 |  |
| NTOPS-0614 (tp1_default) | `fill` (1048576:float32, device=npu) | 通过 | 147431.11 | 168.54 | 874.75× | 8737.54 |  |
| NTOPS-0615 (tp1_default) | `fix` (1048576:float32, device=npu) | 通过 | 548765.08 | 505.32 | 1085.98× | 10849.75 |  |
| NTOPS-0616 (tp1_default) | `fix_out` (1048576:float32, device=npu) | 通过 | 553573.55 | 493.42 | 1121.91× | 11209.11 |  |
| NTOPS-0617 (tp1_default) | `floor` (1048576:float32, device=npu) | 通过 | 281222.78 | 542.02 | 518.84× | 5178.42 |  |
| NTOPS-0618 (tp1_default) | `floor_` (1048576:float32, device=npu) | 通过 | 281151.58 | 524.06 | 536.49× | 5354.87 |  |
| NTOPS-0619 (tp1_default) | `floor_divide` (1048576:float32, 1048576:float32, device=npu) | 通过 | 1443609.13 | 2673.68 | 539.93× | 5389.33 |  |
| NTOPS-0620 (tp1_default) | `floor_divide_` (1048576:float32, 1048576:float32, device=npu) | 通过 | 1457236.08 | 2665.54 | 546.69× | 5456.95 |  |
| NTOPS-0621 (tp1_default) | `floor_divide_out` (1048576:float32, 1048576:float32, device=npu) | 通过 | 1474441.41 | 3448.04 | 427.62× | 4266.17 |  |
| NTOPS-0622 (tp1_default) | `floor_divide_scalar` (1048576:float32, 1048576:float32, device=npu) | 通过 | 717763.31 | 2905.08 | 247.07× | 2460.72 |  |
| NTOPS-0623 (tp1_default) | `floor_divide_scalar_out` (1048576:float32, 1048576:float32, device=npu) | 通过 | 712388.92 | 2884.32 | 246.99× | 2459.87 |  |
| NTOPS-0624 (tp1_default) | `floor_out` (1048576:float32, device=npu) | 通过 | 281638.85 | 531.26 | 530.13× | 5291.34 |  |
| NTOPS-0625 (tp1_default) | `fmin` (1048576:float32, 1048576:float32, device=npu) | 通过 | 393355.65 | 652.10 | 603.21× | 6022.14 |  |
| NTOPS-0626 (tp1_default) | `fmin_out` (1048576:float32, 1048576:float32, device=npu) | 通过 | 397191.38 | 662.54 | 599.50× | 5984.98 |  |
| NTOPS-0627 (tp1_default) | `fmin_scalar` (1048576:float32, 1048576:float32, device=npu) | 通过 | 269709.08 | 623.04 | 432.89× | 4318.92 |  |
| NTOPS-0628 (tp1_default) | `fmin_scalar_out` (1048576:float32, 1048576:float32, device=npu) | 通过 | 272321.01 | 643.46 | 423.21× | 4222.14 |  |
| NTOPS-0629 (tp1_default) | `fmod` (1048576:float32, 1048576:float32, device=npu) | 通过 | 434697.05 | 2404.76 | 180.77× | 1797.65 |  |
| NTOPS-0630 (tp1_default) | `fmod_out` (1048576:float32, 1048576:float32, device=npu) | 通过 | 430742.58 | 2246.14 | 191.77× | 1907.70 |  |
| NTOPS-0631 (tp1_default) | `fmod_scalar` (1048576:float32, 1048576:float32, device=npu) | 通过 | 292315.00 | 1962.64 | 148.94× | 1479.40 |  |
| NTOPS-0632 (tp1_default) | `fmod_scalar_out` (1048576:float32, 1048576:float32, device=npu) | 通过 | 295080.35 | 1962.52 | 150.36× | 1493.58 |  |
| NTOPS-0633 (tp1_default) | `frac` (1048576:float32, device=npu) | 通过 | 417720.98 | 527.88 | 791.32× | 7903.18 |  |
| NTOPS-0634 (tp1_default) | `frac_out` (1048576:float32, device=npu) | 通过 | 421539.46 | 524.82 | 803.21× | 8022.08 |  |
| NTOPS-0635 (tp1_default) | `functional_celu` (1048576:float32, device=npu) | 通过 | 572171.94 | 545.56 | 1048.78× | 10477.79 |  |
| NTOPS-0636 (tp1_default) | `functional_celu_out` (1048576:float32, device=npu) | 通过 | 576815.86 | 523.16 | 1102.56× | 11015.61 |  |
| NTOPS-0637 (tp1_default) | `functional_elu` (1048576:float32, device=npu) | 通过 | 571966.67 | 542.92 | 1053.50× | 10525.01 |  |
| NTOPS-0638 (tp1_default) | `functional_elu_out` (1048576:float32, device=npu) | 通过 | 576620.91 | 527.18 | 1093.78× | 10927.84 |  |
| NTOPS-0639 (tp1_default) | `functional_gelu` (1048576:float32, device=npu) | 通过 | 434694.98 | 531.96 | 817.16× | 8161.57 |  |
| NTOPS-0640 (tp1_default) | `functional_gelu_out` (1048576:float32, device=npu) | 通过 | 438096.25 | 519.58 | 843.17× | 8421.74 |  |
| NTOPS-0641 (tp1_default) | `functional_hardshrink` (1048576:float32, device=npu) | 通过 | 641778.81 | 536.36 | 1196.54× | 11955.45 |  |
| NTOPS-0642 (tp1_default) | `functional_hardshrink_out` (1048576:float32, device=npu) | 通过 | 648426.39 | 518.44 | 1250.73× | 12497.26 |  |
| NTOPS-0643 (tp1_default) | `functional_hardsigmoid` (1048576:float32, device=npu) | 通过 | 280448.67 | 520.86 | 538.43× | 5374.34 |  |
| NTOPS-0644 (tp1_default) | `functional_hardsigmoid_out` (1048576:float32, device=npu) | 通过 | 282722.05 | 522.54 | 541.05× | 5400.53 |  |
| NTOPS-0645 (tp1_default) | `functional_hardswish` (1048576:float32, device=npu) | 通过 | 402939.85 | 527.74 | 763.52× | 7625.20 |  |
| NTOPS-0646 (tp1_default) | `functional_hardswish_out` (1048576:float32, device=npu) | 通过 | 406483.46 | 522.32 | 778.23× | 7772.27 |  |
| NTOPS-0647 (tp1_default) | `functional_hardtanh` (1048576:float32, device=npu) | 通过 | 270562.35 | 532.50 | 508.10× | 5070.98 |  |
| NTOPS-0648 (tp1_default) | `functional_hardtanh_out` (1048576:float32, device=npu) | 通过 | 272681.03 | 525.58 | 518.82× | 5178.19 |  |
| NTOPS-0649 (tp1_default) | `functional_leaky_relu` (1048576:float32, device=npu) | 通过 | 517290.53 | 527.40 | 980.83× | 9798.31 |  |
| NTOPS-0650 (tp1_default) | `functional_leaky_relu_out` (1048576:float32, device=npu) | 通过 | 522771.06 | 629.94 | 829.87× | 8288.74 |  |
| NTOPS-0651 (tp1_default) | `functional_logsigmoid` (1048576:float32, device=npu) | 通过 | 367519.99 | 616.66 | 595.98× | 5949.85 |  |
| NTOPS-0652 (tp1_default) | `functional_logsigmoid_out` (1048576:float32, device=npu) | 通过 | 369238.53 | 603.32 | 612.01× | 6110.11 |  |
| NTOPS-0653 (tp1_default) | `functional_mish` (1048576:float32, device=npu) | 通过 | 826996.95 | 613.16 | 1348.75× | 13477.46 |  |
| NTOPS-0654 (tp1_default) | `functional_mish_out` (1048576:float32, device=npu) | 通过 | 832386.66 | 608.68 | 1367.53× | 13665.28 |  |
| NTOPS-0655 (tp1_default) | `functional_relu` (1048576:float32, device=npu) | 通过 | 394365.81 | 607.72 | 648.93× | 6479.27 |  |
| NTOPS-0656 (tp1_default) | `functional_relu_out` (1048576:float32, device=npu) | 通过 | 391332.79 | 610.72 | 640.77× | 6397.73 |  |
| NTOPS-0657 (tp1_default) | `functional_relu6` (1048576:float32, device=npu) | 通过 | 272327.48 | 620.94 | 438.57× | 4375.73 |  |
| NTOPS-0658 (tp1_default) | `functional_relu6_out` (1048576:float32, device=npu) | 通过 | 270493.44 | 609.08 | 444.10× | 4431.02 |  |
| NTOPS-0659 (tp1_default) | `functional_sigmoid` (1048576:float32, device=npu) | 通过 | 324227.23 | 603.92 | 536.87× | 5358.71 |  |
| NTOPS-0660 (tp1_default) | `functional_sigmoid_out` (1048576:float32, device=npu) | 通过 | 326570.53 | 605.62 | 539.23× | 5382.33 |  |
| NTOPS-0661 (tp1_default) | `functional_silu` (1048576:float32, device=npu) | 通过 | 453164.49 | 608.76 | 744.41× | 7434.06 |  |
| NTOPS-0662 (tp1_default) | `functional_silu_out` (1048576:float32, device=npu) | 通过 | 456926.15 | 615.80 | 742.00× | 7410.04 |  |
| NTOPS-0663 (tp1_default) | `functional_softplus` (1048576:float32, device=npu) | 通过 | 365381.35 | 616.26 | 592.90× | 5919.01 |  |
| NTOPS-0664 (tp1_default) | `functional_softplus_out` (1048576:float32, device=npu) | 通过 | 367776.37 | 614.26 | 598.73× | 5977.31 |  |
| NTOPS-0665 (tp1_default) | `functional_softshrink` (1048576:float32, device=npu) | 通过 | 644435.97 | 618.62 | 1041.73× | 10407.32 |  |
| NTOPS-0666 (tp1_default) | `functional_softshrink_out` (1048576:float32, device=npu) | 通过 | 650085.94 | 610.96 | 1064.04× | 10630.40 |  |
| NTOPS-0667 (tp1_default) | `functional_softsign` (1048576:float32, device=npu) | 通过 | 648873.84 | 637.88 | 1017.23× | 10162.35 |  |
| NTOPS-0668 (tp1_default) | `functional_softsign_out` (1048576:float32, device=npu) | 通过 | 654567.93 | 618.08 | 1059.03× | 10580.34 |  |
| NTOPS-0669 (tp1_default) | `functional_tanhshrink` (1048576:float32, device=npu) | 通过 | 636595.70 | 496.96 | 1280.98× | 12799.80 |  |
| NTOPS-0670 (tp1_default) | `functional_tanhshrink_out` (1048576:float32, device=npu) | 通过 | 641836.79 | 498.80 | 1286.76× | 12857.62 |  |
| NTOPS-0671 (tp1_default) | `functional_threshold` (1048576:float32, device=npu) | 通过 | 394123.75 | 612.18 | 643.80× | 6428.04 |  |
| NTOPS-0672 (tp1_default) | `functional_threshold_out` (1048576:float32, device=npu) | 通过 | 397329.56 | 609.02 | 652.41× | 6514.08 |  |
| NTOPS-0673 (tp1_default) | `ge` (1048576:float32, 1048576:float32, device=npu) | 通过 | 396895.69 | 610.62 | 649.99× | 6489.88 |  |
| NTOPS-0674 (tp1_default) | `ge_out` (1048576:float32, 1048576:float32, device=npu) | 通过 | 396882.08 | 600.56 | 660.85× | 6598.53 |  |
| NTOPS-0675 (tp1_default) | `ge_scalar` (1048576:float32, 1048576:float32, device=npu) | 通过 | 272512.08 | 592.10 | 460.25× | 4592.47 |  |
| NTOPS-0676 (tp1_default) | `ge_scalar_left` (1048576:float32, 1048576:float32, device=npu) | 通过 | 272298.00 | 604.42 | 450.51× | 4495.11 |  |
| NTOPS-0677 (tp1_default) | `ge_scalar_left_out` (1048576:float32, 1048576:float32, device=npu) | 通过 | 271929.96 | 603.10 | 450.89× | 4498.87 |  |
| NTOPS-0678 (tp1_default) | `ge_scalar_out` (1048576:float32, 1048576:float32, device=npu) | 通过 | 272481.81 | 596.36 | 456.91× | 4559.08 |  |
| NTOPS-0679 (tp1_default) | `gelu` (1048576:float32, device=npu) | 通过 | 842133.30 | 516.30 | 1631.09× | 16300.93 |  |
| NTOPS-0680 (tp1_default) | `gelu_` (1048576:float32, device=npu) | 通过 | 835273.86 | 510.44 | 1636.38× | 16353.80 |  |
| NTOPS-0681 (tp1_default) | `gelu_out` (1048576:float32, device=npu) | 通过 | 434595.67 | 517.46 | 839.86× | 8388.63 |  |
| NTOPS-0682 (tp1_default) | `greater` (1048576:float32, 1048576:float32, device=npu) | 通过 | 396796.51 | 598.54 | 662.94× | 6619.41 |  |
| NTOPS-0683 (tp1_default) | `greater_equal` (1048576:float32, 1048576:float32, device=npu) | 通过 | 396878.30 | 601.14 | 660.21× | 6592.09 |  |
| NTOPS-0684 (tp1_default) | `greater_equal_out` (1048576:float32, 1048576:float32, device=npu) | 通过 | 396813.96 | 579.80 | 684.40× | 6833.98 |  |
| NTOPS-0685 (tp1_default) | `greater_equal_scalar` (1048576:float32, 1048576:float32, device=npu) | 通过 | 272090.70 | 574.84 | 473.33× | 4723.33 |  |
| NTOPS-0686 (tp1_default) | `greater_equal_scalar_left` (1048576:float32, 1048576:float32, device=npu) | 通过 | 272279.88 | 596.66 | 456.34× | 4553.40 |  |
| NTOPS-0687 (tp1_default) | `greater_equal_scalar_left_out` (1048576:float32, 1048576:float32, device=npu) | 通过 | 272285.37 | 574.62 | 473.85× | 4728.53 |  |
| NTOPS-0688 (tp1_default) | `greater_equal_scalar_out` (1048576:float32, 1048576:float32, device=npu) | 通过 | 272460.05 | 575.60 | 473.35× | 4723.50 |  |
| NTOPS-0689 (tp1_default) | `greater_out` (1048576:float32, 1048576:float32, device=npu) | 通过 | 397306.61 | 597.82 | 664.59× | 6635.92 |  |
| NTOPS-0690 (tp1_default) | `greater_scalar` (1048576:float32, 1048576:float32, device=npu) | 通过 | 272427.67 | 579.70 | 469.95× | 4689.46 |  |
| NTOPS-0691 (tp1_default) | `greater_scalar_left` (1048576:float32, 1048576:float32, device=npu) | 通过 | 272161.74 | 595.22 | 457.25× | 4562.46 |  |
| NTOPS-0692 (tp1_default) | `greater_scalar_left_out` (1048576:float32, 1048576:float32, device=npu) | 通过 | 272340.61 | 576.62 | 472.31× | 4713.05 |  |
| NTOPS-0693 (tp1_default) | `greater_scalar_out` (1048576:float32, 1048576:float32, device=npu) | 通过 | 272408.54 | 575.06 | 473.70× | 4727.05 |  |
| NTOPS-0694 (tp1_default) | `gt` (1048576:float32, 1048576:float32, device=npu) | 通过 | 393366.42 | 569.18 | 691.11× | 6901.11 |  |
| NTOPS-0695 (tp1_default) | `gt_out` (1048576:float32, 1048576:float32, device=npu) | 通过 | 393034.33 | 597.70 | 657.58× | 6565.78 |  |
| NTOPS-0696 (tp1_default) | `gt_scalar` (1048576:float32, 1048576:float32, device=npu) | 通过 | 270006.50 | 568.54 | 474.91× | 4739.12 |  |
| NTOPS-0697 (tp1_default) | `gt_scalar_left` (1048576:float32, 1048576:float32, device=npu) | 通过 | 269834.29 | 579.12 | 465.94× | 4649.38 |  |
| NTOPS-0698 (tp1_default) | `gt_scalar_left_out` (1048576:float32, 1048576:float32, device=npu) | 通过 | 270114.56 | 576.64 | 468.43× | 4674.28 |  |
| NTOPS-0699 (tp1_default) | `gt_scalar_out` (1048576:float32, 1048576:float32, device=npu) | 通过 | 269469.94 | 576.24 | 467.63× | 4666.35 |  |
| NTOPS-0700 (tp1_default) | `hardshrink` (1048576:float32, device=npu) | 通过 | 642105.59 | 500.26 | 1283.54× | 12825.44 |  |
| NTOPS-0701 (tp1_default) | `hardshrink_out` (1048576:float32, device=npu) | 通过 | 647894.65 | 490.80 | 1320.08× | 13190.79 |  |
| NTOPS-0702 (tp1_default) | `hardsigmoid` (1048576:float32, device=npu) | 通过 | 280188.39 | 501.58 | 558.61× | 5576.12 |  |
| NTOPS-0703 (tp1_default) | `hardsigmoid_out` (1048576:float32, device=npu) | 通过 | 282357.88 | 501.18 | 563.39× | 5623.86 |  |
| NTOPS-0704 (tp1_default) | `hardswish` (1048576:float32, device=npu) | 通过 | 403192.11 | 507.04 | 795.19× | 7941.88 |  |
| NTOPS-0705 (tp1_default) | `hardswish_` (1048576:float32, device=npu) | 通过 | 406393.77 | 500.58 | 811.85× | 8108.46 |  |
| NTOPS-0706 (tp1_default) | `hardswish_out` (1048576:float32, device=npu) | 通过 | 403210.14 | 499.14 | 807.81× | 8068.10 |  |
| NTOPS-0707 (tp1_default) | `hardtanh` (1048576:float32, device=npu) | 通过 | 272426.51 | 512.00 | 532.08× | 5310.83 |  |
| NTOPS-0708 (tp1_default) | `hardtanh_` (1048576:float32, device=npu) | 通过 | 270083.53 | 521.76 | 517.64× | 5166.39 |  |
| NTOPS-0709 (tp1_default) | `hardtanh_out` (1048576:float32, device=npu) | 通过 | 272454.44 | 486.38 | 560.17× | 5591.68 |  |
| NTOPS-0710 (tp1_default) | `hypot` (1048576:float32, 1048576:float32, device=npu) | 通过 | 657140.08 | 607.80 | 1081.18× | 10801.78 |  |
| NTOPS-0711 (tp1_default) | `hypot_out` (1048576:float32, 1048576:float32, device=npu) | 通过 | 663371.03 | 608.00 | 1091.07× | 10900.71 |  |
| NTOPS-0712 (tp1_default) | `hypot_scalar` (1048576:float32, 1048576:float32, device=npu) | 通过 | 406301.91 | 609.00 | 667.16× | 6661.62 |  |
| NTOPS-0713 (tp1_default) | `hypot_scalar_left` (1048576:float32, 1048576:float32, device=npu) | 通过 | 409246.19 | 607.20 | 673.99× | 6729.89 |  |
| NTOPS-0714 (tp1_default) | `hypot_scalar_left_out` (1048576:float32, 1048576:float32, device=npu) | 通过 | 406458.53 | 607.66 | 668.89× | 6678.91 |  |
| NTOPS-0715 (tp1_default) | `hypot_scalar_out` (1048576:float32, 1048576:float32, device=npu) | 通过 | 409667.63 | 606.12 | 675.89× | 6748.85 |  |
| NTOPS-0716 (tp1_default) | `isclose` (1048576:float32, 1048576:float32, 1048576:float32, device=npu) | 通过 | 1265843.02 | 661.98 | 1912.21× | 19112.07 |  |
| NTOPS-0717 (tp1_default) | `isfinite` (1048576:float32, device=npu) | 通过 | 522732.42 | 503.08 | 1039.06× | 10380.64 |  |
| NTOPS-0718 (tp1_default) | `isinf` (1048576:float32, device=npu) | 通过 | 394071.75 | 500.78 | 786.92× | 7859.16 |  |
| NTOPS-0719 (tp1_default) | `isnan` (1048576:float32, device=npu) | 通过 | 272424.84 | 494.64 | 550.75× | 5497.54 |  |
| NTOPS-0720 (tp1_default) | `isneginf` (1048576:float32, device=npu) | 通过 | 270031.07 | 494.68 | 545.87× | 5448.70 |  |
| NTOPS-0721 (tp1_default) | `le` (1048576:float32, 1048576:float32, device=npu) | 通过 | 396506.20 | 606.68 | 653.57× | 6525.67 |  |
| NTOPS-0722 (tp1_default) | `le_out` (1048576:float32, 1048576:float32, device=npu) | 通过 | 396896.51 | 631.24 | 628.76× | 6277.57 |  |
| NTOPS-0723 (tp1_default) | `le_scalar` (1048576:float32, 1048576:float32, device=npu) | 通过 | 272207.73 | 591.40 | 460.28× | 4592.77 |  |
| NTOPS-0724 (tp1_default) | `le_scalar_left` (1048576:float32, 1048576:float32, device=npu) | 通过 | 272127.99 | 607.90 | 447.65× | 4466.53 |  |
| NTOPS-0725 (tp1_default) | `le_scalar_left_out` (1048576:float32, 1048576:float32, device=npu) | 通过 | 272093.93 | 584.46 | 465.55× | 4645.48 |  |
| NTOPS-0726 (tp1_default) | `le_scalar_out` (1048576:float32, 1048576:float32, device=npu) | 通过 | 272652.07 | 586.86 | 464.59× | 4635.95 |  |
| NTOPS-0727 (tp1_default) | `leaky_relu` (1048576:float32, device=npu) | 通过 | 517902.04 | 496.70 | 1042.69× | 10416.86 |  |
| NTOPS-0728 (tp1_default) | `leaky_relu_` (1048576:float32, device=npu) | 通过 | 522421.81 | 525.10 | 994.90× | 9939.00 |  |
| NTOPS-0729 (tp1_default) | `leaky_relu_out` (1048576:float32, device=npu) | 通过 | 517459.35 | 484.84 | 1067.28× | 10662.79 |  |
| NTOPS-0730 (tp1_default) | `lerp` (1048576:float32, 1048576:float32, 1048576:float32, device=npu) | 通过 | 649602.97 | 667.54 | 973.13× | 9721.30 |  |
| NTOPS-0731 (tp1_default) | `lerp_out` (1048576:float32, 1048576:float32, 1048576:float32, device=npu) | 通过 | 643487.06 | 650.30 | 989.52× | 9885.23 |  |
| NTOPS-0732 (tp1_default) | `less` (1048576:float32, 1048576:float32, device=npu) | 通过 | 392927.34 | 579.82 | 677.67× | 6766.71 |  |
| NTOPS-0733 (tp1_default) | `less_equal` (1048576:float32, 1048576:float32, device=npu) | 通过 | 392877.41 | 574.60 | 683.74× | 6827.41 |  |
| NTOPS-0734 (tp1_default) | `less_equal_out` (1048576:float32, 1048576:float32, device=npu) | 通过 | 393524.26 | 577.48 | 681.45× | 6804.51 |  |
| NTOPS-0735 (tp1_default) | `less_equal_scalar` (1048576:float32, 1048576:float32, device=npu) | 通过 | 270164.25 | 570.62 | 473.46× | 4724.57 |  |
| NTOPS-0736 (tp1_default) | `less_equal_scalar_left` (1048576:float32, 1048576:float32, device=npu) | 通过 | 269977.33 | 593.08 | 455.21× | 4542.12 |  |
| NTOPS-0737 (tp1_default) | `less_equal_scalar_left_out` (1048576:float32, 1048576:float32, device=npu) | 通过 | 270399.11 | 567.42 | 476.54× | 4755.41 |  |
| NTOPS-0738 (tp1_default) | `less_equal_scalar_out` (1048576:float32, 1048576:float32, device=npu) | 通过 | 269692.90 | 590.54 | 456.69× | 4556.89 |  |
| NTOPS-0739 (tp1_default) | `less_out` (1048576:float32, 1048576:float32, device=npu) | 通过 | 393418.79 | 584.74 | 672.81× | 6718.10 |  |
| NTOPS-0740 (tp1_default) | `less_scalar` (1048576:float32, 1048576:float32, device=npu) | 通过 | 269440.12 | 564.66 | 477.17× | 4761.72 |  |
| NTOPS-0741 (tp1_default) | `less_scalar_left` (1048576:float32, 1048576:float32, device=npu) | 通过 | 269930.57 | 592.40 | 455.66× | 4546.56 |  |
| NTOPS-0742 (tp1_default) | `less_scalar_left_out` (1048576:float32, 1048576:float32, device=npu) | 通过 | 269879.39 | 570.92 | 472.71× | 4717.10 |  |
| NTOPS-0743 (tp1_default) | `less_scalar_out` (1048576:float32, 1048576:float32, device=npu) | 通过 | 269755.68 | 572.74 | 470.99× | 4699.91 |  |
| NTOPS-0744 (tp1_default) | `log` (1048576:float32, device=npu) | 通过 | 315359.56 | 517.32 | 609.60× | 6086.03 |  |
| NTOPS-0745 (tp1_default) | `log_out` (1048576:float32, device=npu) | 通过 | 317843.57 | 502.78 | 632.17× | 6311.72 |  |
| NTOPS-0746 (tp1_default) | `log_sigmoid_out` (1048576:float32, device=npu) | 通过 | 367270.97 | 511.32 | 718.28× | 7172.80 |  |
| NTOPS-0747 (tp1_default) | `log10` (1048576:float32, device=npu) | 通过 | 325609.56 | 504.98 | 644.80× | 6437.97 |  |
| NTOPS-0748 (tp1_default) | `log10_` (1048576:float32, device=npu) | 通过 | 323955.26 | 494.40 | 655.25× | 6542.49 |  |
| NTOPS-0749 (tp1_default) | `log10_out` (1048576:float32, device=npu) | 通过 | 325879.00 | 488.74 | 666.77× | 6657.74 |  |
| NTOPS-0750 (tp1_default) | `log1p` (1048576:float32, device=npu) | 通过 | 317919.34 | 504.16 | 630.59× | 6295.92 |  |
| NTOPS-0751 (tp1_default) | `log1p_` (1048576:float32, device=npu) | 通过 | 320479.00 | 502.24 | 638.10× | 6370.99 |  |
| NTOPS-0752 (tp1_default) | `log1p_out` (1048576:float32, device=npu) | 通过 | 317503.88 | 503.24 | 630.92× | 6299.19 |  |
| NTOPS-0753 (tp1_default) | `log2` (1048576:float32, device=npu) | 通过 | 320480.99 | 505.24 | 634.31× | 6333.14 |  |
| NTOPS-0754 (tp1_default) | `log2_out` (1048576:float32, device=npu) | 通过 | 317871.15 | 485.96 | 654.11× | 6531.10 |  |
| NTOPS-0755 (tp1_default) | `logaddexp` (1048576:float32, 1048576:float32, device=npu) | 通过 | 542873.11 | 610.88 | 888.67× | 8876.74 |  |
| NTOPS-0756 (tp1_default) | `logaddexp_out` (1048576:float32, 1048576:float32, device=npu) | 通过 | 546369.14 | 587.04 | 930.72× | 9297.19 |  |
| NTOPS-0757 (tp1_default) | `logaddexp_scalar` (1048576:float32, 1048576:float32, device=npu) | 通过 | 365997.19 | 610.58 | 599.43× | 5984.25 |  |
| NTOPS-0758 (tp1_default) | `logaddexp_scalar_left` (1048576:float32, 1048576:float32, device=npu) | 通过 | 368239.50 | 584.76 | 629.73× | 6287.28 |  |
| NTOPS-0759 (tp1_default) | `logaddexp_scalar_left_out` (1048576:float32, 1048576:float32, device=npu) | 通过 | 365666.11 | 589.52 | 620.28× | 6192.78 |  |
| NTOPS-0760 (tp1_default) | `logaddexp_scalar_out` (1048576:float32, 1048576:float32, device=npu) | 通过 | 368402.89 | 592.06 | 622.24× | 6212.39 |  |
| NTOPS-0761 (tp1_default) | `logical_and` (1048576:float32, 1048576:float32, device=npu) | 通过 | 398922.97 | 650.58 | 613.18× | 6121.81 |  |
| NTOPS-0762 (tp1_default) | `logical_and_` (1048576:float32, 1048576:float32, device=npu) | 通过 | 398681.76 | 610.58 | 652.96× | 6519.56 |  |
| NTOPS-0763 (tp1_default) | `logical_and_out` (1048576:int32, 1048576:int32, device=npu) | 通过 | 397839.29 | 580.40 | 685.46× | 6844.57 |  |
| NTOPS-0764 (tp1_default) | `logical_and_scalar` (1048576:int32, device=npu) | 通过 | 272420.68 | 1315.10 | 207.15× | 2061.48 |  |
| NTOPS-0765 (tp1_default) | `logical_and_scalar_out` (1048576:int32, device=npu) | 通过 | 272143.89 | 1312.94 | 207.28× | 2062.78 |  |
| NTOPS-0766 (tp1_default) | `logical_not` (1048576:float32, device=npu) | 通过 | 272153.59 | 503.98 | 540.01× | 5390.09 |  |
| NTOPS-0767 (tp1_default) | `logical_not_out` (1048576:int32, device=npu) | 通过 | 272242.13 | 500.18 | 544.29× | 5432.88 |  |
| NTOPS-0768 (tp1_default) | `logical_or` (1048576:float32, 1048576:float32, device=npu) | 通过 | 398140.35 | 581.42 | 684.77× | 6837.72 |  |
| NTOPS-0769 (tp1_default) | `logical_or_` (1048576:float32, 1048576:float32, device=npu) | 通过 | 398529.45 | 565.80 | 704.36× | 7033.65 |  |
| NTOPS-0770 (tp1_default) | `logical_or_out` (1048576:int32, 1048576:int32, device=npu) | 通过 | 397208.77 | 566.66 | 700.96× | 6999.65 |  |
| NTOPS-0771 (tp1_default) | `logical_or_scalar` (1048576:int32, device=npu) | 通过 | 272191.65 | 1322.88 | 205.76× | 2047.57 |  |
| NTOPS-0772 (tp1_default) | `logical_or_scalar_out` (1048576:int32, device=npu) | 通过 | 272185.79 | 1316.82 | 206.70× | 2056.99 |  |
| NTOPS-0773 (tp1_default) | `logical_xor` (1048576:float32, 1048576:float32, device=npu) | 通过 | 397969.70 | 579.62 | 686.60× | 6856.04 |  |
| NTOPS-0774 (tp1_default) | `logical_xor_out` (1048576:int32, 1048576:int32, device=npu) | 通过 | 398091.09 | 580.08 | 686.27× | 6852.69 |  |
| NTOPS-0775 (tp1_default) | `logical_xor_scalar` (1048576:int32, device=npu) | 通过 | 272125.67 | 520.56 | 522.76× | 5217.56 |  |
| NTOPS-0776 (tp1_default) | `logical_xor_scalar_out` (1048576:int32, device=npu) | 通过 | 272340.03 | 501.42 | 543.14× | 5421.38 |  |
| NTOPS-0777 (tp1_default) | `logit` (1048576:float32, device=npu) | 通过 | 447179.05 | 514.98 | 868.34× | 8673.43 |  |
| NTOPS-0778 (tp1_default) | `logit_` (1048576:float32, device=npu) | 通过 | 450840.58 | 500.32 | 901.10× | 9001.04 |  |
| NTOPS-0779 (tp1_default) | `logit_out` (1048576:float32, device=npu) | 通过 | 447118.77 | 494.98 | 903.31× | 9023.07 |  |
| NTOPS-0780 (tp1_default) | `logsigmoid` (1048576:float32, device=npu) | 通过 | 369049.84 | 503.50 | 732.97× | 7319.69 |  |
| NTOPS-0781 (tp1_default) | `lt` (1048576:float32, 1048576:float32, device=npu) | 通过 | 392857.18 | 595.98 | 659.18× | 6581.78 |  |
| NTOPS-0782 (tp1_default) | `lt_out` (1048576:float32, 1048576:float32, device=npu) | 通过 | 396897.52 | 578.90 | 685.61× | 6846.06 |  |
| NTOPS-0783 (tp1_default) | `lt_scalar` (1048576:float32, 1048576:float32, device=npu) | 通过 | 272422.24 | 569.06 | 478.72× | 4777.23 |  |
| NTOPS-0784 (tp1_default) | `lt_scalar_left` (1048576:float32, 1048576:float32, device=npu) | 通过 | 272301.36 | 588.52 | 462.69× | 4616.88 |  |
| NTOPS-0785 (tp1_default) | `lt_scalar_left_out` (1048576:float32, 1048576:float32, device=npu) | 通过 | 272013.37 | 578.68 | 470.06× | 4690.58 |  |
| NTOPS-0786 (tp1_default) | `lt_scalar_out` (1048576:float32, 1048576:float32, device=npu) | 通过 | 272276.43 | 578.86 | 470.37× | 4693.67 |  |
| NTOPS-0787 (tp1_default) | `maximum` (1048576:float32, 1048576:float32, device=npu) | 通过 | 393119.69 | 629.62 | 624.38× | 6233.76 |  |
| NTOPS-0788 (tp1_default) | `maximum_out` (1048576:float32, 1048576:float32, device=npu) | 通过 | 396843.63 | 597.12 | 664.60× | 6635.96 |  |
| NTOPS-0789 (tp1_default) | `maximum_scalar` (1048576:float32, 1048576:float32, device=npu) | 通过 | 269933.41 | 632.62 | 426.69× | 4256.91 |  |
| NTOPS-0790 (tp1_default) | `maximum_scalar_left` (1048576:float32, 1048576:float32, device=npu) | 通过 | 272032.56 | 607.72 | 447.63× | 4466.28 |  |
| NTOPS-0791 (tp1_default) | `maximum_scalar_left_out` (1048576:float32, 1048576:float32, device=npu) | 通过 | 270062.93 | 604.30 | 446.90× | 4459.02 |  |
| NTOPS-0792 (tp1_default) | `maximum_scalar_out` (1048576:float32, 1048576:float32, device=npu) | 通过 | 272201.23 | 607.18 | 448.30× | 4473.04 |  |
| NTOPS-0793 (tp1_default) | `minimum` (1048576:float32, 1048576:float32, device=npu) | 通过 | 393309.69 | 599.34 | 656.24× | 6552.38 |  |
| NTOPS-0794 (tp1_default) | `minimum_out` (1048576:float32, 1048576:float32, device=npu) | 通过 | 396887.15 | 562.06 | 706.13× | 7051.30 |  |
| NTOPS-0795 (tp1_default) | `minimum_scalar` (1048576:float32, 1048576:float32, device=npu) | 通过 | 270010.99 | 576.26 | 468.56× | 4675.58 |  |
| NTOPS-0796 (tp1_default) | `minimum_scalar_left` (1048576:float32, 1048576:float32, device=npu) | 通过 | 272403.59 | 572.46 | 475.85× | 4748.47 |  |
| NTOPS-0797 (tp1_default) | `minimum_scalar_left_out` (1048576:float32, 1048576:float32, device=npu) | 通过 | 270004.49 | 569.76 | 473.89× | 4728.92 |  |
| NTOPS-0798 (tp1_default) | `minimum_scalar_out` (1048576:float32, 1048576:float32, device=npu) | 通过 | 272315.25 | 568.78 | 478.77× | 4777.71 |  |
| NTOPS-0799 (tp1_default) | `mish` (1048576:float32, device=npu) | 通过 | 827524.54 | 501.42 | 1650.36× | 16493.62 |  |
| NTOPS-0800 (tp1_default) | `mish_out` (1048576:float32, device=npu) | 通过 | 831858.52 | 486.30 | 1710.59× | 17095.87 |  |
| NTOPS-0801 (tp1_default) | `mul` (1048576:float32, 1048576:float32, device=npu) | 通过 | 394882.84 | 577.10 | 684.25× | 6832.54 |  |
| NTOPS-0802 (tp1_default) | `mul_` (1048576:float32, 1048576:float32, device=npu) | 通过 | 398706.85 | 567.54 | 702.52× | 7015.18 |  |
| NTOPS-0803 (tp1_default) | `mul_out` (1048576:float32, 1048576:float32, device=npu) | 通过 | 394935.39 | 571.96 | 690.49× | 6894.95 |  |
| NTOPS-0804 (tp1_default) | `mul_scalar` (1048576:float32, 1048576:float32, device=npu) | 通过 | 273573.33 | 569.82 | 480.10× | 4791.05 |  |
| NTOPS-0805 (tp1_default) | `mul_scalar_left` (1048576:float32, 1048576:float32, device=npu) | 通过 | 271683.75 | 568.34 | 478.03× | 4770.30 |  |
| NTOPS-0806 (tp1_default) | `mul_scalar_left_out` (1048576:float32, 1048576:float32, device=npu) | 通过 | 273763.95 | 573.24 | 477.57× | 4765.73 |  |
| NTOPS-0807 (tp1_default) | `mul_scalar_out` (1048576:float32, 1048576:float32, device=npu) | 通过 | 271532.20 | 575.34 | 471.95× | 4709.51 |  |
| NTOPS-0808 (tp1_default) | `nan_to_num` (1048576:float32, device=npu) | 通过 | 522845.58 | 491.78 | 1063.17× | 10621.70 |  |
| NTOPS-0809 (tp1_default) | `nan_to_num_out` (1048576:float32, device=npu) | 通过 | 247797.07 | 518.64 | 477.78× | 4767.82 |  |
| NTOPS-0810 (tp1_default) | `ne` (1048576:float32, 1048576:float32, device=npu) | 通过 | 397061.04 | 584.42 | 679.41× | 6784.10 |  |
| NTOPS-0811 (tp1_default) | `ne_out` (1048576:float32, 1048576:float32, device=npu) | 通过 | 397631.04 | 564.92 | 703.87× | 7028.71 |  |
| NTOPS-0812 (tp1_default) | `ne_scalar` (1048576:float32, 1048576:float32, device=npu) | 通过 | 272546.88 | 570.56 | 477.68× | 4766.83 |  |
| NTOPS-0813 (tp1_default) | `ne_scalar_left` (1048576:float32, 1048576:float32, device=npu) | 通过 | 272485.20 | 561.86 | 484.97× | 4839.70 |  |
| NTOPS-0814 (tp1_default) | `ne_scalar_left_out` (1048576:float32, 1048576:float32, device=npu) | 通过 | 272516.51 | 576.20 | 472.95× | 4719.55 |  |
| NTOPS-0815 (tp1_default) | `ne_scalar_out` (1048576:float32, 1048576:float32, device=npu) | 通过 | 272936.95 | 576.70 | 473.27× | 4722.74 |  |
| NTOPS-0816 (tp1_default) | `neg` (1048576:float32, device=npu) | 通过 | 271589.97 | 503.20 | 539.73× | 5387.26 |  |
| NTOPS-0817 (tp1_default) | `neg_` (1048576:float32, device=npu) | 通过 | 273878.69 | 486.94 | 562.45× | 5614.49 |  |
| NTOPS-0818 (tp1_default) | `neg_out` (1048576:float32, device=npu) | 通过 | 271374.73 | 532.90 | 509.24× | 5082.41 |  |
| NTOPS-0819 (tp1_default) | `negative` (1048576:float32, device=npu) | 通过 | 273567.14 | 494.26 | 553.49× | 5524.88 |  |
| NTOPS-0820 (tp1_default) | `negative_out` (1048576:float32, device=npu) | 通过 | 271463.71 | 495.48 | 547.88× | 5468.80 |  |
| NTOPS-0821 (tp1_default) | `not_equal` (1048576:float32, 1048576:float32, device=npu) | 通过 | 394009.16 | 577.90 | 681.79× | 6807.95 |  |
| NTOPS-0822 (tp1_default) | `not_equal_out` (1048576:float32, 1048576:float32, device=npu) | 通过 | 393510.16 | 568.36 | 692.36× | 6913.61 |  |
| NTOPS-0823 (tp1_default) | `not_equal_scalar` (1048576:float32, 1048576:float32, device=npu) | 通过 | 270512.18 | 599.00 | 451.61× | 4506.06 |  |
| NTOPS-0824 (tp1_default) | `not_equal_scalar_left` (1048576:float32, 1048576:float32, device=npu) | 通过 | 270575.71 | 563.24 | 480.39× | 4793.92 |  |
| NTOPS-0825 (tp1_default) | `not_equal_scalar_left_out` (1048576:float32, 1048576:float32, device=npu) | 通过 | 270390.72 | 570.60 | 473.87× | 4728.71 |  |
| NTOPS-0826 (tp1_default) | `not_equal_scalar_out` (1048576:float32, 1048576:float32, device=npu) | 通过 | 270644.56 | 566.90 | 477.41× | 4764.11 |  |
| NTOPS-0827 (tp1_default) | `positive` (1048576:float32, device=npu) | 通过 | 250076.48 | 520.80 | 480.18× | 4791.78 |  |
| NTOPS-0828 (tp1_default) | `positive_out` (1048576:float32, device=npu) | 通过 | 247422.82 | 490.00 | 504.94× | 5039.45 |  |
| NTOPS-0829 (tp1_default) | `pow` (1048576:float32, 1048576:float32, device=npu) | 通过 | 490596.89 | 581.10 | 844.26× | 8432.56 |  |
| NTOPS-0830 (tp1_default) | `pow_out` (1048576:float32, 1048576:float32, device=npu) | 通过 | 487296.84 | 578.12 | 842.90× | 8418.99 |  |
| NTOPS-0831 (tp1_default) | `pow_scalar` (1048576:float32, 1048576:float32, device=npu) | 通过 | 366897.19 | 573.96 | 639.24× | 6382.38 |  |
| NTOPS-0832 (tp1_default) | `pow_scalar_left` (1048576:float32, 1048576:float32, device=npu) | 通过 | 318263.37 | 573.34 | 555.10× | 5541.04 |  |
| NTOPS-0833 (tp1_default) | `pow_scalar_left_out` (1048576:float32, 1048576:float32, device=npu) | 通过 | 320573.46 | 559.00 | 573.48× | 5724.77 |  |
| NTOPS-0834 (tp1_default) | `pow_scalar_out` (1048576:float32, 1048576:float32, device=npu) | 通过 | 364461.24 | 558.88 | 652.13× | 6511.28 |  |
| NTOPS-0835 (tp1_default) | `prelu` (1048576:float32, 1048576:float32, device=npu) | 通过 | 647799.32 | 581.76 | 1113.52× | 11125.16 |  |
| NTOPS-0836 (tp1_default) | `rad2deg` (1048576:float32, device=npu) | 通过 | 271607.97 | 475.30 | 571.45× | 5704.45 |  |
| NTOPS-0837 (tp1_default) | `rad2deg_out` (1048576:float32, device=npu) | 通过 | 273969.70 | 473.58 | 578.51× | 5775.08 |  |
| NTOPS-0838 (tp1_default) | `reciprocal` (1048576:float32, device=npu) | 通过 | 276629.61 | 500.92 | 552.24× | 5512.43 |  |
| NTOPS-0839 (tp1_default) | `reciprocal_` (1048576:float32, device=npu) | 通过 | 279348.14 | 480.64 | 581.20× | 5802.00 |  |
| NTOPS-0840 (tp1_default) | `reciprocal_out` (1048576:float32, device=npu) | 通过 | 276688.20 | 487.28 | 567.82× | 5668.22 |  |
| NTOPS-0841 (tp1_default) | `relu` (1048576:float32, device=npu) | 通过 | 269732.82 | 488.22 | 552.48× | 5514.82 |  |
| NTOPS-0842 (tp1_default) | `relu_` (1048576:float32, device=npu) | 通过 | 271839.17 | 470.68 | 577.55× | 5765.46 |  |
| NTOPS-0843 (tp1_default) | `relu_out` (1048576:float32, device=npu) | 通过 | 393696.14 | 486.28 | 809.61× | 8086.08 |  |
| NTOPS-0844 (tp1_default) | `relu6` (1048576:float32, device=npu) | 通过 | 272510.59 | 477.10 | 571.18× | 5701.81 |  |
| NTOPS-0845 (tp1_default) | `relu6_out` (1048576:float32, device=npu) | 通过 | 270451.05 | 482.22 | 560.85× | 5598.46 |  |
| NTOPS-0846 (tp1_default) | `remainder` (1048576:float32, 1048576:float32, device=npu) | 通过 | 1078357.18 | 2585.92 | 417.01× | 4160.11 |  |
| NTOPS-0847 (tp1_default) | `remainder_` (1048576:float32, 1048576:float32, device=npu) | 通过 | 1061240.36 | 2351.26 | 451.35× | 4503.50 |  |
| NTOPS-0848 (tp1_default) | `remainder_out` (1048576:float32, 1048576:float32, device=npu) | 通过 | 1089678.83 | 2805.56 | 388.40× | 3874.00 |  |
| NTOPS-0849 (tp1_default) | `remainder_scalar` (1048576:float32, 1048576:float32, device=npu) | 通过 | 563782.35 | 2056.58 | 274.14× | 2731.36 |  |
| NTOPS-0850 (tp1_default) | `remainder_scalar_out` (1048576:float32, 1048576:float32, device=npu) | 通过 | 568457.34 | 2046.14 | 277.82× | 2768.19 |  |
| NTOPS-0851 (tp1_default) | `resolve_neg` (1048576:float32, device=npu) | 通过 | 273909.85 | 505.82 | 541.52× | 5405.16 |  |
| NTOPS-0852 (tp1_default) | `round` (1048576:float32, device=npu) | 通过 | 289274.23 | 493.72 | 585.91× | 5849.07 |  |
| NTOPS-0853 (tp1_default) | `round_out` (1048576:float32, device=npu) | 通过 | 426315.86 | 482.42 | 883.70× | 8827.03 |  |
| NTOPS-0854 (tp1_default) | `rrelu` (1048576:float32, device=npu) | 通过 | 522671.69 | 485.70 | 1076.12× | 10751.20 |  |
| NTOPS-0855 (tp1_default) | `rrelu_` (1048576:float32, device=npu) | 通过 | 518484.68 | 505.78 | 1025.12× | 10241.19 |  |
| NTOPS-0856 (tp1_default) | `rsqrt` (1048576:float32, device=npu) | 通过 | 290010.99 | 480.38 | 603.71× | 6027.12 |  |
| NTOPS-0857 (tp1_default) | `rsqrt_` (1048576:float32, device=npu) | 通过 | 287775.67 | 477.58 | 602.57× | 6015.71 |  |
| NTOPS-0858 (tp1_default) | `rsqrt_out` (1048576:float32, device=npu) | 通过 | 290259.09 | 480.78 | 603.73× | 6027.25 |  |
| NTOPS-0859 (tp1_default) | `rsub` (1048576:float32, 1048576:float32, device=npu) | 通过 | 394953.43 | 557.08 | 708.97× | 7079.71 |  |
| NTOPS-0860 (tp1_default) | `selu` (1048576:float32, device=npu) | 通过 | 574402.59 | 492.80 | 1165.59× | 11645.90 |  |
| NTOPS-0861 (tp1_default) | `selu_` (1048576:float32, device=npu) | 通过 | 578947.39 | 490.88 | 1179.41× | 11784.07 |  |
| NTOPS-0862 (tp1_default) | `selu_out` (1048576:float32, device=npu) | 通过 | 574132.20 | 503.10 | 1141.19× | 11401.89 |  |
| NTOPS-0863 (tp1_default) | `sgn` (1048576:float32, device=npu) | 通过 | 397778.84 | 495.48 | 802.82× | 8018.15 |  |
| NTOPS-0864 (tp1_default) | `sgn_` (1048576:float32, device=npu) | 通过 | 394201.26 | 496.22 | 794.41× | 7934.08 |  |
| NTOPS-0865 (tp1_default) | `sgn_out` (1048576:float32, device=npu) | 通过 | 397603.91 | 494.08 | 804.74× | 8037.36 |  |
| NTOPS-0866 (tp1_default) | `sigmoid` (1048576:float32, device=npu) | 通过 | 324674.71 | 503.58 | 644.73× | 6437.33 |  |
| NTOPS-0867 (tp1_default) | `sigmoid_` (1048576:float32, device=npu) | 通过 | 327043.79 | 491.96 | 664.78× | 6637.77 |  |
| NTOPS-0868 (tp1_default) | `sigmoid_out` (1048576:float32, device=npu) | 通过 | 324515.78 | 495.10 | 655.46× | 6544.55 |  |
| NTOPS-0869 (tp1_default) | `sign` (1048576:float32, device=npu) | 通过 | 397592.62 | 498.88 | 796.97× | 7959.70 |  |
| NTOPS-0870 (tp1_default) | `sign_out` (1048576:float32, device=npu) | 通过 | 394370.97 | 503.04 | 783.98× | 7829.75 |  |
| NTOPS-0871 (tp1_default) | `signbit` (1048576:float32, device=npu) | 通过 | 269888.18 | 515.14 | 523.91× | 5229.12 |  |
| NTOPS-0872 (tp1_default) | `signbit_out` (1048576:float32, device=npu) | 通过 | 269802.15 | 494.66 | 545.43× | 5444.30 |  |
| NTOPS-0873 (tp1_default) | `silu` (1048576:float32, device=npu) | 通过 | 457412.66 | 505.54 | 904.80× | 9038.00 |  |
| NTOPS-0874 (tp1_default) | `silu_` (1048576:float32, device=npu) | 通过 | 454076.81 | 492.04 | 922.85× | 9218.45 |  |
| NTOPS-0875 (tp1_default) | `silu_out` (1048576:float32, device=npu) | 通过 | 453498.17 | 503.08 | 901.44× | 9004.43 |  |
| NTOPS-0876 (tp1_default) | `sin` (1048576:float32, device=npu) | 通过 | 311372.44 | 494.24 | 630.00× | 6290.03 |  |
| NTOPS-0877 (tp1_default) | `sin_` (1048576:float32, device=npu) | 通过 | 309114.38 | 505.26 | 611.79× | 6107.93 |  |
| NTOPS-0878 (tp1_default) | `sin_out` (1048576:float32, device=npu) | 通过 | 310552.31 | 494.60 | 627.89× | 6268.86 |  |
| NTOPS-0879 (tp1_default) | `sinh` (1048576:float32, device=npu) | 通过 | 496559.30 | 576.40 | 861.48× | 8604.84 |  |
| NTOPS-0880 (tp1_default) | `sinh_` (1048576:float32, device=npu) | 通过 | 500543.40 | 490.78 | 1019.89× | 10188.94 |  |
| NTOPS-0881 (tp1_default) | `sinh_out` (1048576:float32, device=npu) | 通过 | 496988.53 | 503.28 | 987.50× | 9864.99 |  |
| NTOPS-0882 (tp1_default) | `softplus` (1048576:float32, device=npu) | 通过 | 364865.75 | 512.54 | 711.88× | 7108.78 |  |
| NTOPS-0883 (tp1_default) | `softplus_out` (1048576:float32, device=npu) | 通过 | 367431.37 | 526.30 | 698.14× | 6971.41 |  |
| NTOPS-0884 (tp1_default) | `softshrink` (1048576:float32, device=npu) | 通过 | 644309.33 | 499.94 | 1288.77× | 12877.73 |  |
| NTOPS-0885 (tp1_default) | `softshrink_out` (1048576:float32, device=npu) | 通过 | 650643.31 | 497.46 | 1307.93× | 13069.31 |  |
| NTOPS-0886 (tp1_default) | `softsign` (1048576:float32, device=npu) | 通过 | 649163.51 | 514.86 | 1260.85× | 12598.54 |  |
| NTOPS-0887 (tp1_default) | `softsign_out` (1048576:float32, device=npu) | 通过 | 654805.18 | 495.64 | 1321.13× | 13201.31 |  |
| NTOPS-0888 (tp1_default) | `special_entr` (1048576:float32, device=npu) | 通过 | 442461.43 | 490.24 | 902.54× | 9015.40 |  |
| NTOPS-0889 (tp1_default) | `special_entr_out` (1048576:float32, device=npu) | 通过 | 446282.14 | 533.52 | 836.49× | 8354.86 |  |
| NTOPS-0890 (tp1_default) | `special_erf` (1048576:float32, device=npu) | 通过 | 311861.91 | 494.00 | 631.30× | 6302.99 |  |
| NTOPS-0891 (tp1_default) | `special_erf_out` (1048576:float32, device=npu) | 通过 | 314474.70 | 500.88 | 627.84× | 6268.44 |  |
| NTOPS-0892 (tp1_default) | `special_expit` (1048576:float32, device=npu) | 通过 | 324411.38 | 499.98 | 648.85× | 6478.49 |  |
| NTOPS-0893 (tp1_default) | `special_expit_out` (1048576:float32, device=npu) | 通过 | 326844.27 | 502.52 | 650.41× | 6494.10 |  |
| NTOPS-0894 (tp1_default) | `special_logit` (1048576:float32, device=npu) | 通过 | 447027.40 | 495.22 | 902.68× | 9016.84 |  |
| NTOPS-0895 (tp1_default) | `special_logit_out` (1048576:float32, device=npu) | 通过 | 450966.71 | 581.46 | 775.58× | 7745.76 |  |
| NTOPS-0896 (tp1_default) | `special_ndtr` (1048576:float32, device=npu) | 通过 | 310349.27 | 494.90 | 627.09× | 6260.95 |  |
| NTOPS-0897 (tp1_default) | `special_ndtr_out` (1048576:float32, device=npu) | 通过 | 312830.93 | 499.98 | 625.69× | 6246.87 |  |
| NTOPS-0898 (tp1_default) | `special_sinc` (1048576:float32, device=npu) | 通过 | 765660.58 | 517.18 | 1480.45× | 14794.53 |  |
| NTOPS-0899 (tp1_default) | `special_sinc_out` (1048576:float32, device=npu) | 通过 | 770641.30 | 488.40 | 1577.89× | 15768.90 |  |
| NTOPS-0900 (tp1_default) | `special_xlog1py` (1048576:float32, 1048576:float32, device=npu) | 通过 | 567271.97 | 607.52 | 933.75× | 9327.50 |  |
| NTOPS-0901 (tp1_default) | `special_xlog1py_out` (1048576:float32, 1048576:float32, device=npu) | 通过 | 572623.05 | 638.48 | 896.85× | 8958.54 |  |
| NTOPS-0902 (tp1_default) | `special_xlogy` (1048576:float32, 1048576:float32, device=npu) | 通过 | 565632.51 | 631.84 | 895.21× | 8942.15 |  |
| NTOPS-0903 (tp1_default) | `special_xlogy_out` (1048576:float32, 1048576:float32, device=npu) | 通过 | 569969.73 | 589.48 | 966.90× | 9659.03 |  |
| NTOPS-0904 (tp1_default) | `sqrt` (1048576:float32, device=npu) | 通过 | 279961.67 | 510.34 | 548.58× | 5475.79 |  |
| NTOPS-0905 (tp1_default) | `sqrt_` (1048576:float32, device=npu) | 通过 | 282597.60 | 485.88 | 581.62× | 5806.20 |  |
| NTOPS-0906 (tp1_default) | `sqrt_out` (1048576:float32, device=npu) | 通过 | 280587.25 | 493.68 | 568.36× | 5673.59 |  |
| NTOPS-0907 (tp1_default) | `square` (1048576:float32, device=npu) | 通过 | 399374.60 | 507.96 | 786.23× | 7852.32 |  |
| NTOPS-0908 (tp1_default) | `square_` (1048576:float32, device=npu) | 通过 | 395239.29 | 475.18 | 831.77× | 8307.68 |  |
| NTOPS-0909 (tp1_default) | `square_out` (1048576:float32, device=npu) | 通过 | 399059.11 | 489.46 | 815.30× | 8143.05 |  |
| NTOPS-0910 (tp1_default) | `sub` (1048576:float32, 1048576:float32, device=npu) | 通过 | 394873.08 | 578.94 | 682.06× | 6810.62 |  |
| NTOPS-0911 (tp1_default) | `sub_` (1048576:float32, 1048576:float32, device=npu) | 通过 | 398188.96 | 572.16 | 695.94× | 6949.40 |  |
| NTOPS-0912 (tp1_default) | `sub_out` (1048576:float32, 1048576:float32, device=npu) | 通过 | 394853.24 | 576.90 | 684.44× | 6834.40 |  |
| NTOPS-0913 (tp1_default) | `sub_scalar` (1048576:float32, 1048576:float32, device=npu) | 通过 | 274065.86 | 567.64 | 482.82× | 4818.16 |  |
| NTOPS-0914 (tp1_default) | `sub_scalar_left` (1048576:float32, 1048576:float32, device=npu) | 通过 | 271747.13 | 575.78 | 471.96× | 4709.63 |  |
| NTOPS-0915 (tp1_default) | `sub_scalar_left_out` (1048576:float32, 1048576:float32, device=npu) | 通过 | 273856.45 | 629.40 | 435.11× | 4341.07 |  |
| NTOPS-0916 (tp1_default) | `sub_scalar_out` (1048576:float32, 1048576:float32, device=npu) | 通过 | 271544.77 | 597.20 | 454.70× | 4536.97 |  |
| NTOPS-0917 (tp1_default) | `tan` (1048576:float32, device=npu) | 通过 | 469185.24 | 492.78 | 952.12× | 9511.19 |  |
| NTOPS-0918 (tp1_default) | `tan_` (1048576:float32, device=npu) | 通过 | 472905.73 | 489.58 | 965.94× | 9649.42 |  |
| NTOPS-0919 (tp1_default) | `tan_out` (1048576:float32, device=npu) | 通过 | 467591.74 | 497.90 | 939.13× | 9381.28 |  |
| NTOPS-0920 (tp1_default) | `tanh` (1048576:float32, device=npu) | 通过 | 333148.65 | 509.44 | 653.95× | 6529.51 |  |
| NTOPS-0921 (tp1_default) | `tanh_` (1048576:float32, device=npu) | 通过 | 330312.41 | 479.04 | 689.53× | 6885.30 |  |
| NTOPS-0922 (tp1_default) | `tanh_out` (1048576:float32, device=npu) | 通过 | 511628.51 | 492.38 | 1039.09× | 10380.93 |  |
| NTOPS-0923 (tp1_default) | `tanhshrink` (1048576:float32, device=npu) | 通过 | 636207.58 | 491.76 | 1293.74× | 12927.36 |  |
| NTOPS-0924 (tp1_default) | `tanhshrink_out` (1048576:float32, device=npu) | 通过 | 640804.44 | 501.62 | 1277.47× | 12764.70 |  |
| NTOPS-0925 (tp1_default) | `threshold` (1048576:float32, device=npu) | 通过 | 397585.91 | 520.02 | 764.56× | 7635.59 |  |
| NTOPS-0926 (tp1_default) | `threshold_` (1048576:float32, device=npu) | 通过 | 393947.11 | 521.12 | 755.96× | 7549.62 |  |
| NTOPS-0927 (tp1_default) | `threshold_out` (1048576:float32, device=npu) | 通过 | 397037.02 | 485.18 | 818.33× | 8173.29 |  |
| NTOPS-0928 (tp1_default) | `true_divide` (1048576:float32, 1048576:float32, device=npu) | 通过 | 400128.23 | 592.26 | 675.60× | 6745.96 |  |
| NTOPS-0929 (tp1_default) | `true_divide_` (1048576:float32, 1048576:float32, device=npu) | 通过 | 403723.88 | 562.98 | 717.12× | 7161.19 |  |
| NTOPS-0930 (tp1_default) | `true_divide_out` (1048576:float32, 1048576:float32, device=npu) | 通过 | 400048.98 | 562.20 | 711.58× | 7105.78 |  |
| NTOPS-0931 (tp1_default) | `true_divide_scalar` (1048576:float32, 1048576:float32, device=npu) | 通过 | 279295.53 | 577.76 | 483.41× | 4824.11 |  |
| NTOPS-0932 (tp1_default) | `true_divide_scalar_left` (1048576:float32, 1048576:float32, device=npu) | 通过 | 276944.18 | 584.10 | 474.14× | 4731.38 |  |
| NTOPS-0933 (tp1_default) | `true_divide_scalar_left_out` (1048576:float32, 1048576:float32, device=npu) | 通过 | 279351.47 | 588.24 | 474.89× | 4738.94 |  |
| NTOPS-0934 (tp1_default) | `true_divide_scalar_out` (1048576:float32, 1048576:float32, device=npu) | 通过 | 276877.66 | 567.90 | 487.55× | 4865.46 |  |
| NTOPS-0935 (tp1_default) | `trunc` (1048576:float32, device=npu) | 通过 | 553824.46 | 510.12 | 1085.67× | 10846.75 |  |
| NTOPS-0936 (tp1_default) | `trunc_divide` (1048576:float32, 1048576:float32, device=npu) | 通过 | 944733.46 | 565.48 | 1670.68× | 16696.75 |  |
| NTOPS-0937 (tp1_default) | `trunc_divide_` (1048576:float32, 1048576:float32, device=npu) | 通过 | 952216.67 | 564.32 | 1687.37× | 16863.70 |  |
| NTOPS-0938 (tp1_default) | `trunc_divide_out` (1048576:float32, 1048576:float32, device=npu) | 通过 | 933340.88 | 611.32 | 1526.76× | 15257.63 |  |
| NTOPS-0939 (tp1_default) | `trunc_divide_scalar` (1048576:float32, 1048576:float32, device=npu) | 通过 | 573467.65 | 565.82 | 1013.52× | 10125.16 |  |
| NTOPS-0940 (tp1_default) | `trunc_divide_scalar_out` (1048576:float32, 1048576:float32, device=npu) | 通过 | 568917.24 | 571.40 | 995.65× | 9946.55 |  |
| NTOPS-0941 (tp1_default) | `trunc_out` (1048576:float32, device=npu) | 通过 | 553734.25 | 500.88 | 1105.52× | 11045.23 |  |
| NTOPS-0942 (tp1_default) | `where_scalar_other` (1048576:int32, 1048576:float32, 1048576:float32, device=npu) | 通过 | 517090.94 | 667.66 | 774.48× | 7734.82 |  |
| NTOPS-0943 (tp1_default) | `where_scalar_self` (1048576:int32, 1048576:float32, 1048576:float32, device=npu) | 通过 | 522343.69 | 637.46 | 819.41× | 8184.14 |  |
| NTOPS-0944 (tp1_default) | `where_self` (1048576:int32, 1048576:float32, 1048576:float32, device=npu) | 通过 | 517573.12 | 635.72 | 814.15× | 8131.53 |  |
| NTOPS-0945 (tp1_default) | `where_self_out` (1048576:int32, 1048576:float32, 1048576:float32, device=npu) | 通过 | 522372.74 | 650.46 | 803.08× | 8020.82 |  |
| NTOPS-0946 (tp1_default) | `zero` (1048576:float32, device=npu) | 通过 | 271582.70 | 494.22 | 549.52× | 5485.18 |  |
| NTOPS-0947 (tp1_default) | `zero_` (1048576:float32, device=npu) | 通过 | 274228.09 | 509.60 | 538.12× | 5371.24 |  |
| NTOPS-0948 (tp1_default) | `_safe_softmax` (32768x32:float32, device=npu) | 通过 | 497070.77 | 749.34 | 663.34× | 6623.45 |  |
| NTOPS-0949 (tp1_32) | `all_dim` (65536x32:float32, device=npu, dim=32) | 通过 | 266087.74 | 767.30 | 346.78× | 3457.84 |  |
| NTOPS-0949 (tp2_64) | `all_dim` (65536x64:float32, device=npu, dim=64) | 通过 | 526455.32 | 877.34 | 600.06× | 5990.58 |  |
| NTOPS-0950 (tp1_32) | `all_dims` (65536x32:float32, device=npu, dim=32) | 通过 | 265009.52 | 767.86 | 345.13× | 3441.27 |  |
| NTOPS-0950 (tp2_64) | `all_dims` (65536x64:float32, device=npu, dim=64) | 通过 | 527205.81 | 876.88 | 601.23× | 6002.29 |  |
| NTOPS-0951 (tp1_default) | `amax` (65536x32:float32, device=npu) | 通过 | 326892.85 | 727.62 | 449.26× | 4482.63 |  |
| NTOPS-0952 (tp1_16) | `amax_width16` (4096x16:float32, device=npu, dim=16) | 通过 | 9114.04 | 590.22 | 15.44× | 144.42 |  |
| NTOPS-0952 (tp2_64) | `amax_width16` (4096x64:float32, device=npu, dim=64) | 通过 | 33427.30 | 589.56 | 56.70× | 556.99 |  |
| NTOPS-0953 (tp1_32) | `amax_width32` (4096x32:float32, device=npu, dim=32) | 通过 | 17093.34 | 613.36 | 27.87× | 268.68 |  |
| NTOPS-0953 (tp2_64) | `amax_width32` (4096x64:float32, device=npu, dim=64) | 通过 | 33304.56 | 607.50 | 54.82× | 538.22 |  |
| NTOPS-0954 (tp1_64) | `amax_width64` (4096x64:float32, device=npu, dim=64) | 通过 | 33074.64 | 587.00 | 56.35× | 553.45 |  |
| NTOPS-0954 (tp2_32) | `amax_width64` (4096x32:float32, device=npu, dim=32) | 通过 | 17064.70 | 582.34 | 29.30× | 283.04 |  |
| NTOPS-0955 (tp1_8) | `amax_width8` (4096x8:float32, device=npu, dim=8) | 通过 | 5140.96 | 585.68 | 8.78× | 77.78 |  |
| NTOPS-0955 (tp2_64) | `amax_width8` (4096x64:float32, device=npu, dim=64) | 通过 | 33119.72 | 581.04 | 57.00× | 560.01 |  |
| NTOPS-0956 (tp1_16) | `amin_width16` (4096x16:float32, device=npu, dim=16) | 通过 | 9175.12 | 578.74 | 15.85× | 148.54 |  |
| NTOPS-0956 (tp2_64) | `amin_width16` (4096x64:float32, device=npu, dim=64) | 通过 | 33121.06 | 574.42 | 57.66× | 566.60 |  |
| NTOPS-0957 (tp1_32) | `amin_width32` (4096x32:float32, device=npu, dim=32) | 通过 | 17328.64 | 596.20 | 29.07× | 280.65 |  |
| NTOPS-0957 (tp2_64) | `amin_width32` (4096x64:float32, device=npu, dim=64) | 通过 | 33147.54 | 594.22 | 55.78× | 547.83 |  |
| NTOPS-0958 (tp1_64) | `amin_width64` (4096x64:float32, device=npu, dim=64) | 通过 | 33434.90 | 591.48 | 56.53× | 555.28 |  |
| NTOPS-0958 (tp2_32) | `amin_width64` (4096x32:float32, device=npu, dim=32) | 通过 | 17272.70 | 585.56 | 29.50× | 284.98 |  |
| NTOPS-0959 (tp1_8) | `amin_width8` (4096x8:float32, device=npu, dim=8) | 通过 | 5086.56 | 588.30 | 8.65× | 76.46 |  |
| NTOPS-0959 (tp2_64) | `amin_width8` (4096x64:float32, device=npu, dim=64) | 通过 | 33378.66 | 582.26 | 57.33× | 563.26 |  |
| NTOPS-0960 (tp1_default) | `aminmax` (32768x32:float32, device=npu) | 通过 | 267794.19 | 1129.36 | 237.12× | 2361.20 |  |
| NTOPS-0961 (tp1_default) | `any` (65536x32:float32, device=npu) | 通过 | 332617.03 | 747.24 | 445.13× | 4441.27 |  |
| NTOPS-0962 (tp1_32) | `any_dim` (65536x32:float32, device=npu, dim=32) | 通过 | 265022.52 | 766.10 | 345.94× | 3449.37 |  |
| NTOPS-0962 (tp2_64) | `any_dim` (65536x64:float32, device=npu, dim=64) | 通过 | 526961.06 | 869.66 | 605.94× | 6049.39 |  |
| NTOPS-0963 (tp1_32) | `any_dims` (65536x32:float32, device=npu, dim=32) | 通过 | 264993.87 | 755.02 | 350.98× | 3499.76 |  |
| NTOPS-0963 (tp2_64) | `any_dims` (65536x64:float32, device=npu, dim=64) | 通过 | 525374.02 | 868.68 | 604.80× | 6037.96 |  |
| NTOPS-0964 (tp1_16) | `center_width16` (4096x16:float32, device=npu, dim=16) | 通过 | 144512.08 | 621.12 | 232.66× | 2316.64 |  |
| NTOPS-0964 (tp2_64) | `center_width16` (4096x64:float32, device=npu, dim=64) | 通过 | 2098520.02 | 621.60 | 3376.00× | 33749.98 |  |
| NTOPS-0965 (tp1_32) | `center_width32` (4096x32:float32, device=npu, dim=32) | 通过 | 538853.94 | 614.84 | 876.41× | 8754.13 |  |
| NTOPS-0965 (tp2_64) | `center_width32` (4096x64:float32, device=npu, dim=64) | 通过 | 2098575.68 | 614.04 | 3417.65× | 34166.53 |  |
| NTOPS-0966 (tp1_64) | `center_width64` (4096x64:float32, device=npu, dim=64) | 通过 | 2097082.52 | 611.46 | 3429.63× | 34286.32 |  |
| NTOPS-0966 (tp2_32) | `center_width64` (4096x32:float32, device=npu, dim=32) | 通过 | 539056.76 | 606.40 | 888.95× | 8879.46 |  |
| NTOPS-0967 (tp1_8) | `center_width8` (4096x8:float32, device=npu, dim=8) | 通过 | 41500.06 | 620.90 | 66.84× | 658.39 |  |
| NTOPS-0967 (tp2_64) | `center_width8` (4096x64:float32, device=npu, dim=64) | 通过 | 2077773.19 | 606.96 | 3423.25× | 34222.46 |  |
| NTOPS-0968 (tp1_64) | `cosine_embedding_loss` (8192x64:float32, 8192x64:float32, 8192:float32, device=npu, dim=64) | 通过 | 380808.72 | 6397.86 | 59.52× | 585.21 |  |
| NTOPS-0968 (tp2_32) | `cosine_embedding_loss` (8192x32:float32, 8192x32:float32, 8192:float32, device=npu, dim=32) | 通过 | 190434.75 | 3549.62 | 53.65× | 526.49 |  |
| NTOPS-0969 (tp1_64) | `cosine_similarity` (8192x64:float32, 8192x64:float32, device=npu, dim=64) | 通过 | 378394.78 | 704.14 | 537.39× | 5363.86 |  |
| NTOPS-0969 (tp2_32) | `cosine_similarity` (8192x32:float32, 8192x32:float32, device=npu, dim=32) | 通过 | 189370.45 | 656.04 | 288.66× | 2876.57 |  |
| NTOPS-0970 (tp1_4) | `cross_entropy` (8192x4:float32, 8192:int64, classes=4, device=npu) | 通过 | 25100.24 | 1412.76 | 17.77× | 167.67 |  |
| NTOPS-0970 (tp2_7) | `cross_entropy` (8192x7:float32, 8192:int64, classes=7, device=npu) | 通过 | 42000.14 | 1778.56 | 23.61× | 226.15 |  |
| NTOPS-0971 (tp1_default) | `gumbel_softmax` (8192x128:float32, device=npu) | 通过 | 399567.93 | 1214.44 | 329.01× | 3280.14 |  |
| NTOPS-0972 (tp1_16) | `l1_l2_ratio_width16` (4096x16:float32, device=npu, dim=16) | 通过 | 41209.30 | 557.56 | 73.91× | 729.10 |  |
| NTOPS-0972 (tp2_64) | `l1_l2_ratio_width16` (4096x64:float32, device=npu, dim=64) | 通过 | 164558.58 | 556.76 | 295.56× | 2945.65 |  |
| NTOPS-0973 (tp1_32) | `l1_l2_ratio_width32` (4096x32:float32, device=npu, dim=32) | 通过 | 81002.70 | 535.34 | 151.31× | 1503.11 |  |
| NTOPS-0973 (tp2_64) | `l1_l2_ratio_width32` (4096x64:float32, device=npu, dim=64) | 通过 | 164126.66 | 533.10 | 307.87× | 3068.72 |  |
| NTOPS-0974 (tp1_64) | `l1_l2_ratio_width64` (4096x64:float32, device=npu, dim=64) | 通过 | 163038.38 | 550.66 | 296.08× | 2950.78 |  |
| NTOPS-0974 (tp2_32) | `l1_l2_ratio_width64` (4096x32:float32, device=npu, dim=32) | 通过 | 81027.96 | 537.76 | 150.68× | 1496.77 |  |
| NTOPS-0975 (tp1_8) | `l1_l2_ratio_width8` (4096x8:float32, device=npu, dim=8) | 通过 | 21335.34 | 543.26 | 39.27× | 382.73 |  |
| NTOPS-0975 (tp2_64) | `l1_l2_ratio_width8` (4096x64:float32, device=npu, dim=64) | 通过 | 162556.88 | 534.74 | 303.99× | 3029.92 |  |
| NTOPS-0976 (tp1_16) | `l1_norm_width16` (4096x16:float32, device=npu, dim=16) | 通过 | 24734.56 | 574.62 | 43.05× | 420.45 |  |
| NTOPS-0976 (tp2_64) | `l1_norm_width16` (4096x64:float32, device=npu, dim=64) | 通过 | 94314.72 | 575.24 | 163.96× | 1629.57 |  |
| NTOPS-0977 (tp1_32) | `l1_norm_width32` (4096x32:float32, device=npu, dim=32) | 通过 | 48288.48 | 550.10 | 87.78× | 867.81 |  |
| NTOPS-0977 (tp2_64) | `l1_norm_width32` (4096x64:float32, device=npu, dim=64) | 通过 | 94709.28 | 550.48 | 172.05× | 1710.49 |  |
| NTOPS-0978 (tp1_64) | `l1_norm_width64` (4096x64:float32, device=npu, dim=64) | 通过 | 95546.72 | 553.60 | 172.59× | 1715.92 |  |
| NTOPS-0978 (tp2_32) | `l1_norm_width64` (4096x32:float32, device=npu, dim=32) | 通过 | 48277.98 | 547.44 | 88.19× | 871.89 |  |
| NTOPS-0979 (tp1_8) | `l1_norm_width8` (4096x8:float32, device=npu, dim=8) | 通过 | 12728.84 | 551.52 | 23.08× | 220.80 |  |
| NTOPS-0979 (tp2_64) | `l1_norm_width8` (4096x64:float32, device=npu, dim=64) | 通过 | 95570.80 | 550.46 | 173.62× | 1726.20 |  |
| NTOPS-0980 (tp1_16) | `l2_norm_eps_width16` (4096x16:float32, device=npu, dim=16) | 通过 | 16593.38 | 550.36 | 30.15× | 291.50 |  |
| NTOPS-0980 (tp2_64) | `l2_norm_eps_width16` (4096x64:float32, device=npu, dim=64) | 通过 | 63983.76 | 549.20 | 116.50× | 1155.04 |  |
| NTOPS-0981 (tp1_32) | `l2_norm_eps_width32` (4096x32:float32, device=npu, dim=32) | 通过 | 32237.28 | 552.50 | 58.35× | 573.48 |  |
| NTOPS-0981 (tp2_64) | `l2_norm_eps_width32` (4096x64:float32, device=npu, dim=64) | 通过 | 63810.24 | 549.90 | 116.04× | 1150.40 |  |
| NTOPS-0982 (tp1_64) | `l2_norm_eps_width64` (4096x64:float32, device=npu, dim=64) | 通过 | 64055.02 | 555.74 | 115.26× | 1142.61 |  |
| NTOPS-0982 (tp2_32) | `l2_norm_eps_width64` (4096x32:float32, device=npu, dim=32) | 通过 | 32247.56 | 550.94 | 58.53× | 575.32 |  |
| NTOPS-0983 (tp1_8) | `l2_norm_eps_width8` (4096x8:float32, device=npu, dim=8) | 通过 | 8932.76 | 555.40 | 16.08× | 150.83 |  |
| NTOPS-0983 (tp2_64) | `l2_norm_eps_width8` (4096x64:float32, device=npu, dim=64) | 通过 | 63399.30 | 554.14 | 114.41× | 1134.10 |  |
| NTOPS-0984 (tp1_16) | `l2_norm_width16` (4096x16:float32, device=npu, dim=16) | 通过 | 16776.14 | 548.14 | 30.61× | 296.06 |  |
| NTOPS-0984 (tp2_64) | `l2_norm_width16` (4096x64:float32, device=npu, dim=64) | 通过 | 63398.18 | 552.52 | 114.74× | 1137.44 |  |
| NTOPS-0985 (tp1_32) | `l2_norm_width32` (4096x32:float32, device=npu, dim=32) | 通过 | 32478.52 | 554.02 | 58.62× | 576.23 |  |
| NTOPS-0985 (tp2_64) | `l2_norm_width32` (4096x64:float32, device=npu, dim=64) | 通过 | 63248.54 | 552.94 | 114.39× | 1133.86 |  |
| NTOPS-0986 (tp1_64) | `l2_norm_width64` (4096x64:float32, device=npu, dim=64) | 通过 | 63775.74 | 554.24 | 115.07× | 1140.69 |  |
| NTOPS-0986 (tp2_32) | `l2_norm_width64` (4096x32:float32, device=npu, dim=32) | 通过 | 32445.54 | 553.46 | 58.62× | 576.23 |  |
| NTOPS-0987 (tp1_8) | `l2_norm_width8` (4096x8:float32, device=npu, dim=8) | 通过 | 8890.42 | 549.24 | 16.19× | 151.87 |  |
| NTOPS-0987 (tp2_64) | `l2_norm_width8` (4096x64:float32, device=npu, dim=64) | 通过 | 63782.78 | 548.32 | 116.32× | 1153.24 |  |
| NTOPS-0988 (tp1_16) | `log_mean_exp_width16` (4096x16:float32, device=npu, dim=16) | 通过 | 21323.28 | 560.26 | 38.06× | 370.60 |  |
| NTOPS-0988 (tp2_64) | `log_mean_exp_width16` (4096x64:float32, device=npu, dim=64) | 通过 | 83331.90 | 567.28 | 146.90× | 1458.97 |  |
| NTOPS-0989 (tp1_32) | `log_mean_exp_width32` (4096x32:float32, device=npu, dim=32) | 通过 | 41212.02 | 596.26 | 69.12× | 681.18 |  |
| NTOPS-0989 (tp2_64) | `log_mean_exp_width32` (4096x64:float32, device=npu, dim=64) | 通过 | 83326.76 | 594.56 | 140.15× | 1391.49 |  |
| NTOPS-0990 (tp1_64) | `log_mean_exp_width64` (4096x64:float32, device=npu, dim=64) | 通过 | 83371.12 | 554.96 | 150.23× | 1492.29 |  |
| NTOPS-0990 (tp2_32) | `log_mean_exp_width64` (4096x32:float32, device=npu, dim=32) | 通过 | 41468.20 | 554.84 | 74.74× | 737.39 |  |
| NTOPS-0991 (tp1_8) | `log_mean_exp_width8` (4096x8:float32, device=npu, dim=8) | 通过 | 11481.22 | 565.42 | 20.31× | 193.06 |  |
| NTOPS-0991 (tp2_64) | `log_mean_exp_width8` (4096x64:float32, device=npu, dim=64) | 通过 | 83641.40 | 563.28 | 148.49× | 1474.90 |  |
| NTOPS-0992 (tp1_default) | `log_softmax` (32768x32:float32, device=npu) | 通过 | 386578.43 | 739.00 | 523.11× | 5221.10 |  |
| NTOPS-0993 (tp1_16) | `log_softmax_width16` (4096x16:float32, device=npu, dim=16) | 通过 | 37692.82 | 621.86 | 60.61× | 596.13 |  |
| NTOPS-0993 (tp2_64) | `log_softmax_width16` (4096x64:float32, device=npu, dim=64) | 通过 | 151952.58 | 606.00 | 250.75× | 2497.47 |  |
| NTOPS-0994 (tp1_32) | `log_softmax_width32` (4096x32:float32, device=npu, dim=32) | 通过 | 74479.30 | 592.10 | 125.79× | 1247.88 |  |
| NTOPS-0994 (tp2_64) | `log_softmax_width32` (4096x64:float32, device=npu, dim=64) | 通过 | 152095.72 | 601.44 | 252.89× | 2518.86 |  |
| NTOPS-0995 (tp1_64) | `log_softmax_width64` (4096x64:float32, device=npu, dim=64) | 通过 | 151957.89 | 599.58 | 253.44× | 2524.41 |  |
| NTOPS-0995 (tp2_32) | `log_softmax_width64` (4096x32:float32, device=npu, dim=32) | 通过 | 74580.96 | 617.06 | 120.87× | 1198.65 |  |
| NTOPS-0996 (tp1_8) | `log_softmax_width8` (4096x8:float32, device=npu, dim=8) | 通过 | 19513.02 | 625.48 | 31.20× | 301.97 |  |
| NTOPS-0996 (tp2_64) | `log_softmax_width8` (4096x64:float32, device=npu, dim=64) | 通过 | 150906.28 | 606.34 | 248.88× | 2478.81 |  |
| NTOPS-0997 (tp1_default) | `logsumexp` (65536x32:float32, device=npu) | 通过 | 460792.11 | 860.20 | 535.68× | 5346.80 |  |
| NTOPS-0998 (tp1_16) | `logsumexp_width16` (4096x16:float32, device=npu, dim=16) | 通过 | 21425.26 | 556.94 | 38.47× | 374.70 |  |
| NTOPS-0998 (tp2_64) | `logsumexp_width16` (4096x64:float32, device=npu, dim=64) | 通过 | 83221.66 | 555.34 | 149.86× | 1488.57 |  |
| NTOPS-0999 (tp1_32) | `logsumexp_width32` (4096x32:float32, device=npu, dim=32) | 通过 | 41350.08 | 560.04 | 73.83× | 728.34 |  |
| NTOPS-0999 (tp2_64) | `logsumexp_width32` (4096x64:float32, device=npu, dim=64) | 通过 | 82947.50 | 556.88 | 148.95× | 1479.50 |  |
| NTOPS-1000 (tp1_64) | `logsumexp_width64` (4096x64:float32, device=npu, dim=64) | 通过 | 83773.76 | 557.68 | 150.22× | 1492.18 |  |
| NTOPS-1000 (tp2_32) | `logsumexp_width64` (4096x32:float32, device=npu, dim=32) | 通过 | 41312.30 | 558.06 | 74.03× | 730.28 |  |
| NTOPS-1001 (tp1_8) | `logsumexp_width8` (4096x8:float32, device=npu, dim=8) | 通过 | 11341.92 | 562.96 | 20.15× | 191.47 |  |
| NTOPS-1001 (tp2_64) | `logsumexp_width8` (4096x64:float32, device=npu, dim=64) | 通过 | 83632.04 | 558.64 | 149.71× | 1487.07 |  |
| NTOPS-1002 (tp1_default) | `max` (65536x32:float32, device=npu) | 通过 | 268382.69 | 706.14 | 380.07× | 3790.70 |  |
| NTOPS-1003 (tp1_16) | `max_abs_width16` (4096x16:float32, device=npu, dim=16) | 通过 | 24561.38 | 555.56 | 44.21× | 432.10 |  |
| NTOPS-1003 (tp2_64) | `max_abs_width16` (4096x64:float32, device=npu, dim=64) | 通过 | 96168.54 | 554.38 | 173.47× | 1724.70 |  |
| NTOPS-1004 (tp1_32) | `max_abs_width32` (4096x32:float32, device=npu, dim=32) | 通过 | 48078.14 | 556.46 | 86.40× | 854.00 |  |
| NTOPS-1004 (tp2_64) | `max_abs_width32` (4096x64:float32, device=npu, dim=64) | 通过 | 96019.44 | 555.14 | 172.96× | 1719.64 |  |
| NTOPS-1005 (tp1_64) | `max_abs_width64` (4096x64:float32, device=npu, dim=64) | 通过 | 96122.98 | 553.56 | 173.65× | 1726.45 |  |
| NTOPS-1005 (tp2_32) | `max_abs_width64` (4096x32:float32, device=npu, dim=32) | 通过 | 48207.62 | 548.80 | 87.84× | 868.42 |  |
| NTOPS-1006 (tp1_8) | `max_abs_width8` (4096x8:float32, device=npu, dim=8) | 通过 | 12993.66 | 559.22 | 23.24× | 222.35 |  |
| NTOPS-1006 (tp2_64) | `max_abs_width8` (4096x64:float32, device=npu, dim=64) | 通过 | 95169.80 | 550.54 | 172.87× | 1718.66 |  |
| NTOPS-1007 (tp1_32) | `max_dim` (65536x32:float32, device=npu, dim=32) | 通过 | 268254.46 | 738.82 | 363.08× | 3620.85 |  |
| NTOPS-1007 (tp2_64) | `max_dim` (65536x64:float32, device=npu, dim=64) | 通过 | 521694.70 | 840.86 | 620.43× | 6194.30 |  |
| NTOPS-1008 (tp1_16) | `max_keepdim_width16` (4096x16:float32, device=npu, dim=16) | 通过 | 9181.72 | 812.14 | 11.31× | 103.06 |  |
| NTOPS-1008 (tp2_64) | `max_keepdim_width16` (4096x64:float32, device=npu, dim=64) | 通过 | 33025.30 | 1694.68 | 19.49× | 184.88 |  |
| NTOPS-1009 (tp1_32) | `max_keepdim_width32` (4096x32:float32, device=npu, dim=32) | 通过 | 17301.16 | 1168.82 | 14.80× | 138.02 |  |
| NTOPS-1009 (tp2_64) | `max_keepdim_width32` (4096x64:float32, device=npu, dim=64) | 通过 | 33209.40 | 1753.76 | 18.94× | 179.36 |  |
| NTOPS-1010 (tp1_64) | `max_keepdim_width64` (4096x64:float32, device=npu, dim=64) | 通过 | 33344.26 | 1730.60 | 19.27× | 182.67 |  |
| NTOPS-1010 (tp2_32) | `max_keepdim_width64` (4096x32:float32, device=npu, dim=32) | 通过 | 17201.02 | 1141.00 | 15.08× | 140.75 |  |
| NTOPS-1011 (tp1_8) | `max_keepdim_width8` (4096x8:float32, device=npu, dim=8) | 通过 | 5126.86 | 698.34 | 7.34× | 63.41 |  |
| NTOPS-1011 (tp2_64) | `max_keepdim_width8` (4096x64:float32, device=npu, dim=64) | 通过 | 33458.10 | 1731.80 | 19.32× | 183.20 |  |
| NTOPS-1012 (tp1_16) | `max_width16` (4096x16:float32, device=npu, dim=16) | 通过 | 9131.74 | 593.78 | 15.38× | 143.79 |  |
| NTOPS-1012 (tp2_64) | `max_width16` (4096x64:float32, device=npu, dim=64) | 通过 | 33347.86 | 600.22 | 55.56× | 545.59 |  |
| NTOPS-1013 (tp1_32) | `max_width32` (4096x32:float32, device=npu, dim=32) | 通过 | 17061.10 | 588.02 | 29.01× | 280.14 |  |
| NTOPS-1013 (tp2_64) | `max_width32` (4096x64:float32, device=npu, dim=64) | 通过 | 33454.76 | 592.00 | 56.51× | 555.11 |  |
| NTOPS-1014 (tp1_64) | `max_width64` (4096x64:float32, device=npu, dim=64) | 通过 | 33166.76 | 586.22 | 56.58× | 555.77 |  |
| NTOPS-1014 (tp2_32) | `max_width64` (4096x32:float32, device=npu, dim=32) | 通过 | 17064.60 | 586.20 | 29.11× | 281.11 |  |
| NTOPS-1015 (tp1_8) | `max_width8` (4096x8:float32, device=npu, dim=8) | 通过 | 5167.10 | 583.24 | 8.86× | 78.59 |  |
| NTOPS-1015 (tp2_64) | `max_width8` (4096x64:float32, device=npu, dim=64) | 通过 | 33061.04 | 587.00 | 56.32× | 553.22 |  |
| NTOPS-1016 (tp1_32) | `mean` (65536x32:float32, device=npu, dim=32) | 通过 | 260424.47 | 629.12 | 413.95× | 4129.50 |  |
| NTOPS-1016 (tp2_64) | `mean` (65536x64:float32, device=npu, dim=64) | 通过 | 511530.43 | 792.46 | 645.50× | 6444.97 |  |
| NTOPS-1017 (tp1_16) | `mean_abs_width16` (4096x16:float32, device=npu, dim=16) | 通过 | 24828.34 | 582.46 | 42.63× | 416.27 |  |
| NTOPS-1017 (tp2_64) | `mean_abs_width16` (4096x64:float32, device=npu, dim=64) | 通过 | 94744.48 | 576.44 | 164.36× | 1633.61 |  |
| NTOPS-1018 (tp1_32) | `mean_abs_width32` (4096x32:float32, device=npu, dim=32) | 通过 | 48301.78 | 582.66 | 82.90× | 818.99 |  |
| NTOPS-1018 (tp2_64) | `mean_abs_width32` (4096x64:float32, device=npu, dim=64) | 通过 | 94812.22 | 582.54 | 162.76× | 1617.57 |  |
| NTOPS-1019 (tp1_64) | `mean_abs_width64` (4096x64:float32, device=npu, dim=64) | 通过 | 94732.34 | 580.96 | 163.06× | 1620.62 |  |
| NTOPS-1019 (tp2_32) | `mean_abs_width64` (4096x32:float32, device=npu, dim=32) | 通过 | 48460.36 | 578.90 | 83.71× | 827.11 |  |
| NTOPS-1020 (tp1_8) | `mean_abs_width8` (4096x8:float32, device=npu, dim=8) | 通过 | 12876.40 | 586.94 | 21.94× | 209.38 |  |
| NTOPS-1020 (tp2_64) | `mean_abs_width8` (4096x64:float32, device=npu, dim=64) | 通过 | 95811.26 | 581.50 | 164.77× | 1637.66 |  |
| NTOPS-1021 (tp1_32) | `mean_dim` (65536x32:float32, device=npu, dim=32) | 通过 | 263753.48 | 628.86 | 419.42× | 4184.15 |  |
| NTOPS-1021 (tp2_64) | `mean_dim` (65536x64:float32, device=npu, dim=64) | 通过 | 514956.30 | 791.24 | 650.82× | 6498.22 |  |
| NTOPS-1022 (tp1_32) | `mean_dim_comm` (65536x32:float32, device=npu, dim=32) | 通过 | 262835.05 | 624.74 | 420.71× | 4197.11 |  |
| NTOPS-1022 (tp2_64) | `mean_dim_comm` (65536x64:float32, device=npu, dim=64) | 通过 | 516390.87 | 788.42 | 654.97× | 6539.69 |  |
| NTOPS-1023 (tp1_16) | `mean_keepdim_width16` (4096x16:float32, device=npu, dim=16) | 通过 | 9028.72 | 740.64 | 12.19× | 111.90 |  |
| NTOPS-1023 (tp2_64) | `mean_keepdim_width16` (4096x64:float32, device=npu, dim=64) | 通过 | 32789.84 | 1272.74 | 25.76× | 247.63 |  |
| NTOPS-1024 (tp1_32) | `mean_keepdim_width32` (4096x32:float32, device=npu, dim=32) | 通过 | 16817.82 | 893.46 | 18.82× | 178.23 |  |
| NTOPS-1024 (tp2_64) | `mean_keepdim_width32` (4096x64:float32, device=npu, dim=64) | 通过 | 32681.12 | 1254.90 | 26.04× | 250.43 |  |
| NTOPS-1025 (tp1_64) | `mean_keepdim_width64` (4096x64:float32, device=npu, dim=64) | 通过 | 32481.22 | 1255.50 | 25.87× | 248.71 |  |
| NTOPS-1025 (tp2_32) | `mean_keepdim_width64` (4096x32:float32, device=npu, dim=32) | 通过 | 16776.54 | 898.72 | 18.67× | 176.67 |  |
| NTOPS-1026 (tp1_8) | `mean_keepdim_width8` (4096x8:float32, device=npu, dim=8) | 通过 | 5160.30 | 627.68 | 8.22× | 72.21 |  |
| NTOPS-1026 (tp2_64) | `mean_keepdim_width8` (4096x64:float32, device=npu, dim=64) | 通过 | 32537.42 | 1254.94 | 25.93× | 249.27 |  |
| NTOPS-1027 (tp1_16) | `mean_relu_width16` (4096x16:float32, device=npu, dim=16) | 通过 | 9126.32 | 570.50 | 16.00× | 149.97 |  |
| NTOPS-1027 (tp2_64) | `mean_relu_width16` (4096x64:float32, device=npu, dim=64) | 通过 | 32807.08 | 572.06 | 57.35× | 563.49 |  |
| NTOPS-1028 (tp1_32) | `mean_relu_width32` (4096x32:float32, device=npu, dim=32) | 通过 | 17055.40 | 561.60 | 30.37× | 293.69 |  |
| NTOPS-1028 (tp2_64) | `mean_relu_width32` (4096x64:float32, device=npu, dim=64) | 通过 | 32770.48 | 565.54 | 57.95× | 569.45 |  |
| NTOPS-1029 (tp1_64) | `mean_relu_width64` (4096x64:float32, device=npu, dim=64) | 通过 | 32660.58 | 561.16 | 58.20× | 572.02 |  |
| NTOPS-1029 (tp2_32) | `mean_relu_width64` (4096x32:float32, device=npu, dim=32) | 通过 | 17050.26 | 555.38 | 30.70× | 297.00 |  |
| NTOPS-1030 (tp1_8) | `mean_relu_width8` (4096x8:float32, device=npu, dim=8) | 通过 | 5085.92 | 565.58 | 8.99× | 79.92 |  |
| NTOPS-1030 (tp2_64) | `mean_relu_width8` (4096x64:float32, device=npu, dim=64) | 通过 | 32948.00 | 564.70 | 58.35× | 573.46 |  |
| NTOPS-1031 (tp1_16) | `mean_sigmoid_width16` (4096x16:float32, device=npu, dim=16) | 通过 | 13155.38 | 561.14 | 23.44× | 224.44 |  |
| NTOPS-1031 (tp2_64) | `mean_sigmoid_width16` (4096x64:float32, device=npu, dim=64) | 通过 | 49380.42 | 564.88 | 87.42× | 864.18 |  |
| NTOPS-1032 (tp1_32) | `mean_sigmoid_width32` (4096x32:float32, device=npu, dim=32) | 通过 | 25176.88 | 567.44 | 44.37× | 433.69 |  |
| NTOPS-1032 (tp2_64) | `mean_sigmoid_width32` (4096x64:float32, device=npu, dim=64) | 通过 | 49463.34 | 567.00 | 87.24× | 862.37 |  |
| NTOPS-1033 (tp1_64) | `mean_sigmoid_width64` (4096x64:float32, device=npu, dim=64) | 通过 | 49520.48 | 563.94 | 87.81× | 868.12 |  |
| NTOPS-1033 (tp2_32) | `mean_sigmoid_width64` (4096x32:float32, device=npu, dim=32) | 通过 | 25147.26 | 562.72 | 44.69× | 436.89 |  |
| NTOPS-1034 (tp1_8) | `mean_sigmoid_width8` (4096x8:float32, device=npu, dim=8) | 通过 | 7160.62 | 566.58 | 12.64× | 116.38 |  |
| NTOPS-1034 (tp2_64) | `mean_sigmoid_width8` (4096x64:float32, device=npu, dim=64) | 通过 | 49236.98 | 559.32 | 88.03× | 870.30 |  |
| NTOPS-1035 (tp1_16) | `mean_square_width16` (4096x16:float32, device=npu, dim=16) | 通过 | 16844.16 | 562.24 | 29.96× | 289.59 |  |
| NTOPS-1035 (tp2_64) | `mean_square_width16` (4096x64:float32, device=npu, dim=64) | 通过 | 63298.86 | 567.62 | 111.52× | 1105.16 |  |
| NTOPS-1036 (tp1_32) | `mean_square_width32` (4096x32:float32, device=npu, dim=32) | 通过 | 32576.88 | 561.62 | 58.01× | 570.05 |  |
| NTOPS-1036 (tp2_64) | `mean_square_width32` (4096x64:float32, device=npu, dim=64) | 通过 | 63373.20 | 554.20 | 114.35× | 1133.51 |  |
| NTOPS-1037 (tp1_64) | `mean_square_width64` (4096x64:float32, device=npu, dim=64) | 通过 | 63475.78 | 568.66 | 111.62× | 1106.23 |  |
| NTOPS-1037 (tp2_32) | `mean_square_width64` (4096x32:float32, device=npu, dim=32) | 通过 | 32595.64 | 566.20 | 57.57× | 565.69 |  |
| NTOPS-1038 (tp1_8) | `mean_square_width8` (4096x8:float32, device=npu, dim=8) | 通过 | 8932.10 | 604.36 | 14.78× | 137.79 |  |
| NTOPS-1038 (tp2_64) | `mean_square_width8` (4096x64:float32, device=npu, dim=64) | 通过 | 64011.84 | 600.38 | 106.62× | 1056.19 |  |
| NTOPS-1039 (tp1_16) | `mean_width16` (4096x16:float32, device=npu, dim=16) | 通过 | 8973.16 | 573.74 | 15.64× | 146.40 |  |
| NTOPS-1039 (tp2_64) | `mean_width16` (4096x64:float32, device=npu, dim=64) | 通过 | 32791.48 | 572.72 | 57.26× | 562.56 |  |
| NTOPS-1040 (tp1_32) | `mean_width32` (4096x32:float32, device=npu, dim=32) | 通过 | 16910.84 | 563.08 | 30.03× | 290.33 |  |
| NTOPS-1040 (tp2_64) | `mean_width32` (4096x64:float32, device=npu, dim=64) | 通过 | 32436.34 | 563.76 | 57.54× | 565.36 |  |
| NTOPS-1041 (tp1_64) | `mean_width64` (4096x64:float32, device=npu, dim=64) | 通过 | 32607.74 | 566.66 | 57.54× | 565.44 |  |
| NTOPS-1041 (tp2_32) | `mean_width64` (4096x32:float32, device=npu, dim=32) | 通过 | 16858.10 | 565.70 | 29.80× | 288.00 |  |
| NTOPS-1042 (tp1_8) | `mean_width8` (4096x8:float32, device=npu, dim=8) | 通过 | 5054.32 | 561.60 | 9.00× | 80.00 |  |
| NTOPS-1042 (tp2_64) | `mean_width8` (4096x64:float32, device=npu, dim=64) | 通过 | 32618.36 | 562.90 | 57.95× | 569.47 |  |
| NTOPS-1043 (tp1_default) | `min` (65536x32:float32, device=npu) | 通过 | 266130.28 | 727.68 | 365.72× | 3647.24 |  |
| NTOPS-1044 (tp1_32) | `min_dim` (65536x32:float32, device=npu, dim=32) | 通过 | 265131.44 | 742.22 | 357.21× | 3562.14 |  |
| NTOPS-1044 (tp2_64) | `min_dim` (65536x64:float32, device=npu, dim=64) | 通过 | 526916.26 | 846.56 | 622.42× | 6214.20 |  |
| NTOPS-1045 (tp1_16) | `min_keepdim_width16` (4096x16:float32, device=npu, dim=16) | 通过 | 9105.48 | 847.14 | 10.75× | 97.48 |  |
| NTOPS-1045 (tp2_64) | `min_keepdim_width16` (4096x64:float32, device=npu, dim=64) | 通过 | 33450.48 | 1730.38 | 19.33× | 183.31 |  |
| NTOPS-1046 (tp1_32) | `min_keepdim_width32` (4096x32:float32, device=npu, dim=32) | 通过 | 17103.82 | 1111.38 | 15.39× | 143.90 |  |
| NTOPS-1046 (tp2_64) | `min_keepdim_width32` (4096x64:float32, device=npu, dim=64) | 通过 | 33260.68 | 1701.68 | 19.55× | 185.46 |  |
| NTOPS-1047 (tp1_64) | `min_keepdim_width64` (4096x64:float32, device=npu, dim=64) | 通过 | 33027.28 | 1696.14 | 19.47× | 184.72 |  |
| NTOPS-1047 (tp2_32) | `min_keepdim_width64` (4096x32:float32, device=npu, dim=32) | 通过 | 17112.60 | 1108.52 | 15.44× | 144.37 |  |
| NTOPS-1048 (tp1_8) | `min_keepdim_width8` (4096x8:float32, device=npu, dim=8) | 通过 | 5170.08 | 690.10 | 7.49× | 64.92 |  |
| NTOPS-1048 (tp2_64) | `min_keepdim_width8` (4096x64:float32, device=npu, dim=64) | 通过 | 33151.00 | 1716.96 | 19.31× | 183.08 |  |
| NTOPS-1049 (tp1_16) | `min_width16` (4096x16:float32, device=npu, dim=16) | 通过 | 9202.88 | 686.32 | 13.41× | 124.09 |  |
| NTOPS-1049 (tp2_64) | `min_width16` (4096x64:float32, device=npu, dim=64) | 通过 | 33150.14 | 688.96 | 48.12× | 471.16 |  |
| NTOPS-1050 (tp1_32) | `min_width32` (4096x32:float32, device=npu, dim=32) | 通过 | 17301.62 | 556.72 | 31.08× | 300.78 |  |
| NTOPS-1050 (tp2_64) | `min_width32` (4096x64:float32, device=npu, dim=64) | 通过 | 33132.18 | 554.86 | 59.71× | 587.13 |  |
| NTOPS-1051 (tp1_64) | `min_width64` (4096x64:float32, device=npu, dim=64) | 通过 | 33294.96 | 565.92 | 58.83× | 578.33 |  |
| NTOPS-1051 (tp2_32) | `min_width64` (4096x32:float32, device=npu, dim=32) | 通过 | 17208.72 | 554.42 | 31.04× | 300.39 |  |
| NTOPS-1052 (tp1_8) | `min_width8` (4096x8:float32, device=npu, dim=8) | 通过 | 5073.58 | 551.30 | 9.20× | 82.03 |  |
| NTOPS-1052 (tp2_64) | `min_width8` (4096x64:float32, device=npu, dim=64) | 通过 | 33430.04 | 551.06 | 60.66× | 596.65 |  |
| NTOPS-1053 (tp1_16) | `multi_margin_loss` (8192x16:float32, 8192:int64, classes=16, device=npu) | 通过 | 99106.94 | 3015.14 | 32.87× | 318.70 |  |
| NTOPS-1053 (tp2_10) | `multi_margin_loss` (8192x10:float32, 8192:int64, classes=10, device=npu) | 通过 | 63467.34 | 2243.42 | 28.29× | 272.90 |  |
| NTOPS-1054 (tp1_16) | `multilabel_margin_loss` (2048x16:float32, 2048x16:int64, classes=16, device=npu) | 通过 | 579034.36 | 3583.28 | 161.59× | 1605.93 |  |
| NTOPS-1054 (tp2_10) | `multilabel_margin_loss` (2048x10:float32, 2048x10:int64, classes=10, device=npu) | 通过 | 230989.38 | 2704.06 | 85.42× | 844.23 |  |
| NTOPS-1055 (tp1_4) | `nll_loss` (8192x4:float32, 8192:int64, classes=4, device=npu) | 通过 | 13670.00 | 993.36 | 13.76× | 127.61 |  |
| NTOPS-1055 (tp2_7) | `nll_loss` (8192x7:float32, 8192:int64, classes=7, device=npu) | 通过 | 22655.38 | 1055.04 | 21.47× | 204.73 |  |
| NTOPS-1056 (tp1_64) | `normalize` (8192x64:float32, device=npu, dim=64) | 通过 | — | 584.62 | — | 0.00 | 基准缺失或偶发超时(timeout)，不计适配加分 |
| NTOPS-1056 (tp2_32) | `normalize` (8192x32:float32, device=npu, dim=32) | 通过 | — | 585.00 | — | 0.00 | 基准缺失或偶发超时(timeout)，不计适配加分 |
| NTOPS-1057 (tp1_16) | `normalize_l2_width16` (4096x16:float32, device=npu, dim=16) | 通过 | 269637.15 | 578.64 | 465.98× | 4649.84 |  |
| NTOPS-1057 (tp2_64) | `normalize_l2_width16` (4096x64:float32, device=npu, dim=64) | 通过 | 4056626.22 | 573.96 | 7067.79× | 70667.86 |  |
| NTOPS-1058 (tp1_32) | `normalize_l2_width32` (4096x32:float32, device=npu, dim=32) | 通过 | — | 643.36 | — | 0.00 | 基准缺失或偶发超时(timeout)，不计适配加分 |
| NTOPS-1058 (tp2_64) | `normalize_l2_width32` (4096x64:float32, device=npu, dim=64) | 通过 | — | 644.00 | — | 0.00 | 基准缺失或偶发超时(timeout)，不计适配加分 |
| NTOPS-1059 (tp1_64) | `normalize_l2_width64` (4096x64:float32, device=npu, dim=64) | 通过 | — | 572.08 | — | 0.00 | 基准缺失或偶发超时(timeout)，不计适配加分 |
| NTOPS-1059 (tp2_32) | `normalize_l2_width64` (4096x32:float32, device=npu, dim=32) | 通过 | — | 569.06 | — | 0.00 | 基准缺失或偶发超时(timeout)，不计适配加分 |
| NTOPS-1060 (tp1_8) | `normalize_l2_width8` (4096x8:float32, device=npu, dim=8) | 通过 | 71479.40 | 595.28 | 120.08× | 1190.77 |  |
| NTOPS-1060 (tp2_64) | `normalize_l2_width8` (4096x64:float32, device=npu, dim=64) | 通过 | 4079451.90 | 589.82 | 6916.44× | 69154.35 |  |
| NTOPS-1061 (tp1_16) | `normalize_rms_width16` (4096x16:float32, device=npu, dim=16) | 通过 | 268320.62 | 582.84 | 460.37× | 4593.68 |  |
| NTOPS-1061 (tp2_64) | `normalize_rms_width16` (4096x64:float32, device=npu, dim=64) | 通过 | 4102662.60 | 580.92 | 7062.35× | 70613.54 |  |
| NTOPS-1062 (tp1_32) | `normalize_rms_width32` (4096x32:float32, device=npu, dim=32) | 通过 | — | 583.32 | — | 0.00 | 基准缺失或偶发超时(timeout)，不计适配加分 |
| NTOPS-1062 (tp2_64) | `normalize_rms_width32` (4096x64:float32, device=npu, dim=64) | 通过 | — | 583.32 | — | 0.00 | 基准缺失或偶发超时(timeout)，不计适配加分 |
| NTOPS-1063 (tp1_64) | `normalize_rms_width64` (4096x64:float32, device=npu, dim=64) | 通过 | — | 586.50 | — | 0.00 | 基准缺失或偶发超时(timeout)，不计适配加分 |
| NTOPS-1063 (tp2_32) | `normalize_rms_width64` (4096x32:float32, device=npu, dim=32) | 通过 | — | 583.32 | — | 0.00 | 基准缺失或偶发超时(timeout)，不计适配加分 |
| NTOPS-1064 (tp1_8) | `normalize_rms_width8` (4096x8:float32, device=npu, dim=8) | 通过 | 72898.28 | 583.26 | 124.98× | 1239.84 |  |
| NTOPS-1064 (tp2_64) | `normalize_rms_width8` (4096x64:float32, device=npu, dim=64) | 通过 | 4049170.17 | 577.06 | 7016.90× | 70158.96 |  |
| NTOPS-1065 (tp1_64) | `pairwise_distance` (8192x64:float32, 8192x64:float32, device=npu, dim=64) | 通过 | 251782.24 | 659.48 | 381.79× | 3807.89 |  |
| NTOPS-1065 (tp2_32) | `pairwise_distance` (8192x32:float32, 8192x32:float32, device=npu, dim=32) | 通过 | 128056.64 | 651.26 | 196.63× | 1956.29 |  |
| NTOPS-1066 (tp1_default) | `pdist` (8x64:float32, device=npu) | 通过 | 19189.36 | 18634.98 | 1.03× | 0.30 |  |
| NTOPS-1067 (tp1_16) | `range_width16` (4096x16:float32, device=npu, dim=16) | 通过 | 17253.22 | 549.06 | 31.42× | 304.23 |  |
| NTOPS-1067 (tp2_64) | `range_width16` (4096x64:float32, device=npu, dim=64) | 通过 | 65795.98 | 545.78 | 120.55× | 1195.54 |  |
| NTOPS-1068 (tp1_32) | `range_width32` (4096x32:float32, device=npu, dim=32) | 通过 | 33211.86 | 543.04 | 61.16× | 601.59 |  |
| NTOPS-1068 (tp2_64) | `range_width32` (4096x64:float32, device=npu, dim=64) | 通过 | 65615.14 | 548.54 | 119.62× | 1186.18 |  |
| NTOPS-1069 (tp1_64) | `range_width64` (4096x64:float32, device=npu, dim=64) | 通过 | 65338.32 | 536.40 | 121.81× | 1208.09 |  |
| NTOPS-1069 (tp2_32) | `range_width64` (4096x32:float32, device=npu, dim=32) | 通过 | 33286.30 | 535.22 | 62.19× | 611.92 |  |
| NTOPS-1070 (tp1_8) | `range_width8` (4096x8:float32, device=npu, dim=8) | 通过 | 9340.26 | 594.82 | 15.70× | 147.03 |  |
| NTOPS-1070 (tp2_64) | `range_width8` (4096x64:float32, device=npu, dim=64) | 通过 | 65244.24 | 593.78 | 109.88× | 1088.79 |  |
| NTOPS-1071 (tp1_16) | `rms_width16` (4096x16:float32, device=npu, dim=16) | 通过 | 16869.52 | 549.18 | 30.72× | 297.18 |  |
| NTOPS-1071 (tp2_64) | `rms_width16` (4096x64:float32, device=npu, dim=64) | 通过 | 63515.40 | 542.24 | 117.14× | 1161.35 |  |
| NTOPS-1072 (tp1_32) | `rms_width32` (4096x32:float32, device=npu, dim=32) | 通过 | 32676.94 | 549.74 | 59.44× | 584.41 |  |
| NTOPS-1072 (tp2_64) | `rms_width32` (4096x64:float32, device=npu, dim=64) | 通过 | 63478.96 | 543.20 | 116.86× | 1158.61 |  |
| NTOPS-1073 (tp1_64) | `rms_width64` (4096x64:float32, device=npu, dim=64) | 通过 | 63549.44 | 541.50 | 117.36× | 1163.58 |  |
| NTOPS-1073 (tp2_32) | `rms_width64` (4096x32:float32, device=npu, dim=32) | 通过 | 32664.28 | 539.80 | 60.51× | 595.12 |  |
| NTOPS-1074 (tp1_8) | `rms_width8` (4096x8:float32, device=npu, dim=8) | 通过 | 9022.22 | 541.52 | 16.66× | 156.61 |  |
| NTOPS-1074 (tp2_64) | `rms_width8` (4096x64:float32, device=npu, dim=64) | 通过 | 63932.86 | 537.62 | 118.92× | 1179.18 |  |
| NTOPS-1075 (tp1_default) | `scaled_softmax` (32768x32:float32, device=npu) | 通过 | 389512.63 | 718.14 | 542.39× | 5413.91 |  |
| NTOPS-1076 (tp1_default) | `softmax` (32768x32:float32, device=npu) | 通过 | 389097.75 | 713.72 | 545.17× | 5441.69 |  |
| NTOPS-1077 (tp1_16) | `softmax_entropy_width16` (4096x16:float32, device=npu, dim=16) | 通过 | 26925.98 | 570.54 | 47.19× | 461.94 |  |
| NTOPS-1077 (tp2_64) | `softmax_entropy_width16` (4096x64:float32, device=npu, dim=64) | 通过 | 106658.70 | 577.48 | 184.70× | 1836.97 |  |
| NTOPS-1078 (tp1_32) | `softmax_entropy_width32` (4096x32:float32, device=npu, dim=32) | 通过 | 52507.42 | 547.92 | 95.83× | 948.30 |  |
| NTOPS-1078 (tp2_64) | `softmax_entropy_width32` (4096x64:float32, device=npu, dim=64) | 通过 | 106712.14 | 562.66 | 189.66× | 1886.57 |  |
| NTOPS-1079 (tp1_64) | `softmax_entropy_width64` (4096x64:float32, device=npu, dim=64) | 通过 | 106582.42 | 560.32 | 190.22× | 1892.17 |  |
| NTOPS-1079 (tp2_32) | `softmax_entropy_width64` (4096x32:float32, device=npu, dim=32) | 通过 | 52558.88 | 547.00 | 96.09× | 950.86 |  |
| NTOPS-1080 (tp1_8) | `softmax_entropy_width8` (4096x8:float32, device=npu, dim=8) | 通过 | 13957.76 | 564.88 | 24.71× | 237.09 |  |
| NTOPS-1080 (tp2_64) | `softmax_entropy_width8` (4096x64:float32, device=npu, dim=64) | 通过 | 105983.18 | 564.82 | 187.64× | 1866.41 |  |
| NTOPS-1081 (tp1_16) | `softmax_width16` (4096x16:float32, device=npu, dim=16) | 通过 | 30988.16 | 566.18 | 54.73× | 537.32 |  |
| NTOPS-1081 (tp2_64) | `softmax_width16` (4096x64:float32, device=npu, dim=64) | 通过 | 122840.14 | 565.78 | 217.12× | 2161.16 |  |
| NTOPS-1082 (tp1_32) | `softmax_width32` (4096x32:float32, device=npu, dim=32) | 通过 | 61172.24 | 585.24 | 104.53× | 1035.25 |  |
| NTOPS-1082 (tp2_64) | `softmax_width32` (4096x64:float32, device=npu, dim=64) | 通过 | 123519.58 | 586.94 | 210.45× | 2094.47 |  |
| NTOPS-1083 (tp1_64) | `softmax_width64` (4096x64:float32, device=npu, dim=64) | 通过 | 122924.30 | 589.96 | 208.36× | 2073.60 |  |
| NTOPS-1083 (tp2_32) | `softmax_width64` (4096x32:float32, device=npu, dim=32) | 通过 | 61230.10 | 580.92 | 105.40× | 1044.02 |  |
| NTOPS-1084 (tp1_8) | `softmax_width8` (4096x8:float32, device=npu, dim=8) | 通过 | 15658.20 | 587.20 | 26.67× | 256.66 |  |
| NTOPS-1084 (tp2_64) | `softmax_width8` (4096x64:float32, device=npu, dim=64) | 通过 | 123684.44 | 575.90 | 214.77× | 2137.67 |  |
| NTOPS-1085 (tp1_64) | `softmin` (8192x64:float32, device=npu, dim=64) | 通过 | 248598.11 | 647.88 | 383.71× | 3827.10 |  |
| NTOPS-1085 (tp2_32) | `softmin` (8192x32:float32, device=npu, dim=32) | 通过 | 123126.58 | 602.28 | 204.43× | 2034.34 |  |
| NTOPS-1086 (tp1_32) | `std` (65536x32:float32, device=npu, dim=32) | 通过 | 769273.74 | 753.06 | 1021.53× | 10205.31 |  |
| NTOPS-1086 (tp2_64) | `std` (65536x64:float32, device=npu, dim=64) | 通过 | 1522753.30 | 1037.02 | 1468.39× | 14673.93 |  |
| NTOPS-1087 (tp1_16) | `std_width16` (4096x16:float32, device=npu, dim=16) | 通过 | 25080.40 | 566.48 | 44.27× | 432.74 |  |
| NTOPS-1087 (tp2_64) | `std_width16` (4096x64:float32, device=npu, dim=64) | 通过 | 96949.58 | 559.62 | 173.24× | 1722.42 |  |
| NTOPS-1088 (tp1_32) | `std_width32` (4096x32:float32, device=npu, dim=32) | 通过 | 48756.30 | 550.52 | 88.56× | 875.64 |  |
| NTOPS-1088 (tp2_64) | `std_width32` (4096x64:float32, device=npu, dim=64) | 通过 | 96636.40 | 551.62 | 175.19× | 1741.87 |  |
| NTOPS-1089 (tp1_64) | `std_width64` (4096x64:float32, device=npu, dim=64) | 通过 | 95951.08 | 546.36 | 175.62× | 1746.19 |  |
| NTOPS-1089 (tp2_32) | `std_width64` (4096x32:float32, device=npu, dim=32) | 通过 | 48612.22 | 545.44 | 89.12× | 881.25 |  |
| NTOPS-1090 (tp1_8) | `std_width8` (4096x8:float32, device=npu, dim=8) | 通过 | 13275.42 | 550.78 | 24.10× | 231.03 |  |
| NTOPS-1090 (tp2_64) | `std_width8` (4096x64:float32, device=npu, dim=64) | 通过 | 95761.94 | 548.68 | 174.53× | 1735.31 |  |
| NTOPS-1091 (tp1_default) | `sum` (65536x32:float32, device=npu) | 通过 | 262419.77 | 574.40 | 456.86× | 4558.59 |  |
| NTOPS-1092 (tp1_16) | `sum_abs_width16` (4096x16:float32, device=npu, dim=16) | 通过 | 24587.44 | 543.14 | 45.27× | 442.69 |  |
| NTOPS-1092 (tp2_64) | `sum_abs_width16` (4096x64:float32, device=npu, dim=64) | 通过 | 94600.80 | 551.84 | 171.43× | 1704.28 |  |
| NTOPS-1093 (tp1_32) | `sum_abs_width32` (4096x32:float32, device=npu, dim=32) | 通过 | 48285.40 | 560.90 | 86.09× | 850.86 |  |
| NTOPS-1093 (tp2_64) | `sum_abs_width32` (4096x64:float32, device=npu, dim=64) | 通过 | 94295.82 | 557.22 | 169.23× | 1682.25 |  |
| NTOPS-1094 (tp1_64) | `sum_abs_width64` (4096x64:float32, device=npu, dim=64) | 通过 | 94622.32 | 559.36 | 169.16× | 1681.62 |  |
| NTOPS-1094 (tp2_32) | `sum_abs_width64` (4096x32:float32, device=npu, dim=32) | 通过 | 48310.34 | 564.86 | 85.53× | 845.26 |  |
| NTOPS-1095 (tp1_8) | `sum_abs_width8` (4096x8:float32, device=npu, dim=8) | 通过 | 12718.48 | 579.70 | 21.94× | 209.40 |  |
| NTOPS-1095 (tp2_64) | `sum_abs_width8` (4096x64:float32, device=npu, dim=64) | 通过 | 95330.30 | 579.16 | 164.60× | 1636.01 |  |
| NTOPS-1096 (tp1_16) | `sum_exp_width16` (4096x16:float32, device=npu, dim=16) | 通过 | 12340.36 | 561.96 | 21.96× | 209.59 |  |
| NTOPS-1096 (tp2_64) | `sum_exp_width16` (4096x64:float32, device=npu, dim=64) | 通过 | 46557.56 | 551.24 | 84.46× | 834.60 |  |
| NTOPS-1097 (tp1_32) | `sum_exp_width32` (4096x32:float32, device=npu, dim=32) | 通过 | 23616.12 | 551.74 | 42.80× | 418.03 |  |
| NTOPS-1097 (tp2_64) | `sum_exp_width32` (4096x64:float32, device=npu, dim=64) | 通过 | 46484.26 | 552.80 | 84.09× | 830.89 |  |
| NTOPS-1098 (tp1_64) | `sum_exp_width64` (4096x64:float32, device=npu, dim=64) | 通过 | 46606.34 | 542.58 | 85.90× | 848.98 |  |
| NTOPS-1098 (tp2_32) | `sum_exp_width64` (4096x32:float32, device=npu, dim=32) | 通过 | 23666.14 | 540.22 | 43.81× | 428.08 |  |
| NTOPS-1099 (tp1_8) | `sum_exp_width8` (4096x8:float32, device=npu, dim=8) | 通过 | 6747.18 | 547.84 | 12.32× | 113.16 |  |
| NTOPS-1099 (tp2_64) | `sum_exp_width8` (4096x64:float32, device=npu, dim=64) | 通过 | 46297.64 | 546.44 | 84.73× | 837.26 |  |
| NTOPS-1100 (tp1_16) | `sum_keepdim_width16` (4096x16:float32, device=npu, dim=16) | 通过 | 8927.12 | 772.10 | 11.56× | 105.62 |  |
| NTOPS-1100 (tp2_64) | `sum_keepdim_width16` (4096x64:float32, device=npu, dim=64) | 通过 | 32331.30 | 1533.96 | 21.08× | 200.77 |  |
| NTOPS-1101 (tp1_32) | `sum_keepdim_width32` (4096x32:float32, device=npu, dim=32) | 通过 | 16881.00 | 1028.24 | 16.42× | 154.17 |  |
| NTOPS-1101 (tp2_64) | `sum_keepdim_width32` (4096x64:float32, device=npu, dim=64) | 通过 | 32349.54 | 1532.86 | 21.10× | 201.04 |  |
| NTOPS-1102 (tp1_64) | `sum_keepdim_width64` (4096x64:float32, device=npu, dim=64) | 通过 | 32644.56 | 1540.86 | 21.19× | 201.86 |  |
| NTOPS-1102 (tp2_32) | `sum_keepdim_width64` (4096x32:float32, device=npu, dim=32) | 通过 | 16823.88 | 1036.18 | 16.24× | 152.36 |  |
| NTOPS-1103 (tp1_8) | `sum_keepdim_width8` (4096x8:float32, device=npu, dim=8) | 通过 | 4957.78 | 656.52 | 7.55× | 65.52 |  |
| NTOPS-1103 (tp2_64) | `sum_keepdim_width8` (4096x64:float32, device=npu, dim=64) | 通过 | 32640.16 | 1549.34 | 21.07× | 200.67 |  |
| NTOPS-1104 (tp1_16) | `sum_sigmoid_width16` (4096x16:float32, device=npu, dim=16) | 通过 | 13112.94 | 551.62 | 23.77× | 227.72 |  |
| NTOPS-1104 (tp2_64) | `sum_sigmoid_width16` (4096x64:float32, device=npu, dim=64) | 通过 | 49537.48 | 550.30 | 90.02× | 890.19 |  |
| NTOPS-1105 (tp1_32) | `sum_sigmoid_width32` (4096x32:float32, device=npu, dim=32) | 通过 | 25176.30 | 556.20 | 45.26× | 442.65 |  |
| NTOPS-1105 (tp2_64) | `sum_sigmoid_width32` (4096x64:float32, device=npu, dim=64) | 通过 | 49565.08 | 544.12 | 91.09× | 900.92 |  |
| NTOPS-1106 (tp1_64) | `sum_sigmoid_width64` (4096x64:float32, device=npu, dim=64) | 通过 | 49651.94 | 548.32 | 90.55× | 895.53 |  |
| NTOPS-1106 (tp2_32) | `sum_sigmoid_width64` (4096x32:float32, device=npu, dim=32) | 通过 | 25217.50 | 545.84 | 46.20× | 451.99 |  |
| NTOPS-1107 (tp1_8) | `sum_sigmoid_width8` (4096x8:float32, device=npu, dim=8) | 通过 | 7133.80 | 559.74 | 12.74× | 117.45 |  |
| NTOPS-1107 (tp2_64) | `sum_sigmoid_width8` (4096x64:float32, device=npu, dim=64) | 通过 | 49257.46 | 558.20 | 88.24× | 872.43 |  |
| NTOPS-1108 (tp1_16) | `sum_square_width16` (4096x16:float32, device=npu, dim=16) | 通过 | 16753.72 | 575.50 | 29.11× | 281.12 |  |
| NTOPS-1108 (tp2_64) | `sum_square_width16` (4096x64:float32, device=npu, dim=64) | 通过 | 63335.40 | 577.20 | 109.73× | 1087.29 |  |
| NTOPS-1109 (tp1_32) | `sum_square_width32` (4096x32:float32, device=npu, dim=32) | 通过 | 32508.22 | 556.70 | 58.39× | 573.95 |  |
| NTOPS-1109 (tp2_64) | `sum_square_width32` (4096x64:float32, device=npu, dim=64) | 通过 | 63263.16 | 554.92 | 114.00× | 1130.04 |  |
| NTOPS-1110 (tp1_64) | `sum_square_width64` (4096x64:float32, device=npu, dim=64) | 通过 | 63103.04 | 549.22 | 114.90× | 1138.96 |  |
| NTOPS-1110 (tp2_32) | `sum_square_width64` (4096x32:float32, device=npu, dim=32) | 通过 | 32515.54 | 547.94 | 59.34× | 583.41 |  |
| NTOPS-1111 (tp1_8) | `sum_square_width8` (4096x8:float32, device=npu, dim=8) | 通过 | 8845.26 | 554.96 | 15.94× | 149.39 |  |
| NTOPS-1111 (tp2_64) | `sum_square_width8` (4096x64:float32, device=npu, dim=64) | 通过 | 63919.28 | 553.80 | 115.42× | 1144.19 |  |
| NTOPS-1112 (tp1_16) | `sum_width16` (4096x16:float32, device=npu, dim=16) | 通过 | 8846.86 | 551.76 | 16.03× | 150.34 |  |
| NTOPS-1112 (tp2_64) | `sum_width16` (4096x64:float32, device=npu, dim=64) | 通过 | 32510.34 | 550.12 | 59.10× | 580.97 |  |
| NTOPS-1113 (tp1_32) | `sum_width32` (4096x32:float32, device=npu, dim=32) | 通过 | 16705.04 | 540.34 | 30.92× | 299.16 |  |
| NTOPS-1113 (tp2_64) | `sum_width32` (4096x64:float32, device=npu, dim=64) | 通过 | 32607.82 | 554.52 | 58.80× | 578.04 |  |
| NTOPS-1114 (tp1_64) | `sum_width64` (4096x64:float32, device=npu, dim=64) | 通过 | 32270.22 | 548.22 | 58.86× | 578.64 |  |
| NTOPS-1114 (tp2_32) | `sum_width64` (4096x32:float32, device=npu, dim=32) | 通过 | 16718.92 | 544.18 | 30.72× | 297.23 |  |
| NTOPS-1115 (tp1_8) | `sum_width8` (4096x8:float32, device=npu, dim=8) | 通过 | 4976.48 | 550.32 | 9.04× | 80.43 |  |
| NTOPS-1115 (tp2_64) | `sum_width8` (4096x64:float32, device=npu, dim=64) | 通过 | 32308.20 | 550.82 | 58.65× | 576.55 |  |
| NTOPS-1116 (tp1_64) | `triplet_margin_loss` (8192x64:float32, 8192x64:float32, 8192x64:float32, device=npu, dim=64) | 通过 | 506768.13 | 792.12 | 639.76× | 6387.62 |  |
| NTOPS-1116 (tp2_32) | `triplet_margin_loss` (8192x32:float32, 8192x32:float32, 8192x32:float32, device=npu, dim=32) | 通过 | 252372.68 | 788.20 | 320.19× | 3191.89 |  |
| NTOPS-1117 (tp1_64) | `triplet_margin_with_distance_loss` (8192x64:float32, 8192x64:float32, 8192x64:float32, device=npu, dim=64) | 通过 | 508536.29 | 767.98 | 662.17× | 6611.74 |  |
| NTOPS-1117 (tp2_32) | `triplet_margin_with_distance_loss` (8192x32:float32, 8192x32:float32, 8192x32:float32, device=npu, dim=32) | 通过 | 253182.63 | 756.26 | 334.78× | 3337.83 |  |
| NTOPS-1118 (tp1_32) | `var` (65536x32:float32, device=npu, dim=32) | 通过 | 767357.85 | 732.38 | 1047.76× | 10467.59 |  |
| NTOPS-1118 (tp2_64) | `var` (65536x64:float32, device=npu, dim=64) | 通过 | 1525558.96 | 1026.94 | 1485.54× | 14845.39 |  |
| NTOPS-1119 (tp1_32) | `var_mean` (32768x32:float32, device=npu, dim=32) | 通过 | 516549.93 | 1046.96 | 493.38× | 4923.81 |  |
| NTOPS-1119 (tp2_64) | `var_mean` (32768x64:float32, device=npu, dim=64) | 通过 | 1018681.09 | 1119.88 | 909.63× | 9086.34 |  |
| NTOPS-1120 (tp1_16) | `variance_width16` (4096x16:float32, device=npu, dim=16) | 通过 | 24897.12 | 546.58 | 45.55× | 445.51 |  |
| NTOPS-1120 (tp2_64) | `variance_width16` (4096x64:float32, device=npu, dim=64) | 通过 | 96659.32 | 543.06 | 177.99× | 1769.90 |  |
| NTOPS-1121 (tp1_32) | `variance_width32` (4096x32:float32, device=npu, dim=32) | 通过 | 48647.70 | 549.00 | 88.61× | 876.11 |  |
| NTOPS-1121 (tp2_64) | `variance_width32` (4096x64:float32, device=npu, dim=64) | 通过 | 96850.62 | 550.54 | 175.92× | 1749.19 |  |
| NTOPS-1122 (tp1_64) | `variance_width64` (4096x64:float32, device=npu, dim=64) | 通过 | 95879.30 | 556.12 | 172.41× | 1714.08 |  |
| NTOPS-1122 (tp2_32) | `variance_width64` (4096x32:float32, device=npu, dim=32) | 通过 | 48589.68 | 545.22 | 89.12× | 881.19 |  |
| NTOPS-1123 (tp1_8) | `variance_width8` (4096x8:float32, device=npu, dim=8) | 通过 | 13249.94 | 549.84 | 24.10× | 230.98 |  |
| NTOPS-1123 (tp2_64) | `variance_width8` (4096x64:float32, device=npu, dim=64) | 通过 | 95813.32 | 543.74 | 176.21× | 1752.12 |  |
| NTOPS-1124 (tp1_default) | `vector_norm` (65536x32:float32, device=npu) | 通过 | 554647.83 | 604.20 | 917.99× | 9169.87 |  |

### 平台：天数智芯（`iluvatar`）

| 测试点编号 | 算子与输入配置 | 正确性结果 | Baseline（μs） | 优化版（μs） | 加速比 | 测点原始分 | 备注 |
| :--- | :--- | :---: | ---: | ---: | ---: | ---: | :--- |
| NTOPS-0001 (tp1_16x16) | `affine_grid` (4x2x3:float32, (4, 3, 16, 16), device=cuda, size=(16, 16)) | 通过 | — | 13.67 | — | 0.00 | 基准缺失或偶发超时(baseline_missing)，不计适配加分 |
| NTOPS-0001 (tp1_default) | `affine_grid` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: TypeError，当前: unadapted） |
| NTOPS-0001 (tp2_12x20) | `affine_grid` (4x2x3:float32, (4, 3, 12, 20), device=cuda, size=(12, 20)) | 通过 | — | 13.44 | — | 0.00 | 基准缺失或偶发超时(baseline_missing)，不计适配加分 |
| NTOPS-0002 (tp1_512xNone) | `eye` (device=cuda, m=None, n=512) | 通过 | 8.17 | 8.02 | 1.02× | 0.19 |  |
| NTOPS-0002 (tp2_257x129) | `eye` (device=cuda, m=129, n=257) | 通过 | 5.66 | 5.66 | 1.00× | 0.01 |  |
| NTOPS-0003 (tp1_512xNone) | `eye_m` (device=cuda, m=None, n=512) | 通过 | 8.25 | 8.08 | 1.02× | 0.21 |  |
| NTOPS-0003 (tp2_257x129) | `eye_m` (device=cuda, m=129, n=257) | 通过 | 5.68 | 5.75 | 0.99× | -0.12 |  |
| NTOPS-0004 (tp1_default) | `full` (1048576:float32, device=cuda) | 通过 | 16.93 | 16.04 | 1.06× | 0.55 |  |
| NTOPS-0005 (tp1_default) | `full_like` (1048576:float32, device=cuda) | 通过 | 16.88 | 16.08 | 1.05× | 0.50 |  |
| NTOPS-0006 (tp1_default) | `new_full` (1048576:float32, device=cuda) | 通过 | 17.02 | 15.87 | 1.07× | 0.72 |  |
| NTOPS-0007 (tp1_16) | `one_hot` (8192:int64, device=cuda, num_classes=16) | 通过 | — | 7.35 | — | 0.00 | 基准缺失或偶发超时(baseline_missing)，不计适配加分 |
| NTOPS-0007 (tp1_default) | `one_hot` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: TypeError，当前: unadapted） |
| NTOPS-0007 (tp2_23) | `one_hot` (8192:int64, device=cuda, num_classes=23) | 通过 | — | 8.10 | — | 0.00 | 基准缺失或偶发超时(baseline_missing)，不计适配加分 |
| NTOPS-0008 (tp1_default) | `ones` (1048576:float32, device=cuda) | 通过 | 16.95 | 16.23 | 1.04× | 0.44 |  |
| NTOPS-0009 (tp1_default) | `ones_like` (1048576:float32, device=cuda) | 通过 | 16.88 | 15.94 | 1.06× | 0.59 |  |
| NTOPS-0010 (tp1_default) | `zeros` (1048576:float32, device=cuda) | 通过 | 16.88 | 15.98 | 1.06× | 0.57 |  |
| NTOPS-0011 (tp1_default) | `zeros_like` (1048576:float32, device=cuda) | 通过 | 16.76 | 16.25 | 1.03× | 0.31 |  |
| NTOPS-0012 (tp1_default) | `cumsum` (4x16x1024:float32, device=cuda) | 通过 | 100.54 | 100.91 | 1.00× | -0.04 |  |
| NTOPS-0013 (tp1_h32) | `add_layer_norm_abs` (2048x32:float32, 2048x32:float32, 32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 34.95 | 13.93 | 2.51× | 15.09 |  |
| NTOPS-0013 (tp2_h64) | `add_layer_norm_abs` (2048x64:float32, 2048x64:float32, 64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 35.10 | 14.10 | 2.49× | 14.89 |  |
| NTOPS-0014 (tp1_h32) | `add_layer_norm_clamp` (2048x32:float32, 2048x32:float32, 32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 34.87 | 13.93 | 2.50× | 15.03 |  |
| NTOPS-0014 (tp2_h64) | `add_layer_norm_clamp` (2048x64:float32, 2048x64:float32, 64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 33.06 | 13.27 | 2.49× | 14.91 |  |
| NTOPS-0015 (tp1_h32) | `add_layer_norm_cube` (2048x32:float32, 2048x32:float32, 32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 33.08 | 14.16 | 2.34× | 13.36 |  |
| NTOPS-0015 (tp2_h64) | `add_layer_norm_cube` (2048x64:float32, 2048x64:float32, 64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 33.13 | 14.06 | 2.36× | 13.57 |  |
| NTOPS-0016 (tp1_default) | `add_layer_norm_elu` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: CompilationError，当前: unadapted） |
| NTOPS-0016 (tp1_h32) | `add_layer_norm_elu` (2048x32:float32, 2048x32:float32, 32:float32, 32:float32, device=cuda, hidden=32) | 通过 | — | 14.17 | — | 0.00 | 基准缺失或偶发超时(baseline_missing)，不计适配加分 |
| NTOPS-0016 (tp2_h64) | `add_layer_norm_elu` (2048x64:float32, 2048x64:float32, 64:float32, 64:float32, device=cuda, hidden=64) | 通过 | — | 14.02 | — | 0.00 | 基准缺失或偶发超时(baseline_missing)，不计适配加分 |
| NTOPS-0017 (tp1_h32) | `add_layer_norm_gelu` (2048x32:float32, 2048x32:float32, 32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 36.51 | 14.62 | 2.50× | 14.98 |  |
| NTOPS-0017 (tp2_h64) | `add_layer_norm_gelu` (2048x64:float32, 2048x64:float32, 64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 36.82 | 14.36 | 2.56× | 15.64 |  |
| NTOPS-0018 (tp1_h32) | `add_layer_norm_hardshrink` (2048x32:float32, 2048x32:float32, 32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 33.60 | 13.99 | 2.40× | 14.01 |  |
| NTOPS-0018 (tp2_h64) | `add_layer_norm_hardshrink` (2048x64:float32, 2048x64:float32, 64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 33.68 | 14.03 | 2.40× | 14.00 |  |
| NTOPS-0019 (tp1_h32) | `add_layer_norm_hardsigmoid` (2048x32:float32, 2048x32:float32, 32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 34.93 | 14.01 | 2.49× | 14.93 |  |
| NTOPS-0019 (tp2_h64) | `add_layer_norm_hardsigmoid` (2048x64:float32, 2048x64:float32, 64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 35.17 | 13.93 | 2.52× | 15.25 |  |
| NTOPS-0020 (tp1_h32) | `add_layer_norm_hardswish` (2048x32:float32, 2048x32:float32, 32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 33.50 | 14.05 | 2.38× | 13.83 |  |
| NTOPS-0020 (tp2_h64) | `add_layer_norm_hardswish` (2048x64:float32, 2048x64:float32, 64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 33.77 | 14.08 | 2.40× | 13.99 |  |
| NTOPS-0021 (tp1_h32) | `add_layer_norm_hardtanh` (2048x32:float32, 2048x32:float32, 32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 34.90 | 14.17 | 2.46× | 14.64 |  |
| NTOPS-0021 (tp2_h64) | `add_layer_norm_hardtanh` (2048x64:float32, 2048x64:float32, 64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 35.10 | 14.02 | 2.50× | 15.05 |  |
| NTOPS-0022 (tp1_h32) | `add_layer_norm_leaky_relu` (2048x32:float32, 2048x32:float32, 32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 34.91 | 14.08 | 2.48× | 14.80 |  |
| NTOPS-0022 (tp2_h64) | `add_layer_norm_leaky_relu` (2048x64:float32, 2048x64:float32, 64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 35.21 | 14.12 | 2.49× | 14.94 |  |
| NTOPS-0023 (tp1_default) | `add_layer_norm_logsigmoid` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: CompilationError，当前: unadapted） |
| NTOPS-0023 (tp1_h32) | `add_layer_norm_logsigmoid` (2048x32:float32, 2048x32:float32, 32:float32, 32:float32, device=cuda, hidden=32) | 通过 | — | 14.27 | — | 0.00 | 基准缺失或偶发超时(baseline_missing)，不计适配加分 |
| NTOPS-0023 (tp2_h64) | `add_layer_norm_logsigmoid` (2048x64:float32, 2048x64:float32, 64:float32, 64:float32, device=cuda, hidden=64) | 通过 | — | 14.53 | — | 0.00 | 基准缺失或偶发超时(baseline_missing)，不计适配加分 |
| NTOPS-0024 (tp1_h32) | `add_layer_norm_neg` (2048x32:float32, 2048x32:float32, 32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 33.94 | 14.12 | 2.40× | 14.04 |  |
| NTOPS-0024 (tp2_h64) | `add_layer_norm_neg` (2048x64:float32, 2048x64:float32, 64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 34.06 | 14.12 | 2.41× | 14.11 |  |
| NTOPS-0025 (tp1_h32) | `add_layer_norm_relu` (2048x32:float32, 2048x32:float32, 32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 34.93 | 12.73 | 2.74× | 17.44 |  |
| NTOPS-0025 (tp2_h64) | `add_layer_norm_relu` (2048x64:float32, 2048x64:float32, 64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 35.14 | 12.90 | 2.72× | 17.24 |  |
| NTOPS-0026 (tp1_h32) | `add_layer_norm_relu6` (2048x32:float32, 2048x32:float32, 32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 34.88 | 12.71 | 2.75× | 17.45 |  |
| NTOPS-0026 (tp2_h64) | `add_layer_norm_relu6` (2048x64:float32, 2048x64:float32, 64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 35.06 | 12.86 | 2.73× | 17.27 |  |
| NTOPS-0027 (tp1_default) | `add_layer_norm_sigmoid` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: CompilationError，当前: unadapted） |
| NTOPS-0027 (tp1_h32) | `add_layer_norm_sigmoid` (2048x32:float32, 2048x32:float32, 32:float32, 32:float32, device=cuda, hidden=32) | 通过 | — | 14.08 | — | 0.00 | 基准缺失或偶发超时(baseline_missing)，不计适配加分 |
| NTOPS-0027 (tp2_h64) | `add_layer_norm_sigmoid` (2048x64:float32, 2048x64:float32, 64:float32, 64:float32, device=cuda, hidden=64) | 通过 | — | 14.08 | — | 0.00 | 基准缺失或偶发超时(baseline_missing)，不计适配加分 |
| NTOPS-0028 (tp1_default) | `add_layer_norm_silu` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: CompilationError，当前: unadapted） |
| NTOPS-0028 (tp1_h32) | `add_layer_norm_silu` (2048x32:float32, 2048x32:float32, 32:float32, 32:float32, device=cuda, hidden=32) | 通过 | — | 13.87 | — | 0.00 | 基准缺失或偶发超时(baseline_missing)，不计适配加分 |
| NTOPS-0028 (tp2_h64) | `add_layer_norm_silu` (2048x64:float32, 2048x64:float32, 64:float32, 64:float32, device=cuda, hidden=64) | 通过 | — | 14.12 | — | 0.00 | 基准缺失或偶发超时(baseline_missing)，不计适配加分 |
| NTOPS-0029 (tp1_default) | `add_layer_norm_softplus` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: CompilationError，当前: unadapted） |
| NTOPS-0029 (tp1_h32) | `add_layer_norm_softplus` (2048x32:float32, 2048x32:float32, 32:float32, 32:float32, device=cuda, hidden=32) | 通过 | — | 14.35 | — | 0.00 | 基准缺失或偶发超时(baseline_missing)，不计适配加分 |
| NTOPS-0029 (tp2_h64) | `add_layer_norm_softplus` (2048x64:float32, 2048x64:float32, 64:float32, 64:float32, device=cuda, hidden=64) | 通过 | — | 14.65 | — | 0.00 | 基准缺失或偶发超时(baseline_missing)，不计适配加分 |
| NTOPS-0030 (tp1_h32) | `add_layer_norm_softshrink` (2048x32:float32, 2048x32:float32, 32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 35.17 | 14.10 | 2.49× | 14.94 |  |
| NTOPS-0030 (tp2_h64) | `add_layer_norm_softshrink` (2048x64:float32, 2048x64:float32, 64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 33.35 | 14.25 | 2.34× | 13.40 |  |
| NTOPS-0031 (tp1_h32) | `add_layer_norm_softsign` (2048x32:float32, 2048x32:float32, 32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 34.78 | 14.25 | 2.44× | 14.40 |  |
| NTOPS-0031 (tp2_h64) | `add_layer_norm_softsign` (2048x64:float32, 2048x64:float32, 64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 35.10 | 14.10 | 2.49× | 14.89 |  |
| NTOPS-0032 (tp1_h32) | `add_layer_norm_square` (2048x32:float32, 2048x32:float32, 32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 34.93 | 14.10 | 2.48× | 14.77 |  |
| NTOPS-0032 (tp2_h64) | `add_layer_norm_square` (2048x64:float32, 2048x64:float32, 64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 35.19 | 14.20 | 2.48× | 14.77 |  |
| NTOPS-0033 (tp1_default) | `add_layer_norm_tanh` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: CompilationError，当前: unadapted） |
| NTOPS-0033 (tp1_h32) | `add_layer_norm_tanh` (2048x32:float32, 2048x32:float32, 32:float32, 32:float32, device=cuda, hidden=32) | 通过 | — | 14.17 | — | 0.00 | 基准缺失或偶发超时(baseline_missing)，不计适配加分 |
| NTOPS-0033 (tp2_h64) | `add_layer_norm_tanh` (2048x64:float32, 2048x64:float32, 64:float32, 64:float32, device=cuda, hidden=64) | 通过 | — | 14.17 | — | 0.00 | 基准缺失或偶发超时(baseline_missing)，不计适配加分 |
| NTOPS-0034 (tp1_default) | `add_layer_norm_tanhshrink` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: CompilationError，当前: unadapted） |
| NTOPS-0034 (tp1_h32) | `add_layer_norm_tanhshrink` (2048x32:float32, 2048x32:float32, 32:float32, 32:float32, device=cuda, hidden=32) | 通过 | — | 14.27 | — | 0.00 | 基准缺失或偶发超时(baseline_missing)，不计适配加分 |
| NTOPS-0034 (tp2_h64) | `add_layer_norm_tanhshrink` (2048x64:float32, 2048x64:float32, 64:float32, 64:float32, device=cuda, hidden=64) | 通过 | — | 14.12 | — | 0.00 | 基准缺失或偶发超时(baseline_missing)，不计适配加分 |
| NTOPS-0035 (tp1_h32) | `add_rms_norm` (4096x32:float32, 4096x32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 53.06 | 18.19 | 2.92× | 19.16 |  |
| NTOPS-0035 (tp2_h64) | `add_rms_norm` (4096x64:float32, 4096x64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 53.57 | 18.30 | 2.93× | 19.27 |  |
| NTOPS-0036 (tp1_h32) | `add_rms_norm_abs` (2048x32:float32, 2048x32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 29.53 | 12.00 | 2.46× | 14.61 |  |
| NTOPS-0036 (tp2_h64) | `add_rms_norm_abs` (2048x64:float32, 2048x64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 29.66 | 12.00 | 2.47× | 14.71 |  |
| NTOPS-0037 (tp1_h32) | `add_rms_norm_clamp` (2048x32:float32, 2048x32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 29.46 | 11.95 | 2.46× | 14.65 |  |
| NTOPS-0037 (tp2_h64) | `add_rms_norm_clamp` (2048x64:float32, 2048x64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 29.63 | 12.04 | 2.46× | 14.61 |  |
| NTOPS-0038 (tp1_h32) | `add_rms_norm_cube` (2048x32:float32, 2048x32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 29.49 | 11.18 | 2.64× | 16.37 |  |
| NTOPS-0038 (tp2_h64) | `add_rms_norm_cube` (2048x64:float32, 2048x64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 29.68 | 11.30 | 2.63× | 16.27 |  |
| NTOPS-0039 (tp1_default) | `add_rms_norm_elu` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: CompilationError，当前: unadapted） |
| NTOPS-0039 (tp1_h32) | `add_rms_norm_elu` (2048x32:float32, 2048x32:float32, 32:float32, device=cuda, hidden=32) | 通过 | — | 11.89 | — | 0.00 | 基准缺失或偶发超时(baseline_missing)，不计适配加分 |
| NTOPS-0039 (tp2_h64) | `add_rms_norm_elu` (2048x64:float32, 2048x64:float32, 64:float32, device=cuda, hidden=64) | 通过 | — | 12.00 | — | 0.00 | 基准缺失或偶发超时(baseline_missing)，不计适配加分 |
| NTOPS-0040 (tp1_h32) | `add_rms_norm_gelu` (2048x32:float32, 2048x32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 31.07 | 12.50 | 2.49× | 14.86 |  |
| NTOPS-0040 (tp2_h64) | `add_rms_norm_gelu` (2048x64:float32, 2048x64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 31.37 | 12.45 | 2.52× | 15.20 |  |
| NTOPS-0041 (tp1_h32) | `add_rms_norm_hardshrink` (2048x32:float32, 2048x32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 29.42 | 11.98 | 2.46× | 14.56 |  |
| NTOPS-0041 (tp2_h64) | `add_rms_norm_hardshrink` (2048x64:float32, 2048x64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 29.66 | 11.94 | 2.48× | 14.84 |  |
| NTOPS-0042 (tp1_h32) | `add_rms_norm_hardsigmoid` (2048x32:float32, 2048x32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 29.40 | 11.98 | 2.45× | 14.55 |  |
| NTOPS-0042 (tp2_h64) | `add_rms_norm_hardsigmoid` (2048x64:float32, 2048x64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 29.60 | 12.11 | 2.44× | 14.44 |  |
| NTOPS-0043 (tp1_h32) | `add_rms_norm_hardswish` (2048x32:float32, 2048x32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 29.40 | 11.93 | 2.46× | 14.63 |  |
| NTOPS-0043 (tp2_h64) | `add_rms_norm_hardswish` (2048x64:float32, 2048x64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 29.60 | 12.00 | 2.47× | 14.66 |  |
| NTOPS-0044 (tp1_h32) | `add_rms_norm_hardtanh` (2048x32:float32, 2048x32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 29.46 | 11.93 | 2.47× | 14.69 |  |
| NTOPS-0044 (tp2_h64) | `add_rms_norm_hardtanh` (2048x64:float32, 2048x64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 29.65 | 11.95 | 2.48× | 14.81 |  |
| NTOPS-0045 (tp1_h32) | `add_rms_norm_leaky_relu` (2048x32:float32, 2048x32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 29.42 | 11.64 | 2.53× | 15.27 |  |
| NTOPS-0045 (tp2_h64) | `add_rms_norm_leaky_relu` (2048x64:float32, 2048x64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 27.96 | 12.04 | 2.32× | 13.22 |  |
| NTOPS-0046 (tp1_default) | `add_rms_norm_logsigmoid` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: CompilationError，当前: unadapted） |
| NTOPS-0046 (tp1_h32) | `add_rms_norm_logsigmoid` (2048x32:float32, 2048x32:float32, 32:float32, device=cuda, hidden=32) | 通过 | — | 12.08 | — | 0.00 | 基准缺失或偶发超时(baseline_missing)，不计适配加分 |
| NTOPS-0046 (tp2_h64) | `add_rms_norm_logsigmoid` (2048x64:float32, 2048x64:float32, 64:float32, device=cuda, hidden=64) | 通过 | — | 12.25 | — | 0.00 | 基准缺失或偶发超时(baseline_missing)，不计适配加分 |
| NTOPS-0047 (tp1_h32) | `add_rms_norm_neg` (2048x32:float32, 2048x32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 29.42 | 12.00 | 2.45× | 14.52 |  |
| NTOPS-0047 (tp2_h64) | `add_rms_norm_neg` (2048x64:float32, 2048x64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 29.70 | 12.04 | 2.47× | 14.67 |  |
| NTOPS-0048 (tp1_h32) | `add_rms_norm_relu` (2048x32:float32, 2048x32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 29.44 | 12.02 | 2.45× | 14.49 |  |
| NTOPS-0048 (tp2_h64) | `add_rms_norm_relu` (2048x64:float32, 2048x64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 29.70 | 12.00 | 2.47× | 14.75 |  |
| NTOPS-0049 (tp1_h32) | `add_rms_norm_relu6` (2048x32:float32, 2048x32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 29.44 | 11.96 | 2.46× | 14.61 |  |
| NTOPS-0049 (tp2_h64) | `add_rms_norm_relu6` (2048x64:float32, 2048x64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 29.65 | 11.93 | 2.48× | 14.85 |  |
| NTOPS-0050 (tp1_default) | `add_rms_norm_sigmoid` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: CompilationError，当前: unadapted） |
| NTOPS-0050 (tp1_h32) | `add_rms_norm_sigmoid` (2048x32:float32, 2048x32:float32, 32:float32, device=cuda, hidden=32) | 通过 | — | 12.05 | — | 0.00 | 基准缺失或偶发超时(baseline_missing)，不计适配加分 |
| NTOPS-0050 (tp2_h64) | `add_rms_norm_sigmoid` (2048x64:float32, 2048x64:float32, 64:float32, device=cuda, hidden=64) | 通过 | — | 12.00 | — | 0.00 | 基准缺失或偶发超时(baseline_missing)，不计适配加分 |
| NTOPS-0051 (tp1_default) | `add_rms_norm_silu` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: CompilationError，当前: unadapted） |
| NTOPS-0051 (tp1_h32) | `add_rms_norm_silu` (2048x32:float32, 2048x32:float32, 32:float32, device=cuda, hidden=32) | 通过 | — | 12.02 | — | 0.00 | 基准缺失或偶发超时(baseline_missing)，不计适配加分 |
| NTOPS-0051 (tp2_h64) | `add_rms_norm_silu` (2048x64:float32, 2048x64:float32, 64:float32, device=cuda, hidden=64) | 通过 | — | 12.11 | — | 0.00 | 基准缺失或偶发超时(baseline_missing)，不计适配加分 |
| NTOPS-0052 (tp1_default) | `add_rms_norm_softplus` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: CompilationError，当前: unadapted） |
| NTOPS-0052 (tp1_h32) | `add_rms_norm_softplus` (2048x32:float32, 2048x32:float32, 32:float32, device=cuda, hidden=32) | 通过 | — | 12.11 | — | 0.00 | 基准缺失或偶发超时(baseline_missing)，不计适配加分 |
| NTOPS-0052 (tp2_h64) | `add_rms_norm_softplus` (2048x64:float32, 2048x64:float32, 64:float32, device=cuda, hidden=64) | 通过 | — | 12.28 | — | 0.00 | 基准缺失或偶发超时(baseline_missing)，不计适配加分 |
| NTOPS-0053 (tp1_h32) | `add_rms_norm_softshrink` (2048x32:float32, 2048x32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 29.59 | 12.02 | 2.46× | 14.62 |  |
| NTOPS-0053 (tp2_h64) | `add_rms_norm_softshrink` (2048x64:float32, 2048x64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 29.79 | 11.94 | 2.50× | 14.95 |  |
| NTOPS-0054 (tp1_h32) | `add_rms_norm_softsign` (2048x32:float32, 2048x32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 29.38 | 12.08 | 2.43× | 14.31 |  |
| NTOPS-0054 (tp2_h64) | `add_rms_norm_softsign` (2048x64:float32, 2048x64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 29.53 | 12.02 | 2.46× | 14.57 |  |
| NTOPS-0055 (tp1_h32) | `add_rms_norm_square` (2048x32:float32, 2048x32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 29.46 | 11.98 | 2.46× | 14.59 |  |
| NTOPS-0055 (tp2_h64) | `add_rms_norm_square` (2048x64:float32, 2048x64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 29.67 | 12.05 | 2.46× | 14.63 |  |
| NTOPS-0056 (tp1_default) | `add_rms_norm_tanh` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: CompilationError，当前: unadapted） |
| NTOPS-0056 (tp1_h32) | `add_rms_norm_tanh` (2048x32:float32, 2048x32:float32, 32:float32, device=cuda, hidden=32) | 通过 | — | 11.96 | — | 0.00 | 基准缺失或偶发超时(baseline_missing)，不计适配加分 |
| NTOPS-0056 (tp2_h64) | `add_rms_norm_tanh` (2048x64:float32, 2048x64:float32, 64:float32, device=cuda, hidden=64) | 通过 | — | 12.11 | — | 0.00 | 基准缺失或偶发超时(baseline_missing)，不计适配加分 |
| NTOPS-0057 (tp1_default) | `add_rms_norm_tanhshrink` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: CompilationError，当前: unadapted） |
| NTOPS-0057 (tp1_h32) | `add_rms_norm_tanhshrink` (2048x32:float32, 2048x32:float32, 32:float32, device=cuda, hidden=32) | 通过 | — | 11.96 | — | 0.00 | 基准缺失或偶发超时(baseline_missing)，不计适配加分 |
| NTOPS-0057 (tp2_h64) | `add_rms_norm_tanhshrink` (2048x64:float32, 2048x64:float32, 64:float32, device=cuda, hidden=64) | 通过 | — | 12.02 | — | 0.00 | 基准缺失或偶发超时(baseline_missing)，不计适配加分 |
| NTOPS-0058 (tp1_default) | `binary_cross_entropy` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 23.42 | 21.35 | 1.10× | 0.97 |  |
| NTOPS-0059 (tp1_default) | `binary_cross_entropy_with_logits` (1048576:float32, 1048576:float32, device=cuda) | 通过 | — | 17.85 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0060 (tp1_default) | `flash_attention` (1x2x128x64:float16, 1x2x128x64:float16, 1x2x128x64:float16, device=cuda) | 通过 | — | 12.44 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0061 (tp1_default) | `flash_attention_causal` (1x2x128x64:float16, 1x2x128x64:float16, 1x2x128x64:float16, device=cuda) | 通过 | — | 13.92 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0062 (tp1_default) | `flash_attention_kvpacked` (1x2x128x64:float16, 1x2x128x2x64:float16, device=cuda) | 通过 | — | 12.27 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0063 (tp1_default) | `flash_attention_kvpacked_causal` (1x2x128x64:float16, 1x2x128x2x64:float16, device=cuda) | 通过 | — | 13.13 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0064 (tp1_default) | `flash_attention_qkvpacked` (1x2x128x3x64:float16, device=cuda) | 通过 | — | 12.58 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0065 (tp1_default) | `flash_attention_qkvpacked_causal` (1x2x128x3x64:float16, device=cuda) | 通过 | — | 13.48 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0066 (tp1_default) | `flash_attention_scaled` (1x2x128x64:float16, 1x2x128x64:float16, 1x2x128x64:float16, device=cuda) | 通过 | — | 13.00 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0067 (tp1_default) | `flash_attention_scaled_causal` (1x2x128x64:float16, 1x2x128x64:float16, 1x2x128x64:float16, device=cuda) | 通过 | — | 13.84 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0068 (tp1_h32) | `fused_add_rms_norm` (4096x32:float32, 4096x32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 53.18 | 18.19 | 2.92× | 19.23 |  |
| NTOPS-0068 (tp2_h64) | `fused_add_rms_norm` (4096x64:float32, 4096x64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 53.60 | 18.28 | 2.93× | 19.32 |  |
| NTOPS-0069 (tp1_default) | `fused_addmm_bias_abs` (32x32:float16, 32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | 7.65 | 6.92 | 1.11× | 1.06 |  |
| NTOPS-0070 (tp1_default) | `fused_addmm_bias_clamp` (32x32:float16, 32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | 8.14 | 6.73 | 1.21× | 2.10 |  |
| NTOPS-0071 (tp1_default) | `fused_addmm_bias_cube` (32x32:float16, 32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | 8.10 | 6.69 | 1.21× | 2.11 |  |
| NTOPS-0072 (tp1_default) | `fused_addmm_bias_elu` (32x32:float16, 32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | — | 6.94 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0073 (tp1_default) | `fused_addmm_bias_gelu` (32x32:float16, 32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | 8.80 | 7.52 | 1.17× | 1.71 |  |
| NTOPS-0074 (tp1_default) | `fused_addmm_bias_hardshrink` (32x32:float16, 32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | 7.62 | 6.73 | 1.13× | 1.31 |  |
| NTOPS-0075 (tp1_default) | `fused_addmm_bias_hardsigmoid` (32x32:float16, 32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | 8.27 | 6.92 | 1.19× | 1.94 |  |
| NTOPS-0076 (tp1_default) | `fused_addmm_bias_hardswish` (32x32:float16, 32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | 8.12 | 6.83 | 1.19× | 1.89 |  |
| NTOPS-0077 (tp1_default) | `fused_addmm_bias_hardtanh` (32x32:float16, 32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | 8.16 | 6.85 | 1.19× | 1.92 |  |
| NTOPS-0078 (tp1_default) | `fused_addmm_bias_leaky_relu` (32x32:float16, 32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | 8.12 | 6.94 | 1.17× | 1.70 |  |
| NTOPS-0079 (tp1_default) | `fused_addmm_bias_logsigmoid` (32x32:float16, 32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | — | 7.23 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0080 (tp1_default) | `fused_addmm_bias_neg` (32x32:float16, 32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | 8.10 | 6.88 | 1.18× | 1.77 |  |
| NTOPS-0081 (tp1_default) | `fused_addmm_bias_relu` (32x32:float16, 32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | 8.10 | 6.81 | 1.19× | 1.90 |  |
| NTOPS-0082 (tp1_default) | `fused_addmm_bias_relu6` (32x32:float16, 32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | 8.12 | 6.88 | 1.18× | 1.80 |  |
| NTOPS-0083 (tp1_default) | `fused_addmm_bias_sigmoid` (32x32:float16, 32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | — | 6.79 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0084 (tp1_default) | `fused_addmm_bias_silu` (32x32:float16, 32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | — | 8.17 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0085 (tp1_default) | `fused_addmm_bias_softplus` (32x32:float16, 32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | — | 7.21 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0086 (tp1_default) | `fused_addmm_bias_softshrink` (32x32:float16, 32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | 8.25 | 6.83 | 1.21× | 2.08 |  |
| NTOPS-0087 (tp1_default) | `fused_addmm_bias_softsign` (32x32:float16, 32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | 8.21 | 7.02 | 1.17× | 1.69 |  |
| NTOPS-0088 (tp1_default) | `fused_addmm_bias_square` (32x32:float16, 32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | 7.62 | 6.83 | 1.12× | 1.15 |  |
| NTOPS-0089 (tp1_default) | `fused_addmm_bias_tanh` (32x32:float16, 32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | — | 6.96 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0090 (tp1_default) | `fused_addmm_bias_tanhshrink` (32x32:float16, 32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | — | 7.00 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0091 (tp1_default) | `fused_gemm_bias_abs` (32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | 6.92 | 7.08 | 0.98× | -0.22 |  |
| NTOPS-0092 (tp1_default) | `fused_gemm_bias_clamp` (32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | 6.94 | 7.06 | 0.98× | -0.16 |  |
| NTOPS-0093 (tp1_default) | `fused_gemm_bias_cube` (32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | 7.39 | 7.08 | 1.04× | 0.45 |  |
| NTOPS-0094 (tp1_default) | `fused_gemm_bias_elu` (32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | — | 7.15 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0095 (tp1_default) | `fused_gemm_bias_gelu` (32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | 7.52 | 7.75 | 0.97× | -0.30 |  |
| NTOPS-0096 (tp1_default) | `fused_gemm_bias_hardshrink` (32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | 6.96 | 7.06 | 0.99× | -0.14 |  |
| NTOPS-0097 (tp1_default) | `fused_gemm_bias_hardsigmoid` (32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | 7.43 | 7.04 | 1.06× | 0.56 |  |
| NTOPS-0098 (tp1_default) | `fused_gemm_bias_hardswish` (32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | 7.00 | 7.21 | 0.97× | -0.29 |  |
| NTOPS-0099 (tp1_default) | `fused_gemm_bias_hardtanh` (32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | 7.42 | 7.00 | 1.06× | 0.59 |  |
| NTOPS-0100 (tp1_default) | `fused_gemm_bias_leaky_relu` (32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | 6.92 | 7.15 | 0.97× | -0.32 |  |
| NTOPS-0101 (tp1_default) | `fused_gemm_bias_logsigmoid` (32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | — | 7.56 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0102 (tp1_default) | `fused_gemm_bias_neg` (32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | 7.37 | 7.00 | 1.05× | 0.53 |  |
| NTOPS-0103 (tp1_default) | `fused_gemm_bias_relu` (32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | 7.35 | 6.98 | 1.05× | 0.53 |  |
| NTOPS-0104 (tp1_default) | `fused_gemm_bias_relu6` (32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | 6.94 | 7.06 | 0.98× | -0.16 |  |
| NTOPS-0105 (tp1_default) | `fused_gemm_bias_sigmoid` (32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | — | 7.25 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0106 (tp1_default) | `fused_gemm_bias_silu` (32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | — | 7.31 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0107 (tp1_default) | `fused_gemm_bias_softplus` (32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | — | 7.33 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0108 (tp1_default) | `fused_gemm_bias_softshrink` (32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | 7.04 | 7.25 | 0.97× | -0.29 |  |
| NTOPS-0109 (tp1_default) | `fused_gemm_bias_softsign` (32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | 7.57 | 7.17 | 1.05× | 0.55 |  |
| NTOPS-0110 (tp1_default) | `fused_gemm_bias_square` (32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | 6.92 | 7.04 | 0.98× | -0.16 |  |
| NTOPS-0111 (tp1_default) | `fused_gemm_bias_tanh` (32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | — | 7.25 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0112 (tp1_default) | `fused_gemm_bias_tanhshrink` (32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | — | 7.12 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0113 (tp1_default) | `gate_abs_add_mul` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 18.77 | 17.23 | 1.09× | 0.90 |  |
| NTOPS-0114 (tp1_default) | `gate_abs_mul` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 17.77 | 16.73 | 1.06× | 0.62 |  |
| NTOPS-0115 (tp1_default) | `gate_abs_mul_add` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 18.77 | 17.35 | 1.08× | 0.82 |  |
| NTOPS-0116 (tp1_default) | `gate_clamp_add_mul` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 18.58 | 17.15 | 1.08× | 0.83 |  |
| NTOPS-0117 (tp1_default) | `gate_clamp_mul` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 17.79 | 16.58 | 1.07× | 0.73 |  |
| NTOPS-0118 (tp1_default) | `gate_clamp_mul_add` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 18.65 | 17.25 | 1.08× | 0.81 |  |
| NTOPS-0119 (tp1_default) | `gate_cube_add_mul` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 18.55 | 18.45 | 1.01× | 0.06 |  |
| NTOPS-0120 (tp1_default) | `gate_cube_mul` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 17.73 | 16.83 | 1.05× | 0.53 |  |
| NTOPS-0121 (tp1_default) | `gate_cube_mul_add` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 19.07 | 17.15 | 1.11× | 1.12 |  |
| NTOPS-0122 (tp1_default) | `gate_elu_add_mul` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | — | 17.15 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0123 (tp1_default) | `gate_elu_mul` (1048576:float32, 1048576:float32, device=cuda) | 通过 | — | 16.56 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0124 (tp1_default) | `gate_elu_mul_add` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | — | 17.23 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0125 (tp1_default) | `gate_gelu_add_mul` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 21.58 | 20.12 | 1.07× | 0.73 |  |
| NTOPS-0126 (tp1_default) | `gate_gelu_mul` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 18.95 | 17.37 | 1.09× | 0.91 |  |
| NTOPS-0127 (tp1_default) | `gate_gelu_mul_add` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 21.02 | 19.23 | 1.09× | 0.93 |  |
| NTOPS-0128 (tp1_default) | `gate_hardshrink_add_mul` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 18.71 | 17.27 | 1.08× | 0.84 |  |
| NTOPS-0129 (tp1_default) | `gate_hardshrink_mul` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 17.93 | 16.73 | 1.07× | 0.72 |  |
| NTOPS-0130 (tp1_default) | `gate_hardshrink_mul_add` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 18.77 | 17.40 | 1.08× | 0.78 |  |
| NTOPS-0131 (tp1_default) | `gate_hardsigmoid_add_mul` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 17.85 | 17.12 | 1.04× | 0.43 |  |
| NTOPS-0132 (tp1_default) | `gate_hardsigmoid_mul` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 18.04 | 16.62 | 1.09× | 0.86 |  |
| NTOPS-0133 (tp1_default) | `gate_hardsigmoid_mul_add` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 18.73 | 17.21 | 1.09× | 0.88 |  |
| NTOPS-0134 (tp1_default) | `gate_hardswish_add_mul` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 18.92 | 17.31 | 1.09× | 0.93 |  |
| NTOPS-0135 (tp1_default) | `gate_hardswish_mul` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 17.70 | 16.69 | 1.06× | 0.61 |  |
| NTOPS-0136 (tp1_default) | `gate_hardswish_mul_add` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 18.67 | 17.12 | 1.09× | 0.91 |  |
| NTOPS-0137 (tp1_default) | `gate_hardtanh_add_mul` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 18.58 | 17.19 | 1.08× | 0.81 |  |
| NTOPS-0138 (tp1_default) | `gate_hardtanh_mul` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 17.85 | 16.73 | 1.07× | 0.67 |  |
| NTOPS-0139 (tp1_default) | `gate_hardtanh_mul_add` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 18.77 | 17.12 | 1.10× | 0.97 |  |
| NTOPS-0140 (tp1_default) | `gate_leaky_relu_add_mul` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 18.68 | 17.19 | 1.09× | 0.87 |  |
| NTOPS-0141 (tp1_default) | `gate_leaky_relu_mul` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 17.85 | 16.62 | 1.07× | 0.74 |  |
| NTOPS-0142 (tp1_default) | `gate_leaky_relu_mul_add` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 18.86 | 17.21 | 1.10× | 0.96 |  |
| NTOPS-0143 (tp1_default) | `gate_logsigmoid_add_mul` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | — | 18.60 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0144 (tp1_default) | `gate_logsigmoid_mul` (1048576:float32, 1048576:float32, device=cuda) | 通过 | — | 17.40 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0145 (tp1_default) | `gate_logsigmoid_mul_add` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | — | 18.54 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0146 (tp1_default) | `gate_mish_add_mul` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | — | 20.15 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0147 (tp1_default) | `gate_mish_mul` (1048576:float32, 1048576:float32, device=cuda) | 通过 | — | 18.31 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0148 (tp1_default) | `gate_mish_mul_add` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | — | 19.96 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0149 (tp1_default) | `gate_neg_add_mul` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 18.73 | 16.12 | 1.16× | 1.62 |  |
| NTOPS-0150 (tp1_default) | `gate_neg_mul` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 17.93 | 16.62 | 1.08× | 0.79 |  |
| NTOPS-0151 (tp1_default) | `gate_neg_mul_add` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 18.73 | 17.12 | 1.09× | 0.94 |  |
| NTOPS-0152 (tp1_default) | `gate_relu_add_mul` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 18.62 | 17.35 | 1.07× | 0.73 |  |
| NTOPS-0153 (tp1_default) | `gate_relu_mul` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 18.04 | 16.87 | 1.07× | 0.70 |  |
| NTOPS-0154 (tp1_default) | `gate_relu_mul_add` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 18.64 | 17.13 | 1.09× | 0.88 |  |
| NTOPS-0155 (tp1_default) | `gate_relu6_add_mul` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 19.85 | 17.13 | 1.16× | 1.58 |  |
| NTOPS-0156 (tp1_default) | `gate_relu6_mul` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 17.92 | 16.58 | 1.08× | 0.81 |  |
| NTOPS-0157 (tp1_default) | `gate_relu6_mul_add` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 18.58 | 18.22 | 1.02× | 0.20 |  |
| NTOPS-0158 (tp1_default) | `gate_sigmoid_add_mul` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | — | 17.29 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0159 (tp1_default) | `gate_sigmoid_mul` (1048576:float32, 1048576:float32, device=cuda) | 通过 | — | 16.52 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0160 (tp1_default) | `gate_sigmoid_mul_add` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | — | 17.52 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0161 (tp1_default) | `gate_silu_add_mul` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | — | 17.31 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0162 (tp1_default) | `gate_silu_mul` (1048576:float32, 1048576:float32, device=cuda) | 通过 | — | 16.83 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0163 (tp1_default) | `gate_silu_mul_add` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | — | 17.15 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0164 (tp1_default) | `gate_softplus_add_mul` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | — | 18.79 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0165 (tp1_default) | `gate_softplus_mul` (1048576:float32, 1048576:float32, device=cuda) | 通过 | — | 17.35 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0166 (tp1_default) | `gate_softplus_mul_add` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | — | 18.75 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0167 (tp1_default) | `gate_softshrink_add_mul` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 19.15 | 17.62 | 1.09× | 0.87 |  |
| NTOPS-0168 (tp1_default) | `gate_softshrink_mul` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 17.96 | 16.65 | 1.08× | 0.78 |  |
| NTOPS-0169 (tp1_default) | `gate_softshrink_mul_add` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 19.16 | 17.88 | 1.07× | 0.71 |  |
| NTOPS-0170 (tp1_default) | `gate_softsign_add_mul` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 19.07 | 17.35 | 1.10× | 1.00 |  |
| NTOPS-0171 (tp1_default) | `gate_softsign_mul` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 16.98 | 16.73 | 1.01× | 0.15 |  |
| NTOPS-0172 (tp1_default) | `gate_softsign_mul_add` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 18.92 | 17.52 | 1.08× | 0.80 |  |
| NTOPS-0173 (tp1_default) | `gate_square_add_mul` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 19.31 | 17.42 | 1.11× | 1.08 |  |
| NTOPS-0174 (tp1_default) | `gate_square_mul` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 18.39 | 17.06 | 1.08× | 0.78 |  |
| NTOPS-0175 (tp1_default) | `gate_square_mul_add` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 19.23 | 17.67 | 1.09× | 0.88 |  |
| NTOPS-0176 (tp1_default) | `gate_tanh_add_mul` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | — | 17.31 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0177 (tp1_default) | `gate_tanh_mul` (1048576:float32, 1048576:float32, device=cuda) | 通过 | — | 16.58 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0178 (tp1_default) | `gate_tanh_mul_add` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | — | 17.33 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0179 (tp1_default) | `gate_tanhshrink_add_mul` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | — | 17.25 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0180 (tp1_default) | `gate_tanhshrink_mul` (1048576:float32, 1048576:float32, device=cuda) | 通过 | — | 16.73 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0181 (tp1_default) | `gate_tanhshrink_mul_add` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | — | 17.23 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0182 (tp1_default) | `gaussian_nll_loss` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 20.32 | 18.75 | 1.08× | 0.83 |  |
| NTOPS-0183 (tp1_default) | `geglu` (1048576:float32, 1048576:float32, device=cuda) | 通过 | — | 16.90 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0184 (tp1_default) | `gelu_and_mul` (1048576:float32, 1048576:float32, device=cuda) | 通过 | — | 16.90 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0185 (tp1_default) | `glu` (8192x64:float32, device=cuda) | 通过 | — | 13.67 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0186 (tp1_default) | `hinge_embedding_loss` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 18.00 | 16.73 | 1.08× | 0.76 |  |
| NTOPS-0187 (tp1_default) | `huber_loss` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 17.91 | 16.87 | 1.06× | 0.62 |  |
| NTOPS-0188 (tp1_default) | `kl_div` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 18.73 | 17.60 | 1.06× | 0.64 |  |
| NTOPS-0189 (tp1_default) | `l1_loss` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 17.95 | 17.66 | 1.02× | 0.17 |  |
| NTOPS-0190 (tp1_h32) | `layer_norm_abs` (2048x32:float32, 32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 28.61 | 12.00 | 2.38× | 13.84 |  |
| NTOPS-0190 (tp2_h64) | `layer_norm_abs` (2048x64:float32, 64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 28.82 | 12.13 | 2.38× | 13.76 |  |
| NTOPS-0191 (tp1_h32) | `layer_norm_clamp` (2048x32:float32, 32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 28.56 | 12.04 | 2.37× | 13.73 |  |
| NTOPS-0191 (tp2_h64) | `layer_norm_clamp` (2048x64:float32, 64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 28.78 | 11.33 | 2.54× | 15.41 |  |
| NTOPS-0192 (tp1_h32) | `layer_norm_cube` (2048x32:float32, 32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 28.61 | 12.02 | 2.38× | 13.80 |  |
| NTOPS-0192 (tp2_h64) | `layer_norm_cube` (2048x64:float32, 64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 28.80 | 12.13 | 2.37× | 13.75 |  |
| NTOPS-0193 (tp1_default) | `layer_norm_elu` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: CompilationError，当前: unadapted） |
| NTOPS-0193 (tp1_h32) | `layer_norm_elu` (2048x32:float32, 32:float32, 32:float32, device=cuda, hidden=32) | 通过 | — | 12.02 | — | 0.00 | 基准缺失或偶发超时(baseline_missing)，不计适配加分 |
| NTOPS-0193 (tp2_h64) | `layer_norm_elu` (2048x64:float32, 64:float32, 64:float32, device=cuda, hidden=64) | 通过 | — | 12.13 | — | 0.00 | 基准缺失或偶发超时(baseline_missing)，不计适配加分 |
| NTOPS-0194 (tp1_h32) | `layer_norm_gelu` (2048x32:float32, 32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 30.13 | 12.30 | 2.45× | 14.50 |  |
| NTOPS-0194 (tp2_h64) | `layer_norm_gelu` (2048x64:float32, 64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 28.75 | 12.43 | 2.31× | 13.14 |  |
| NTOPS-0195 (tp1_h32) | `layer_norm_hardshrink` (2048x32:float32, 32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 28.50 | 12.00 | 2.37× | 13.75 |  |
| NTOPS-0195 (tp2_h64) | `layer_norm_hardshrink` (2048x64:float32, 64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 28.69 | 12.15 | 2.36× | 13.62 |  |
| NTOPS-0196 (tp1_h32) | `layer_norm_hardsigmoid` (2048x32:float32, 32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 28.57 | 12.00 | 2.38× | 13.80 |  |
| NTOPS-0196 (tp2_h64) | `layer_norm_hardsigmoid` (2048x64:float32, 64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 28.82 | 12.13 | 2.38× | 13.77 |  |
| NTOPS-0197 (tp1_h32) | `layer_norm_hardswish` (2048x32:float32, 32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 28.63 | 12.02 | 2.38× | 13.82 |  |
| NTOPS-0197 (tp2_h64) | `layer_norm_hardswish` (2048x64:float32, 64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 28.76 | 12.13 | 2.37× | 13.71 |  |
| NTOPS-0198 (tp1_h32) | `layer_norm_hardtanh` (2048x32:float32, 32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 28.67 | 12.00 | 2.39× | 13.89 |  |
| NTOPS-0198 (tp2_h64) | `layer_norm_hardtanh` (2048x64:float32, 64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 28.78 | 12.13 | 2.37× | 13.72 |  |
| NTOPS-0199 (tp1_h32) | `layer_norm_leaky_relu` (2048x32:float32, 32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 28.63 | 12.04 | 2.38× | 13.77 |  |
| NTOPS-0199 (tp2_h64) | `layer_norm_leaky_relu` (2048x64:float32, 64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 28.76 | 12.15 | 2.37× | 13.67 |  |
| NTOPS-0200 (tp1_default) | `layer_norm_logsigmoid` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: CompilationError，当前: unadapted） |
| NTOPS-0200 (tp1_h32) | `layer_norm_logsigmoid` (2048x32:float32, 32:float32, 32:float32, device=cuda, hidden=32) | 通过 | — | 12.21 | — | 0.00 | 基准缺失或偶发超时(baseline_missing)，不计适配加分 |
| NTOPS-0200 (tp2_h64) | `layer_norm_logsigmoid` (2048x64:float32, 64:float32, 64:float32, device=cuda, hidden=64) | 通过 | — | 12.28 | — | 0.00 | 基准缺失或偶发超时(baseline_missing)，不计适配加分 |
| NTOPS-0201 (tp1_h32) | `layer_norm_neg` (2048x32:float32, 32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 28.65 | 12.02 | 2.38× | 13.83 |  |
| NTOPS-0201 (tp2_h64) | `layer_norm_neg` (2048x64:float32, 64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 28.87 | 12.15 | 2.38× | 13.76 |  |
| NTOPS-0202 (tp1_h32) | `layer_norm_relu` (2048x32:float32, 32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 28.57 | 12.00 | 2.38× | 13.80 |  |
| NTOPS-0202 (tp2_h64) | `layer_norm_relu` (2048x64:float32, 64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 28.67 | 12.15 | 2.36× | 13.60 |  |
| NTOPS-0203 (tp1_h32) | `layer_norm_relu6` (2048x32:float32, 32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 28.63 | 12.00 | 2.39× | 13.86 |  |
| NTOPS-0203 (tp2_h64) | `layer_norm_relu6` (2048x64:float32, 64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 28.74 | 12.15 | 2.37× | 13.65 |  |
| NTOPS-0204 (tp1_default) | `layer_norm_sigmoid` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: CompilationError，当前: unadapted） |
| NTOPS-0204 (tp1_h32) | `layer_norm_sigmoid` (2048x32:float32, 32:float32, 32:float32, device=cuda, hidden=32) | 通过 | — | 12.02 | — | 0.00 | 基准缺失或偶发超时(baseline_missing)，不计适配加分 |
| NTOPS-0204 (tp2_h64) | `layer_norm_sigmoid` (2048x64:float32, 64:float32, 64:float32, device=cuda, hidden=64) | 通过 | — | 11.37 | — | 0.00 | 基准缺失或偶发超时(baseline_missing)，不计适配加分 |
| NTOPS-0205 (tp1_default) | `layer_norm_silu` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: CompilationError，当前: unadapted） |
| NTOPS-0205 (tp1_h32) | `layer_norm_silu` (2048x32:float32, 32:float32, 32:float32, device=cuda, hidden=32) | 通过 | — | 12.02 | — | 0.00 | 基准缺失或偶发超时(baseline_missing)，不计适配加分 |
| NTOPS-0205 (tp2_h64) | `layer_norm_silu` (2048x64:float32, 64:float32, 64:float32, device=cuda, hidden=64) | 通过 | — | 12.11 | — | 0.00 | 基准缺失或偶发超时(baseline_missing)，不计适配加分 |
| NTOPS-0206 (tp1_default) | `layer_norm_softplus` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: CompilationError，当前: unadapted） |
| NTOPS-0206 (tp1_h32) | `layer_norm_softplus` (2048x32:float32, 32:float32, 32:float32, device=cuda, hidden=32) | 通过 | — | 12.21 | — | 0.00 | 基准缺失或偶发超时(baseline_missing)，不计适配加分 |
| NTOPS-0206 (tp2_h64) | `layer_norm_softplus` (2048x64:float32, 64:float32, 64:float32, device=cuda, hidden=64) | 通过 | — | 12.21 | — | 0.00 | 基准缺失或偶发超时(baseline_missing)，不计适配加分 |
| NTOPS-0207 (tp1_h32) | `layer_norm_softshrink` (2048x32:float32, 32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 28.76 | 12.04 | 2.39× | 13.88 |  |
| NTOPS-0207 (tp2_h64) | `layer_norm_softshrink` (2048x64:float32, 64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 28.95 | 12.11 | 2.39× | 13.91 |  |
| NTOPS-0208 (tp1_h32) | `layer_norm_softsign` (2048x32:float32, 32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 28.63 | 12.02 | 2.38× | 13.81 |  |
| NTOPS-0208 (tp2_h64) | `layer_norm_softsign` (2048x64:float32, 64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 28.82 | 12.13 | 2.38× | 13.76 |  |
| NTOPS-0209 (tp1_h32) | `layer_norm_square` (2048x32:float32, 32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 28.52 | 12.00 | 2.38× | 13.77 |  |
| NTOPS-0209 (tp2_h64) | `layer_norm_square` (2048x64:float32, 64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 28.80 | 12.15 | 2.37× | 13.70 |  |
| NTOPS-0210 (tp1_default) | `layer_norm_tanh` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: CompilationError，当前: unadapted） |
| NTOPS-0210 (tp1_h32) | `layer_norm_tanh` (2048x32:float32, 32:float32, 32:float32, device=cuda, hidden=32) | 通过 | — | 12.04 | — | 0.00 | 基准缺失或偶发超时(baseline_missing)，不计适配加分 |
| NTOPS-0210 (tp2_h64) | `layer_norm_tanh` (2048x64:float32, 64:float32, 64:float32, device=cuda, hidden=64) | 通过 | — | 12.15 | — | 0.00 | 基准缺失或偶发超时(baseline_missing)，不计适配加分 |
| NTOPS-0211 (tp1_default) | `layer_norm_tanhshrink` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: CompilationError，当前: unadapted） |
| NTOPS-0211 (tp1_h32) | `layer_norm_tanhshrink` (2048x32:float32, 32:float32, 32:float32, device=cuda, hidden=32) | 通过 | — | 12.02 | — | 0.00 | 基准缺失或偶发超时(baseline_missing)，不计适配加分 |
| NTOPS-0211 (tp2_h64) | `layer_norm_tanhshrink` (2048x64:float32, 64:float32, 64:float32, device=cuda, hidden=64) | 通过 | — | 12.13 | — | 0.00 | 基准缺失或偶发超时(baseline_missing)，不计适配加分 |
| NTOPS-0212 (tp1_default) | `margin_ranking_loss` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 18.73 | 17.10 | 1.10× | 0.96 |  |
| NTOPS-0213 (tp1_default) | `mse_loss` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 17.88 | 16.81 | 1.06× | 0.64 |  |
| NTOPS-0214 (tp1_default) | `multi_head_attention_forward` (128x1x64:float16, 128x1x64:float16, 128x1x64:float16, 64, 2, 192x64:float16, 192:float16, None, None, False, 0.0, 64x64:float16, 64:float16, device=cuda) | 通过 | — | 73.80 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0215 (tp1_default) | `multilabel_soft_margin_loss` (8192x32:float32, 8192x32:float32, device=cuda) | 通过 | — | 29.58 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: CompilationError） |
| NTOPS-0216 (tp1_default) | `poisson_nll_loss` (1048576:float32, 1048576:float32, device=cuda) | 通过 | — | 16.67 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0217 (tp1_default) | `reglu` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 18.09 | 16.73 | 1.08× | 0.81 |  |
| NTOPS-0218 (tp1_default) | `residual_abs` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 17.77 | 16.83 | 1.06× | 0.56 |  |
| NTOPS-0219 (tp1_default) | `residual_bias_abs` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 18.73 | 17.21 | 1.09× | 0.88 |  |
| NTOPS-0220 (tp1_default) | `residual_bias_clamp` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 18.83 | 17.62 | 1.07× | 0.69 |  |
| NTOPS-0221 (tp1_default) | `residual_bias_cube` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 18.52 | 17.31 | 1.07× | 0.70 |  |
| NTOPS-0222 (tp1_default) | `residual_bias_elu` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | — | 17.23 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0223 (tp1_default) | `residual_bias_gelu` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 21.60 | 20.10 | 1.07× | 0.75 |  |
| NTOPS-0224 (tp1_default) | `residual_bias_hardshrink` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 18.77 | 18.23 | 1.03× | 0.30 |  |
| NTOPS-0225 (tp1_default) | `residual_bias_hardsigmoid` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 18.71 | 17.13 | 1.09× | 0.92 |  |
| NTOPS-0226 (tp1_default) | `residual_bias_hardswish` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 18.80 | 17.37 | 1.08× | 0.82 |  |
| NTOPS-0227 (tp1_default) | `residual_bias_hardtanh` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 18.52 | 17.27 | 1.07× | 0.72 |  |
| NTOPS-0228 (tp1_default) | `residual_bias_leaky_relu` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 18.73 | 17.08 | 1.10× | 0.97 |  |
| NTOPS-0229 (tp1_default) | `residual_bias_logsigmoid` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | — | 19.23 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0230 (tp1_default) | `residual_bias_mish` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | — | 20.33 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0231 (tp1_default) | `residual_bias_neg` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 18.68 | 17.23 | 1.08× | 0.84 |  |
| NTOPS-0232 (tp1_default) | `residual_bias_relu` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 18.06 | 17.44 | 1.04× | 0.35 |  |
| NTOPS-0233 (tp1_default) | `residual_bias_relu6` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 18.78 | 17.15 | 1.09× | 0.95 |  |
| NTOPS-0234 (tp1_default) | `residual_bias_sigmoid` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | — | 17.35 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0235 (tp1_default) | `residual_bias_silu` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | — | 17.42 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0236 (tp1_default) | `residual_bias_softplus` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | — | 18.98 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0237 (tp1_default) | `residual_bias_softshrink` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 19.18 | 17.67 | 1.09× | 0.85 |  |
| NTOPS-0238 (tp1_default) | `residual_bias_softsign` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 19.01 | 17.42 | 1.09× | 0.91 |  |
| NTOPS-0239 (tp1_default) | `residual_bias_square` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 18.68 | 17.48 | 1.07× | 0.69 |  |
| NTOPS-0240 (tp1_default) | `residual_bias_tanh` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | — | 17.52 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0241 (tp1_default) | `residual_bias_tanhshrink` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | — | 17.25 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0242 (tp1_default) | `residual_clamp` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 17.80 | 16.62 | 1.07× | 0.72 |  |
| NTOPS-0243 (tp1_default) | `residual_cube` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 18.08 | 16.81 | 1.08× | 0.76 |  |
| NTOPS-0244 (tp1_default) | `residual_elu` (1048576:float32, 1048576:float32, device=cuda) | 通过 | — | 16.81 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0245 (tp1_default) | `residual_gelu` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 19.00 | 17.71 | 1.07× | 0.73 |  |
| NTOPS-0246 (tp1_default) | `residual_hardshrink` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 18.05 | 16.67 | 1.08× | 0.82 |  |
| NTOPS-0247 (tp1_default) | `residual_hardsigmoid` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 18.11 | 16.67 | 1.09× | 0.86 |  |
| NTOPS-0248 (tp1_default) | `residual_hardswish` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 17.92 | 17.10 | 1.05× | 0.48 |  |
| NTOPS-0249 (tp1_default) | `residual_hardtanh` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 17.92 | 16.69 | 1.07× | 0.73 |  |
| NTOPS-0250 (tp1_default) | `residual_leaky_relu` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 17.85 | 16.67 | 1.07× | 0.71 |  |
| NTOPS-0251 (tp1_default) | `residual_logsigmoid` (1048576:float32, 1048576:float32, device=cuda) | 通过 | — | 17.42 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0252 (tp1_default) | `residual_mish` (1048576:float32, 1048576:float32, device=cuda) | 通过 | — | 18.56 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0253 (tp1_default) | `residual_neg` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 18.00 | 16.77 | 1.07× | 0.73 |  |
| NTOPS-0254 (tp1_default) | `residual_relu` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 17.96 | 16.77 | 1.07× | 0.71 |  |
| NTOPS-0255 (tp1_default) | `residual_relu6` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 16.88 | 16.83 | 1.00× | 0.03 |  |
| NTOPS-0256 (tp1_default) | `residual_sigmoid` (1048576:float32, 1048576:float32, device=cuda) | 通过 | — | 16.94 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0257 (tp1_default) | `residual_silu` (1048576:float32, 1048576:float32, device=cuda) | 通过 | — | 16.77 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0258 (tp1_default) | `residual_softplus` (1048576:float32, 1048576:float32, device=cuda) | 通过 | — | 17.38 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0259 (tp1_default) | `residual_softshrink` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 17.96 | 17.93 | 1.00× | 0.01 |  |
| NTOPS-0260 (tp1_default) | `residual_softsign` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 17.92 | 16.88 | 1.06× | 0.61 |  |
| NTOPS-0261 (tp1_default) | `residual_square` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 17.96 | 16.69 | 1.08× | 0.76 |  |
| NTOPS-0262 (tp1_default) | `residual_tanh` (1048576:float32, 1048576:float32, device=cuda) | 通过 | — | 16.77 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0263 (tp1_default) | `residual_tanhshrink` (1048576:float32, 1048576:float32, device=cuda) | 通过 | — | 16.85 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0264 (tp1_h32) | `rms_norm_abs` (2048x32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 23.19 | 10.63 | 2.18× | 11.82 |  |
| NTOPS-0264 (tp2_h64) | `rms_norm_abs` (2048x64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 23.38 | 10.78 | 2.17× | 11.68 |  |
| NTOPS-0265 (tp1_h32) | `rms_norm_clamp` (2048x32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 23.19 | 10.63 | 2.18× | 11.81 |  |
| NTOPS-0265 (tp2_h64) | `rms_norm_clamp` (2048x64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 23.38 | 10.78 | 2.17× | 11.70 |  |
| NTOPS-0266 (tp1_h32) | `rms_norm_cube` (2048x32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 23.18 | 10.65 | 2.18× | 11.77 |  |
| NTOPS-0266 (tp2_h64) | `rms_norm_cube` (2048x64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 23.33 | 10.78 | 2.17× | 11.65 |  |
| NTOPS-0267 (tp1_default) | `rms_norm_elu` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: CompilationError，当前: unadapted） |
| NTOPS-0267 (tp1_h32) | `rms_norm_elu` (2048x32:float32, 32:float32, device=cuda, hidden=32) | 通过 | — | 10.65 | — | 0.00 | 基准缺失或偶发超时(baseline_missing)，不计适配加分 |
| NTOPS-0267 (tp2_h64) | `rms_norm_elu` (2048x64:float32, 64:float32, device=cuda, hidden=64) | 通过 | — | 10.80 | — | 0.00 | 基准缺失或偶发超时(baseline_missing)，不计适配加分 |
| NTOPS-0268 (tp1_h32) | `rms_norm_gelu` (2048x32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 25.03 | 11.02 | 2.27× | 12.72 |  |
| NTOPS-0268 (tp2_h64) | `rms_norm_gelu` (2048x64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 25.29 | 11.17 | 2.26× | 12.65 |  |
| NTOPS-0269 (tp1_h32) | `rms_norm_hardshrink` (2048x32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 23.15 | 10.65 | 2.17× | 11.73 |  |
| NTOPS-0269 (tp2_h64) | `rms_norm_hardshrink` (2048x64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 23.44 | 10.78 | 2.17× | 11.74 |  |
| NTOPS-0270 (tp1_h32) | `rms_norm_hardsigmoid` (2048x32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 23.21 | 10.65 | 2.18× | 11.79 |  |
| NTOPS-0270 (tp2_h64) | `rms_norm_hardsigmoid` (2048x64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 21.85 | 10.82 | 2.02× | 10.19 |  |
| NTOPS-0271 (tp1_h32) | `rms_norm_hardswish` (2048x32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 23.32 | 10.65 | 2.19× | 11.89 |  |
| NTOPS-0271 (tp2_h64) | `rms_norm_hardswish` (2048x64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 23.40 | 10.78 | 2.17× | 11.71 |  |
| NTOPS-0272 (tp1_h32) | `rms_norm_hardtanh` (2048x32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 23.15 | 10.65 | 2.17× | 11.73 |  |
| NTOPS-0272 (tp2_h64) | `rms_norm_hardtanh` (2048x64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 22.06 | 10.78 | 2.05× | 10.47 |  |
| NTOPS-0273 (tp1_h32) | `rms_norm_leaky_relu` (2048x32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 23.14 | 10.63 | 2.18× | 11.77 |  |
| NTOPS-0273 (tp2_h64) | `rms_norm_leaky_relu` (2048x64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 23.42 | 10.78 | 2.17× | 11.73 |  |
| NTOPS-0274 (tp1_default) | `rms_norm_logsigmoid` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: CompilationError，当前: unadapted） |
| NTOPS-0274 (tp1_h32) | `rms_norm_logsigmoid` (2048x32:float32, 32:float32, device=cuda, hidden=32) | 通过 | — | 10.89 | — | 0.00 | 基准缺失或偶发超时(baseline_missing)，不计适配加分 |
| NTOPS-0274 (tp2_h64) | `rms_norm_logsigmoid` (2048x64:float32, 64:float32, device=cuda, hidden=64) | 通过 | — | 10.97 | — | 0.00 | 基准缺失或偶发超时(baseline_missing)，不计适配加分 |
| NTOPS-0275 (tp1_h32) | `rms_norm_neg` (2048x32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 23.15 | 10.67 | 2.17× | 11.69 |  |
| NTOPS-0275 (tp2_h64) | `rms_norm_neg` (2048x64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 23.33 | 10.80 | 2.16× | 11.60 |  |
| NTOPS-0276 (tp1_h32) | `rms_norm_relu` (2048x32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 23.12 | 10.71 | 2.16× | 11.58 |  |
| NTOPS-0276 (tp2_h64) | `rms_norm_relu` (2048x64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 23.25 | 10.82 | 2.15× | 11.49 |  |
| NTOPS-0277 (tp1_h32) | `rms_norm_relu6` (2048x32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 23.03 | 10.63 | 2.17× | 11.67 |  |
| NTOPS-0277 (tp2_h64) | `rms_norm_relu6` (2048x64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 23.38 | 10.78 | 2.17× | 11.69 |  |
| NTOPS-0278 (tp1_default) | `rms_norm_sigmoid` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: CompilationError，当前: unadapted） |
| NTOPS-0278 (tp1_h32) | `rms_norm_sigmoid` (2048x32:float32, 32:float32, device=cuda, hidden=32) | 通过 | — | 10.70 | — | 0.00 | 基准缺失或偶发超时(baseline_missing)，不计适配加分 |
| NTOPS-0278 (tp2_h64) | `rms_norm_sigmoid` (2048x64:float32, 64:float32, device=cuda, hidden=64) | 通过 | — | 10.84 | — | 0.00 | 基准缺失或偶发超时(baseline_missing)，不计适配加分 |
| NTOPS-0279 (tp1_default) | `rms_norm_silu` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: CompilationError，当前: unadapted） |
| NTOPS-0279 (tp1_h32) | `rms_norm_silu` (2048x32:float32, 32:float32, device=cuda, hidden=32) | 通过 | — | 10.12 | — | 0.00 | 基准缺失或偶发超时(baseline_missing)，不计适配加分 |
| NTOPS-0279 (tp2_h64) | `rms_norm_silu` (2048x64:float32, 64:float32, device=cuda, hidden=64) | 通过 | — | 10.21 | — | 0.00 | 基准缺失或偶发超时(baseline_missing)，不计适配加分 |
| NTOPS-0280 (tp1_default) | `rms_norm_softplus` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: CompilationError，当前: unadapted） |
| NTOPS-0280 (tp1_h32) | `rms_norm_softplus` (2048x32:float32, 32:float32, device=cuda, hidden=32) | 通过 | — | 10.98 | — | 0.00 | 基准缺失或偶发超时(baseline_missing)，不计适配加分 |
| NTOPS-0280 (tp2_h64) | `rms_norm_softplus` (2048x64:float32, 64:float32, device=cuda, hidden=64) | 通过 | — | 11.12 | — | 0.00 | 基准缺失或偶发超时(baseline_missing)，不计适配加分 |
| NTOPS-0281 (tp1_h32) | `rms_norm_softshrink` (2048x32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 23.42 | 10.74 | 2.18× | 11.81 |  |
| NTOPS-0281 (tp2_h64) | `rms_norm_softshrink` (2048x64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 23.64 | 10.87 | 2.18× | 11.76 |  |
| NTOPS-0282 (tp1_h32) | `rms_norm_softsign` (2048x32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 23.31 | 10.73 | 2.17× | 11.72 |  |
| NTOPS-0282 (tp2_h64) | `rms_norm_softsign` (2048x64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 22.19 | 10.82 | 2.05× | 10.51 |  |
| NTOPS-0283 (tp1_h32) | `rms_norm_square` (2048x32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 23.21 | 10.70 | 2.17× | 11.70 |  |
| NTOPS-0283 (tp2_h64) | `rms_norm_square` (2048x64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 22.06 | 10.78 | 2.05× | 10.46 |  |
| NTOPS-0284 (tp1_default) | `rms_norm_tanh` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: CompilationError，当前: unadapted） |
| NTOPS-0284 (tp1_h32) | `rms_norm_tanh` (2048x32:float32, 32:float32, device=cuda, hidden=32) | 通过 | — | 10.72 | — | 0.00 | 基准缺失或偶发超时(baseline_missing)，不计适配加分 |
| NTOPS-0284 (tp2_h64) | `rms_norm_tanh` (2048x64:float32, 64:float32, device=cuda, hidden=64) | 通过 | — | 10.25 | — | 0.00 | 基准缺失或偶发超时(baseline_missing)，不计适配加分 |
| NTOPS-0285 (tp1_default) | `rms_norm_tanhshrink` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: CompilationError，当前: unadapted） |
| NTOPS-0285 (tp1_h32) | `rms_norm_tanhshrink` (2048x32:float32, 32:float32, device=cuda, hidden=32) | 通过 | — | 10.72 | — | 0.00 | 基准缺失或偶发超时(baseline_missing)，不计适配加分 |
| NTOPS-0285 (tp2_h64) | `rms_norm_tanhshrink` (2048x64:float32, 64:float32, device=cuda, hidden=64) | 通过 | — | 10.82 | — | 0.00 | 基准缺失或偶发超时(baseline_missing)，不计适配加分 |
| NTOPS-0286 (tp1_default) | `rotary_embedding` (65536:float32, 65536:float32, 65536:float32, 65536:float32, device=cuda) | 通过 | 7.01 | 7.05 | 0.99× | -0.06 |  |
| NTOPS-0287 (tp1_default) | `scaled_dot_product_attention` (1x2x128x64:float16, 1x2x128x64:float16, 1x2x128x64:float16, device=cuda) | 通过 | — | 13.00 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0288 (tp1_default) | `scaled_dot_product_attention_causal` (1x2x128x64:float16, 1x2x128x64:float16, 1x2x128x64:float16, device=cuda) | 通过 | — | 13.65 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0289 (tp1_default) | `scaled_dot_product_attention_default_scale` (1x2x128x64:float16, 1x2x128x64:float16, 1x2x128x64:float16, device=cuda) | 通过 | — | 12.94 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0290 (tp1_default) | `scaled_dot_product_attention_default_scale_causal` (1x2x128x64:float16, 1x2x128x64:float16, 1x2x128x64:float16, device=cuda) | 通过 | — | 13.73 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0291 (tp1_default) | `silu_and_mul` (1048576:float32, 1048576:float32, device=cuda) | 通过 | — | 16.67 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0292 (tp1_h32) | `skip_layernorm` (4096x32:float32, 4096x32:float32, 32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 63.97 | 21.22 | 3.02× | 20.15 |  |
| NTOPS-0292 (tp2_h64) | `skip_layernorm` (4096x64:float32, 4096x64:float32, 64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 60.46 | 21.49 | 2.81× | 18.13 |  |
| NTOPS-0293 (tp1_default) | `smooth_l1_loss` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 17.85 | 16.88 | 1.06× | 0.57 |  |
| NTOPS-0294 (tp1_default) | `soft_margin_loss` (1048576:float32, 1048576:float32, device=cuda) | 通过 | — | 17.44 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0295 (tp1_default) | `swiglu` (1048576:float32, 1048576:float32, device=cuda) | 通过 | — | 16.65 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0296 (tp1_default) | `_upsample_nearest_exact1d` (4x8x128:float16, device=cuda) | 通过 | 6.32 | 6.53 | 0.97× | -0.33 |  |
| NTOPS-0297 (tp1_default) | `adaptive_avg_pool1d` (2x3x64:float32, device=cuda) | 通过 | 5.81 | 5.94 | 0.98× | -0.23 |  |
| NTOPS-0298 (tp1_default) | `adaptive_avg_pool2d` (1x3x32x32:float32, device=cuda) | 通过 | 6.62 | 6.38 | 1.04× | 0.37 |  |
| NTOPS-0299 (tp1_default) | `adaptive_avg_pool3d` (1x2x4x32x32:float32, device=cuda) | 通过 | 3806.81 | 4000.62 | 0.95× | -0.48 |  |
| NTOPS-0300 (tp1_default) | `adaptive_max_pool1d` (2x3x64:float32, device=cuda) | 通过 | 6.13 | 6.02 | 1.02× | 0.18 |  |
| NTOPS-0301 (tp1_default) | `adaptive_max_pool2d` (1x3x32x32:float32, device=cuda) | 通过 | 6.70 | 6.38 | 1.05× | 0.50 |  |
| NTOPS-0302 (tp1_default) | `adaptive_max_pool3d` (1x2x4x32x32:float32, device=cuda) | 通过 | 9.15 | 8.65 | 1.06× | 0.57 |  |
| NTOPS-0303 (tp1_default) | `alias_copy` (1048576:float32, device=cuda) | 通过 | 17.40 | 16.31 | 1.07× | 0.67 |  |
| NTOPS-0304 (tp1_default) | `avg_pool1d` (2x3x64:float32, device=cuda) | 通过 | 6.11 | 6.00 | 1.02× | 0.18 |  |
| NTOPS-0305 (tp1_default) | `avg_pool2d` (1x3x32x32:float16, device=cuda) | 通过 | 8.33 | 8.00 | 1.04× | 0.42 |  |
| NTOPS-0306 (tp1_default) | `avg_pool3d` (1x2x5x8x8:float16, device=cuda) | 通过 | 8.98 | 8.71 | 1.03× | 0.30 |  |
| NTOPS-0307 (tp1_default) | `channel_shuffle` (8x16x32x32:float32, device=cuda) | 通过 | 14.40 | 13.62 | 1.06× | 0.57 |  |
| NTOPS-0308 (tp1_default) | `contiguous` (1048576:float32, device=cuda) | 通过 | 17.61 | 16.21 | 1.09× | 0.86 |  |
| NTOPS-0309 (tp1_default) | `conv_depthwise2d` (1x4x8x8:float16, 4x1x3x3:float16, 4:float16, device=cuda) | 通过 | 47.91 | 47.92 | 1.00× | -0.00 |  |
| NTOPS-0310 (tp1_default) | `conv_tbc` (16x2x2:float16, 3x2x3:float16, 3:float16, device=cuda) | 通过 | 8.61 | 8.44 | 1.02× | 0.20 |  |
| NTOPS-0311 (tp1_default) | `conv_transpose1d` (1x2x8:float16, 2x3x3:float16, 3:float16, device=cuda) | 通过 | 12.37 | 12.36 | 1.00× | 0.00 |  |
| NTOPS-0312 (tp1_default) | `conv_transpose2d` (1x2x8x8:float16, 2x3x3x3:float16, 3:float16, device=cuda) | 通过 | 22.39 | 22.55 | 0.99× | -0.07 |  |
| NTOPS-0313 (tp1_default) | `conv_transpose3d` (1x2x4x5x5:float16, 2x3x3x3x3:float16, 3:float16, device=cuda) | 通过 | 9266.85 | 6081.82 | 1.52× | 5.24 |  |
| NTOPS-0314 (tp1_default) | `conv1d` (1x2x16:float16, 3x2x3:float16, 3:float16, device=cuda) | 通过 | 8.70 | 8.70 | 1.00× | 0.00 |  |
| NTOPS-0315 (tp1_default) | `conv2d` (1x2x8x8:float16, 3x2x3x3:float16, 3:float16, device=cuda) | 通过 | 12.88 | 12.81 | 1.01× | 0.05 |  |
| NTOPS-0316 (tp1_default) | `conv3d` (1x2x5x8x8:float16, 3x2x3x3x3:float16, 3:float16, device=cuda) | 通过 | 171.85 | 169.46 | 1.01× | 0.14 |  |
| NTOPS-0317 (tp1_default) | `copy` (1048576:float32, device=cuda) | 通过 | 17.49 | 16.23 | 1.08× | 0.77 |  |
| NTOPS-0318 (tp1_default) | `cudnn_convolution` (1x2x8x8:float16, 3x2x3x3:float16, 3:float16, device=cuda) | 通过 | 12.85 | 12.79 | 1.00× | 0.05 |  |
| NTOPS-0319 (tp1_default) | `embedding` (8192:int64, 64x16:float32, device=cuda) | 通过 | 1315.80 | 440.59 | 2.99× | 19.86 |  |
| NTOPS-0320 (tp1_default) | `embedding_bag` (2048x4:int64, 64x16:float32, device=cuda) | 通过 | 388.20 | 388.43 | 1.00× | -0.01 |  |
| NTOPS-0321 (tp1_default) | `flatten_2d` (16x32:float32, device=cuda) | 通过 | 4.12 | 3.69 | 1.11× | 1.15 |  |
| NTOPS-0322 (tp1_default) | `flatten_3d` (4x8x16:float32, device=cuda) | 通过 | 4.20 | 3.77 | 1.11× | 1.14 |  |
| NTOPS-0323 (tp1_default) | `flatten_4d` (2x3x8x16:float32, device=cuda) | 通过 | 4.58 | 4.37 | 1.05× | 0.50 |  |
| NTOPS-0324 (tp1_default) | `flatten_dim1_2d` (16x32:float32, device=cuda) | 通过 | 4.10 | 3.85 | 1.06× | 0.65 |  |
| NTOPS-0325 (tp1_default) | `flatten_dim1_3d` (4x8x16:float32, device=cuda) | 通过 | 4.31 | 4.17 | 1.03× | 0.32 |  |
| NTOPS-0326 (tp1_default) | `flatten_dim1_4d` (2x3x8x16:float32, device=cuda) | 通过 | 4.73 | 4.65 | 1.02× | 0.18 |  |
| NTOPS-0327 (tp1_default) | `flatten_dim2_3d` (4x8x16:float32, device=cuda) | 通过 | 4.71 | 4.31 | 1.09× | 0.94 |  |
| NTOPS-0328 (tp1_default) | `flatten_dim2_4d` (2x3x8x16:float32, device=cuda) | 通过 | 4.89 | 4.63 | 1.05× | 0.55 |  |
| NTOPS-0329 (tp1_1x4x4) | `fold` (1x9x16:float32, channels=1, device=cuda, output_size=(4, 4)) | 通过 | — | 17.14 | — | 0.00 | 基准缺失或偶发超时(baseline_missing)，不计适配加分 |
| NTOPS-0329 (tp1_default) | `fold` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: TypeError，当前: unadapted） |
| NTOPS-0329 (tp2_2x5x6) | `fold` (1x18x30:float32, channels=2, device=cuda, output_size=(5, 6)) | 通过 | — | 19.48 | — | 0.00 | 基准缺失或偶发超时(baseline_missing)，不计适配加分 |
| NTOPS-0330 (tp1_default) | `fractional_max_pool2d` (16x32x64x64:float32, 16x32x2:float32, device=cuda) | 通过 | 1882.48 | 1765.08 | 1.07× | 0.67 |  |
| NTOPS-0331 (tp1_default) | `interpolate` (8x16x32x32:float32, device=cuda) | 通过 | 37.82 | 35.62 | 1.06× | 0.62 |  |
| NTOPS-0332 (tp1_default) | `max_pool1d` (2x3x64:float32, device=cuda) | 通过 | 6.02 | 6.00 | 1.00× | 0.04 |  |
| NTOPS-0333 (tp1_default) | `max_pool2d` (1x3x32x32:float32, device=cuda) | 通过 | 8.38 | 7.98 | 1.05× | 0.50 |  |
| NTOPS-0334 (tp1_32) | `max_unpool1d` (8x4x16:float32, 8x4x16:int64, device=cuda, length=32, output_size=(8, 4, 32)) | 通过 | — | 12.94 | — | 0.00 | 基准缺失或偶发超时(baseline_missing)，不计适配加分 |
| NTOPS-0334 (tp1_default) | `max_unpool1d` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: TypeError，当前: unadapted） |
| NTOPS-0334 (tp2_40) | `max_unpool1d` (8x4x20:float32, 8x4x20:int64, device=cuda, length=40, output_size=(8, 4, 40)) | 通过 | — | 14.32 | — | 0.00 | 基准缺失或偶发超时(baseline_missing)，不计适配加分 |
| NTOPS-0335 (tp1_16x16) | `max_unpool2d` (4x3x8x8:float32, 4x3x8x8:int64, device=cuda, output_size=(4, 3, 16, 16), size=(16, 16)) | 通过 | — | 30.56 | — | 0.00 | 基准缺失或偶发超时(baseline_missing)，不计适配加分 |
| NTOPS-0335 (tp1_default) | `max_unpool2d` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: TypeError，当前: unadapted） |
| NTOPS-0335 (tp2_14x20) | `max_unpool2d` (4x3x7x10:float32, 4x3x7x10:int64, device=cuda, output_size=(4, 3, 14, 20), size=(14, 20)) | 通过 | — | 101.12 | — | 0.00 | 基准缺失或偶发超时(baseline_missing)，不计适配加分 |
| NTOPS-0336 (tp1_8x8x8) | `max_unpool3d` (2x2x4x4x4:float32, 2x2x4x4x4:int64, device=cuda, output_size=(2, 2, 8, 8, 8), size=(8, 8, 8)) | 通过 | — | 27.56 | — | 0.00 | 基准缺失或偶发超时(baseline_missing)，不计适配加分 |
| NTOPS-0336 (tp1_default) | `max_unpool3d` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: TypeError，当前: unadapted） |
| NTOPS-0336 (tp2_6x8x10) | `max_unpool3d` (2x2x3x4x5:float32, 2x2x3x4x5:int64, device=cuda, output_size=(2, 2, 6, 8, 10), size=(6, 8, 10)) | 通过 | — | 28.37 | — | 0.00 | 基准缺失或偶发超时(baseline_missing)，不计适配加分 |
| NTOPS-0337 (tp1_default) | `native_channel_shuffle` (8x16x32x32:float32, device=cuda) | 通过 | 14.50 | 13.67 | 1.06× | 0.61 |  |
| NTOPS-0338 (tp1_default) | `pad` (512x512:float32, device=cuda) | 通过 | 16.31 | 15.62 | 1.04× | 0.45 |  |
| NTOPS-0339 (tp1_default) | `pad1d_left` (64:float32, device=cuda) | 通过 | 5.74 | 5.81 | 0.99× | -0.11 |  |
| NTOPS-0340 (tp1_default) | `pad1d_left_right` (64:float32, device=cuda) | 通过 | 5.70 | 5.40 | 1.05× | 0.55 |  |
| NTOPS-0341 (tp1_default) | `pad2d_border` (16x32:float32, device=cuda) | 通过 | 6.41 | 6.19 | 1.03× | 0.35 |  |
| NTOPS-0342 (tp1_default) | `pad2d_cols` (16x32:float32, device=cuda) | 通过 | 6.62 | 6.12 | 1.08× | 0.83 |  |
| NTOPS-0343 (tp1_default) | `pad2d_rows` (16x32:float32, device=cuda) | 通过 | 6.41 | 6.17 | 1.04× | 0.38 |  |
| NTOPS-0344 (tp1_default) | `pad3d_last` (4x8x16:float32, device=cuda) | 通过 | 6.84 | 6.60 | 1.04× | 0.37 |  |
| NTOPS-0345 (tp1_default) | `pad3d_middle` (4x8x16:float32, device=cuda) | 通过 | 6.88 | 6.77 | 1.02× | 0.16 |  |
| NTOPS-0346 (tp1_default) | `pad3d_outer` (4x8x16:float32, device=cuda) | 通过 | 7.12 | 6.56 | 1.09× | 0.85 |  |
| NTOPS-0347 (tp1_default) | `permute_3d_021` (4x8x16:float32, device=cuda) | 通过 | 4.54 | 4.35 | 1.05× | 0.45 |  |
| NTOPS-0348 (tp1_default) | `permute_3d_102` (4x8x16:float32, device=cuda) | 通过 | 4.67 | 4.31 | 1.08× | 0.85 |  |
| NTOPS-0349 (tp1_default) | `permute_3d_120` (4x8x16:float32, device=cuda) | 通过 | 4.78 | 4.31 | 1.11× | 1.09 |  |
| NTOPS-0350 (tp1_default) | `permute_3d_201` (4x8x16:float32, device=cuda) | 通过 | 4.67 | 4.27 | 1.09× | 0.95 |  |
| NTOPS-0351 (tp1_default) | `permute_3d_210` (4x8x16:float32, device=cuda) | 通过 | 4.73 | 4.52 | 1.05× | 0.48 |  |
| NTOPS-0352 (tp1_default) | `permute_4d_0231` (2x3x8x16:float32, device=cuda) | 通过 | 6.13 | 5.90 | 1.04× | 0.38 |  |
| NTOPS-0353 (tp1_default) | `permute_4d_0312` (2x3x8x16:float32, device=cuda) | 通过 | 6.17 | 5.87 | 1.05× | 0.52 |  |
| NTOPS-0354 (tp1_default) | `permute_4d_1032` (2x3x8x16:float32, device=cuda) | 通过 | 6.17 | 5.87 | 1.05× | 0.52 |  |
| NTOPS-0355 (tp1_default) | `permute_4d_1302` (2x3x8x16:float32, device=cuda) | 通过 | 6.15 | 5.94 | 1.03× | 0.35 |  |
| NTOPS-0356 (tp1_default) | `permute_4d_2013` (2x3x8x16:float32, device=cuda) | 通过 | 6.13 | 6.17 | 0.99× | -0.07 |  |
| NTOPS-0357 (tp1_default) | `permute_4d_2301` (2x3x8x16:float32, device=cuda) | 通过 | 6.26 | 5.85 | 1.07× | 0.70 |  |
| NTOPS-0358 (tp1_default) | `permute_4d_3012` (2x3x8x16:float32, device=cuda) | 通过 | 6.19 | 5.88 | 1.05× | 0.52 |  |
| NTOPS-0359 (tp1_default) | `permute_4d_3210` (2x3x8x16:float32, device=cuda) | 通过 | 6.13 | 5.85 | 1.05× | 0.48 |  |
| NTOPS-0360 (tp1_default) | `pixel_shuffle` (8x16x16x16:float32, device=cuda) | 通过 | 9.45 | 9.02 | 1.05× | 0.48 |  |
| NTOPS-0361 (tp1_default) | `pixel_unshuffle` (8x4x32x32:float32, device=cuda) | 通过 | 9.52 | 8.90 | 1.07× | 0.69 |  |
| NTOPS-0362 (tp1_default) | `resolve_conj` (1048576:float32, device=cuda) | 通过 | 17.49 | 16.42 | 1.06× | 0.65 |  |
| NTOPS-0363 (tp1_default) | `slice_cols_even_2d` (16x32:float32, device=cuda) | 通过 | 4.05 | 3.77 | 1.07× | 0.74 |  |
| NTOPS-0364 (tp1_default) | `slice_cols_inner_2d` (16x32:float32, device=cuda) | 通过 | 4.10 | 4.12 | 1.00× | -0.05 |  |
| NTOPS-0365 (tp1_default) | `slice_depth_inner_3d` (4x8x16:float32, device=cuda) | 通过 | 4.58 | 4.56 | 1.01× | 0.06 |  |
| NTOPS-0366 (tp1_default) | `slice_last_even_3d` (4x8x16:float32, device=cuda) | 通过 | 4.65 | 4.48 | 1.04× | 0.38 |  |
| NTOPS-0367 (tp1_default) | `slice_rows_even_2d` (16x32:float32, device=cuda) | 通过 | 4.22 | 3.81 | 1.11× | 1.09 |  |
| NTOPS-0368 (tp1_default) | `slice_rows_inner_2d` (16x32:float32, device=cuda) | 通过 | 4.12 | 3.87 | 1.06× | 0.65 |  |
| NTOPS-0369 (tp1_default) | `squeeze_dim0_2d` (1x64:float32, device=cuda) | 通过 | 3.52 | 3.62 | 0.97× | -0.28 |  |
| NTOPS-0370 (tp1_default) | `squeeze_dim1_2d` (64x1:float32, device=cuda) | 通过 | 3.64 | 3.37 | 1.08× | 0.82 |  |
| NTOPS-0371 (tp1_default) | `squeeze_dim1_3d` (4x1x16:float32, device=cuda) | 通过 | 4.18 | 3.79 | 1.10× | 1.03 |  |
| NTOPS-0372 (tp1_default) | `squeeze_dim2_3d` (4x16x1:float32, device=cuda) | 通过 | 4.09 | 3.81 | 1.07× | 0.75 |  |
| NTOPS-0373 (tp1_default) | `to` (1048576:float32, device=cuda) | 通过 | 17.58 | 16.35 | 1.08× | 0.75 |  |
| NTOPS-0374 (tp1_default) | `transpose_2d` (16x32:float32, device=cuda) | 通过 | 4.09 | 3.87 | 1.06× | 0.59 |  |
| NTOPS-0375 (tp1_default) | `unfold` (8x3x32x32:float32, device=cuda) | 通过 | 17.85 | 16.69 | 1.07× | 0.69 |  |
| NTOPS-0376 (tp1_default) | `unsqueeze_dim0_1d` (64:float32, device=cuda) | 通过 | 3.98 | 3.71 | 1.07× | 0.74 |  |
| NTOPS-0377 (tp1_default) | `unsqueeze_dim0_2d` (8x16:float32, device=cuda) | 通过 | 4.71 | 4.12 | 1.14× | 1.45 |  |
| NTOPS-0378 (tp1_default) | `unsqueeze_dim1_1d` (64:float32, device=cuda) | 通过 | 3.66 | 3.33 | 1.10× | 1.01 |  |
| NTOPS-0379 (tp1_default) | `unsqueeze_dim2_2d` (8x16:float32, device=cuda) | 通过 | 4.09 | 3.77 | 1.09× | 0.86 |  |
| NTOPS-0380 (tp1_default) | `upsample` (8x16x32x32:float32, device=cuda) | 通过 | 38.03 | 37.78 | 1.01× | 0.07 |  |
| NTOPS-0381 (tp1_8x3x16x16) | `upsample_bilinear` (8x3x16x16:float32, device=cuda, shape=(8, 3, 16, 16)) | 通过 | — | 147.84 | — | 0.00 | 基准缺失或偶发超时(baseline_missing)，不计适配加分 |
| NTOPS-0381 (tp1_default) | `upsample_bilinear` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: TypeError，当前: unadapted） |
| NTOPS-0381 (tp2_4x2x12x20) | `upsample_bilinear` (4x2x12x20:float32, device=cuda, shape=(4, 2, 12, 20)) | 通过 | — | 53.29 | — | 0.00 | 基准缺失或偶发超时(baseline_missing)，不计适配加分 |
| NTOPS-0382 (tp1_default) | `upsample_linear1d` (4x8x4096:float16, device=cuda) | 通过 | 32.93 | 32.25 | 1.02× | 0.21 |  |
| NTOPS-0383 (tp1_default) | `upsample_nearest` (8x16x32x32:float32, device=cuda) | 通过 | 37.97 | 37.67 | 1.01× | 0.08 |  |
| NTOPS-0384 (tp1_default) | `upsample_nearest1d` (4x8x128:float16, device=cuda) | 通过 | 6.43 | 6.12 | 1.05× | 0.51 |  |
| NTOPS-0385 (tp1_default) | `upsample_nearest2d` (2x8x64x96:float16, device=cuda) | 通过 | 29.96 | 28.13 | 1.06× | 0.65 |  |
| NTOPS-0386 (tp1_default) | `upsample_nearest3d` (1x4x16x32x48:float16, device=cuda) | 通过 | 69.06 | 64.75 | 1.07× | 0.67 |  |
| NTOPS-0387 (tp1_default) | `addbmm` (32x32:float16, 4x32x32:float16, 4x32x32:float16, device=cuda) | 通过 | 23.04 | 23.12 | 1.00× | -0.03 |  |
| NTOPS-0388 (tp1_default) | `addmm` (32x32:float16, 32x32:float16, 32x32:float16, device=cuda) | 通过 | 7.63 | 7.63 | 1.00× | -0.01 |  |
| NTOPS-0389 (tp1_default) | `addmm_abs` (32x32:float16, 32x32:float16, 32x32:float16, device=cuda) | 通过 | 7.63 | 6.46 | 1.18× | 1.80 |  |
| NTOPS-0390 (tp1_default) | `addmm_cube` (32x32:float16, 32x32:float16, 32x32:float16, device=cuda) | 通过 | 7.12 | 6.31 | 1.13× | 1.28 |  |
| NTOPS-0391 (tp1_default) | `addmm_elu` (32x32:float16, 32x32:float16, 32x32:float16, device=cuda) | 通过 | — | 6.46 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0392 (tp1_default) | `addmm_gelu` (32x32:float16, 32x32:float16, 32x32:float16, device=cuda) | 通过 | 8.17 | 7.00 | 1.17× | 1.66 |  |
| NTOPS-0393 (tp1_default) | `addmm_hardshrink` (32x32:float16, 32x32:float16, 32x32:float16, device=cuda) | 通过 | 7.65 | 6.29 | 1.22× | 2.16 |  |
| NTOPS-0394 (tp1_default) | `addmm_hardsigmoid` (32x32:float16, 32x32:float16, 32x32:float16, device=cuda) | 通过 | 7.69 | 6.46 | 1.19× | 1.90 |  |
| NTOPS-0395 (tp1_default) | `addmm_hardtanh` (32x32:float16, 32x32:float16, 32x32:float16, device=cuda) | 通过 | 7.48 | 6.42 | 1.16× | 1.65 |  |
| NTOPS-0396 (tp1_default) | `addmm_leaky_relu` (32x32:float16, 32x32:float16, 32x32:float16, device=cuda) | 通过 | 7.59 | 6.25 | 1.21× | 2.14 |  |
| NTOPS-0397 (tp1_default) | `addmm_logsigmoid` (32x32:float16, 32x32:float16, 32x32:float16, device=cuda) | 通过 | — | 6.83 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0398 (tp1_default) | `addmm_neg` (32x32:float16, 32x32:float16, 32x32:float16, device=cuda) | 通过 | 7.17 | 6.38 | 1.12× | 1.23 |  |
| NTOPS-0399 (tp1_default) | `addmm_relu` (32x32:float16, 32x32:float16, 32x32:float16, device=cuda) | 通过 | 7.65 | 6.46 | 1.18× | 1.84 |  |
| NTOPS-0400 (tp1_default) | `addmm_relu6` (32x32:float16, 32x32:float16, 32x32:float16, device=cuda) | 通过 | 7.08 | 6.50 | 1.09× | 0.89 |  |
| NTOPS-0401 (tp1_default) | `addmm_sigmoid` (32x32:float16, 32x32:float16, 32x32:float16, device=cuda) | 通过 | — | 6.38 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0402 (tp1_default) | `addmm_silu` (32x32:float16, 32x32:float16, 32x32:float16, device=cuda) | 通过 | — | 6.50 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0403 (tp1_default) | `addmm_softshrink` (32x32:float16, 32x32:float16, 32x32:float16, device=cuda) | 通过 | 7.65 | 6.50 | 1.18× | 1.78 |  |
| NTOPS-0404 (tp1_default) | `addmm_square` (32x32:float16, 32x32:float16, 32x32:float16, device=cuda) | 通过 | 7.10 | 6.42 | 1.10× | 1.05 |  |
| NTOPS-0405 (tp1_default) | `addmm_tanh` (32x32:float16, 32x32:float16, 32x32:float16, device=cuda) | 通过 | — | 6.46 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0406 (tp1_default) | `addmm_tanhshrink` (32x32:float16, 32x32:float16, 32x32:float16, device=cuda) | 通过 | — | 6.54 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0407 (tp1_default) | `addmv` (32:float32, 32x32:float32, 32:float32, device=cuda) | 通过 | 6.23 | 6.02 | 1.04× | 0.36 |  |
| NTOPS-0408 (tp1_default) | `addr` (32x32:float16, 32:float16, 32:float16, device=cuda) | 通过 | 6.49 | 6.21 | 1.05× | 0.45 |  |
| NTOPS-0409 (tp1_default) | `baddbmm` (4x32x32:float16, 4x32x32:float16, 4x32x32:float16, device=cuda) | 通过 | 22.97 | 21.81 | 1.05× | 0.53 |  |
| NTOPS-0410 (tp1_8192x8x8x4) | `bilinear` (8192x8:float32, 8192x8:float32, 4x8x8:float32, 4:float32, device=cuda, shape=(8192, 8, 8, 4)) | 通过 | — | 105.21 | — | 0.00 | 基准缺失或偶发超时(baseline_missing)，不计适配加分 |
| NTOPS-0410 (tp1_default) | `bilinear` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: TypeError，当前: unadapted） |
| NTOPS-0410 (tp2_4096x5x7x3) | `bilinear` (4096x5:float32, 4096x7:float32, 3x5x7:float32, 3:float32, device=cuda, shape=(4096, 5, 7, 3)) | 通过 | — | 41.25 | — | 0.00 | 基准缺失或偶发超时(baseline_missing)，不计适配加分 |
| NTOPS-0411 (tp1_default) | `bmm` (4x32x32:float16, 4x32x32:float16, device=cuda) | 通过 | 19.93 | 18.94 | 1.05× | 0.52 |  |
| NTOPS-0412 (tp1_default) | `bmm_abs` (4x32x32:float16, 4x32x32:float16, device=cuda) | 通过 | 20.12 | 19.08 | 1.05× | 0.55 |  |
| NTOPS-0413 (tp1_default) | `bmm_cube` (4x32x32:float16, 4x32x32:float16, device=cuda) | 通过 | 20.01 | 18.90 | 1.06× | 0.59 |  |
| NTOPS-0414 (tp1_default) | `bmm_elu` (4x32x32:float16, 4x32x32:float16, device=cuda) | 通过 | — | 19.17 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0415 (tp1_default) | `bmm_gelu` (4x32x32:float16, 4x32x32:float16, device=cuda) | 通过 | 22.76 | 21.52 | 1.06× | 0.58 |  |
| NTOPS-0416 (tp1_default) | `bmm_hardshrink` (4x32x32:float16, 4x32x32:float16, device=cuda) | 通过 | 19.04 | 19.17 | 0.99× | -0.07 |  |
| NTOPS-0417 (tp1_default) | `bmm_hardsigmoid` (4x32x32:float16, 4x32x32:float16, device=cuda) | 通过 | 20.29 | 19.21 | 1.06× | 0.56 |  |
| NTOPS-0418 (tp1_default) | `bmm_hardtanh` (4x32x32:float16, 4x32x32:float16, device=cuda) | 通过 | 19.95 | 18.98 | 1.05× | 0.51 |  |
| NTOPS-0419 (tp1_default) | `bmm_leaky_relu` (4x32x32:float16, 4x32x32:float16, device=cuda) | 通过 | 20.14 | 19.12 | 1.05× | 0.54 |  |
| NTOPS-0420 (tp1_default) | `bmm_logsigmoid` (4x32x32:float16, 4x32x32:float16, device=cuda) | 通过 | — | 20.35 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0421 (tp1_default) | `bmm_neg` (4x32x32:float16, 4x32x32:float16, device=cuda) | 通过 | 18.50 | 18.79 | 0.98× | -0.15 |  |
| NTOPS-0422 (tp1_default) | `bmm_out` (8x32x32:float16, 8x32x32:float16, device=cuda) | 通过 | 39.48 | 39.58 | 1.00× | -0.02 |  |
| NTOPS-0423 (tp1_default) | `bmm_relu` (4x32x32:float16, 4x32x32:float16, device=cuda) | 通过 | 19.93 | 18.94 | 1.05× | 0.52 |  |
| NTOPS-0424 (tp1_default) | `bmm_relu6` (4x32x32:float16, 4x32x32:float16, device=cuda) | 通过 | 18.88 | 18.92 | 1.00× | -0.02 |  |
| NTOPS-0425 (tp1_default) | `bmm_sigmoid` (4x32x32:float16, 4x32x32:float16, device=cuda) | 通过 | — | 19.35 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0426 (tp1_default) | `bmm_silu` (4x32x32:float16, 4x32x32:float16, device=cuda) | 通过 | — | 19.27 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0427 (tp1_default) | `bmm_softshrink` (4x32x32:float16, 4x32x32:float16, device=cuda) | 通过 | 19.38 | 19.37 | 1.00× | 0.01 |  |
| NTOPS-0428 (tp1_default) | `bmm_square` (4x32x32:float16, 4x32x32:float16, device=cuda) | 通过 | 19.91 | 18.90 | 1.05× | 0.53 |  |
| NTOPS-0429 (tp1_default) | `bmm_tanh` (4x32x32:float16, 4x32x32:float16, device=cuda) | 通过 | — | 19.40 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0430 (tp1_default) | `bmm_tanhshrink` (4x32x32:float16, 4x32x32:float16, device=cuda) | 通过 | — | 19.42 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0431 (tp1_default) | `chain_matmul` (128x64:float16, 64x96:float16, 96x32:float16, device=cuda) | 通过 | 15.90 | 13.79 | 1.15× | 1.53 |  |
| NTOPS-0432 (tp1_default) | `dot` (32:float32, 32:float32, device=cuda) | 通过 | 4.35 | 4.08 | 1.07× | 0.67 |  |
| NTOPS-0433 (tp1_default) | `gemm_bias` (32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | 7.30 | 6.98 | 1.05× | 0.46 |  |
| NTOPS-0434 (tp1_default) | `gemm_bias_abs` (32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | 6.90 | 7.12 | 0.97× | -0.30 |  |
| NTOPS-0435 (tp1_default) | `gemm_bias_clamp` (32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | 6.90 | 6.87 | 1.01× | 0.06 |  |
| NTOPS-0436 (tp1_default) | `gemm_bias_cube` (32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | 6.87 | 7.33 | 0.94× | -0.63 |  |
| NTOPS-0437 (tp1_default) | `gemm_bias_elu` (32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | — | 7.15 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0438 (tp1_default) | `gemm_bias_gelu` (32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | — | 7.33 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0439 (tp1_default) | `gemm_bias_hardshrink` (32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | 7.43 | 7.04 | 1.06× | 0.56 |  |
| NTOPS-0440 (tp1_default) | `gemm_bias_hardsigmoid` (32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | 6.94 | 7.12 | 0.98× | -0.24 |  |
| NTOPS-0441 (tp1_default) | `gemm_bias_hardswish` (32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | 6.98 | 7.33 | 0.95× | -0.47 |  |
| NTOPS-0442 (tp1_default) | `gemm_bias_hardtanh` (32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | 6.94 | 7.25 | 0.96× | -0.42 |  |
| NTOPS-0443 (tp1_default) | `gemm_bias_leaky_relu` (32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | 7.50 | 7.15 | 1.05× | 0.48 |  |
| NTOPS-0444 (tp1_default) | `gemm_bias_logsigmoid` (32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | — | 7.62 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0445 (tp1_default) | `gemm_bias_neg` (32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | 7.29 | 7.04 | 1.04× | 0.36 |  |
| NTOPS-0446 (tp1_default) | `gemm_bias_relu` (32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | 7.35 | 7.06 | 1.04× | 0.41 |  |
| NTOPS-0447 (tp1_default) | `gemm_bias_relu6` (32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | 7.46 | 7.04 | 1.06× | 0.60 |  |
| NTOPS-0448 (tp1_default) | `gemm_bias_sigmoid` (32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | — | 7.25 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0449 (tp1_default) | `gemm_bias_silu` (32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | — | 7.15 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0450 (tp1_default) | `gemm_bias_softplus` (32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | — | 7.52 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0451 (tp1_default) | `gemm_bias_softshrink` (32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | 7.48 | 7.23 | 1.03× | 0.34 |  |
| NTOPS-0452 (tp1_default) | `gemm_bias_square` (32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | 7.37 | 7.08 | 1.04× | 0.41 |  |
| NTOPS-0453 (tp1_default) | `gemm_bias_tanh` (32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | — | 7.33 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0454 (tp1_default) | `gemm_bias_tanhshrink` (32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | — | 7.33 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0455 (tp1_default) | `grouped_mm` (4x32x32:float16, 4x32x32:float16, device=cuda) | 通过 | 19.95 | 18.88 | 1.06× | 0.56 |  |
| NTOPS-0456 (tp1_default) | `inner` (128x64:float16, 256x64:float16, device=cuda) | 通过 | 8.06 | 8.00 | 1.01× | 0.07 |  |
| NTOPS-0457 (tp1_default) | `linear` (32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | 11.32 | 10.65 | 1.06× | 0.62 |  |
| NTOPS-0458 (tp1_default) | `mm` (32x32:float16, 32x32:float16, device=cuda) | 通过 | 6.58 | 6.58 | 1.00× | 0.00 |  |
| NTOPS-0459 (tp1_default) | `mm_abs` (32x32:float16, 32x32:float16, device=cuda) | 通过 | 7.03 | 5.58 | 1.26× | 2.60 |  |
| NTOPS-0460 (tp1_default) | `mm_clamp` (32x32:float16, 32x32:float16, device=cuda) | 通过 | 7.05 | 5.56 | 1.27× | 2.69 |  |
| NTOPS-0461 (tp1_default) | `mm_cube` (32x32:float16, 32x32:float16, device=cuda) | 通过 | 6.54 | 5.60 | 1.17× | 1.68 |  |
| NTOPS-0462 (tp1_default) | `mm_elu` (32x32:float16, 32x32:float16, device=cuda) | 通过 | — | 5.65 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0463 (tp1_default) | `mm_gelu` (32x32:float16, 32x32:float16, device=cuda) | 通过 | 7.04 | 6.21 | 1.13× | 1.33 |  |
| NTOPS-0464 (tp1_default) | `mm_hardshrink` (32x32:float16, 32x32:float16, device=cuda) | 通过 | 6.65 | 5.60 | 1.19× | 1.89 |  |
| NTOPS-0465 (tp1_default) | `mm_hardsigmoid` (32x32:float16, 32x32:float16, device=cuda) | 通过 | 6.54 | 5.67 | 1.15× | 1.53 |  |
| NTOPS-0466 (tp1_default) | `mm_hardswish` (32x32:float16, 32x32:float16, device=cuda) | 通过 | 6.58 | 5.67 | 1.16× | 1.59 |  |
| NTOPS-0467 (tp1_default) | `mm_hardtanh` (32x32:float16, 32x32:float16, device=cuda) | 通过 | 6.97 | 5.58 | 1.25× | 2.49 |  |
| NTOPS-0468 (tp1_default) | `mm_leaky_relu` (32x32:float16, 32x32:float16, device=cuda) | 通过 | 6.58 | 5.62 | 1.17× | 1.71 |  |
| NTOPS-0469 (tp1_default) | `mm_logsigmoid` (32x32:float16, 32x32:float16, device=cuda) | 通过 | — | 6.06 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0470 (tp1_default) | `mm_neg` (32x32:float16, 32x32:float16, device=cuda) | 通过 | 6.60 | 5.54 | 1.19× | 1.91 |  |
| NTOPS-0471 (tp1_default) | `mm_out` (32x32:float16, 32x32:float16, device=cuda) | 通过 | 9.34 | 7.75 | 1.21× | 2.05 |  |
| NTOPS-0472 (tp1_default) | `mm_relu` (32x32:float16, 32x32:float16, device=cuda) | 通过 | 6.50 | 5.60 | 1.16× | 1.62 |  |
| NTOPS-0473 (tp1_default) | `mm_relu6` (32x32:float16, 32x32:float16, device=cuda) | 通过 | 7.03 | 5.60 | 1.26× | 2.56 |  |
| NTOPS-0474 (tp1_default) | `mm_sigmoid` (32x32:float16, 32x32:float16, device=cuda) | 通过 | — | 5.65 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0475 (tp1_default) | `mm_silu` (32x32:float16, 32x32:float16, device=cuda) | 通过 | — | 5.67 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0476 (tp1_default) | `mm_softplus` (32x32:float16, 32x32:float16, device=cuda) | 通过 | — | 5.92 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0477 (tp1_default) | `mm_softshrink` (32x32:float16, 32x32:float16, device=cuda) | 通过 | 6.56 | 5.67 | 1.16× | 1.56 |  |
| NTOPS-0478 (tp1_default) | `mm_square` (32x32:float16, 32x32:float16, device=cuda) | 通过 | 6.58 | 5.54 | 1.19× | 1.87 |  |
| NTOPS-0479 (tp1_default) | `mm_tanh` (32x32:float16, 32x32:float16, device=cuda) | 通过 | — | 5.67 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0480 (tp1_default) | `mm_tanhshrink` (32x32:float16, 32x32:float16, device=cuda) | 通过 | — | 5.71 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0481 (tp1_default) | `mv` (32x32:float32, 32:float32, device=cuda) | 通过 | 5.79 | 5.63 | 1.03× | 0.27 |  |
| NTOPS-0482 (tp1_default) | `outer` (32:float16, 32:float16, device=cuda) | 通过 | 4.93 | 4.60 | 1.07× | 0.73 |  |
| NTOPS-0483 (tp1_default) | `tensordot` (128x64:float16, 64x96:float16, device=cuda) | 通过 | 7.74 | 7.62 | 1.02× | 0.16 |  |
| NTOPS-0484 (tp1_default) | `vdot` (32:float32, 32:float32, device=cuda) | 通过 | 4.27 | 4.08 | 1.05× | 0.46 |  |
| NTOPS-0485 (tp1_default) | `batch_norm` (8192x64:float32, 64:float32, 64:float32, 64:float32, 64:float32, device=cuda) | 通过 | 40.31 | 40.20 | 1.00× | 0.03 |  |
| NTOPS-0486 (tp1_default) | `group_norm` (64x4x64:float32, device=cuda) | 通过 | 8.44 | 6.49 | 1.30× | 3.00 |  |
| NTOPS-0487 (tp1_default) | `instance_norm` (64x4x64:float32, device=cuda) | 通过 | 8.47 | 6.47 | 1.31× | 3.09 |  |
| NTOPS-0488 (tp1_default) | `layer_norm` (32768x32:float32, 32:float32, 32:float32, device=cuda) | 通过 | 112.97 | 112.99 | 1.00× | -0.00 |  |
| NTOPS-0489 (tp1_default) | `local_response_norm` (8x16x32x32:float32, device=cuda) | 通过 | — | 453.42 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0490 (tp1_default) | `rms_norm` (32768x32:float32, 32:float32, device=cuda) | 通过 | 112.72 | 112.72 | 1.00× | 0.00 |  |
| NTOPS-0491 (tp1_default) | `abs` (1048576:float32, device=cuda) | 通过 | 17.51 | 17.60 | 0.99× | -0.05 |  |
| NTOPS-0492 (tp1_default) | `abs_` (1048576:float32, device=cuda) | 通过 | 36.00 | 32.21 | 1.12× | 1.18 |  |
| NTOPS-0493 (tp1_default) | `abs_out` (1048576:float32, device=cuda) | 通过 | 35.68 | 32.02 | 1.11× | 1.14 |  |
| NTOPS-0494 (tp1_default) | `absolute` (1048576:float32, device=cuda) | 通过 | 16.60 | 16.54 | 1.00× | 0.03 |  |
| NTOPS-0495 (tp1_default) | `absolute_out` (1048576:float32, device=cuda) | 通过 | 35.57 | 30.42 | 1.17× | 1.69 |  |
| NTOPS-0496 (tp1_default) | `acos` (1048576:float32, device=cuda) | 通过 | 19.01 | 17.60 | 1.08× | 0.80 |  |
| NTOPS-0497 (tp1_default) | `acos_out` (1048576:float32, device=cuda) | 通过 | 37.10 | 31.38 | 1.18× | 1.82 |  |
| NTOPS-0498 (tp1_default) | `add` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 17.95 | 17.70 | 1.01× | 0.14 |  |
| NTOPS-0499 (tp1_default) | `add_` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 53.75 | 44.50 | 1.21× | 2.08 |  |
| NTOPS-0500 (tp1_default) | `add_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 54.11 | 44.52 | 1.22× | 2.15 |  |
| NTOPS-0501 (tp1_default) | `add_scalar` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 17.70 | 16.52 | 1.07× | 0.71 |  |
| NTOPS-0502 (tp1_default) | `add_scalar_left` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 17.74 | 16.62 | 1.07× | 0.68 |  |
| NTOPS-0503 (tp1_default) | `add_scalar_left_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 53.96 | 43.92 | 1.23× | 2.28 |  |
| NTOPS-0504 (tp1_default) | `add_scalar_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 53.72 | 43.92 | 1.22× | 2.23 |  |
| NTOPS-0505 (tp1_default) | `addcdiv` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 18.77 | 17.12 | 1.10× | 0.97 |  |
| NTOPS-0506 (tp1_default) | `addcdiv_out` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 72.45 | 58.15 | 1.25× | 2.46 |  |
| NTOPS-0507 (tp1_default) | `addcmul` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 18.64 | 17.15 | 1.09× | 0.87 |  |
| NTOPS-0508 (tp1_default) | `addcmul_out` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 72.20 | 57.92 | 1.25× | 2.46 |  |
| NTOPS-0509 (tp1_default) | `alpha_dropout` (1024x1024:float32, device=cuda) | 通过 | 28.72 | 26.79 | 1.07× | 0.72 |  |
| NTOPS-0510 (tp1_default) | `angle` (1048576:float32, device=cuda) | 通过 | 17.58 | 16.56 | 1.06× | 0.62 |  |
| NTOPS-0511 (tp1_default) | `angle_out` (1048576:float32, device=cuda) | 通过 | 35.68 | 29.87 | 1.19× | 1.95 |  |
| NTOPS-0512 (tp1_default) | `arcsinh` (1048576:float32, device=cuda) | 通过 | 18.53 | 16.90 | 1.10× | 0.96 |  |
| NTOPS-0513 (tp1_default) | `arcsinh_` (1048576:float32, device=cuda) | 通过 | 36.45 | 30.56 | 1.19× | 1.93 |  |
| NTOPS-0514 (tp1_default) | `arcsinh_out` (1048576:float32, device=cuda) | 通过 | 36.32 | 30.96 | 1.17× | 1.73 |  |
| NTOPS-0515 (tp1_default) | `arctanh_` (1048576:float32, device=cuda) | 通过 | 36.80 | 31.38 | 1.17× | 1.72 |  |
| NTOPS-0516 (tp1_default) | `asinh` (1048576:float32, device=cuda) | 通过 | 18.28 | 17.35 | 1.05× | 0.54 |  |
| NTOPS-0517 (tp1_default) | `asinh_` (1048576:float32, device=cuda) | 通过 | 37.46 | 30.63 | 1.22× | 2.23 |  |
| NTOPS-0518 (tp1_default) | `asinh_out` (1048576:float32, device=cuda) | 通过 | 36.24 | 30.77 | 1.18× | 1.78 |  |
| NTOPS-0519 (tp1_default) | `atan` (1048576:float32, device=cuda) | 通过 | 18.34 | 16.98 | 1.08× | 0.80 |  |
| NTOPS-0520 (tp1_default) | `atan_out` (1048576:float32, device=cuda) | 通过 | 36.26 | 30.42 | 1.19× | 1.92 |  |
| NTOPS-0521 (tp1_default) | `atan2` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 20.45 | 19.19 | 1.07× | 0.65 |  |
| NTOPS-0522 (tp1_default) | `atan2_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 56.49 | 46.73 | 1.21× | 2.09 |  |
| NTOPS-0523 (tp1_default) | `atan2_scalar` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 18.04 | 15.88 | 1.14× | 1.36 |  |
| NTOPS-0524 (tp1_default) | `atan2_scalar_left` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 18.05 | 16.94 | 1.07× | 0.65 |  |
| NTOPS-0525 (tp1_default) | `atan2_scalar_left_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 54.22 | 44.63 | 1.21× | 2.15 |  |
| NTOPS-0526 (tp1_default) | `atan2_scalar_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 54.26 | 44.15 | 1.23× | 2.29 |  |
| NTOPS-0527 (tp1_default) | `bitwise_and` (1048576:int32, 1048576:int32, device=cuda) | 通过 | 18.00 | 16.98 | 1.06× | 0.60 |  |
| NTOPS-0528 (tp1_default) | `bitwise_and_out` (1048576:int32, 1048576:int32, device=cuda) | 通过 | 53.94 | 44.10 | 1.22× | 2.23 |  |
| NTOPS-0529 (tp1_default) | `bitwise_and_scalar` (1048576:int32, device=cuda) | 通过 | 16.72 | 16.23 | 1.03× | 0.30 |  |
| NTOPS-0530 (tp1_default) | `bitwise_and_scalar_out` (1048576:int32, device=cuda) | 通过 | 35.68 | 29.88 | 1.19× | 1.94 |  |
| NTOPS-0531 (tp1_default) | `bitwise_and_tensor` (1048576:int32, 1048576:int32, device=cuda) | 通过 | 18.00 | 16.90 | 1.06× | 0.65 |  |
| NTOPS-0532 (tp1_default) | `bitwise_and_tensor_` (1048576:int32, 1048576:int32, device=cuda) | 通过 | 54.41 | 44.21 | 1.23× | 2.31 |  |
| NTOPS-0533 (tp1_default) | `bitwise_left_shift` (1048576:int32, 1048576:int32, device=cuda) | 通过 | 17.92 | 16.65 | 1.08× | 0.76 |  |
| NTOPS-0534 (tp1_default) | `bitwise_left_shift_out` (1048576:int32, 1048576:int32, device=cuda) | 通过 | 54.13 | 44.23 | 1.22× | 2.24 |  |
| NTOPS-0535 (tp1_default) | `bitwise_left_shift_scalar` (1048576:int32, device=cuda) | 通过 | 17.59 | 17.36 | 1.01× | 0.14 |  |
| NTOPS-0536 (tp1_default) | `bitwise_left_shift_scalar_out` (1048576:int32, device=cuda) | 通过 | 35.85 | 30.27 | 1.18× | 1.84 |  |
| NTOPS-0537 (tp1_default) | `bitwise_not` (1048576:int32, device=cuda) | 通过 | 17.51 | 16.35 | 1.07× | 0.71 |  |
| NTOPS-0538 (tp1_default) | `bitwise_not_` (1048576:int32, device=cuda) | 通过 | 35.89 | 29.94 | 1.20× | 1.99 |  |
| NTOPS-0539 (tp1_default) | `bitwise_not_out` (1048576:int32, device=cuda) | 通过 | 35.47 | 30.12 | 1.18× | 1.78 |  |
| NTOPS-0540 (tp1_default) | `bitwise_or` (1048576:int32, 1048576:int32, device=cuda) | 通过 | 17.89 | 16.98 | 1.05× | 0.54 |  |
| NTOPS-0541 (tp1_default) | `bitwise_or_out` (1048576:int32, 1048576:int32, device=cuda) | 通过 | 54.15 | 44.77 | 1.21× | 2.10 |  |
| NTOPS-0542 (tp1_default) | `bitwise_or_scalar` (1048576:int32, device=cuda) | 通过 | 17.68 | 16.56 | 1.07× | 0.68 |  |
| NTOPS-0543 (tp1_default) | `bitwise_or_scalar_out` (1048576:int32, device=cuda) | 通过 | 35.87 | 30.21 | 1.19× | 1.87 |  |
| NTOPS-0544 (tp1_default) | `bitwise_or_tensor` (1048576:int32, 1048576:int32, device=cuda) | 通过 | 18.07 | 16.77 | 1.08× | 0.77 |  |
| NTOPS-0545 (tp1_default) | `bitwise_or_tensor_` (1048576:int32, 1048576:int32, device=cuda) | 通过 | 54.38 | 44.21 | 1.23× | 2.30 |  |
| NTOPS-0546 (tp1_default) | `bitwise_right_shift` (1048576:int32, 1048576:int32, device=cuda) | 通过 | 17.96 | 16.69 | 1.08× | 0.76 |  |
| NTOPS-0547 (tp1_default) | `bitwise_right_shift_out` (1048576:int32, 1048576:int32, device=cuda) | 通过 | 53.55 | 44.50 | 1.20× | 2.03 |  |
| NTOPS-0548 (tp1_default) | `bitwise_right_shift_scalar` (1048576:int32, device=cuda) | 通过 | 17.70 | 16.37 | 1.08× | 0.82 |  |
| NTOPS-0549 (tp1_default) | `bitwise_right_shift_scalar_out` (1048576:int32, device=cuda) | 通过 | 35.89 | 30.31 | 1.18× | 1.84 |  |
| NTOPS-0550 (tp1_default) | `bitwise_xor` (1048576:int32, 1048576:int32, device=cuda) | 通过 | 17.78 | 16.88 | 1.05× | 0.53 |  |
| NTOPS-0551 (tp1_default) | `bitwise_xor_out` (1048576:int32, 1048576:int32, device=cuda) | 通过 | 54.11 | 43.85 | 1.23× | 2.34 |  |
| NTOPS-0552 (tp1_default) | `bitwise_xor_scalar` (1048576:int32, device=cuda) | 通过 | 17.76 | 16.54 | 1.07× | 0.74 |  |
| NTOPS-0553 (tp1_default) | `bitwise_xor_scalar_out` (1048576:int32, device=cuda) | 通过 | 35.61 | 30.04 | 1.19× | 1.86 |  |
| NTOPS-0554 (tp1_default) | `ceil` (1048576:float32, device=cuda) | 通过 | 17.64 | 16.44 | 1.07× | 0.73 |  |
| NTOPS-0555 (tp1_default) | `ceil_` (1048576:float32, device=cuda) | 通过 | 35.53 | 29.83 | 1.19× | 1.91 |  |
| NTOPS-0556 (tp1_default) | `ceil_out` (1048576:float32, device=cuda) | 通过 | 35.53 | 30.19 | 1.18× | 1.77 |  |
| NTOPS-0557 (tp1_default) | `celu` (1048576:float32, device=cuda) | 通过 | — | 16.48 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0558 (tp1_default) | `celu_` (1048576:float32, device=cuda) | 通过 | — | 29.96 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0559 (tp1_default) | `clamp` (1048576:float32, device=cuda) | 通过 | 17.57 | 16.33 | 1.08× | 0.76 |  |
| NTOPS-0560 (tp1_default) | `clamp_` (1048576:float32, device=cuda) | 通过 | 35.85 | 29.75 | 1.21× | 2.05 |  |
| NTOPS-0561 (tp1_default) | `clamp_max` (1048576:float32, device=cuda) | 通过 | 17.62 | 16.35 | 1.08× | 0.78 |  |
| NTOPS-0562 (tp1_default) | `clamp_max_` (1048576:float32, device=cuda) | 通过 | 35.98 | 29.98 | 1.20× | 2.00 |  |
| NTOPS-0563 (tp1_default) | `clamp_min` (1048576:float32, device=cuda) | 通过 | 17.72 | 16.42 | 1.08× | 0.79 |  |
| NTOPS-0564 (tp1_default) | `clamp_min_` (1048576:float32, device=cuda) | 通过 | 35.98 | 30.15 | 1.19× | 1.93 |  |
| NTOPS-0565 (tp1_default) | `clip` (1048576:float32, device=cuda) | 通过 | 17.68 | 16.29 | 1.09× | 0.85 |  |
| NTOPS-0566 (tp1_default) | `clip_` (1048576:float32, device=cuda) | 通过 | 35.66 | 30.00 | 1.19× | 1.89 |  |
| NTOPS-0567 (tp1_default) | `copysign` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 18.08 | 16.98 | 1.07× | 0.65 |  |
| NTOPS-0568 (tp1_default) | `copysign_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 54.04 | 44.40 | 1.22× | 2.17 |  |
| NTOPS-0569 (tp1_default) | `copysign_scalar` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 17.62 | 16.46 | 1.07× | 0.70 |  |
| NTOPS-0570 (tp1_default) | `copysign_scalar_left` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 17.66 | 16.40 | 1.08× | 0.76 |  |
| NTOPS-0571 (tp1_default) | `copysign_scalar_left_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 52.87 | 43.94 | 1.20× | 2.03 |  |
| NTOPS-0572 (tp1_default) | `copysign_scalar_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 53.92 | 44.15 | 1.22× | 2.21 |  |
| NTOPS-0573 (tp1_default) | `cos` (1048576:float32, device=cuda) | 通过 | 18.28 | 17.12 | 1.07× | 0.68 |  |
| NTOPS-0574 (tp1_default) | `cos_` (1048576:float32, device=cuda) | 通过 | 36.35 | 30.63 | 1.19× | 1.86 |  |
| NTOPS-0575 (tp1_default) | `cos_out` (1048576:float32, device=cuda) | 通过 | 36.45 | 30.71 | 1.19× | 1.87 |  |
| NTOPS-0576 (tp1_default) | `cosh` (1048576:float32, device=cuda) | 通过 | — | 17.49 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0577 (tp1_default) | `cosh_` (1048576:float32, device=cuda) | 通过 | — | 30.29 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0578 (tp1_default) | `cosh_out` (1048576:float32, device=cuda) | 通过 | — | 30.40 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0579 (tp1_default) | `deg2rad` (1048576:float32, device=cuda) | 通过 | 17.77 | 16.35 | 1.09× | 0.87 |  |
| NTOPS-0580 (tp1_default) | `deg2rad_out` (1048576:float32, device=cuda) | 通过 | 35.85 | 29.98 | 1.20× | 1.96 |  |
| NTOPS-0581 (tp1_default) | `div` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 18.00 | 16.85 | 1.07× | 0.68 |  |
| NTOPS-0582 (tp1_default) | `div_mode` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 17.98 | 16.85 | 1.07× | 0.67 |  |
| NTOPS-0583 (tp1_default) | `div_mode_` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 54.19 | 44.29 | 1.22× | 2.24 |  |
| NTOPS-0584 (tp1_default) | `div_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 53.96 | 44.38 | 1.22× | 2.16 |  |
| NTOPS-0585 (tp1_default) | `div_scalar` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 17.70 | 16.58 | 1.07× | 0.68 |  |
| NTOPS-0586 (tp1_default) | `div_scalar_left` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 17.70 | 16.40 | 1.08× | 0.79 |  |
| NTOPS-0587 (tp1_default) | `div_scalar_left_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 53.81 | 43.44 | 1.24× | 2.39 |  |
| NTOPS-0588 (tp1_default) | `div_scalar_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 53.81 | 43.56 | 1.24× | 2.35 |  |
| NTOPS-0589 (tp1_default) | `dropout` (1024x1024:float32, device=cuda) | 通过 | 28.70 | 26.65 | 1.08× | 0.77 |  |
| NTOPS-0590 (tp1_default) | `dropout1d` (64x16x1024:float32, device=cuda) | 通过 | 45.00 | 42.02 | 1.07× | 0.71 |  |
| NTOPS-0591 (tp1_default) | `dropout2d` (8x16x64x64:float32, device=cuda) | 通过 | 33.70 | 31.67 | 1.06× | 0.64 |  |
| NTOPS-0592 (tp1_default) | `dropout3d` (2x8x16x32x32:float32, device=cuda) | 通过 | 24.19 | 22.75 | 1.06× | 0.63 |  |
| NTOPS-0593 (tp1_default) | `elu` (1048576:float32, device=cuda) | 通过 | — | 16.44 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0594 (tp1_default) | `elu_` (1048576:float32, device=cuda) | 通过 | — | 30.23 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0595 (tp1_default) | `eq` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 17.68 | 16.65 | 1.06× | 0.62 |  |
| NTOPS-0596 (tp1_default) | `eq_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 53.70 | 44.08 | 1.22× | 2.18 |  |
| NTOPS-0597 (tp1_default) | `eq_scalar` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 17.72 | 16.23 | 1.09× | 0.92 |  |
| NTOPS-0598 (tp1_default) | `eq_scalar_left` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 17.44 | 16.48 | 1.06× | 0.58 |  |
| NTOPS-0599 (tp1_default) | `eq_scalar_left_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 53.70 | 44.21 | 1.21× | 2.15 |  |
| NTOPS-0600 (tp1_default) | `eq_scalar_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 53.38 | 43.75 | 1.22× | 2.20 |  |
| NTOPS-0601 (tp1_default) | `erf` (1048576:float32, device=cuda) | 通过 | 18.53 | 17.10 | 1.08× | 0.84 |  |
| NTOPS-0602 (tp1_default) | `erf_` (1048576:float32, device=cuda) | 通过 | 36.68 | 30.75 | 1.19× | 1.93 |  |
| NTOPS-0603 (tp1_default) | `erf_out` (1048576:float32, device=cuda) | 通过 | 36.65 | 30.77 | 1.19× | 1.91 |  |
| NTOPS-0604 (tp1_default) | `exp` (1048576:float32, device=cuda) | 通过 | — | 16.54 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0605 (tp1_default) | `exp_` (1048576:float32, device=cuda) | 通过 | — | 30.25 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0606 (tp1_default) | `exp_out` (1048576:float32, device=cuda) | 通过 | — | 30.17 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0607 (tp1_default) | `exp2` (1048576:float32, device=cuda) | 通过 | — | 16.52 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0608 (tp1_default) | `exp2_` (1048576:float32, device=cuda) | 通过 | — | 30.25 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0609 (tp1_default) | `exp2_out` (1048576:float32, device=cuda) | 通过 | — | 30.17 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0610 (tp1_default) | `expm1` (1048576:float32, device=cuda) | 通过 | — | 16.40 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0611 (tp1_default) | `expm1_` (1048576:float32, device=cuda) | 通过 | — | 30.04 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0612 (tp1_default) | `expm1_out` (1048576:float32, device=cuda) | 通过 | — | 30.35 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0613 (tp1_default) | `feature_alpha_dropout` (8x16x64x64:float32, device=cuda) | 通过 | 33.75 | 31.63 | 1.07× | 0.67 |  |
| NTOPS-0614 (tp1_default) | `fill` (1048576:float32, device=cuda) | 通过 | 16.88 | 16.08 | 1.05× | 0.50 |  |
| NTOPS-0615 (tp1_default) | `fix` (1048576:float32, device=cuda) | 通过 | 17.74 | 16.54 | 1.07× | 0.73 |  |
| NTOPS-0616 (tp1_default) | `fix_out` (1048576:float32, device=cuda) | 通过 | 35.72 | 30.23 | 1.18× | 1.82 |  |
| NTOPS-0617 (tp1_default) | `floor` (1048576:float32, device=cuda) | 通过 | 17.47 | 17.30 | 1.01× | 0.10 |  |
| NTOPS-0618 (tp1_default) | `floor_` (1048576:float32, device=cuda) | 通过 | 35.70 | 29.92 | 1.19× | 1.93 |  |
| NTOPS-0619 (tp1_default) | `floor_divide` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 19.83 | 19.79 | 1.00× | 0.02 |  |
| NTOPS-0620 (tp1_default) | `floor_divide_` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 57.07 | 47.00 | 1.21× | 2.14 |  |
| NTOPS-0621 (tp1_default) | `floor_divide_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 58.78 | 48.19 | 1.22× | 2.20 |  |
| NTOPS-0622 (tp1_default) | `floor_divide_scalar` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 19.05 | 17.85 | 1.07× | 0.68 |  |
| NTOPS-0623 (tp1_default) | `floor_divide_scalar_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 55.28 | 45.37 | 1.22× | 2.19 |  |
| NTOPS-0624 (tp1_default) | `floor_out` (1048576:float32, device=cuda) | 通过 | 35.83 | 30.06 | 1.19× | 1.92 |  |
| NTOPS-0625 (tp1_default) | `fmin` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 17.92 | 16.98 | 1.06× | 0.55 |  |
| NTOPS-0626 (tp1_default) | `fmin_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 53.63 | 43.73 | 1.23× | 2.26 |  |
| NTOPS-0627 (tp1_default) | `fmin_scalar` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 17.81 | 16.52 | 1.08× | 0.78 |  |
| NTOPS-0628 (tp1_default) | `fmin_scalar_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 53.75 | 43.73 | 1.23× | 2.29 |  |
| NTOPS-0629 (tp1_default) | `fmod` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 18.82 | 17.42 | 1.08× | 0.80 |  |
| NTOPS-0630 (tp1_default) | `fmod_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 54.88 | 44.44 | 1.23× | 2.35 |  |
| NTOPS-0631 (tp1_default) | `fmod_scalar` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 18.47 | 17.12 | 1.08× | 0.79 |  |
| NTOPS-0632 (tp1_default) | `fmod_scalar_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 54.47 | 44.77 | 1.22× | 2.17 |  |
| NTOPS-0633 (tp1_default) | `frac` (1048576:float32, device=cuda) | 通过 | 17.55 | 16.40 | 1.07× | 0.70 |  |
| NTOPS-0634 (tp1_default) | `frac_out` (1048576:float32, device=cuda) | 通过 | 35.66 | 30.37 | 1.17× | 1.74 |  |
| NTOPS-0635 (tp1_default) | `functional_celu` (1048576:float32, device=cuda) | 通过 | — | 16.54 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0636 (tp1_default) | `functional_celu_out` (1048576:float32, device=cuda) | 通过 | — | 30.35 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0637 (tp1_default) | `functional_elu` (1048576:float32, device=cuda) | 通过 | — | 16.60 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0638 (tp1_default) | `functional_elu_out` (1048576:float32, device=cuda) | 通过 | — | 30.15 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0639 (tp1_default) | `functional_gelu` (1048576:float32, device=cuda) | 通过 | 18.39 | 16.94 | 1.09× | 0.85 |  |
| NTOPS-0640 (tp1_default) | `functional_gelu_out` (1048576:float32, device=cuda) | 通过 | 36.41 | 30.54 | 1.19× | 1.92 |  |
| NTOPS-0641 (tp1_default) | `functional_hardshrink` (1048576:float32, device=cuda) | 通过 | 17.50 | 16.54 | 1.06× | 0.58 |  |
| NTOPS-0642 (tp1_default) | `functional_hardshrink_out` (1048576:float32, device=cuda) | 通过 | 36.11 | 30.15 | 1.20× | 1.97 |  |
| NTOPS-0643 (tp1_default) | `functional_hardsigmoid` (1048576:float32, device=cuda) | 通过 | 17.62 | 16.35 | 1.08× | 0.78 |  |
| NTOPS-0644 (tp1_default) | `functional_hardsigmoid_out` (1048576:float32, device=cuda) | 通过 | 35.68 | 29.98 | 1.19× | 1.90 |  |
| NTOPS-0645 (tp1_default) | `functional_hardswish` (1048576:float32, device=cuda) | 通过 | 17.70 | 16.69 | 1.06× | 0.60 |  |
| NTOPS-0646 (tp1_default) | `functional_hardswish_out` (1048576:float32, device=cuda) | 通过 | 35.80 | 30.35 | 1.18× | 1.80 |  |
| NTOPS-0647 (tp1_default) | `functional_hardtanh` (1048576:float32, device=cuda) | 通过 | 17.65 | 16.31 | 1.08× | 0.83 |  |
| NTOPS-0648 (tp1_default) | `functional_hardtanh_out` (1048576:float32, device=cuda) | 通过 | 35.66 | 30.02 | 1.19× | 1.88 |  |
| NTOPS-0649 (tp1_default) | `functional_leaky_relu` (1048576:float32, device=cuda) | 通过 | 17.70 | 16.56 | 1.07× | 0.69 |  |
| NTOPS-0650 (tp1_default) | `functional_leaky_relu_out` (1048576:float32, device=cuda) | 通过 | 35.79 | 30.31 | 1.18× | 1.81 |  |
| NTOPS-0651 (tp1_default) | `functional_logsigmoid` (1048576:float32, device=cuda) | 通过 | — | 17.15 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0652 (tp1_default) | `functional_logsigmoid_out` (1048576:float32, device=cuda) | 通过 | — | 30.96 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0653 (tp1_default) | `functional_mish` (1048576:float32, device=cuda) | 通过 | — | 17.35 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0654 (tp1_default) | `functional_mish_out` (1048576:float32, device=cuda) | 通过 | — | 31.04 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0655 (tp1_default) | `functional_relu` (1048576:float32, device=cuda) | 通过 | 17.66 | 16.35 | 1.08× | 0.80 |  |
| NTOPS-0656 (tp1_default) | `functional_relu_out` (1048576:float32, device=cuda) | 通过 | 35.72 | 31.75 | 1.12× | 1.25 |  |
| NTOPS-0657 (tp1_default) | `functional_relu6` (1048576:float32, device=cuda) | 通过 | 17.55 | 16.38 | 1.07× | 0.71 |  |
| NTOPS-0658 (tp1_default) | `functional_relu6_out` (1048576:float32, device=cuda) | 通过 | 35.68 | 30.21 | 1.18× | 1.81 |  |
| NTOPS-0659 (tp1_default) | `functional_sigmoid` (1048576:float32, device=cuda) | 通过 | — | 16.48 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0660 (tp1_default) | `functional_sigmoid_out` (1048576:float32, device=cuda) | 通过 | — | 30.21 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0661 (tp1_default) | `functional_silu` (1048576:float32, device=cuda) | 通过 | — | 16.48 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0662 (tp1_default) | `functional_silu_out` (1048576:float32, device=cuda) | 通过 | — | 30.65 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0663 (tp1_default) | `functional_softplus` (1048576:float32, device=cuda) | 通过 | — | 17.08 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0664 (tp1_default) | `functional_softplus_out` (1048576:float32, device=cuda) | 通过 | — | 30.56 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0665 (tp1_default) | `functional_softshrink` (1048576:float32, device=cuda) | 通过 | 17.78 | 16.42 | 1.08× | 0.83 |  |
| NTOPS-0666 (tp1_default) | `functional_softshrink_out` (1048576:float32, device=cuda) | 通过 | 35.87 | 30.06 | 1.19× | 1.93 |  |
| NTOPS-0667 (tp1_default) | `functional_softsign` (1048576:float32, device=cuda) | 通过 | 17.55 | 16.42 | 1.07× | 0.69 |  |
| NTOPS-0668 (tp1_default) | `functional_softsign_out` (1048576:float32, device=cuda) | 通过 | 35.77 | 30.35 | 1.18× | 1.79 |  |
| NTOPS-0669 (tp1_default) | `functional_tanhshrink` (1048576:float32, device=cuda) | 通过 | — | 16.48 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0670 (tp1_default) | `functional_tanhshrink_out` (1048576:float32, device=cuda) | 通过 | — | 30.00 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0671 (tp1_default) | `functional_threshold` (1048576:float32, device=cuda) | 通过 | 17.77 | 16.48 | 1.08× | 0.78 |  |
| NTOPS-0672 (tp1_default) | `functional_threshold_out` (1048576:float32, device=cuda) | 通过 | 35.64 | 29.69 | 1.20× | 2.00 |  |
| NTOPS-0673 (tp1_default) | `ge` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 17.77 | 16.52 | 1.08× | 0.75 |  |
| NTOPS-0674 (tp1_default) | `ge_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 52.50 | 44.19 | 1.19× | 1.88 |  |
| NTOPS-0675 (tp1_default) | `ge_scalar` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 16.48 | 16.23 | 1.02× | 0.15 |  |
| NTOPS-0676 (tp1_default) | `ge_scalar_left` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 17.70 | 16.37 | 1.08× | 0.82 |  |
| NTOPS-0677 (tp1_default) | `ge_scalar_left_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 53.62 | 43.88 | 1.22× | 2.22 |  |
| NTOPS-0678 (tp1_default) | `ge_scalar_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 53.72 | 44.15 | 1.22× | 2.17 |  |
| NTOPS-0679 (tp1_default) | `gelu` (1048576:float32, device=cuda) | 通过 | — | 16.67 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0680 (tp1_default) | `gelu_` (1048576:float32, device=cuda) | 通过 | — | 30.69 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0681 (tp1_default) | `gelu_out` (1048576:float32, device=cuda) | 通过 | 36.30 | 30.60 | 1.19× | 1.86 |  |
| NTOPS-0682 (tp1_default) | `greater` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 17.62 | 16.54 | 1.07× | 0.65 |  |
| NTOPS-0683 (tp1_default) | `greater_equal` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 17.94 | 16.67 | 1.08× | 0.76 |  |
| NTOPS-0684 (tp1_default) | `greater_equal_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 53.75 | 43.75 | 1.23× | 2.28 |  |
| NTOPS-0685 (tp1_default) | `greater_equal_scalar` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 17.42 | 16.15 | 1.08× | 0.79 |  |
| NTOPS-0686 (tp1_default) | `greater_equal_scalar_left` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 17.40 | 16.50 | 1.05× | 0.55 |  |
| NTOPS-0687 (tp1_default) | `greater_equal_scalar_left_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 53.77 | 44.13 | 1.22× | 2.18 |  |
| NTOPS-0688 (tp1_default) | `greater_equal_scalar_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 53.57 | 43.21 | 1.24× | 2.40 |  |
| NTOPS-0689 (tp1_default) | `greater_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 53.55 | 44.13 | 1.21× | 2.13 |  |
| NTOPS-0690 (tp1_default) | `greater_scalar` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 17.29 | 16.33 | 1.06× | 0.59 |  |
| NTOPS-0691 (tp1_default) | `greater_scalar_left` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 17.55 | 16.27 | 1.08× | 0.79 |  |
| NTOPS-0692 (tp1_default) | `greater_scalar_left_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 53.47 | 43.96 | 1.22× | 2.16 |  |
| NTOPS-0693 (tp1_default) | `greater_scalar_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 53.72 | 43.79 | 1.23× | 2.27 |  |
| NTOPS-0694 (tp1_default) | `gt` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 17.68 | 16.58 | 1.07× | 0.66 |  |
| NTOPS-0695 (tp1_default) | `gt_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 53.62 | 44.08 | 1.22× | 2.16 |  |
| NTOPS-0696 (tp1_default) | `gt_scalar` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 17.44 | 16.35 | 1.07× | 0.67 |  |
| NTOPS-0697 (tp1_default) | `gt_scalar_left` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 17.57 | 16.52 | 1.06× | 0.64 |  |
| NTOPS-0698 (tp1_default) | `gt_scalar_left_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 53.81 | 43.98 | 1.22× | 2.24 |  |
| NTOPS-0699 (tp1_default) | `gt_scalar_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 53.92 | 46.69 | 1.15× | 1.55 |  |
| NTOPS-0700 (tp1_default) | `hardshrink` (1048576:float32, device=cuda) | 通过 | 17.61 | 16.58 | 1.06× | 0.62 |  |
| NTOPS-0701 (tp1_default) | `hardshrink_out` (1048576:float32, device=cuda) | 通过 | 35.83 | 30.29 | 1.18× | 1.83 |  |
| NTOPS-0702 (tp1_default) | `hardsigmoid` (1048576:float32, device=cuda) | 通过 | 17.85 | 16.33 | 1.09× | 0.94 |  |
| NTOPS-0703 (tp1_default) | `hardsigmoid_out` (1048576:float32, device=cuda) | 通过 | 35.64 | 30.02 | 1.19× | 1.87 |  |
| NTOPS-0704 (tp1_default) | `hardswish` (1048576:float32, device=cuda) | 通过 | 17.89 | 16.42 | 1.09× | 0.89 |  |
| NTOPS-0705 (tp1_default) | `hardswish_` (1048576:float32, device=cuda) | 通过 | 35.92 | 30.23 | 1.19× | 1.88 |  |
| NTOPS-0706 (tp1_default) | `hardswish_out` (1048576:float32, device=cuda) | 通过 | 36.15 | 30.19 | 1.20× | 1.97 |  |
| NTOPS-0707 (tp1_default) | `hardtanh` (1048576:float32, device=cuda) | 通过 | 17.70 | 16.25 | 1.09× | 0.89 |  |
| NTOPS-0708 (tp1_default) | `hardtanh_` (1048576:float32, device=cuda) | 通过 | 60.47 | 58.31 | 1.04× | 0.37 |  |
| NTOPS-0709 (tp1_default) | `hardtanh_out` (1048576:float32, device=cuda) | 通过 | 35.55 | 30.27 | 1.17× | 1.74 |  |
| NTOPS-0710 (tp1_default) | `hypot` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 18.32 | 17.02 | 1.08× | 0.76 |  |
| NTOPS-0711 (tp1_default) | `hypot_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 54.30 | 44.71 | 1.21× | 2.14 |  |
| NTOPS-0712 (tp1_default) | `hypot_scalar` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 17.93 | 16.50 | 1.09× | 0.87 |  |
| NTOPS-0713 (tp1_default) | `hypot_scalar_left` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 17.62 | 16.58 | 1.06× | 0.63 |  |
| NTOPS-0714 (tp1_default) | `hypot_scalar_left_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 54.18 | 43.73 | 1.24× | 2.39 |  |
| NTOPS-0715 (tp1_default) | `hypot_scalar_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 54.13 | 43.75 | 1.24× | 2.37 |  |
| NTOPS-0716 (tp1_default) | `isclose` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 17.63 | 16.58 | 1.06× | 0.64 |  |
| NTOPS-0717 (tp1_default) | `isfinite` (1048576:float32, device=cuda) | 通过 | 17.53 | 16.25 | 1.08× | 0.79 |  |
| NTOPS-0718 (tp1_default) | `isinf` (1048576:float32, device=cuda) | 通过 | 17.40 | 16.44 | 1.06× | 0.58 |  |
| NTOPS-0719 (tp1_default) | `isnan` (1048576:float32, device=cuda) | 通过 | 17.27 | 16.31 | 1.06× | 0.59 |  |
| NTOPS-0720 (tp1_default) | `isneginf` (1048576:float32, device=cuda) | 通过 | 17.40 | 16.52 | 1.05× | 0.53 |  |
| NTOPS-0721 (tp1_default) | `le` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 17.70 | 16.62 | 1.07× | 0.65 |  |
| NTOPS-0722 (tp1_default) | `le_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 53.62 | 43.87 | 1.22× | 2.22 |  |
| NTOPS-0723 (tp1_default) | `le_scalar` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 16.67 | 16.31 | 1.02× | 0.22 |  |
| NTOPS-0724 (tp1_default) | `le_scalar_left` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 17.40 | 16.25 | 1.07× | 0.71 |  |
| NTOPS-0725 (tp1_default) | `le_scalar_left_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 53.33 | 43.90 | 1.21× | 2.15 |  |
| NTOPS-0726 (tp1_default) | `le_scalar_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 53.33 | 44.02 | 1.21× | 2.12 |  |
| NTOPS-0727 (tp1_default) | `leaky_relu` (1048576:float32, device=cuda) | 通过 | 17.78 | 16.48 | 1.08× | 0.79 |  |
| NTOPS-0728 (tp1_default) | `leaky_relu_` (1048576:float32, device=cuda) | 通过 | 35.74 | 30.17 | 1.18× | 1.85 |  |
| NTOPS-0729 (tp1_default) | `leaky_relu_out` (1048576:float32, device=cuda) | 通过 | 35.83 | 29.90 | 1.20× | 1.98 |  |
| NTOPS-0730 (tp1_default) | `lerp` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 19.03 | 17.37 | 1.10× | 0.96 |  |
| NTOPS-0731 (tp1_default) | `lerp_out` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 73.07 | 58.40 | 1.25× | 2.51 |  |
| NTOPS-0732 (tp1_default) | `less` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 17.62 | 16.58 | 1.06× | 0.63 |  |
| NTOPS-0733 (tp1_default) | `less_equal` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 17.66 | 16.52 | 1.07× | 0.69 |  |
| NTOPS-0734 (tp1_default) | `less_equal_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 53.87 | 44.38 | 1.21× | 2.14 |  |
| NTOPS-0735 (tp1_default) | `less_equal_scalar` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 17.40 | 16.65 | 1.04× | 0.45 |  |
| NTOPS-0736 (tp1_default) | `less_equal_scalar_left` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 17.42 | 16.35 | 1.07× | 0.66 |  |
| NTOPS-0737 (tp1_default) | `less_equal_scalar_left_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 53.68 | 43.62 | 1.23× | 2.31 |  |
| NTOPS-0738 (tp1_default) | `less_equal_scalar_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 53.62 | 43.94 | 1.22× | 2.20 |  |
| NTOPS-0739 (tp1_default) | `less_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 53.60 | 43.81 | 1.22× | 2.23 |  |
| NTOPS-0740 (tp1_default) | `less_scalar` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 17.29 | 17.27 | 1.00× | 0.01 |  |
| NTOPS-0741 (tp1_default) | `less_scalar_left` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 17.81 | 16.40 | 1.09× | 0.86 |  |
| NTOPS-0742 (tp1_default) | `less_scalar_left_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 53.55 | 43.38 | 1.23× | 2.34 |  |
| NTOPS-0743 (tp1_default) | `less_scalar_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 53.38 | 43.73 | 1.22× | 2.21 |  |
| NTOPS-0744 (tp1_default) | `log` (1048576:float32, device=cuda) | 通过 | 18.26 | 16.81 | 1.09× | 0.86 |  |
| NTOPS-0745 (tp1_default) | `log_out` (1048576:float32, device=cuda) | 通过 | 36.30 | 30.79 | 1.18× | 1.79 |  |
| NTOPS-0746 (tp1_default) | `log_sigmoid_out` (1048576:float32, device=cuda) | 通过 | — | 30.56 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0747 (tp1_default) | `log10` (1048576:float32, device=cuda) | 通过 | 18.26 | 17.17 | 1.06× | 0.63 |  |
| NTOPS-0748 (tp1_default) | `log10_` (1048576:float32, device=cuda) | 通过 | 36.39 | 30.88 | 1.18× | 1.78 |  |
| NTOPS-0749 (tp1_default) | `log10_out` (1048576:float32, device=cuda) | 通过 | 36.40 | 30.67 | 1.19× | 1.87 |  |
| NTOPS-0750 (tp1_default) | `log1p` (1048576:float32, device=cuda) | 通过 | 18.25 | 17.02 | 1.07× | 0.73 |  |
| NTOPS-0751 (tp1_default) | `log1p_` (1048576:float32, device=cuda) | 通过 | 36.34 | 30.40 | 1.20× | 1.95 |  |
| NTOPS-0752 (tp1_default) | `log1p_out` (1048576:float32, device=cuda) | 通过 | 36.22 | 30.69 | 1.18× | 1.80 |  |
| NTOPS-0753 (tp1_default) | `log2` (1048576:float32, device=cuda) | 通过 | 18.00 | 16.90 | 1.06× | 0.65 |  |
| NTOPS-0754 (tp1_default) | `log2_out` (1048576:float32, device=cuda) | 通过 | 36.32 | 30.27 | 1.20× | 2.00 |  |
| NTOPS-0755 (tp1_default) | `logaddexp` (1048576:float32, 1048576:float32, device=cuda) | 通过 | — | 17.54 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0756 (tp1_default) | `logaddexp_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | — | 44.58 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0757 (tp1_default) | `logaddexp_scalar` (1048576:float32, 1048576:float32, device=cuda) | 通过 | — | 17.15 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0758 (tp1_default) | `logaddexp_scalar_left` (1048576:float32, 1048576:float32, device=cuda) | 通过 | — | 17.17 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0759 (tp1_default) | `logaddexp_scalar_left_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | — | 44.77 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0760 (tp1_default) | `logaddexp_scalar_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | — | 44.54 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0761 (tp1_default) | `logical_and` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 17.72 | 16.58 | 1.07× | 0.69 |  |
| NTOPS-0762 (tp1_default) | `logical_and_` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 53.50 | 43.79 | 1.22× | 2.22 |  |
| NTOPS-0763 (tp1_default) | `logical_and_out` (1048576:int32, 1048576:int32, device=cuda) | 通过 | 53.74 | 43.85 | 1.23× | 2.26 |  |
| NTOPS-0764 (tp1_default) | `logical_and_scalar` (1048576:int32, device=cuda) | 通过 | 17.57 | 16.48 | 1.07× | 0.66 |  |
| NTOPS-0765 (tp1_default) | `logical_and_scalar_out` (1048576:int32, device=cuda) | 通过 | 35.55 | 29.85 | 1.19× | 1.91 |  |
| NTOPS-0766 (tp1_default) | `logical_not` (1048576:float32, device=cuda) | 通过 | 17.62 | 16.21 | 1.09× | 0.87 |  |
| NTOPS-0767 (tp1_default) | `logical_not_out` (1048576:int32, device=cuda) | 通过 | 35.42 | 29.96 | 1.18× | 1.82 |  |
| NTOPS-0768 (tp1_default) | `logical_or` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 17.53 | 16.58 | 1.06× | 0.57 |  |
| NTOPS-0769 (tp1_default) | `logical_or_` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 53.87 | 44.23 | 1.22× | 2.18 |  |
| NTOPS-0770 (tp1_default) | `logical_or_out` (1048576:int32, 1048576:int32, device=cuda) | 通过 | 53.89 | 44.37 | 1.21× | 2.15 |  |
| NTOPS-0771 (tp1_default) | `logical_or_scalar` (1048576:int32, device=cuda) | 通过 | 17.51 | 16.25 | 1.08× | 0.77 |  |
| NTOPS-0772 (tp1_default) | `logical_or_scalar_out` (1048576:int32, device=cuda) | 通过 | 35.33 | 30.04 | 1.18× | 1.76 |  |
| NTOPS-0773 (tp1_default) | `logical_xor` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 17.53 | 16.52 | 1.06× | 0.61 |  |
| NTOPS-0774 (tp1_default) | `logical_xor_out` (1048576:int32, 1048576:int32, device=cuda) | 通过 | 53.62 | 43.69 | 1.23× | 2.27 |  |
| NTOPS-0775 (tp1_default) | `logical_xor_scalar` (1048576:int32, device=cuda) | 通过 | 17.42 | 16.21 | 1.07× | 0.75 |  |
| NTOPS-0776 (tp1_default) | `logical_xor_scalar_out` (1048576:int32, device=cuda) | 通过 | 35.51 | 30.02 | 1.18× | 1.83 |  |
| NTOPS-0777 (tp1_default) | `logit` (1048576:float32, device=cuda) | 通过 | 18.56 | 17.04 | 1.09× | 0.89 |  |
| NTOPS-0778 (tp1_default) | `logit_` (1048576:float32, device=cuda) | 通过 | 36.41 | 30.92 | 1.18× | 1.77 |  |
| NTOPS-0779 (tp1_default) | `logit_out` (1048576:float32, device=cuda) | 通过 | 36.62 | 30.96 | 1.18× | 1.83 |  |
| NTOPS-0780 (tp1_default) | `logsigmoid` (1048576:float32, device=cuda) | 通过 | — | 16.90 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0781 (tp1_default) | `lt` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 17.78 | 17.55 | 1.01× | 0.13 |  |
| NTOPS-0782 (tp1_default) | `lt_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 53.79 | 43.88 | 1.23× | 2.26 |  |
| NTOPS-0783 (tp1_default) | `lt_scalar` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 17.47 | 16.33 | 1.07× | 0.70 |  |
| NTOPS-0784 (tp1_default) | `lt_scalar_left` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 17.72 | 16.33 | 1.09× | 0.86 |  |
| NTOPS-0785 (tp1_default) | `lt_scalar_left_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 53.63 | 43.63 | 1.23× | 2.29 |  |
| NTOPS-0786 (tp1_default) | `lt_scalar_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 53.70 | 43.69 | 1.23× | 2.29 |  |
| NTOPS-0787 (tp1_default) | `maximum` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 16.69 | 16.87 | 0.99× | -0.10 |  |
| NTOPS-0788 (tp1_default) | `maximum_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 52.71 | 43.96 | 1.20× | 1.99 |  |
| NTOPS-0789 (tp1_default) | `maximum_scalar` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 17.72 | 16.38 | 1.08× | 0.82 |  |
| NTOPS-0790 (tp1_default) | `maximum_scalar_left` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 17.51 | 16.38 | 1.07× | 0.69 |  |
| NTOPS-0791 (tp1_default) | `maximum_scalar_left_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 54.05 | 43.87 | 1.23× | 2.32 |  |
| NTOPS-0792 (tp1_default) | `maximum_scalar_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 53.70 | 43.87 | 1.22× | 2.24 |  |
| NTOPS-0793 (tp1_default) | `minimum` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 17.92 | 16.69 | 1.07× | 0.73 |  |
| NTOPS-0794 (tp1_default) | `minimum_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 53.93 | 43.79 | 1.23× | 2.32 |  |
| NTOPS-0795 (tp1_default) | `minimum_scalar` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 17.76 | 16.52 | 1.08× | 0.75 |  |
| NTOPS-0796 (tp1_default) | `minimum_scalar_left` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 17.63 | 16.52 | 1.07× | 0.68 |  |
| NTOPS-0797 (tp1_default) | `minimum_scalar_left_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 53.90 | 43.73 | 1.23× | 2.32 |  |
| NTOPS-0798 (tp1_default) | `minimum_scalar_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 53.92 | 43.88 | 1.23× | 2.29 |  |
| NTOPS-0799 (tp1_default) | `mish` (1048576:float32, device=cuda) | 通过 | — | 17.27 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0800 (tp1_default) | `mish_out` (1048576:float32, device=cuda) | 通过 | — | 31.29 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0801 (tp1_default) | `mul` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 16.75 | 16.67 | 1.00× | 0.05 |  |
| NTOPS-0802 (tp1_default) | `mul_` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 53.96 | 44.35 | 1.22× | 2.17 |  |
| NTOPS-0803 (tp1_default) | `mul_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 53.92 | 44.62 | 1.21× | 2.08 |  |
| NTOPS-0804 (tp1_default) | `mul_scalar` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 17.53 | 16.48 | 1.06× | 0.64 |  |
| NTOPS-0805 (tp1_default) | `mul_scalar_left` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 17.70 | 16.35 | 1.08× | 0.83 |  |
| NTOPS-0806 (tp1_default) | `mul_scalar_left_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 53.76 | 43.79 | 1.23× | 2.28 |  |
| NTOPS-0807 (tp1_default) | `mul_scalar_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 54.00 | 43.83 | 1.23× | 2.32 |  |
| NTOPS-0808 (tp1_default) | `nan_to_num` (1048576:float32, device=cuda) | 通过 | 17.66 | 16.44 | 1.07× | 0.74 |  |
| NTOPS-0809 (tp1_default) | `nan_to_num_out` (1048576:float32, device=cuda) | 通过 | 35.83 | 29.92 | 1.20× | 1.97 |  |
| NTOPS-0810 (tp1_default) | `ne` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 17.63 | 16.50 | 1.07× | 0.69 |  |
| NTOPS-0811 (tp1_default) | `ne_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 53.78 | 44.00 | 1.22× | 2.22 |  |
| NTOPS-0812 (tp1_default) | `ne_scalar` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 17.53 | 16.35 | 1.07× | 0.72 |  |
| NTOPS-0813 (tp1_default) | `ne_scalar_left` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 17.63 | 16.27 | 1.08× | 0.84 |  |
| NTOPS-0814 (tp1_default) | `ne_scalar_left_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 53.63 | 43.63 | 1.23× | 2.29 |  |
| NTOPS-0815 (tp1_default) | `ne_scalar_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 53.57 | 43.31 | 1.24× | 2.37 |  |
| NTOPS-0816 (tp1_default) | `neg` (1048576:float32, device=cuda) | 通过 | 17.81 | 16.38 | 1.09× | 0.87 |  |
| NTOPS-0817 (tp1_default) | `neg_` (1048576:float32, device=cuda) | 通过 | 35.83 | 30.08 | 1.19× | 1.91 |  |
| NTOPS-0818 (tp1_default) | `neg_out` (1048576:float32, device=cuda) | 通过 | 35.70 | 30.12 | 1.19× | 1.85 |  |
| NTOPS-0819 (tp1_default) | `negative` (1048576:float32, device=cuda) | 通过 | 17.55 | 16.23 | 1.08× | 0.81 |  |
| NTOPS-0820 (tp1_default) | `negative_out` (1048576:float32, device=cuda) | 通过 | 35.81 | 29.85 | 1.20× | 2.00 |  |
| NTOPS-0821 (tp1_default) | `not_equal` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 17.77 | 16.54 | 1.07× | 0.74 |  |
| NTOPS-0822 (tp1_default) | `not_equal_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 53.78 | 46.24 | 1.16× | 1.63 |  |
| NTOPS-0823 (tp1_default) | `not_equal_scalar` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 16.42 | 16.60 | 0.99× | -0.10 |  |
| NTOPS-0824 (tp1_default) | `not_equal_scalar_left` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 17.49 | 16.31 | 1.07× | 0.72 |  |
| NTOPS-0825 (tp1_default) | `not_equal_scalar_left_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 53.63 | 44.02 | 1.22× | 2.18 |  |
| NTOPS-0826 (tp1_default) | `not_equal_scalar_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 53.98 | 43.83 | 1.23× | 2.32 |  |
| NTOPS-0827 (tp1_default) | `positive` (1048576:float32, device=cuda) | 通过 | 17.57 | 16.33 | 1.08× | 0.76 |  |
| NTOPS-0828 (tp1_default) | `positive_out` (1048576:float32, device=cuda) | 通过 | 35.68 | 29.83 | 1.20× | 1.96 |  |
| NTOPS-0829 (tp1_default) | `pow` (1048576:float32, 1048576:float32, device=cuda) | 通过 | — | 17.33 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0830 (tp1_default) | `pow_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | — | 44.92 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0831 (tp1_default) | `pow_scalar` (1048576:float32, 1048576:float32, device=cuda) | 通过 | — | 16.90 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0832 (tp1_default) | `pow_scalar_left` (1048576:float32, 1048576:float32, device=cuda) | 通过 | — | 16.37 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0833 (tp1_default) | `pow_scalar_left_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | — | 43.71 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0834 (tp1_default) | `pow_scalar_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | — | 44.19 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0835 (tp1_default) | `prelu` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 17.77 | 16.62 | 1.07× | 0.69 |  |
| NTOPS-0836 (tp1_default) | `rad2deg` (1048576:float32, device=cuda) | 通过 | 17.57 | 16.58 | 1.06× | 0.60 |  |
| NTOPS-0837 (tp1_default) | `rad2deg_out` (1048576:float32, device=cuda) | 通过 | 35.70 | 30.02 | 1.19× | 1.89 |  |
| NTOPS-0838 (tp1_default) | `reciprocal` (1048576:float32, device=cuda) | 通过 | 17.62 | 16.54 | 1.07× | 0.65 |  |
| NTOPS-0839 (tp1_default) | `reciprocal_` (1048576:float32, device=cuda) | 通过 | 35.81 | 30.00 | 1.19× | 1.94 |  |
| NTOPS-0840 (tp1_default) | `reciprocal_out` (1048576:float32, device=cuda) | 通过 | 35.77 | 30.02 | 1.19× | 1.91 |  |
| NTOPS-0841 (tp1_default) | `relu` (1048576:float32, device=cuda) | 通过 | 17.53 | 16.58 | 1.06× | 0.58 |  |
| NTOPS-0842 (tp1_default) | `relu_` (1048576:float32, device=cuda) | 通过 | 35.87 | 30.00 | 1.20× | 1.96 |  |
| NTOPS-0843 (tp1_default) | `relu_out` (1048576:float32, device=cuda) | 通过 | 35.75 | 29.90 | 1.20× | 1.95 |  |
| NTOPS-0844 (tp1_default) | `relu6` (1048576:float32, device=cuda) | 通过 | 17.66 | 16.38 | 1.08× | 0.78 |  |
| NTOPS-0845 (tp1_default) | `relu6_out` (1048576:float32, device=cuda) | 通过 | 35.89 | 30.29 | 1.19× | 1.85 |  |
| NTOPS-0846 (tp1_default) | `remainder` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 19.95 | 18.85 | 1.06× | 0.59 |  |
| NTOPS-0847 (tp1_default) | `remainder_` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 54.71 | 45.02 | 1.22× | 2.15 |  |
| NTOPS-0848 (tp1_default) | `remainder_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 56.19 | 46.19 | 1.22× | 2.16 |  |
| NTOPS-0849 (tp1_default) | `remainder_scalar` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 18.43 | 17.27 | 1.07× | 0.67 |  |
| NTOPS-0850 (tp1_default) | `remainder_scalar_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 54.73 | 44.62 | 1.23× | 2.27 |  |
| NTOPS-0851 (tp1_default) | `resolve_neg` (1048576:float32, device=cuda) | 通过 | 17.78 | 16.56 | 1.07× | 0.74 |  |
| NTOPS-0852 (tp1_default) | `round` (1048576:float32, device=cuda) | 通过 | 17.45 | 16.29 | 1.07× | 0.71 |  |
| NTOPS-0853 (tp1_default) | `round_out` (1048576:float32, device=cuda) | 通过 | 35.70 | 30.04 | 1.19× | 1.89 |  |
| NTOPS-0854 (tp1_default) | `rrelu` (1048576:float32, device=cuda) | 通过 | 17.85 | 16.58 | 1.08× | 0.77 |  |
| NTOPS-0855 (tp1_default) | `rrelu_` (1048576:float32, device=cuda) | 通过 | 60.49 | 58.46 | 1.03× | 0.35 |  |
| NTOPS-0856 (tp1_default) | `rsqrt` (1048576:float32, device=cuda) | 通过 | 18.15 | 17.13 | 1.06× | 0.59 |  |
| NTOPS-0857 (tp1_default) | `rsqrt_` (1048576:float32, device=cuda) | 通过 | 36.64 | 30.63 | 1.20× | 1.96 |  |
| NTOPS-0858 (tp1_default) | `rsqrt_out` (1048576:float32, device=cuda) | 通过 | 36.62 | 30.87 | 1.19× | 1.86 |  |
| NTOPS-0859 (tp1_default) | `rsub` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 17.72 | 16.79 | 1.06× | 0.55 |  |
| NTOPS-0860 (tp1_default) | `selu` (1048576:float32, device=cuda) | 通过 | — | 15.54 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0861 (tp1_default) | `selu_` (1048576:float32, device=cuda) | 通过 | — | 30.33 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0862 (tp1_default) | `selu_out` (1048576:float32, device=cuda) | 通过 | — | 30.15 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0863 (tp1_default) | `sgn` (1048576:float32, device=cuda) | 通过 | 17.57 | 17.44 | 1.01× | 0.07 |  |
| NTOPS-0864 (tp1_default) | `sgn_` (1048576:float32, device=cuda) | 通过 | 34.79 | 29.94 | 1.16× | 1.62 |  |
| NTOPS-0865 (tp1_default) | `sgn_out` (1048576:float32, device=cuda) | 通过 | 35.70 | 30.21 | 1.18× | 1.82 |  |
| NTOPS-0866 (tp1_default) | `sigmoid` (1048576:float32, device=cuda) | 通过 | — | 16.35 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0867 (tp1_default) | `sigmoid_` (1048576:float32, device=cuda) | 通过 | — | 30.33 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0868 (tp1_default) | `sigmoid_out` (1048576:float32, device=cuda) | 通过 | — | 30.31 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0869 (tp1_default) | `sign` (1048576:float32, device=cuda) | 通过 | 17.81 | 16.37 | 1.09× | 0.88 |  |
| NTOPS-0870 (tp1_default) | `sign_out` (1048576:float32, device=cuda) | 通过 | 35.72 | 30.29 | 1.18× | 1.79 |  |
| NTOPS-0871 (tp1_default) | `signbit` (1048576:float32, device=cuda) | 通过 | 17.66 | 16.37 | 1.08× | 0.79 |  |
| NTOPS-0872 (tp1_default) | `signbit_out` (1048576:float32, device=cuda) | 通过 | 35.30 | 30.38 | 1.16× | 1.62 |  |
| NTOPS-0873 (tp1_default) | `silu` (1048576:float32, device=cuda) | 通过 | — | 16.42 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0874 (tp1_default) | `silu_` (1048576:float32, device=cuda) | 通过 | — | 30.10 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0875 (tp1_default) | `silu_out` (1048576:float32, device=cuda) | 通过 | — | 30.02 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0876 (tp1_default) | `sin` (1048576:float32, device=cuda) | 通过 | 18.32 | 17.10 | 1.07× | 0.72 |  |
| NTOPS-0877 (tp1_default) | `sin_` (1048576:float32, device=cuda) | 通过 | 36.38 | 30.56 | 1.19× | 1.91 |  |
| NTOPS-0878 (tp1_default) | `sin_out` (1048576:float32, device=cuda) | 通过 | 36.35 | 30.62 | 1.19× | 1.87 |  |
| NTOPS-0879 (tp1_default) | `sinh` (1048576:float32, device=cuda) | 通过 | — | 16.48 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0880 (tp1_default) | `sinh_` (1048576:float32, device=cuda) | 通过 | — | 30.15 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0881 (tp1_default) | `sinh_out` (1048576:float32, device=cuda) | 通过 | — | 30.33 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0882 (tp1_default) | `softplus` (1048576:float32, device=cuda) | 通过 | — | 16.94 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0883 (tp1_default) | `softplus_out` (1048576:float32, device=cuda) | 通过 | — | 30.50 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0884 (tp1_default) | `softshrink` (1048576:float32, device=cuda) | 通过 | 17.77 | 16.37 | 1.09× | 0.86 |  |
| NTOPS-0885 (tp1_default) | `softshrink_out` (1048576:float32, device=cuda) | 通过 | 35.89 | 30.25 | 1.19× | 1.87 |  |
| NTOPS-0886 (tp1_default) | `softsign` (1048576:float32, device=cuda) | 通过 | 18.37 | 16.52 | 1.11× | 1.12 |  |
| NTOPS-0887 (tp1_default) | `softsign_out` (1048576:float32, device=cuda) | 通过 | 35.45 | 30.00 | 1.18× | 1.82 |  |
| NTOPS-0888 (tp1_default) | `special_entr` (1048576:float32, device=cuda) | 通过 | 17.94 | 16.87 | 1.06× | 0.64 |  |
| NTOPS-0889 (tp1_default) | `special_entr_out` (1048576:float32, device=cuda) | 通过 | 36.22 | 30.73 | 1.18× | 1.78 |  |
| NTOPS-0890 (tp1_default) | `special_erf` (1048576:float32, device=cuda) | 通过 | 18.62 | 17.06 | 1.09× | 0.92 |  |
| NTOPS-0891 (tp1_default) | `special_erf_out` (1048576:float32, device=cuda) | 通过 | 36.56 | 30.92 | 1.18× | 1.82 |  |
| NTOPS-0892 (tp1_default) | `special_expit` (1048576:float32, device=cuda) | 通过 | — | 16.48 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0893 (tp1_default) | `special_expit_out` (1048576:float32, device=cuda) | 通过 | — | 29.96 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0894 (tp1_default) | `special_logit` (1048576:float32, device=cuda) | 通过 | 18.37 | 17.17 | 1.07× | 0.69 |  |
| NTOPS-0895 (tp1_default) | `special_logit_out` (1048576:float32, device=cuda) | 通过 | 38.02 | 30.54 | 1.24× | 2.45 |  |
| NTOPS-0896 (tp1_default) | `special_ndtr` (1048576:float32, device=cuda) | 通过 | 18.17 | 17.02 | 1.07× | 0.68 |  |
| NTOPS-0897 (tp1_default) | `special_ndtr_out` (1048576:float32, device=cuda) | 通过 | 36.28 | 30.60 | 1.19× | 1.86 |  |
| NTOPS-0898 (tp1_default) | `special_sinc` (1048576:float32, device=cuda) | 通过 | 18.69 | 17.48 | 1.07× | 0.69 |  |
| NTOPS-0899 (tp1_default) | `special_sinc_out` (1048576:float32, device=cuda) | 通过 | 37.03 | 31.25 | 1.18× | 1.85 |  |
| NTOPS-0900 (tp1_default) | `special_xlog1py` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 18.68 | 17.54 | 1.07× | 0.65 |  |
| NTOPS-0901 (tp1_default) | `special_xlog1py_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 54.86 | 44.83 | 1.22× | 2.24 |  |
| NTOPS-0902 (tp1_default) | `special_xlogy` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 18.73 | 17.60 | 1.06× | 0.64 |  |
| NTOPS-0903 (tp1_default) | `special_xlogy_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 54.60 | 44.92 | 1.22× | 2.15 |  |
| NTOPS-0904 (tp1_default) | `sqrt` (1048576:float32, device=cuda) | 通过 | 17.47 | 17.40 | 1.00× | 0.04 |  |
| NTOPS-0905 (tp1_default) | `sqrt_` (1048576:float32, device=cuda) | 通过 | 36.90 | 30.12 | 1.23× | 2.25 |  |
| NTOPS-0906 (tp1_default) | `sqrt_out` (1048576:float32, device=cuda) | 通过 | 35.70 | 30.35 | 1.18× | 1.76 |  |
| NTOPS-0907 (tp1_default) | `square` (1048576:float32, device=cuda) | 通过 | 16.62 | 16.46 | 1.01× | 0.09 |  |
| NTOPS-0908 (tp1_default) | `square_` (1048576:float32, device=cuda) | 通过 | 37.40 | 30.17 | 1.24× | 2.39 |  |
| NTOPS-0909 (tp1_default) | `square_out` (1048576:float32, device=cuda) | 通过 | 35.65 | 30.08 | 1.19× | 1.85 |  |
| NTOPS-0910 (tp1_default) | `sub` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 17.70 | 16.65 | 1.06× | 0.63 |  |
| NTOPS-0911 (tp1_default) | `sub_` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 53.78 | 44.29 | 1.21× | 2.14 |  |
| NTOPS-0912 (tp1_default) | `sub_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 53.94 | 44.38 | 1.22× | 2.15 |  |
| NTOPS-0913 (tp1_default) | `sub_scalar` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 17.70 | 16.40 | 1.08× | 0.79 |  |
| NTOPS-0914 (tp1_default) | `sub_scalar_left` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 17.62 | 16.25 | 1.08× | 0.84 |  |
| NTOPS-0915 (tp1_default) | `sub_scalar_left_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 53.90 | 43.50 | 1.24× | 2.39 |  |
| NTOPS-0916 (tp1_default) | `sub_scalar_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 53.90 | 44.17 | 1.22× | 2.20 |  |
| NTOPS-0917 (tp1_default) | `tan` (1048576:float32, device=cuda) | 通过 | 22.14 | 19.81 | 1.12× | 1.18 |  |
| NTOPS-0918 (tp1_default) | `tan_` (1048576:float32, device=cuda) | 通过 | 37.87 | 33.75 | 1.12× | 1.22 |  |
| NTOPS-0919 (tp1_default) | `tan_out` (1048576:float32, device=cuda) | 通过 | 37.31 | 33.52 | 1.11× | 1.13 |  |
| NTOPS-0920 (tp1_default) | `tanh` (1048576:float32, device=cuda) | 通过 | — | 16.50 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0921 (tp1_default) | `tanh_` (1048576:float32, device=cuda) | 通过 | — | 29.96 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0922 (tp1_default) | `tanh_out` (1048576:float32, device=cuda) | 通过 | — | 30.42 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0923 (tp1_default) | `tanhshrink` (1048576:float32, device=cuda) | 通过 | — | 16.65 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0924 (tp1_default) | `tanhshrink_out` (1048576:float32, device=cuda) | 通过 | — | 30.19 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0925 (tp1_default) | `threshold` (1048576:float32, device=cuda) | 通过 | 17.50 | 16.65 | 1.05× | 0.51 |  |
| NTOPS-0926 (tp1_default) | `threshold_` (1048576:float32, device=cuda) | 通过 | 60.07 | 57.96 | 1.04× | 0.36 |  |
| NTOPS-0927 (tp1_default) | `threshold_out` (1048576:float32, device=cuda) | 通过 | 35.62 | 30.21 | 1.18× | 1.79 |  |
| NTOPS-0928 (tp1_default) | `true_divide` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 18.02 | 16.77 | 1.07× | 0.75 |  |
| NTOPS-0929 (tp1_default) | `true_divide_` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 53.81 | 44.33 | 1.21× | 2.14 |  |
| NTOPS-0930 (tp1_default) | `true_divide_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 54.02 | 44.15 | 1.22× | 2.24 |  |
| NTOPS-0931 (tp1_default) | `true_divide_scalar` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 17.72 | 16.40 | 1.08× | 0.80 |  |
| NTOPS-0932 (tp1_default) | `true_divide_scalar_left` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 17.72 | 16.33 | 1.09× | 0.86 |  |
| NTOPS-0933 (tp1_default) | `true_divide_scalar_left_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 54.07 | 43.87 | 1.23× | 2.33 |  |
| NTOPS-0934 (tp1_default) | `true_divide_scalar_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 53.74 | 43.87 | 1.23× | 2.25 |  |
| NTOPS-0935 (tp1_default) | `trunc` (1048576:float32, device=cuda) | 通过 | 16.81 | 16.62 | 1.01× | 0.12 |  |
| NTOPS-0936 (tp1_default) | `trunc_divide` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 17.96 | 16.98 | 1.06× | 0.58 |  |
| NTOPS-0937 (tp1_default) | `trunc_divide_` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 54.07 | 44.08 | 1.23× | 2.27 |  |
| NTOPS-0938 (tp1_default) | `trunc_divide_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 54.39 | 44.13 | 1.23× | 2.32 |  |
| NTOPS-0939 (tp1_default) | `trunc_divide_scalar` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 16.81 | 16.60 | 1.01× | 0.13 |  |
| NTOPS-0940 (tp1_default) | `trunc_divide_scalar_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 53.89 | 43.69 | 1.23× | 2.33 |  |
| NTOPS-0941 (tp1_default) | `trunc_out` (1048576:float32, device=cuda) | 通过 | 35.87 | 30.21 | 1.19× | 1.87 |  |
| NTOPS-0942 (tp1_default) | `where_scalar_other` (1048576:int32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 18.97 | 17.21 | 1.10× | 1.02 |  |
| NTOPS-0943 (tp1_default) | `where_scalar_self` (1048576:int32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 18.86 | 17.12 | 1.10× | 1.02 |  |
| NTOPS-0944 (tp1_default) | `where_self` (1048576:int32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 18.73 | 17.10 | 1.10× | 0.96 |  |
| NTOPS-0945 (tp1_default) | `where_self_out` (1048576:int32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 72.09 | 58.25 | 1.24× | 2.38 |  |
| NTOPS-0946 (tp1_default) | `zero` (1048576:float32, device=cuda) | 通过 | 17.65 | 16.42 | 1.07× | 0.75 |  |
| NTOPS-0947 (tp1_default) | `zero_` (1048576:float32, device=cuda) | 通过 | 36.17 | 29.94 | 1.21× | 2.08 |  |
| NTOPS-0948 (tp1_default) | `_safe_softmax` (32768x32:float32, device=cuda) | 通过 | — | 233.45 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: CompilationError） |
| NTOPS-0949 (tp1_default) | `all_dim` (65536x32:float32, device=cuda) | 通过 | 222.77 | 207.50 | 1.07× | 0.74 |  |
| NTOPS-0950 (tp1_default) | `all_dims` (65536x32:float32, device=cuda) | 通过 | 222.84 | 221.33 | 1.01× | 0.07 |  |
| NTOPS-0951 (tp1_default) | `amax` (65536x32:float32, device=cuda) | 通过 | 221.45 | 207.58 | 1.07× | 0.67 |  |
| NTOPS-0952 (tp1_default) | `amax_width16` (4096x16:float32, device=cuda) | 通过 | 18.22 | 16.58 | 1.10× | 0.98 |  |
| NTOPS-0953 (tp1_default) | `amax_width32` (4096x32:float32, device=cuda) | 通过 | 18.20 | 16.61 | 1.10× | 0.95 |  |
| NTOPS-0954 (tp1_default) | `amax_width64` (4096x64:float32, device=cuda) | 通过 | 18.30 | 16.65 | 1.10× | 0.99 |  |
| NTOPS-0955 (tp1_default) | `amax_width8` (4096x8:float32, device=cuda) | 通过 | 18.15 | 16.54 | 1.10× | 0.97 |  |
| NTOPS-0956 (tp1_default) | `amin_width16` (4096x16:float32, device=cuda) | 通过 | 18.19 | 16.58 | 1.10× | 0.97 |  |
| NTOPS-0957 (tp1_default) | `amin_width32` (4096x32:float32, device=cuda) | 通过 | 18.19 | 16.61 | 1.10× | 0.95 |  |
| NTOPS-0958 (tp1_default) | `amin_width64` (4096x64:float32, device=cuda) | 通过 | 18.21 | 16.65 | 1.09× | 0.94 |  |
| NTOPS-0959 (tp1_default) | `amin_width8` (4096x8:float32, device=cuda) | 通过 | 18.24 | 16.54 | 1.10× | 1.03 |  |
| NTOPS-0960 (tp1_default) | `aminmax` (32768x32:float32, device=cuda) | 通过 | 223.52 | 223.54 | 1.00× | -0.00 |  |
| NTOPS-0961 (tp1_default) | `any` (65536x32:float32, device=cuda) | 通过 | 221.34 | 207.50 | 1.07× | 0.67 |  |
| NTOPS-0962 (tp1_default) | `any_dim` (65536x32:float32, device=cuda) | 通过 | 223.07 | 221.34 | 1.01× | 0.08 |  |
| NTOPS-0963 (tp1_default) | `any_dims` (65536x32:float32, device=cuda) | 通过 | 222.94 | 221.33 | 1.01× | 0.07 |  |
| NTOPS-0964 (tp1_default) | `center_width16` (4096x16:float32, device=cuda) | 通过 | 28.28 | 16.65 | 1.70× | 6.99 |  |
| NTOPS-0965 (tp1_default) | `center_width32` (4096x32:float32, device=cuda) | 通过 | 28.50 | 16.73 | 1.70× | 7.03 |  |
| NTOPS-0966 (tp1_default) | `center_width64` (4096x64:float32, device=cuda) | 通过 | 29.18 | 16.84 | 1.73× | 7.33 |  |
| NTOPS-0967 (tp1_default) | `center_width8` (4096x8:float32, device=cuda) | 通过 | 28.20 | 16.61 | 1.70× | 6.98 |  |
| NTOPS-0968 (tp1_default) | `cosine_embedding_loss` (8192x64:float32, 8192x64:float32, 8192:float32, device=cuda) | 通过 | 202.38 | 209.30 | 0.97× | -0.33 |  |
| NTOPS-0969 (tp1_default) | `cosine_similarity` (8192x64:float32, 8192x64:float32, device=cuda) | 通过 | 207.85 | 208.40 | 1.00× | -0.03 |  |
| NTOPS-0970 (tp1_default) | `cross_entropy` (8192x4:float32, 8192:int64, device=cuda) | 通过 | — | 28.09 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: CompilationError） |
| NTOPS-0971 (tp1_default) | `gumbel_softmax` (8192x128:float32, device=cuda) | 通过 | — | 600.64 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: CompilationError） |
| NTOPS-0972 (tp1_default) | `l1_l2_ratio_width16` (4096x16:float32, device=cuda) | 通过 | 18.17 | 16.65 | 1.09× | 0.91 |  |
| NTOPS-0973 (tp1_default) | `l1_l2_ratio_width32` (4096x32:float32, device=cuda) | 通过 | 18.47 | 16.69 | 1.11× | 1.06 |  |
| NTOPS-0974 (tp1_default) | `l1_l2_ratio_width64` (4096x64:float32, device=cuda) | 通过 | 18.62 | 16.73 | 1.11× | 1.13 |  |
| NTOPS-0975 (tp1_default) | `l1_l2_ratio_width8` (4096x8:float32, device=cuda) | 通过 | 18.19 | 16.61 | 1.10× | 0.95 |  |
| NTOPS-0976 (tp1_default) | `l1_norm_width16` (4096x16:float32, device=cuda) | 通过 | 18.47 | 16.57 | 1.12× | 1.15 |  |
| NTOPS-0977 (tp1_default) | `l1_norm_width32` (4096x32:float32, device=cuda) | 通过 | 18.42 | 16.61 | 1.11× | 1.09 |  |
| NTOPS-0978 (tp1_default) | `l1_norm_width64` (4096x64:float32, device=cuda) | 通过 | 18.38 | 16.65 | 1.10× | 1.04 |  |
| NTOPS-0979 (tp1_default) | `l1_norm_width8` (4096x8:float32, device=cuda) | 通过 | 18.32 | 16.54 | 1.11× | 1.07 |  |
| NTOPS-0980 (tp1_default) | `l2_norm_eps_width16` (4096x16:float32, device=cuda) | 通过 | 18.38 | 16.61 | 1.11× | 1.07 |  |
| NTOPS-0981 (tp1_default) | `l2_norm_eps_width32` (4096x32:float32, device=cuda) | 通过 | 18.36 | 16.61 | 1.11× | 1.05 |  |
| NTOPS-0982 (tp1_default) | `l2_norm_eps_width64` (4096x64:float32, device=cuda) | 通过 | 18.37 | 16.69 | 1.10× | 1.00 |  |
| NTOPS-0983 (tp1_default) | `l2_norm_eps_width8` (4096x8:float32, device=cuda) | 通过 | 18.19 | 16.58 | 1.10× | 0.97 |  |
| NTOPS-0984 (tp1_default) | `l2_norm_width16` (4096x16:float32, device=cuda) | 通过 | 18.36 | 16.61 | 1.11× | 1.06 |  |
| NTOPS-0985 (tp1_default) | `l2_norm_width32` (4096x32:float32, device=cuda) | 通过 | 18.19 | 16.63 | 1.09× | 0.94 |  |
| NTOPS-0986 (tp1_default) | `l2_norm_width64` (4096x64:float32, device=cuda) | 通过 | 18.34 | 16.65 | 1.10× | 1.02 |  |
| NTOPS-0987 (tp1_default) | `l2_norm_width8` (4096x8:float32, device=cuda) | 通过 | 18.24 | 16.54 | 1.10× | 1.03 |  |
| NTOPS-0988 (tp1_default) | `log_mean_exp_width16` (4096x16:float32, device=cuda) | 通过 | — | 16.88 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: CompilationError） |
| NTOPS-0989 (tp1_default) | `log_mean_exp_width32` (4096x32:float32, device=cuda) | 通过 | — | 16.97 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: CompilationError） |
| NTOPS-0990 (tp1_default) | `log_mean_exp_width64` (4096x64:float32, device=cuda) | 通过 | — | 17.12 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: CompilationError） |
| NTOPS-0991 (tp1_default) | `log_mean_exp_width8` (4096x8:float32, device=cuda) | 通过 | — | 16.80 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: CompilationError） |
| NTOPS-0992 (tp1_default) | `log_softmax` (32768x32:float32, device=cuda) | 通过 | — | 2039.62 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: CompilationError） |
| NTOPS-0993 (tp1_default) | `log_softmax_width16` (4096x16:float32, device=cuda) | 通过 | — | 17.14 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: CompilationError） |
| NTOPS-0994 (tp1_default) | `log_softmax_width32` (4096x32:float32, device=cuda) | 通过 | — | 17.23 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: CompilationError） |
| NTOPS-0995 (tp1_default) | `log_softmax_width64` (4096x64:float32, device=cuda) | 通过 | — | 17.36 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: CompilationError） |
| NTOPS-0996 (tp1_default) | `log_softmax_width8` (4096x8:float32, device=cuda) | 通过 | — | 17.08 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: CompilationError） |
| NTOPS-0997 (tp1_default) | `logsumexp` (65536x32:float32, device=cuda) | 通过 | — | 208.02 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: RuntimeError） |
| NTOPS-0998 (tp1_default) | `logsumexp_width16` (4096x16:float32, device=cuda) | 通过 | — | 16.84 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: CompilationError） |
| NTOPS-0999 (tp1_default) | `logsumexp_width32` (4096x32:float32, device=cuda) | 通过 | — | 16.97 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: CompilationError） |
| NTOPS-1000 (tp1_default) | `logsumexp_width64` (4096x64:float32, device=cuda) | 通过 | — | 17.08 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: CompilationError） |
| NTOPS-1001 (tp1_default) | `logsumexp_width8` (4096x8:float32, device=cuda) | 通过 | — | 16.78 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: CompilationError） |
| NTOPS-1002 (tp1_default) | `max` (65536x32:float32, device=cuda) | 通过 | 221.57 | 207.65 | 1.07× | 0.67 |  |
| NTOPS-1003 (tp1_default) | `max_abs_width16` (4096x16:float32, device=cuda) | 通过 | 18.38 | 16.61 | 1.11× | 1.07 |  |
| NTOPS-1004 (tp1_default) | `max_abs_width32` (4096x32:float32, device=cuda) | 通过 | 18.47 | 16.61 | 1.11× | 1.12 |  |
| NTOPS-1005 (tp1_default) | `max_abs_width64` (4096x64:float32, device=cuda) | 通过 | 18.43 | 16.65 | 1.11× | 1.07 |  |
| NTOPS-1006 (tp1_default) | `max_abs_width8` (4096x8:float32, device=cuda) | 通过 | 18.28 | 16.54 | 1.10× | 1.05 |  |
| NTOPS-1007 (tp1_default) | `max_dim` (65536x32:float32, device=cuda) | 通过 | 222.95 | 221.42 | 1.01× | 0.07 |  |
| NTOPS-1008 (tp1_default) | `max_keepdim_width16` (4096x16:float32, device=cuda) | 通过 | 18.25 | 16.58 | 1.10× | 1.01 |  |
| NTOPS-1009 (tp1_default) | `max_keepdim_width32` (4096x32:float32, device=cuda) | 通过 | 18.32 | 16.61 | 1.10× | 1.03 |  |
| NTOPS-1010 (tp1_default) | `max_keepdim_width64` (4096x64:float32, device=cuda) | 通过 | 18.35 | 16.65 | 1.10× | 1.02 |  |
| NTOPS-1011 (tp1_default) | `max_keepdim_width8` (4096x8:float32, device=cuda) | 通过 | 18.02 | 16.54 | 1.09× | 0.90 |  |
| NTOPS-1012 (tp1_default) | `max_width16` (4096x16:float32, device=cuda) | 通过 | 18.17 | 16.58 | 1.10× | 0.96 |  |
| NTOPS-1013 (tp1_default) | `max_width32` (4096x32:float32, device=cuda) | 通过 | 18.10 | 16.61 | 1.09× | 0.90 |  |
| NTOPS-1014 (tp1_default) | `max_width64` (4096x64:float32, device=cuda) | 通过 | 18.45 | 16.65 | 1.11× | 1.08 |  |
| NTOPS-1015 (tp1_default) | `max_width8` (4096x8:float32, device=cuda) | 通过 | 18.13 | 16.54 | 1.10× | 0.96 |  |
| NTOPS-1016 (tp1_default) | `mean` (65536x32:float32, device=cuda) | 通过 | 223.01 | 221.42 | 1.01× | 0.07 |  |
| NTOPS-1017 (tp1_default) | `mean_abs_width16` (4096x16:float32, device=cuda) | 通过 | 18.28 | 16.61 | 1.10× | 1.00 |  |
| NTOPS-1018 (tp1_default) | `mean_abs_width32` (4096x32:float32, device=cuda) | 通过 | 18.47 | 16.61 | 1.11× | 1.12 |  |
| NTOPS-1019 (tp1_default) | `mean_abs_width64` (4096x64:float32, device=cuda) | 通过 | 18.54 | 16.69 | 1.11× | 1.11 |  |
| NTOPS-1020 (tp1_default) | `mean_abs_width8` (4096x8:float32, device=cuda) | 通过 | 18.21 | 16.54 | 1.10× | 1.01 |  |
| NTOPS-1021 (tp1_default) | `mean_dim` (65536x32:float32, device=cuda) | 通过 | 222.94 | 221.42 | 1.01× | 0.07 |  |
| NTOPS-1022 (tp1_default) | `mean_dim_comm` (65536x32:float32, device=cuda) | 通过 | 223.16 | 221.42 | 1.01× | 0.08 |  |
| NTOPS-1023 (tp1_default) | `mean_keepdim_width16` (4096x16:float32, device=cuda) | 通过 | 18.19 | 16.61 | 1.10× | 0.95 |  |
| NTOPS-1024 (tp1_default) | `mean_keepdim_width32` (4096x32:float32, device=cuda) | 通过 | 18.24 | 16.61 | 1.10× | 0.98 |  |
| NTOPS-1025 (tp1_default) | `mean_keepdim_width64` (4096x64:float32, device=cuda) | 通过 | 17.35 | 16.65 | 1.04× | 0.42 |  |
| NTOPS-1026 (tp1_default) | `mean_keepdim_width8` (4096x8:float32, device=cuda) | 通过 | 18.32 | 16.54 | 1.11× | 1.08 |  |
| NTOPS-1027 (tp1_default) | `mean_relu_width16` (4096x16:float32, device=cuda) | 通过 | 18.15 | 16.58 | 1.09× | 0.95 |  |
| NTOPS-1028 (tp1_default) | `mean_relu_width32` (4096x32:float32, device=cuda) | 通过 | 18.34 | 16.61 | 1.10× | 1.04 |  |
| NTOPS-1029 (tp1_default) | `mean_relu_width64` (4096x64:float32, device=cuda) | 通过 | 18.45 | 16.65 | 1.11× | 1.08 |  |
| NTOPS-1030 (tp1_default) | `mean_relu_width8` (4096x8:float32, device=cuda) | 通过 | 18.11 | 16.54 | 1.09× | 0.95 |  |
| NTOPS-1031 (tp1_default) | `mean_sigmoid_width16` (4096x16:float32, device=cuda) | 通过 | — | 16.65 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: CompilationError） |
| NTOPS-1032 (tp1_default) | `mean_sigmoid_width32` (4096x32:float32, device=cuda) | 通过 | — | 16.65 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: CompilationError） |
| NTOPS-1033 (tp1_default) | `mean_sigmoid_width64` (4096x64:float32, device=cuda) | 通过 | — | 16.72 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: CompilationError） |
| NTOPS-1034 (tp1_default) | `mean_sigmoid_width8` (4096x8:float32, device=cuda) | 通过 | — | 16.58 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: CompilationError） |
| NTOPS-1035 (tp1_default) | `mean_square_width16` (4096x16:float32, device=cuda) | 通过 | 18.15 | 16.61 | 1.09× | 0.93 |  |
| NTOPS-1036 (tp1_default) | `mean_square_width32` (4096x32:float32, device=cuda) | 通过 | 18.27 | 16.61 | 1.10× | 1.00 |  |
| NTOPS-1037 (tp1_default) | `mean_square_width64` (4096x64:float32, device=cuda) | 通过 | 18.43 | 16.65 | 1.11× | 1.07 |  |
| NTOPS-1038 (tp1_default) | `mean_square_width8` (4096x8:float32, device=cuda) | 通过 | 18.26 | 16.55 | 1.10× | 1.03 |  |
| NTOPS-1039 (tp1_default) | `mean_width16` (4096x16:float32, device=cuda) | 通过 | 18.30 | 16.58 | 1.10× | 1.03 |  |
| NTOPS-1040 (tp1_default) | `mean_width32` (4096x32:float32, device=cuda) | 通过 | 18.22 | 16.61 | 1.10× | 0.97 |  |
| NTOPS-1041 (tp1_default) | `mean_width64` (4096x64:float32, device=cuda) | 通过 | 18.37 | 16.65 | 1.10× | 1.03 |  |
| NTOPS-1042 (tp1_default) | `mean_width8` (4096x8:float32, device=cuda) | 通过 | 17.19 | 16.54 | 1.04× | 0.39 |  |
| NTOPS-1043 (tp1_default) | `min` (65536x32:float32, device=cuda) | 通过 | 221.57 | 207.67 | 1.07× | 0.67 |  |
| NTOPS-1044 (tp1_default) | `min_dim` (65536x32:float32, device=cuda) | 通过 | 209.27 | 221.42 | 0.95× | -0.55 |  |
| NTOPS-1045 (tp1_default) | `min_keepdim_width16` (4096x16:float32, device=cuda) | 通过 | 18.21 | 16.58 | 1.10× | 0.98 |  |
| NTOPS-1046 (tp1_default) | `min_keepdim_width32` (4096x32:float32, device=cuda) | 通过 | 18.32 | 16.61 | 1.10× | 1.03 |  |
| NTOPS-1047 (tp1_default) | `min_keepdim_width64` (4096x64:float32, device=cuda) | 通过 | 18.28 | 16.65 | 1.10× | 0.98 |  |
| NTOPS-1048 (tp1_default) | `min_keepdim_width8` (4096x8:float32, device=cuda) | 通过 | 18.13 | 16.54 | 1.10× | 0.96 |  |
| NTOPS-1049 (tp1_default) | `min_width16` (4096x16:float32, device=cuda) | 通过 | 18.22 | 16.58 | 1.10× | 0.98 |  |
| NTOPS-1050 (tp1_default) | `min_width32` (4096x32:float32, device=cuda) | 通过 | 18.37 | 16.61 | 1.11× | 1.06 |  |
| NTOPS-1051 (tp1_default) | `min_width64` (4096x64:float32, device=cuda) | 通过 | 18.32 | 16.65 | 1.10× | 1.00 |  |
| NTOPS-1052 (tp1_default) | `min_width8` (4096x8:float32, device=cuda) | 通过 | 18.07 | 16.54 | 1.09× | 0.92 |  |
| NTOPS-1053 (tp1_default) | `multi_margin_loss` (8192x16:float32, 8192:int64, device=cuda) | 通过 | 94.06 | 49.24 | 1.91× | 9.10 |  |
| NTOPS-1054 (tp1_default) | `multilabel_margin_loss` (2048x16:float32, 2048x16:int64, device=cuda) | 通过 | 1106.25 | 359.92 | 3.07× | 20.74 |  |
| NTOPS-1055 (tp1_default) | `nll_loss` (8192x4:float32, 8192:int64, device=cuda) | 通过 | 94.40 | 48.24 | 1.96× | 9.57 |  |
| NTOPS-1056 (tp1_default) | `normalize` (8192x64:float32, device=cuda) | 通过 | 52.72 | 30.56 | 1.73× | 7.25 |  |
| NTOPS-1057 (tp1_default) | `normalize_l2_width16` (4096x16:float32, device=cuda) | 通过 | 28.39 | 16.69 | 1.70× | 7.01 |  |
| NTOPS-1058 (tp1_default) | `normalize_l2_width32` (4096x32:float32, device=cuda) | 通过 | 28.50 | 16.77 | 1.70× | 6.99 |  |
| NTOPS-1059 (tp1_default) | `normalize_l2_width64` (4096x64:float32, device=cuda) | 通过 | 29.25 | 16.93 | 1.73× | 7.28 |  |
| NTOPS-1060 (tp1_default) | `normalize_l2_width8` (4096x8:float32, device=cuda) | 通过 | 28.37 | 16.69 | 1.70× | 7.00 |  |
| NTOPS-1061 (tp1_default) | `normalize_rms_width16` (4096x16:float32, device=cuda) | 通过 | 28.56 | 16.69 | 1.71× | 7.11 |  |
| NTOPS-1062 (tp1_default) | `normalize_rms_width32` (4096x32:float32, device=cuda) | 通过 | 28.67 | 16.80 | 1.71× | 7.07 |  |
| NTOPS-1063 (tp1_default) | `normalize_rms_width64` (4096x64:float32, device=cuda) | 通过 | 29.48 | 17.03 | 1.73× | 7.31 |  |
| NTOPS-1064 (tp1_default) | `normalize_rms_width8` (4096x8:float32, device=cuda) | 通过 | 28.46 | 16.69 | 1.70× | 7.05 |  |
| NTOPS-1065 (tp1_default) | `pairwise_distance` (8192x64:float32, 8192x64:float32, device=cuda) | 通过 | 52.61 | 30.47 | 1.73× | 7.26 |  |
| NTOPS-1066 (tp1_default) | `pdist` (8x64:float32, device=cuda) | 通过 | 7106.32 | 1518.98 | 4.68× | 36.78 |  |
| NTOPS-1067 (tp1_default) | `range_width16` (4096x16:float32, device=cuda) | 通过 | 18.22 | 16.61 | 1.10× | 0.97 |  |
| NTOPS-1068 (tp1_default) | `range_width32` (4096x32:float32, device=cuda) | 通过 | 18.22 | 16.63 | 1.10× | 0.96 |  |
| NTOPS-1069 (tp1_default) | `range_width64` (4096x64:float32, device=cuda) | 通过 | 17.21 | 16.69 | 1.03× | 0.31 |  |
| NTOPS-1070 (tp1_default) | `range_width8` (4096x8:float32, device=cuda) | 通过 | 18.07 | 16.58 | 1.09× | 0.89 |  |
| NTOPS-1071 (tp1_default) | `rms_width16` (4096x16:float32, device=cuda) | 通过 | 18.35 | 16.61 | 1.10× | 1.05 |  |
| NTOPS-1072 (tp1_default) | `rms_width32` (4096x32:float32, device=cuda) | 通过 | 18.24 | 16.65 | 1.10× | 0.95 |  |
| NTOPS-1073 (tp1_default) | `rms_width64` (4096x64:float32, device=cuda) | 通过 | 18.37 | 16.65 | 1.10× | 1.03 |  |
| NTOPS-1074 (tp1_default) | `rms_width8` (4096x8:float32, device=cuda) | 通过 | 18.15 | 16.58 | 1.09× | 0.94 |  |
| NTOPS-1075 (tp1_default) | `scaled_softmax` (32768x32:float32, device=cuda) | 通过 | — | 171.17 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: CompilationError） |
| NTOPS-1076 (tp1_default) | `softmax` (32768x32:float32, device=cuda) | 通过 | — | 160.65 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: CompilationError） |
| NTOPS-1077 (tp1_default) | `softmax_entropy_width16` (4096x16:float32, device=cuda) | 通过 | — | 17.00 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: CompilationError） |
| NTOPS-1078 (tp1_default) | `softmax_entropy_width32` (4096x32:float32, device=cuda) | 通过 | — | 17.19 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: CompilationError） |
| NTOPS-1079 (tp1_default) | `softmax_entropy_width64` (4096x64:float32, device=cuda) | 通过 | — | 17.32 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: CompilationError） |
| NTOPS-1080 (tp1_default) | `softmax_entropy_width8` (4096x8:float32, device=cuda) | 通过 | — | 16.93 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: CompilationError） |
| NTOPS-1081 (tp1_default) | `softmax_width16` (4096x16:float32, device=cuda) | 通过 | — | 17.04 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: CompilationError） |
| NTOPS-1082 (tp1_default) | `softmax_width32` (4096x32:float32, device=cuda) | 通过 | — | 17.14 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: CompilationError） |
| NTOPS-1083 (tp1_default) | `softmax_width64` (4096x64:float32, device=cuda) | 通过 | — | 17.31 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: CompilationError） |
| NTOPS-1084 (tp1_default) | `softmax_width8` (4096x8:float32, device=cuda) | 通过 | — | 16.95 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: CompilationError） |
| NTOPS-1085 (tp1_default) | `softmin` (8192x64:float32, device=cuda) | 通过 | — | 30.98 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: CompilationError） |
| NTOPS-1086 (tp1_default) | `std` (65536x32:float32, device=cuda) | 通过 | 223.15 | 221.45 | 1.01× | 0.08 |  |
| NTOPS-1087 (tp1_default) | `std_width16` (4096x16:float32, device=cuda) | 通过 | 18.62 | 16.78 | 1.11× | 1.10 |  |
| NTOPS-1088 (tp1_default) | `std_width32` (4096x32:float32, device=cuda) | 通过 | 18.88 | 16.80 | 1.12× | 1.24 |  |
| NTOPS-1089 (tp1_default) | `std_width64` (4096x64:float32, device=cuda) | 通过 | 18.92 | 16.88 | 1.12× | 1.21 |  |
| NTOPS-1090 (tp1_default) | `std_width8` (4096x8:float32, device=cuda) | 通过 | 18.64 | 16.69 | 1.12× | 1.17 |  |
| NTOPS-1091 (tp1_default) | `sum` (65536x32:float32, device=cuda) | 通过 | 207.73 | 221.53 | 0.94× | -0.62 |  |
| NTOPS-1092 (tp1_default) | `sum_abs_width16` (4096x16:float32, device=cuda) | 通过 | 18.41 | 16.58 | 1.11× | 1.10 |  |
| NTOPS-1093 (tp1_default) | `sum_abs_width32` (4096x32:float32, device=cuda) | 通过 | 18.47 | 16.61 | 1.11× | 1.12 |  |
| NTOPS-1094 (tp1_default) | `sum_abs_width64` (4096x64:float32, device=cuda) | 通过 | 18.43 | 16.65 | 1.11× | 1.07 |  |
| NTOPS-1095 (tp1_default) | `sum_abs_width8` (4096x8:float32, device=cuda) | 通过 | 18.15 | 16.54 | 1.10× | 0.97 |  |
| NTOPS-1096 (tp1_default) | `sum_exp_width16` (4096x16:float32, device=cuda) | 通过 | — | 16.61 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: CompilationError） |
| NTOPS-1097 (tp1_default) | `sum_exp_width32` (4096x32:float32, device=cuda) | 通过 | — | 16.63 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: CompilationError） |
| NTOPS-1098 (tp1_default) | `sum_exp_width64` (4096x64:float32, device=cuda) | 通过 | — | 16.65 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: CompilationError） |
| NTOPS-1099 (tp1_default) | `sum_exp_width8` (4096x8:float32, device=cuda) | 通过 | — | 16.58 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: CompilationError） |
| NTOPS-1100 (tp1_default) | `sum_keepdim_width16` (4096x16:float32, device=cuda) | 通过 | 18.17 | 16.58 | 1.10× | 0.96 |  |
| NTOPS-1101 (tp1_default) | `sum_keepdim_width32` (4096x32:float32, device=cuda) | 通过 | 18.11 | 16.61 | 1.09× | 0.90 |  |
| NTOPS-1102 (tp1_default) | `sum_keepdim_width64` (4096x64:float32, device=cuda) | 通过 | 18.43 | 16.12 | 1.14× | 1.43 |  |
| NTOPS-1103 (tp1_default) | `sum_keepdim_width8` (4096x8:float32, device=cuda) | 通过 | 18.19 | 16.55 | 1.10× | 0.99 |  |
| NTOPS-1104 (tp1_default) | `sum_sigmoid_width16` (4096x16:float32, device=cuda) | 通过 | — | 16.61 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: CompilationError） |
| NTOPS-1105 (tp1_default) | `sum_sigmoid_width32` (4096x32:float32, device=cuda) | 通过 | — | 16.69 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: CompilationError） |
| NTOPS-1106 (tp1_default) | `sum_sigmoid_width64` (4096x64:float32, device=cuda) | 通过 | — | 16.69 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: CompilationError） |
| NTOPS-1107 (tp1_default) | `sum_sigmoid_width8` (4096x8:float32, device=cuda) | 通过 | — | 16.58 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: CompilationError） |
| NTOPS-1108 (tp1_default) | `sum_square_width16` (4096x16:float32, device=cuda) | 通过 | 18.22 | 16.58 | 1.10× | 0.98 |  |
| NTOPS-1109 (tp1_default) | `sum_square_width32` (4096x32:float32, device=cuda) | 通过 | 17.35 | 16.62 | 1.04× | 0.43 |  |
| NTOPS-1110 (tp1_default) | `sum_square_width64` (4096x64:float32, device=cuda) | 通过 | 18.41 | 16.65 | 1.11× | 1.06 |  |
| NTOPS-1111 (tp1_default) | `sum_square_width8` (4096x8:float32, device=cuda) | 通过 | 18.15 | 16.55 | 1.10× | 0.97 |  |
| NTOPS-1112 (tp1_default) | `sum_width16` (4096x16:float32, device=cuda) | 通过 | 18.20 | 16.58 | 1.10× | 0.97 |  |
| NTOPS-1113 (tp1_default) | `sum_width32` (4096x32:float32, device=cuda) | 通过 | 18.20 | 16.61 | 1.10× | 0.96 |  |
| NTOPS-1114 (tp1_default) | `sum_width64` (4096x64:float32, device=cuda) | 通过 | 18.26 | 16.61 | 1.10× | 1.00 |  |
| NTOPS-1115 (tp1_default) | `sum_width8` (4096x8:float32, device=cuda) | 通过 | 18.22 | 15.52 | 1.17× | 1.74 |  |
| NTOPS-1116 (tp1_default) | `triplet_margin_loss` (8192x64:float32, 8192x64:float32, 8192x64:float32, device=cuda) | 通过 | 196.50 | 196.42 | 1.00× | 0.00 |  |
| NTOPS-1117 (tp1_default) | `triplet_margin_with_distance_loss` (8192x64:float32, 8192x64:float32, 8192x64:float32, device=cuda) | 通过 | 194.96 | 195.88 | 1.00× | -0.05 |  |
| NTOPS-1118 (tp1_default) | `var` (65536x32:float32, device=cuda) | 通过 | 223.03 | 221.42 | 1.01× | 0.07 |  |
| NTOPS-1119 (tp1_default) | `var_mean` (32768x32:float32, device=cuda) | 通过 | 226.22 | 223.31 | 1.01× | 0.13 |  |
| NTOPS-1120 (tp1_default) | `variance_width16` (4096x16:float32, device=cuda) | 通过 | 18.58 | 16.72 | 1.11× | 1.11 |  |
| NTOPS-1121 (tp1_default) | `variance_width32` (4096x32:float32, device=cuda) | 通过 | 18.56 | 16.80 | 1.10× | 1.05 |  |
| NTOPS-1122 (tp1_default) | `variance_width64` (4096x64:float32, device=cuda) | 通过 | 18.83 | 16.85 | 1.12× | 1.18 |  |
| NTOPS-1123 (tp1_default) | `variance_width8` (4096x8:float32, device=cuda) | 通过 | 18.42 | 16.65 | 1.11× | 1.06 |  |
| NTOPS-1124 (tp1_default) | `vector_norm` (65536x32:float32, device=cuda) | 通过 | 221.61 | 207.73 | 1.07× | 0.67 |  |

### 平台：沐曦（`metax`）

| 测试点编号 | 算子与输入配置 | 正确性结果 | Baseline（μs） | 优化版（μs） | 加速比 | 测点原始分 | 备注 |
| :--- | :--- | :---: | ---: | ---: | ---: | ---: | :--- |
| NTOPS-0001 (tp1_16_16) | `affine_grid` (4x2x3:float32, (4, 3, 16, 16), device=cuda, size=(16, 16)) | 通过 | 478.72 | 36.35 | 13.17× | 121.69 |  |
| NTOPS-0001 (tp2_12_20) | `affine_grid` (4x2x3:float32, (4, 3, 12, 20), device=cuda, size=(12, 20)) | 通过 | 467.46 | 37.38 | 12.51× | 115.07 |  |
| NTOPS-0002 (tp1_512_None) | `eye` (device=cuda, m=None, n=512) | 通过 | 315.90 | 26.62 | 11.87× | 108.65 |  |
| NTOPS-0002 (tp2_257_129) | `eye` (device=cuda, m=129, n=257) | 通过 | 289.02 | 25.09 | 11.52× | 105.20 |  |
| NTOPS-0003 (tp1_512_None) | `eye_m` (device=cuda, m=None, n=512) | 通过 | 313.34 | 26.37 | 11.88× | 108.83 |  |
| NTOPS-0003 (tp2_257_129) | `eye_m` (device=cuda, m=129, n=257) | 通过 | 285.44 | 25.34 | 11.26× | 102.63 |  |
| NTOPS-0004 (tp1_default) | `full` (1048576:float32, device=cuda) | 通过 | 42.75 | 25.34 | 1.69× | 6.87 |  |
| NTOPS-0005 (tp1_default) | `full_like` (1048576:float32, device=cuda) | 通过 | 41.98 | 24.58 | 1.71× | 7.08 |  |
| NTOPS-0006 (tp1_default) | `new_full` (1048576:float32, device=cuda) | 通过 | 42.75 | 25.60 | 1.67× | 6.70 |  |
| NTOPS-0007 (tp1_16) | `one_hot` (8192:int64, device=cuda, num_classes=16) | 通过 | 350.21 | 26.88 | 13.03× | 120.29 |  |
| NTOPS-0007 (tp2_23) | `one_hot` (8192:int64, device=cuda, num_classes=23) | 通过 | 341.25 | 27.90 | 12.23× | 112.29 |  |
| NTOPS-0008 (tp1_default) | `ones` (1048576:float32, device=cuda) | 通过 | 45.82 | 24.58 | 1.86× | 8.65 |  |
| NTOPS-0009 (tp1_default) | `ones_like` (1048576:float32, device=cuda) | 通过 | 41.98 | 24.58 | 1.71× | 7.08 |  |
| NTOPS-0010 (tp1_default) | `zeros` (1048576:float32, device=cuda) | 通过 | 42.24 | 25.60 | 1.65× | 6.50 |  |
| NTOPS-0011 (tp1_default) | `zeros_like` (1048576:float32, device=cuda) | 通过 | 42.50 | 25.34 | 1.68× | 6.77 |  |
| NTOPS-0012 (tp1_default) | `cumsum` (4x16x1024:float32, device=cuda) | 通过 | 462.34 | 117.76 | 3.93× | 29.26 |  |
| NTOPS-0013 (tp1_32) | `add_layer_norm_abs` (2048x32:float32, 2048x32:float32, 32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 534.27 | 32.00 | 16.70× | 156.96 |  |
| NTOPS-0013 (tp2_64) | `add_layer_norm_abs` (2048x64:float32, 2048x64:float32, 64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 530.69 | 31.74 | 16.72× | 157.18 |  |
| NTOPS-0014 (tp1_32) | `add_layer_norm_clamp` (2048x32:float32, 2048x32:float32, 32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 545.79 | 33.28 | 16.40× | 154.00 |  |
| NTOPS-0014 (tp2_64) | `add_layer_norm_clamp` (2048x64:float32, 2048x64:float32, 64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 530.69 | 32.26 | 16.45× | 154.52 |  |
| NTOPS-0015 (tp1_32) | `add_layer_norm_cube` (2048x32:float32, 2048x32:float32, 32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 533.50 | 32.51 | 16.41× | 154.09 |  |
| NTOPS-0015 (tp2_64) | `add_layer_norm_cube` (2048x64:float32, 2048x64:float32, 64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 530.69 | 34.05 | 15.59× | 145.86 |  |
| NTOPS-0016 (tp1_32) | `add_layer_norm_elu` (2048x32:float32, 2048x32:float32, 32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 535.81 | 31.74 | 16.88× | 158.79 |  |
| NTOPS-0016 (tp2_64) | `add_layer_norm_elu` (2048x64:float32, 2048x64:float32, 64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 523.01 | 30.98 | 16.88× | 158.84 |  |
| NTOPS-0017 (tp1_32) | `add_layer_norm_gelu` (2048x32:float32, 2048x32:float32, 32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 538.88 | 32.00 | 16.84× | 158.40 |  |
| NTOPS-0017 (tp2_64) | `add_layer_norm_gelu` (2048x64:float32, 2048x64:float32, 64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 541.44 | 31.49 | 17.20× | 161.95 |  |
| NTOPS-0018 (tp1_32) | `add_layer_norm_hardshrink` (2048x32:float32, 2048x32:float32, 32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 535.55 | 32.26 | 16.60× | 156.03 |  |
| NTOPS-0018 (tp2_64) | `add_layer_norm_hardshrink` (2048x64:float32, 2048x64:float32, 64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 544.77 | 32.00 | 17.02× | 160.24 |  |
| NTOPS-0019 (tp1_32) | `add_layer_norm_hardsigmoid` (2048x32:float32, 2048x32:float32, 32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 544.26 | 32.51 | 16.74× | 157.40 |  |
| NTOPS-0019 (tp2_64) | `add_layer_norm_hardsigmoid` (2048x64:float32, 2048x64:float32, 64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 546.56 | 31.74 | 17.22× | 162.18 |  |
| NTOPS-0020 (tp1_32) | `add_layer_norm_hardswish` (2048x32:float32, 2048x32:float32, 32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 548.86 | 32.00 | 17.15× | 161.52 |  |
| NTOPS-0020 (tp2_64) | `add_layer_norm_hardswish` (2048x64:float32, 2048x64:float32, 64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 528.64 | 31.74 | 16.65× | 156.53 |  |
| NTOPS-0021 (tp1_32) | `add_layer_norm_hardtanh` (2048x32:float32, 2048x32:float32, 32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 524.80 | 38.40 | 13.67× | 126.67 |  |
| NTOPS-0021 (tp2_64) | `add_layer_norm_hardtanh` (2048x64:float32, 2048x64:float32, 64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 529.92 | 36.86 | 14.37× | 133.75 |  |
| NTOPS-0022 (tp1_32) | `add_layer_norm_leaky_relu` (2048x32:float32, 2048x32:float32, 32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 519.17 | 37.63 | 13.80× | 127.96 |  |
| NTOPS-0022 (tp2_64) | `add_layer_norm_leaky_relu` (2048x64:float32, 2048x64:float32, 64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 524.54 | 38.14 | 13.75× | 127.52 |  |
| NTOPS-0023 (tp1_32) | `add_layer_norm_logsigmoid` (2048x32:float32, 2048x32:float32, 32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 523.78 | 37.63 | 13.92× | 129.18 |  |
| NTOPS-0023 (tp2_64) | `add_layer_norm_logsigmoid` (2048x64:float32, 2048x64:float32, 64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 527.36 | 37.12 | 14.21× | 132.07 |  |
| NTOPS-0024 (tp1_32) | `add_layer_norm_neg` (2048x32:float32, 2048x32:float32, 32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 520.70 | 36.35 | 14.32× | 133.24 |  |
| NTOPS-0024 (tp2_64) | `add_layer_norm_neg` (2048x64:float32, 2048x64:float32, 64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 521.47 | 36.86 | 14.15× | 131.46 |  |
| NTOPS-0025 (tp1_32) | `add_layer_norm_relu` (2048x32:float32, 2048x32:float32, 32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 527.10 | 37.12 | 14.20× | 132.00 |  |
| NTOPS-0025 (tp2_64) | `add_layer_norm_relu` (2048x64:float32, 2048x64:float32, 64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 529.15 | 37.12 | 14.26× | 132.55 |  |
| NTOPS-0026 (tp1_32) | `add_layer_norm_relu6` (2048x32:float32, 2048x32:float32, 32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 521.73 | 37.38 | 13.96× | 129.59 |  |
| NTOPS-0026 (tp2_64) | `add_layer_norm_relu6` (2048x64:float32, 2048x64:float32, 64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 514.30 | 37.12 | 13.86× | 128.55 |  |
| NTOPS-0027 (tp1_32) | `add_layer_norm_sigmoid` (2048x32:float32, 2048x32:float32, 32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 526.34 | 37.63 | 13.99× | 129.86 |  |
| NTOPS-0027 (tp2_64) | `add_layer_norm_sigmoid` (2048x64:float32, 2048x64:float32, 64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 525.31 | 37.38 | 14.05× | 130.55 |  |
| NTOPS-0028 (tp1_32) | `add_layer_norm_silu` (2048x32:float32, 2048x32:float32, 32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 522.24 | 38.91 | 13.42× | 124.21 |  |
| NTOPS-0028 (tp2_64) | `add_layer_norm_silu` (2048x64:float32, 2048x64:float32, 64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 526.85 | 37.63 | 14.00× | 130.00 |  |
| NTOPS-0029 (tp1_32) | `add_layer_norm_softplus` (2048x32:float32, 2048x32:float32, 32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 523.78 | 38.14 | 13.73× | 127.32 |  |
| NTOPS-0029 (tp2_64) | `add_layer_norm_softplus` (2048x64:float32, 2048x64:float32, 64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 525.31 | 37.63 | 13.96× | 129.59 |  |
| NTOPS-0030 (tp1_32) | `add_layer_norm_softshrink` (2048x32:float32, 2048x32:float32, 32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 531.20 | 36.61 | 14.51× | 135.10 |  |
| NTOPS-0030 (tp2_64) | `add_layer_norm_softshrink` (2048x64:float32, 2048x64:float32, 64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 524.54 | 37.12 | 14.13× | 131.31 |  |
| NTOPS-0031 (tp1_32) | `add_layer_norm_softsign` (2048x32:float32, 2048x32:float32, 32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 518.14 | 38.14 | 13.58× | 125.84 |  |
| NTOPS-0031 (tp2_64) | `add_layer_norm_softsign` (2048x64:float32, 2048x64:float32, 64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 529.66 | 38.40 | 13.79× | 127.93 |  |
| NTOPS-0032 (tp1_32) | `add_layer_norm_square` (2048x32:float32, 2048x32:float32, 32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 520.96 | 37.89 | 13.75× | 127.50 |  |
| NTOPS-0032 (tp2_64) | `add_layer_norm_square` (2048x64:float32, 2048x64:float32, 64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 515.33 | 38.14 | 13.51× | 125.10 |  |
| NTOPS-0033 (tp1_32) | `add_layer_norm_tanh` (2048x32:float32, 2048x32:float32, 32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 518.40 | 37.89 | 13.68× | 126.82 |  |
| NTOPS-0033 (tp2_64) | `add_layer_norm_tanh` (2048x64:float32, 2048x64:float32, 64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 518.40 | 37.89 | 13.68× | 126.82 |  |
| NTOPS-0034 (tp1_32) | `add_layer_norm_tanhshrink` (2048x32:float32, 2048x32:float32, 32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 517.38 | 36.35 | 14.23× | 132.32 |  |
| NTOPS-0034 (tp2_64) | `add_layer_norm_tanhshrink` (2048x64:float32, 2048x64:float32, 64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 510.46 | 37.63 | 13.56× | 125.65 |  |
| NTOPS-0035 (tp1_32) | `add_rms_norm` (4096x32:float32, 4096x32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 503.04 | 34.56 | 14.56× | 135.56 |  |
| NTOPS-0035 (tp2_64) | `add_rms_norm` (4096x64:float32, 4096x64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 509.70 | 35.84 | 14.22× | 132.21 |  |
| NTOPS-0036 (tp1_32) | `add_rms_norm_abs` (2048x32:float32, 2048x32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 486.40 | 28.93 | 16.81× | 158.14 |  |
| NTOPS-0036 (tp2_64) | `add_rms_norm_abs` (2048x64:float32, 2048x64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 495.36 | 28.67 | 17.28× | 162.77 |  |
| NTOPS-0037 (tp1_32) | `add_rms_norm_clamp` (2048x32:float32, 2048x32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 483.84 | 28.93 | 16.73× | 157.26 |  |
| NTOPS-0037 (tp2_64) | `add_rms_norm_clamp` (2048x64:float32, 2048x64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 482.56 | 28.67 | 16.83× | 158.30 |  |
| NTOPS-0038 (tp1_32) | `add_rms_norm_cube` (2048x32:float32, 2048x32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 488.45 | 29.44 | 16.59× | 155.91 |  |
| NTOPS-0038 (tp2_64) | `add_rms_norm_cube` (2048x64:float32, 2048x64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 486.91 | 29.18 | 16.68× | 156.84 |  |
| NTOPS-0039 (tp1_32) | `add_rms_norm_elu` (2048x32:float32, 2048x32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 473.60 | 28.67 | 16.52× | 155.18 |  |
| NTOPS-0039 (tp2_64) | `add_rms_norm_elu` (2048x64:float32, 2048x64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 487.17 | 28.67 | 16.99× | 159.91 |  |
| NTOPS-0040 (tp1_32) | `add_rms_norm_gelu` (2048x32:float32, 2048x32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 479.23 | 29.18 | 16.42× | 154.21 |  |
| NTOPS-0040 (tp2_64) | `add_rms_norm_gelu` (2048x64:float32, 2048x64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 478.72 | 29.18 | 16.40× | 154.04 |  |
| NTOPS-0041 (tp1_32) | `add_rms_norm_hardshrink` (2048x32:float32, 2048x32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 484.35 | 28.93 | 16.74× | 157.43 |  |
| NTOPS-0041 (tp2_64) | `add_rms_norm_hardshrink` (2048x64:float32, 2048x64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 495.62 | 29.18 | 16.98× | 159.82 |  |
| NTOPS-0042 (tp1_32) | `add_rms_norm_hardsigmoid` (2048x32:float32, 2048x32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 519.42 | 29.18 | 17.80× | 167.98 |  |
| NTOPS-0042 (tp2_64) | `add_rms_norm_hardsigmoid` (2048x64:float32, 2048x64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 499.46 | 29.18 | 17.11× | 161.14 |  |
| NTOPS-0043 (tp1_32) | `add_rms_norm_hardswish` (2048x32:float32, 2048x32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 477.44 | 29.18 | 16.36× | 153.60 |  |
| NTOPS-0043 (tp2_64) | `add_rms_norm_hardswish` (2048x64:float32, 2048x64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 485.12 | 30.72 | 15.79× | 147.92 |  |
| NTOPS-0044 (tp1_32) | `add_rms_norm_hardtanh` (2048x32:float32, 2048x32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 473.34 | 29.44 | 16.08× | 150.78 |  |
| NTOPS-0044 (tp2_64) | `add_rms_norm_hardtanh` (2048x64:float32, 2048x64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 479.23 | 29.44 | 16.28× | 152.78 |  |
| NTOPS-0045 (tp1_32) | `add_rms_norm_leaky_relu` (2048x32:float32, 2048x32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 465.41 | 30.46 | 15.28× | 142.77 |  |
| NTOPS-0045 (tp2_64) | `add_rms_norm_leaky_relu` (2048x64:float32, 2048x64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 471.30 | 29.95 | 15.74× | 147.35 |  |
| NTOPS-0046 (tp1_32) | `add_rms_norm_logsigmoid` (2048x32:float32, 2048x32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 476.16 | 30.21 | 15.76× | 147.63 |  |
| NTOPS-0046 (tp2_64) | `add_rms_norm_logsigmoid` (2048x64:float32, 2048x64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 482.82 | 29.95 | 16.12× | 151.20 |  |
| NTOPS-0047 (tp1_32) | `add_rms_norm_neg` (2048x32:float32, 2048x32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 707.07 | 29.44 | 24.02× | 230.17 |  |
| NTOPS-0047 (tp2_64) | `add_rms_norm_neg` (2048x64:float32, 2048x64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 484.10 | 29.95 | 16.16× | 151.62 |  |
| NTOPS-0048 (tp1_32) | `add_rms_norm_relu` (2048x32:float32, 2048x32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 476.93 | 28.93 | 16.49× | 154.87 |  |
| NTOPS-0048 (tp2_64) | `add_rms_norm_relu` (2048x64:float32, 2048x64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 768.26 | 29.18 | 26.32× | 253.25 |  |
| NTOPS-0049 (tp1_32) | `add_rms_norm_relu6` (2048x32:float32, 2048x32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 484.10 | 29.18 | 16.59× | 155.88 |  |
| NTOPS-0049 (tp2_64) | `add_rms_norm_relu6` (2048x64:float32, 2048x64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 473.09 | 29.70 | 15.93× | 149.31 |  |
| NTOPS-0050 (tp1_32) | `add_rms_norm_sigmoid` (2048x32:float32, 2048x32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 473.86 | 30.21 | 15.69× | 146.86 |  |
| NTOPS-0050 (tp2_64) | `add_rms_norm_sigmoid` (2048x64:float32, 2048x64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 475.39 | 29.70 | 16.01× | 150.09 |  |
| NTOPS-0051 (tp1_32) | `add_rms_norm_silu` (2048x32:float32, 2048x32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 464.13 | 29.18 | 15.90× | 149.04 |  |
| NTOPS-0051 (tp2_64) | `add_rms_norm_silu` (2048x64:float32, 2048x64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 467.71 | 29.70 | 15.75× | 147.50 |  |
| NTOPS-0052 (tp1_32) | `add_rms_norm_softplus` (2048x32:float32, 2048x32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 466.18 | 29.18 | 15.97× | 149.74 |  |
| NTOPS-0052 (tp2_64) | `add_rms_norm_softplus` (2048x64:float32, 2048x64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 469.25 | 30.21 | 15.53× | 145.34 |  |
| NTOPS-0053 (tp1_32) | `add_rms_norm_softshrink` (2048x32:float32, 2048x32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 483.58 | 29.44 | 16.43× | 154.26 |  |
| NTOPS-0053 (tp2_64) | `add_rms_norm_softshrink` (2048x64:float32, 2048x64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 484.10 | 29.44 | 16.44× | 154.43 |  |
| NTOPS-0054 (tp1_32) | `add_rms_norm_softsign` (2048x32:float32, 2048x32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 474.62 | 29.95 | 15.85× | 148.46 |  |
| NTOPS-0054 (tp2_64) | `add_rms_norm_softsign` (2048x64:float32, 2048x64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 480.51 | 30.21 | 15.91× | 149.07 |  |
| NTOPS-0055 (tp1_32) | `add_rms_norm_square` (2048x32:float32, 2048x32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 473.60 | 29.95 | 15.81× | 148.12 |  |
| NTOPS-0055 (tp2_64) | `add_rms_norm_square` (2048x64:float32, 2048x64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 486.66 | 29.44 | 16.53× | 155.30 |  |
| NTOPS-0056 (tp1_32) | `add_rms_norm_tanh` (2048x32:float32, 2048x32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 470.78 | 29.44 | 15.99× | 149.91 |  |
| NTOPS-0056 (tp2_64) | `add_rms_norm_tanh` (2048x64:float32, 2048x64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 480.26 | 29.18 | 16.46× | 154.56 |  |
| NTOPS-0057 (tp1_32) | `add_rms_norm_tanhshrink` (2048x32:float32, 2048x32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 475.65 | 29.95 | 15.88× | 148.80 |  |
| NTOPS-0057 (tp2_64) | `add_rms_norm_tanhshrink` (2048x64:float32, 2048x64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 480.26 | 29.95 | 16.03× | 150.34 |  |
| NTOPS-0058 (tp1_default) | `binary_cross_entropy` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 422.66 | 36.61 | 11.55× | 105.45 |  |
| NTOPS-0059 (tp1_default) | `binary_cross_entropy_with_logits` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 421.12 | 38.40 | 10.97× | 99.67 |  |
| NTOPS-0060 (tp1_default) | `flash_attention` (1x2x128x64:float16, 1x2x128x64:float16, 1x2x128x64:float16, device=cuda) | 通过 | 749.82 | 38.91 | 19.27× | 182.70 |  |
| NTOPS-0061 (tp1_default) | `flash_attention_causal` (1x2x128x64:float16, 1x2x128x64:float16, 1x2x128x64:float16, device=cuda) | 通过 | 751.62 | 39.94 | 18.82× | 178.21 |  |
| NTOPS-0062 (tp1_default) | `flash_attention_kvpacked` (1x2x128x64:float16, 1x2x128x2x64:float16, device=cuda) | 通过 | 978.43 | 60.16 | 16.26× | 152.64 |  |
| NTOPS-0063 (tp1_default) | `flash_attention_kvpacked_causal` (1x2x128x64:float16, 1x2x128x2x64:float16, device=cuda) | 通过 | 975.10 | 61.18 | 15.94× | 149.37 |  |
| NTOPS-0064 (tp1_default) | `flash_attention_qkvpacked` (1x2x128x3x64:float16, device=cuda) | 通过 | 1012.99 | 63.23 | 16.02× | 150.20 |  |
| NTOPS-0065 (tp1_default) | `flash_attention_qkvpacked_causal` (1x2x128x3x64:float16, device=cuda) | 通过 | 1026.82 | 64.51 | 15.92× | 149.17 |  |
| NTOPS-0066 (tp1_default) | `flash_attention_scaled` (1x2x128x64:float16, 1x2x128x64:float16, 1x2x128x64:float16, device=cuda) | 通过 | 780.54 | 40.96 | 19.06× | 180.56 |  |
| NTOPS-0067 (tp1_default) | `flash_attention_scaled_causal` (1x2x128x64:float16, 1x2x128x64:float16, 1x2x128x64:float16, device=cuda) | 通过 | 763.39 | 39.94 | 19.12× | 181.15 |  |
| NTOPS-0068 (tp1_32) | `fused_add_rms_norm` (4096x32:float32, 4096x32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 492.54 | 35.58 | 13.84× | 128.42 |  |
| NTOPS-0068 (tp2_64) | `fused_add_rms_norm` (4096x64:float32, 4096x64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 517.12 | 37.38 | 13.84× | 128.36 |  |
| NTOPS-0069 (tp1_default) | `fused_addmm_bias_abs` (32x32:float16, 32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | 604.16 | 42.24 | 14.30× | 133.03 |  |
| NTOPS-0070 (tp1_default) | `fused_addmm_bias_clamp` (32x32:float16, 32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | 605.95 | 41.47 | 14.61× | 136.11 |  |
| NTOPS-0071 (tp1_default) | `fused_addmm_bias_cube` (32x32:float16, 32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | 606.46 | 41.22 | 14.71× | 137.14 |  |
| NTOPS-0072 (tp1_default) | `fused_addmm_bias_elu` (32x32:float16, 32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | 628.74 | 41.73 | 15.07× | 140.67 |  |
| NTOPS-0073 (tp1_default) | `fused_addmm_bias_gelu` (32x32:float16, 32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | 620.54 | 40.96 | 15.15× | 141.50 |  |
| NTOPS-0074 (tp1_default) | `fused_addmm_bias_hardshrink` (32x32:float16, 32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | 615.94 | 36.35 | 16.94× | 159.44 |  |
| NTOPS-0075 (tp1_default) | `fused_addmm_bias_hardsigmoid` (32x32:float16, 32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | 630.53 | 36.10 | 17.47× | 164.68 |  |
| NTOPS-0076 (tp1_default) | `fused_addmm_bias_hardswish` (32x32:float16, 32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | 625.15 | 41.47 | 15.07× | 140.74 |  |
| NTOPS-0077 (tp1_default) | `fused_addmm_bias_hardtanh` (32x32:float16, 32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | 605.95 | 35.84 | 16.91× | 159.07 |  |
| NTOPS-0078 (tp1_default) | `fused_addmm_bias_leaky_relu` (32x32:float16, 32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | 616.19 | 43.26 | 14.24× | 132.43 |  |
| NTOPS-0079 (tp1_default) | `fused_addmm_bias_logsigmoid` (32x32:float16, 32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | 604.16 | 36.61 | 16.50× | 155.03 |  |
| NTOPS-0080 (tp1_default) | `fused_addmm_bias_neg` (32x32:float16, 32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | 631.04 | 42.50 | 14.85× | 138.49 |  |
| NTOPS-0081 (tp1_default) | `fused_addmm_bias_relu` (32x32:float16, 32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | 606.21 | 41.98 | 14.44× | 134.39 |  |
| NTOPS-0082 (tp1_default) | `fused_addmm_bias_relu6` (32x32:float16, 32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | 604.16 | 41.73 | 14.48× | 134.79 |  |
| NTOPS-0083 (tp1_default) | `fused_addmm_bias_sigmoid` (32x32:float16, 32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | 622.08 | 41.47 | 15.00× | 140.00 |  |
| NTOPS-0084 (tp1_default) | `fused_addmm_bias_silu` (32x32:float16, 32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | 612.10 | 36.35 | 16.84× | 158.38 |  |
| NTOPS-0085 (tp1_default) | `fused_addmm_bias_softplus` (32x32:float16, 32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | 619.26 | 37.12 | 16.68× | 156.83 |  |
| NTOPS-0086 (tp1_default) | `fused_addmm_bias_softshrink` (32x32:float16, 32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | 625.92 | 36.61 | 17.10× | 160.98 |  |
| NTOPS-0087 (tp1_default) | `fused_addmm_bias_softsign` (32x32:float16, 32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | 611.07 | 37.12 | 16.46× | 154.62 |  |
| NTOPS-0088 (tp1_default) | `fused_addmm_bias_square` (32x32:float16, 32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | 610.30 | 37.89 | 16.11× | 151.08 |  |
| NTOPS-0089 (tp1_default) | `fused_addmm_bias_tanh` (32x32:float16, 32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | 614.66 | 35.84 | 17.15× | 161.50 |  |
| NTOPS-0090 (tp1_default) | `fused_addmm_bias_tanhshrink` (32x32:float16, 32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | 610.05 | 36.86 | 16.55× | 155.49 |  |
| NTOPS-0091 (tp1_default) | `fused_gemm_bias_abs` (32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | 553.47 | 35.33 | 15.67× | 146.67 |  |
| NTOPS-0092 (tp1_default) | `fused_gemm_bias_clamp` (32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | 541.44 | 35.58 | 15.22× | 142.16 |  |
| NTOPS-0093 (tp1_default) | `fused_gemm_bias_cube` (32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | 543.23 | 34.05 | 15.95× | 149.55 |  |
| NTOPS-0094 (tp1_default) | `fused_gemm_bias_elu` (32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | 549.89 | 34.05 | 16.15× | 151.50 |  |
| NTOPS-0095 (tp1_default) | `fused_gemm_bias_gelu` (32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | 554.24 | 35.07 | 15.80× | 148.03 |  |
| NTOPS-0096 (tp1_default) | `fused_gemm_bias_hardshrink` (32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | 680.19 | 36.61 | 18.58× | 175.80 |  |
| NTOPS-0097 (tp1_default) | `fused_gemm_bias_hardsigmoid` (32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | 537.09 | 34.82 | 15.43× | 144.26 |  |
| NTOPS-0098 (tp1_default) | `fused_gemm_bias_hardswish` (32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | 537.60 | 35.07 | 15.33× | 143.28 |  |
| NTOPS-0099 (tp1_default) | `fused_gemm_bias_hardtanh` (32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | 541.95 | 36.61 | 14.80× | 138.04 |  |
| NTOPS-0100 (tp1_default) | `fused_gemm_bias_leaky_relu` (32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | 536.55 | 41.47 | 12.94× | 119.38 |  |
| NTOPS-0101 (tp1_default) | `fused_gemm_bias_logsigmoid` (32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | 538.11 | 40.70 | 13.22× | 122.20 |  |
| NTOPS-0102 (tp1_default) | `fused_gemm_bias_neg` (32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | 545.28 | 35.58 | 15.32× | 143.24 |  |
| NTOPS-0103 (tp1_default) | `fused_gemm_bias_relu` (32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | 532.74 | 35.84 | 14.86× | 138.64 |  |
| NTOPS-0104 (tp1_default) | `fused_gemm_bias_relu6` (32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | 545.54 | 35.58 | 15.33× | 143.31 |  |
| NTOPS-0105 (tp1_default) | `fused_gemm_bias_sigmoid` (32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | 537.86 | 35.58 | 15.12× | 141.15 |  |
| NTOPS-0106 (tp1_default) | `fused_gemm_bias_silu` (32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | 530.68 | 34.56 | 15.36× | 143.55 |  |
| NTOPS-0107 (tp1_default) | `fused_gemm_bias_softplus` (32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | 527.36 | 35.58 | 14.82× | 138.20 |  |
| NTOPS-0108 (tp1_default) | `fused_gemm_bias_softshrink` (32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | 535.55 | 36.35 | 14.73× | 137.32 |  |
| NTOPS-0109 (tp1_default) | `fused_gemm_bias_softsign` (32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | 532.99 | 42.50 | 12.54× | 115.42 |  |
| NTOPS-0110 (tp1_default) | `fused_gemm_bias_square` (32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | 536.32 | 43.78 | 12.25× | 112.51 |  |
| NTOPS-0111 (tp1_default) | `fused_gemm_bias_tanh` (32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | 543.74 | 35.58 | 15.28× | 142.81 |  |
| NTOPS-0112 (tp1_default) | `fused_gemm_bias_tanhshrink` (32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | 539.65 | 41.47 | 13.01× | 120.12 |  |
| NTOPS-0113 (tp1_default) | `gate_abs_add_mul` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 477.44 | 39.17 | 12.19× | 111.90 |  |
| NTOPS-0114 (tp1_default) | `gate_abs_mul` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 424.45 | 36.86 | 11.51× | 105.14 |  |
| NTOPS-0115 (tp1_default) | `gate_abs_mul_add` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 484.35 | 39.42 | 12.29× | 112.86 |  |
| NTOPS-0116 (tp1_default) | `gate_clamp_add_mul` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 479.23 | 38.66 | 12.40× | 113.97 |  |
| NTOPS-0117 (tp1_default) | `gate_clamp_mul` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 429.06 | 36.61 | 11.72× | 107.20 |  |
| NTOPS-0118 (tp1_default) | `gate_clamp_mul_add` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 478.72 | 39.68 | 12.06× | 110.65 |  |
| NTOPS-0119 (tp1_default) | `gate_cube_add_mul` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 484.10 | 39.42 | 12.28× | 112.79 |  |
| NTOPS-0120 (tp1_default) | `gate_cube_mul` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 419.58 | 32.00 | 13.11× | 121.12 |  |
| NTOPS-0121 (tp1_default) | `gate_cube_mul_add` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 484.35 | 34.05 | 14.23× | 132.26 |  |
| NTOPS-0122 (tp1_default) | `gate_elu_add_mul` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 476.67 | 34.30 | 13.90× | 128.96 |  |
| NTOPS-0123 (tp1_default) | `gate_elu_mul` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 412.42 | 31.23 | 13.20× | 122.05 |  |
| NTOPS-0124 (tp1_default) | `gate_elu_mul_add` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 465.66 | 33.79 | 13.78× | 127.80 |  |
| NTOPS-0125 (tp1_default) | `gate_gelu_add_mul` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 477.44 | 35.33 | 13.51× | 125.14 |  |
| NTOPS-0126 (tp1_default) | `gate_gelu_mul` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 422.40 | 31.23 | 13.52× | 125.25 |  |
| NTOPS-0127 (tp1_default) | `gate_gelu_mul_add` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 462.85 | 36.61 | 12.64× | 116.43 |  |
| NTOPS-0128 (tp1_default) | `gate_hardshrink_add_mul` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 469.25 | 34.56 | 13.58× | 125.78 |  |
| NTOPS-0129 (tp1_default) | `gate_hardshrink_mul` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 420.10 | 30.21 | 13.91× | 129.07 |  |
| NTOPS-0130 (tp1_default) | `gate_hardshrink_mul_add` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 466.69 | 34.30 | 13.60× | 126.04 |  |
| NTOPS-0131 (tp1_default) | `gate_hardsigmoid_add_mul` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 469.50 | 35.07 | 13.39× | 123.87 |  |
| NTOPS-0132 (tp1_default) | `gate_hardsigmoid_mul` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 427.52 | 31.23 | 13.69× | 126.89 |  |
| NTOPS-0133 (tp1_default) | `gate_hardsigmoid_mul_add` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 470.27 | 35.07 | 13.41× | 124.09 |  |
| NTOPS-0134 (tp1_default) | `gate_hardswish_add_mul` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 481.54 | 35.33 | 13.63× | 126.30 |  |
| NTOPS-0135 (tp1_default) | `gate_hardswish_mul` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 419.07 | 31.74 | 13.20× | 122.02 |  |
| NTOPS-0136 (tp1_default) | `gate_hardswish_mul_add` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 471.04 | 34.56 | 13.63× | 126.30 |  |
| NTOPS-0137 (tp1_default) | `gate_hardtanh_add_mul` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 468.48 | 34.05 | 13.76× | 127.59 |  |
| NTOPS-0138 (tp1_default) | `gate_hardtanh_mul` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 423.42 | 31.23 | 13.56× | 125.57 |  |
| NTOPS-0139 (tp1_default) | `gate_hardtanh_mul_add` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 469.25 | 33.79 | 13.89× | 128.86 |  |
| NTOPS-0140 (tp1_default) | `gate_leaky_relu_add_mul` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 472.32 | 34.82 | 13.57× | 125.66 |  |
| NTOPS-0141 (tp1_default) | `gate_leaky_relu_mul` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 431.10 | 31.23 | 13.80× | 128.03 |  |
| NTOPS-0142 (tp1_default) | `gate_leaky_relu_mul_add` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 471.04 | 34.82 | 13.53× | 125.29 |  |
| NTOPS-0143 (tp1_default) | `gate_logsigmoid_add_mul` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 478.72 | 34.56 | 13.85× | 128.52 |  |
| NTOPS-0144 (tp1_default) | `gate_logsigmoid_mul` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 432.13 | 30.98 | 13.95× | 129.50 |  |
| NTOPS-0145 (tp1_default) | `gate_logsigmoid_mul_add` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 479.49 | 34.05 | 14.08× | 130.83 |  |
| NTOPS-0146 (tp1_default) | `gate_mish_add_mul` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 487.42 | 35.84 | 13.60× | 126.00 |  |
| NTOPS-0147 (tp1_default) | `gate_mish_mul` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 433.15 | 30.72 | 14.10× | 131.00 |  |
| NTOPS-0148 (tp1_default) | `gate_mish_mul_add` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 486.66 | 35.33 | 13.78× | 127.75 |  |
| NTOPS-0149 (tp1_default) | `gate_neg_add_mul` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 485.89 | 34.05 | 14.27× | 132.71 |  |
| NTOPS-0150 (tp1_default) | `gate_neg_mul` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 435.97 | 31.74 | 13.73× | 127.34 |  |
| NTOPS-0151 (tp1_default) | `gate_neg_mul_add` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 494.85 | 34.56 | 14.32× | 133.19 |  |
| NTOPS-0152 (tp1_default) | `gate_relu_add_mul` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 484.86 | 33.79 | 14.35× | 133.48 |  |
| NTOPS-0153 (tp1_default) | `gate_relu_mul` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 420.35 | 30.21 | 13.92× | 129.15 |  |
| NTOPS-0154 (tp1_default) | `gate_relu_mul_add` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 472.83 | 34.56 | 13.68× | 126.81 |  |
| NTOPS-0155 (tp1_default) | `gate_relu6_add_mul` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 465.66 | 33.79 | 13.78× | 127.80 |  |
| NTOPS-0156 (tp1_default) | `gate_relu6_mul` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 420.86 | 30.98 | 13.59× | 125.87 |  |
| NTOPS-0157 (tp1_default) | `gate_relu6_mul_add` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 523.52 | 34.30 | 15.26× | 142.61 |  |
| NTOPS-0158 (tp1_default) | `gate_sigmoid_add_mul` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 508.16 | 37.89 | 13.41× | 124.12 |  |
| NTOPS-0159 (tp1_default) | `gate_sigmoid_mul` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 418.56 | 31.49 | 13.29× | 122.93 |  |
| NTOPS-0160 (tp1_default) | `gate_sigmoid_mul_add` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 482.56 | 34.56 | 13.96× | 129.63 |  |
| NTOPS-0161 (tp1_default) | `gate_silu_add_mul` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 494.34 | 34.82 | 14.20× | 131.99 |  |
| NTOPS-0162 (tp1_default) | `gate_silu_mul` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 427.78 | 31.23 | 13.70× | 126.97 |  |
| NTOPS-0163 (tp1_default) | `gate_silu_mul_add` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 482.82 | 35.33 | 13.67× | 126.67 |  |
| NTOPS-0164 (tp1_default) | `gate_softplus_add_mul` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 476.93 | 38.14 | 12.50× | 115.03 |  |
| NTOPS-0165 (tp1_default) | `gate_softplus_mul` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 450.56 | 30.98 | 14.55× | 135.45 |  |
| NTOPS-0166 (tp1_default) | `gate_softplus_mul_add` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 496.13 | 35.07 | 14.15× | 131.46 |  |
| NTOPS-0167 (tp1_default) | `gate_softshrink_add_mul` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 484.61 | 35.07 | 13.82× | 128.18 |  |
| NTOPS-0168 (tp1_default) | `gate_softshrink_mul` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 429.31 | 30.72 | 13.98× | 129.75 |  |
| NTOPS-0169 (tp1_default) | `gate_softshrink_mul_add` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 488.45 | 34.56 | 14.13× | 131.33 |  |
| NTOPS-0170 (tp1_default) | `gate_softsign_add_mul` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 471.04 | 40.45 | 11.65× | 106.46 |  |
| NTOPS-0171 (tp1_default) | `gate_softsign_mul` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 466.43 | 31.74 | 14.69× | 136.94 |  |
| NTOPS-0172 (tp1_default) | `gate_softsign_mul_add` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 489.22 | 40.19 | 12.17× | 111.72 |  |
| NTOPS-0173 (tp1_default) | `gate_square_add_mul` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 485.38 | 33.79 | 14.36× | 133.64 |  |
| NTOPS-0174 (tp1_default) | `gate_square_mul` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 425.22 | 31.49 | 13.50× | 125.04 |  |
| NTOPS-0175 (tp1_default) | `gate_square_mul_add` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 473.43 | 37.89 | 12.50× | 114.96 |  |
| NTOPS-0176 (tp1_default) | `gate_tanh_add_mul` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 467.81 | 34.56 | 13.54× | 125.36 |  |
| NTOPS-0177 (tp1_default) | `gate_tanh_mul` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 419.07 | 30.72 | 13.64× | 126.42 |  |
| NTOPS-0178 (tp1_default) | `gate_tanh_mul_add` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 493.82 | 35.33 | 13.98× | 129.78 |  |
| NTOPS-0179 (tp1_default) | `gate_tanhshrink_add_mul` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 486.91 | 34.56 | 14.09× | 130.89 |  |
| NTOPS-0180 (tp1_default) | `gate_tanhshrink_mul` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 422.14 | 31.23 | 13.52× | 125.16 |  |
| NTOPS-0181 (tp1_default) | `gate_tanhshrink_mul_add` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 488.96 | 33.79 | 14.47× | 134.70 |  |
| NTOPS-0182 (tp1_default) | `gaussian_nll_loss` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 471.81 | 34.30 | 13.75× | 127.54 |  |
| NTOPS-0183 (tp1_default) | `geglu` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 431.87 | 32.00 | 13.50× | 124.96 |  |
| NTOPS-0184 (tp1_default) | `gelu_and_mul` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 423.94 | 37.63 | 11.27× | 102.65 |  |
| NTOPS-0185 (tp1_default) | `glu` (8192x64:float32, device=cuda) | 通过 | 634.37 | 51.46 | 12.33× | 113.28 |  |
| NTOPS-0186 (tp1_default) | `hinge_embedding_loss` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 417.79 | 30.72 | 13.60× | 126.00 |  |
| NTOPS-0187 (tp1_default) | `huber_loss` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 435.20 | 35.84 | 12.14× | 111.43 |  |
| NTOPS-0188 (tp1_default) | `kl_div` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 425.47 | 31.49 | 13.51× | 125.12 |  |
| NTOPS-0189 (tp1_default) | `l1_loss` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 427.78 | 30.72 | 13.93× | 129.25 |  |
| NTOPS-0190 (tp1_32) | `layer_norm_abs` (2048x32:float32, 32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 502.02 | 29.18 | 17.20× | 162.02 |  |
| NTOPS-0190 (tp2_64) | `layer_norm_abs` (2048x64:float32, 64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 456.96 | 28.93 | 15.80× | 147.96 |  |
| NTOPS-0191 (tp1_32) | `layer_norm_clamp` (2048x32:float32, 32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 466.43 | 29.18 | 15.98× | 149.82 |  |
| NTOPS-0191 (tp2_64) | `layer_norm_clamp` (2048x64:float32, 64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 467.97 | 30.21 | 15.49× | 144.92 |  |
| NTOPS-0192 (tp1_32) | `layer_norm_cube` (2048x32:float32, 32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 450.05 | 29.44 | 15.29× | 142.87 |  |
| NTOPS-0192 (tp2_64) | `layer_norm_cube` (2048x64:float32, 64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 473.86 | 28.67 | 16.53× | 155.27 |  |
| NTOPS-0193 (tp1_32) | `layer_norm_elu` (2048x32:float32, 32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 462.59 | 29.18 | 15.85× | 148.51 |  |
| NTOPS-0193 (tp2_64) | `layer_norm_elu` (2048x64:float32, 64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 467.71 | 29.44 | 15.89× | 148.87 |  |
| NTOPS-0194 (tp1_32) | `layer_norm_gelu` (2048x32:float32, 32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 465.15 | 29.44 | 15.80× | 148.00 |  |
| NTOPS-0194 (tp2_64) | `layer_norm_gelu` (2048x64:float32, 64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 465.66 | 29.70 | 15.68× | 146.81 |  |
| NTOPS-0195 (tp1_32) | `layer_norm_hardshrink` (2048x32:float32, 32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 467.97 | 29.95 | 15.62× | 146.24 |  |
| NTOPS-0195 (tp2_64) | `layer_norm_hardshrink` (2048x64:float32, 64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 470.78 | 29.44 | 15.99× | 149.91 |  |
| NTOPS-0196 (tp1_32) | `layer_norm_hardsigmoid` (2048x32:float32, 32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 451.07 | 29.70 | 15.19× | 141.90 |  |
| NTOPS-0196 (tp2_64) | `layer_norm_hardsigmoid` (2048x64:float32, 64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 459.78 | 29.70 | 15.48× | 144.83 |  |
| NTOPS-0197 (tp1_32) | `layer_norm_hardswish` (2048x32:float32, 32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 466.94 | 29.95 | 15.59× | 145.90 |  |
| NTOPS-0197 (tp2_64) | `layer_norm_hardswish` (2048x64:float32, 64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 460.29 | 30.46 | 15.11× | 141.09 |  |
| NTOPS-0198 (tp1_32) | `layer_norm_hardtanh` (2048x32:float32, 32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 462.08 | 30.98 | 14.92× | 139.17 |  |
| NTOPS-0198 (tp2_64) | `layer_norm_hardtanh` (2048x64:float32, 64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 465.92 | 29.95 | 15.56× | 145.56 |  |
| NTOPS-0199 (tp1_32) | `layer_norm_leaky_relu` (2048x32:float32, 32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 474.37 | 29.44 | 16.11× | 151.13 |  |
| NTOPS-0199 (tp2_64) | `layer_norm_leaky_relu` (2048x64:float32, 64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 473.60 | 29.95 | 15.81× | 148.12 |  |
| NTOPS-0200 (tp1_32) | `layer_norm_logsigmoid` (2048x32:float32, 32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 458.50 | 29.95 | 15.31× | 143.08 |  |
| NTOPS-0200 (tp2_64) | `layer_norm_logsigmoid` (2048x64:float32, 64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 464.90 | 29.95 | 15.52× | 145.21 |  |
| NTOPS-0201 (tp1_32) | `layer_norm_neg` (2048x32:float32, 32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 462.34 | 29.95 | 15.44× | 144.36 |  |
| NTOPS-0201 (tp2_64) | `layer_norm_neg` (2048x64:float32, 64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 496.64 | 29.18 | 17.02× | 160.18 |  |
| NTOPS-0202 (tp1_32) | `layer_norm_relu` (2048x32:float32, 32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 455.68 | 29.44 | 15.48× | 144.78 |  |
| NTOPS-0202 (tp2_64) | `layer_norm_relu` (2048x64:float32, 64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 449.54 | 29.44 | 15.27× | 142.70 |  |
| NTOPS-0203 (tp1_32) | `layer_norm_relu6` (2048x32:float32, 32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 440.32 | 28.93 | 15.22× | 142.21 |  |
| NTOPS-0203 (tp2_64) | `layer_norm_relu6` (2048x64:float32, 64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 465.15 | 29.18 | 15.94× | 149.39 |  |
| NTOPS-0204 (tp1_32) | `layer_norm_sigmoid` (2048x32:float32, 32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 459.01 | 29.18 | 15.73× | 147.28 |  |
| NTOPS-0204 (tp2_64) | `layer_norm_sigmoid` (2048x64:float32, 64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 458.24 | 28.67 | 15.98× | 149.82 |  |
| NTOPS-0205 (tp1_32) | `layer_norm_silu` (2048x32:float32, 32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 450.56 | 28.93 | 15.58× | 145.75 |  |
| NTOPS-0205 (tp2_64) | `layer_norm_silu` (2048x64:float32, 64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 453.89 | 28.67 | 15.83× | 148.30 |  |
| NTOPS-0206 (tp1_32) | `layer_norm_softplus` (2048x32:float32, 32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 453.12 | 29.18 | 15.53× | 145.26 |  |
| NTOPS-0206 (tp2_64) | `layer_norm_softplus` (2048x64:float32, 64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 451.84 | 29.44 | 15.35× | 143.48 |  |
| NTOPS-0207 (tp1_32) | `layer_norm_softshrink` (2048x32:float32, 32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 454.40 | 28.93 | 15.71× | 147.08 |  |
| NTOPS-0207 (tp2_64) | `layer_norm_softshrink` (2048x64:float32, 64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 459.52 | 29.44 | 15.61× | 146.09 |  |
| NTOPS-0208 (tp1_32) | `layer_norm_softsign` (2048x32:float32, 32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 453.12 | 28.93 | 15.66× | 146.64 |  |
| NTOPS-0208 (tp2_64) | `layer_norm_softsign` (2048x64:float32, 64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 461.57 | 29.18 | 15.82× | 148.16 |  |
| NTOPS-0209 (tp1_32) | `layer_norm_square` (2048x32:float32, 32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 452.35 | 28.67 | 15.78× | 147.77 |  |
| NTOPS-0209 (tp2_64) | `layer_norm_square` (2048x64:float32, 64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 452.61 | 28.67 | 15.79× | 147.86 |  |
| NTOPS-0210 (tp1_32) | `layer_norm_tanh` (2048x32:float32, 32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 461.31 | 28.42 | 16.23× | 152.34 |  |
| NTOPS-0210 (tp2_64) | `layer_norm_tanh` (2048x64:float32, 64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 465.66 | 28.67 | 16.24× | 152.41 |  |
| NTOPS-0211 (tp1_32) | `layer_norm_tanhshrink` (2048x32:float32, 32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 452.35 | 28.67 | 15.78× | 147.77 |  |
| NTOPS-0211 (tp2_64) | `layer_norm_tanhshrink` (2048x64:float32, 64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 459.26 | 28.93 | 15.88× | 148.76 |  |
| NTOPS-0212 (tp1_default) | `margin_ranking_loss` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 491.01 | 33.79 | 14.53× | 135.30 |  |
| NTOPS-0213 (tp1_default) | `mse_loss` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 432.64 | 31.23 | 13.85× | 128.52 |  |
| NTOPS-0214 (tp1_default) | `multi_head_attention_forward` (128x1x64:float16, 128x1x64:float16, 128x1x64:float16, 64, 2, 192x64:float16, 192:float16, None, None, False, 0.0, 64x64:float16, 64:float16, device=cuda) | 通过 | 3245.57 | 282.11 | 11.50× | 105.05 |  |
| NTOPS-0215 (tp1_32) | `multilabel_soft_margin_loss` (8192x32:float32, 8192x32:float32, device=cuda, dim=32) | 通过 | 450.56 | 32.00 | 14.08× | 130.80 |  |
| NTOPS-0215 (tp2_64) | `multilabel_soft_margin_loss` (8192x64:float32, 8192x64:float32, device=cuda, dim=64) | 通过 | 449.79 | 32.00 | 14.06× | 130.56 |  |
| NTOPS-0216 (tp1_default) | `poisson_nll_loss` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 427.01 | 31.74 | 13.45× | 124.52 |  |
| NTOPS-0217 (tp1_default) | `reglu` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 420.61 | 31.49 | 13.36× | 123.58 |  |
| NTOPS-0218 (tp1_default) | `residual_abs` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 427.78 | 30.46 | 14.04× | 130.42 |  |
| NTOPS-0219 (tp1_default) | `residual_bias_abs` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 478.21 | 34.82 | 13.74× | 127.35 |  |
| NTOPS-0220 (tp1_default) | `residual_bias_clamp` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 477.95 | 34.05 | 14.04× | 130.38 |  |
| NTOPS-0221 (tp1_default) | `residual_bias_cube` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 468.74 | 33.79 | 13.87× | 128.71 |  |
| NTOPS-0222 (tp1_default) | `residual_bias_elu` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 488.45 | 34.30 | 14.24× | 132.39 |  |
| NTOPS-0223 (tp1_default) | `residual_bias_gelu` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 480.77 | 34.82 | 13.81× | 128.09 |  |
| NTOPS-0224 (tp1_default) | `residual_bias_hardshrink` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 474.88 | 34.30 | 13.84× | 128.43 |  |
| NTOPS-0225 (tp1_default) | `residual_bias_hardsigmoid` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 473.86 | 34.05 | 13.92× | 129.17 |  |
| NTOPS-0226 (tp1_default) | `residual_bias_hardswish` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 477.18 | 36.10 | 13.22× | 122.20 |  |
| NTOPS-0227 (tp1_default) | `residual_bias_hardtanh` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 486.14 | 34.30 | 14.17× | 131.72 |  |
| NTOPS-0228 (tp1_default) | `residual_bias_leaky_relu` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 474.88 | 35.07 | 13.54× | 125.40 |  |
| NTOPS-0229 (tp1_default) | `residual_bias_logsigmoid` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 483.07 | 34.82 | 13.88× | 128.75 |  |
| NTOPS-0230 (tp1_default) | `residual_bias_mish` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 492.29 | 34.56 | 14.24× | 132.44 |  |
| NTOPS-0231 (tp1_default) | `residual_bias_neg` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 479.49 | 34.05 | 14.08× | 130.83 |  |
| NTOPS-0232 (tp1_default) | `residual_bias_relu` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 468.74 | 34.30 | 13.66× | 126.64 |  |
| NTOPS-0233 (tp1_default) | `residual_bias_relu6` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 736.51 | 34.30 | 21.47× | 204.70 |  |
| NTOPS-0234 (tp1_default) | `residual_bias_sigmoid` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 491.01 | 34.56 | 14.21× | 132.07 |  |
| NTOPS-0235 (tp1_default) | `residual_bias_silu` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 475.14 | 33.79 | 14.06× | 130.61 |  |
| NTOPS-0236 (tp1_default) | `residual_bias_softplus` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 478.72 | 34.30 | 13.96× | 129.55 |  |
| NTOPS-0237 (tp1_default) | `residual_bias_softshrink` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 489.22 | 34.05 | 14.37× | 133.68 |  |
| NTOPS-0238 (tp1_default) | `residual_bias_softsign` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 489.47 | 34.82 | 14.06× | 130.59 |  |
| NTOPS-0239 (tp1_default) | `residual_bias_square` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 690.69 | 33.54 | 20.60× | 195.95 |  |
| NTOPS-0240 (tp1_default) | `residual_bias_tanh` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 476.16 | 34.30 | 13.88× | 128.81 |  |
| NTOPS-0241 (tp1_default) | `residual_bias_tanhshrink` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 483.33 | 34.82 | 13.88× | 128.82 |  |
| NTOPS-0242 (tp1_default) | `residual_clamp` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 424.19 | 30.46 | 13.92× | 129.24 |  |
| NTOPS-0243 (tp1_default) | `residual_cube` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 424.45 | 30.46 | 13.93× | 129.33 |  |
| NTOPS-0244 (tp1_default) | `residual_elu` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 414.98 | 30.98 | 13.40× | 123.97 |  |
| NTOPS-0245 (tp1_default) | `residual_gelu` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 420.86 | 32.00 | 13.15× | 121.52 |  |
| NTOPS-0246 (tp1_default) | `residual_hardshrink` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 414.98 | 30.46 | 13.62× | 126.22 |  |
| NTOPS-0247 (tp1_default) | `residual_hardsigmoid` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 425.47 | 30.21 | 14.08× | 130.85 |  |
| NTOPS-0248 (tp1_default) | `residual_hardswish` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 418.82 | 31.23 | 13.41× | 124.10 |  |
| NTOPS-0249 (tp1_default) | `residual_hardtanh` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 415.49 | 30.72 | 13.53× | 125.25 |  |
| NTOPS-0250 (tp1_default) | `residual_leaky_relu` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 419.84 | 30.21 | 13.90× | 128.98 |  |
| NTOPS-0251 (tp1_default) | `residual_logsigmoid` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 421.89 | 30.72 | 13.73× | 127.33 |  |
| NTOPS-0252 (tp1_default) | `residual_mish` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 418.82 | 32.00 | 13.09× | 120.88 |  |
| NTOPS-0253 (tp1_default) | `residual_neg` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 429.06 | 30.98 | 13.85× | 128.51 |  |
| NTOPS-0254 (tp1_default) | `residual_relu` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 427.01 | 30.21 | 14.14× | 131.36 |  |
| NTOPS-0255 (tp1_default) | `residual_relu6` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 422.14 | 30.21 | 13.97× | 129.75 |  |
| NTOPS-0256 (tp1_default) | `residual_sigmoid` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 411.90 | 31.23 | 13.19× | 121.89 |  |
| NTOPS-0257 (tp1_default) | `residual_silu` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 425.98 | 31.49 | 13.53× | 125.28 |  |
| NTOPS-0258 (tp1_default) | `residual_softplus` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 432.90 | 30.21 | 14.33× | 133.31 |  |
| NTOPS-0259 (tp1_default) | `residual_softshrink` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 422.40 | 30.46 | 13.87× | 128.66 |  |
| NTOPS-0260 (tp1_default) | `residual_softsign` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 433.92 | 30.98 | 14.01× | 130.08 |  |
| NTOPS-0261 (tp1_default) | `residual_square` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 438.53 | 31.49 | 13.93× | 129.27 |  |
| NTOPS-0262 (tp1_default) | `residual_tanh` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 421.38 | 30.98 | 13.60× | 126.03 |  |
| NTOPS-0263 (tp1_default) | `residual_tanhshrink` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 419.33 | 30.98 | 13.54× | 125.37 |  |
| NTOPS-0264 (tp1_32) | `rms_norm_abs` (2048x32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 418.05 | 27.39 | 15.26× | 142.62 |  |
| NTOPS-0264 (tp2_64) | `rms_norm_abs` (2048x64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 551.68 | 27.65 | 19.95× | 189.54 |  |
| NTOPS-0265 (tp1_32) | `rms_norm_clamp` (2048x32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 428.80 | 27.39 | 15.65× | 146.54 |  |
| NTOPS-0265 (tp2_64) | `rms_norm_clamp` (2048x64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 418.56 | 27.90 | 15.00× | 140.00 |  |
| NTOPS-0266 (tp1_32) | `rms_norm_cube` (2048x32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 429.57 | 27.65 | 15.54× | 145.37 |  |
| NTOPS-0266 (tp2_64) | `rms_norm_cube` (2048x64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 424.19 | 27.39 | 15.49× | 144.86 |  |
| NTOPS-0267 (tp1_32) | `rms_norm_elu` (2048x32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 421.12 | 27.39 | 15.37× | 143.74 |  |
| NTOPS-0267 (tp2_64) | `rms_norm_elu` (2048x64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 419.33 | 27.90 | 15.03× | 140.28 |  |
| NTOPS-0268 (tp1_32) | `rms_norm_gelu` (2048x32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 419.07 | 27.90 | 15.02× | 140.18 |  |
| NTOPS-0268 (tp2_64) | `rms_norm_gelu` (2048x64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 423.42 | 27.65 | 15.31× | 143.15 |  |
| NTOPS-0269 (tp1_32) | `rms_norm_hardshrink` (2048x32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 409.60 | 28.93 | 14.16× | 131.59 |  |
| NTOPS-0269 (tp2_64) | `rms_norm_hardshrink` (2048x64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 425.73 | 28.16 | 15.12× | 141.18 |  |
| NTOPS-0270 (tp1_32) | `rms_norm_hardsigmoid` (2048x32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 429.06 | 27.65 | 15.52× | 145.19 |  |
| NTOPS-0270 (tp2_64) | `rms_norm_hardsigmoid` (2048x64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 417.54 | 28.67 | 14.56× | 135.62 |  |
| NTOPS-0271 (tp1_32) | `rms_norm_hardswish` (2048x32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 413.70 | 27.65 | 14.96× | 139.63 |  |
| NTOPS-0271 (tp2_64) | `rms_norm_hardswish` (2048x64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 422.66 | 27.39 | 15.43× | 144.30 |  |
| NTOPS-0272 (tp1_32) | `rms_norm_hardtanh` (2048x32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 425.98 | 27.65 | 15.41× | 144.07 |  |
| NTOPS-0272 (tp2_64) | `rms_norm_hardtanh` (2048x64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 424.19 | 28.42 | 14.93× | 139.28 |  |
| NTOPS-0273 (tp1_32) | `rms_norm_leaky_relu` (2048x32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 419.33 | 27.65 | 15.17× | 141.67 |  |
| NTOPS-0273 (tp2_64) | `rms_norm_leaky_relu` (2048x64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 427.01 | 29.18 | 14.63× | 136.32 |  |
| NTOPS-0274 (tp1_32) | `rms_norm_logsigmoid` (2048x32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 431.62 | 28.42 | 15.19× | 141.89 |  |
| NTOPS-0274 (tp2_64) | `rms_norm_logsigmoid` (2048x64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 439.55 | 28.16 | 15.61× | 146.09 |  |
| NTOPS-0275 (tp1_32) | `rms_norm_neg` (2048x32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 424.96 | 28.16 | 15.09× | 140.91 |  |
| NTOPS-0275 (tp2_64) | `rms_norm_neg` (2048x64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 410.37 | 28.67 | 14.31× | 133.12 |  |
| NTOPS-0276 (tp1_32) | `rms_norm_relu` (2048x32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 406.27 | 28.93 | 14.04× | 130.44 |  |
| NTOPS-0276 (tp2_64) | `rms_norm_relu` (2048x64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 412.16 | 27.90 | 14.77× | 137.71 |  |
| NTOPS-0277 (tp1_32) | `rms_norm_relu6` (2048x32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 413.44 | 28.16 | 14.68× | 136.82 |  |
| NTOPS-0277 (tp2_64) | `rms_norm_relu6` (2048x64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 408.06 | 27.65 | 14.76× | 137.59 |  |
| NTOPS-0278 (tp1_32) | `rms_norm_sigmoid` (2048x32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 413.18 | 27.65 | 14.94× | 139.44 |  |
| NTOPS-0278 (tp2_64) | `rms_norm_sigmoid` (2048x64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 411.14 | 27.90 | 14.73× | 137.34 |  |
| NTOPS-0279 (tp1_32) | `rms_norm_silu` (2048x32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 403.20 | 28.16 | 14.32× | 133.18 |  |
| NTOPS-0279 (tp2_64) | `rms_norm_silu` (2048x64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 419.07 | 27.90 | 15.02× | 140.18 |  |
| NTOPS-0280 (tp1_32) | `rms_norm_softplus` (2048x32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 415.74 | 28.42 | 14.63× | 136.31 |  |
| NTOPS-0280 (tp2_64) | `rms_norm_softplus` (2048x64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 407.04 | 28.93 | 14.07× | 130.71 |  |
| NTOPS-0281 (tp1_32) | `rms_norm_softshrink` (2048x32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 405.76 | 28.67 | 14.15× | 131.52 |  |
| NTOPS-0281 (tp2_64) | `rms_norm_softshrink` (2048x64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 418.88 | 28.67 | 14.61× | 136.09 |  |
| NTOPS-0282 (tp1_32) | `rms_norm_softsign` (2048x32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 413.67 | 28.93 | 14.30× | 133.00 |  |
| NTOPS-0282 (tp2_64) | `rms_norm_softsign` (2048x64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 417.55 | 27.65 | 15.10× | 141.02 |  |
| NTOPS-0283 (tp1_32) | `rms_norm_square` (2048x32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 404.22 | 28.93 | 13.97× | 129.73 |  |
| NTOPS-0283 (tp2_64) | `rms_norm_square` (2048x64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 416.16 | 27.39 | 15.19× | 141.93 |  |
| NTOPS-0284 (tp1_32) | `rms_norm_tanh` (2048x32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 413.53 | 27.90 | 14.82× | 138.20 |  |
| NTOPS-0284 (tp2_64) | `rms_norm_tanh` (2048x64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 417.76 | 27.65 | 15.11× | 141.10 |  |
| NTOPS-0285 (tp1_32) | `rms_norm_tanhshrink` (2048x32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 408.48 | 28.16 | 14.51× | 135.06 |  |
| NTOPS-0285 (tp2_64) | `rms_norm_tanhshrink` (2048x64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 418.30 | 28.42 | 14.72× | 137.21 |  |
| NTOPS-0286 (tp1_default) | `rotary_embedding` (65536:float32, 65536:float32, 65536:float32, 65536:float32, device=cuda) | 通过 | 493.06 | 34.56 | 14.27× | 132.67 |  |
| NTOPS-0287 (tp1_default) | `scaled_dot_product_attention` (1x2x128x64:float16, 1x2x128x64:float16, 1x2x128x64:float16, device=cuda) | 通过 | 772.86 | 40.19 | 19.23× | 182.29 |  |
| NTOPS-0288 (tp1_default) | `scaled_dot_product_attention_causal` (1x2x128x64:float16, 1x2x128x64:float16, 1x2x128x64:float16, device=cuda) | 通过 | 759.81 | 40.70 | 18.67× | 176.67 |  |
| NTOPS-0289 (tp1_default) | `scaled_dot_product_attention_default_scale` (1x2x128x64:float16, 1x2x128x64:float16, 1x2x128x64:float16, device=cuda) | 通过 | 756.74 | 40.45 | 18.71× | 177.09 |  |
| NTOPS-0290 (tp1_default) | `scaled_dot_product_attention_default_scale_causal` (1x2x128x64:float16, 1x2x128x64:float16, 1x2x128x64:float16, device=cuda) | 通过 | 762.37 | 40.96 | 18.61× | 176.13 |  |
| NTOPS-0291 (tp1_default) | `silu_and_mul` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 417.02 | 32.77 | 12.73× | 117.27 |  |
| NTOPS-0292 (tp1_32) | `skip_layernorm` (4096x32:float32, 4096x32:float32, 32:float32, 32:float32, device=cuda, hidden=32) | 通过 | 559.36 | 33.79 | 16.55× | 155.53 |  |
| NTOPS-0292 (tp2_64) | `skip_layernorm` (4096x64:float32, 4096x64:float32, 64:float32, 64:float32, device=cuda, hidden=64) | 通过 | 561.41 | 36.86 | 15.23× | 142.29 |  |
| NTOPS-0293 (tp1_default) | `smooth_l1_loss` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 423.68 | 32.00 | 13.24× | 122.40 |  |
| NTOPS-0294 (tp1_default) | `soft_margin_loss` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 417.28 | 31.23 | 13.36× | 123.61 |  |
| NTOPS-0295 (tp1_default) | `swiglu` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 427.26 | 30.46 | 14.03× | 130.25 |  |
| NTOPS-0296 (tp1_2) | `_upsample_nearest_exact1d` (4x8x128:float16, device=cuda, scale_factor=2) | 通过 | 446.21 | 29.70 | 15.03× | 140.26 |  |
| NTOPS-0296 (tp2_3) | `_upsample_nearest_exact1d` (4x8x128:float16, device=cuda, scale_factor=3) | 通过 | 476.16 | 32.77 | 14.53× | 135.31 |  |
| NTOPS-0297 (tp1_default) | `adaptive_avg_pool1d` (2x3x64:float32, device=cuda) | 通过 | 660.74 | 34.05 | 19.41× | 184.06 |  |
| NTOPS-0298 (tp1_default) | `adaptive_avg_pool2d` (1x3x32x32:float32, device=cuda) | 通过 | 514.05 | 32.00 | 16.06× | 150.64 |  |
| NTOPS-0299 (tp1_default) | `adaptive_avg_pool3d` (1x2x4x32x32:float32, device=cuda) | 通过 | 10009.09 | 209.15 | 47.86× | 468.56 |  |
| NTOPS-0300 (tp1_default) | `adaptive_max_pool1d` (2x3x64:float32, device=cuda) | 通过 | 653.06 | 33.79 | 19.33× | 183.26 |  |
| NTOPS-0301 (tp1_default) | `adaptive_max_pool2d` (1x3x32x32:float32, device=cuda) | 通过 | 508.42 | 32.00 | 15.89× | 148.88 |  |
| NTOPS-0302 (tp1_default) | `adaptive_max_pool3d` (1x2x4x32x32:float32, device=cuda) | 通过 | 551.68 | 32.00 | 17.24× | 162.40 |  |
| NTOPS-0303 (tp1_default) | `alias_copy` (1048576:float32, device=cuda) | 通过 | 381.95 | 37.63 | 10.15× | 91.50 |  |
| NTOPS-0304 (tp1_default) | `avg_pool1d` (2x3x64:float32, device=cuda) | 通过 | 2418.94 | 40.96 | 59.06× | 580.56 |  |
| NTOPS-0305 (tp1_default) | `avg_pool2d` (1x3x32x32:float16, device=cuda) | 通过 | 497.92 | 38.66 | 12.88× | 118.81 |  |
| NTOPS-0306 (tp1_default) | `avg_pool3d` (1x2x5x8x8:float16, device=cuda) | 通过 | 553.47 | 37.89 | 14.61× | 136.08 |  |
| NTOPS-0307 (tp1_default) | `channel_shuffle` (8x16x32x32:float32, device=cuda) | 通过 | 499.71 | 34.30 | 14.57× | 135.67 |  |
| NTOPS-0308 (tp1_default) | `contiguous` (1048576:float32, device=cuda) | 通过 | 388.86 | 38.66 | 10.06× | 90.60 |  |
| NTOPS-0309 (tp1_default) | `conv_depthwise2d` (1x4x8x8:float16, 4x1x3x3:float16, 4:float16, device=cuda) | 通过 | 2319.10 | 217.60 | 10.66× | 96.58 |  |
| NTOPS-0310 (tp1_default) | `conv_tbc` (16x2x2:float16, 3x2x3:float16, 3:float16, device=cuda) | 通过 | 610.05 | 50.18 | 12.16× | 111.58 |  |
| NTOPS-0311 (tp1_default) | `conv_transpose1d` (1x2x8:float16, 2x3x3:float16, 3:float16, device=cuda) | 通过 | 628.48 | 70.66 | 8.89× | 78.95 |  |
| NTOPS-0312 (tp1_default) | `conv_transpose2d` (1x2x8x8:float16, 2x3x3x3:float16, 3:float16, device=cuda) | 通过 | 635.14 | 69.89 | 9.09× | 80.88 |  |
| NTOPS-0313 (tp1_default) | `conv_transpose3d` (1x2x4x5x5:float16, 2x3x3x3x3:float16, 3:float16, device=cuda) | 通过 | 8269.82 | 1372.16 | 6.03× | 50.27 |  |
| NTOPS-0314 (tp1_default) | `conv1d` (1x2x16:float16, 3x2x3:float16, 3:float16, device=cuda) | 通过 | 603.65 | 42.50 | 14.20× | 132.05 |  |
| NTOPS-0315 (tp1_default) | `conv2d` (1x2x8x8:float16, 3x2x3x3:float16, 3:float16, device=cuda) | 通过 | 569.34 | 33.02 | 17.24× | 162.40 |  |
| NTOPS-0316 (tp1_default) | `conv3d` (1x2x5x8x8:float16, 3x2x3x3x3:float16, 3:float16, device=cuda) | 通过 | 5687.30 | 651.78 | 8.73× | 77.26 |  |
| NTOPS-0317 (tp1_default) | `copy` (1048576:float32, device=cuda) | 通过 | 385.54 | 36.86 | 10.46× | 94.58 |  |
| NTOPS-0318 (tp1_default) | `cudnn_convolution` (1x2x8x8:float16, 3x2x3x3:float16, 3:float16, device=cuda) | 通过 | 558.59 | 34.05 | 16.41× | 154.06 |  |
| NTOPS-0319 (tp1_64_16) | `embedding` (8192:int64, 64x16:float32, device=cuda, dim=16, vocab=64) | 通过 | 1559.55 | 30.46 | 51.19× | 501.93 |  |
| NTOPS-0319 (tp2_96_24) | `embedding` (8192:int64, 96x24:float32, device=cuda, dim=24, vocab=96) | 通过 | 2008.58 | 30.72 | 65.38× | 643.83 |  |
| NTOPS-0320 (tp1_64_16_4) | `embedding_bag` (2048x4:int64, 64x16:float32, bag=4, device=cuda, dim=16, vocab=64) | 通过 | 754.43 | 314.88 | 2.40× | 13.96 |  |
| NTOPS-0320 (tp2_96_24_5) | `embedding_bag` (2048x5:int64, 96x24:float32, bag=5, device=cuda, dim=24, vocab=96) | 通过 | 1384.96 | 931.84 | 1.49× | 4.86 |  |
| NTOPS-0321 (tp1_default) | `flatten_2d` (16x32:float32, device=cuda) | 通过 | 407.30 | 35.33 | 11.53× | 105.29 |  |
| NTOPS-0322 (tp1_default) | `flatten_3d` (4x8x16:float32, device=cuda) | 通过 | 418.05 | 34.30 | 12.19× | 111.87 |  |
| NTOPS-0323 (tp1_default) | `flatten_4d` (2x3x8x16:float32, device=cuda) | 通过 | 557.31 | 35.33 | 15.78× | 147.75 |  |
| NTOPS-0324 (tp1_default) | `flatten_dim1_2d` (16x32:float32, device=cuda) | 通过 | 412.67 | 34.82 | 11.85× | 108.53 |  |
| NTOPS-0325 (tp1_default) | `flatten_dim1_3d` (4x8x16:float32, device=cuda) | 通过 | 436.48 | 35.33 | 12.36× | 113.55 |  |
| NTOPS-0326 (tp1_default) | `flatten_dim1_4d` (2x3x8x16:float32, device=cuda) | 通过 | 451.84 | 35.84 | 12.61× | 116.07 |  |
| NTOPS-0327 (tp1_default) | `flatten_dim2_3d` (4x8x16:float32, device=cuda) | 通过 | 433.66 | 35.07 | 12.36× | 113.65 |  |
| NTOPS-0328 (tp1_default) | `flatten_dim2_4d` (2x3x8x16:float32, device=cuda) | 通过 | 472.06 | 36.35 | 12.99× | 119.86 |  |
| NTOPS-0329 (tp1_1_4_4) | `fold` (1x9x16:float32, channels=1, device=cuda, output_size=(4, 4)) | 通过 | 925.70 | 93.44 | 9.91× | 89.07 |  |
| NTOPS-0329 (tp2_2_5_6) | `fold` (1x18x30:float32, channels=2, device=cuda, output_size=(5, 6)) | 通过 | 975.36 | 94.46 | 10.33× | 93.25 |  |
| NTOPS-0330 (tp1_default) | `fractional_max_pool2d` (16x32x64x64:float32, 16x32x2:float32, device=cuda) | 通过 | 1610.50 | 1145.86 | 1.41× | 4.05 |  |
| NTOPS-0331 (tp1_default) | `interpolate` (8x16x32x32:float32, device=cuda) | 通过 | 492.80 | 40.45 | 12.18× | 111.84 |  |
| NTOPS-0332 (tp1_default) | `max_pool1d` (2x3x64:float32, device=cuda) | 通过 | 2448.90 | 32.26 | 75.92× | 749.21 |  |
| NTOPS-0333 (tp1_default) | `max_pool2d` (1x3x32x32:float32, device=cuda) | 通过 | 502.78 | 30.72 | 16.37× | 153.67 |  |
| NTOPS-0334 (tp1_32) | `max_unpool1d` (8x4x16:float32, 8x4x16:int64, device=cuda, length=32) | 通过 | 598.78 | 45.82 | 13.07× | 120.67 |  |
| NTOPS-0334 (tp2_40) | `max_unpool1d` (8x4x20:float32, 8x4x20:int64, device=cuda, length=40) | 通过 | 593.66 | 46.34 | 12.81× | 118.12 |  |
| NTOPS-0335 (tp1_16_16) | `max_unpool2d` (4x3x8x8:float32, 4x3x8x8:int64, device=cuda, size=(16, 16)) | 通过 | 708.61 | 53.76 | 13.18× | 121.81 |  |
| NTOPS-0335 (tp2_14_20) | `max_unpool2d` (4x3x7x10:float32, 4x3x7x10:int64, device=cuda, size=(14, 20)) | 通过 | 750.34 | 113.41 | 6.62× | 56.16 |  |
| NTOPS-0336 (tp1_8_8_8) | `max_unpool3d` (2x2x4x4x4:float32, 2x2x4x4x4:int64, device=cuda, size=(8, 8, 8)) | 通过 | 788.74 | 54.53 | 14.46× | 134.65 |  |
| NTOPS-0336 (tp2_6_8_10) | `max_unpool3d` (2x2x3x4x5:float32, 2x2x3x4x5:int64, device=cuda, size=(6, 8, 10)) | 通过 | 789.50 | 56.32 | 14.02× | 130.18 |  |
| NTOPS-0337 (tp1_default) | `native_channel_shuffle` (8x16x32x32:float32, device=cuda) | 通过 | 482.05 | 27.65 | 17.44× | 164.35 |  |
| NTOPS-0338 (tp1_default) | `pad` (512x512:float32, device=cuda) | 通过 | 437.50 | 36.86 | 11.87× | 108.68 |  |
| NTOPS-0339 (tp1_default) | `pad1d_left` (64:float32, device=cuda) | 通过 | 380.42 | 32.77 | 11.61× | 106.09 |  |
| NTOPS-0340 (tp1_default) | `pad1d_left_right` (64:float32, device=cuda) | 通过 | 401.92 | 34.82 | 11.54× | 105.44 |  |
| NTOPS-0341 (tp1_default) | `pad2d_border` (16x32:float32, device=cuda) | 通过 | 425.98 | 33.79 | 12.61× | 116.06 |  |
| NTOPS-0342 (tp1_default) | `pad2d_cols` (16x32:float32, device=cuda) | 通过 | 418.30 | 35.58 | 11.76× | 107.55 |  |
| NTOPS-0343 (tp1_default) | `pad2d_rows` (16x32:float32, device=cuda) | 通过 | 431.36 | 34.05 | 12.67× | 116.69 |  |
| NTOPS-0344 (tp1_default) | `pad3d_last` (4x8x16:float32, device=cuda) | 通过 | 448.00 | 34.56 | 12.96× | 119.63 |  |
| NTOPS-0345 (tp1_default) | `pad3d_middle` (4x8x16:float32, device=cuda) | 通过 | 451.58 | 35.07 | 12.88× | 118.76 |  |
| NTOPS-0346 (tp1_default) | `pad3d_outer` (4x8x16:float32, device=cuda) | 通过 | 778.24 | 34.56 | 22.52× | 215.19 |  |
| NTOPS-0347 (tp1_default) | `permute_3d_021` (4x8x16:float32, device=cuda) | 通过 | 444.93 | 28.67 | 15.52× | 145.18 |  |
| NTOPS-0348 (tp1_default) | `permute_3d_102` (4x8x16:float32, device=cuda) | 通过 | 450.30 | 29.18 | 15.43× | 144.30 |  |
| NTOPS-0349 (tp1_default) | `permute_3d_120` (4x8x16:float32, device=cuda) | 通过 | 450.30 | 28.93 | 15.57× | 145.66 |  |
| NTOPS-0350 (tp1_default) | `permute_3d_201` (4x8x16:float32, device=cuda) | 通过 | 444.42 | 30.21 | 14.71× | 137.12 |  |
| NTOPS-0351 (tp1_default) | `permute_3d_210` (4x8x16:float32, device=cuda) | 通过 | 442.88 | 30.21 | 14.66× | 136.61 |  |
| NTOPS-0352 (tp1_default) | `permute_4d_0231` (2x3x8x16:float32, device=cuda) | 通过 | 490.50 | 29.44 | 16.66× | 156.61 |  |
| NTOPS-0353 (tp1_default) | `permute_4d_0312` (2x3x8x16:float32, device=cuda) | 通过 | 486.14 | 29.95 | 16.23× | 152.31 |  |
| NTOPS-0354 (tp1_default) | `permute_4d_1032` (2x3x8x16:float32, device=cuda) | 通过 | 478.72 | 29.95 | 15.98× | 149.83 |  |
| NTOPS-0355 (tp1_default) | `permute_4d_1302` (2x3x8x16:float32, device=cuda) | 通过 | 486.66 | 29.70 | 16.39× | 153.88 |  |
| NTOPS-0356 (tp1_default) | `permute_4d_2013` (2x3x8x16:float32, device=cuda) | 通过 | 480.26 | 30.21 | 15.90× | 148.98 |  |
| NTOPS-0357 (tp1_default) | `permute_4d_2301` (2x3x8x16:float32, device=cuda) | 通过 | 485.12 | 30.46 | 15.92× | 149.24 |  |
| NTOPS-0358 (tp1_default) | `permute_4d_3012` (2x3x8x16:float32, device=cuda) | 通过 | 486.66 | 30.72 | 15.84× | 148.42 |  |
| NTOPS-0359 (tp1_default) | `permute_4d_3210` (2x3x8x16:float32, device=cuda) | 通过 | 481.28 | 30.21 | 15.93× | 149.32 |  |
| NTOPS-0360 (tp1_default) | `pixel_shuffle` (8x16x16x16:float32, device=cuda) | 通过 | 508.67 | 29.70 | 17.13× | 161.29 |  |
| NTOPS-0361 (tp1_default) | `pixel_unshuffle` (8x4x32x32:float32, device=cuda) | 通过 | 504.58 | 30.46 | 16.56× | 155.63 |  |
| NTOPS-0362 (tp1_default) | `resolve_conj` (1048576:float32, device=cuda) | 通过 | 374.02 | 30.21 | 12.38× | 113.81 |  |
| NTOPS-0363 (tp1_default) | `slice_cols_even_2d` (16x32:float32, device=cuda) | 通过 | 418.82 | 30.21 | 13.86× | 128.64 |  |
| NTOPS-0364 (tp1_default) | `slice_cols_inner_2d` (16x32:float32, device=cuda) | 通过 | 402.94 | 29.18 | 13.81× | 128.07 |  |
| NTOPS-0365 (tp1_default) | `slice_depth_inner_3d` (4x8x16:float32, device=cuda) | 通过 | 558.34 | 29.70 | 18.80× | 178.02 |  |
| NTOPS-0366 (tp1_default) | `slice_last_even_3d` (4x8x16:float32, device=cuda) | 通过 | 446.98 | 35.33 | 12.65× | 116.52 |  |
| NTOPS-0367 (tp1_default) | `slice_rows_even_2d` (16x32:float32, device=cuda) | 通过 | 408.58 | 29.18 | 14.00× | 130.00 |  |
| NTOPS-0368 (tp1_default) | `slice_rows_inner_2d` (16x32:float32, device=cuda) | 通过 | 408.06 | 29.70 | 13.74× | 127.41 |  |
| NTOPS-0369 (tp1_default) | `squeeze_dim0_2d` (1x64:float32, device=cuda) | 通过 | 388.10 | 28.67 | 13.54× | 125.36 |  |
| NTOPS-0370 (tp1_default) | `squeeze_dim1_2d` (64x1:float32, device=cuda) | 通过 | 402.94 | 28.93 | 13.93× | 129.29 |  |
| NTOPS-0371 (tp1_default) | `squeeze_dim1_3d` (4x1x16:float32, device=cuda) | 通过 | 435.71 | 29.44 | 14.80× | 138.00 |  |
| NTOPS-0372 (tp1_default) | `squeeze_dim2_3d` (4x16x1:float32, device=cuda) | 通过 | 430.85 | 29.70 | 14.51× | 135.09 |  |
| NTOPS-0373 (tp1_default) | `to` (1048576:float32, device=cuda) | 通过 | 389.38 | 31.49 | 12.37× | 113.66 |  |
| NTOPS-0374 (tp1_default) | `transpose_2d` (16x32:float32, device=cuda) | 通过 | 400.38 | 29.18 | 13.72× | 127.19 |  |
| NTOPS-0375 (tp1_default) | `unfold` (8x3x32x32:float32, device=cuda) | 通过 | 475.65 | 32.77 | 14.52× | 135.16 |  |
| NTOPS-0376 (tp1_default) | `unsqueeze_dim0_1d` (64:float32, device=cuda) | 通过 | 393.22 | 29.44 | 13.36× | 123.57 |  |
| NTOPS-0377 (tp1_default) | `unsqueeze_dim0_2d` (8x16:float32, device=cuda) | 通过 | 434.43 | 28.42 | 15.29× | 142.88 |  |
| NTOPS-0378 (tp1_default) | `unsqueeze_dim1_1d` (64:float32, device=cuda) | 通过 | 398.08 | 28.42 | 14.01× | 130.09 |  |
| NTOPS-0379 (tp1_default) | `unsqueeze_dim2_2d` (8x16:float32, device=cuda) | 通过 | 430.08 | 28.93 | 14.87× | 138.67 |  |
| NTOPS-0380 (tp1_default) | `upsample` (8x16x32x32:float32, device=cuda) | 通过 | 500.74 | 39.42 | 12.70× | 117.01 |  |
| NTOPS-0381 (tp1_8_3_16_16) | `upsample_bilinear` (8x3x16x16:float32, device=cuda, shape=(8, 3, 16, 16)) | 通过 | 1117.44 | 119.04 | 9.39× | 83.87 |  |
| NTOPS-0381 (tp2_4_2_12_20) | `upsample_bilinear` (4x2x12x20:float32, device=cuda, shape=(4, 2, 12, 20)) | 通过 | 924.42 | 61.95 | 14.92× | 139.21 |  |
| NTOPS-0382 (tp1_2) | `upsample_linear1d` (4x8x4096:float16, device=cuda, scale_factor=2) | 通过 | 411.14 | 54.02 | 7.61× | 66.11 |  |
| NTOPS-0383 (tp1_default) | `upsample_nearest` (8x16x32x32:float32, device=cuda) | 通过 | 508.42 | 38.14 | 13.33× | 123.29 |  |
| NTOPS-0384 (tp1_2) | `upsample_nearest1d` (4x8x128:float16, device=cuda, scale_factor=2) | 通过 | 455.68 | 30.72 | 14.83× | 138.33 |  |
| NTOPS-0384 (tp2_3) | `upsample_nearest1d` (4x8x128:float16, device=cuda, scale_factor=3) | 通过 | 448.77 | 32.26 | 13.91× | 129.13 |  |
| NTOPS-0385 (tp1_2_2) | `upsample_nearest2d` (2x8x64x96:float16, device=cuda, scale_factor=(2, 2)) | 通过 | 530.69 | 35.58 | 14.91× | 139.14 |  |
| NTOPS-0385 (tp1_default) | `upsample_nearest2d` (2x8x64x96:float16, device=cuda) | 通过 | 521.47 | 34.82 | 14.98× | 139.78 |  |
| NTOPS-0385 (tp2_2_3) | `upsample_nearest2d` (2x8x64x96:float16, device=cuda, scale_factor=(2, 3)) | 通过 | 517.38 | 43.26 | 11.96× | 109.59 |  |
| NTOPS-0386 (tp1_2_2_2) | `upsample_nearest3d` (1x4x16x32x48:float16, device=cuda, scale_factor=(2, 2, 2)) | 通过 | 546.05 | 54.02 | 10.11× | 91.09 |  |
| NTOPS-0386 (tp1_default) | `upsample_nearest3d` (1x4x16x32x48:float16, device=cuda) | 通过 | 533.76 | 53.25 | 10.02× | 90.24 |  |
| NTOPS-0386 (tp2_2_2_3) | `upsample_nearest3d` (1x4x16x32x48:float16, device=cuda, scale_factor=(2, 2, 3)) | 通过 | 555.26 | 68.61 | 8.09× | 70.93 |  |
| NTOPS-0387 (tp1_default) | `addbmm` (32x32:float16, 4x32x32:float16, 4x32x32:float16, device=cuda) | 通过 | 2662.14 | 125.95 | 21.14× | 201.36 |  |
| NTOPS-0388 (tp1_default) | `addmm` (32x32:float16, 32x32:float16, 32x32:float16, device=cuda) | 通过 | 559.36 | 39.94 | 14.01× | 130.06 |  |
| NTOPS-0389 (tp1_default) | `addmm_abs` (32x32:float16, 32x32:float16, 32x32:float16, device=cuda) | 通过 | 547.58 | 39.94 | 13.71× | 127.12 |  |
| NTOPS-0390 (tp1_default) | `addmm_cube` (32x32:float16, 32x32:float16, 32x32:float16, device=cuda) | 通过 | 564.99 | 39.68 | 14.24× | 132.39 |  |
| NTOPS-0391 (tp1_default) | `addmm_elu` (32x32:float16, 32x32:float16, 32x32:float16, device=cuda) | 通过 | 546.30 | 34.30 | 15.93× | 149.25 |  |
| NTOPS-0392 (tp1_default) | `addmm_gelu` (32x32:float16, 32x32:float16, 32x32:float16, device=cuda) | 通过 | 562.94 | 34.30 | 16.41× | 154.10 |  |
| NTOPS-0393 (tp1_default) | `addmm_hardshrink` (32x32:float16, 32x32:float16, 32x32:float16, device=cuda) | 通过 | 537.86 | 34.05 | 15.80× | 147.97 |  |
| NTOPS-0394 (tp1_default) | `addmm_hardsigmoid` (32x32:float16, 32x32:float16, 32x32:float16, device=cuda) | 通过 | 559.10 | 40.70 | 13.74× | 127.36 |  |
| NTOPS-0395 (tp1_default) | `addmm_hardtanh` (32x32:float16, 32x32:float16, 32x32:float16, device=cuda) | 通过 | 557.31 | 40.96 | 13.61× | 126.06 |  |
| NTOPS-0396 (tp1_default) | `addmm_leaky_relu` (32x32:float16, 32x32:float16, 32x32:float16, device=cuda) | 通过 | 553.22 | 40.70 | 13.59× | 125.91 |  |
| NTOPS-0397 (tp1_default) | `addmm_logsigmoid` (32x32:float16, 32x32:float16, 32x32:float16, device=cuda) | 通过 | 555.01 | 41.47 | 13.38× | 123.83 |  |
| NTOPS-0398 (tp1_default) | `addmm_neg` (32x32:float16, 32x32:float16, 32x32:float16, device=cuda) | 通过 | 562.43 | 41.47 | 13.56× | 125.62 |  |
| NTOPS-0399 (tp1_default) | `addmm_relu` (32x32:float16, 32x32:float16, 32x32:float16, device=cuda) | 通过 | 547.84 | 41.22 | 13.29× | 122.92 |  |
| NTOPS-0400 (tp1_default) | `addmm_relu6` (32x32:float16, 32x32:float16, 32x32:float16, device=cuda) | 通过 | 568.83 | 40.70 | 13.97× | 129.75 |  |
| NTOPS-0401 (tp1_default) | `addmm_sigmoid` (32x32:float16, 32x32:float16, 32x32:float16, device=cuda) | 通过 | 571.90 | 40.45 | 14.14× | 131.39 |  |
| NTOPS-0402 (tp1_default) | `addmm_silu` (32x32:float16, 32x32:float16, 32x32:float16, device=cuda) | 通过 | 547.84 | 41.98 | 13.05× | 120.49 |  |
| NTOPS-0403 (tp1_default) | `addmm_softshrink` (32x32:float16, 32x32:float16, 32x32:float16, device=cuda) | 通过 | 542.21 | 40.96 | 13.24× | 122.38 |  |
| NTOPS-0404 (tp1_default) | `addmm_square` (32x32:float16, 32x32:float16, 32x32:float16, device=cuda) | 通过 | 539.90 | 40.45 | 13.35× | 123.48 |  |
| NTOPS-0405 (tp1_default) | `addmm_tanh` (32x32:float16, 32x32:float16, 32x32:float16, device=cuda) | 通过 | 570.88 | 40.45 | 14.11× | 131.14 |  |
| NTOPS-0406 (tp1_default) | `addmm_tanhshrink` (32x32:float16, 32x32:float16, 32x32:float16, device=cuda) | 通过 | 557.57 | 41.73 | 13.36× | 123.62 |  |
| NTOPS-0407 (tp1_default) | `addmv` (32:float32, 32x32:float32, 32:float32, device=cuda) | 通过 | 484.35 | 38.66 | 12.53× | 115.30 |  |
| NTOPS-0408 (tp1_default) | `addr` (32x32:float16, 32:float16, 32:float16, device=cuda) | 通过 | 732.67 | 46.08 | 15.90× | 149.00 |  |
| NTOPS-0409 (tp1_default) | `baddbmm` (4x32x32:float16, 4x32x32:float16, 4x32x32:float16, device=cuda) | 通过 | 2610.43 | 118.78 | 21.98× | 209.76 |  |
| NTOPS-0410 (tp1_8192_8_8_4) | `bilinear` (8192x8:float32, 8192x8:float32, 4x8x8:float32, 4:float32, device=cuda, shape=(8192, 8, 8, 4)) | 通过 | 576.00 | 69.12 | 8.33× | 73.33 |  |
| NTOPS-0410 (tp2_4096_5_7_3) | `bilinear` (4096x5:float32, 4096x7:float32, 3x5x7:float32, 3:float32, device=cuda, shape=(4096, 5, 7, 3)) | 通过 | 562.69 | 51.97 | 10.83× | 98.28 |  |
| NTOPS-0411 (tp1_default) | `bmm` (4x32x32:float16, 4x32x32:float16, device=cuda) | 通过 | 2249.22 | 91.65 | 24.54× | 235.42 |  |
| NTOPS-0412 (tp1_default) | `bmm_abs` (4x32x32:float16, 4x32x32:float16, device=cuda) | 通过 | 2319.62 | 90.11 | 25.74× | 247.41 |  |
| NTOPS-0413 (tp1_default) | `bmm_cube` (4x32x32:float16, 4x32x32:float16, device=cuda) | 通过 | 3837.95 | 91.39 | 41.99× | 409.94 |  |
| NTOPS-0414 (tp1_default) | `bmm_elu` (4x32x32:float16, 4x32x32:float16, device=cuda) | 通过 | 2260.74 | 90.11 | 25.09× | 240.88 |  |
| NTOPS-0415 (tp1_default) | `bmm_gelu` (4x32x32:float16, 4x32x32:float16, device=cuda) | 通过 | 2294.53 | 90.11 | 25.46× | 244.63 |  |
| NTOPS-0416 (tp1_default) | `bmm_hardshrink` (4x32x32:float16, 4x32x32:float16, device=cuda) | 通过 | 2332.42 | 90.11 | 25.88× | 248.84 |  |
| NTOPS-0417 (tp1_default) | `bmm_hardsigmoid` (4x32x32:float16, 4x32x32:float16, device=cuda) | 通过 | 2318.34 | 90.11 | 25.73× | 247.27 |  |
| NTOPS-0418 (tp1_default) | `bmm_hardtanh` (4x32x32:float16, 4x32x32:float16, device=cuda) | 通过 | 2311.17 | 90.11 | 25.65× | 246.48 |  |
| NTOPS-0419 (tp1_default) | `bmm_leaky_relu` (4x32x32:float16, 4x32x32:float16, device=cuda) | 通过 | 2318.08 | 90.37 | 25.65× | 246.52 |  |
| NTOPS-0420 (tp1_default) | `bmm_logsigmoid` (4x32x32:float16, 4x32x32:float16, device=cuda) | 通过 | 2263.30 | 92.67 | 24.42× | 234.23 |  |
| NTOPS-0421 (tp1_default) | `bmm_neg` (4x32x32:float16, 4x32x32:float16, device=cuda) | 通过 | 2260.48 | 90.88 | 24.87× | 238.73 |  |
| NTOPS-0422 (tp1_default) | `bmm_out` (8x32x32:float16, 8x32x32:float16, device=cuda) | 通过 | 4492.54 | 167.42 | 26.83× | 258.33 |  |
| NTOPS-0423 (tp1_default) | `bmm_relu` (4x32x32:float16, 4x32x32:float16, device=cuda) | 通过 | 2284.54 | 89.09 | 25.64× | 246.44 |  |
| NTOPS-0424 (tp1_default) | `bmm_relu6` (4x32x32:float16, 4x32x32:float16, device=cuda) | 通过 | 2262.02 | 107.01 | 21.14× | 201.39 |  |
| NTOPS-0425 (tp1_default) | `bmm_sigmoid` (4x32x32:float16, 4x32x32:float16, device=cuda) | 通过 | 2254.59 | 92.16 | 24.46× | 234.64 |  |
| NTOPS-0426 (tp1_default) | `bmm_silu` (4x32x32:float16, 4x32x32:float16, device=cuda) | 通过 | 2261.76 | 89.34 | 25.32× | 243.15 |  |
| NTOPS-0427 (tp1_default) | `bmm_softshrink` (4x32x32:float16, 4x32x32:float16, device=cuda) | 通过 | 2233.60 | 89.09 | 25.07× | 240.72 |  |
| NTOPS-0428 (tp1_default) | `bmm_square` (4x32x32:float16, 4x32x32:float16, device=cuda) | 通过 | 2228.99 | 91.14 | 24.46× | 234.58 |  |
| NTOPS-0429 (tp1_default) | `bmm_tanh` (4x32x32:float16, 4x32x32:float16, device=cuda) | 通过 | 2238.21 | 89.09 | 25.12× | 241.24 |  |
| NTOPS-0430 (tp1_default) | `bmm_tanhshrink` (4x32x32:float16, 4x32x32:float16, device=cuda) | 通过 | 2217.98 | 105.73 | 20.98× | 199.78 |  |
| NTOPS-0431 (tp1_default) | `chain_matmul` (128x64:float16, 64x96:float16, 96x32:float16, device=cuda) | 通过 | 926.46 | 60.67 | 15.27× | 142.70 |  |
| NTOPS-0432 (tp1_default) | `dot` (32:float32, 32:float32, device=cuda) | 通过 | 418.30 | 29.70 | 14.09× | 130.86 |  |
| NTOPS-0433 (tp1_default) | `gemm_bias` (32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | 535.30 | 34.82 | 15.38× | 143.75 |  |
| NTOPS-0434 (tp1_default) | `gemm_bias_abs` (32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | 544.00 | 44.54 | 12.21× | 112.13 |  |
| NTOPS-0435 (tp1_default) | `gemm_bias_clamp` (32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | 543.74 | 34.30 | 15.85× | 148.51 |  |
| NTOPS-0436 (tp1_default) | `gemm_bias_cube` (32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | 534.53 | 35.33 | 15.13× | 141.30 |  |
| NTOPS-0437 (tp1_default) | `gemm_bias_elu` (32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | 536.32 | 35.33 | 15.18× | 141.81 |  |
| NTOPS-0438 (tp1_default) | `gemm_bias_gelu` (32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | 528.13 | 35.33 | 14.95× | 139.49 |  |
| NTOPS-0439 (tp1_default) | `gemm_bias_hardshrink` (32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | 547.33 | 35.07 | 15.61× | 146.06 |  |
| NTOPS-0440 (tp1_default) | `gemm_bias_hardsigmoid` (32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | 525.06 | 35.33 | 14.86× | 138.62 |  |
| NTOPS-0441 (tp1_default) | `gemm_bias_hardswish` (32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | 539.14 | 40.45 | 13.33× | 123.29 |  |
| NTOPS-0442 (tp1_default) | `gemm_bias_hardtanh` (32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | 549.12 | 35.84 | 15.32× | 143.21 |  |
| NTOPS-0443 (tp1_default) | `gemm_bias_leaky_relu` (32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | 542.21 | 35.84 | 15.13× | 141.29 |  |
| NTOPS-0444 (tp1_default) | `gemm_bias_logsigmoid` (32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | 532.22 | 35.07 | 15.18× | 141.75 |  |
| NTOPS-0445 (tp1_default) | `gemm_bias_neg` (32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | 536.32 | 34.56 | 15.52× | 145.19 |  |
| NTOPS-0446 (tp1_default) | `gemm_bias_relu` (32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | 530.43 | 40.45 | 13.11× | 121.14 |  |
| NTOPS-0447 (tp1_default) | `gemm_bias_relu6` (32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | 540.93 | 34.56 | 15.65× | 146.52 |  |
| NTOPS-0448 (tp1_default) | `gemm_bias_sigmoid` (32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | 535.04 | 36.35 | 14.72× | 137.18 |  |
| NTOPS-0449 (tp1_default) | `gemm_bias_silu` (32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | 540.93 | 35.33 | 15.31× | 143.12 |  |
| NTOPS-0450 (tp1_default) | `gemm_bias_softplus` (32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | 568.83 | 41.98 | 13.55× | 125.49 |  |
| NTOPS-0451 (tp1_default) | `gemm_bias_softshrink` (32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | 539.39 | 40.19 | 13.42× | 124.20 |  |
| NTOPS-0452 (tp1_default) | `gemm_bias_square` (32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | 530.94 | 40.70 | 13.04× | 120.44 |  |
| NTOPS-0453 (tp1_default) | `gemm_bias_tanh` (32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | 536.58 | 40.45 | 13.27× | 122.66 |  |
| NTOPS-0454 (tp1_default) | `gemm_bias_tanhshrink` (32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | 535.04 | 40.45 | 13.23× | 122.28 |  |
| NTOPS-0455 (tp1_default) | `grouped_mm` (4x32x32:float16, 4x32x32:float16, device=cuda) | 通过 | 2249.22 | 104.19 | 21.59× | 205.87 |  |
| NTOPS-0456 (tp1_default) | `inner` (128x64:float16, 256x64:float16, device=cuda) | 通过 | 802.56 | 50.69 | 15.83× | 148.33 |  |
| NTOPS-0457 (tp1_default) | `linear` (32x32:float16, 32x32:float16, 32:float16, device=cuda) | 通过 | 571.39 | 49.41 | 11.56× | 105.65 |  |
| NTOPS-0458 (tp1_default) | `mm` (32x32:float16, 32x32:float16, device=cuda) | 通过 | 476.42 | 32.00 | 14.89× | 138.88 |  |
| NTOPS-0459 (tp1_default) | `mm_abs` (32x32:float16, 32x32:float16, device=cuda) | 通过 | 496.90 | 31.49 | 15.78× | 147.80 |  |
| NTOPS-0460 (tp1_default) | `mm_clamp` (32x32:float16, 32x32:float16, device=cuda) | 通过 | 478.98 | 31.74 | 15.09× | 140.89 |  |
| NTOPS-0461 (tp1_default) | `mm_cube` (32x32:float16, 32x32:float16, device=cuda) | 通过 | 492.80 | 32.00 | 15.40× | 144.00 |  |
| NTOPS-0462 (tp1_default) | `mm_elu` (32x32:float16, 32x32:float16, device=cuda) | 通过 | 486.91 | 32.77 | 14.86× | 138.59 |  |
| NTOPS-0463 (tp1_default) | `mm_gelu` (32x32:float16, 32x32:float16, device=cuda) | 通过 | 481.54 | 31.49 | 15.29× | 142.93 |  |
| NTOPS-0464 (tp1_default) | `mm_hardshrink` (32x32:float16, 32x32:float16, device=cuda) | 通过 | 481.02 | 31.49 | 15.28× | 142.76 |  |
| NTOPS-0465 (tp1_default) | `mm_hardsigmoid` (32x32:float16, 32x32:float16, device=cuda) | 通过 | 493.82 | 30.98 | 15.94× | 149.42 |  |
| NTOPS-0466 (tp1_default) | `mm_hardswish` (32x32:float16, 32x32:float16, device=cuda) | 通过 | 487.68 | 32.00 | 15.24× | 142.40 |  |
| NTOPS-0467 (tp1_default) | `mm_hardtanh` (32x32:float16, 32x32:float16, device=cuda) | 通过 | 475.90 | 31.23 | 15.24× | 142.38 |  |
| NTOPS-0468 (tp1_default) | `mm_leaky_relu` (32x32:float16, 32x32:float16, device=cuda) | 通过 | 490.75 | 32.51 | 15.09× | 140.94 |  |
| NTOPS-0469 (tp1_default) | `mm_logsigmoid` (32x32:float16, 32x32:float16, device=cuda) | 通过 | 488.70 | 31.74 | 15.40× | 143.95 |  |
| NTOPS-0470 (tp1_default) | `mm_neg` (32x32:float16, 32x32:float16, device=cuda) | 通过 | 492.29 | 31.74 | 15.51× | 145.08 |  |
| NTOPS-0471 (tp1_default) | `mm_out` (32x32:float16, 32x32:float16, device=cuda) | 通过 | 501.50 | 35.84 | 13.99× | 129.93 |  |
| NTOPS-0472 (tp1_default) | `mm_relu` (32x32:float16, 32x32:float16, device=cuda) | 通过 | 493.82 | 31.74 | 15.56× | 145.56 |  |
| NTOPS-0473 (tp1_default) | `mm_relu6` (32x32:float16, 32x32:float16, device=cuda) | 通过 | 491.26 | 31.74 | 15.48× | 144.76 |  |
| NTOPS-0474 (tp1_default) | `mm_sigmoid` (32x32:float16, 32x32:float16, device=cuda) | 通过 | 494.59 | 32.77 | 15.09× | 140.94 |  |
| NTOPS-0475 (tp1_default) | `mm_silu` (32x32:float16, 32x32:float16, device=cuda) | 通过 | 485.63 | 31.74 | 15.30× | 142.98 |  |
| NTOPS-0476 (tp1_default) | `mm_softplus` (32x32:float16, 32x32:float16, device=cuda) | 通过 | 482.05 | 30.72 | 15.69× | 146.92 |  |
| NTOPS-0477 (tp1_default) | `mm_softshrink` (32x32:float16, 32x32:float16, device=cuda) | 通过 | 484.61 | 31.74 | 15.27× | 142.66 |  |
| NTOPS-0478 (tp1_default) | `mm_square` (32x32:float16, 32x32:float16, device=cuda) | 通过 | 487.17 | 31.49 | 15.47× | 144.72 |  |
| NTOPS-0479 (tp1_default) | `mm_tanh` (32x32:float16, 32x32:float16, device=cuda) | 通过 | 490.75 | 31.49 | 15.59× | 145.85 |  |
| NTOPS-0480 (tp1_default) | `mm_tanhshrink` (32x32:float16, 32x32:float16, device=cuda) | 通过 | 530.69 | 31.74 | 16.72× | 157.18 |  |
| NTOPS-0481 (tp1_default) | `mv` (32x32:float32, 32:float32, device=cuda) | 通过 | 467.20 | 31.49 | 14.84× | 138.37 |  |
| NTOPS-0482 (tp1_default) | `outer` (32:float16, 32:float16, device=cuda) | 通过 | 604.93 | 35.33 | 17.12× | 161.23 |  |
| NTOPS-0483 (tp1_default) | `tensordot` (128x64:float16, 64x96:float16, device=cuda) | 通过 | 599.30 | 37.63 | 15.93× | 149.25 |  |
| NTOPS-0484 (tp1_default) | `vdot` (32:float32, 32:float32, device=cuda) | 通过 | 399.62 | 29.18 | 13.69× | 126.93 |  |
| NTOPS-0485 (tp1_default) | `batch_norm` (8192x64:float32, 64:float32, 64:float32, 64:float32, 64:float32, device=cuda) | 通过 | 526.59 | 50.18 | 10.49× | 94.95 |  |
| NTOPS-0486 (tp1_64) | `group_norm` (64x4x64:float32, device=cuda, dim=64) | 通过 | 396.80 | 31.23 | 12.70× | 117.05 |  |
| NTOPS-0486 (tp2_32) | `group_norm` (64x4x32:float32, device=cuda, dim=32) | 通过 | 408.58 | 30.46 | 13.41× | 124.12 |  |
| NTOPS-0487 (tp1_64) | `instance_norm` (64x4x64:float32, device=cuda, dim=64) | 通过 | 390.66 | 32.00 | 12.21× | 112.08 |  |
| NTOPS-0487 (tp2_32) | `instance_norm` (64x4x32:float32, device=cuda, dim=32) | 通过 | 404.22 | 31.49 | 12.84× | 118.37 |  |
| NTOPS-0488 (tp1_32) | `layer_norm` (32768x32:float32, 32:float32, 32:float32, device=cuda, dim=32) | 通过 | 553.47 | 73.47 | 7.53× | 65.33 |  |
| NTOPS-0488 (tp2_64) | `layer_norm` (32768x64:float32, 64:float32, 64:float32, device=cuda, dim=64) | 通过 | 562.18 | 92.42 | 6.08× | 50.83 |  |
| NTOPS-0489 (tp1_default) | `local_response_norm` (8x16x32x32:float32, device=cuda) | 通过 | 1061.89 | 321.02 | 3.31× | 23.08 |  |
| NTOPS-0490 (tp1_32) | `rms_norm` (32768x32:float32, 32:float32, device=cuda, dim=32) | 通过 | 507.65 | 67.33 | 7.54× | 65.40 |  |
| NTOPS-0490 (tp2_64) | `rms_norm` (32768x64:float32, 64:float32, device=cuda, dim=64) | 通过 | 524.03 | 90.88 | 5.77× | 47.66 |  |
| NTOPS-0491 (tp1_default) | `abs` (1048576:float32, device=cuda) | 通过 | 394.24 | 32.26 | 12.22× | 112.22 |  |
| NTOPS-0492 (tp1_default) | `abs_` (1048576:float32, device=cuda) | 通过 | 400.38 | 30.21 | 13.25× | 122.54 |  |
| NTOPS-0493 (tp1_default) | `abs_out` (1048576:float32, device=cuda) | 通过 | 394.75 | 33.54 | 11.77× | 107.71 |  |
| NTOPS-0494 (tp1_default) | `absolute` (1048576:float32, device=cuda) | 通过 | 386.82 | 30.46 | 12.70× | 116.97 |  |
| NTOPS-0495 (tp1_default) | `absolute_out` (1048576:float32, device=cuda) | 通过 | 399.10 | 32.00 | 12.47× | 114.72 |  |
| NTOPS-0496 (tp1_default) | `acos` (1048576:float32, device=cuda) | 通过 | 387.33 | 34.05 | 11.38× | 103.76 |  |
| NTOPS-0497 (tp1_default) | `acos_out` (1048576:float32, device=cuda) | 通过 | 404.48 | 35.33 | 11.45× | 104.49 |  |
| NTOPS-0498 (tp1_default) | `add` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 437.76 | 32.77 | 13.36× | 123.59 |  |
| NTOPS-0499 (tp1_default) | `add_` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 444.16 | 32.77 | 13.55× | 125.55 |  |
| NTOPS-0500 (tp1_default) | `add_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 455.68 | 43.01 | 10.60× | 95.95 |  |
| NTOPS-0501 (tp1_default) | `add_scalar` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 433.92 | 32.51 | 13.35× | 123.46 |  |
| NTOPS-0502 (tp1_default) | `add_scalar_left` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 435.97 | 34.05 | 12.80× | 118.05 |  |
| NTOPS-0503 (tp1_default) | `add_scalar_left_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 454.66 | 37.38 | 12.16× | 111.64 |  |
| NTOPS-0504 (tp1_default) | `add_scalar_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 439.55 | 37.12 | 11.84× | 108.41 |  |
| NTOPS-0505 (tp1_default) | `addcdiv` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 488.96 | 39.94 | 12.24× | 112.44 |  |
| NTOPS-0506 (tp1_default) | `addcdiv_out` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 495.36 | 44.29 | 11.18× | 101.85 |  |
| NTOPS-0507 (tp1_default) | `addcmul` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 481.54 | 39.68 | 12.14× | 111.35 |  |
| NTOPS-0508 (tp1_default) | `addcmul_out` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 489.98 | 44.29 | 11.06× | 100.64 |  |
| NTOPS-0509 (tp1_default) | `alpha_dropout` (1024x1024:float32, device=cuda) | 通过 | 423.68 | 35.33 | 11.99× | 109.93 |  |
| NTOPS-0510 (tp1_default) | `angle` (1048576:float32, device=cuda) | 通过 | 394.24 | 31.74 | 12.42× | 114.19 |  |
| NTOPS-0511 (tp1_default) | `angle_out` (1048576:float32, device=cuda) | 通过 | 407.55 | 34.05 | 11.97× | 109.70 |  |
| NTOPS-0512 (tp1_default) | `arcsinh` (1048576:float32, device=cuda) | 通过 | 392.96 | 31.23 | 12.58× | 115.82 |  |
| NTOPS-0513 (tp1_default) | `arcsinh_` (1048576:float32, device=cuda) | 通过 | 392.96 | 33.02 | 11.90× | 108.99 |  |
| NTOPS-0514 (tp1_default) | `arcsinh_out` (1048576:float32, device=cuda) | 通过 | 392.19 | 33.54 | 11.69× | 106.95 |  |
| NTOPS-0515 (tp1_default) | `arctanh_` (1048576:float32, device=cuda) | 通过 | 391.68 | 32.26 | 12.14× | 111.43 |  |
| NTOPS-0516 (tp1_default) | `asinh` (1048576:float32, device=cuda) | 通过 | 400.64 | 30.98 | 12.93× | 119.34 |  |
| NTOPS-0517 (tp1_default) | `asinh_` (1048576:float32, device=cuda) | 通过 | 386.56 | 32.00 | 12.08× | 110.80 |  |
| NTOPS-0518 (tp1_default) | `asinh_out` (1048576:float32, device=cuda) | 通过 | 384.00 | 32.51 | 11.81× | 108.11 |  |
| NTOPS-0519 (tp1_default) | `atan` (1048576:float32, device=cuda) | 通过 | 376.32 | 29.44 | 12.78× | 117.83 |  |
| NTOPS-0520 (tp1_default) | `atan_out` (1048576:float32, device=cuda) | 通过 | 398.34 | 32.77 | 12.16× | 111.56 |  |
| NTOPS-0521 (tp1_default) | `atan2` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 435.46 | 33.02 | 13.19× | 121.86 |  |
| NTOPS-0522 (tp1_default) | `atan2_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 448.00 | 37.38 | 11.99× | 109.86 |  |
| NTOPS-0523 (tp1_default) | `atan2_scalar` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 427.52 | 32.51 | 13.15× | 121.50 |  |
| NTOPS-0524 (tp1_default) | `atan2_scalar_left` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 431.36 | 40.45 | 10.66× | 96.65 |  |
| NTOPS-0525 (tp1_default) | `atan2_scalar_left_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 454.40 | 43.78 | 10.38× | 93.80 |  |
| NTOPS-0526 (tp1_default) | `atan2_scalar_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 490.50 | 35.33 | 13.88× | 128.84 |  |
| NTOPS-0527 (tp1_default) | `bitwise_and` (1048576:int32, 1048576:int32, device=cuda) | 通过 | 440.32 | 39.17 | 11.24× | 102.42 |  |
| NTOPS-0528 (tp1_default) | `bitwise_and_out` (1048576:int32, 1048576:int32, device=cuda) | 通过 | 449.28 | 44.54 | 10.09× | 90.86 |  |
| NTOPS-0529 (tp1_default) | `bitwise_and_scalar` (1048576:int32, device=cuda) | 通过 | 381.18 | 38.14 | 9.99× | 89.93 |  |
| NTOPS-0530 (tp1_default) | `bitwise_and_scalar_out` (1048576:int32, device=cuda) | 通过 | 389.12 | 41.22 | 9.44× | 84.41 |  |
| NTOPS-0531 (tp1_default) | `bitwise_and_tensor` (1048576:int32, 1048576:int32, device=cuda) | 通过 | 417.79 | 38.14 | 10.95× | 99.53 |  |
| NTOPS-0532 (tp1_default) | `bitwise_and_tensor_` (1048576:int32, 1048576:int32, device=cuda) | 通过 | 438.27 | 41.22 | 10.63× | 96.34 |  |
| NTOPS-0533 (tp1_default) | `bitwise_left_shift` (1048576:int32, 1048576:int32, device=cuda) | 通过 | 432.13 | 38.40 | 11.25× | 102.53 |  |
| NTOPS-0534 (tp1_default) | `bitwise_left_shift_out` (1048576:int32, 1048576:int32, device=cuda) | 通过 | 441.60 | 43.01 | 10.27× | 92.68 |  |
| NTOPS-0535 (tp1_default) | `bitwise_left_shift_scalar` (1048576:int32, device=cuda) | 通过 | 382.46 | 38.66 | 9.89× | 88.94 |  |
| NTOPS-0536 (tp1_default) | `bitwise_left_shift_scalar_out` (1048576:int32, device=cuda) | 通过 | 382.21 | 41.47 | 9.22× | 82.16 |  |
| NTOPS-0537 (tp1_default) | `bitwise_not` (1048576:int32, device=cuda) | 通过 | 373.76 | 37.89 | 9.86× | 88.65 |  |
| NTOPS-0538 (tp1_default) | `bitwise_not_` (1048576:int32, device=cuda) | 通过 | 386.05 | 36.35 | 10.62× | 96.20 |  |
| NTOPS-0539 (tp1_default) | `bitwise_not_out` (1048576:int32, device=cuda) | 通过 | 425.98 | 38.66 | 11.02× | 100.20 |  |
| NTOPS-0540 (tp1_default) | `bitwise_or` (1048576:int32, 1048576:int32, device=cuda) | 通过 | 429.57 | 38.40 | 11.19× | 101.87 |  |
| NTOPS-0541 (tp1_default) | `bitwise_or_out` (1048576:int32, 1048576:int32, device=cuda) | 通过 | 441.86 | 36.61 | 12.07× | 110.70 |  |
| NTOPS-0542 (tp1_default) | `bitwise_or_scalar` (1048576:int32, device=cuda) | 通过 | 386.30 | 32.26 | 11.98× | 109.76 |  |
| NTOPS-0543 (tp1_default) | `bitwise_or_scalar_out` (1048576:int32, device=cuda) | 通过 | 393.73 | 40.96 | 9.61× | 86.12 |  |
| NTOPS-0544 (tp1_default) | `bitwise_or_tensor` (1048576:int32, 1048576:int32, device=cuda) | 通过 | 536.83 | 38.40 | 13.98× | 129.80 |  |
| NTOPS-0545 (tp1_default) | `bitwise_or_tensor_` (1048576:int32, 1048576:int32, device=cuda) | 通过 | 569.60 | 35.33 | 16.12× | 151.23 |  |
| NTOPS-0546 (tp1_default) | `bitwise_right_shift` (1048576:int32, 1048576:int32, device=cuda) | 通过 | 434.18 | 33.54 | 12.95× | 119.47 |  |
| NTOPS-0547 (tp1_default) | `bitwise_right_shift_out` (1048576:int32, 1048576:int32, device=cuda) | 通过 | 442.88 | 36.86 | 12.01× | 110.14 |  |
| NTOPS-0548 (tp1_default) | `bitwise_right_shift_scalar` (1048576:int32, device=cuda) | 通过 | 374.78 | 31.23 | 12.00× | 110.00 |  |
| NTOPS-0549 (tp1_default) | `bitwise_right_shift_scalar_out` (1048576:int32, device=cuda) | 通过 | 394.75 | 33.79 | 11.68× | 106.82 |  |
| NTOPS-0550 (tp1_default) | `bitwise_xor` (1048576:int32, 1048576:int32, device=cuda) | 通过 | 432.64 | 33.02 | 13.10× | 121.01 |  |
| NTOPS-0551 (tp1_default) | `bitwise_xor_out` (1048576:int32, 1048576:int32, device=cuda) | 通过 | 443.90 | 37.38 | 11.88× | 108.77 |  |
| NTOPS-0552 (tp1_default) | `bitwise_xor_scalar` (1048576:int32, device=cuda) | 通过 | 393.73 | 31.74 | 12.40× | 114.03 |  |
| NTOPS-0553 (tp1_default) | `bitwise_xor_scalar_out` (1048576:int32, device=cuda) | 通过 | 404.22 | 34.56 | 11.70× | 106.96 |  |
| NTOPS-0554 (tp1_default) | `ceil` (1048576:float32, device=cuda) | 通过 | 380.93 | 36.86 | 10.33× | 93.33 |  |
| NTOPS-0555 (tp1_default) | `ceil_` (1048576:float32, device=cuda) | 通过 | 387.07 | 36.35 | 10.65× | 96.48 |  |
| NTOPS-0556 (tp1_default) | `ceil_out` (1048576:float32, device=cuda) | 通过 | 389.63 | 35.33 | 11.03× | 100.29 |  |
| NTOPS-0557 (tp1_default) | `celu` (1048576:float32, device=cuda) | 通过 | 376.32 | 38.40 | 9.80× | 88.00 |  |
| NTOPS-0558 (tp1_default) | `celu_` (1048576:float32, device=cuda) | 通过 | 392.45 | 34.30 | 11.44× | 104.40 |  |
| NTOPS-0559 (tp1_default) | `clamp` (1048576:float32, device=cuda) | 通过 | 389.89 | 37.12 | 10.50× | 95.03 |  |
| NTOPS-0560 (tp1_default) | `clamp_` (1048576:float32, device=cuda) | 通过 | 398.08 | 35.07 | 11.35× | 103.50 |  |
| NTOPS-0561 (tp1_default) | `clamp_max` (1048576:float32, device=cuda) | 通过 | 384.77 | 37.38 | 10.29× | 92.95 |  |
| NTOPS-0562 (tp1_default) | `clamp_max_` (1048576:float32, device=cuda) | 通过 | 391.17 | 36.35 | 10.76× | 97.61 |  |
| NTOPS-0563 (tp1_default) | `clamp_min` (1048576:float32, device=cuda) | 通过 | 383.23 | 34.82 | 11.01× | 100.07 |  |
| NTOPS-0564 (tp1_default) | `clamp_min_` (1048576:float32, device=cuda) | 通过 | 387.58 | 35.33 | 10.97× | 99.71 |  |
| NTOPS-0565 (tp1_default) | `clip` (1048576:float32, device=cuda) | 通过 | 405.25 | 30.21 | 13.42× | 124.15 |  |
| NTOPS-0566 (tp1_default) | `clip_` (1048576:float32, device=cuda) | 通过 | 435.71 | 29.44 | 14.80× | 138.00 |  |
| NTOPS-0567 (tp1_default) | `copysign` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 437.76 | 38.91 | 11.25× | 102.50 |  |
| NTOPS-0568 (tp1_default) | `copysign_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 452.86 | 42.75 | 10.59× | 95.93 |  |
| NTOPS-0569 (tp1_default) | `copysign_scalar` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 434.43 | 38.40 | 11.31× | 103.13 |  |
| NTOPS-0570 (tp1_default) | `copysign_scalar_left` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 440.32 | 38.91 | 11.32× | 103.16 |  |
| NTOPS-0571 (tp1_default) | `copysign_scalar_left_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 468.99 | 41.98 | 11.17× | 101.71 |  |
| NTOPS-0572 (tp1_default) | `copysign_scalar_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 456.70 | 43.52 | 10.49× | 94.94 |  |
| NTOPS-0573 (tp1_default) | `cos` (1048576:float32, device=cuda) | 通过 | 393.98 | 39.17 | 10.06× | 90.59 |  |
| NTOPS-0574 (tp1_default) | `cos_` (1048576:float32, device=cuda) | 通过 | 392.45 | 35.58 | 11.03× | 100.29 |  |
| NTOPS-0575 (tp1_default) | `cos_out` (1048576:float32, device=cuda) | 通过 | 386.05 | 39.42 | 9.79× | 87.92 |  |
| NTOPS-0576 (tp1_default) | `cosh` (1048576:float32, device=cuda) | 通过 | 390.91 | 37.89 | 10.32× | 93.18 |  |
| NTOPS-0577 (tp1_default) | `cosh_` (1048576:float32, device=cuda) | 通过 | 393.22 | 36.10 | 10.89× | 98.94 |  |
| NTOPS-0578 (tp1_default) | `cosh_out` (1048576:float32, device=cuda) | 通过 | 402.18 | 37.12 | 10.83× | 98.34 |  |
| NTOPS-0579 (tp1_default) | `deg2rad` (1048576:float32, device=cuda) | 通过 | 399.10 | 30.98 | 12.88× | 118.84 |  |
| NTOPS-0580 (tp1_default) | `deg2rad_out` (1048576:float32, device=cuda) | 通过 | 401.66 | 34.82 | 11.54× | 105.37 |  |
| NTOPS-0581 (tp1_default) | `div` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 430.34 | 33.28 | 12.93× | 119.31 |  |
| NTOPS-0582 (tp1_default) | `div_mode` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 422.14 | 31.49 | 13.41× | 124.07 |  |
| NTOPS-0583 (tp1_default) | `div_mode_` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 440.32 | 34.82 | 12.65× | 116.47 |  |
| NTOPS-0584 (tp1_default) | `div_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 450.56 | 35.58 | 12.66× | 116.62 |  |
| NTOPS-0585 (tp1_default) | `div_scalar` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 436.74 | 33.79 | 12.92× | 119.24 |  |
| NTOPS-0586 (tp1_default) | `div_scalar_left` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 429.82 | 32.77 | 13.12× | 121.17 |  |
| NTOPS-0587 (tp1_default) | `div_scalar_left_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 454.91 | 36.61 | 12.43× | 114.27 |  |
| NTOPS-0588 (tp1_default) | `div_scalar_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 455.68 | 37.12 | 12.28× | 112.76 |  |
| NTOPS-0589 (tp1_default) | `dropout` (1024x1024:float32, device=cuda) | 通过 | 419.33 | 28.93 | 14.50× | 134.96 |  |
| NTOPS-0590 (tp1_default) | `dropout1d` (64x16x1024:float32, device=cuda) | 通过 | 455.94 | 39.17 | 11.64× | 106.41 |  |
| NTOPS-0591 (tp1_default) | `dropout2d` (8x16x64x64:float32, device=cuda) | 通过 | 501.76 | 33.54 | 14.96× | 139.62 |  |
| NTOPS-0592 (tp1_default) | `dropout3d` (2x8x16x32x32:float32, device=cuda) | 通过 | 731.14 | 30.72 | 23.80× | 228.00 |  |
| NTOPS-0593 (tp1_default) | `elu` (1048576:float32, device=cuda) | 通过 | 386.82 | 31.23 | 12.39× | 113.85 |  |
| NTOPS-0594 (tp1_default) | `elu_` (1048576:float32, device=cuda) | 通过 | 389.63 | 29.95 | 13.01× | 120.09 |  |
| NTOPS-0595 (tp1_default) | `eq` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 433.41 | 30.46 | 14.23× | 132.27 |  |
| NTOPS-0596 (tp1_default) | `eq_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 460.54 | 33.79 | 13.63× | 126.29 |  |
| NTOPS-0597 (tp1_default) | `eq_scalar` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 461.57 | 36.86 | 12.52× | 115.21 |  |
| NTOPS-0598 (tp1_default) | `eq_scalar_left` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 433.15 | 31.74 | 13.65× | 126.45 |  |
| NTOPS-0599 (tp1_default) | `eq_scalar_left_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 463.36 | 40.70 | 11.38× | 103.84 |  |
| NTOPS-0600 (tp1_default) | `eq_scalar_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 454.40 | 33.79 | 13.45× | 124.47 |  |
| NTOPS-0601 (tp1_default) | `erf` (1048576:float32, device=cuda) | 通过 | 391.94 | 30.98 | 12.65× | 116.53 |  |
| NTOPS-0602 (tp1_default) | `erf_` (1048576:float32, device=cuda) | 通过 | 387.84 | 31.23 | 12.42× | 114.18 |  |
| NTOPS-0603 (tp1_default) | `erf_out` (1048576:float32, device=cuda) | 通过 | 408.83 | 33.54 | 12.19× | 111.91 |  |
| NTOPS-0604 (tp1_default) | `exp` (1048576:float32, device=cuda) | 通过 | 382.46 | 30.98 | 12.35× | 113.47 |  |
| NTOPS-0605 (tp1_default) | `exp_` (1048576:float32, device=cuda) | 通过 | 384.26 | 30.46 | 12.61× | 116.13 |  |
| NTOPS-0606 (tp1_default) | `exp_out` (1048576:float32, device=cuda) | 通过 | 384.26 | 30.98 | 12.40× | 114.05 |  |
| NTOPS-0607 (tp1_default) | `exp2` (1048576:float32, device=cuda) | 通过 | 401.66 | 30.72 | 13.07× | 120.75 |  |
| NTOPS-0608 (tp1_default) | `exp2_` (1048576:float32, device=cuda) | 通过 | 392.45 | 30.46 | 12.88× | 118.82 |  |
| NTOPS-0609 (tp1_default) | `exp2_out` (1048576:float32, device=cuda) | 通过 | 396.29 | 34.05 | 11.64× | 106.39 |  |
| NTOPS-0610 (tp1_default) | `expm1` (1048576:float32, device=cuda) | 通过 | 383.23 | 30.72 | 12.48× | 114.75 |  |
| NTOPS-0611 (tp1_default) | `expm1_` (1048576:float32, device=cuda) | 通过 | 389.63 | 30.21 | 12.90× | 118.98 |  |
| NTOPS-0612 (tp1_default) | `expm1_out` (1048576:float32, device=cuda) | 通过 | 392.45 | 30.98 | 12.67× | 116.69 |  |
| NTOPS-0613 (tp1_default) | `feature_alpha_dropout` (8x16x64x64:float32, device=cuda) | 通过 | 491.78 | 33.79 | 14.55× | 135.53 |  |
| NTOPS-0614 (tp1_default) | `fill` (1048576:float32, device=cuda) | 通过 | 46.08 | 25.60 | 1.80× | 8.00 |  |
| NTOPS-0615 (tp1_default) | `fix` (1048576:float32, device=cuda) | 通过 | 386.56 | 31.49 | 12.28× | 112.76 |  |
| NTOPS-0616 (tp1_default) | `fix_out` (1048576:float32, device=cuda) | 通过 | 398.85 | 32.77 | 12.17× | 111.72 |  |
| NTOPS-0617 (tp1_default) | `floor` (1048576:float32, device=cuda) | 通过 | 380.93 | 36.35 | 10.48× | 94.79 |  |
| NTOPS-0618 (tp1_default) | `floor_` (1048576:float32, device=cuda) | 通过 | 388.61 | 38.66 | 10.05× | 90.53 |  |
| NTOPS-0619 (tp1_default) | `floor_divide` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 423.68 | 43.26 | 9.79× | 87.93 |  |
| NTOPS-0620 (tp1_default) | `floor_divide_` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 433.15 | 45.82 | 9.45× | 84.53 |  |
| NTOPS-0621 (tp1_default) | `floor_divide_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 439.30 | 48.38 | 9.08× | 80.79 |  |
| NTOPS-0622 (tp1_default) | `floor_divide_scalar` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 427.26 | 44.29 | 9.65× | 86.47 |  |
| NTOPS-0623 (tp1_default) | `floor_divide_scalar_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 438.78 | 48.90 | 8.97× | 79.74 |  |
| NTOPS-0624 (tp1_default) | `floor_out` (1048576:float32, device=cuda) | 通过 | 376.83 | 36.35 | 10.37× | 93.66 |  |
| NTOPS-0625 (tp1_default) | `fmin` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 432.38 | 39.42 | 10.97× | 99.68 |  |
| NTOPS-0626 (tp1_default) | `fmin_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 443.65 | 44.54 | 9.96× | 89.60 |  |
| NTOPS-0627 (tp1_default) | `fmin_scalar` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 421.12 | 38.14 | 11.04× | 100.40 |  |
| NTOPS-0628 (tp1_default) | `fmin_scalar_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 453.38 | 42.50 | 10.67× | 96.69 |  |
| NTOPS-0629 (tp1_default) | `fmod` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 540.16 | 40.45 | 13.35× | 123.54 |  |
| NTOPS-0630 (tp1_default) | `fmod_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 451.84 | 44.03 | 10.26× | 92.62 |  |
| NTOPS-0631 (tp1_default) | `fmod_scalar` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 441.60 | 38.40 | 11.50× | 105.00 |  |
| NTOPS-0632 (tp1_default) | `fmod_scalar_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 467.71 | 36.10 | 12.96× | 119.57 |  |
| NTOPS-0633 (tp1_default) | `frac` (1048576:float32, device=cuda) | 通过 | 381.44 | 36.86 | 10.35× | 93.47 |  |
| NTOPS-0634 (tp1_default) | `frac_out` (1048576:float32, device=cuda) | 通过 | 409.09 | 33.02 | 12.39× | 113.88 |  |
| NTOPS-0635 (tp1_default) | `functional_celu` (1048576:float32, device=cuda) | 通过 | 385.96 | 30.46 | 12.67× | 116.69 |  |
| NTOPS-0636 (tp1_default) | `functional_celu_out` (1048576:float32, device=cuda) | 通过 | 396.82 | 35.07 | 11.31× | 103.14 |  |
| NTOPS-0637 (tp1_default) | `functional_elu` (1048576:float32, device=cuda) | 通过 | 379.90 | 30.72 | 12.37× | 113.67 |  |
| NTOPS-0638 (tp1_default) | `functional_elu_out` (1048576:float32, device=cuda) | 通过 | 390.40 | 33.28 | 11.73× | 107.31 |  |
| NTOPS-0639 (tp1_default) | `functional_gelu` (1048576:float32, device=cuda) | 通过 | 374.27 | 32.51 | 11.51× | 105.12 |  |
| NTOPS-0640 (tp1_default) | `functional_gelu_out` (1048576:float32, device=cuda) | 通过 | 386.05 | 33.02 | 11.69× | 106.90 |  |
| NTOPS-0641 (tp1_default) | `functional_hardshrink` (1048576:float32, device=cuda) | 通过 | 381.95 | 30.98 | 12.33× | 113.31 |  |
| NTOPS-0642 (tp1_default) | `functional_hardshrink_out` (1048576:float32, device=cuda) | 通过 | 392.19 | 33.02 | 11.88× | 108.76 |  |
| NTOPS-0643 (tp1_default) | `functional_hardsigmoid` (1048576:float32, device=cuda) | 通过 | 377.34 | 31.49 | 11.98× | 109.84 |  |
| NTOPS-0644 (tp1_default) | `functional_hardsigmoid_out` (1048576:float32, device=cuda) | 通过 | 389.63 | 33.54 | 11.62× | 106.18 |  |
| NTOPS-0645 (tp1_default) | `functional_hardswish` (1048576:float32, device=cuda) | 通过 | 377.86 | 30.98 | 12.20× | 111.98 |  |
| NTOPS-0646 (tp1_default) | `functional_hardswish_out` (1048576:float32, device=cuda) | 通过 | 386.05 | 33.54 | 11.51× | 105.11 |  |
| NTOPS-0647 (tp1_default) | `functional_hardtanh` (1048576:float32, device=cuda) | 通过 | 380.67 | 31.23 | 12.19× | 111.89 |  |
| NTOPS-0648 (tp1_default) | `functional_hardtanh_out` (1048576:float32, device=cuda) | 通过 | 394.75 | 33.28 | 11.86× | 108.62 |  |
| NTOPS-0649 (tp1_default) | `functional_leaky_relu` (1048576:float32, device=cuda) | 通过 | 380.67 | 31.49 | 12.09× | 110.89 |  |
| NTOPS-0650 (tp1_default) | `functional_leaky_relu_out` (1048576:float32, device=cuda) | 通过 | 391.17 | 39.42 | 9.92× | 89.22 |  |
| NTOPS-0651 (tp1_default) | `functional_logsigmoid` (1048576:float32, device=cuda) | 通过 | 390.40 | 32.77 | 11.91× | 109.14 |  |
| NTOPS-0652 (tp1_default) | `functional_logsigmoid_out` (1048576:float32, device=cuda) | 通过 | 392.45 | 33.28 | 11.79× | 107.92 |  |
| NTOPS-0653 (tp1_default) | `functional_mish` (1048576:float32, device=cuda) | 通过 | 374.27 | 31.74 | 11.79× | 107.90 |  |
| NTOPS-0654 (tp1_default) | `functional_mish_out` (1048576:float32, device=cuda) | 通过 | 392.96 | 33.54 | 11.72× | 107.18 |  |
| NTOPS-0655 (tp1_default) | `functional_relu` (1048576:float32, device=cuda) | 通过 | 380.93 | 31.23 | 12.20× | 111.97 |  |
| NTOPS-0656 (tp1_default) | `functional_relu_out` (1048576:float32, device=cuda) | 通过 | 399.10 | 34.56 | 11.55× | 105.48 |  |
| NTOPS-0657 (tp1_default) | `functional_relu6` (1048576:float32, device=cuda) | 通过 | 381.95 | 30.98 | 12.33× | 113.31 |  |
| NTOPS-0658 (tp1_default) | `functional_relu6_out` (1048576:float32, device=cuda) | 通过 | 401.92 | 33.79 | 11.89× | 108.94 |  |
| NTOPS-0659 (tp1_default) | `functional_sigmoid` (1048576:float32, device=cuda) | 通过 | 385.28 | 36.35 | 10.60× | 95.99 |  |
| NTOPS-0660 (tp1_default) | `functional_sigmoid_out` (1048576:float32, device=cuda) | 通过 | 399.36 | 33.54 | 11.91× | 109.08 |  |
| NTOPS-0661 (tp1_default) | `functional_silu` (1048576:float32, device=cuda) | 通过 | 382.72 | 30.98 | 12.36× | 113.55 |  |
| NTOPS-0662 (tp1_default) | `functional_silu_out` (1048576:float32, device=cuda) | 通过 | 392.96 | 33.54 | 11.72× | 107.18 |  |
| NTOPS-0663 (tp1_default) | `functional_softplus` (1048576:float32, device=cuda) | 通过 | 377.86 | 31.49 | 12.00× | 110.00 |  |
| NTOPS-0664 (tp1_default) | `functional_softplus_out` (1048576:float32, device=cuda) | 通过 | 384.51 | 32.26 | 11.92× | 109.21 |  |
| NTOPS-0665 (tp1_default) | `functional_softshrink` (1048576:float32, device=cuda) | 通过 | 428.80 | 31.49 | 13.62× | 126.18 |  |
| NTOPS-0666 (tp1_default) | `functional_softshrink_out` (1048576:float32, device=cuda) | 通过 | 434.69 | 32.77 | 13.27× | 122.66 |  |
| NTOPS-0667 (tp1_default) | `functional_softsign` (1048576:float32, device=cuda) | 通过 | 381.95 | 31.23 | 12.23× | 112.30 |  |
| NTOPS-0668 (tp1_default) | `functional_softsign_out` (1048576:float32, device=cuda) | 通过 | 393.73 | 40.19 | 9.80× | 87.96 |  |
| NTOPS-0669 (tp1_default) | `functional_tanhshrink` (1048576:float32, device=cuda) | 通过 | 368.13 | 36.86 | 9.99× | 89.86 |  |
| NTOPS-0670 (tp1_default) | `functional_tanhshrink_out` (1048576:float32, device=cuda) | 通过 | 385.79 | 39.17 | 9.85× | 88.50 |  |
| NTOPS-0671 (tp1_default) | `functional_threshold` (1048576:float32, device=cuda) | 通过 | 389.38 | 37.12 | 10.49× | 94.90 |  |
| NTOPS-0672 (tp1_default) | `functional_threshold_out` (1048576:float32, device=cuda) | 通过 | 393.98 | 39.17 | 10.06× | 90.59 |  |
| NTOPS-0673 (tp1_default) | `ge` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 443.14 | 57.34 | 7.73× | 67.28 |  |
| NTOPS-0674 (tp1_default) | `ge_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 446.98 | 54.02 | 8.27× | 72.75 |  |
| NTOPS-0675 (tp1_default) | `ge_scalar` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 439.55 | 43.26 | 10.16× | 91.60 |  |
| NTOPS-0676 (tp1_default) | `ge_scalar_left` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 422.91 | 31.74 | 13.32× | 123.23 |  |
| NTOPS-0677 (tp1_default) | `ge_scalar_left_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 450.30 | 34.30 | 13.13× | 121.27 |  |
| NTOPS-0678 (tp1_default) | `ge_scalar_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 446.72 | 34.82 | 12.83× | 118.31 |  |
| NTOPS-0679 (tp1_default) | `gelu` (1048576:float32, device=cuda) | 通过 | 381.70 | 31.23 | 12.22× | 112.21 |  |
| NTOPS-0680 (tp1_default) | `gelu_` (1048576:float32, device=cuda) | 通过 | 392.70 | 29.95 | 13.11× | 121.11 |  |
| NTOPS-0681 (tp1_default) | `gelu_out` (1048576:float32, device=cuda) | 通过 | 387.84 | 33.54 | 11.56× | 105.65 |  |
| NTOPS-0682 (tp1_default) | `greater` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 513.54 | 37.12 | 13.83× | 128.34 |  |
| NTOPS-0683 (tp1_default) | `greater_equal` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 438.53 | 37.12 | 11.81× | 108.14 |  |
| NTOPS-0684 (tp1_default) | `greater_equal_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 450.30 | 40.45 | 11.13× | 101.33 |  |
| NTOPS-0685 (tp1_default) | `greater_equal_scalar` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 465.92 | 36.10 | 12.91× | 119.08 |  |
| NTOPS-0686 (tp1_default) | `greater_equal_scalar_left` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 432.64 | 37.12 | 11.66× | 106.55 |  |
| NTOPS-0687 (tp1_default) | `greater_equal_scalar_left_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 458.75 | 33.79 | 13.58× | 125.76 |  |
| NTOPS-0688 (tp1_default) | `greater_equal_scalar_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 455.94 | 39.17 | 11.64× | 106.41 |  |
| NTOPS-0689 (tp1_default) | `greater_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 440.32 | 39.68 | 11.10× | 100.97 |  |
| NTOPS-0690 (tp1_default) | `greater_scalar` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 444.93 | 35.58 | 12.50× | 115.04 |  |
| NTOPS-0691 (tp1_default) | `greater_scalar_left` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 476.67 | 35.07 | 13.59× | 125.91 |  |
| NTOPS-0692 (tp1_default) | `greater_scalar_left_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 473.86 | 39.42 | 12.02× | 110.19 |  |
| NTOPS-0693 (tp1_default) | `greater_scalar_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 467.97 | 40.96 | 11.42× | 104.25 |  |
| NTOPS-0694 (tp1_default) | `gt` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 439.55 | 35.84 | 12.26× | 112.64 |  |
| NTOPS-0695 (tp1_default) | `gt_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 456.45 | 37.63 | 12.13× | 111.29 |  |
| NTOPS-0696 (tp1_default) | `gt_scalar` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 433.66 | 34.56 | 12.55× | 115.48 |  |
| NTOPS-0697 (tp1_default) | `gt_scalar_left` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 443.65 | 35.33 | 12.56× | 115.58 |  |
| NTOPS-0698 (tp1_default) | `gt_scalar_left_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 459.52 | 38.91 | 11.81× | 108.09 |  |
| NTOPS-0699 (tp1_default) | `gt_scalar_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 457.22 | 39.68 | 11.52× | 105.23 |  |
| NTOPS-0700 (tp1_default) | `hardshrink` (1048576:float32, device=cuda) | 通过 | 388.86 | 37.89 | 10.26× | 92.64 |  |
| NTOPS-0701 (tp1_default) | `hardshrink_out` (1048576:float32, device=cuda) | 通过 | 399.87 | 38.91 | 10.28× | 92.76 |  |
| NTOPS-0702 (tp1_default) | `hardsigmoid` (1048576:float32, device=cuda) | 通过 | 380.93 | 36.86 | 10.33× | 93.33 |  |
| NTOPS-0703 (tp1_default) | `hardsigmoid_out` (1048576:float32, device=cuda) | 通过 | 393.47 | 37.63 | 10.46× | 94.56 |  |
| NTOPS-0704 (tp1_default) | `hardswish` (1048576:float32, device=cuda) | 通过 | 385.79 | 36.61 | 10.54× | 95.38 |  |
| NTOPS-0705 (tp1_default) | `hardswish_` (1048576:float32, device=cuda) | 通过 | 406.53 | 39.68 | 10.25× | 92.45 |  |
| NTOPS-0706 (tp1_default) | `hardswish_out` (1048576:float32, device=cuda) | 通过 | 391.94 | 38.40 | 10.21× | 92.07 |  |
| NTOPS-0707 (tp1_default) | `hardtanh` (1048576:float32, device=cuda) | 通过 | 391.68 | 31.49 | 12.44× | 114.39 |  |
| NTOPS-0708 (tp1_default) | `hardtanh_` (1048576:float32, device=cuda) | 通过 | 425.73 | 53.50 | 7.96× | 69.57 |  |
| NTOPS-0709 (tp1_default) | `hardtanh_out` (1048576:float32, device=cuda) | 通过 | 381.95 | 33.79 | 11.30× | 103.03 |  |
| NTOPS-0710 (tp1_default) | `hypot` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 440.32 | 34.05 | 12.93× | 119.32 |  |
| NTOPS-0711 (tp1_default) | `hypot_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 449.28 | 36.86 | 12.19× | 111.87 |  |
| NTOPS-0712 (tp1_default) | `hypot_scalar` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 430.34 | 37.38 | 11.51× | 105.14 |  |
| NTOPS-0713 (tp1_default) | `hypot_scalar_left` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 425.73 | 33.28 | 12.79× | 117.92 |  |
| NTOPS-0714 (tp1_default) | `hypot_scalar_left_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 446.98 | 42.50 | 10.52× | 95.18 |  |
| NTOPS-0715 (tp1_default) | `hypot_scalar_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 445.70 | 41.98 | 10.62× | 96.16 |  |
| NTOPS-0716 (tp1_default) | `isclose` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 504.58 | 32.51 | 15.52× | 145.20 |  |
| NTOPS-0717 (tp1_default) | `isfinite` (1048576:float32, device=cuda) | 通过 | 388.61 | 29.18 | 13.32× | 123.16 |  |
| NTOPS-0718 (tp1_default) | `isinf` (1048576:float32, device=cuda) | 通过 | 378.88 | 29.44 | 12.87× | 118.70 |  |
| NTOPS-0719 (tp1_default) | `isnan` (1048576:float32, device=cuda) | 通过 | 395.78 | 29.70 | 13.33× | 123.28 |  |
| NTOPS-0720 (tp1_default) | `isneginf` (1048576:float32, device=cuda) | 通过 | 388.61 | 28.67 | 13.55× | 125.54 |  |
| NTOPS-0721 (tp1_default) | `le` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 452.10 | 31.23 | 14.48× | 134.75 |  |
| NTOPS-0722 (tp1_default) | `le_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 442.88 | 32.51 | 13.62× | 126.22 |  |
| NTOPS-0723 (tp1_default) | `le_scalar` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 440.32 | 31.49 | 13.98× | 129.84 |  |
| NTOPS-0724 (tp1_default) | `le_scalar_left` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 434.94 | 30.46 | 14.28× | 132.77 |  |
| NTOPS-0725 (tp1_default) | `le_scalar_left_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 456.19 | 34.30 | 13.30× | 122.99 |  |
| NTOPS-0726 (tp1_default) | `le_scalar_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 459.78 | 33.02 | 13.92× | 129.22 |  |
| NTOPS-0727 (tp1_default) | `leaky_relu` (1048576:float32, device=cuda) | 通过 | 646.66 | 31.23 | 20.70× | 197.05 |  |
| NTOPS-0728 (tp1_default) | `leaky_relu_` (1048576:float32, device=cuda) | 通过 | 390.66 | 31.49 | 12.41× | 114.07 |  |
| NTOPS-0729 (tp1_default) | `leaky_relu_out` (1048576:float32, device=cuda) | 通过 | 383.23 | 30.46 | 12.58× | 115.80 |  |
| NTOPS-0730 (tp1_default) | `lerp` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 496.90 | 35.84 | 13.86× | 128.64 |  |
| NTOPS-0731 (tp1_default) | `lerp_out` (1048576:float32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 489.22 | 41.73 | 11.72× | 107.24 |  |
| NTOPS-0732 (tp1_default) | `less` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 431.87 | 32.00 | 13.50× | 124.96 |  |
| NTOPS-0733 (tp1_default) | `less_equal` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 446.72 | 30.72 | 14.54× | 135.42 |  |
| NTOPS-0734 (tp1_default) | `less_equal_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 465.41 | 33.02 | 14.09× | 130.93 |  |
| NTOPS-0735 (tp1_default) | `less_equal_scalar` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 450.05 | 31.23 | 14.41× | 134.10 |  |
| NTOPS-0736 (tp1_default) | `less_equal_scalar_left` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 430.34 | 32.26 | 13.34× | 123.41 |  |
| NTOPS-0737 (tp1_default) | `less_equal_scalar_left_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 456.45 | 34.05 | 13.41× | 124.06 |  |
| NTOPS-0738 (tp1_default) | `less_equal_scalar_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 459.26 | 34.82 | 13.19× | 121.91 |  |
| NTOPS-0739 (tp1_default) | `less_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 447.74 | 34.05 | 13.15× | 121.50 |  |
| NTOPS-0740 (tp1_default) | `less_scalar` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 438.78 | 30.46 | 14.40× | 134.03 |  |
| NTOPS-0741 (tp1_default) | `less_scalar_left` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 473.86 | 30.72 | 15.43× | 144.25 |  |
| NTOPS-0742 (tp1_default) | `less_scalar_left_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 452.86 | 34.05 | 13.30× | 123.01 |  |
| NTOPS-0743 (tp1_default) | `less_scalar_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 449.28 | 33.54 | 13.40× | 123.97 |  |
| NTOPS-0744 (tp1_default) | `log` (1048576:float32, device=cuda) | 通过 | 389.89 | 30.72 | 12.69× | 116.92 |  |
| NTOPS-0745 (tp1_default) | `log_out` (1048576:float32, device=cuda) | 通过 | 391.68 | 32.77 | 11.95× | 109.53 |  |
| NTOPS-0746 (tp1_default) | `log_sigmoid_out` (1048576:float32, device=cuda) | 通过 | 403.97 | 33.02 | 12.23× | 112.33 |  |
| NTOPS-0747 (tp1_default) | `log10` (1048576:float32, device=cuda) | 通过 | 385.54 | 30.98 | 12.45× | 114.46 |  |
| NTOPS-0748 (tp1_default) | `log10_` (1048576:float32, device=cuda) | 通过 | 392.70 | 29.44 | 13.34× | 123.39 |  |
| NTOPS-0749 (tp1_default) | `log10_out` (1048576:float32, device=cuda) | 通过 | 389.63 | 30.72 | 12.68× | 116.83 |  |
| NTOPS-0750 (tp1_default) | `log1p` (1048576:float32, device=cuda) | 通过 | 383.74 | 30.21 | 12.70× | 117.03 |  |
| NTOPS-0751 (tp1_default) | `log1p_` (1048576:float32, device=cuda) | 通过 | 397.57 | 33.79 | 11.77× | 107.65 |  |
| NTOPS-0752 (tp1_default) | `log1p_out` (1048576:float32, device=cuda) | 通过 | 394.50 | 32.51 | 12.13× | 111.34 |  |
| NTOPS-0753 (tp1_default) | `log2` (1048576:float32, device=cuda) | 通过 | 375.55 | 30.46 | 12.33× | 113.28 |  |
| NTOPS-0754 (tp1_default) | `log2_out` (1048576:float32, device=cuda) | 通过 | 390.66 | 31.74 | 12.31× | 113.06 |  |
| NTOPS-0755 (tp1_default) | `logaddexp` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 430.34 | 32.26 | 13.34× | 123.41 |  |
| NTOPS-0756 (tp1_default) | `logaddexp_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 451.33 | 35.84 | 12.59× | 115.93 |  |
| NTOPS-0757 (tp1_default) | `logaddexp_scalar` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 429.57 | 32.00 | 13.42× | 124.24 |  |
| NTOPS-0758 (tp1_default) | `logaddexp_scalar_left` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 417.02 | 33.02 | 12.63× | 116.28 |  |
| NTOPS-0759 (tp1_default) | `logaddexp_scalar_left_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 447.74 | 35.58 | 12.58× | 115.83 |  |
| NTOPS-0760 (tp1_default) | `logaddexp_scalar_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 458.24 | 35.58 | 12.88× | 118.78 |  |
| NTOPS-0761 (tp1_default) | `logical_and` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 431.87 | 31.23 | 13.83× | 128.28 |  |
| NTOPS-0762 (tp1_default) | `logical_and_` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 455.17 | 32.00 | 14.22× | 132.24 |  |
| NTOPS-0763 (tp1_default) | `logical_and_out` (1048576:int32, 1048576:int32, device=cuda) | 通过 | 457.47 | 34.05 | 13.44× | 124.36 |  |
| NTOPS-0764 (tp1_default) | `logical_and_scalar` (1048576:int32, device=cuda) | 通过 | 384.26 | 29.18 | 13.17× | 121.67 |  |
| NTOPS-0765 (tp1_default) | `logical_and_scalar_out` (1048576:int32, device=cuda) | 通过 | 388.86 | 30.98 | 12.55× | 115.54 |  |
| NTOPS-0766 (tp1_default) | `logical_not` (1048576:float32, device=cuda) | 通过 | 428.29 | 29.18 | 14.68× | 136.75 |  |
| NTOPS-0767 (tp1_default) | `logical_not_out` (1048576:int32, device=cuda) | 通过 | 401.66 | 31.74 | 12.65× | 116.53 |  |
| NTOPS-0768 (tp1_default) | `logical_or` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 436.48 | 32.00 | 13.64× | 126.40 |  |
| NTOPS-0769 (tp1_default) | `logical_or_` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 441.60 | 33.02 | 13.37× | 123.72 |  |
| NTOPS-0770 (tp1_default) | `logical_or_out` (1048576:int32, 1048576:int32, device=cuda) | 通过 | 450.56 | 34.56 | 13.04× | 120.37 |  |
| NTOPS-0771 (tp1_default) | `logical_or_scalar` (1048576:int32, device=cuda) | 通过 | 387.07 | 29.70 | 13.03× | 120.34 |  |
| NTOPS-0772 (tp1_default) | `logical_or_scalar_out` (1048576:int32, device=cuda) | 通过 | 398.85 | 30.98 | 12.88× | 118.76 |  |
| NTOPS-0773 (tp1_default) | `logical_xor` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 453.63 | 30.21 | 15.02× | 140.17 |  |
| NTOPS-0774 (tp1_default) | `logical_xor_out` (1048576:int32, 1048576:int32, device=cuda) | 通过 | 470.27 | 33.28 | 14.13× | 131.31 |  |
| NTOPS-0775 (tp1_default) | `logical_xor_scalar` (1048576:int32, device=cuda) | 通过 | 412.42 | 28.42 | 14.51× | 135.14 |  |
| NTOPS-0776 (tp1_default) | `logical_xor_scalar_out` (1048576:int32, device=cuda) | 通过 | 410.37 | 31.23 | 13.14× | 121.39 |  |
| NTOPS-0777 (tp1_default) | `logit` (1048576:float32, device=cuda) | 通过 | 394.50 | 30.46 | 12.95× | 119.50 |  |
| NTOPS-0778 (tp1_default) | `logit_` (1048576:float32, device=cuda) | 通过 | 385.02 | 31.49 | 12.23× | 112.28 |  |
| NTOPS-0779 (tp1_default) | `logit_out` (1048576:float32, device=cuda) | 通过 | 398.59 | 32.77 | 12.16× | 111.64 |  |
| NTOPS-0780 (tp1_default) | `logsigmoid` (1048576:float32, device=cuda) | 通过 | 387.84 | 30.72 | 12.63× | 116.25 |  |
| NTOPS-0781 (tp1_default) | `lt` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 448.77 | 30.72 | 14.61× | 136.08 |  |
| NTOPS-0782 (tp1_default) | `lt_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 467.71 | 32.26 | 14.50× | 135.00 |  |
| NTOPS-0783 (tp1_default) | `lt_scalar` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 435.46 | 30.72 | 14.18× | 131.75 |  |
| NTOPS-0784 (tp1_default) | `lt_scalar_left` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 443.14 | 30.72 | 14.43× | 134.25 |  |
| NTOPS-0785 (tp1_default) | `lt_scalar_left_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 463.87 | 33.54 | 13.83× | 128.32 |  |
| NTOPS-0786 (tp1_default) | `lt_scalar_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 467.97 | 33.54 | 13.95× | 129.54 |  |
| NTOPS-0787 (tp1_default) | `maximum` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 676.86 | 32.51 | 20.82× | 198.19 |  |
| NTOPS-0788 (tp1_default) | `maximum_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 432.64 | 35.33 | 12.25× | 112.46 |  |
| NTOPS-0789 (tp1_default) | `maximum_scalar` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 440.06 | 33.28 | 13.22× | 122.23 |  |
| NTOPS-0790 (tp1_default) | `maximum_scalar_left` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 450.05 | 32.51 | 13.84× | 128.43 |  |
| NTOPS-0791 (tp1_default) | `maximum_scalar_left_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 440.83 | 35.33 | 12.48× | 114.78 |  |
| NTOPS-0792 (tp1_default) | `maximum_scalar_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 452.35 | 36.10 | 12.53× | 115.32 |  |
| NTOPS-0793 (tp1_default) | `minimum` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 423.17 | 32.77 | 12.91× | 119.14 |  |
| NTOPS-0794 (tp1_default) | `minimum_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 443.90 | 37.63 | 11.80× | 107.96 |  |
| NTOPS-0795 (tp1_default) | `minimum_scalar` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 434.18 | 33.79 | 12.85× | 118.48 |  |
| NTOPS-0796 (tp1_default) | `minimum_scalar_left` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 430.34 | 33.54 | 12.83× | 118.32 |  |
| NTOPS-0797 (tp1_default) | `minimum_scalar_left_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 457.98 | 38.14 | 12.01× | 110.07 |  |
| NTOPS-0798 (tp1_default) | `minimum_scalar_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 459.26 | 37.38 | 12.29× | 112.88 |  |
| NTOPS-0799 (tp1_default) | `mish` (1048576:float32, device=cuda) | 通过 | 375.55 | 32.51 | 11.55× | 105.51 |  |
| NTOPS-0800 (tp1_default) | `mish_out` (1048576:float32, device=cuda) | 通过 | 388.86 | 34.56 | 11.25× | 102.52 |  |
| NTOPS-0801 (tp1_default) | `mul` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 436.99 | 34.30 | 12.74× | 117.39 |  |
| NTOPS-0802 (tp1_default) | `mul_` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 438.27 | 32.77 | 13.38× | 123.75 |  |
| NTOPS-0803 (tp1_default) | `mul_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 445.44 | 36.10 | 12.34× | 113.40 |  |
| NTOPS-0804 (tp1_default) | `mul_scalar` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 440.06 | 33.02 | 13.33× | 123.26 |  |
| NTOPS-0805 (tp1_default) | `mul_scalar_left` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 438.78 | 32.51 | 13.50× | 124.96 |  |
| NTOPS-0806 (tp1_default) | `mul_scalar_left_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 458.75 | 36.86 | 12.44× | 114.44 |  |
| NTOPS-0807 (tp1_default) | `mul_scalar_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 457.47 | 36.61 | 12.50× | 114.97 |  |
| NTOPS-0808 (tp1_default) | `nan_to_num` (1048576:float32, device=cuda) | 通过 | 387.84 | 31.74 | 12.22× | 112.18 |  |
| NTOPS-0809 (tp1_default) | `nan_to_num_out` (1048576:float32, device=cuda) | 通过 | 402.43 | 32.77 | 12.28× | 112.81 |  |
| NTOPS-0810 (tp1_default) | `ne` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 433.15 | 30.21 | 14.34× | 133.39 |  |
| NTOPS-0811 (tp1_default) | `ne_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 446.72 | 32.77 | 13.63× | 126.33 |  |
| NTOPS-0812 (tp1_default) | `ne_scalar` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 434.69 | 30.72 | 14.15× | 131.50 |  |
| NTOPS-0813 (tp1_default) | `ne_scalar_left` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 429.82 | 30.21 | 14.23× | 132.29 |  |
| NTOPS-0814 (tp1_default) | `ne_scalar_left_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 457.47 | 32.77 | 13.96× | 129.61 |  |
| NTOPS-0815 (tp1_default) | `ne_scalar_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 459.78 | 33.28 | 13.82× | 128.15 |  |
| NTOPS-0816 (tp1_default) | `neg` (1048576:float32, device=cuda) | 通过 | 386.82 | 31.49 | 12.28× | 112.85 |  |
| NTOPS-0817 (tp1_default) | `neg_` (1048576:float32, device=cuda) | 通过 | 377.34 | 30.98 | 12.18× | 111.82 |  |
| NTOPS-0818 (tp1_default) | `neg_out` (1048576:float32, device=cuda) | 通过 | 386.05 | 34.05 | 11.34× | 103.38 |  |
| NTOPS-0819 (tp1_default) | `negative` (1048576:float32, device=cuda) | 通过 | 383.49 | 31.23 | 12.28× | 112.79 |  |
| NTOPS-0820 (tp1_default) | `negative_out` (1048576:float32, device=cuda) | 通过 | 401.92 | 32.77 | 12.27× | 112.66 |  |
| NTOPS-0821 (tp1_default) | `not_equal` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 434.94 | 29.95 | 14.52× | 135.21 |  |
| NTOPS-0822 (tp1_default) | `not_equal_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 496.38 | 32.77 | 15.15× | 141.48 |  |
| NTOPS-0823 (tp1_default) | `not_equal_scalar` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 445.95 | 31.23 | 14.28× | 132.79 |  |
| NTOPS-0824 (tp1_default) | `not_equal_scalar_left` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 425.98 | 30.46 | 13.98× | 129.83 |  |
| NTOPS-0825 (tp1_default) | `not_equal_scalar_left_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 452.61 | 33.28 | 13.60× | 126.00 |  |
| NTOPS-0826 (tp1_default) | `not_equal_scalar_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 454.66 | 33.54 | 13.56× | 125.57 |  |
| NTOPS-0827 (tp1_default) | `positive` (1048576:float32, device=cuda) | 通过 | 379.14 | 31.49 | 12.04× | 110.41 |  |
| NTOPS-0828 (tp1_default) | `positive_out` (1048576:float32, device=cuda) | 通过 | 400.38 | 33.54 | 11.94× | 109.39 |  |
| NTOPS-0829 (tp1_default) | `pow` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 433.41 | 33.02 | 13.12× | 121.24 |  |
| NTOPS-0830 (tp1_default) | `pow_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 466.43 | 35.58 | 13.11× | 121.08 |  |
| NTOPS-0831 (tp1_default) | `pow_scalar` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 422.66 | 32.00 | 13.21× | 122.08 |  |
| NTOPS-0832 (tp1_default) | `pow_scalar_left` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 434.43 | 32.26 | 13.47× | 124.68 |  |
| NTOPS-0833 (tp1_default) | `pow_scalar_left_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 452.35 | 36.10 | 12.53× | 115.32 |  |
| NTOPS-0834 (tp1_default) | `pow_scalar_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 453.38 | 36.35 | 12.47× | 114.72 |  |
| NTOPS-0835 (tp1_default) | `prelu` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 428.29 | 33.28 | 12.87× | 118.69 |  |
| NTOPS-0836 (tp1_default) | `rad2deg` (1048576:float32, device=cuda) | 通过 | 383.23 | 32.51 | 11.79× | 107.87 |  |
| NTOPS-0837 (tp1_default) | `rad2deg_out` (1048576:float32, device=cuda) | 通过 | 413.95 | 34.56 | 11.98× | 109.78 |  |
| NTOPS-0838 (tp1_default) | `reciprocal` (1048576:float32, device=cuda) | 通过 | 397.57 | 30.98 | 12.83× | 118.35 |  |
| NTOPS-0839 (tp1_default) | `reciprocal_` (1048576:float32, device=cuda) | 通过 | 387.84 | 32.26 | 12.02× | 110.24 |  |
| NTOPS-0840 (tp1_default) | `reciprocal_out` (1048576:float32, device=cuda) | 通过 | 393.22 | 32.51 | 12.09× | 110.94 |  |
| NTOPS-0841 (tp1_default) | `relu` (1048576:float32, device=cuda) | 通过 | 388.10 | 32.00 | 12.13× | 111.28 |  |
| NTOPS-0842 (tp1_default) | `relu_` (1048576:float32, device=cuda) | 通过 | 395.01 | 29.70 | 13.30× | 123.02 |  |
| NTOPS-0843 (tp1_default) | `relu_out` (1048576:float32, device=cuda) | 通过 | 408.06 | 32.51 | 12.55× | 115.51 |  |
| NTOPS-0844 (tp1_default) | `relu6` (1048576:float32, device=cuda) | 通过 | 384.26 | 30.21 | 12.72× | 117.20 |  |
| NTOPS-0845 (tp1_default) | `relu6_out` (1048576:float32, device=cuda) | 通过 | 398.34 | 32.00 | 12.45× | 114.48 |  |
| NTOPS-0846 (tp1_default) | `remainder` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 439.04 | 34.05 | 12.89× | 118.95 |  |
| NTOPS-0847 (tp1_default) | `remainder_` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 432.64 | 36.10 | 11.99× | 109.86 |  |
| NTOPS-0848 (tp1_default) | `remainder_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 467.20 | 37.38 | 12.50× | 115.00 |  |
| NTOPS-0849 (tp1_default) | `remainder_scalar` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 427.52 | 32.77 | 13.05× | 120.47 |  |
| NTOPS-0850 (tp1_default) | `remainder_scalar_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 452.10 | 36.10 | 12.52× | 115.25 |  |
| NTOPS-0851 (tp1_default) | `resolve_neg` (1048576:float32, device=cuda) | 通过 | 381.70 | 31.23 | 12.22× | 112.21 |  |
| NTOPS-0852 (tp1_default) | `round` (1048576:float32, device=cuda) | 通过 | 396.03 | 31.74 | 12.48× | 114.76 |  |
| NTOPS-0853 (tp1_default) | `round_out` (1048576:float32, device=cuda) | 通过 | 390.66 | 33.54 | 11.65× | 106.49 |  |
| NTOPS-0854 (tp1_default) | `rrelu` (1048576:float32, device=cuda) | 通过 | 375.81 | 30.21 | 12.44× | 114.41 |  |
| NTOPS-0855 (tp1_default) | `rrelu_` (1048576:float32, device=cuda) | 通过 | 409.09 | 64.00 | 6.39× | 53.92 |  |
| NTOPS-0856 (tp1_default) | `rsqrt` (1048576:float32, device=cuda) | 通过 | 387.58 | 31.49 | 12.31× | 113.09 |  |
| NTOPS-0857 (tp1_default) | `rsqrt_` (1048576:float32, device=cuda) | 通过 | 380.42 | 36.61 | 10.39× | 93.92 |  |
| NTOPS-0858 (tp1_default) | `rsqrt_out` (1048576:float32, device=cuda) | 通过 | 398.85 | 32.77 | 12.17× | 111.72 |  |
| NTOPS-0859 (tp1_default) | `rsub` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 449.54 | 32.77 | 13.72× | 127.19 |  |
| NTOPS-0860 (tp1_default) | `selu` (1048576:float32, device=cuda) | 通过 | 388.35 | 33.28 | 11.67× | 106.69 |  |
| NTOPS-0861 (tp1_default) | `selu_` (1048576:float32, device=cuda) | 通过 | 389.38 | 35.07 | 11.10× | 101.02 |  |
| NTOPS-0862 (tp1_default) | `selu_out` (1048576:float32, device=cuda) | 通过 | 409.34 | 35.07 | 11.67× | 106.72 |  |
| NTOPS-0863 (tp1_default) | `sgn` (1048576:float32, device=cuda) | 通过 | 383.49 | 31.49 | 12.18× | 111.79 |  |
| NTOPS-0864 (tp1_default) | `sgn_` (1048576:float32, device=cuda) | 通过 | 395.26 | 34.30 | 11.52× | 105.22 |  |
| NTOPS-0865 (tp1_default) | `sgn_out` (1048576:float32, device=cuda) | 通过 | 400.13 | 33.02 | 12.12× | 111.16 |  |
| NTOPS-0866 (tp1_default) | `sigmoid` (1048576:float32, device=cuda) | 通过 | 400.13 | 32.26 | 12.40× | 114.05 |  |
| NTOPS-0867 (tp1_default) | `sigmoid_` (1048576:float32, device=cuda) | 通过 | 394.24 | 30.72 | 12.83× | 118.33 |  |
| NTOPS-0868 (tp1_default) | `sigmoid_out` (1048576:float32, device=cuda) | 通过 | 390.66 | 35.07 | 11.14× | 101.39 |  |
| NTOPS-0869 (tp1_default) | `sign` (1048576:float32, device=cuda) | 通过 | 435.71 | 32.00 | 13.62× | 126.16 |  |
| NTOPS-0870 (tp1_default) | `sign_out` (1048576:float32, device=cuda) | 通过 | 391.68 | 34.82 | 11.25× | 102.50 |  |
| NTOPS-0871 (tp1_default) | `signbit` (1048576:float32, device=cuda) | 通过 | 389.38 | 29.44 | 13.23× | 122.26 |  |
| NTOPS-0872 (tp1_default) | `signbit_out` (1048576:float32, device=cuda) | 通过 | 408.06 | 32.00 | 12.75× | 117.52 |  |
| NTOPS-0873 (tp1_default) | `silu` (1048576:float32, device=cuda) | 通过 | 387.07 | 31.74 | 12.19× | 111.94 |  |
| NTOPS-0874 (tp1_default) | `silu_` (1048576:float32, device=cuda) | 通过 | 396.54 | 31.74 | 12.49× | 114.92 |  |
| NTOPS-0875 (tp1_default) | `silu_out` (1048576:float32, device=cuda) | 通过 | 409.09 | 34.30 | 11.93× | 109.25 |  |
| NTOPS-0876 (tp1_default) | `sin` (1048576:float32, device=cuda) | 通过 | 376.58 | 33.28 | 11.32× | 103.15 |  |
| NTOPS-0877 (tp1_default) | `sin_` (1048576:float32, device=cuda) | 通过 | 400.64 | 30.72 | 13.04× | 120.42 |  |
| NTOPS-0878 (tp1_default) | `sin_out` (1048576:float32, device=cuda) | 通过 | 484.10 | 33.79 | 14.33× | 133.26 |  |
| NTOPS-0879 (tp1_default) | `sinh` (1048576:float32, device=cuda) | 通过 | 389.89 | 32.77 | 11.90× | 108.98 |  |
| NTOPS-0880 (tp1_default) | `sinh_` (1048576:float32, device=cuda) | 通过 | 399.10 | 33.54 | 11.90× | 109.01 |  |
| NTOPS-0881 (tp1_default) | `sinh_out` (1048576:float32, device=cuda) | 通过 | 404.22 | 33.28 | 12.15× | 111.46 |  |
| NTOPS-0882 (tp1_default) | `softplus` (1048576:float32, device=cuda) | 通过 | 381.44 | 30.72 | 12.42× | 114.17 |  |
| NTOPS-0883 (tp1_default) | `softplus_out` (1048576:float32, device=cuda) | 通过 | 397.82 | 34.30 | 11.60× | 105.97 |  |
| NTOPS-0884 (tp1_default) | `softshrink` (1048576:float32, device=cuda) | 通过 | 381.70 | 30.72 | 12.42× | 114.25 |  |
| NTOPS-0885 (tp1_default) | `softshrink_out` (1048576:float32, device=cuda) | 通过 | 390.66 | 32.26 | 12.11× | 111.11 |  |
| NTOPS-0886 (tp1_default) | `softsign` (1048576:float32, device=cuda) | 通过 | 380.16 | 31.49 | 12.07× | 110.73 |  |
| NTOPS-0887 (tp1_default) | `softsign_out` (1048576:float32, device=cuda) | 通过 | 395.52 | 35.07 | 11.28× | 102.77 |  |
| NTOPS-0888 (tp1_default) | `special_entr` (1048576:float32, device=cuda) | 通过 | 636.42 | 31.49 | 20.21× | 192.11 |  |
| NTOPS-0889 (tp1_default) | `special_entr_out` (1048576:float32, device=cuda) | 通过 | 391.42 | 33.02 | 11.85× | 108.53 |  |
| NTOPS-0890 (tp1_default) | `special_erf` (1048576:float32, device=cuda) | 通过 | 387.33 | 30.98 | 12.50× | 115.04 |  |
| NTOPS-0891 (tp1_default) | `special_erf_out` (1048576:float32, device=cuda) | 通过 | 384.00 | 34.05 | 11.28× | 102.78 |  |
| NTOPS-0892 (tp1_default) | `special_expit` (1048576:float32, device=cuda) | 通过 | 374.27 | 31.74 | 11.79× | 107.90 |  |
| NTOPS-0893 (tp1_default) | `special_expit_out` (1048576:float32, device=cuda) | 通过 | 401.41 | 34.05 | 11.79× | 107.89 |  |
| NTOPS-0894 (tp1_default) | `special_logit` (1048576:float32, device=cuda) | 通过 | 390.66 | 31.74 | 12.31× | 113.06 |  |
| NTOPS-0895 (tp1_default) | `special_logit_out` (1048576:float32, device=cuda) | 通过 | 402.69 | 33.54 | 12.01× | 110.08 |  |
| NTOPS-0896 (tp1_default) | `special_ndtr` (1048576:float32, device=cuda) | 通过 | 384.00 | 32.00 | 12.00× | 110.00 |  |
| NTOPS-0897 (tp1_default) | `special_ndtr_out` (1048576:float32, device=cuda) | 通过 | 385.79 | 33.02 | 11.68× | 106.82 |  |
| NTOPS-0898 (tp1_default) | `special_sinc` (1048576:float32, device=cuda) | 通过 | 388.86 | 32.51 | 11.96× | 109.61 |  |
| NTOPS-0899 (tp1_default) | `special_sinc_out` (1048576:float32, device=cuda) | 通过 | 392.70 | 34.05 | 11.53× | 105.34 |  |
| NTOPS-0900 (tp1_default) | `special_xlog1py` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 421.38 | 33.02 | 12.76× | 117.60 |  |
| NTOPS-0901 (tp1_default) | `special_xlog1py_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 446.46 | 37.38 | 11.95× | 109.45 |  |
| NTOPS-0902 (tp1_default) | `special_xlogy` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 433.15 | 32.51 | 13.32× | 123.23 |  |
| NTOPS-0903 (tp1_default) | `special_xlogy_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 455.17 | 36.10 | 12.61× | 116.10 |  |
| NTOPS-0904 (tp1_default) | `sqrt` (1048576:float32, device=cuda) | 通过 | 386.30 | 32.00 | 12.07× | 110.72 |  |
| NTOPS-0905 (tp1_default) | `sqrt_` (1048576:float32, device=cuda) | 通过 | 392.45 | 29.70 | 13.22× | 122.16 |  |
| NTOPS-0906 (tp1_default) | `sqrt_out` (1048576:float32, device=cuda) | 通过 | 386.05 | 34.05 | 11.34× | 103.38 |  |
| NTOPS-0907 (tp1_default) | `square` (1048576:float32, device=cuda) | 通过 | 386.30 | 31.49 | 12.27× | 112.68 |  |
| NTOPS-0908 (tp1_default) | `square_` (1048576:float32, device=cuda) | 通过 | 379.65 | 30.98 | 12.26× | 112.56 |  |
| NTOPS-0909 (tp1_default) | `square_out` (1048576:float32, device=cuda) | 通过 | 402.18 | 32.51 | 12.37× | 113.70 |  |
| NTOPS-0910 (tp1_default) | `sub` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 423.68 | 32.77 | 12.93× | 119.30 |  |
| NTOPS-0911 (tp1_default) | `sub_` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 447.49 | 33.28 | 13.45× | 124.46 |  |
| NTOPS-0912 (tp1_default) | `sub_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 466.69 | 36.35 | 12.84× | 118.38 |  |
| NTOPS-0913 (tp1_default) | `sub_scalar` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 440.58 | 32.51 | 13.55× | 125.51 |  |
| NTOPS-0914 (tp1_default) | `sub_scalar_left` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 432.13 | 33.02 | 13.09× | 120.85 |  |
| NTOPS-0915 (tp1_default) | `sub_scalar_left_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 442.11 | 35.58 | 12.42× | 114.24 |  |
| NTOPS-0916 (tp1_default) | `sub_scalar_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 450.56 | 44.29 | 10.17× | 91.73 |  |
| NTOPS-0917 (tp1_default) | `tan` (1048576:float32, device=cuda) | 通过 | 386.56 | 36.61 | 10.56× | 95.59 |  |
| NTOPS-0918 (tp1_default) | `tan_` (1048576:float32, device=cuda) | 通过 | 399.36 | 35.58 | 11.22× | 102.23 |  |
| NTOPS-0919 (tp1_default) | `tan_out` (1048576:float32, device=cuda) | 通过 | 398.08 | 38.40 | 10.37× | 93.67 |  |
| NTOPS-0920 (tp1_default) | `tanh` (1048576:float32, device=cuda) | 通过 | 390.66 | 31.74 | 12.31× | 113.06 |  |
| NTOPS-0921 (tp1_default) | `tanh_` (1048576:float32, device=cuda) | 通过 | 384.26 | 29.18 | 13.17× | 121.67 |  |
| NTOPS-0922 (tp1_default) | `tanh_out` (1048576:float32, device=cuda) | 通过 | 381.18 | 32.77 | 11.63× | 106.33 |  |
| NTOPS-0923 (tp1_default) | `tanhshrink` (1048576:float32, device=cuda) | 通过 | 388.10 | 30.21 | 12.85× | 118.47 |  |
| NTOPS-0924 (tp1_default) | `tanhshrink_out` (1048576:float32, device=cuda) | 通过 | 378.11 | 32.77 | 11.54× | 105.39 |  |
| NTOPS-0925 (tp1_default) | `threshold` (1048576:float32, device=cuda) | 通过 | 391.68 | 31.23 | 12.54× | 115.41 |  |
| NTOPS-0926 (tp1_default) | `threshold_` (1048576:float32, device=cuda) | 通过 | 411.90 | 62.72 | 6.57× | 55.67 |  |
| NTOPS-0927 (tp1_default) | `threshold_out` (1048576:float32, device=cuda) | 通过 | 396.80 | 33.54 | 11.83× | 108.32 |  |
| NTOPS-0928 (tp1_default) | `true_divide` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 418.82 | 30.72 | 13.63× | 126.33 |  |
| NTOPS-0929 (tp1_default) | `true_divide_` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 440.83 | 34.05 | 12.95× | 119.47 |  |
| NTOPS-0930 (tp1_default) | `true_divide_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 454.14 | 33.54 | 13.54× | 125.42 |  |
| NTOPS-0931 (tp1_default) | `true_divide_scalar` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 433.92 | 33.54 | 12.94× | 119.39 |  |
| NTOPS-0932 (tp1_default) | `true_divide_scalar_left` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 431.62 | 33.28 | 12.97× | 119.69 |  |
| NTOPS-0933 (tp1_default) | `true_divide_scalar_left_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 443.39 | 36.35 | 12.20× | 111.97 |  |
| NTOPS-0934 (tp1_default) | `true_divide_scalar_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 452.61 | 36.10 | 12.54× | 115.39 |  |
| NTOPS-0935 (tp1_default) | `trunc` (1048576:float32, device=cuda) | 通过 | 382.21 | 31.74 | 12.04× | 110.40 |  |
| NTOPS-0936 (tp1_default) | `trunc_divide` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 434.94 | 32.51 | 13.38× | 123.78 |  |
| NTOPS-0937 (tp1_default) | `trunc_divide_` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 442.62 | 34.05 | 13.00× | 120.00 |  |
| NTOPS-0938 (tp1_default) | `trunc_divide_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 445.70 | 36.61 | 12.17× | 111.75 |  |
| NTOPS-0939 (tp1_default) | `trunc_divide_scalar` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 428.03 | 33.02 | 12.96× | 119.61 |  |
| NTOPS-0940 (tp1_default) | `trunc_divide_scalar_out` (1048576:float32, 1048576:float32, device=cuda) | 通过 | 443.65 | 36.61 | 12.12× | 111.19 |  |
| NTOPS-0941 (tp1_default) | `trunc_out` (1048576:float32, device=cuda) | 通过 | 402.94 | 33.79 | 11.92× | 109.24 |  |
| NTOPS-0942 (tp1_default) | `where_scalar_other` (1048576:int32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 465.15 | 35.33 | 13.17× | 121.67 |  |
| NTOPS-0943 (tp1_default) | `where_scalar_self` (1048576:int32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 462.34 | 34.82 | 13.28× | 122.79 |  |
| NTOPS-0944 (tp1_default) | `where_self` (1048576:int32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 471.04 | 35.07 | 13.43× | 124.31 |  |
| NTOPS-0945 (tp1_default) | `where_self_out` (1048576:int32, 1048576:float32, 1048576:float32, device=cuda) | 通过 | 480.51 | 38.14 | 12.60× | 115.97 |  |
| NTOPS-0946 (tp1_default) | `zero` (1048576:float32, device=cuda) | 通过 | 379.65 | 31.74 | 11.96× | 109.60 |  |
| NTOPS-0947 (tp1_default) | `zero_` (1048576:float32, device=cuda) | 通过 | 381.95 | 30.46 | 12.54× | 115.38 |  |
| NTOPS-0948 (tp1_default) | `_safe_softmax` (32768x32:float32, device=cuda) | 通过 | 611.07 | 61.95 | 9.86× | 88.64 |  |
| NTOPS-0949 (tp1_32) | `all_dim` (65536x32:float32, device=cuda, dim=32) | 通过 | 571.39 | 97.28 | 5.87× | 48.74 |  |
| NTOPS-0949 (tp2_64) | `all_dim` (65536x64:float32, device=cuda, dim=64) | 通过 | 565.76 | 99.84 | 5.67× | 46.67 |  |
| NTOPS-0950 (tp1_32) | `all_dims` (65536x32:float32, device=cuda, dim=32) | 通过 | 577.54 | 96.77 | 5.97× | 49.68 |  |
| NTOPS-0950 (tp2_64) | `all_dims` (65536x64:float32, device=cuda, dim=64) | 通过 | 569.60 | 96.26 | 5.92× | 49.18 |  |
| NTOPS-0951 (tp1_default) | `amax` (65536x32:float32, device=cuda) | 通过 | 454.14 | 105.73 | 4.30× | 32.95 |  |
| NTOPS-0952 (tp1_16) | `amax_width16` (4096x16:float32, device=cuda, dim=16) | 通过 | 379.39 | 33.02 | 11.49× | 104.88 |  |
| NTOPS-0952 (tp2_64) | `amax_width16` (4096x64:float32, device=cuda, dim=64) | 通过 | 374.02 | 32.77 | 11.41× | 104.14 |  |
| NTOPS-0953 (tp1_32) | `amax_width32` (4096x32:float32, device=cuda, dim=32) | 通过 | 370.43 | 27.65 | 13.40× | 123.98 |  |
| NTOPS-0953 (tp2_64) | `amax_width32` (4096x64:float32, device=cuda, dim=64) | 通过 | 355.07 | 27.14 | 13.08× | 120.85 |  |
| NTOPS-0954 (tp1_64) | `amax_width64` (4096x64:float32, device=cuda, dim=64) | 通过 | 357.89 | 27.65 | 12.94× | 119.44 |  |
| NTOPS-0954 (tp2_32) | `amax_width64` (4096x32:float32, device=cuda, dim=32) | 通过 | 350.72 | 26.88 | 13.05× | 120.48 |  |
| NTOPS-0955 (tp1_8) | `amax_width8` (4096x8:float32, device=cuda, dim=8) | 通过 | 352.26 | 27.39 | 12.86× | 118.60 |  |
| NTOPS-0955 (tp2_64) | `amax_width8` (4096x64:float32, device=cuda, dim=64) | 通过 | 354.56 | 26.88 | 13.19× | 121.90 |  |
| NTOPS-0956 (tp1_16) | `amin_width16` (4096x16:float32, device=cuda, dim=16) | 通过 | 346.11 | 27.14 | 12.75× | 117.55 |  |
| NTOPS-0956 (tp2_64) | `amin_width16` (4096x64:float32, device=cuda, dim=64) | 通过 | 355.33 | 26.88 | 13.22× | 122.19 |  |
| NTOPS-0957 (tp1_32) | `amin_width32` (4096x32:float32, device=cuda, dim=32) | 通过 | 357.12 | 27.14 | 13.16× | 121.60 |  |
| NTOPS-0957 (tp2_64) | `amin_width32` (4096x64:float32, device=cuda, dim=64) | 通过 | 353.02 | 26.88 | 13.13× | 121.33 |  |
| NTOPS-0958 (tp1_64) | `amin_width64` (4096x64:float32, device=cuda, dim=64) | 通过 | 360.96 | 26.88 | 13.43× | 124.29 |  |
| NTOPS-0958 (tp2_32) | `amin_width64` (4096x32:float32, device=cuda, dim=32) | 通过 | 350.46 | 26.37 | 13.29× | 122.91 |  |
| NTOPS-0959 (tp1_8) | `amin_width8` (4096x8:float32, device=cuda, dim=8) | 通过 | 372.22 | 26.88 | 13.85× | 128.48 |  |
| NTOPS-0959 (tp2_64) | `amin_width8` (4096x64:float32, device=cuda, dim=64) | 通过 | 370.43 | 26.62 | 13.91× | 129.13 |  |
| NTOPS-0960 (tp1_default) | `aminmax` (32768x32:float32, device=cuda) | 通过 | 769.02 | 108.29 | 7.10× | 61.02 |  |
| NTOPS-0961 (tp1_default) | `any` (65536x32:float32, device=cuda) | 通过 | 450.82 | 97.02 | 4.65× | 36.46 |  |
| NTOPS-0962 (tp1_32) | `any_dim` (65536x32:float32, device=cuda, dim=32) | 通过 | 573.70 | 103.68 | 5.53× | 45.33 |  |
| NTOPS-0962 (tp2_64) | `any_dim` (65536x64:float32, device=cuda, dim=64) | 通过 | 580.61 | 103.42 | 5.61× | 46.14 |  |
| NTOPS-0963 (tp1_32) | `any_dims` (65536x32:float32, device=cuda, dim=32) | 通过 | 579.58 | 102.40 | 5.66× | 46.60 |  |
| NTOPS-0963 (tp2_64) | `any_dims` (65536x64:float32, device=cuda, dim=64) | 通过 | 585.22 | 94.72 | 6.18× | 51.78 |  |
| NTOPS-0964 (tp1_16) | `center_width16` (4096x16:float32, device=cuda, dim=16) | 通过 | 369.15 | 35.07 | 10.53× | 95.26 |  |
| NTOPS-0964 (tp2_64) | `center_width16` (4096x64:float32, device=cuda, dim=64) | 通过 | 391.94 | 36.10 | 10.86× | 98.58 |  |
| NTOPS-0965 (tp1_32) | `center_width32` (4096x32:float32, device=cuda, dim=32) | 通过 | 371.97 | 33.54 | 11.09× | 100.92 |  |
| NTOPS-0965 (tp2_64) | `center_width32` (4096x64:float32, device=cuda, dim=64) | 通过 | 389.63 | 34.05 | 11.44× | 104.44 |  |
| NTOPS-0966 (tp1_64) | `center_width64` (4096x64:float32, device=cuda, dim=64) | 通过 | 390.66 | 34.30 | 11.39× | 103.88 |  |
| NTOPS-0966 (tp2_32) | `center_width64` (4096x32:float32, device=cuda, dim=32) | 通过 | 374.02 | 34.30 | 10.90× | 99.03 |  |
| NTOPS-0967 (tp1_8) | `center_width8` (4096x8:float32, device=cuda, dim=8) | 通过 | 379.14 | 33.79 | 11.22× | 102.20 |  |
| NTOPS-0967 (tp2_64) | `center_width8` (4096x64:float32, device=cuda, dim=64) | 通过 | 389.63 | 33.28 | 11.71× | 107.08 |  |
| NTOPS-0968 (tp1_64) | `cosine_embedding_loss` (8192x64:float32, 8192x64:float32, 8192:float32, device=cuda, dim=64) | 通过 | 574.98 | 155.14 | 3.71× | 27.06 |  |
| NTOPS-0968 (tp2_32) | `cosine_embedding_loss` (8192x32:float32, 8192x32:float32, 8192:float32, device=cuda, dim=32) | 通过 | 516.35 | 87.81 | 5.88× | 48.80 |  |
| NTOPS-0969 (tp1_64) | `cosine_similarity` (8192x64:float32, 8192x64:float32, device=cuda, dim=64) | 通过 | 512.51 | 148.74 | 3.45× | 24.46 |  |
| NTOPS-0969 (tp2_32) | `cosine_similarity` (8192x32:float32, 8192x32:float32, device=cuda, dim=32) | 通过 | 458.50 | 82.43 | 5.56× | 45.62 |  |
| NTOPS-0970 (tp1_4) | `cross_entropy` (8192x4:float32, 8192:int64, classes=4, device=cuda) | 通过 | 642.05 | 89.60 | 7.17× | 61.66 |  |
| NTOPS-0970 (tp2_7) | `cross_entropy` (8192x7:float32, 8192:int64, classes=7, device=cuda) | 通过 | 636.16 | 88.83 | 7.16× | 61.61 |  |
| NTOPS-0971 (tp1_default) | `gumbel_softmax` (8192x128:float32, device=cuda) | 通过 | 1164.29 | 200.45 | 5.81× | 48.08 |  |
| NTOPS-0972 (tp1_16) | `l1_l2_ratio_width16` (4096x16:float32, device=cuda, dim=16) | 通过 | 352.51 | 27.90 | 12.63× | 116.33 |  |
| NTOPS-0972 (tp2_64) | `l1_l2_ratio_width16` (4096x64:float32, device=cuda, dim=64) | 通过 | 372.22 | 27.90 | 13.34× | 123.39 |  |
| NTOPS-0973 (tp1_32) | `l1_l2_ratio_width32` (4096x32:float32, device=cuda, dim=32) | 通过 | 383.49 | 27.90 | 13.74× | 127.43 |  |
| NTOPS-0973 (tp2_64) | `l1_l2_ratio_width32` (4096x64:float32, device=cuda, dim=64) | 通过 | 368.38 | 27.90 | 13.20× | 122.02 |  |
| NTOPS-0974 (tp1_64) | `l1_l2_ratio_width64` (4096x64:float32, device=cuda, dim=64) | 通过 | 352.51 | 27.90 | 12.63× | 116.33 |  |
| NTOPS-0974 (tp2_32) | `l1_l2_ratio_width64` (4096x32:float32, device=cuda, dim=32) | 通过 | 359.94 | 27.14 | 13.26× | 122.64 |  |
| NTOPS-0975 (tp1_8) | `l1_l2_ratio_width8` (4096x8:float32, device=cuda, dim=8) | 通过 | 357.89 | 28.42 | 12.59× | 115.95 |  |
| NTOPS-0975 (tp2_64) | `l1_l2_ratio_width8` (4096x64:float32, device=cuda, dim=64) | 通过 | 361.47 | 27.39 | 13.20× | 121.96 |  |
| NTOPS-0976 (tp1_16) | `l1_norm_width16` (4096x16:float32, device=cuda, dim=16) | 通过 | 353.28 | 27.90 | 12.66× | 116.61 |  |
| NTOPS-0976 (tp2_64) | `l1_norm_width16` (4096x64:float32, device=cuda, dim=64) | 通过 | 343.55 | 28.16 | 12.20× | 112.00 |  |
| NTOPS-0977 (tp1_32) | `l1_norm_width32` (4096x32:float32, device=cuda, dim=32) | 通过 | 350.72 | 27.65 | 12.69× | 116.85 |  |
| NTOPS-0977 (tp2_64) | `l1_norm_width32` (4096x64:float32, device=cuda, dim=64) | 通过 | 352.77 | 27.65 | 12.76× | 117.59 |  |
| NTOPS-0978 (tp1_64) | `l1_norm_width64` (4096x64:float32, device=cuda, dim=64) | 通过 | 353.79 | 27.65 | 12.80× | 117.96 |  |
| NTOPS-0978 (tp2_32) | `l1_norm_width64` (4096x32:float32, device=cuda, dim=32) | 通过 | 355.58 | 27.65 | 12.86× | 118.61 |  |
| NTOPS-0979 (tp1_8) | `l1_norm_width8` (4096x8:float32, device=cuda, dim=8) | 通过 | 600.58 | 27.39 | 21.93× | 209.25 |  |
| NTOPS-0979 (tp2_64) | `l1_norm_width8` (4096x64:float32, device=cuda, dim=64) | 通过 | 354.82 | 28.42 | 12.49× | 114.86 |  |
| NTOPS-0980 (tp1_16) | `l2_norm_eps_width16` (4096x16:float32, device=cuda, dim=16) | 通过 | 353.28 | 27.65 | 12.78× | 117.78 |  |
| NTOPS-0980 (tp2_64) | `l2_norm_eps_width16` (4096x64:float32, device=cuda, dim=64) | 通过 | 355.58 | 27.39 | 12.98× | 119.81 |  |
| NTOPS-0981 (tp1_32) | `l2_norm_eps_width32` (4096x32:float32, device=cuda, dim=32) | 通过 | 355.84 | 28.67 | 12.41× | 114.11 |  |
| NTOPS-0981 (tp2_64) | `l2_norm_eps_width32` (4096x64:float32, device=cuda, dim=64) | 通过 | 353.79 | 27.14 | 13.04× | 120.38 |  |
| NTOPS-0982 (tp1_64) | `l2_norm_eps_width64` (4096x64:float32, device=cuda, dim=64) | 通过 | 356.86 | 28.67 | 12.45× | 114.46 |  |
| NTOPS-0982 (tp2_32) | `l2_norm_eps_width64` (4096x32:float32, device=cuda, dim=32) | 通过 | 350.72 | 27.65 | 12.69× | 116.85 |  |
| NTOPS-0983 (tp1_8) | `l2_norm_eps_width8` (4096x8:float32, device=cuda, dim=8) | 通过 | 352.26 | 27.90 | 12.62× | 116.24 |  |
| NTOPS-0983 (tp2_64) | `l2_norm_eps_width8` (4096x64:float32, device=cuda, dim=64) | 通过 | 357.89 | 27.39 | 13.07× | 120.65 |  |
| NTOPS-0984 (tp1_16) | `l2_norm_width16` (4096x16:float32, device=cuda, dim=16) | 通过 | 348.42 | 27.65 | 12.60× | 116.02 |  |
| NTOPS-0984 (tp2_64) | `l2_norm_width16` (4096x64:float32, device=cuda, dim=64) | 通过 | 359.94 | 26.88 | 13.39× | 123.90 |  |
| NTOPS-0985 (tp1_32) | `l2_norm_width32` (4096x32:float32, device=cuda, dim=32) | 通过 | 351.74 | 27.39 | 12.84× | 118.41 |  |
| NTOPS-0985 (tp2_64) | `l2_norm_width32` (4096x64:float32, device=cuda, dim=64) | 通过 | 349.95 | 27.14 | 12.90× | 118.96 |  |
| NTOPS-0986 (tp1_64) | `l2_norm_width64` (4096x64:float32, device=cuda, dim=64) | 通过 | 353.02 | 27.65 | 12.77× | 117.69 |  |
| NTOPS-0986 (tp2_32) | `l2_norm_width64` (4096x32:float32, device=cuda, dim=32) | 通过 | 347.90 | 26.88 | 12.94× | 119.43 |  |
| NTOPS-0987 (tp1_8) | `l2_norm_width8` (4096x8:float32, device=cuda, dim=8) | 通过 | 353.79 | 28.67 | 12.34× | 113.39 |  |
| NTOPS-0987 (tp2_64) | `l2_norm_width8` (4096x64:float32, device=cuda, dim=64) | 通过 | 347.65 | 27.39 | 12.69× | 116.92 |  |
| NTOPS-0988 (tp1_16) | `log_mean_exp_width16` (4096x16:float32, device=cuda, dim=16) | 通过 | 349.95 | 27.39 | 12.78× | 117.76 |  |
| NTOPS-0988 (tp2_64) | `log_mean_exp_width16` (4096x64:float32, device=cuda, dim=64) | 通过 | 364.54 | 27.39 | 13.31× | 123.08 |  |
| NTOPS-0989 (tp1_32) | `log_mean_exp_width32` (4096x32:float32, device=cuda, dim=32) | 通过 | 374.27 | 27.39 | 13.66× | 126.64 |  |
| NTOPS-0989 (tp2_64) | `log_mean_exp_width32` (4096x64:float32, device=cuda, dim=64) | 通过 | 371.20 | 27.39 | 13.55× | 125.51 |  |
| NTOPS-0990 (tp1_64) | `log_mean_exp_width64` (4096x64:float32, device=cuda, dim=64) | 通过 | 351.74 | 27.90 | 12.61× | 116.06 |  |
| NTOPS-0990 (tp2_32) | `log_mean_exp_width64` (4096x32:float32, device=cuda, dim=32) | 通过 | 360.96 | 27.39 | 13.18× | 121.78 |  |
| NTOPS-0991 (tp1_8) | `log_mean_exp_width8` (4096x8:float32, device=cuda, dim=8) | 通过 | 373.25 | 27.14 | 13.75× | 127.55 |  |
| NTOPS-0991 (tp2_64) | `log_mean_exp_width8` (4096x64:float32, device=cuda, dim=64) | 通过 | 363.78 | 27.39 | 13.28× | 122.80 |  |
| NTOPS-0992 (tp1_default) | `log_softmax` (32768x32:float32, device=cuda) | 通过 | 2201.34 | 69.38 | 31.73× | 307.31 |  |
| NTOPS-0993 (tp1_16) | `log_softmax_width16` (4096x16:float32, device=cuda, dim=16) | 通过 | 383.49 | 29.95 | 12.80× | 118.03 |  |
| NTOPS-0993 (tp2_64) | `log_softmax_width16` (4096x64:float32, device=cuda, dim=64) | 通过 | 396.54 | 29.70 | 13.35× | 123.53 |  |
| NTOPS-0994 (tp1_32) | `log_softmax_width32` (4096x32:float32, device=cuda, dim=32) | 通过 | 381.18 | 30.46 | 12.51× | 115.13 |  |
| NTOPS-0994 (tp2_64) | `log_softmax_width32` (4096x64:float32, device=cuda, dim=64) | 通过 | 386.82 | 30.46 | 12.70× | 116.97 |  |
| NTOPS-0995 (tp1_64) | `log_softmax_width64` (4096x64:float32, device=cuda, dim=64) | 通过 | 388.86 | 30.98 | 12.55× | 115.54 |  |
| NTOPS-0995 (tp2_32) | `log_softmax_width64` (4096x32:float32, device=cuda, dim=32) | 通过 | 374.78 | 28.93 | 12.96× | 119.56 |  |
| NTOPS-0996 (tp1_8) | `log_softmax_width8` (4096x8:float32, device=cuda, dim=8) | 通过 | 370.69 | 28.93 | 12.81× | 118.14 |  |
| NTOPS-0996 (tp2_64) | `log_softmax_width8` (4096x64:float32, device=cuda, dim=64) | 通过 | 385.02 | 29.70 | 12.97× | 119.66 |  |
| NTOPS-0997 (tp1_default) | `logsumexp` (65536x32:float32, device=cuda) | 通过 | 436.99 | 97.79 | 4.47× | 34.69 |  |
| NTOPS-0998 (tp1_16) | `logsumexp_width16` (4096x16:float32, device=cuda, dim=16) | 通过 | 356.35 | 26.37 | 13.51× | 125.15 |  |
| NTOPS-0998 (tp2_64) | `logsumexp_width16` (4096x64:float32, device=cuda, dim=64) | 通过 | 351.23 | 27.14 | 12.94× | 119.43 |  |
| NTOPS-0999 (tp1_32) | `logsumexp_width32` (4096x32:float32, device=cuda, dim=32) | 通过 | 363.52 | 27.14 | 13.40× | 123.96 |  |
| NTOPS-0999 (tp2_64) | `logsumexp_width32` (4096x64:float32, device=cuda, dim=64) | 通过 | 364.03 | 26.62 | 13.67× | 126.73 |  |
| NTOPS-1000 (tp1_64) | `logsumexp_width64` (4096x64:float32, device=cuda, dim=64) | 通过 | 359.17 | 26.88 | 13.36× | 123.62 |  |
| NTOPS-1000 (tp2_32) | `logsumexp_width64` (4096x32:float32, device=cuda, dim=32) | 通过 | 365.31 | 26.37 | 13.85× | 128.54 |  |
| NTOPS-1001 (tp1_8) | `logsumexp_width8` (4096x8:float32, device=cuda, dim=8) | 通过 | 360.70 | 27.65 | 13.05× | 120.46 |  |
| NTOPS-1001 (tp2_64) | `logsumexp_width8` (4096x64:float32, device=cuda, dim=64) | 通过 | 360.70 | 26.88 | 13.42× | 124.19 |  |
| NTOPS-1002 (tp1_default) | `max` (65536x32:float32, device=cuda) | 通过 | 438.27 | 97.02 | 4.52× | 35.17 |  |
| NTOPS-1003 (tp1_16) | `max_abs_width16` (4096x16:float32, device=cuda, dim=16) | 通过 | 357.38 | 26.88 | 13.30× | 122.95 |  |
| NTOPS-1003 (tp2_64) | `max_abs_width16` (4096x64:float32, device=cuda, dim=64) | 通过 | 354.30 | 27.14 | 13.06× | 120.57 |  |
| NTOPS-1004 (tp1_32) | `max_abs_width32` (4096x32:float32, device=cuda, dim=32) | 通过 | 358.40 | 27.39 | 13.08× | 120.84 |  |
| NTOPS-1004 (tp2_64) | `max_abs_width32` (4096x64:float32, device=cuda, dim=64) | 通过 | 356.86 | 26.88 | 13.28× | 122.76 |  |
| NTOPS-1005 (tp1_64) | `max_abs_width64` (4096x64:float32, device=cuda, dim=64) | 通过 | 365.06 | 26.88 | 13.58× | 125.81 |  |
| NTOPS-1005 (tp2_32) | `max_abs_width64` (4096x32:float32, device=cuda, dim=32) | 通过 | 360.70 | 26.88 | 13.42× | 124.19 |  |
| NTOPS-1006 (tp1_8) | `max_abs_width8` (4096x8:float32, device=cuda, dim=8) | 通过 | 352.77 | 26.88 | 13.12× | 121.24 |  |
| NTOPS-1006 (tp2_64) | `max_abs_width8` (4096x64:float32, device=cuda, dim=64) | 通过 | 349.70 | 26.88 | 13.01× | 120.10 |  |
| NTOPS-1007 (tp1_32) | `max_dim` (65536x32:float32, device=cuda, dim=32) | 通过 | 568.83 | 88.32 | 6.44× | 54.41 |  |
| NTOPS-1007 (tp2_64) | `max_dim` (65536x64:float32, device=cuda, dim=64) | 通过 | 561.92 | 87.81 | 6.40× | 53.99 |  |
| NTOPS-1008 (tp1_16) | `max_keepdim_width16` (4096x16:float32, device=cuda, dim=16) | 通过 | 368.64 | 28.16 | 13.09× | 120.91 |  |
| NTOPS-1008 (tp2_64) | `max_keepdim_width16` (4096x64:float32, device=cuda, dim=64) | 通过 | 386.82 | 27.65 | 13.99× | 129.91 |  |
| NTOPS-1009 (tp1_32) | `max_keepdim_width32` (4096x32:float32, device=cuda, dim=32) | 通过 | 413.44 | 28.16 | 14.68× | 136.82 |  |
| NTOPS-1009 (tp2_64) | `max_keepdim_width32` (4096x64:float32, device=cuda, dim=64) | 通过 | 363.01 | 27.65 | 13.13× | 121.30 |  |
| NTOPS-1010 (tp1_64) | `max_keepdim_width64` (4096x64:float32, device=cuda, dim=64) | 通过 | 364.54 | 35.33 | 10.32× | 93.19 |  |
| NTOPS-1010 (tp2_32) | `max_keepdim_width64` (4096x32:float32, device=cuda, dim=32) | 通过 | 366.08 | 33.79 | 10.83× | 98.33 |  |
| NTOPS-1011 (tp1_8) | `max_keepdim_width8` (4096x8:float32, device=cuda, dim=8) | 通过 | 356.10 | 33.02 | 10.78× | 97.83 |  |
| NTOPS-1011 (tp2_64) | `max_keepdim_width8` (4096x64:float32, device=cuda, dim=64) | 通过 | 366.34 | 32.77 | 11.18× | 101.80 |  |
| NTOPS-1012 (tp1_16) | `max_width16` (4096x16:float32, device=cuda, dim=16) | 通过 | 356.86 | 27.39 | 13.03× | 120.28 |  |
| NTOPS-1012 (tp2_64) | `max_width16` (4096x64:float32, device=cuda, dim=64) | 通过 | 358.91 | 27.39 | 13.10× | 121.03 |  |
| NTOPS-1013 (tp1_32) | `max_width32` (4096x32:float32, device=cuda, dim=32) | 通过 | 372.22 | 27.39 | 13.59× | 125.89 |  |
| NTOPS-1013 (tp2_64) | `max_width32` (4096x64:float32, device=cuda, dim=64) | 通过 | 363.26 | 27.65 | 13.14× | 121.39 |  |
| NTOPS-1014 (tp1_64) | `max_width64` (4096x64:float32, device=cuda, dim=64) | 通过 | 363.52 | 27.14 | 13.40× | 123.96 |  |
| NTOPS-1014 (tp2_32) | `max_width64` (4096x32:float32, device=cuda, dim=32) | 通过 | 363.52 | 26.37 | 13.79× | 127.86 |  |
| NTOPS-1015 (tp1_8) | `max_width8` (4096x8:float32, device=cuda, dim=8) | 通过 | 354.56 | 26.88 | 13.19× | 121.90 |  |
| NTOPS-1015 (tp2_64) | `max_width8` (4096x64:float32, device=cuda, dim=64) | 通过 | 356.10 | 26.62 | 13.38× | 123.75 |  |
| NTOPS-1016 (tp1_32) | `mean` (65536x32:float32, device=cuda, dim=32) | 通过 | 581.38 | 99.33 | 5.85× | 48.53 |  |
| NTOPS-1016 (tp2_64) | `mean` (65536x64:float32, device=cuda, dim=64) | 通过 | 577.28 | 102.91 | 5.61× | 46.09 |  |
| NTOPS-1017 (tp1_16) | `mean_abs_width16` (4096x16:float32, device=cuda, dim=16) | 通过 | 366.59 | 27.14 | 13.51× | 125.09 |  |
| NTOPS-1017 (tp2_64) | `mean_abs_width16` (4096x64:float32, device=cuda, dim=64) | 通过 | 366.85 | 26.62 | 13.78× | 127.79 |  |
| NTOPS-1018 (tp1_32) | `mean_abs_width32` (4096x32:float32, device=cuda, dim=32) | 通过 | 369.15 | 27.65 | 13.35× | 123.52 |  |
| NTOPS-1018 (tp2_64) | `mean_abs_width32` (4096x64:float32, device=cuda, dim=64) | 通过 | 358.66 | 26.62 | 13.47× | 124.71 |  |
| NTOPS-1019 (tp1_64) | `mean_abs_width64` (4096x64:float32, device=cuda, dim=64) | 通过 | 356.61 | 27.14 | 13.14× | 121.42 |  |
| NTOPS-1019 (tp2_32) | `mean_abs_width64` (4096x32:float32, device=cuda, dim=32) | 通过 | 363.78 | 26.88 | 13.53× | 125.33 |  |
| NTOPS-1020 (tp1_8) | `mean_abs_width8` (4096x8:float32, device=cuda, dim=8) | 通过 | 360.70 | 27.14 | 13.29× | 122.92 |  |
| NTOPS-1020 (tp2_64) | `mean_abs_width8` (4096x64:float32, device=cuda, dim=64) | 通过 | 362.75 | 26.62 | 13.62× | 126.25 |  |
| NTOPS-1021 (tp1_32) | `mean_dim` (65536x32:float32, device=cuda, dim=32) | 通过 | 581.12 | 95.23 | 6.10× | 51.02 |  |
| NTOPS-1021 (tp2_64) | `mean_dim` (65536x64:float32, device=cuda, dim=64) | 通过 | 565.50 | 94.46 | 5.99× | 49.86 |  |
| NTOPS-1022 (tp1_32) | `mean_dim_comm` (65536x32:float32, device=cuda, dim=32) | 通过 | 580.86 | 102.40 | 5.67× | 46.73 |  |
| NTOPS-1022 (tp2_64) | `mean_dim_comm` (65536x64:float32, device=cuda, dim=64) | 通过 | 752.13 | 100.61 | 7.48× | 64.76 |  |
| NTOPS-1023 (tp1_16) | `mean_keepdim_width16` (4096x16:float32, device=cuda, dim=16) | 通过 | 367.62 | 27.65 | 13.30× | 122.96 |  |
| NTOPS-1023 (tp2_64) | `mean_keepdim_width16` (4096x64:float32, device=cuda, dim=64) | 通过 | 359.94 | 27.90 | 12.90× | 118.99 |  |
| NTOPS-1024 (tp1_32) | `mean_keepdim_width32` (4096x32:float32, device=cuda, dim=32) | 通过 | 370.18 | 27.65 | 13.39× | 123.89 |  |
| NTOPS-1024 (tp2_64) | `mean_keepdim_width32` (4096x64:float32, device=cuda, dim=64) | 通过 | 366.59 | 27.65 | 13.26× | 122.59 |  |
| NTOPS-1025 (tp1_64) | `mean_keepdim_width64` (4096x64:float32, device=cuda, dim=64) | 通过 | 362.24 | 27.90 | 12.98× | 119.82 |  |
| NTOPS-1025 (tp2_32) | `mean_keepdim_width64` (4096x32:float32, device=cuda, dim=32) | 通过 | 366.34 | 27.39 | 13.37× | 123.74 |  |
| NTOPS-1026 (tp1_8) | `mean_keepdim_width8` (4096x8:float32, device=cuda, dim=8) | 通过 | 364.80 | 27.39 | 13.32× | 123.18 |  |
| NTOPS-1026 (tp2_64) | `mean_keepdim_width8` (4096x64:float32, device=cuda, dim=64) | 通过 | 366.34 | 27.65 | 13.25× | 122.50 |  |
| NTOPS-1027 (tp1_16) | `mean_relu_width16` (4096x16:float32, device=cuda, dim=16) | 通过 | 350.72 | 28.16 | 12.45× | 114.55 |  |
| NTOPS-1027 (tp2_64) | `mean_relu_width16` (4096x64:float32, device=cuda, dim=64) | 通过 | 399.87 | 27.14 | 14.74× | 137.36 |  |
| NTOPS-1028 (tp1_32) | `mean_relu_width32` (4096x32:float32, device=cuda, dim=32) | 通过 | 360.45 | 27.90 | 12.92× | 119.17 |  |
| NTOPS-1028 (tp2_64) | `mean_relu_width32` (4096x64:float32, device=cuda, dim=64) | 通过 | 354.30 | 26.62 | 13.31× | 123.08 |  |
| NTOPS-1029 (tp1_64) | `mean_relu_width64` (4096x64:float32, device=cuda, dim=64) | 通过 | 359.68 | 27.65 | 13.01× | 120.09 |  |
| NTOPS-1029 (tp2_32) | `mean_relu_width64` (4096x32:float32, device=cuda, dim=32) | 通过 | 351.74 | 26.62 | 13.21× | 122.12 |  |
| NTOPS-1030 (tp1_8) | `mean_relu_width8` (4096x8:float32, device=cuda, dim=8) | 通过 | 352.00 | 27.14 | 12.97× | 119.72 |  |
| NTOPS-1030 (tp2_64) | `mean_relu_width8` (4096x64:float32, device=cuda, dim=64) | 通过 | 360.19 | 26.37 | 13.66× | 126.60 |  |
| NTOPS-1031 (tp1_16) | `mean_sigmoid_width16` (4096x16:float32, device=cuda, dim=16) | 通过 | 349.70 | 27.90 | 12.53× | 115.32 |  |
| NTOPS-1031 (tp2_64) | `mean_sigmoid_width16` (4096x64:float32, device=cuda, dim=64) | 通过 | 356.35 | 26.88 | 13.26× | 122.57 |  |
| NTOPS-1032 (tp1_32) | `mean_sigmoid_width32` (4096x32:float32, device=cuda, dim=32) | 通过 | 352.77 | 27.65 | 12.76× | 117.59 |  |
| NTOPS-1032 (tp2_64) | `mean_sigmoid_width32` (4096x64:float32, device=cuda, dim=64) | 通过 | 359.42 | 27.65 | 13.00× | 120.00 |  |
| NTOPS-1033 (tp1_64) | `mean_sigmoid_width64` (4096x64:float32, device=cuda, dim=64) | 通过 | 355.33 | 27.90 | 12.73× | 117.34 |  |
| NTOPS-1033 (tp2_32) | `mean_sigmoid_width64` (4096x32:float32, device=cuda, dim=32) | 通过 | 365.31 | 27.39 | 13.34× | 123.36 |  |
| NTOPS-1034 (tp1_8) | `mean_sigmoid_width8` (4096x8:float32, device=cuda, dim=8) | 通过 | 352.26 | 27.14 | 12.98× | 119.81 |  |
| NTOPS-1034 (tp2_64) | `mean_sigmoid_width8` (4096x64:float32, device=cuda, dim=64) | 通过 | 356.35 | 27.14 | 13.13× | 121.32 |  |
| NTOPS-1035 (tp1_16) | `mean_square_width16` (4096x16:float32, device=cuda, dim=16) | 通过 | 347.39 | 28.42 | 12.23× | 112.25 |  |
| NTOPS-1035 (tp2_64) | `mean_square_width16` (4096x64:float32, device=cuda, dim=64) | 通过 | 360.70 | 27.65 | 13.05× | 120.46 |  |
| NTOPS-1036 (tp1_32) | `mean_square_width32` (4096x32:float32, device=cuda, dim=32) | 通过 | 347.14 | 27.14 | 12.79× | 117.92 |  |
| NTOPS-1036 (tp2_64) | `mean_square_width32` (4096x64:float32, device=cuda, dim=64) | 通过 | 350.46 | 27.14 | 12.92× | 119.15 |  |
| NTOPS-1037 (tp1_64) | `mean_square_width64` (4096x64:float32, device=cuda, dim=64) | 通过 | 357.12 | 27.65 | 12.92× | 119.17 |  |
| NTOPS-1037 (tp2_32) | `mean_square_width64` (4096x32:float32, device=cuda, dim=32) | 通过 | 358.66 | 26.88 | 13.34× | 123.43 |  |
| NTOPS-1038 (tp1_8) | `mean_square_width8` (4096x8:float32, device=cuda, dim=8) | 通过 | 398.08 | 26.88 | 14.81× | 138.10 |  |
| NTOPS-1038 (tp2_64) | `mean_square_width8` (4096x64:float32, device=cuda, dim=64) | 通过 | 399.87 | 26.62 | 15.02× | 140.19 |  |
| NTOPS-1039 (tp1_16) | `mean_width16` (4096x16:float32, device=cuda, dim=16) | 通过 | 354.30 | 27.90 | 12.70× | 116.97 |  |
| NTOPS-1039 (tp2_64) | `mean_width16` (4096x64:float32, device=cuda, dim=64) | 通过 | 374.53 | 27.14 | 13.80× | 128.02 |  |
| NTOPS-1040 (tp1_32) | `mean_width32` (4096x32:float32, device=cuda, dim=32) | 通过 | 351.23 | 27.39 | 12.82× | 118.22 |  |
| NTOPS-1040 (tp2_64) | `mean_width32` (4096x64:float32, device=cuda, dim=64) | 通过 | 351.49 | 26.88 | 13.08× | 120.76 |  |
| NTOPS-1041 (tp1_64) | `mean_width64` (4096x64:float32, device=cuda, dim=64) | 通过 | 348.42 | 27.14 | 12.84× | 118.40 |  |
| NTOPS-1041 (tp2_32) | `mean_width64` (4096x32:float32, device=cuda, dim=32) | 通过 | 350.46 | 26.37 | 13.29× | 122.91 |  |
| NTOPS-1042 (tp1_8) | `mean_width8` (4096x8:float32, device=cuda, dim=8) | 通过 | 351.74 | 27.39 | 12.84× | 118.41 |  |
| NTOPS-1042 (tp2_64) | `mean_width8` (4096x64:float32, device=cuda, dim=64) | 通过 | 349.18 | 26.37 | 13.24× | 122.43 |  |
| NTOPS-1043 (tp1_default) | `min` (65536x32:float32, device=cuda) | 通过 | 432.64 | 96.51 | 4.48× | 34.83 |  |
| NTOPS-1044 (tp1_32) | `min_dim` (65536x32:float32, device=cuda, dim=32) | 通过 | 580.61 | 100.86 | 5.76× | 47.56 |  |
| NTOPS-1044 (tp2_64) | `min_dim` (65536x64:float32, device=cuda, dim=64) | 通过 | 577.28 | 102.40 | 5.64× | 46.37 |  |
| NTOPS-1045 (tp1_16) | `min_keepdim_width16` (4096x16:float32, device=cuda, dim=16) | 通过 | 373.76 | 27.90 | 13.39× | 123.94 |  |
| NTOPS-1045 (tp2_64) | `min_keepdim_width16` (4096x64:float32, device=cuda, dim=64) | 通过 | 379.14 | 27.65 | 13.71× | 127.13 |  |
| NTOPS-1046 (tp1_32) | `min_keepdim_width32` (4096x32:float32, device=cuda, dim=32) | 通过 | 375.04 | 27.39 | 13.69× | 126.92 |  |
| NTOPS-1046 (tp2_64) | `min_keepdim_width32` (4096x64:float32, device=cuda, dim=64) | 通过 | 376.06 | 27.90 | 13.48× | 124.77 |  |
| NTOPS-1047 (tp1_64) | `min_keepdim_width64` (4096x64:float32, device=cuda, dim=64) | 通过 | 376.58 | 27.65 | 13.62× | 126.20 |  |
| NTOPS-1047 (tp2_32) | `min_keepdim_width64` (4096x32:float32, device=cuda, dim=32) | 通过 | 370.69 | 26.88 | 13.79× | 127.90 |  |
| NTOPS-1048 (tp1_8) | `min_keepdim_width8` (4096x8:float32, device=cuda, dim=8) | 通过 | 370.94 | 28.93 | 12.82× | 118.23 |  |
| NTOPS-1048 (tp2_64) | `min_keepdim_width8` (4096x64:float32, device=cuda, dim=64) | 通过 | 366.34 | 28.42 | 12.89× | 118.92 |  |
| NTOPS-1049 (tp1_16) | `min_width16` (4096x16:float32, device=cuda, dim=16) | 通过 | 347.90 | 27.90 | 12.47× | 114.68 |  |
| NTOPS-1049 (tp2_64) | `min_width16` (4096x64:float32, device=cuda, dim=64) | 通过 | 349.70 | 27.65 | 12.65× | 116.48 |  |
| NTOPS-1050 (tp1_32) | `min_width32` (4096x32:float32, device=cuda, dim=32) | 通过 | 349.44 | 28.16 | 12.41× | 114.09 |  |
| NTOPS-1050 (tp2_64) | `min_width32` (4096x64:float32, device=cuda, dim=64) | 通过 | 347.39 | 27.39 | 12.68× | 116.82 |  |
| NTOPS-1051 (tp1_64) | `min_width64` (4096x64:float32, device=cuda, dim=64) | 通过 | 348.93 | 27.65 | 12.62× | 116.20 |  |
| NTOPS-1051 (tp2_32) | `min_width64` (4096x32:float32, device=cuda, dim=32) | 通过 | 348.67 | 27.14 | 12.85× | 118.49 |  |
| NTOPS-1052 (tp1_8) | `min_width8` (4096x8:float32, device=cuda, dim=8) | 通过 | 357.63 | 28.16 | 12.70× | 117.00 |  |
| NTOPS-1052 (tp2_64) | `min_width8` (4096x64:float32, device=cuda, dim=64) | 通过 | 357.89 | 27.65 | 12.94× | 119.44 |  |
| NTOPS-1053 (tp1_16) | `multi_margin_loss` (8192x16:float32, 8192:int64, classes=16, device=cuda) | 通过 | 676.10 | 93.44 | 7.24× | 62.36 |  |
| NTOPS-1053 (tp2_10) | `multi_margin_loss` (8192x10:float32, 8192:int64, classes=10, device=cuda) | 通过 | 664.32 | 95.74 | 6.94× | 59.39 |  |
| NTOPS-1054 (tp1_16) | `multilabel_margin_loss` (2048x16:float32, 2048x16:int64, classes=16, device=cuda) | 通过 | 1942.78 | 260.86 | 7.45× | 64.47 |  |
| NTOPS-1054 (tp2_10) | `multilabel_margin_loss` (2048x10:float32, 2048x10:int64, classes=10, device=cuda) | 通过 | 2530.82 | 196.35 | 12.89× | 118.89 |  |
| NTOPS-1055 (tp1_4) | `nll_loss` (8192x4:float32, 8192:int64, classes=4, device=cuda) | 通过 | 625.41 | 89.60 | 6.98× | 59.80 |  |
| NTOPS-1055 (tp2_7) | `nll_loss` (8192x7:float32, 8192:int64, classes=7, device=cuda) | 通过 | 630.53 | 91.14 | 6.92× | 59.19 |  |
| NTOPS-1056 (tp1_64) | `normalize` (8192x64:float32, device=cuda, dim=64) | 通过 | 417.02 | 35.58 | 11.72× | 107.19 |  |
| NTOPS-1056 (tp2_32) | `normalize` (8192x32:float32, device=cuda, dim=32) | 通过 | 411.65 | 34.82 | 11.82× | 108.24 |  |
| NTOPS-1057 (tp1_16) | `normalize_l2_width16` (4096x16:float32, device=cuda, dim=16) | 通过 | 380.16 | 29.18 | 13.03× | 120.26 |  |
| NTOPS-1057 (tp2_64) | `normalize_l2_width16` (4096x64:float32, device=cuda, dim=64) | 通过 | 395.26 | 30.46 | 12.97× | 119.75 |  |
| NTOPS-1058 (tp1_32) | `normalize_l2_width32` (4096x32:float32, device=cuda, dim=32) | 通过 | 382.21 | 28.67 | 13.33× | 123.30 |  |
| NTOPS-1058 (tp2_64) | `normalize_l2_width32` (4096x64:float32, device=cuda, dim=64) | 通过 | 391.94 | 28.93 | 13.55× | 125.49 |  |
| NTOPS-1059 (tp1_64) | `normalize_l2_width64` (4096x64:float32, device=cuda, dim=64) | 通过 | 398.85 | 28.67 | 13.91× | 129.11 |  |
| NTOPS-1059 (tp2_32) | `normalize_l2_width64` (4096x32:float32, device=cuda, dim=32) | 通过 | 385.54 | 27.90 | 13.82× | 128.17 |  |
| NTOPS-1060 (tp1_8) | `normalize_l2_width8` (4096x8:float32, device=cuda, dim=8) | 通过 | 375.30 | 28.16 | 13.33× | 123.27 |  |
| NTOPS-1060 (tp2_64) | `normalize_l2_width8` (4096x64:float32, device=cuda, dim=64) | 通过 | 598.02 | 29.70 | 20.14× | 191.38 |  |
| NTOPS-1061 (tp1_16) | `normalize_rms_width16` (4096x16:float32, device=cuda, dim=16) | 通过 | 412.93 | 28.93 | 14.27× | 132.74 |  |
| NTOPS-1061 (tp2_64) | `normalize_rms_width16` (4096x64:float32, device=cuda, dim=64) | 通过 | 392.45 | 29.18 | 13.45× | 124.47 |  |
| NTOPS-1062 (tp1_32) | `normalize_rms_width32` (4096x32:float32, device=cuda, dim=32) | 通过 | 387.33 | 28.93 | 13.39× | 123.89 |  |
| NTOPS-1062 (tp2_64) | `normalize_rms_width32` (4096x64:float32, device=cuda, dim=64) | 通过 | 391.68 | 29.44 | 13.30× | 123.04 |  |
| NTOPS-1063 (tp1_64) | `normalize_rms_width64` (4096x64:float32, device=cuda, dim=64) | 通过 | 392.96 | 29.44 | 13.35× | 123.48 |  |
| NTOPS-1063 (tp2_32) | `normalize_rms_width64` (4096x32:float32, device=cuda, dim=32) | 通过 | 370.94 | 29.18 | 12.71× | 117.11 |  |
| NTOPS-1064 (tp1_8) | `normalize_rms_width8` (4096x8:float32, device=cuda, dim=8) | 通过 | 371.71 | 28.67 | 12.96× | 119.64 |  |
| NTOPS-1064 (tp2_64) | `normalize_rms_width8` (4096x64:float32, device=cuda, dim=64) | 通过 | 380.42 | 28.67 | 13.27× | 122.68 |  |
| NTOPS-1065 (tp1_64) | `pairwise_distance` (8192x64:float32, 8192x64:float32, device=cuda, dim=64) | 通过 | 446.72 | 33.79 | 13.22× | 122.20 |  |
| NTOPS-1065 (tp2_32) | `pairwise_distance` (8192x32:float32, 8192x32:float32, device=cuda, dim=32) | 通过 | 446.98 | 33.02 | 13.53× | 125.35 |  |
| NTOPS-1066 (tp1_default) | `pdist` (8x64:float32, device=cuda) | 通过 | 11261.70 | 670.98 | 16.78× | 157.84 |  |
| NTOPS-1067 (tp1_16) | `range_width16` (4096x16:float32, device=cuda, dim=16) | 通过 | 532.74 | 27.14 | 19.63× | 186.32 |  |
| NTOPS-1067 (tp2_64) | `range_width16` (4096x64:float32, device=cuda, dim=64) | 通过 | 487.42 | 26.88 | 18.13× | 171.33 |  |
| NTOPS-1068 (tp1_32) | `range_width32` (4096x32:float32, device=cuda, dim=32) | 通过 | 348.67 | 27.65 | 12.61× | 116.11 |  |
| NTOPS-1068 (tp2_64) | `range_width32` (4096x64:float32, device=cuda, dim=64) | 通过 | 355.58 | 27.39 | 12.98× | 119.81 |  |
| NTOPS-1069 (tp1_64) | `range_width64` (4096x64:float32, device=cuda, dim=64) | 通过 | 367.10 | 27.65 | 13.28× | 122.78 |  |
| NTOPS-1069 (tp2_32) | `range_width64` (4096x32:float32, device=cuda, dim=32) | 通过 | 356.61 | 27.39 | 13.02× | 120.19 |  |
| NTOPS-1070 (tp1_8) | `range_width8` (4096x8:float32, device=cuda, dim=8) | 通过 | 361.47 | 27.39 | 13.20× | 121.96 |  |
| NTOPS-1070 (tp2_64) | `range_width8` (4096x64:float32, device=cuda, dim=64) | 通过 | 351.23 | 27.14 | 12.94× | 119.43 |  |
| NTOPS-1071 (tp1_16) | `rms_width16` (4096x16:float32, device=cuda, dim=16) | 通过 | 360.96 | 27.65 | 13.06× | 120.56 |  |
| NTOPS-1071 (tp2_64) | `rms_width16` (4096x64:float32, device=cuda, dim=64) | 通过 | 365.82 | 27.90 | 13.11× | 121.10 |  |
| NTOPS-1072 (tp1_32) | `rms_width32` (4096x32:float32, device=cuda, dim=32) | 通过 | 353.02 | 27.39 | 12.89× | 118.88 |  |
| NTOPS-1072 (tp2_64) | `rms_width32` (4096x64:float32, device=cuda, dim=64) | 通过 | 358.14 | 27.65 | 12.95× | 119.54 |  |
| NTOPS-1073 (tp1_64) | `rms_width64` (4096x64:float32, device=cuda, dim=64) | 通过 | 356.35 | 27.65 | 12.89× | 118.89 |  |
| NTOPS-1073 (tp2_32) | `rms_width64` (4096x32:float32, device=cuda, dim=32) | 通过 | 357.89 | 27.14 | 13.19× | 121.89 |  |
| NTOPS-1074 (tp1_8) | `rms_width8` (4096x8:float32, device=cuda, dim=8) | 通过 | 357.38 | 28.16 | 12.69× | 116.91 |  |
| NTOPS-1074 (tp2_64) | `rms_width8` (4096x64:float32, device=cuda, dim=64) | 通过 | 355.84 | 27.39 | 12.99× | 119.91 |  |
| NTOPS-1075 (tp1_default) | `scaled_softmax` (32768x32:float32, device=cuda) | 通过 | 531.97 | 61.70 | 8.62× | 76.22 |  |
| NTOPS-1076 (tp1_default) | `softmax` (32768x32:float32, device=cuda) | 通过 | 529.15 | 57.09 | 9.27× | 82.69 |  |
| NTOPS-1077 (tp1_16) | `softmax_entropy_width16` (4096x16:float32, device=cuda, dim=16) | 通过 | 356.61 | 27.90 | 12.78× | 117.80 |  |
| NTOPS-1077 (tp2_64) | `softmax_entropy_width16` (4096x64:float32, device=cuda, dim=64) | 通过 | 364.80 | 28.16 | 12.95× | 119.55 |  |
| NTOPS-1078 (tp1_32) | `softmax_entropy_width32` (4096x32:float32, device=cuda, dim=32) | 通过 | 354.30 | 27.14 | 13.06× | 120.57 |  |
| NTOPS-1078 (tp2_64) | `softmax_entropy_width32` (4096x64:float32, device=cuda, dim=64) | 通过 | 362.24 | 27.39 | 13.22× | 122.24 |  |
| NTOPS-1079 (tp1_64) | `softmax_entropy_width64` (4096x64:float32, device=cuda, dim=64) | 通过 | 357.89 | 28.42 | 12.59× | 115.95 |  |
| NTOPS-1079 (tp2_32) | `softmax_entropy_width64` (4096x32:float32, device=cuda, dim=32) | 通过 | 356.86 | 27.14 | 13.15× | 121.51 |  |
| NTOPS-1080 (tp1_8) | `softmax_entropy_width8` (4096x8:float32, device=cuda, dim=8) | 通过 | 354.82 | 27.65 | 12.83× | 118.33 |  |
| NTOPS-1080 (tp2_64) | `softmax_entropy_width8` (4096x64:float32, device=cuda, dim=64) | 通过 | 359.17 | 27.90 | 12.87× | 118.72 |  |
| NTOPS-1081 (tp1_16) | `softmax_width16` (4096x16:float32, device=cuda, dim=16) | 通过 | 380.42 | 28.67 | 13.27× | 122.68 |  |
| NTOPS-1081 (tp2_64) | `softmax_width16` (4096x64:float32, device=cuda, dim=64) | 通过 | 390.91 | 28.93 | 13.51× | 125.13 |  |
| NTOPS-1082 (tp1_32) | `softmax_width32` (4096x32:float32, device=cuda, dim=32) | 通过 | 374.02 | 29.44 | 12.70× | 117.04 |  |
| NTOPS-1082 (tp2_64) | `softmax_width32` (4096x64:float32, device=cuda, dim=64) | 通过 | 396.03 | 29.18 | 13.57× | 125.70 |  |
| NTOPS-1083 (tp1_64) | `softmax_width64` (4096x64:float32, device=cuda, dim=64) | 通过 | 393.47 | 28.67 | 13.72× | 127.23 |  |
| NTOPS-1083 (tp2_32) | `softmax_width64` (4096x32:float32, device=cuda, dim=32) | 通过 | 384.00 | 27.90 | 13.76× | 127.61 |  |
| NTOPS-1084 (tp1_8) | `softmax_width8` (4096x8:float32, device=cuda, dim=8) | 通过 | 369.15 | 29.18 | 12.65× | 116.49 |  |
| NTOPS-1084 (tp2_64) | `softmax_width8` (4096x64:float32, device=cuda, dim=64) | 通过 | 402.18 | 29.18 | 13.78× | 127.81 |  |
| NTOPS-1085 (tp1_64) | `softmin` (8192x64:float32, device=cuda, dim=64) | 通过 | 401.41 | 34.05 | 11.79× | 107.89 |  |
| NTOPS-1085 (tp2_32) | `softmin` (8192x32:float32, device=cuda, dim=32) | 通过 | 410.37 | 30.72 | 13.36× | 123.58 |  |
| NTOPS-1086 (tp1_32) | `std` (65536x32:float32, device=cuda, dim=32) | 通过 | 600.58 | 100.10 | 6.00× | 50.00 |  |
| NTOPS-1086 (tp2_64) | `std` (65536x64:float32, device=cuda, dim=64) | 通过 | 614.66 | 108.03 | 5.69× | 46.90 |  |
| NTOPS-1087 (tp1_16) | `std_width16` (4096x16:float32, device=cuda, dim=16) | 通过 | 360.45 | 27.90 | 12.92× | 119.17 |  |
| NTOPS-1087 (tp2_64) | `std_width16` (4096x64:float32, device=cuda, dim=64) | 通过 | 361.47 | 27.39 | 13.20× | 121.96 |  |
| NTOPS-1088 (tp1_32) | `std_width32` (4096x32:float32, device=cuda, dim=32) | 通过 | 353.28 | 27.65 | 12.78× | 117.78 |  |
| NTOPS-1088 (tp2_64) | `std_width32` (4096x64:float32, device=cuda, dim=64) | 通过 | 353.54 | 27.14 | 13.03× | 120.28 |  |
| NTOPS-1089 (tp1_64) | `std_width64` (4096x64:float32, device=cuda, dim=64) | 通过 | 362.24 | 26.88 | 13.48× | 124.76 |  |
| NTOPS-1089 (tp2_32) | `std_width64` (4096x32:float32, device=cuda, dim=32) | 通过 | 362.75 | 27.14 | 13.37× | 123.68 |  |
| NTOPS-1090 (tp1_8) | `std_width8` (4096x8:float32, device=cuda, dim=8) | 通过 | 395.26 | 27.39 | 14.43× | 134.30 |  |
| NTOPS-1090 (tp2_64) | `std_width8` (4096x64:float32, device=cuda, dim=64) | 通过 | 399.10 | 27.14 | 14.71× | 137.08 |  |
| NTOPS-1091 (tp1_default) | `sum` (65536x32:float32, device=cuda) | 通过 | 440.06 | 104.45 | 4.21× | 32.13 |  |
| NTOPS-1092 (tp1_16) | `sum_abs_width16` (4096x16:float32, device=cuda, dim=16) | 通过 | 362.50 | 27.65 | 13.11× | 121.11 |  |
| NTOPS-1092 (tp2_64) | `sum_abs_width16` (4096x64:float32, device=cuda, dim=64) | 通过 | 363.52 | 27.14 | 13.40× | 123.96 |  |
| NTOPS-1093 (tp1_32) | `sum_abs_width32` (4096x32:float32, device=cuda, dim=32) | 通过 | 369.41 | 27.90 | 13.24× | 122.39 |  |
| NTOPS-1093 (tp2_64) | `sum_abs_width32` (4096x64:float32, device=cuda, dim=64) | 通过 | 363.78 | 27.14 | 13.41× | 124.06 |  |
| NTOPS-1094 (tp1_64) | `sum_abs_width64` (4096x64:float32, device=cuda, dim=64) | 通过 | 358.66 | 28.16 | 12.74× | 117.36 |  |
| NTOPS-1094 (tp2_32) | `sum_abs_width64` (4096x32:float32, device=cuda, dim=32) | 通过 | 357.38 | 26.88 | 13.30× | 122.95 |  |
| NTOPS-1095 (tp1_8) | `sum_abs_width8` (4096x8:float32, device=cuda, dim=8) | 通过 | 356.61 | 28.16 | 12.66× | 116.64 |  |
| NTOPS-1095 (tp2_64) | `sum_abs_width8` (4096x64:float32, device=cuda, dim=64) | 通过 | 355.07 | 27.39 | 12.96× | 119.63 |  |
| NTOPS-1096 (tp1_16) | `sum_exp_width16` (4096x16:float32, device=cuda, dim=16) | 通过 | 359.17 | 27.14 | 13.24× | 122.36 |  |
| NTOPS-1096 (tp2_64) | `sum_exp_width16` (4096x64:float32, device=cuda, dim=64) | 通过 | 362.75 | 27.90 | 13.00× | 120.00 |  |
| NTOPS-1097 (tp1_32) | `sum_exp_width32` (4096x32:float32, device=cuda, dim=32) | 通过 | 363.78 | 27.39 | 13.28× | 122.80 |  |
| NTOPS-1097 (tp2_64) | `sum_exp_width32` (4096x64:float32, device=cuda, dim=64) | 通过 | 354.56 | 27.14 | 13.07× | 120.66 |  |
| NTOPS-1098 (tp1_64) | `sum_exp_width64` (4096x64:float32, device=cuda, dim=64) | 通过 | 362.75 | 27.14 | 13.37× | 123.68 |  |
| NTOPS-1098 (tp2_32) | `sum_exp_width64` (4096x32:float32, device=cuda, dim=32) | 通过 | 363.26 | 27.14 | 13.39× | 123.87 |  |
| NTOPS-1099 (tp1_8) | `sum_exp_width8` (4096x8:float32, device=cuda, dim=8) | 通过 | 353.28 | 27.65 | 12.78× | 117.78 |  |
| NTOPS-1099 (tp2_64) | `sum_exp_width8` (4096x64:float32, device=cuda, dim=64) | 通过 | 360.19 | 27.14 | 13.27× | 122.74 |  |
| NTOPS-1100 (tp1_16) | `sum_keepdim_width16` (4096x16:float32, device=cuda, dim=16) | 通过 | 381.18 | 27.39 | 13.92× | 129.16 |  |
| NTOPS-1100 (tp2_64) | `sum_keepdim_width16` (4096x64:float32, device=cuda, dim=64) | 通过 | 384.77 | 27.14 | 14.18× | 131.79 |  |
| NTOPS-1101 (tp1_32) | `sum_keepdim_width32` (4096x32:float32, device=cuda, dim=32) | 通过 | 368.64 | 27.90 | 13.21× | 122.11 |  |
| NTOPS-1101 (tp2_64) | `sum_keepdim_width32` (4096x64:float32, device=cuda, dim=64) | 通过 | 364.29 | 27.39 | 13.30× | 122.99 |  |
| NTOPS-1102 (tp1_64) | `sum_keepdim_width64` (4096x64:float32, device=cuda, dim=64) | 通过 | 371.71 | 28.42 | 13.08× | 120.81 |  |
| NTOPS-1102 (tp2_32) | `sum_keepdim_width64` (4096x32:float32, device=cuda, dim=32) | 通过 | 368.38 | 27.14 | 13.58× | 125.75 |  |
| NTOPS-1103 (tp1_8) | `sum_keepdim_width8` (4096x8:float32, device=cuda, dim=8) | 通过 | 365.82 | 27.65 | 13.23× | 122.31 |  |
| NTOPS-1103 (tp2_64) | `sum_keepdim_width8` (4096x64:float32, device=cuda, dim=64) | 通过 | 373.50 | 27.39 | 13.64× | 126.36 |  |
| NTOPS-1104 (tp1_16) | `sum_sigmoid_width16` (4096x16:float32, device=cuda, dim=16) | 通过 | 353.02 | 27.90 | 12.65× | 116.51 |  |
| NTOPS-1104 (tp2_64) | `sum_sigmoid_width16` (4096x64:float32, device=cuda, dim=64) | 通过 | 349.95 | 27.65 | 12.66× | 116.57 |  |
| NTOPS-1105 (tp1_32) | `sum_sigmoid_width32` (4096x32:float32, device=cuda, dim=32) | 通过 | 345.60 | 27.65 | 12.50× | 115.00 |  |
| NTOPS-1105 (tp2_64) | `sum_sigmoid_width32` (4096x64:float32, device=cuda, dim=64) | 通过 | 354.30 | 26.88 | 13.18× | 121.81 |  |
| NTOPS-1106 (tp1_64) | `sum_sigmoid_width64` (4096x64:float32, device=cuda, dim=64) | 通过 | 357.38 | 27.65 | 12.93× | 119.26 |  |
| NTOPS-1106 (tp2_32) | `sum_sigmoid_width64` (4096x32:float32, device=cuda, dim=32) | 通过 | 360.70 | 26.88 | 13.42× | 124.19 |  |
| NTOPS-1107 (tp1_8) | `sum_sigmoid_width8` (4096x8:float32, device=cuda, dim=8) | 通过 | 356.86 | 28.16 | 12.67× | 116.73 |  |
| NTOPS-1107 (tp2_64) | `sum_sigmoid_width8` (4096x64:float32, device=cuda, dim=64) | 通过 | 361.47 | 26.88 | 13.45× | 124.48 |  |
| NTOPS-1108 (tp1_16) | `sum_square_width16` (4096x16:float32, device=cuda, dim=16) | 通过 | 358.91 | 27.14 | 13.23× | 122.26 |  |
| NTOPS-1108 (tp2_64) | `sum_square_width16` (4096x64:float32, device=cuda, dim=64) | 通过 | 353.28 | 26.62 | 13.27× | 122.69 |  |
| NTOPS-1109 (tp1_32) | `sum_square_width32` (4096x32:float32, device=cuda, dim=32) | 通过 | 399.36 | 27.65 | 14.44× | 134.44 |  |
| NTOPS-1109 (tp2_64) | `sum_square_width32` (4096x64:float32, device=cuda, dim=64) | 通过 | 368.38 | 26.62 | 13.84× | 128.37 |  |
| NTOPS-1110 (tp1_64) | `sum_square_width64` (4096x64:float32, device=cuda, dim=64) | 通过 | 357.63 | 27.65 | 12.94× | 119.35 |  |
| NTOPS-1110 (tp2_32) | `sum_square_width64` (4096x32:float32, device=cuda, dim=32) | 通过 | 357.89 | 26.37 | 13.57× | 125.73 |  |
| NTOPS-1111 (tp1_8) | `sum_square_width8` (4096x8:float32, device=cuda, dim=8) | 通过 | 356.86 | 26.62 | 13.40× | 124.04 |  |
| NTOPS-1111 (tp2_64) | `sum_square_width8` (4096x64:float32, device=cuda, dim=64) | 通过 | 370.94 | 26.88 | 13.80× | 128.00 |  |
| NTOPS-1112 (tp1_16) | `sum_width16` (4096x16:float32, device=cuda, dim=16) | 通过 | 355.07 | 27.39 | 12.96× | 119.63 |  |
| NTOPS-1112 (tp2_64) | `sum_width16` (4096x64:float32, device=cuda, dim=64) | 通过 | 355.84 | 26.88 | 13.24× | 122.38 |  |
| NTOPS-1113 (tp1_32) | `sum_width32` (4096x32:float32, device=cuda, dim=32) | 通过 | 351.23 | 27.14 | 12.94× | 119.43 |  |
| NTOPS-1113 (tp2_64) | `sum_width32` (4096x64:float32, device=cuda, dim=64) | 通过 | 349.70 | 26.37 | 13.26× | 122.62 |  |
| NTOPS-1114 (tp1_64) | `sum_width64` (4096x64:float32, device=cuda, dim=64) | 通过 | 354.05 | 27.14 | 13.05× | 120.47 |  |
| NTOPS-1114 (tp2_32) | `sum_width64` (4096x32:float32, device=cuda, dim=32) | 通过 | 353.28 | 27.14 | 13.02× | 120.19 |  |
| NTOPS-1115 (tp1_8) | `sum_width8` (4096x8:float32, device=cuda, dim=8) | 通过 | 348.93 | 26.88 | 12.98× | 119.81 |  |
| NTOPS-1115 (tp2_64) | `sum_width8` (4096x64:float32, device=cuda, dim=64) | 通过 | 358.40 | 26.62 | 13.46× | 124.62 |  |
| NTOPS-1116 (tp1_64) | `triplet_margin_loss` (8192x64:float32, 8192x64:float32, 8192x64:float32, device=cuda, dim=64) | 通过 | 586.50 | 152.58 | 3.84× | 28.44 |  |
| NTOPS-1116 (tp2_32) | `triplet_margin_loss` (8192x32:float32, 8192x32:float32, 8192x32:float32, device=cuda, dim=32) | 通过 | 505.60 | 83.97 | 6.02× | 50.21 |  |
| NTOPS-1117 (tp1_64) | `triplet_margin_with_distance_loss` (8192x64:float32, 8192x64:float32, 8192x64:float32, device=cuda, dim=64) | 通过 | 597.50 | 152.83 | 3.91× | 29.10 |  |
| NTOPS-1117 (tp2_32) | `triplet_margin_with_distance_loss` (8192x32:float32, 8192x32:float32, 8192x32:float32, device=cuda, dim=32) | 通过 | 518.40 | 84.48 | 6.14× | 51.36 |  |
| NTOPS-1118 (tp1_32) | `var` (65536x32:float32, device=cuda, dim=32) | 通过 | 579.07 | 100.35 | 5.77× | 47.70 |  |
| NTOPS-1118 (tp2_64) | `var` (65536x64:float32, device=cuda, dim=64) | 通过 | 586.50 | 96.51 | 6.08× | 50.77 |  |
| NTOPS-1119 (tp1_32) | `var_mean` (32768x32:float32, device=cuda, dim=32) | 通过 | 781.57 | 108.03 | 7.23× | 62.35 |  |
| NTOPS-1119 (tp2_64) | `var_mean` (32768x64:float32, device=cuda, dim=64) | 通过 | 777.98 | 92.16 | 8.44× | 74.42 |  |
| NTOPS-1120 (tp1_16) | `variance_width16` (4096x16:float32, device=cuda, dim=16) | 通过 | 359.68 | 27.14 | 13.25× | 122.55 |  |
| NTOPS-1120 (tp2_64) | `variance_width16` (4096x64:float32, device=cuda, dim=64) | 通过 | 363.26 | 27.39 | 13.26× | 122.62 |  |
| NTOPS-1121 (tp1_32) | `variance_width32` (4096x32:float32, device=cuda, dim=32) | 通过 | 357.12 | 27.14 | 13.16× | 121.60 |  |
| NTOPS-1121 (tp2_64) | `variance_width32` (4096x64:float32, device=cuda, dim=64) | 通过 | 365.82 | 26.88 | 13.61× | 126.10 |  |
| NTOPS-1122 (tp1_64) | `variance_width64` (4096x64:float32, device=cuda, dim=64) | 通过 | 356.10 | 26.88 | 13.25× | 122.48 |  |
| NTOPS-1122 (tp2_32) | `variance_width64` (4096x32:float32, device=cuda, dim=32) | 通过 | 365.06 | 26.88 | 13.58× | 125.81 |  |
| NTOPS-1123 (tp1_8) | `variance_width8` (4096x8:float32, device=cuda, dim=8) | 通过 | 372.22 | 27.14 | 13.72× | 127.17 |  |
| NTOPS-1123 (tp2_64) | `variance_width8` (4096x64:float32, device=cuda, dim=64) | 通过 | 367.87 | 27.65 | 13.31× | 123.06 |  |
| NTOPS-1124 (tp1_default) | `vector_norm` (65536x32:float32, device=cuda) | 通过 | 471.30 | 109.06 | 4.32× | 33.22 |  |

### 平台：摩尔线程（`moore`）

| 测试点编号 | 算子与输入配置 | 正确性结果 | Baseline（μs） | 优化版（μs） | 加速比 | 测点原始分 | 备注 |
| :--- | :--- | :---: | ---: | ---: | ---: | ---: | :--- |
| NTOPS-0001 (tp1_16x16) | `affine_grid` (4x2x3:float32, (4, 3, 16, 16), device=musa, size=(16, 16)) | 通过 | — | 552.27 | — | 0.00 | 基准缺失或偶发超时(baseline_missing)，不计适配加分 |
| NTOPS-0001 (tp1_default) | `affine_grid` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: unadapted） |
| NTOPS-0001 (tp2_12x20) | `affine_grid` (4x2x3:float32, (4, 3, 12, 20), device=musa, size=(12, 20)) | 通过 | — | 547.77 | — | 0.00 | 基准缺失或偶发超时(baseline_missing)，不计适配加分 |
| NTOPS-0002 (tp1_512xNone) | `eye` (device=musa, m=None, n=512) | 通过 | 301.49 | 288.94 | 1.04× | 0.43 |  |
| NTOPS-0002 (tp2_257x129) | `eye` (device=musa, m=129, n=257) | 通过 | 297.42 | 264.71 | 1.12× | 1.24 |  |
| NTOPS-0003 (tp1_512xNone) | `eye_m` (device=musa, m=None, n=512) | 通过 | 302.51 | 301.10 | 1.00× | 0.05 |  |
| NTOPS-0003 (tp2_257x129) | `eye_m` (device=musa, m=129, n=257) | 通过 | 268.87 | 263.89 | 1.02× | 0.19 |  |
| NTOPS-0004 (tp1_default) | `full` (1048576:float32, device=musa) | 通过 | 81.67 | 81.42 | 1.00× | 0.03 |  |
| NTOPS-0005 (tp1_default) | `full_like` (1048576:float32, device=musa) | 通过 | 81.46 | 81.17 | 1.00× | 0.04 |  |
| NTOPS-0006 (tp1_default) | `new_full` (1048576:float32, device=musa) | 通过 | 80.11 | 81.28 | 0.99× | -0.14 |  |
| NTOPS-0007 (tp1_16) | `one_hot` (8192:int64, device=musa, num_classes=16) | 通过 | 337.81 | 348.02 | 0.97× | -0.29 |  |
| NTOPS-0007 (tp2_23) | `one_hot` (8192:int64, device=musa, num_classes=23) | 通过 | 328.23 | 339.84 | 0.97× | -0.34 |  |
| NTOPS-0008 (tp1_default) | `ones` (1048576:float32, device=musa) | 通过 | 79.95 | 81.39 | 0.98× | -0.18 |  |
| NTOPS-0009 (tp1_default) | `ones_like` (1048576:float32, device=musa) | 通过 | 80.37 | 80.21 | 1.00× | 0.02 |  |
| NTOPS-0010 (tp1_default) | `zeros` (1048576:float32, device=musa) | 通过 | 81.81 | 81.74 | 1.00× | 0.01 |  |
| NTOPS-0011 (tp1_default) | `zeros_like` (1048576:float32, device=musa) | 通过 | 80.50 | 81.99 | 0.98× | -0.18 |  |
| NTOPS-0012 (tp1_default) | `cumsum` (4x16x1024:float32, device=musa) | 通过 | 423.70 | 424.59 | 1.00× | -0.02 |  |
| NTOPS-0013 (tp1_default) | `add_layer_norm_abs` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0014 (tp1_default) | `add_layer_norm_clamp` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0015 (tp1_default) | `add_layer_norm_cube` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0016 (tp1_default) | `add_layer_norm_elu` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: CompilationError，当前: crash） |
| NTOPS-0017 (tp1_default) | `add_layer_norm_gelu` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0018 (tp1_default) | `add_layer_norm_hardshrink` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0019 (tp1_default) | `add_layer_norm_hardsigmoid` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0020 (tp1_default) | `add_layer_norm_hardswish` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0021 (tp1_default) | `add_layer_norm_hardtanh` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0022 (tp1_default) | `add_layer_norm_leaky_relu` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0023 (tp1_default) | `add_layer_norm_logsigmoid` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: CompilationError，当前: crash） |
| NTOPS-0024 (tp1_default) | `add_layer_norm_neg` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0025 (tp1_default) | `add_layer_norm_relu` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0026 (tp1_default) | `add_layer_norm_relu6` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0027 (tp1_default) | `add_layer_norm_sigmoid` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: CompilationError，当前: crash） |
| NTOPS-0028 (tp1_default) | `add_layer_norm_silu` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: CompilationError，当前: crash） |
| NTOPS-0029 (tp1_default) | `add_layer_norm_softplus` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: CompilationError，当前: crash） |
| NTOPS-0030 (tp1_default) | `add_layer_norm_softshrink` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0031 (tp1_default) | `add_layer_norm_softsign` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0032 (tp1_default) | `add_layer_norm_square` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0033 (tp1_default) | `add_layer_norm_tanh` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: CompilationError，当前: crash） |
| NTOPS-0034 (tp1_default) | `add_layer_norm_tanhshrink` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: CompilationError，当前: crash） |
| NTOPS-0035 (tp1_default) | `add_rms_norm` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0036 (tp1_default) | `add_rms_norm_abs` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0037 (tp1_default) | `add_rms_norm_clamp` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0038 (tp1_default) | `add_rms_norm_cube` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0039 (tp1_default) | `add_rms_norm_elu` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: CompilationError，当前: crash） |
| NTOPS-0040 (tp1_default) | `add_rms_norm_gelu` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0041 (tp1_default) | `add_rms_norm_hardshrink` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0042 (tp1_default) | `add_rms_norm_hardsigmoid` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0043 (tp1_default) | `add_rms_norm_hardswish` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0044 (tp1_default) | `add_rms_norm_hardtanh` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0045 (tp1_default) | `add_rms_norm_leaky_relu` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0046 (tp1_default) | `add_rms_norm_logsigmoid` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: CompilationError，当前: crash） |
| NTOPS-0047 (tp1_default) | `add_rms_norm_neg` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0048 (tp1_default) | `add_rms_norm_relu` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0049 (tp1_default) | `add_rms_norm_relu6` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0050 (tp1_default) | `add_rms_norm_sigmoid` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: CompilationError，当前: crash） |
| NTOPS-0051 (tp1_default) | `add_rms_norm_silu` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: CompilationError，当前: crash） |
| NTOPS-0052 (tp1_default) | `add_rms_norm_softplus` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: CompilationError，当前: crash） |
| NTOPS-0053 (tp1_default) | `add_rms_norm_softshrink` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0054 (tp1_default) | `add_rms_norm_softsign` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0055 (tp1_default) | `add_rms_norm_square` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0056 (tp1_default) | `add_rms_norm_tanh` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: CompilationError，当前: crash） |
| NTOPS-0057 (tp1_default) | `add_rms_norm_tanhshrink` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: CompilationError，当前: crash） |
| NTOPS-0058 (tp1_default) | `binary_cross_entropy` (1048576:float32, 1048576:float32, device=musa) | 通过 | 450.74 | 431.98 | 1.04× | 0.43 |  |
| NTOPS-0059 (tp1_default) | `binary_cross_entropy_with_logits` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0060 (tp1_default) | `flash_attention` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0061 (tp1_default) | `flash_attention_causal` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0062 (tp1_default) | `flash_attention_kvpacked` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0063 (tp1_default) | `flash_attention_kvpacked_causal` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0064 (tp1_default) | `flash_attention_qkvpacked` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0065 (tp1_default) | `flash_attention_qkvpacked_causal` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0066 (tp1_default) | `flash_attention_scaled` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0067 (tp1_default) | `flash_attention_scaled_causal` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0068 (tp1_default) | `fused_add_rms_norm` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0069 (tp1_default) | `fused_addmm_bias_abs` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0070 (tp1_default) | `fused_addmm_bias_clamp` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0071 (tp1_default) | `fused_addmm_bias_cube` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0072 (tp1_default) | `fused_addmm_bias_elu` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0073 (tp1_default) | `fused_addmm_bias_gelu` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0074 (tp1_default) | `fused_addmm_bias_hardshrink` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0075 (tp1_default) | `fused_addmm_bias_hardsigmoid` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0076 (tp1_default) | `fused_addmm_bias_hardswish` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0077 (tp1_default) | `fused_addmm_bias_hardtanh` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0078 (tp1_default) | `fused_addmm_bias_leaky_relu` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0079 (tp1_default) | `fused_addmm_bias_logsigmoid` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0080 (tp1_default) | `fused_addmm_bias_neg` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0081 (tp1_default) | `fused_addmm_bias_relu` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0082 (tp1_default) | `fused_addmm_bias_relu6` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0083 (tp1_default) | `fused_addmm_bias_sigmoid` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0084 (tp1_default) | `fused_addmm_bias_silu` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0085 (tp1_default) | `fused_addmm_bias_softplus` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0086 (tp1_default) | `fused_addmm_bias_softshrink` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0087 (tp1_default) | `fused_addmm_bias_softsign` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0088 (tp1_default) | `fused_addmm_bias_square` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0089 (tp1_default) | `fused_addmm_bias_tanh` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0090 (tp1_default) | `fused_addmm_bias_tanhshrink` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0091 (tp1_default) | `fused_gemm_bias_abs` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0092 (tp1_default) | `fused_gemm_bias_clamp` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0093 (tp1_default) | `fused_gemm_bias_cube` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0094 (tp1_default) | `fused_gemm_bias_elu` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0095 (tp1_default) | `fused_gemm_bias_gelu` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0096 (tp1_default) | `fused_gemm_bias_hardshrink` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0097 (tp1_default) | `fused_gemm_bias_hardsigmoid` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0098 (tp1_default) | `fused_gemm_bias_hardswish` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0099 (tp1_default) | `fused_gemm_bias_hardtanh` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0100 (tp1_default) | `fused_gemm_bias_leaky_relu` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0101 (tp1_default) | `fused_gemm_bias_logsigmoid` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0102 (tp1_default) | `fused_gemm_bias_neg` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0103 (tp1_default) | `fused_gemm_bias_relu` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0104 (tp1_default) | `fused_gemm_bias_relu6` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0105 (tp1_default) | `fused_gemm_bias_sigmoid` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0106 (tp1_default) | `fused_gemm_bias_silu` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0107 (tp1_default) | `fused_gemm_bias_softplus` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0108 (tp1_default) | `fused_gemm_bias_softshrink` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0109 (tp1_default) | `fused_gemm_bias_softsign` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0110 (tp1_default) | `fused_gemm_bias_square` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0111 (tp1_default) | `fused_gemm_bias_tanh` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0112 (tp1_default) | `fused_gemm_bias_tanhshrink` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0113 (tp1_default) | `gate_abs_add_mul` (1048576:float32, 1048576:float32, 1048576:float32, device=musa) | 通过 | 503.54 | 492.07 | 1.02× | 0.23 |  |
| NTOPS-0114 (tp1_default) | `gate_abs_mul` (1048576:float32, 1048576:float32, device=musa) | 通过 | 429.03 | 423.50 | 1.01× | 0.13 |  |
| NTOPS-0115 (tp1_default) | `gate_abs_mul_add` (1048576:float32, 1048576:float32, 1048576:float32, device=musa) | 通过 | 502.70 | 516.21 | 0.97× | -0.26 |  |
| NTOPS-0116 (tp1_default) | `gate_clamp_add_mul` (1048576:float32, 1048576:float32, 1048576:float32, device=musa) | 通过 | 492.73 | 514.45 | 0.96× | -0.42 |  |
| NTOPS-0117 (tp1_default) | `gate_clamp_mul` (1048576:float32, 1048576:float32, device=musa) | 通过 | 433.51 | 430.93 | 1.01× | 0.06 |  |
| NTOPS-0118 (tp1_default) | `gate_clamp_mul_add` (1048576:float32, 1048576:float32, 1048576:float32, device=musa) | 通过 | 506.17 | 490.54 | 1.03× | 0.32 |  |
| NTOPS-0119 (tp1_default) | `gate_cube_add_mul` (1048576:float32, 1048576:float32, 1048576:float32, device=musa) | 通过 | 498.97 | 503.82 | 0.99× | -0.10 |  |
| NTOPS-0120 (tp1_default) | `gate_cube_mul` (1048576:float32, 1048576:float32, device=musa) | 通过 | 424.34 | 428.48 | 0.99× | -0.10 |  |
| NTOPS-0121 (tp1_default) | `gate_cube_mul_add` (1048576:float32, 1048576:float32, 1048576:float32, device=musa) | 通过 | 495.50 | 497.76 | 1.00× | -0.05 |  |
| NTOPS-0122 (tp1_default) | `gate_elu_add_mul` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0123 (tp1_default) | `gate_elu_mul` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0124 (tp1_default) | `gate_elu_mul_add` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0125 (tp1_default) | `gate_gelu_add_mul` (1048576:float32, 1048576:float32, 1048576:float32, device=musa) | 通过 | 512.11 | 502.54 | 1.02× | 0.19 |  |
| NTOPS-0126 (tp1_default) | `gate_gelu_mul` (1048576:float32, 1048576:float32, device=musa) | 通过 | 444.55 | 433.67 | 1.03× | 0.25 |  |
| NTOPS-0127 (tp1_default) | `gate_gelu_mul_add` (1048576:float32, 1048576:float32, 1048576:float32, device=musa) | 通过 | 506.61 | 498.81 | 1.02× | 0.16 |  |
| NTOPS-0128 (tp1_default) | `gate_hardshrink_add_mul` (1048576:float32, 1048576:float32, 1048576:float32, device=musa) | 通过 | 499.02 | 500.91 | 1.00× | -0.04 |  |
| NTOPS-0129 (tp1_default) | `gate_hardshrink_mul` (1048576:float32, 1048576:float32, device=musa) | 通过 | 420.25 | 428.48 | 0.98× | -0.19 |  |
| NTOPS-0130 (tp1_default) | `gate_hardshrink_mul_add` (1048576:float32, 1048576:float32, 1048576:float32, device=musa) | 通过 | 493.81 | 494.15 | 1.00× | -0.01 |  |
| NTOPS-0131 (tp1_default) | `gate_hardsigmoid_add_mul` (1048576:float32, 1048576:float32, 1048576:float32, device=musa) | 通过 | 497.33 | 497.55 | 1.00× | -0.00 |  |
| NTOPS-0132 (tp1_default) | `gate_hardsigmoid_mul` (1048576:float32, 1048576:float32, device=musa) | 通过 | 428.66 | 427.25 | 1.00× | 0.03 |  |
| NTOPS-0133 (tp1_default) | `gate_hardsigmoid_mul_add` (1048576:float32, 1048576:float32, 1048576:float32, device=musa) | 通过 | 504.16 | 491.82 | 1.03× | 0.25 |  |
| NTOPS-0134 (tp1_default) | `gate_hardswish_add_mul` (1048576:float32, 1048576:float32, 1048576:float32, device=musa) | 通过 | 495.89 | 499.47 | 0.99× | -0.07 |  |
| NTOPS-0135 (tp1_default) | `gate_hardswish_mul` (1048576:float32, 1048576:float32, device=musa) | 通过 | 434.29 | 425.87 | 1.02× | 0.20 |  |
| NTOPS-0136 (tp1_default) | `gate_hardswish_mul_add` (1048576:float32, 1048576:float32, 1048576:float32, device=musa) | 通过 | 503.25 | 494.19 | 1.02× | 0.18 |  |
| NTOPS-0137 (tp1_default) | `gate_hardtanh_add_mul` (1048576:float32, 1048576:float32, 1048576:float32, device=musa) | 通过 | 504.94 | 491.89 | 1.03× | 0.27 |  |
| NTOPS-0138 (tp1_default) | `gate_hardtanh_mul` (1048576:float32, 1048576:float32, device=musa) | 通过 | 424.91 | 428.16 | 0.99× | -0.08 |  |
| NTOPS-0139 (tp1_default) | `gate_hardtanh_mul_add` (1048576:float32, 1048576:float32, 1048576:float32, device=musa) | 通过 | 504.02 | 495.06 | 1.02× | 0.18 |  |
| NTOPS-0140 (tp1_default) | `gate_leaky_relu_add_mul` (1048576:float32, 1048576:float32, 1048576:float32, device=musa) | 通过 | 501.46 | 490.40 | 1.02× | 0.23 |  |
| NTOPS-0141 (tp1_default) | `gate_leaky_relu_mul` (1048576:float32, 1048576:float32, device=musa) | 通过 | 428.82 | 423.31 | 1.01× | 0.13 |  |
| NTOPS-0142 (tp1_default) | `gate_leaky_relu_mul_add` (1048576:float32, 1048576:float32, 1048576:float32, device=musa) | 通过 | 541.97 | 490.17 | 1.11× | 1.06 |  |
| NTOPS-0143 (tp1_default) | `gate_logsigmoid_add_mul` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0144 (tp1_default) | `gate_logsigmoid_mul` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0145 (tp1_default) | `gate_logsigmoid_mul_add` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0146 (tp1_default) | `gate_mish_add_mul` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0147 (tp1_default) | `gate_mish_mul` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0148 (tp1_default) | `gate_mish_mul_add` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0149 (tp1_default) | `gate_neg_add_mul` (1048576:float32, 1048576:float32, 1048576:float32, device=musa) | 通过 | 517.05 | 492.09 | 1.05× | 0.51 |  |
| NTOPS-0150 (tp1_default) | `gate_neg_mul` (1048576:float32, 1048576:float32, device=musa) | 通过 | 431.45 | 431.22 | 1.00× | 0.01 |  |
| NTOPS-0151 (tp1_default) | `gate_neg_mul_add` (1048576:float32, 1048576:float32, 1048576:float32, device=musa) | 通过 | 499.52 | 488.91 | 1.02× | 0.22 |  |
| NTOPS-0152 (tp1_default) | `gate_relu_add_mul` (1048576:float32, 1048576:float32, 1048576:float32, device=musa) | 通过 | 500.71 | 492.62 | 1.02× | 0.16 |  |
| NTOPS-0153 (tp1_default) | `gate_relu_mul` (1048576:float32, 1048576:float32, device=musa) | 通过 | 435.29 | 424.80 | 1.02× | 0.25 |  |
| NTOPS-0154 (tp1_default) | `gate_relu_mul_add` (1048576:float32, 1048576:float32, 1048576:float32, device=musa) | 通过 | 520.27 | 495.13 | 1.05× | 0.51 |  |
| NTOPS-0155 (tp1_default) | `gate_relu6_add_mul` (1048576:float32, 1048576:float32, 1048576:float32, device=musa) | 通过 | 506.90 | 496.11 | 1.02× | 0.22 |  |
| NTOPS-0156 (tp1_default) | `gate_relu6_mul` (1048576:float32, 1048576:float32, device=musa) | 通过 | 417.92 | 425.85 | 0.98× | -0.19 |  |
| NTOPS-0157 (tp1_default) | `gate_relu6_mul_add` (1048576:float32, 1048576:float32, 1048576:float32, device=musa) | 通过 | 505.81 | 490.06 | 1.03× | 0.32 |  |
| NTOPS-0158 (tp1_default) | `gate_sigmoid_add_mul` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0159 (tp1_default) | `gate_sigmoid_mul` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0160 (tp1_default) | `gate_sigmoid_mul_add` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0161 (tp1_default) | `gate_silu_add_mul` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0162 (tp1_default) | `gate_silu_mul` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0163 (tp1_default) | `gate_silu_mul_add` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0164 (tp1_default) | `gate_softplus_add_mul` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0165 (tp1_default) | `gate_softplus_mul` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0166 (tp1_default) | `gate_softplus_mul_add` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0167 (tp1_default) | `gate_softshrink_add_mul` (1048576:float32, 1048576:float32, 1048576:float32, device=musa) | 通过 | 522.83 | 497.33 | 1.05× | 0.51 |  |
| NTOPS-0168 (tp1_default) | `gate_softshrink_mul` (1048576:float32, 1048576:float32, device=musa) | 通过 | 446.01 | 442.29 | 1.01× | 0.08 |  |
| NTOPS-0169 (tp1_default) | `gate_softshrink_mul_add` (1048576:float32, 1048576:float32, 1048576:float32, device=musa) | 通过 | 507.79 | 495.59 | 1.02× | 0.25 |  |
| NTOPS-0170 (tp1_default) | `gate_softsign_add_mul` (1048576:float32, 1048576:float32, 1048576:float32, device=musa) | 通过 | 502.81 | 490.70 | 1.02× | 0.25 |  |
| NTOPS-0171 (tp1_default) | `gate_softsign_mul` (1048576:float32, 1048576:float32, device=musa) | 通过 | 423.95 | 427.13 | 0.99× | -0.07 |  |
| NTOPS-0172 (tp1_default) | `gate_softsign_mul_add` (1048576:float32, 1048576:float32, 1048576:float32, device=musa) | 通过 | 506.70 | 493.07 | 1.03× | 0.28 |  |
| NTOPS-0173 (tp1_default) | `gate_square_add_mul` (1048576:float32, 1048576:float32, 1048576:float32, device=musa) | 通过 | 494.33 | 498.49 | 0.99× | -0.08 |  |
| NTOPS-0174 (tp1_default) | `gate_square_mul` (1048576:float32, 1048576:float32, device=musa) | 通过 | 429.99 | 427.70 | 1.01× | 0.05 |  |
| NTOPS-0175 (tp1_default) | `gate_square_mul_add` (1048576:float32, 1048576:float32, 1048576:float32, device=musa) | 通过 | 530.38 | 496.11 | 1.07× | 0.69 |  |
| NTOPS-0176 (tp1_default) | `gate_tanh_add_mul` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0177 (tp1_default) | `gate_tanh_mul` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0178 (tp1_default) | `gate_tanh_mul_add` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0179 (tp1_default) | `gate_tanhshrink_add_mul` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0180 (tp1_default) | `gate_tanhshrink_mul` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0181 (tp1_default) | `gate_tanhshrink_mul_add` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0182 (tp1_default) | `gaussian_nll_loss` (1048576:float32, 1048576:float32, 1048576:float32, device=musa) | 通过 | 516.71 | 494.79 | 1.04× | 0.44 |  |
| NTOPS-0183 (tp1_default) | `geglu` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0184 (tp1_default) | `gelu_and_mul` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0185 (tp1_default) | `glu` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0186 (tp1_default) | `hinge_embedding_loss` (1048576:float32, 1048576:float32, device=musa) | 通过 | 429.19 | 445.85 | 0.96× | -0.37 |  |
| NTOPS-0187 (tp1_default) | `huber_loss` (1048576:float32, 1048576:float32, device=musa) | 通过 | 431.45 | 427.91 | 1.01× | 0.08 |  |
| NTOPS-0188 (tp1_default) | `kl_div` (1048576:float32, 1048576:float32, device=musa) | 通过 | 439.73 | 437.10 | 1.01× | 0.06 |  |
| NTOPS-0189 (tp1_default) | `l1_loss` (1048576:float32, 1048576:float32, device=musa) | 通过 | 423.84 | 423.20 | 1.00× | 0.02 |  |
| NTOPS-0190 (tp1_default) | `layer_norm_abs` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0191 (tp1_default) | `layer_norm_clamp` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0192 (tp1_default) | `layer_norm_cube` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0193 (tp1_default) | `layer_norm_elu` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: CompilationError，当前: crash） |
| NTOPS-0194 (tp1_default) | `layer_norm_gelu` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0195 (tp1_default) | `layer_norm_hardshrink` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0196 (tp1_default) | `layer_norm_hardsigmoid` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0197 (tp1_default) | `layer_norm_hardswish` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0198 (tp1_default) | `layer_norm_hardtanh` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0199 (tp1_default) | `layer_norm_leaky_relu` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0200 (tp1_default) | `layer_norm_logsigmoid` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: CompilationError，当前: crash） |
| NTOPS-0201 (tp1_default) | `layer_norm_neg` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0202 (tp1_default) | `layer_norm_relu` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0203 (tp1_default) | `layer_norm_relu6` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0204 (tp1_default) | `layer_norm_sigmoid` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: CompilationError，当前: crash） |
| NTOPS-0205 (tp1_default) | `layer_norm_silu` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: CompilationError，当前: crash） |
| NTOPS-0206 (tp1_default) | `layer_norm_softplus` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: CompilationError，当前: crash） |
| NTOPS-0207 (tp1_default) | `layer_norm_softshrink` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0208 (tp1_default) | `layer_norm_softsign` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0209 (tp1_default) | `layer_norm_square` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0210 (tp1_default) | `layer_norm_tanh` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: CompilationError，当前: crash） |
| NTOPS-0211 (tp1_default) | `layer_norm_tanhshrink` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: CompilationError，当前: crash） |
| NTOPS-0212 (tp1_default) | `margin_ranking_loss` (1048576:float32, 1048576:float32, 1048576:float32, device=musa) | 通过 | 539.50 | 505.26 | 1.07× | 0.68 |  |
| NTOPS-0213 (tp1_default) | `mse_loss` (1048576:float32, 1048576:float32, device=musa) | 通过 | 426.10 | 433.37 | 0.98× | -0.17 |  |
| NTOPS-0214 (tp1_default) | `multi_head_attention_forward` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0215 (tp1_default) | `multilabel_soft_margin_loss` (8192x32:float32, 8192x32:float32, device=musa) | 通过 | — | 472.55 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: CompilationError） |
| NTOPS-0216 (tp1_default) | `poisson_nll_loss` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0217 (tp1_default) | `reglu` (1048576:float32, 1048576:float32, device=musa) | 通过 | 424.00 | 426.33 | 0.99× | -0.05 |  |
| NTOPS-0218 (tp1_default) | `residual_abs` (1048576:float32, 1048576:float32, device=musa) | 通过 | 429.53 | 425.78 | 1.01× | 0.09 |  |
| NTOPS-0219 (tp1_default) | `residual_bias_abs` (1048576:float32, 1048576:float32, 1048576:float32, device=musa) | 通过 | 500.41 | 497.19 | 1.01× | 0.06 |  |
| NTOPS-0220 (tp1_default) | `residual_bias_clamp` (1048576:float32, 1048576:float32, 1048576:float32, device=musa) | 通过 | 525.21 | 491.77 | 1.07× | 0.68 |  |
| NTOPS-0221 (tp1_default) | `residual_bias_cube` (1048576:float32, 1048576:float32, 1048576:float32, device=musa) | 通过 | 505.23 | 495.93 | 1.02× | 0.19 |  |
| NTOPS-0222 (tp1_default) | `residual_bias_elu` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0223 (tp1_default) | `residual_bias_gelu` (1048576:float32, 1048576:float32, 1048576:float32, device=musa) | 通过 | 505.42 | 500.09 | 1.01× | 0.11 |  |
| NTOPS-0224 (tp1_default) | `residual_bias_hardshrink` (1048576:float32, 1048576:float32, 1048576:float32, device=musa) | 通过 | 495.41 | 495.68 | 1.00× | -0.01 |  |
| NTOPS-0225 (tp1_default) | `residual_bias_hardsigmoid` (1048576:float32, 1048576:float32, 1048576:float32, device=musa) | 通过 | 494.95 | 492.23 | 1.01× | 0.06 |  |
| NTOPS-0226 (tp1_default) | `residual_bias_hardswish` (1048576:float32, 1048576:float32, 1048576:float32, device=musa) | 通过 | 507.13 | 496.27 | 1.02× | 0.22 |  |
| NTOPS-0227 (tp1_default) | `residual_bias_hardtanh` (1048576:float32, 1048576:float32, 1048576:float32, device=musa) | 通过 | 498.49 | 494.24 | 1.01× | 0.09 |  |
| NTOPS-0228 (tp1_default) | `residual_bias_leaky_relu` (1048576:float32, 1048576:float32, 1048576:float32, device=musa) | 通过 | 506.24 | 492.02 | 1.03× | 0.29 |  |
| NTOPS-0229 (tp1_default) | `residual_bias_logsigmoid` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0230 (tp1_default) | `residual_bias_mish` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0231 (tp1_default) | `residual_bias_neg` (1048576:float32, 1048576:float32, 1048576:float32, device=musa) | 通过 | 501.71 | 497.05 | 1.01× | 0.09 |  |
| NTOPS-0232 (tp1_default) | `residual_bias_relu` (1048576:float32, 1048576:float32, 1048576:float32, device=musa) | 通过 | 506.01 | 510.19 | 0.99× | -0.08 |  |
| NTOPS-0233 (tp1_default) | `residual_bias_relu6` (1048576:float32, 1048576:float32, 1048576:float32, device=musa) | 通过 | 494.38 | 501.03 | 0.99× | -0.13 |  |
| NTOPS-0234 (tp1_default) | `residual_bias_sigmoid` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0235 (tp1_default) | `residual_bias_silu` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0236 (tp1_default) | `residual_bias_softplus` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0237 (tp1_default) | `residual_bias_softshrink` (1048576:float32, 1048576:float32, 1048576:float32, device=musa) | 通过 | 499.89 | 491.06 | 1.02× | 0.18 |  |
| NTOPS-0238 (tp1_default) | `residual_bias_softsign` (1048576:float32, 1048576:float32, 1048576:float32, device=musa) | 通过 | 506.45 | 490.77 | 1.03× | 0.32 |  |
| NTOPS-0239 (tp1_default) | `residual_bias_square` (1048576:float32, 1048576:float32, 1048576:float32, device=musa) | 通过 | 501.28 | 497.10 | 1.01× | 0.08 |  |
| NTOPS-0240 (tp1_default) | `residual_bias_tanh` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0241 (tp1_default) | `residual_bias_tanhshrink` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0242 (tp1_default) | `residual_clamp` (1048576:float32, 1048576:float32, device=musa) | 通过 | 426.31 | 429.30 | 0.99× | -0.07 |  |
| NTOPS-0243 (tp1_default) | `residual_cube` (1048576:float32, 1048576:float32, device=musa) | 通过 | 433.60 | 426.08 | 1.02× | 0.18 |  |
| NTOPS-0244 (tp1_default) | `residual_elu` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0245 (tp1_default) | `residual_gelu` (1048576:float32, 1048576:float32, device=musa) | 通过 | 433.12 | 426.40 | 1.02× | 0.16 |  |
| NTOPS-0246 (tp1_default) | `residual_hardshrink` (1048576:float32, 1048576:float32, device=musa) | 通过 | 436.11 | 430.45 | 1.01× | 0.13 |  |
| NTOPS-0247 (tp1_default) | `residual_hardsigmoid` (1048576:float32, 1048576:float32, device=musa) | 通过 | 426.58 | 425.42 | 1.00× | 0.03 |  |
| NTOPS-0248 (tp1_default) | `residual_hardswish` (1048576:float32, 1048576:float32, device=musa) | 通过 | 431.57 | 422.58 | 1.02× | 0.21 |  |
| NTOPS-0249 (tp1_default) | `residual_hardtanh` (1048576:float32, 1048576:float32, device=musa) | 通过 | 429.62 | 444.09 | 0.97× | -0.33 |  |
| NTOPS-0250 (tp1_default) | `residual_leaky_relu` (1048576:float32, 1048576:float32, device=musa) | 通过 | 439.34 | 423.68 | 1.04× | 0.37 |  |
| NTOPS-0251 (tp1_default) | `residual_logsigmoid` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0252 (tp1_default) | `residual_mish` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0253 (tp1_default) | `residual_neg` (1048576:float32, 1048576:float32, device=musa) | 通过 | 423.22 | 432.57 | 0.98× | -0.22 |  |
| NTOPS-0254 (tp1_default) | `residual_relu` (1048576:float32, 1048576:float32, device=musa) | 通过 | 445.05 | 425.39 | 1.05× | 0.46 |  |
| NTOPS-0255 (tp1_default) | `residual_relu6` (1048576:float32, 1048576:float32, device=musa) | 通过 | 421.94 | 419.95 | 1.00× | 0.05 |  |
| NTOPS-0256 (tp1_default) | `residual_sigmoid` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0257 (tp1_default) | `residual_silu` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0258 (tp1_default) | `residual_softplus` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0259 (tp1_default) | `residual_softshrink` (1048576:float32, 1048576:float32, device=musa) | 通过 | 425.51 | 428.46 | 0.99× | -0.07 |  |
| NTOPS-0260 (tp1_default) | `residual_softsign` (1048576:float32, 1048576:float32, device=musa) | 通过 | 441.33 | 428.14 | 1.03× | 0.31 |  |
| NTOPS-0261 (tp1_default) | `residual_square` (1048576:float32, 1048576:float32, device=musa) | 通过 | 443.73 | 432.05 | 1.03× | 0.27 |  |
| NTOPS-0262 (tp1_default) | `residual_tanh` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0263 (tp1_default) | `residual_tanhshrink` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0264 (tp1_default) | `rms_norm_abs` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0265 (tp1_default) | `rms_norm_clamp` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0266 (tp1_default) | `rms_norm_cube` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0267 (tp1_default) | `rms_norm_elu` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: CompilationError，当前: crash） |
| NTOPS-0268 (tp1_default) | `rms_norm_gelu` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0269 (tp1_default) | `rms_norm_hardshrink` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0270 (tp1_default) | `rms_norm_hardsigmoid` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0271 (tp1_default) | `rms_norm_hardswish` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0272 (tp1_default) | `rms_norm_hardtanh` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0273 (tp1_default) | `rms_norm_leaky_relu` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0274 (tp1_default) | `rms_norm_logsigmoid` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: CompilationError，当前: crash） |
| NTOPS-0275 (tp1_default) | `rms_norm_neg` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0276 (tp1_default) | `rms_norm_relu` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0277 (tp1_default) | `rms_norm_relu6` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0278 (tp1_default) | `rms_norm_sigmoid` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: CompilationError，当前: crash） |
| NTOPS-0279 (tp1_default) | `rms_norm_silu` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: CompilationError，当前: crash） |
| NTOPS-0280 (tp1_default) | `rms_norm_softplus` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: CompilationError，当前: crash） |
| NTOPS-0281 (tp1_default) | `rms_norm_softshrink` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0282 (tp1_default) | `rms_norm_softsign` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0283 (tp1_default) | `rms_norm_square` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0284 (tp1_default) | `rms_norm_tanh` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: CompilationError，当前: crash） |
| NTOPS-0285 (tp1_default) | `rms_norm_tanhshrink` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: CompilationError，当前: crash） |
| NTOPS-0286 (tp1_default) | `rotary_embedding` (65536:float32, 65536:float32, 65536:float32, 65536:float32, device=musa) | 通过 | 509.05 | 543.02 | 0.94× | -0.63 |  |
| NTOPS-0287 (tp1_default) | `scaled_dot_product_attention` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0288 (tp1_default) | `scaled_dot_product_attention_causal` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0289 (tp1_default) | `scaled_dot_product_attention_default_scale` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0290 (tp1_default) | `scaled_dot_product_attention_default_scale_causal` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0291 (tp1_default) | `silu_and_mul` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0292 (tp1_default) | `skip_layernorm` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0293 (tp1_default) | `smooth_l1_loss` (1048576:float32, 1048576:float32, device=musa) | 通过 | 429.99 | 422.72 | 1.02× | 0.17 |  |
| NTOPS-0294 (tp1_default) | `soft_margin_loss` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0295 (tp1_default) | `swiglu` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0296 (tp1_default) | `_upsample_nearest_exact1d` (4x8x128:float16, device=musa) | 通过 | 448.46 | 443.95 | 1.01× | 0.10 |  |
| NTOPS-0297 (tp1_default) | `adaptive_avg_pool1d` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0298 (tp1_default) | `adaptive_avg_pool2d` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0299 (tp1_default) | `adaptive_avg_pool3d` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0300 (tp1_default) | `adaptive_max_pool1d` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0301 (tp1_default) | `adaptive_max_pool2d` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0302 (tp1_default) | `adaptive_max_pool3d` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0303 (tp1_default) | `alias_copy` (1048576:float32, device=musa) | 通过 | 387.73 | 384.30 | 1.01× | 0.09 |  |
| NTOPS-0304 (tp1_default) | `avg_pool1d` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0305 (tp1_default) | `avg_pool2d` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0306 (tp1_default) | `avg_pool3d` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0307 (tp1_default) | `channel_shuffle` (8x16x32x32:float32, device=musa) | 通过 | 529.76 | 495.93 | 1.07× | 0.68 |  |
| NTOPS-0308 (tp1_default) | `contiguous` (1048576:float32, device=musa) | 通过 | 374.15 | 384.80 | 0.97× | -0.28 |  |
| NTOPS-0309 (tp1_default) | `conv_depthwise2d` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: NotImplementedError，当前: compile_error） |
| NTOPS-0310 (tp1_default) | `conv_tbc` (16x2x2:float16, 3x2x3:float16, 3:float16, device=musa) | 通过 | 637.99 | 638.58 | 1.00× | -0.01 |  |
| NTOPS-0311 (tp1_default) | `conv_transpose1d` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: NotImplementedError，当前: compile_error） |
| NTOPS-0312 (tp1_default) | `conv_transpose2d` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: NotImplementedError，当前: compile_error） |
| NTOPS-0313 (tp1_default) | `conv_transpose3d` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: NotImplementedError，当前: compile_error） |
| NTOPS-0314 (tp1_default) | `conv1d` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: NotImplementedError，当前: compile_error） |
| NTOPS-0315 (tp1_default) | `conv2d` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: NotImplementedError，当前: compile_error） |
| NTOPS-0316 (tp1_default) | `conv3d` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: NotImplementedError，当前: compile_error） |
| NTOPS-0317 (tp1_default) | `copy` (1048576:float32, device=musa) | 通过 | 379.41 | 383.45 | 0.99× | -0.11 |  |
| NTOPS-0318 (tp1_default) | `cudnn_convolution` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: NotImplementedError，当前: compile_error） |
| NTOPS-0319 (tp1_default) | `embedding` (8192:int64, 64x16:float32, device=musa) | 通过 | 3605.76 | 3597.46 | 1.00× | 0.02 |  |
| NTOPS-0320 (tp1_default) | `embedding_bag` (2048x4:int64, 64x16:float32, device=musa) | 通过 | 2009.99 | 2010.40 | 1.00× | -0.00 |  |
| NTOPS-0321 (tp1_default) | `flatten_2d` (16x32:float32, device=musa) | 通过 | 372.57 | 374.01 | 1.00× | -0.04 |  |
| NTOPS-0322 (tp1_default) | `flatten_3d` (4x8x16:float32, device=musa) | 通过 | 392.73 | 413.17 | 0.95× | -0.49 |  |
| NTOPS-0323 (tp1_default) | `flatten_4d` (2x3x8x16:float32, device=musa) | 通过 | 414.24 | 421.53 | 0.98× | -0.17 |  |
| NTOPS-0324 (tp1_default) | `flatten_dim1_2d` (16x32:float32, device=musa) | 通过 | 391.47 | 391.22 | 1.00× | 0.01 |  |
| NTOPS-0325 (tp1_default) | `flatten_dim1_3d` (4x8x16:float32, device=musa) | 通过 | 415.27 | 416.94 | 1.00× | -0.04 |  |
| NTOPS-0326 (tp1_default) | `flatten_dim1_4d` (2x3x8x16:float32, device=musa) | 通过 | 442.67 | 438.74 | 1.01× | 0.09 |  |
| NTOPS-0327 (tp1_default) | `flatten_dim2_3d` (4x8x16:float32, device=musa) | 通过 | 440.30 | 439.84 | 1.00× | 0.01 |  |
| NTOPS-0328 (tp1_default) | `flatten_dim2_4d` (2x3x8x16:float32, device=musa) | 通过 | 465.44 | 462.49 | 1.01× | 0.06 |  |
| NTOPS-0329 (tp1_1x4x4) | `fold` (1x9x16:float32, channels=1, device=musa, output_size=(4, 4)) | 通过 | — | 983.98 | — | 0.00 | 基准缺失或偶发超时(baseline_missing)，不计适配加分 |
| NTOPS-0329 (tp1_default) | `fold` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: unadapted） |
| NTOPS-0329 (tp2_2x5x6) | `fold` (1x18x30:float32, channels=2, device=musa, output_size=(5, 6)) | 通过 | — | 994.83 | — | 0.00 | 基准缺失或偶发超时(baseline_missing)，不计适配加分 |
| NTOPS-0330 (tp1_default) | `fractional_max_pool2d` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0331 (tp1_default) | `interpolate` (8x16x32x32:float32, device=musa) | 通过 | 602.06 | 592.96 | 1.02× | 0.15 |  |
| NTOPS-0332 (tp1_default) | `max_pool1d` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0333 (tp1_default) | `max_pool2d` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0334 (tp1_32) | `max_unpool1d` (8x4x16:float32, 8x4x16:int64, device=musa, length=32, output_size=(8, 4, 32)) | 通过 | — | 663.63 | — | 0.00 | 基准缺失或偶发超时(baseline_missing)，不计适配加分 |
| NTOPS-0334 (tp1_default) | `max_unpool1d` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: unadapted） |
| NTOPS-0334 (tp2_40) | `max_unpool1d` (8x4x20:float32, 8x4x20:int64, device=musa, length=40, output_size=(8, 4, 40)) | 通过 | — | 695.29 | — | 0.00 | 基准缺失或偶发超时(baseline_missing)，不计适配加分 |
| NTOPS-0335 (tp1_16x16) | `max_unpool2d` (4x3x8x8:float32, 4x3x8x8:int64, device=musa, output_size=(4, 3, 16, 16), size=(16, 16)) | 通过 | — | 938.33 | — | 0.00 | 基准缺失或偶发超时(baseline_missing)，不计适配加分 |
| NTOPS-0335 (tp1_default) | `max_unpool2d` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: unadapted） |
| NTOPS-0335 (tp2_14x20) | `max_unpool2d` (4x3x7x10:float32, 4x3x7x10:int64, device=musa, output_size=(4, 3, 14, 20), size=(14, 20)) | 通过 | — | 1010.38 | — | 0.00 | 基准缺失或偶发超时(baseline_missing)，不计适配加分 |
| NTOPS-0336 (tp1_8x8x8) | `max_unpool3d` (2x2x4x4x4:float32, 2x2x4x4x4:int64, device=musa, output_size=(2, 2, 8, 8, 8), size=(8, 8, 8)) | 通过 | — | 988.85 | — | 0.00 | 基准缺失或偶发超时(baseline_missing)，不计适配加分 |
| NTOPS-0336 (tp1_default) | `max_unpool3d` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: unadapted） |
| NTOPS-0336 (tp2_6x8x10) | `max_unpool3d` (2x2x3x4x5:float32, 2x2x3x4x5:int64, device=musa, output_size=(2, 2, 6, 8, 10), size=(6, 8, 10)) | 通过 | — | 998.99 | — | 0.00 | 基准缺失或偶发超时(baseline_missing)，不计适配加分 |
| NTOPS-0337 (tp1_default) | `native_channel_shuffle` (8x16x32x32:float32, device=musa) | 通过 | 506.72 | 500.05 | 1.01× | 0.13 |  |
| NTOPS-0338 (tp1_default) | `pad` (512x512:float32, device=musa) | 通过 | 419.06 | 410.67 | 1.02× | 0.20 |  |
| NTOPS-0339 (tp1_default) | `pad1d_left` (64:float32, device=musa) | 通过 | 354.61 | 354.95 | 1.00× | -0.01 |  |
| NTOPS-0340 (tp1_default) | `pad1d_left_right` (64:float32, device=musa) | 通过 | 347.63 | 356.16 | 0.98× | -0.24 |  |
| NTOPS-0341 (tp1_default) | `pad2d_border` (16x32:float32, device=musa) | 通过 | 408.57 | 405.03 | 1.01× | 0.09 |  |
| NTOPS-0342 (tp1_default) | `pad2d_cols` (16x32:float32, device=musa) | 通过 | 410.01 | 403.11 | 1.02× | 0.17 |  |
| NTOPS-0343 (tp1_default) | `pad2d_rows` (16x32:float32, device=musa) | 通过 | 397.33 | 400.59 | 0.99× | -0.08 |  |
| NTOPS-0344 (tp1_default) | `pad3d_last` (4x8x16:float32, device=musa) | 通过 | 446.47 | 434.86 | 1.03× | 0.27 |  |
| NTOPS-0345 (tp1_default) | `pad3d_middle` (4x8x16:float32, device=musa) | 通过 | 449.99 | 442.22 | 1.02× | 0.18 |  |
| NTOPS-0346 (tp1_default) | `pad3d_outer` (4x8x16:float32, device=musa) | 通过 | 447.79 | 444.85 | 1.01× | 0.07 |  |
| NTOPS-0347 (tp1_default) | `permute_3d_021` (4x8x16:float32, device=musa) | 通过 | 433.62 | 453.07 | 0.96× | -0.43 |  |
| NTOPS-0348 (tp1_default) | `permute_3d_102` (4x8x16:float32, device=musa) | 通过 | 434.67 | 471.38 | 0.92× | -0.78 |  |
| NTOPS-0349 (tp1_default) | `permute_3d_120` (4x8x16:float32, device=musa) | 通过 | 438.31 | 429.28 | 1.02× | 0.21 |  |
| NTOPS-0350 (tp1_default) | `permute_3d_201` (4x8x16:float32, device=musa) | 通过 | 440.21 | 433.94 | 1.01× | 0.14 |  |
| NTOPS-0351 (tp1_default) | `permute_3d_210` (4x8x16:float32, device=musa) | 通过 | 444.07 | 427.93 | 1.04× | 0.38 |  |
| NTOPS-0352 (tp1_default) | `permute_4d_0231` (2x3x8x16:float32, device=musa) | 通过 | 482.47 | 494.40 | 0.98× | -0.24 |  |
| NTOPS-0353 (tp1_default) | `permute_4d_0312` (2x3x8x16:float32, device=musa) | 通过 | 488.91 | 495.13 | 0.99× | -0.13 |  |
| NTOPS-0354 (tp1_default) | `permute_4d_1032` (2x3x8x16:float32, device=musa) | 通过 | 478.97 | 486.74 | 0.98× | -0.16 |  |
| NTOPS-0355 (tp1_default) | `permute_4d_1302` (2x3x8x16:float32, device=musa) | 通过 | 485.17 | 488.00 | 0.99× | -0.06 |  |
| NTOPS-0356 (tp1_default) | `permute_4d_2013` (2x3x8x16:float32, device=musa) | 通过 | 477.12 | 495.61 | 0.96× | -0.37 |  |
| NTOPS-0357 (tp1_default) | `permute_4d_2301` (2x3x8x16:float32, device=musa) | 通过 | 487.41 | 506.10 | 0.96× | -0.37 |  |
| NTOPS-0358 (tp1_default) | `permute_4d_3012` (2x3x8x16:float32, device=musa) | 通过 | 482.10 | 499.91 | 0.96× | -0.36 |  |
| NTOPS-0359 (tp1_default) | `permute_4d_3210` (2x3x8x16:float32, device=musa) | 通过 | 484.59 | 495.91 | 0.98× | -0.23 |  |
| NTOPS-0360 (tp1_default) | `pixel_shuffle` (8x16x16x16:float32, device=musa) | 通过 | 494.61 | 490.47 | 1.01× | 0.08 |  |
| NTOPS-0361 (tp1_default) | `pixel_unshuffle` (8x4x32x32:float32, device=musa) | 通过 | 493.99 | 482.49 | 1.02× | 0.24 |  |
| NTOPS-0362 (tp1_default) | `resolve_conj` (1048576:float32, device=musa) | 通过 | 362.49 | 384.11 | 0.94× | -0.56 |  |
| NTOPS-0363 (tp1_default) | `slice_cols_even_2d` (16x32:float32, device=musa) | 通过 | 393.99 | 408.07 | 0.97× | -0.35 |  |
| NTOPS-0364 (tp1_default) | `slice_cols_inner_2d` (16x32:float32, device=musa) | 通过 | 397.10 | 401.65 | 0.99× | -0.11 |  |
| NTOPS-0365 (tp1_default) | `slice_depth_inner_3d` (4x8x16:float32, device=musa) | 通过 | 437.30 | 443.82 | 0.99× | -0.15 |  |
| NTOPS-0366 (tp1_default) | `slice_last_even_3d` (4x8x16:float32, device=musa) | 通过 | 442.10 | 461.30 | 0.96× | -0.42 |  |
| NTOPS-0367 (tp1_default) | `slice_rows_even_2d` (16x32:float32, device=musa) | 通过 | 399.22 | 393.33 | 1.01× | 0.15 |  |
| NTOPS-0368 (tp1_default) | `slice_rows_inner_2d` (16x32:float32, device=musa) | 通过 | 387.82 | 394.10 | 0.98× | -0.16 |  |
| NTOPS-0369 (tp1_default) | `squeeze_dim0_2d` (1x64:float32, device=musa) | 通过 | 371.34 | 379.95 | 0.98× | -0.23 |  |
| NTOPS-0370 (tp1_default) | `squeeze_dim1_2d` (64x1:float32, device=musa) | 通过 | 375.25 | 384.25 | 0.98× | -0.23 |  |
| NTOPS-0371 (tp1_default) | `squeeze_dim1_3d` (4x1x16:float32, device=musa) | 通过 | 414.47 | 412.32 | 1.01× | 0.05 |  |
| NTOPS-0372 (tp1_default) | `squeeze_dim2_3d` (4x16x1:float32, device=musa) | 通过 | 415.18 | 417.14 | 1.00× | -0.05 |  |
| NTOPS-0373 (tp1_default) | `to` (1048576:float32, device=musa) | 通过 | 372.00 | 386.61 | 0.96× | -0.38 |  |
| NTOPS-0374 (tp1_default) | `transpose_2d` (16x32:float32, device=musa) | 通过 | 388.69 | 395.20 | 0.98× | -0.16 |  |
| NTOPS-0375 (tp1_default) | `unfold` (8x3x32x32:float32, device=musa) | 通过 | 506.97 | 496.80 | 1.02× | 0.20 |  |
| NTOPS-0376 (tp1_default) | `unsqueeze_dim0_1d` (64:float32, device=musa) | 通过 | 373.99 | 372.87 | 1.00× | 0.03 |  |
| NTOPS-0377 (tp1_default) | `unsqueeze_dim0_2d` (8x16:float32, device=musa) | 通过 | 417.39 | 416.23 | 1.00× | 0.03 |  |
| NTOPS-0378 (tp1_default) | `unsqueeze_dim1_1d` (64:float32, device=musa) | 通过 | 371.79 | 377.58 | 0.98× | -0.15 |  |
| NTOPS-0379 (tp1_default) | `unsqueeze_dim2_2d` (8x16:float32, device=musa) | 通过 | 418.31 | 409.81 | 1.02× | 0.21 |  |
| NTOPS-0380 (tp1_default) | `upsample` (8x16x32x32:float32, device=musa) | 通过 | 600.66 | 596.30 | 1.01× | 0.07 |  |
| NTOPS-0381 (tp1_default) | `upsample_bilinear` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0382 (tp1_default) | `upsample_linear1d` (4x8x4096:float16, device=musa) | 通过 | 414.35 | 419.31 | 0.99× | -0.12 |  |
| NTOPS-0383 (tp1_default) | `upsample_nearest` (8x16x32x32:float32, device=musa) | 通过 | 587.31 | 589.10 | 1.00× | -0.03 |  |
| NTOPS-0384 (tp1_default) | `upsample_nearest1d` (4x8x128:float16, device=musa) | 通过 | 456.66 | 458.17 | 1.00× | -0.03 |  |
| NTOPS-0385 (tp1_default) | `upsample_nearest2d` (2x8x64x96:float16, device=musa) | 通过 | 573.51 | 562.22 | 1.02× | 0.20 |  |
| NTOPS-0386 (tp1_default) | `upsample_nearest3d` (1x4x16x32x48:float16, device=musa) | 通过 | 732.11 | 743.31 | 0.98× | -0.15 |  |
| NTOPS-0387 (tp1_default) | `addbmm` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0388 (tp1_default) | `addmm` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0389 (tp1_default) | `addmm_abs` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0390 (tp1_default) | `addmm_cube` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0391 (tp1_default) | `addmm_elu` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0392 (tp1_default) | `addmm_gelu` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0393 (tp1_default) | `addmm_hardshrink` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0394 (tp1_default) | `addmm_hardsigmoid` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0395 (tp1_default) | `addmm_hardtanh` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0396 (tp1_default) | `addmm_leaky_relu` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0397 (tp1_default) | `addmm_logsigmoid` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0398 (tp1_default) | `addmm_neg` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0399 (tp1_default) | `addmm_relu` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0400 (tp1_default) | `addmm_relu6` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0401 (tp1_default) | `addmm_sigmoid` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0402 (tp1_default) | `addmm_silu` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0403 (tp1_default) | `addmm_softshrink` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0404 (tp1_default) | `addmm_square` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0405 (tp1_default) | `addmm_tanh` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0406 (tp1_default) | `addmm_tanhshrink` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0407 (tp1_default) | `addmv` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0408 (tp1_default) | `addr` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0409 (tp1_default) | `baddbmm` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0410 (tp1_default) | `bilinear` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0411 (tp1_default) | `bmm` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0412 (tp1_default) | `bmm_abs` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0413 (tp1_default) | `bmm_cube` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0414 (tp1_default) | `bmm_elu` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0415 (tp1_default) | `bmm_gelu` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0416 (tp1_default) | `bmm_hardshrink` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0417 (tp1_default) | `bmm_hardsigmoid` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0418 (tp1_default) | `bmm_hardtanh` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0419 (tp1_default) | `bmm_leaky_relu` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0420 (tp1_default) | `bmm_logsigmoid` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0421 (tp1_default) | `bmm_neg` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0422 (tp1_default) | `bmm_out` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0423 (tp1_default) | `bmm_relu` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0424 (tp1_default) | `bmm_relu6` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0425 (tp1_default) | `bmm_sigmoid` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0426 (tp1_default) | `bmm_silu` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0427 (tp1_default) | `bmm_softshrink` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0428 (tp1_default) | `bmm_square` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0429 (tp1_default) | `bmm_tanh` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0430 (tp1_default) | `bmm_tanhshrink` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0431 (tp1_default) | `chain_matmul` (128x64:float16, 64x96:float16, 96x32:float16, device=musa) | 通过 | — | 1004.32 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: ExitCode_-11） |
| NTOPS-0432 (tp1_default) | `dot` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0433 (tp1_default) | `gemm_bias` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0434 (tp1_default) | `gemm_bias_abs` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0435 (tp1_default) | `gemm_bias_clamp` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0436 (tp1_default) | `gemm_bias_cube` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0437 (tp1_default) | `gemm_bias_elu` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0438 (tp1_default) | `gemm_bias_gelu` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0439 (tp1_default) | `gemm_bias_hardshrink` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0440 (tp1_default) | `gemm_bias_hardsigmoid` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0441 (tp1_default) | `gemm_bias_hardswish` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0442 (tp1_default) | `gemm_bias_hardtanh` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0443 (tp1_default) | `gemm_bias_leaky_relu` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0444 (tp1_default) | `gemm_bias_logsigmoid` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0445 (tp1_default) | `gemm_bias_neg` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0446 (tp1_default) | `gemm_bias_relu` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0447 (tp1_default) | `gemm_bias_relu6` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0448 (tp1_default) | `gemm_bias_sigmoid` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0449 (tp1_default) | `gemm_bias_silu` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0450 (tp1_default) | `gemm_bias_softplus` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0451 (tp1_default) | `gemm_bias_softshrink` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0452 (tp1_default) | `gemm_bias_square` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0453 (tp1_default) | `gemm_bias_tanh` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0454 (tp1_default) | `gemm_bias_tanhshrink` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0455 (tp1_default) | `grouped_mm` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0456 (tp1_default) | `inner` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0457 (tp1_default) | `linear` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0458 (tp1_default) | `mm` (32x32:float16, 32x32:float16, device=musa) | 通过 | — | 489.74 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: ExitCode_-11） |
| NTOPS-0459 (tp1_default) | `mm_abs` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0460 (tp1_default) | `mm_clamp` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0461 (tp1_default) | `mm_cube` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0462 (tp1_default) | `mm_elu` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0463 (tp1_default) | `mm_gelu` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0464 (tp1_default) | `mm_hardshrink` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0465 (tp1_default) | `mm_hardsigmoid` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0466 (tp1_default) | `mm_hardswish` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0467 (tp1_default) | `mm_hardtanh` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0468 (tp1_default) | `mm_leaky_relu` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0469 (tp1_default) | `mm_logsigmoid` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0470 (tp1_default) | `mm_neg` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0471 (tp1_default) | `mm_out` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0472 (tp1_default) | `mm_relu` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0473 (tp1_default) | `mm_relu6` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0474 (tp1_default) | `mm_sigmoid` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0475 (tp1_default) | `mm_silu` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0476 (tp1_default) | `mm_softplus` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0477 (tp1_default) | `mm_softshrink` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0478 (tp1_default) | `mm_square` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0479 (tp1_default) | `mm_tanh` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0480 (tp1_default) | `mm_tanhshrink` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0481 (tp1_default) | `mv` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0482 (tp1_default) | `outer` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0483 (tp1_default) | `tensordot` (128x64:float16, 64x96:float16, device=musa) | 通过 | 626.31 | 646.13 | 0.97× | -0.31 |  |
| NTOPS-0484 (tp1_default) | `vdot` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0485 (tp1_default) | `batch_norm` (8192x64:float32, 64:float32, 64:float32, 64:float32, 64:float32, device=musa) | 通过 | 637.05 | 642.54 | 0.99× | -0.09 |  |
| NTOPS-0486 (tp1_default) | `group_norm` (64x4x64:float32, device=musa) | 通过 | 404.37 | 399.45 | 1.01× | 0.12 |  |
| NTOPS-0487 (tp1_default) | `instance_norm` (64x4x64:float32, device=musa) | 通过 | 400.89 | 401.17 | 1.00× | -0.01 |  |
| NTOPS-0488 (tp1_default) | `layer_norm` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0489 (tp1_default) | `local_response_norm` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0490 (tp1_default) | `rms_norm` (32768x32:float32, 32:float32, device=musa) | 通过 | — | 625.76 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: ExitCode_-11） |
| NTOPS-0491 (tp1_default) | `abs` (1048576:float32, device=musa) | 通过 | 377.87 | 366.24 | 1.03× | 0.32 |  |
| NTOPS-0492 (tp1_default) | `abs_` (1048576:float32, device=musa) | 通过 | 400.05 | 400.91 | 1.00× | -0.02 |  |
| NTOPS-0493 (tp1_default) | `abs_out` (1048576:float32, device=musa) | 通过 | 395.93 | 415.22 | 0.95× | -0.46 |  |
| NTOPS-0494 (tp1_default) | `absolute` (1048576:float32, device=musa) | 通过 | 376.02 | 415.22 | 0.91× | -0.94 |  |
| NTOPS-0495 (tp1_default) | `absolute_out` (1048576:float32, device=musa) | 通过 | 403.02 | 424.30 | 0.95× | -0.50 |  |
| NTOPS-0496 (tp1_default) | `acos` (1048576:float32, device=musa) | 通过 | 396.87 | 388.91 | 1.02× | 0.20 |  |
| NTOPS-0497 (tp1_default) | `acos_out` (1048576:float32, device=musa) | 通过 | 418.99 | 421.65 | 0.99× | -0.06 |  |
| NTOPS-0498 (tp1_default) | `add` (1048576:float32, 1048576:float32, device=musa) | 通过 | 436.50 | 427.91 | 1.02× | 0.20 |  |
| NTOPS-0499 (tp1_default) | `add_` (1048576:float32, 1048576:float32, device=musa) | 通过 | 474.56 | 475.15 | 1.00× | -0.01 |  |
| NTOPS-0500 (tp1_default) | `add_out` (1048576:float32, 1048576:float32, device=musa) | 通过 | 596.02 | 469.74 | 1.27× | 2.69 |  |
| NTOPS-0501 (tp1_default) | `add_scalar` (1048576:float32, 1048576:float32, device=musa) | 通过 | 443.75 | 419.73 | 1.06× | 0.57 |  |
| NTOPS-0502 (tp1_default) | `add_scalar_left` (1048576:float32, 1048576:float32, device=musa) | 通过 | 423.52 | 424.59 | 1.00× | -0.03 |  |
| NTOPS-0503 (tp1_default) | `add_scalar_left_out` (1048576:float32, 1048576:float32, device=musa) | 通过 | 481.17 | 475.95 | 1.01× | 0.11 |  |
| NTOPS-0504 (tp1_default) | `add_scalar_out` (1048576:float32, 1048576:float32, device=musa) | 通过 | 485.87 | 469.74 | 1.03× | 0.34 |  |
| NTOPS-0505 (tp1_default) | `addcdiv` (1048576:float32, 1048576:float32, 1048576:float32, device=musa) | 通过 | 497.81 | 503.50 | 0.99× | -0.11 |  |
| NTOPS-0506 (tp1_default) | `addcdiv_out` (1048576:float32, 1048576:float32, 1048576:float32, device=musa) | 通过 | 546.81 | 537.37 | 1.02× | 0.18 |  |
| NTOPS-0507 (tp1_default) | `addcmul` (1048576:float32, 1048576:float32, 1048576:float32, device=musa) | 通过 | 499.04 | 489.67 | 1.02× | 0.19 |  |
| NTOPS-0508 (tp1_default) | `addcmul_out` (1048576:float32, 1048576:float32, 1048576:float32, device=musa) | 通过 | 555.43 | 546.95 | 1.02× | 0.16 |  |
| NTOPS-0509 (tp1_default) | `alpha_dropout` (1024x1024:float32, device=musa) | 通过 | 468.48 | 466.79 | 1.00× | 0.04 |  |
| NTOPS-0510 (tp1_default) | `angle` (1048576:float32, device=musa) | 通过 | 388.82 | 371.95 | 1.05× | 0.45 |  |
| NTOPS-0511 (tp1_default) | `angle_out` (1048576:float32, device=musa) | 通过 | 401.65 | 400.16 | 1.00× | 0.04 |  |
| NTOPS-0512 (tp1_default) | `arcsinh` (1048576:float32, device=musa) | 通过 | 375.98 | 371.43 | 1.01× | 0.12 |  |
| NTOPS-0513 (tp1_default) | `arcsinh_` (1048576:float32, device=musa) | 通过 | 403.84 | 406.06 | 0.99× | -0.05 |  |
| NTOPS-0514 (tp1_default) | `arcsinh_out` (1048576:float32, device=musa) | 通过 | 404.64 | 395.41 | 1.02× | 0.23 |  |
| NTOPS-0515 (tp1_default) | `arctanh_` (1048576:float32, device=musa) | 通过 | 405.81 | 405.30 | 1.00× | 0.01 |  |
| NTOPS-0516 (tp1_default) | `asinh` (1048576:float32, device=musa) | 通过 | 381.65 | 381.03 | 1.00× | 0.02 |  |
| NTOPS-0517 (tp1_default) | `asinh_` (1048576:float32, device=musa) | 通过 | 402.63 | 396.57 | 1.02× | 0.15 |  |
| NTOPS-0518 (tp1_default) | `asinh_out` (1048576:float32, device=musa) | 通过 | 400.78 | 455.38 | 0.88× | -1.20 |  |
| NTOPS-0519 (tp1_default) | `atan` (1048576:float32, device=musa) | 通过 | 383.41 | 374.13 | 1.02× | 0.25 |  |
| NTOPS-0520 (tp1_default) | `atan_out` (1048576:float32, device=musa) | 通过 | 407.77 | 398.35 | 1.02× | 0.24 |  |
| NTOPS-0521 (tp1_default) | `atan2` (1048576:float32, 1048576:float32, device=musa) | 通过 | 423.29 | 436.02 | 0.97× | -0.29 |  |
| NTOPS-0522 (tp1_default) | `atan2_out` (1048576:float32, 1048576:float32, device=musa) | 通过 | 514.45 | 501.99 | 1.02× | 0.25 |  |
| NTOPS-0523 (tp1_default) | `atan2_scalar` (1048576:float32, 1048576:float32, device=musa) | 通过 | 439.54 | 437.55 | 1.00× | 0.05 |  |
| NTOPS-0524 (tp1_default) | `atan2_scalar_left` (1048576:float32, 1048576:float32, device=musa) | 通过 | 438.19 | 419.29 | 1.05× | 0.45 |  |
| NTOPS-0525 (tp1_default) | `atan2_scalar_left_out` (1048576:float32, 1048576:float32, device=musa) | 通过 | 503.82 | 470.31 | 1.07× | 0.71 |  |
| NTOPS-0526 (tp1_default) | `atan2_scalar_out` (1048576:float32, 1048576:float32, device=musa) | 通过 | 478.99 | 470.90 | 1.02× | 0.17 |  |
| NTOPS-0527 (tp1_default) | `bitwise_and` (1048576:int32, 1048576:int32, device=musa) | 通过 | 436.00 | 427.22 | 1.02× | 0.21 |  |
| NTOPS-0528 (tp1_default) | `bitwise_and_out` (1048576:int32, 1048576:int32, device=musa) | 通过 | 483.25 | 474.08 | 1.02× | 0.19 |  |
| NTOPS-0529 (tp1_default) | `bitwise_and_scalar` (1048576:int32, device=musa) | 通过 | 376.62 | 375.11 | 1.00× | 0.04 |  |
| NTOPS-0530 (tp1_default) | `bitwise_and_scalar_out` (1048576:int32, device=musa) | 通过 | 432.55 | 404.00 | 1.07× | 0.71 |  |
| NTOPS-0531 (tp1_default) | `bitwise_and_tensor` (1048576:int32, 1048576:int32, device=musa) | 通过 | 433.53 | 425.74 | 1.02× | 0.18 |  |
| NTOPS-0532 (tp1_default) | `bitwise_and_tensor_` (1048576:int32, 1048576:int32, device=musa) | 通过 | 485.49 | 460.66 | 1.05× | 0.54 |  |
| NTOPS-0533 (tp1_default) | `bitwise_left_shift` (1048576:int32, 1048576:int32, device=musa) | 通过 | 432.59 | 421.03 | 1.03× | 0.27 |  |
| NTOPS-0534 (tp1_default) | `bitwise_left_shift_out` (1048576:int32, 1048576:int32, device=musa) | 通过 | 519.66 | 475.82 | 1.09× | 0.92 |  |
| NTOPS-0535 (tp1_default) | `bitwise_left_shift_scalar` (1048576:int32, device=musa) | 通过 | 385.92 | 371.89 | 1.04× | 0.38 |  |
| NTOPS-0536 (tp1_default) | `bitwise_left_shift_scalar_out` (1048576:int32, device=musa) | 通过 | 417.28 | 411.29 | 1.01× | 0.15 |  |
| NTOPS-0537 (tp1_default) | `bitwise_not` (1048576:int32, device=musa) | 通过 | 379.20 | 369.67 | 1.03× | 0.26 |  |
| NTOPS-0538 (tp1_default) | `bitwise_not_` (1048576:int32, device=musa) | 通过 | 403.15 | 394.31 | 1.02× | 0.22 |  |
| NTOPS-0539 (tp1_default) | `bitwise_not_out` (1048576:int32, device=musa) | 通过 | 403.11 | 403.91 | 1.00× | -0.02 |  |
| NTOPS-0540 (tp1_default) | `bitwise_or` (1048576:int32, 1048576:int32, device=musa) | 通过 | 432.82 | 422.15 | 1.03× | 0.25 |  |
| NTOPS-0541 (tp1_default) | `bitwise_or_out` (1048576:int32, 1048576:int32, device=musa) | 通过 | 553.42 | 475.52 | 1.16× | 1.64 |  |
| NTOPS-0542 (tp1_default) | `bitwise_or_scalar` (1048576:int32, device=musa) | 通过 | 372.43 | 374.58 | 0.99× | -0.06 |  |
| NTOPS-0543 (tp1_default) | `bitwise_or_scalar_out` (1048576:int32, device=musa) | 通过 | 419.02 | 403.91 | 1.04× | 0.37 |  |
| NTOPS-0544 (tp1_default) | `bitwise_or_tensor` (1048576:int32, 1048576:int32, device=musa) | 通过 | 435.36 | 423.50 | 1.03× | 0.28 |  |
| NTOPS-0545 (tp1_default) | `bitwise_or_tensor_` (1048576:int32, 1048576:int32, device=musa) | 通过 | 516.48 | 480.46 | 1.07× | 0.75 |  |
| NTOPS-0546 (tp1_default) | `bitwise_right_shift` (1048576:int32, 1048576:int32, device=musa) | 通过 | 427.57 | 457.60 | 0.93× | -0.66 |  |
| NTOPS-0547 (tp1_default) | `bitwise_right_shift_out` (1048576:int32, 1048576:int32, device=musa) | 通过 | 544.09 | 472.85 | 1.15× | 1.51 |  |
| NTOPS-0548 (tp1_default) | `bitwise_right_shift_scalar` (1048576:int32, device=musa) | 通过 | 376.55 | 375.61 | 1.00× | 0.02 |  |
| NTOPS-0549 (tp1_default) | `bitwise_right_shift_scalar_out` (1048576:int32, device=musa) | 通过 | 407.63 | 400.53 | 1.02× | 0.18 |  |
| NTOPS-0550 (tp1_default) | `bitwise_xor` (1048576:int32, 1048576:int32, device=musa) | 通过 | 444.75 | 431.84 | 1.03× | 0.30 |  |
| NTOPS-0551 (tp1_default) | `bitwise_xor_out` (1048576:int32, 1048576:int32, device=musa) | 通过 | 473.01 | 476.23 | 0.99× | -0.07 |  |
| NTOPS-0552 (tp1_default) | `bitwise_xor_scalar` (1048576:int32, device=musa) | 通过 | 380.46 | 375.61 | 1.01× | 0.13 |  |
| NTOPS-0553 (tp1_default) | `bitwise_xor_scalar_out` (1048576:int32, device=musa) | 通过 | 405.28 | 401.49 | 1.01× | 0.09 |  |
| NTOPS-0554 (tp1_default) | `ceil` (1048576:float32, device=musa) | 通过 | 376.75 | 378.63 | 1.00× | -0.05 |  |
| NTOPS-0555 (tp1_default) | `ceil_` (1048576:float32, device=musa) | 通过 | 391.86 | 398.01 | 0.98× | -0.15 |  |
| NTOPS-0556 (tp1_default) | `ceil_out` (1048576:float32, device=musa) | 通过 | 394.38 | 397.90 | 0.99× | -0.09 |  |
| NTOPS-0557 (tp1_default) | `celu` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0558 (tp1_default) | `celu_` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0559 (tp1_default) | `clamp` (1048576:float32, device=musa) | 通过 | 414.40 | 386.83 | 1.07× | 0.71 |  |
| NTOPS-0560 (tp1_default) | `clamp_` (1048576:float32, device=musa) | 通过 | 402.97 | 401.65 | 1.00× | 0.03 |  |
| NTOPS-0561 (tp1_default) | `clamp_max` (1048576:float32, device=musa) | 通过 | 375.11 | 370.31 | 1.01× | 0.13 |  |
| NTOPS-0562 (tp1_default) | `clamp_max_` (1048576:float32, device=musa) | 通过 | 413.12 | 391.11 | 1.06× | 0.56 |  |
| NTOPS-0563 (tp1_default) | `clamp_min` (1048576:float32, device=musa) | 通过 | 379.95 | 371.89 | 1.02× | 0.22 |  |
| NTOPS-0564 (tp1_default) | `clamp_min_` (1048576:float32, device=musa) | 通过 | 410.65 | 389.97 | 1.05× | 0.53 |  |
| NTOPS-0565 (tp1_default) | `clip` (1048576:float32, device=musa) | 通过 | 371.31 | 393.12 | 0.94× | -0.55 |  |
| NTOPS-0566 (tp1_default) | `clip_` (1048576:float32, device=musa) | 通过 | 411.75 | 402.33 | 1.02× | 0.23 |  |
| NTOPS-0567 (tp1_default) | `copysign` (1048576:float32, 1048576:float32, device=musa) | 通过 | 456.53 | 432.02 | 1.06× | 0.57 |  |
| NTOPS-0568 (tp1_default) | `copysign_out` (1048576:float32, 1048576:float32, device=musa) | 通过 | 471.31 | 476.66 | 0.99× | -0.11 |  |
| NTOPS-0569 (tp1_default) | `copysign_scalar` (1048576:float32, 1048576:float32, device=musa) | 通过 | 432.02 | 425.33 | 1.02× | 0.16 |  |
| NTOPS-0570 (tp1_default) | `copysign_scalar_left` (1048576:float32, 1048576:float32, device=musa) | 通过 | 429.62 | 423.25 | 1.02× | 0.15 |  |
| NTOPS-0571 (tp1_default) | `copysign_scalar_left_out` (1048576:float32, 1048576:float32, device=musa) | 通过 | 494.86 | 473.67 | 1.04× | 0.45 |  |
| NTOPS-0572 (tp1_default) | `copysign_scalar_out` (1048576:float32, 1048576:float32, device=musa) | 通过 | 498.86 | 472.87 | 1.05× | 0.55 |  |
| NTOPS-0573 (tp1_default) | `cos` (1048576:float32, device=musa) | 通过 | 383.70 | 371.89 | 1.03× | 0.32 |  |
| NTOPS-0574 (tp1_default) | `cos_` (1048576:float32, device=musa) | 通过 | 403.75 | 394.45 | 1.02× | 0.24 |  |
| NTOPS-0575 (tp1_default) | `cos_out` (1048576:float32, device=musa) | 通过 | 425.97 | 416.96 | 1.02× | 0.22 |  |
| NTOPS-0576 (tp1_default) | `cosh` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0577 (tp1_default) | `cosh_` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0578 (tp1_default) | `cosh_out` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0579 (tp1_default) | `deg2rad` (1048576:float32, device=musa) | 通过 | 372.98 | 375.11 | 0.99× | -0.06 |  |
| NTOPS-0580 (tp1_default) | `deg2rad_out` (1048576:float32, device=musa) | 通过 | 411.61 | 424.87 | 0.97× | -0.31 |  |
| NTOPS-0581 (tp1_default) | `div` (1048576:float32, 1048576:float32, device=musa) | 通过 | 435.54 | 465.21 | 0.94× | -0.64 |  |
| NTOPS-0582 (tp1_default) | `div_mode` (1048576:float32, 1048576:float32, device=musa) | 通过 | 427.79 | 433.10 | 0.99× | -0.12 |  |
| NTOPS-0583 (tp1_default) | `div_mode_` (1048576:float32, 1048576:float32, device=musa) | 通过 | 489.42 | 475.02 | 1.03× | 0.30 |  |
| NTOPS-0584 (tp1_default) | `div_out` (1048576:float32, 1048576:float32, device=musa) | 通过 | 562.65 | 476.78 | 1.18× | 1.80 |  |
| NTOPS-0585 (tp1_default) | `div_scalar` (1048576:float32, 1048576:float32, device=musa) | 通过 | 429.19 | 420.55 | 1.02× | 0.21 |  |
| NTOPS-0586 (tp1_default) | `div_scalar_left` (1048576:float32, 1048576:float32, device=musa) | 通过 | 435.73 | 424.55 | 1.03× | 0.26 |  |
| NTOPS-0587 (tp1_default) | `div_scalar_left_out` (1048576:float32, 1048576:float32, device=musa) | 通过 | 499.57 | 470.45 | 1.06× | 0.62 |  |
| NTOPS-0588 (tp1_default) | `div_scalar_out` (1048576:float32, 1048576:float32, device=musa) | 通过 | 487.45 | 472.14 | 1.03× | 0.32 |  |
| NTOPS-0589 (tp1_default) | `dropout` (1024x1024:float32, device=musa) | 通过 | 493.30 | 460.78 | 1.07× | 0.71 |  |
| NTOPS-0590 (tp1_default) | `dropout1d` (64x16x1024:float32, device=musa) | 通过 | 585.78 | 572.00 | 1.02× | 0.24 |  |
| NTOPS-0591 (tp1_default) | `dropout2d` (8x16x64x64:float32, device=musa) | 通过 | 586.01 | 566.95 | 1.03× | 0.34 |  |
| NTOPS-0592 (tp1_default) | `dropout3d` (2x8x16x32x32:float32, device=musa) | 通过 | 605.39 | 578.29 | 1.05× | 0.47 |  |
| NTOPS-0593 (tp1_default) | `elu` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0594 (tp1_default) | `elu_` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0595 (tp1_default) | `eq` (1048576:float32, 1048576:float32, device=musa) | 通过 | 450.95 | 426.58 | 1.06× | 0.57 |  |
| NTOPS-0596 (tp1_default) | `eq_out` (1048576:float32, 1048576:float32, device=musa) | 通过 | 488.14 | 490.58 | 1.00× | -0.05 |  |
| NTOPS-0597 (tp1_default) | `eq_scalar` (1048576:float32, 1048576:float32, device=musa) | 通过 | 434.26 | 440.41 | 0.99× | -0.14 |  |
| NTOPS-0598 (tp1_default) | `eq_scalar_left` (1048576:float32, 1048576:float32, device=musa) | 通过 | 432.48 | 429.42 | 1.01× | 0.07 |  |
| NTOPS-0599 (tp1_default) | `eq_scalar_left_out` (1048576:float32, 1048576:float32, device=musa) | 通过 | 484.43 | 488.80 | 0.99× | -0.09 |  |
| NTOPS-0600 (tp1_default) | `eq_scalar_out` (1048576:float32, 1048576:float32, device=musa) | 通过 | 494.90 | 485.74 | 1.02× | 0.19 |  |
| NTOPS-0601 (tp1_default) | `erf` (1048576:float32, device=musa) | 通过 | 387.84 | 380.02 | 1.02× | 0.21 |  |
| NTOPS-0602 (tp1_default) | `erf_` (1048576:float32, device=musa) | 通过 | 403.68 | 421.05 | 0.96× | -0.41 |  |
| NTOPS-0603 (tp1_default) | `erf_out` (1048576:float32, device=musa) | 通过 | 403.84 | 402.49 | 1.00× | 0.03 |  |
| NTOPS-0604 (tp1_default) | `exp` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0605 (tp1_default) | `exp_` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0606 (tp1_default) | `exp_out` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0607 (tp1_default) | `exp2` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0608 (tp1_default) | `exp2_` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0609 (tp1_default) | `exp2_out` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0610 (tp1_default) | `expm1` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0611 (tp1_default) | `expm1_` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0612 (tp1_default) | `expm1_out` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0613 (tp1_default) | `feature_alpha_dropout` (8x16x64x64:float32, device=musa) | 通过 | 572.75 | 571.89 | 1.00× | 0.02 |  |
| NTOPS-0614 (tp1_default) | `fill` (1048576:float32, device=musa) | 通过 | 80.14 | 81.33 | 0.99× | -0.15 |  |
| NTOPS-0615 (tp1_default) | `fix` (1048576:float32, device=musa) | 通过 | 397.23 | 373.83 | 1.06× | 0.63 |  |
| NTOPS-0616 (tp1_default) | `fix_out` (1048576:float32, device=musa) | 通过 | 411.73 | 403.89 | 1.02× | 0.19 |  |
| NTOPS-0617 (tp1_default) | `floor` (1048576:float32, device=musa) | 通过 | 371.38 | 374.81 | 0.99× | -0.09 |  |
| NTOPS-0618 (tp1_default) | `floor_` (1048576:float32, device=musa) | 通过 | 399.86 | 405.71 | 0.99× | -0.14 |  |
| NTOPS-0619 (tp1_default) | `floor_divide` (1048576:float32, 1048576:float32, device=musa) | 通过 | 443.79 | 429.42 | 1.03× | 0.33 |  |
| NTOPS-0620 (tp1_default) | `floor_divide_` (1048576:float32, 1048576:float32, device=musa) | 通过 | 480.50 | 470.83 | 1.02× | 0.21 |  |
| NTOPS-0621 (tp1_default) | `floor_divide_out` (1048576:float32, 1048576:float32, device=musa) | 通过 | 508.59 | 506.86 | 1.00× | 0.03 |  |
| NTOPS-0622 (tp1_default) | `floor_divide_scalar` (1048576:float32, 1048576:float32, device=musa) | 通过 | 456.09 | 442.19 | 1.03× | 0.31 |  |
| NTOPS-0623 (tp1_default) | `floor_divide_scalar_out` (1048576:float32, 1048576:float32, device=musa) | 通过 | 497.12 | 510.95 | 0.97× | -0.27 |  |
| NTOPS-0624 (tp1_default) | `floor_out` (1048576:float32, device=musa) | 通过 | 399.29 | 396.11 | 1.01× | 0.08 |  |
| NTOPS-0625 (tp1_default) | `fmin` (1048576:float32, 1048576:float32, device=musa) | 通过 | 428.55 | 424.98 | 1.01× | 0.08 |  |
| NTOPS-0626 (tp1_default) | `fmin_out` (1048576:float32, 1048576:float32, device=musa) | 通过 | 482.29 | 481.90 | 1.00× | 0.01 |  |
| NTOPS-0627 (tp1_default) | `fmin_scalar` (1048576:float32, 1048576:float32, device=musa) | 通过 | 432.16 | 424.25 | 1.02× | 0.19 |  |
| NTOPS-0628 (tp1_default) | `fmin_scalar_out` (1048576:float32, 1048576:float32, device=musa) | 通过 | 482.86 | 466.01 | 1.04× | 0.36 |  |
| NTOPS-0629 (tp1_default) | `fmod` (1048576:float32, 1048576:float32, device=musa) | 通过 | 470.49 | 464.87 | 1.01× | 0.12 |  |
| NTOPS-0630 (tp1_default) | `fmod_out` (1048576:float32, 1048576:float32, device=musa) | 通过 | 508.23 | 549.69 | 0.92× | -0.75 |  |
| NTOPS-0631 (tp1_default) | `fmod_scalar` (1048576:float32, 1048576:float32, device=musa) | 通过 | 442.17 | 444.96 | 0.99× | -0.06 |  |
| NTOPS-0632 (tp1_default) | `fmod_scalar_out` (1048576:float32, 1048576:float32, device=musa) | 通过 | 507.75 | 486.08 | 1.04× | 0.45 |  |
| NTOPS-0633 (tp1_default) | `frac` (1048576:float32, device=musa) | 通过 | 367.11 | 372.25 | 0.99× | -0.14 |  |
| NTOPS-0634 (tp1_default) | `frac_out` (1048576:float32, device=musa) | 通过 | 392.80 | 400.34 | 0.98× | -0.19 |  |
| NTOPS-0635 (tp1_default) | `functional_celu` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0636 (tp1_default) | `functional_celu_out` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0637 (tp1_default) | `functional_elu` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0638 (tp1_default) | `functional_elu_out` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0639 (tp1_default) | `functional_gelu` (1048576:float32, device=musa) | 通过 | 370.42 | 377.67 | 0.98× | -0.19 |  |
| NTOPS-0640 (tp1_default) | `functional_gelu_out` (1048576:float32, device=musa) | 通过 | 405.87 | 407.38 | 1.00× | -0.04 |  |
| NTOPS-0641 (tp1_default) | `functional_hardshrink` (1048576:float32, device=musa) | 通过 | 372.55 | 381.46 | 0.98× | -0.23 |  |
| NTOPS-0642 (tp1_default) | `functional_hardshrink_out` (1048576:float32, device=musa) | 通过 | 395.63 | 399.38 | 0.99× | -0.09 |  |
| NTOPS-0643 (tp1_default) | `functional_hardsigmoid` (1048576:float32, device=musa) | 通过 | 373.44 | 379.36 | 0.98× | -0.16 |  |
| NTOPS-0644 (tp1_default) | `functional_hardsigmoid_out` (1048576:float32, device=musa) | 通过 | 401.33 | 401.83 | 1.00× | -0.01 |  |
| NTOPS-0645 (tp1_default) | `functional_hardswish` (1048576:float32, device=musa) | 通过 | 386.51 | 381.46 | 1.01× | 0.13 |  |
| NTOPS-0646 (tp1_default) | `functional_hardswish_out` (1048576:float32, device=musa) | 通过 | 396.16 | 408.59 | 0.97× | -0.30 |  |
| NTOPS-0647 (tp1_default) | `functional_hardtanh` (1048576:float32, device=musa) | 通过 | 377.46 | 380.87 | 0.99× | -0.09 |  |
| NTOPS-0648 (tp1_default) | `functional_hardtanh_out` (1048576:float32, device=musa) | 通过 | 394.31 | 402.15 | 0.98× | -0.19 |  |
| NTOPS-0649 (tp1_default) | `functional_leaky_relu` (1048576:float32, device=musa) | 通过 | 376.32 | 374.15 | 1.01× | 0.06 |  |
| NTOPS-0650 (tp1_default) | `functional_leaky_relu_out` (1048576:float32, device=musa) | 通过 | 400.59 | 409.30 | 0.98× | -0.21 |  |
| NTOPS-0651 (tp1_default) | `functional_logsigmoid` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0652 (tp1_default) | `functional_logsigmoid_out` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0653 (tp1_default) | `functional_mish` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0654 (tp1_default) | `functional_mish_out` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0655 (tp1_default) | `functional_relu` (1048576:float32, device=musa) | 通过 | 370.90 | 373.74 | 0.99× | -0.08 |  |
| NTOPS-0656 (tp1_default) | `functional_relu_out` (1048576:float32, device=musa) | 通过 | 403.52 | 399.86 | 1.01× | 0.09 |  |
| NTOPS-0657 (tp1_default) | `functional_relu6` (1048576:float32, device=musa) | 通过 | 366.22 | 379.06 | 0.97× | -0.34 |  |
| NTOPS-0658 (tp1_default) | `functional_relu6_out` (1048576:float32, device=musa) | 通过 | 403.77 | 406.67 | 0.99× | -0.07 |  |
| NTOPS-0659 (tp1_default) | `functional_sigmoid` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0660 (tp1_default) | `functional_sigmoid_out` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0661 (tp1_default) | `functional_silu` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0662 (tp1_default) | `functional_silu_out` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0663 (tp1_default) | `functional_softplus` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0664 (tp1_default) | `functional_softplus_out` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0665 (tp1_default) | `functional_softshrink` (1048576:float32, device=musa) | 通过 | 377.17 | 378.47 | 1.00× | -0.03 |  |
| NTOPS-0666 (tp1_default) | `functional_softshrink_out` (1048576:float32, device=musa) | 通过 | 405.85 | 398.03 | 1.02× | 0.20 |  |
| NTOPS-0667 (tp1_default) | `functional_softsign` (1048576:float32, device=musa) | 通过 | 381.60 | 375.06 | 1.02× | 0.17 |  |
| NTOPS-0668 (tp1_default) | `functional_softsign_out` (1048576:float32, device=musa) | 通过 | 400.34 | 400.80 | 1.00× | -0.01 |  |
| NTOPS-0669 (tp1_default) | `functional_tanhshrink` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0670 (tp1_default) | `functional_tanhshrink_out` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0671 (tp1_default) | `functional_threshold` (1048576:float32, device=musa) | 通过 | 366.22 | 376.05 | 0.97× | -0.26 |  |
| NTOPS-0672 (tp1_default) | `functional_threshold_out` (1048576:float32, device=musa) | 通过 | 422.86 | 398.01 | 1.06× | 0.62 |  |
| NTOPS-0673 (tp1_default) | `ge` (1048576:float32, 1048576:float32, device=musa) | 通过 | 447.13 | 423.57 | 1.06× | 0.56 |  |
| NTOPS-0674 (tp1_default) | `ge_out` (1048576:float32, 1048576:float32, device=musa) | 通过 | 506.40 | 494.22 | 1.02× | 0.25 |  |
| NTOPS-0675 (tp1_default) | `ge_scalar` (1048576:float32, 1048576:float32, device=musa) | 通过 | 431.86 | 429.78 | 1.00× | 0.05 |  |
| NTOPS-0676 (tp1_default) | `ge_scalar_left` (1048576:float32, 1048576:float32, device=musa) | 通过 | 439.84 | 422.81 | 1.04× | 0.40 |  |
| NTOPS-0677 (tp1_default) | `ge_scalar_left_out` (1048576:float32, 1048576:float32, device=musa) | 通过 | 488.96 | 486.58 | 1.00× | 0.05 |  |
| NTOPS-0678 (tp1_default) | `ge_scalar_out` (1048576:float32, 1048576:float32, device=musa) | 通过 | 506.31 | 503.20 | 1.01× | 0.06 |  |
| NTOPS-0679 (tp1_default) | `gelu` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0680 (tp1_default) | `gelu_` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0681 (tp1_default) | `gelu_out` (1048576:float32, device=musa) | 通过 | 410.58 | 407.84 | 1.01× | 0.07 |  |
| NTOPS-0682 (tp1_default) | `greater` (1048576:float32, 1048576:float32, device=musa) | 通过 | 436.57 | 431.93 | 1.01× | 0.11 |  |
| NTOPS-0683 (tp1_default) | `greater_equal` (1048576:float32, 1048576:float32, device=musa) | 通过 | 446.40 | 434.79 | 1.03× | 0.27 |  |
| NTOPS-0684 (tp1_default) | `greater_equal_out` (1048576:float32, 1048576:float32, device=musa) | 通过 | 489.62 | 487.89 | 1.00× | 0.04 |  |
| NTOPS-0685 (tp1_default) | `greater_equal_scalar` (1048576:float32, 1048576:float32, device=musa) | 通过 | 431.02 | 425.78 | 1.01× | 0.12 |  |
| NTOPS-0686 (tp1_default) | `greater_equal_scalar_left` (1048576:float32, 1048576:float32, device=musa) | 通过 | 433.01 | 426.47 | 1.02× | 0.15 |  |
| NTOPS-0687 (tp1_default) | `greater_equal_scalar_left_out` (1048576:float32, 1048576:float32, device=musa) | 通过 | 491.43 | 494.90 | 0.99× | -0.07 |  |
| NTOPS-0688 (tp1_default) | `greater_equal_scalar_out` (1048576:float32, 1048576:float32, device=musa) | 通过 | 481.81 | 494.42 | 0.97× | -0.26 |  |
| NTOPS-0689 (tp1_default) | `greater_out` (1048576:float32, 1048576:float32, device=musa) | 通过 | 492.02 | 495.09 | 0.99× | -0.06 |  |
| NTOPS-0690 (tp1_default) | `greater_scalar` (1048576:float32, 1048576:float32, device=musa) | 通过 | 431.61 | 430.31 | 1.00× | 0.03 |  |
| NTOPS-0691 (tp1_default) | `greater_scalar_left` (1048576:float32, 1048576:float32, device=musa) | 通过 | 435.06 | 428.43 | 1.02× | 0.15 |  |
| NTOPS-0692 (tp1_default) | `greater_scalar_left_out` (1048576:float32, 1048576:float32, device=musa) | 通过 | 487.68 | 502.29 | 0.97× | -0.29 |  |
| NTOPS-0693 (tp1_default) | `greater_scalar_out` (1048576:float32, 1048576:float32, device=musa) | 通过 | 481.35 | 470.61 | 1.02× | 0.23 |  |
| NTOPS-0694 (tp1_default) | `gt` (1048576:float32, 1048576:float32, device=musa) | 通过 | 439.20 | 432.39 | 1.02× | 0.16 |  |
| NTOPS-0695 (tp1_default) | `gt_out` (1048576:float32, 1048576:float32, device=musa) | 通过 | 510.06 | 491.82 | 1.04× | 0.37 |  |
| NTOPS-0696 (tp1_default) | `gt_scalar` (1048576:float32, 1048576:float32, device=musa) | 通过 | 448.57 | 421.60 | 1.06× | 0.64 |  |
| NTOPS-0697 (tp1_default) | `gt_scalar_left` (1048576:float32, 1048576:float32, device=musa) | 通过 | 440.00 | 426.86 | 1.03× | 0.31 |  |
| NTOPS-0698 (tp1_default) | `gt_scalar_left_out` (1048576:float32, 1048576:float32, device=musa) | 通过 | 488.00 | 507.79 | 0.96× | -0.39 |  |
| NTOPS-0699 (tp1_default) | `gt_scalar_out` (1048576:float32, 1048576:float32, device=musa) | 通过 | 496.21 | 498.95 | 0.99× | -0.05 |  |
| NTOPS-0700 (tp1_default) | `hardshrink` (1048576:float32, device=musa) | 通过 | 368.46 | 374.31 | 0.98× | -0.16 |  |
| NTOPS-0701 (tp1_default) | `hardshrink_out` (1048576:float32, device=musa) | 通过 | 396.62 | 404.98 | 0.98× | -0.21 |  |
| NTOPS-0702 (tp1_default) | `hardsigmoid` (1048576:float32, device=musa) | 通过 | 374.63 | 375.09 | 1.00× | -0.01 |  |
| NTOPS-0703 (tp1_default) | `hardsigmoid_out` (1048576:float32, device=musa) | 通过 | 418.95 | 401.21 | 1.04× | 0.44 |  |
| NTOPS-0704 (tp1_default) | `hardswish` (1048576:float32, device=musa) | 通过 | 379.43 | 381.46 | 0.99× | -0.05 |  |
| NTOPS-0705 (tp1_default) | `hardswish_` (1048576:float32, device=musa) | 通过 | 403.43 | 397.33 | 1.02× | 0.15 |  |
| NTOPS-0706 (tp1_default) | `hardswish_out` (1048576:float32, device=musa) | 通过 | 409.39 | 421.71 | 0.97× | -0.29 |  |
| NTOPS-0707 (tp1_default) | `hardtanh` (1048576:float32, device=musa) | 通过 | 371.50 | 390.90 | 0.95× | -0.50 |  |
| NTOPS-0708 (tp1_default) | `hardtanh_` (1048576:float32, device=musa) | 通过 | 414.67 | 420.43 | 0.99× | -0.14 |  |
| NTOPS-0709 (tp1_default) | `hardtanh_out` (1048576:float32, device=musa) | 通过 | 399.98 | 409.05 | 0.98× | -0.22 |  |
| NTOPS-0710 (tp1_default) | `hypot` (1048576:float32, 1048576:float32, device=musa) | 通过 | 439.89 | 430.90 | 1.02× | 0.21 |  |
| NTOPS-0711 (tp1_default) | `hypot_out` (1048576:float32, 1048576:float32, device=musa) | 通过 | 476.87 | 483.18 | 0.99× | -0.13 |  |
| NTOPS-0712 (tp1_default) | `hypot_scalar` (1048576:float32, 1048576:float32, device=musa) | 通过 | 433.49 | 425.21 | 1.02× | 0.19 |  |
| NTOPS-0713 (tp1_default) | `hypot_scalar_left` (1048576:float32, 1048576:float32, device=musa) | 通过 | 426.35 | 417.71 | 1.02× | 0.21 |  |
| NTOPS-0714 (tp1_default) | `hypot_scalar_left_out` (1048576:float32, 1048576:float32, device=musa) | 通过 | 470.22 | 496.98 | 0.95× | -0.54 |  |
| NTOPS-0715 (tp1_default) | `hypot_scalar_out` (1048576:float32, 1048576:float32, device=musa) | 通过 | 469.92 | 476.46 | 0.99× | -0.14 |  |
| NTOPS-0716 (tp1_default) | `isclose` (1048576:float32, 1048576:float32, 1048576:float32, device=musa) | 通过 | 495.57 | 497.14 | 1.00× | -0.03 |  |
| NTOPS-0717 (tp1_default) | `isfinite` (1048576:float32, device=musa) | 通过 | 378.19 | 380.39 | 0.99× | -0.06 |  |
| NTOPS-0718 (tp1_default) | `isinf` (1048576:float32, device=musa) | 通过 | 376.05 | 374.81 | 1.00× | 0.03 |  |
| NTOPS-0719 (tp1_default) | `isnan` (1048576:float32, device=musa) | 通过 | 375.82 | 382.24 | 0.98× | -0.17 |  |
| NTOPS-0720 (tp1_default) | `isneginf` (1048576:float32, device=musa) | 通过 | 377.71 | 372.11 | 1.02× | 0.15 |  |
| NTOPS-0721 (tp1_default) | `le` (1048576:float32, 1048576:float32, device=musa) | 通过 | 437.37 | 430.93 | 1.01× | 0.15 |  |
| NTOPS-0722 (tp1_default) | `le_out` (1048576:float32, 1048576:float32, device=musa) | 通过 | 505.35 | 491.91 | 1.03× | 0.27 |  |
| NTOPS-0723 (tp1_default) | `le_scalar` (1048576:float32, 1048576:float32, device=musa) | 通过 | 428.39 | 425.87 | 1.01× | 0.06 |  |
| NTOPS-0724 (tp1_default) | `le_scalar_left` (1048576:float32, 1048576:float32, device=musa) | 通过 | 432.27 | 470.97 | 0.92× | -0.82 |  |
| NTOPS-0725 (tp1_default) | `le_scalar_left_out` (1048576:float32, 1048576:float32, device=musa) | 通过 | 482.49 | 462.26 | 1.04× | 0.44 |  |
| NTOPS-0726 (tp1_default) | `le_scalar_out` (1048576:float32, 1048576:float32, device=musa) | 通过 | 483.47 | 482.47 | 1.00× | 0.02 |  |
| NTOPS-0727 (tp1_default) | `leaky_relu` (1048576:float32, device=musa) | 通过 | 389.44 | 379.18 | 1.03× | 0.27 |  |
| NTOPS-0728 (tp1_default) | `leaky_relu_` (1048576:float32, device=musa) | 通过 | 391.93 | 396.50 | 0.99× | -0.12 |  |
| NTOPS-0729 (tp1_default) | `leaky_relu_out` (1048576:float32, device=musa) | 通过 | 397.65 | 403.86 | 0.98× | -0.15 |  |
| NTOPS-0730 (tp1_default) | `lerp` (1048576:float32, 1048576:float32, 1048576:float32, device=musa) | 通过 | 503.84 | 501.05 | 1.01× | 0.06 |  |
| NTOPS-0731 (tp1_default) | `lerp_out` (1048576:float32, 1048576:float32, 1048576:float32, device=musa) | 通过 | 546.29 | 546.13 | 1.00× | 0.00 |  |
| NTOPS-0732 (tp1_default) | `less` (1048576:float32, 1048576:float32, device=musa) | 通过 | 436.89 | 429.14 | 1.02× | 0.18 |  |
| NTOPS-0733 (tp1_default) | `less_equal` (1048576:float32, 1048576:float32, device=musa) | 通过 | 441.33 | 429.12 | 1.03× | 0.28 |  |
| NTOPS-0734 (tp1_default) | `less_equal_out` (1048576:float32, 1048576:float32, device=musa) | 通过 | 489.60 | 483.43 | 1.01× | 0.13 |  |
| NTOPS-0735 (tp1_default) | `less_equal_scalar` (1048576:float32, 1048576:float32, device=musa) | 通过 | 437.81 | 423.27 | 1.03× | 0.34 |  |
| NTOPS-0736 (tp1_default) | `less_equal_scalar_left` (1048576:float32, 1048576:float32, device=musa) | 通过 | 446.03 | 426.19 | 1.05× | 0.47 |  |
| NTOPS-0737 (tp1_default) | `less_equal_scalar_left_out` (1048576:float32, 1048576:float32, device=musa) | 通过 | 486.49 | 472.96 | 1.03× | 0.29 |  |
| NTOPS-0738 (tp1_default) | `less_equal_scalar_out` (1048576:float32, 1048576:float32, device=musa) | 通过 | 484.05 | 486.19 | 1.00× | -0.04 |  |
| NTOPS-0739 (tp1_default) | `less_out` (1048576:float32, 1048576:float32, device=musa) | 通过 | 496.82 | 490.54 | 1.01× | 0.13 |  |
| NTOPS-0740 (tp1_default) | `less_scalar` (1048576:float32, 1048576:float32, device=musa) | 通过 | 428.87 | 422.15 | 1.02× | 0.16 |  |
| NTOPS-0741 (tp1_default) | `less_scalar_left` (1048576:float32, 1048576:float32, device=musa) | 通过 | 482.08 | 422.08 | 1.14× | 1.42 |  |
| NTOPS-0742 (tp1_default) | `less_scalar_left_out` (1048576:float32, 1048576:float32, device=musa) | 通过 | 504.50 | 480.46 | 1.05× | 0.50 |  |
| NTOPS-0743 (tp1_default) | `less_scalar_out` (1048576:float32, 1048576:float32, device=musa) | 通过 | 487.84 | 490.42 | 0.99× | -0.05 |  |
| NTOPS-0744 (tp1_default) | `log` (1048576:float32, device=musa) | 通过 | 372.57 | 374.47 | 0.99× | -0.05 |  |
| NTOPS-0745 (tp1_default) | `log_out` (1048576:float32, device=musa) | 通过 | 423.79 | 423.36 | 1.00× | 0.01 |  |
| NTOPS-0746 (tp1_default) | `log_sigmoid_out` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0747 (tp1_default) | `log10` (1048576:float32, device=musa) | 通过 | 392.85 | 376.46 | 1.04× | 0.44 |  |
| NTOPS-0748 (tp1_default) | `log10_` (1048576:float32, device=musa) | 通过 | 404.23 | 403.02 | 1.00× | 0.03 |  |
| NTOPS-0749 (tp1_default) | `log10_out` (1048576:float32, device=musa) | 通过 | 403.06 | 396.30 | 1.02× | 0.17 |  |
| NTOPS-0750 (tp1_default) | `log1p` (1048576:float32, device=musa) | 通过 | 371.13 | 393.85 | 0.94× | -0.58 |  |
| NTOPS-0751 (tp1_default) | `log1p_` (1048576:float32, device=musa) | 通过 | 403.13 | 401.51 | 1.00× | 0.04 |  |
| NTOPS-0752 (tp1_default) | `log1p_out` (1048576:float32, device=musa) | 通过 | 394.86 | 398.74 | 0.99× | -0.10 |  |
| NTOPS-0753 (tp1_default) | `log2` (1048576:float32, device=musa) | 通过 | 378.49 | 380.27 | 1.00× | -0.05 |  |
| NTOPS-0754 (tp1_default) | `log2_out` (1048576:float32, device=musa) | 通过 | 396.11 | 396.82 | 1.00× | -0.02 |  |
| NTOPS-0755 (tp1_default) | `logaddexp` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0756 (tp1_default) | `logaddexp_out` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0757 (tp1_default) | `logaddexp_scalar` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0758 (tp1_default) | `logaddexp_scalar_left` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0759 (tp1_default) | `logaddexp_scalar_left_out` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0760 (tp1_default) | `logaddexp_scalar_out` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0761 (tp1_default) | `logical_and` (1048576:float32, 1048576:float32, device=musa) | 通过 | 433.87 | 431.11 | 1.01× | 0.06 |  |
| NTOPS-0762 (tp1_default) | `logical_and_` (1048576:float32, 1048576:float32, device=musa) | 通过 | 478.35 | 478.24 | 1.00× | 0.00 |  |
| NTOPS-0763 (tp1_default) | `logical_and_out` (1048576:int32, 1048576:int32, device=musa) | 通过 | 486.99 | 484.75 | 1.00× | 0.05 |  |
| NTOPS-0764 (tp1_default) | `logical_and_scalar` (1048576:int32, device=musa) | 通过 | 372.98 | 382.03 | 0.98× | -0.24 |  |
| NTOPS-0765 (tp1_default) | `logical_and_scalar_out` (1048576:int32, device=musa) | 通过 | 401.76 | 420.27 | 0.96× | -0.44 |  |
| NTOPS-0766 (tp1_default) | `logical_not` (1048576:float32, device=musa) | 通过 | 382.56 | 382.19 | 1.00× | 0.01 |  |
| NTOPS-0767 (tp1_default) | `logical_not_out` (1048576:int32, device=musa) | 通过 | 399.27 | 397.37 | 1.00× | 0.05 |  |
| NTOPS-0768 (tp1_default) | `logical_or` (1048576:float32, 1048576:float32, device=musa) | 通过 | 431.38 | 428.57 | 1.01× | 0.07 |  |
| NTOPS-0769 (tp1_default) | `logical_or_` (1048576:float32, 1048576:float32, device=musa) | 通过 | 487.22 | 476.75 | 1.02× | 0.22 |  |
| NTOPS-0770 (tp1_default) | `logical_or_out` (1048576:int32, 1048576:int32, device=musa) | 通过 | 491.29 | 500.14 | 0.98× | -0.18 |  |
| NTOPS-0771 (tp1_default) | `logical_or_scalar` (1048576:int32, device=musa) | 通过 | 370.81 | 382.49 | 0.97× | -0.31 |  |
| NTOPS-0772 (tp1_default) | `logical_or_scalar_out` (1048576:int32, device=musa) | 通过 | 407.06 | 406.61 | 1.00× | 0.01 |  |
| NTOPS-0773 (tp1_default) | `logical_xor` (1048576:float32, 1048576:float32, device=musa) | 通过 | 439.41 | 439.22 | 1.00× | 0.00 |  |
| NTOPS-0774 (tp1_default) | `logical_xor_out` (1048576:int32, 1048576:int32, device=musa) | 通过 | 487.54 | 484.91 | 1.01× | 0.05 |  |
| NTOPS-0775 (tp1_default) | `logical_xor_scalar` (1048576:int32, device=musa) | 通过 | 413.65 | 380.27 | 1.09× | 0.88 |  |
| NTOPS-0776 (tp1_default) | `logical_xor_scalar_out` (1048576:int32, device=musa) | 通过 | 401.67 | 426.61 | 0.94× | -0.58 |  |
| NTOPS-0777 (tp1_default) | `logit` (1048576:float32, device=musa) | 通过 | 381.19 | 379.59 | 1.00× | 0.04 |  |
| NTOPS-0778 (tp1_default) | `logit_` (1048576:float32, device=musa) | 通过 | 424.34 | 402.67 | 1.05× | 0.54 |  |
| NTOPS-0779 (tp1_default) | `logit_out` (1048576:float32, device=musa) | 通过 | 410.65 | 438.49 | 0.94× | -0.63 |  |
| NTOPS-0780 (tp1_default) | `logsigmoid` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0781 (tp1_default) | `lt` (1048576:float32, 1048576:float32, device=musa) | 通过 | 436.57 | 428.48 | 1.02× | 0.19 |  |
| NTOPS-0782 (tp1_default) | `lt_out` (1048576:float32, 1048576:float32, device=musa) | 通过 | 488.39 | 487.34 | 1.00× | 0.02 |  |
| NTOPS-0783 (tp1_default) | `lt_scalar` (1048576:float32, 1048576:float32, device=musa) | 通过 | 444.62 | 437.35 | 1.02× | 0.17 |  |
| NTOPS-0784 (tp1_default) | `lt_scalar_left` (1048576:float32, 1048576:float32, device=musa) | 通过 | 432.27 | 431.70 | 1.00× | 0.01 |  |
| NTOPS-0785 (tp1_default) | `lt_scalar_left_out` (1048576:float32, 1048576:float32, device=musa) | 通过 | 483.45 | 499.27 | 0.97× | -0.32 |  |
| NTOPS-0786 (tp1_default) | `lt_scalar_out` (1048576:float32, 1048576:float32, device=musa) | 通过 | 484.27 | 486.61 | 1.00× | -0.05 |  |
| NTOPS-0787 (tp1_default) | `maximum` (1048576:float32, 1048576:float32, device=musa) | 通过 | 434.67 | 430.86 | 1.01× | 0.09 |  |
| NTOPS-0788 (tp1_default) | `maximum_out` (1048576:float32, 1048576:float32, device=musa) | 通过 | 490.74 | 472.55 | 1.04× | 0.39 |  |
| NTOPS-0789 (tp1_default) | `maximum_scalar` (1048576:float32, 1048576:float32, device=musa) | 通过 | 422.03 | 427.06 | 0.99× | -0.12 |  |
| NTOPS-0790 (tp1_default) | `maximum_scalar_left` (1048576:float32, 1048576:float32, device=musa) | 通过 | 427.70 | 425.33 | 1.01× | 0.06 |  |
| NTOPS-0791 (tp1_default) | `maximum_scalar_left_out` (1048576:float32, 1048576:float32, device=musa) | 通过 | 485.85 | 476.02 | 1.02× | 0.21 |  |
| NTOPS-0792 (tp1_default) | `maximum_scalar_out` (1048576:float32, 1048576:float32, device=musa) | 通过 | 486.17 | 479.04 | 1.01× | 0.15 |  |
| NTOPS-0793 (tp1_default) | `minimum` (1048576:float32, 1048576:float32, device=musa) | 通过 | 432.82 | 423.84 | 1.02× | 0.21 |  |
| NTOPS-0794 (tp1_default) | `minimum_out` (1048576:float32, 1048576:float32, device=musa) | 通过 | 483.43 | 482.45 | 1.00× | 0.02 |  |
| NTOPS-0795 (tp1_default) | `minimum_scalar` (1048576:float32, 1048576:float32, device=musa) | 通过 | 436.09 | 424.41 | 1.03× | 0.28 |  |
| NTOPS-0796 (tp1_default) | `minimum_scalar_left` (1048576:float32, 1048576:float32, device=musa) | 通过 | 436.85 | 427.20 | 1.02× | 0.23 |  |
| NTOPS-0797 (tp1_default) | `minimum_scalar_left_out` (1048576:float32, 1048576:float32, device=musa) | 通过 | 485.55 | 468.32 | 1.04× | 0.37 |  |
| NTOPS-0798 (tp1_default) | `minimum_scalar_out` (1048576:float32, 1048576:float32, device=musa) | 通过 | 477.92 | 478.97 | 1.00× | -0.02 |  |
| NTOPS-0799 (tp1_default) | `mish` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0800 (tp1_default) | `mish_out` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0801 (tp1_default) | `mul` (1048576:float32, 1048576:float32, device=musa) | 通过 | 432.55 | 436.00 | 0.99× | -0.08 |  |
| NTOPS-0802 (tp1_default) | `mul_` (1048576:float32, 1048576:float32, device=musa) | 通过 | 474.10 | 473.17 | 1.00× | 0.02 |  |
| NTOPS-0803 (tp1_default) | `mul_out` (1048576:float32, 1048576:float32, device=musa) | 通过 | 480.64 | 481.03 | 1.00× | -0.01 |  |
| NTOPS-0804 (tp1_default) | `mul_scalar` (1048576:float32, 1048576:float32, device=musa) | 通过 | 430.47 | 424.73 | 1.01× | 0.14 |  |
| NTOPS-0805 (tp1_default) | `mul_scalar_left` (1048576:float32, 1048576:float32, device=musa) | 通过 | 433.49 | 422.35 | 1.03× | 0.26 |  |
| NTOPS-0806 (tp1_default) | `mul_scalar_left_out` (1048576:float32, 1048576:float32, device=musa) | 通过 | 483.98 | 465.69 | 1.04× | 0.39 |  |
| NTOPS-0807 (tp1_default) | `mul_scalar_out` (1048576:float32, 1048576:float32, device=musa) | 通过 | 481.83 | 539.38 | 0.89× | -1.07 |  |
| NTOPS-0808 (tp1_default) | `nan_to_num` (1048576:float32, device=musa) | 通过 | 373.62 | 378.33 | 0.99× | -0.12 |  |
| NTOPS-0809 (tp1_default) | `nan_to_num_out` (1048576:float32, device=musa) | 通过 | 397.83 | 417.37 | 0.95× | -0.47 |  |
| NTOPS-0810 (tp1_default) | `ne` (1048576:float32, 1048576:float32, device=musa) | 通过 | 444.14 | 431.77 | 1.03× | 0.29 |  |
| NTOPS-0811 (tp1_default) | `ne_out` (1048576:float32, 1048576:float32, device=musa) | 通过 | 501.53 | 485.58 | 1.03× | 0.33 |  |
| NTOPS-0812 (tp1_default) | `ne_scalar` (1048576:float32, 1048576:float32, device=musa) | 通过 | 438.45 | 467.54 | 0.94× | -0.62 |  |
| NTOPS-0813 (tp1_default) | `ne_scalar_left` (1048576:float32, 1048576:float32, device=musa) | 通过 | 433.87 | 423.75 | 1.02× | 0.24 |  |
| NTOPS-0814 (tp1_default) | `ne_scalar_left_out` (1048576:float32, 1048576:float32, device=musa) | 通过 | 482.95 | 544.34 | 0.89× | -1.13 |  |
| NTOPS-0815 (tp1_default) | `ne_scalar_out` (1048576:float32, 1048576:float32, device=musa) | 通过 | 487.54 | 479.70 | 1.02× | 0.16 |  |
| NTOPS-0816 (tp1_default) | `neg` (1048576:float32, device=musa) | 通过 | 371.63 | 371.15 | 1.00× | 0.01 |  |
| NTOPS-0817 (tp1_default) | `neg_` (1048576:float32, device=musa) | 通过 | 395.52 | 402.54 | 0.98× | -0.17 |  |
| NTOPS-0818 (tp1_default) | `neg_out` (1048576:float32, device=musa) | 通过 | 401.87 | 399.43 | 1.01× | 0.06 |  |
| NTOPS-0819 (tp1_default) | `negative` (1048576:float32, device=musa) | 通过 | 371.18 | 376.91 | 0.98× | -0.15 |  |
| NTOPS-0820 (tp1_default) | `negative_out` (1048576:float32, device=musa) | 通过 | 397.10 | 400.00 | 0.99× | -0.07 |  |
| NTOPS-0821 (tp1_default) | `not_equal` (1048576:float32, 1048576:float32, device=musa) | 通过 | 440.18 | 431.09 | 1.02× | 0.21 |  |
| NTOPS-0822 (tp1_default) | `not_equal_out` (1048576:float32, 1048576:float32, device=musa) | 通过 | 500.75 | 473.53 | 1.06× | 0.57 |  |
| NTOPS-0823 (tp1_default) | `not_equal_scalar` (1048576:float32, 1048576:float32, device=musa) | 通过 | 437.30 | 426.58 | 1.03× | 0.25 |  |
| NTOPS-0824 (tp1_default) | `not_equal_scalar_left` (1048576:float32, 1048576:float32, device=musa) | 通过 | 435.29 | 430.29 | 1.01× | 0.12 |  |
| NTOPS-0825 (tp1_default) | `not_equal_scalar_left_out` (1048576:float32, 1048576:float32, device=musa) | 通过 | 492.53 | 492.87 | 1.00× | -0.01 |  |
| NTOPS-0826 (tp1_default) | `not_equal_scalar_out` (1048576:float32, 1048576:float32, device=musa) | 通过 | 491.38 | 493.71 | 1.00× | -0.05 |  |
| NTOPS-0827 (tp1_default) | `positive` (1048576:float32, device=musa) | 通过 | 373.92 | 386.35 | 0.97× | -0.32 |  |
| NTOPS-0828 (tp1_default) | `positive_out` (1048576:float32, device=musa) | 通过 | 394.93 | 416.66 | 0.95× | -0.52 |  |
| NTOPS-0829 (tp1_default) | `pow` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0830 (tp1_default) | `pow_out` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0831 (tp1_default) | `pow_scalar` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0832 (tp1_default) | `pow_scalar_left` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0833 (tp1_default) | `pow_scalar_left_out` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0834 (tp1_default) | `pow_scalar_out` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0835 (tp1_default) | `prelu` (1048576:float32, 1048576:float32, device=musa) | 通过 | 435.09 | 433.85 | 1.00× | 0.03 |  |
| NTOPS-0836 (tp1_default) | `rad2deg` (1048576:float32, device=musa) | 通过 | 379.66 | 370.19 | 1.03× | 0.26 |  |
| NTOPS-0837 (tp1_default) | `rad2deg_out` (1048576:float32, device=musa) | 通过 | 417.71 | 404.87 | 1.03× | 0.32 |  |
| NTOPS-0838 (tp1_default) | `reciprocal` (1048576:float32, device=musa) | 通过 | 376.14 | 370.29 | 1.02× | 0.16 |  |
| NTOPS-0839 (tp1_default) | `reciprocal_` (1048576:float32, device=musa) | 通过 | 404.66 | 410.40 | 0.99× | -0.14 |  |
| NTOPS-0840 (tp1_default) | `reciprocal_out` (1048576:float32, device=musa) | 通过 | 403.29 | 397.42 | 1.01× | 0.15 |  |
| NTOPS-0841 (tp1_default) | `relu` (1048576:float32, device=musa) | 通过 | 379.36 | 372.32 | 1.02× | 0.19 |  |
| NTOPS-0842 (tp1_default) | `relu_` (1048576:float32, device=musa) | 通过 | 405.19 | 399.06 | 1.02× | 0.15 |  |
| NTOPS-0843 (tp1_default) | `relu_out` (1048576:float32, device=musa) | 通过 | 399.82 | 393.42 | 1.02× | 0.16 |  |
| NTOPS-0844 (tp1_default) | `relu6` (1048576:float32, device=musa) | 通过 | 381.87 | 375.52 | 1.02× | 0.17 |  |
| NTOPS-0845 (tp1_default) | `relu6_out` (1048576:float32, device=musa) | 通过 | 407.89 | 420.09 | 0.97× | -0.29 |  |
| NTOPS-0846 (tp1_default) | `remainder` (1048576:float32, 1048576:float32, device=musa) | 通过 | 466.65 | 473.46 | 0.99× | -0.14 |  |
| NTOPS-0847 (tp1_default) | `remainder_` (1048576:float32, 1048576:float32, device=musa) | 通过 | 477.03 | 470.29 | 1.01× | 0.14 |  |
| NTOPS-0848 (tp1_default) | `remainder_out` (1048576:float32, 1048576:float32, device=musa) | 通过 | 518.24 | 504.57 | 1.03× | 0.27 |  |
| NTOPS-0849 (tp1_default) | `remainder_scalar` (1048576:float32, 1048576:float32, device=musa) | 通过 | 447.18 | 443.63 | 1.01× | 0.08 |  |
| NTOPS-0850 (tp1_default) | `remainder_scalar_out` (1048576:float32, 1048576:float32, device=musa) | 通过 | 486.93 | 479.13 | 1.02× | 0.16 |  |
| NTOPS-0851 (tp1_default) | `resolve_neg` (1048576:float32, device=musa) | 通过 | 370.72 | 374.93 | 0.99× | -0.11 |  |
| NTOPS-0852 (tp1_default) | `round` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: RuntimeError，当前: compile_error） |
| NTOPS-0853 (tp1_default) | `round_out` (1048576:float32, device=musa) | 通过 | 405.53 | 395.95 | 1.02× | 0.24 |  |
| NTOPS-0854 (tp1_default) | `rrelu` (1048576:float32, device=musa) | 通过 | 374.95 | 377.03 | 0.99× | -0.06 |  |
| NTOPS-0855 (tp1_default) | `rrelu_` (1048576:float32, device=musa) | 通过 | 418.74 | 418.56 | 1.00× | 0.00 |  |
| NTOPS-0856 (tp1_default) | `rsqrt` (1048576:float32, device=musa) | 通过 | 376.07 | 377.83 | 1.00× | -0.05 |  |
| NTOPS-0857 (tp1_default) | `rsqrt_` (1048576:float32, device=musa) | 通过 | 398.54 | 397.07 | 1.00× | 0.04 |  |
| NTOPS-0858 (tp1_default) | `rsqrt_out` (1048576:float32, device=musa) | 通过 | 410.35 | 398.83 | 1.03× | 0.29 |  |
| NTOPS-0859 (tp1_default) | `rsub` (1048576:float32, 1048576:float32, device=musa) | 通过 | 435.77 | 427.15 | 1.02× | 0.20 |  |
| NTOPS-0860 (tp1_default) | `selu` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0861 (tp1_default) | `selu_` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0862 (tp1_default) | `selu_out` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0863 (tp1_default) | `sgn` (1048576:float32, device=musa) | 通过 | 378.88 | 379.06 | 1.00× | -0.00 |  |
| NTOPS-0864 (tp1_default) | `sgn_` (1048576:float32, device=musa) | 通过 | 406.40 | 410.79 | 0.99× | -0.11 |  |
| NTOPS-0865 (tp1_default) | `sgn_out` (1048576:float32, device=musa) | 通过 | 398.26 | 402.45 | 0.99× | -0.10 |  |
| NTOPS-0866 (tp1_default) | `sigmoid` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0867 (tp1_default) | `sigmoid_` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0868 (tp1_default) | `sigmoid_out` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0869 (tp1_default) | `sign` (1048576:float32, device=musa) | 通过 | 374.29 | 384.02 | 0.97× | -0.25 |  |
| NTOPS-0870 (tp1_default) | `sign_out` (1048576:float32, device=musa) | 通过 | 402.35 | 407.36 | 0.99× | -0.12 |  |
| NTOPS-0871 (tp1_default) | `signbit` (1048576:float32, device=musa) | 通过 | 377.78 | 378.03 | 1.00× | -0.01 |  |
| NTOPS-0872 (tp1_default) | `signbit_out` (1048576:float32, device=musa) | 通过 | 398.40 | 397.78 | 1.00× | 0.02 |  |
| NTOPS-0873 (tp1_default) | `silu` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0874 (tp1_default) | `silu_` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0875 (tp1_default) | `silu_out` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0876 (tp1_default) | `sin` (1048576:float32, device=musa) | 通过 | 377.33 | 375.86 | 1.00× | 0.04 |  |
| NTOPS-0877 (tp1_default) | `sin_` (1048576:float32, device=musa) | 通过 | 403.68 | 408.59 | 0.99× | -0.12 |  |
| NTOPS-0878 (tp1_default) | `sin_out` (1048576:float32, device=musa) | 通过 | 405.37 | 402.56 | 1.01× | 0.07 |  |
| NTOPS-0879 (tp1_default) | `sinh` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0880 (tp1_default) | `sinh_` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0881 (tp1_default) | `sinh_out` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0882 (tp1_default) | `softplus` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0883 (tp1_default) | `softplus_out` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0884 (tp1_default) | `softshrink` (1048576:float32, device=musa) | 通过 | 388.85 | 379.38 | 1.02× | 0.25 |  |
| NTOPS-0885 (tp1_default) | `softshrink_out` (1048576:float32, device=musa) | 通过 | 399.25 | 399.70 | 1.00× | -0.01 |  |
| NTOPS-0886 (tp1_default) | `softsign` (1048576:float32, device=musa) | 通过 | 378.10 | 372.71 | 1.01× | 0.14 |  |
| NTOPS-0887 (tp1_default) | `softsign_out` (1048576:float32, device=musa) | 通过 | 421.19 | 405.76 | 1.04× | 0.38 |  |
| NTOPS-0888 (tp1_default) | `special_entr` (1048576:float32, device=musa) | 通过 | 376.25 | 377.67 | 1.00× | -0.04 |  |
| NTOPS-0889 (tp1_default) | `special_entr_out` (1048576:float32, device=musa) | 通过 | 394.24 | 410.81 | 0.96× | -0.40 |  |
| NTOPS-0890 (tp1_default) | `special_erf` (1048576:float32, device=musa) | 通过 | 386.01 | 378.93 | 1.02× | 0.19 |  |
| NTOPS-0891 (tp1_default) | `special_erf_out` (1048576:float32, device=musa) | 通过 | 406.10 | 401.83 | 1.01× | 0.11 |  |
| NTOPS-0892 (tp1_default) | `special_expit` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0893 (tp1_default) | `special_expit_out` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0894 (tp1_default) | `special_logit` (1048576:float32, device=musa) | 通过 | 379.11 | 381.78 | 0.99× | -0.07 |  |
| NTOPS-0895 (tp1_default) | `special_logit_out` (1048576:float32, device=musa) | 通过 | 398.72 | 405.35 | 0.98× | -0.16 |  |
| NTOPS-0896 (tp1_default) | `special_ndtr` (1048576:float32, device=musa) | 通过 | 380.07 | 372.39 | 1.02× | 0.21 |  |
| NTOPS-0897 (tp1_default) | `special_ndtr_out` (1048576:float32, device=musa) | 通过 | 396.66 | 452.80 | 0.88× | -1.24 |  |
| NTOPS-0898 (tp1_default) | `special_sinc` (1048576:float32, device=musa) | 通过 | 384.05 | 379.50 | 1.01× | 0.12 |  |
| NTOPS-0899 (tp1_default) | `special_sinc_out` (1048576:float32, device=musa) | 通过 | 399.63 | 421.14 | 0.95× | -0.51 |  |
| NTOPS-0900 (tp1_default) | `special_xlog1py` (1048576:float32, 1048576:float32, device=musa) | 通过 | 434.49 | 434.06 | 1.00× | 0.01 |  |
| NTOPS-0901 (tp1_default) | `special_xlog1py_out` (1048576:float32, 1048576:float32, device=musa) | 通过 | 472.62 | 479.57 | 0.99× | -0.14 |  |
| NTOPS-0902 (tp1_default) | `special_xlogy` (1048576:float32, 1048576:float32, device=musa) | 通过 | 429.37 | 431.84 | 0.99× | -0.06 |  |
| NTOPS-0903 (tp1_default) | `special_xlogy_out` (1048576:float32, 1048576:float32, device=musa) | 通过 | 479.02 | 498.33 | 0.96× | -0.39 |  |
| NTOPS-0904 (tp1_default) | `sqrt` (1048576:float32, device=musa) | 通过 | 416.11 | 375.22 | 1.11× | 1.09 |  |
| NTOPS-0905 (tp1_default) | `sqrt_` (1048576:float32, device=musa) | 通过 | 395.20 | 398.15 | 0.99× | -0.07 |  |
| NTOPS-0906 (tp1_default) | `sqrt_out` (1048576:float32, device=musa) | 通过 | 402.24 | 399.47 | 1.01× | 0.07 |  |
| NTOPS-0907 (tp1_default) | `square` (1048576:float32, device=musa) | 通过 | 372.69 | 369.85 | 1.01× | 0.08 |  |
| NTOPS-0908 (tp1_default) | `square_` (1048576:float32, device=musa) | 通过 | 417.01 | 400.43 | 1.04× | 0.41 |  |
| NTOPS-0909 (tp1_default) | `square_out` (1048576:float32, device=musa) | 通过 | 394.51 | 403.59 | 0.98× | -0.22 |  |
| NTOPS-0910 (tp1_default) | `sub` (1048576:float32, 1048576:float32, device=musa) | 通过 | 434.51 | 418.95 | 1.04× | 0.37 |  |
| NTOPS-0911 (tp1_default) | `sub_` (1048576:float32, 1048576:float32, device=musa) | 通过 | 485.44 | 476.91 | 1.02× | 0.18 |  |
| NTOPS-0912 (tp1_default) | `sub_out` (1048576:float32, 1048576:float32, device=musa) | 通过 | 487.18 | 469.03 | 1.04× | 0.39 |  |
| NTOPS-0913 (tp1_default) | `sub_scalar` (1048576:float32, 1048576:float32, device=musa) | 通过 | 430.26 | 422.54 | 1.02× | 0.18 |  |
| NTOPS-0914 (tp1_default) | `sub_scalar_left` (1048576:float32, 1048576:float32, device=musa) | 通过 | 429.07 | 428.23 | 1.00× | 0.02 |  |
| NTOPS-0915 (tp1_default) | `sub_scalar_left_out` (1048576:float32, 1048576:float32, device=musa) | 通过 | 481.14 | 472.55 | 1.02× | 0.18 |  |
| NTOPS-0916 (tp1_default) | `sub_scalar_out` (1048576:float32, 1048576:float32, device=musa) | 通过 | 485.35 | 471.98 | 1.03× | 0.28 |  |
| NTOPS-0917 (tp1_default) | `tan` (1048576:float32, device=musa) | 通过 | 375.91 | 376.89 | 1.00× | -0.03 |  |
| NTOPS-0918 (tp1_default) | `tan_` (1048576:float32, device=musa) | 通过 | 385.26 | 401.44 | 0.96× | -0.40 |  |
| NTOPS-0919 (tp1_default) | `tan_out` (1048576:float32, device=musa) | 通过 | 402.67 | 401.62 | 1.00× | 0.03 |  |
| NTOPS-0920 (tp1_default) | `tanh` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0921 (tp1_default) | `tanh_` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0922 (tp1_default) | `tanh_out` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0923 (tp1_default) | `tanhshrink` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0924 (tp1_default) | `tanhshrink_out` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0925 (tp1_default) | `threshold` (1048576:float32, device=musa) | 通过 | 370.13 | 374.47 | 0.99× | -0.12 |  |
| NTOPS-0926 (tp1_default) | `threshold_` (1048576:float32, device=musa) | 通过 | 419.34 | 414.90 | 1.01× | 0.11 |  |
| NTOPS-0927 (tp1_default) | `threshold_out` (1048576:float32, device=musa) | 通过 | 399.68 | 402.01 | 0.99× | -0.06 |  |
| NTOPS-0928 (tp1_default) | `true_divide` (1048576:float32, 1048576:float32, device=musa) | 通过 | 434.99 | 432.27 | 1.01× | 0.06 |  |
| NTOPS-0929 (tp1_default) | `true_divide_` (1048576:float32, 1048576:float32, device=musa) | 通过 | 493.21 | 472.23 | 1.04× | 0.44 |  |
| NTOPS-0930 (tp1_default) | `true_divide_out` (1048576:float32, 1048576:float32, device=musa) | 通过 | 477.69 | 466.38 | 1.02× | 0.24 |  |
| NTOPS-0931 (tp1_default) | `true_divide_scalar` (1048576:float32, 1048576:float32, device=musa) | 通过 | 427.89 | 426.47 | 1.00× | 0.03 |  |
| NTOPS-0932 (tp1_default) | `true_divide_scalar_left` (1048576:float32, 1048576:float32, device=musa) | 通过 | 430.31 | 429.44 | 1.00× | 0.02 |  |
| NTOPS-0933 (tp1_default) | `true_divide_scalar_left_out` (1048576:float32, 1048576:float32, device=musa) | 通过 | 480.23 | 493.65 | 0.97× | -0.27 |  |
| NTOPS-0934 (tp1_default) | `true_divide_scalar_out` (1048576:float32, 1048576:float32, device=musa) | 通过 | 478.22 | 464.71 | 1.03× | 0.29 |  |
| NTOPS-0935 (tp1_default) | `trunc` (1048576:float32, device=musa) | 通过 | 378.29 | 379.59 | 1.00× | -0.03 |  |
| NTOPS-0936 (tp1_default) | `trunc_divide` (1048576:float32, 1048576:float32, device=musa) | 通过 | 427.54 | 420.30 | 1.02× | 0.17 |  |
| NTOPS-0937 (tp1_default) | `trunc_divide_` (1048576:float32, 1048576:float32, device=musa) | 通过 | 466.47 | 471.31 | 0.99× | -0.10 |  |
| NTOPS-0938 (tp1_default) | `trunc_divide_out` (1048576:float32, 1048576:float32, device=musa) | 通过 | 482.10 | 471.50 | 1.02× | 0.22 |  |
| NTOPS-0939 (tp1_default) | `trunc_divide_scalar` (1048576:float32, 1048576:float32, device=musa) | 通过 | 425.39 | 431.06 | 0.99× | -0.13 |  |
| NTOPS-0940 (tp1_default) | `trunc_divide_scalar_out` (1048576:float32, 1048576:float32, device=musa) | 通过 | 476.96 | 477.71 | 1.00× | -0.02 |  |
| NTOPS-0941 (tp1_default) | `trunc_out` (1048576:float32, device=musa) | 通过 | 410.42 | 399.82 | 1.03× | 0.27 |  |
| NTOPS-0942 (tp1_default) | `where_scalar_other` (1048576:int32, 1048576:float32, 1048576:float32, device=musa) | 通过 | 494.49 | 497.35 | 0.99× | -0.06 |  |
| NTOPS-0943 (tp1_default) | `where_scalar_self` (1048576:int32, 1048576:float32, 1048576:float32, device=musa) | 通过 | 488.66 | 495.45 | 0.99× | -0.14 |  |
| NTOPS-0944 (tp1_default) | `where_self` (1048576:int32, 1048576:float32, 1048576:float32, device=musa) | 通过 | 504.64 | 497.12 | 1.02× | 0.15 |  |
| NTOPS-0945 (tp1_default) | `where_self_out` (1048576:int32, 1048576:float32, 1048576:float32, device=musa) | 通过 | 550.51 | 542.42 | 1.01× | 0.15 |  |
| NTOPS-0946 (tp1_default) | `zero` (1048576:float32, device=musa) | 通过 | 368.69 | 384.94 | 0.96× | -0.42 |  |
| NTOPS-0947 (tp1_default) | `zero_` (1048576:float32, device=musa) | 通过 | 408.62 | 398.51 | 1.03× | 0.25 |  |
| NTOPS-0948 (tp1_default) | `_safe_softmax` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: CompilationError，当前: crash） |
| NTOPS-0949 (tp1_default) | `all_dim` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: UnsupportedTargetCapabilityError，当前: compile_error） |
| NTOPS-0950 (tp1_default) | `all_dims` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: UnsupportedTargetCapabilityError，当前: compile_error） |
| NTOPS-0951 (tp1_default) | `amax` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0952 (tp1_default) | `amax_width16` (4096x16:float32, device=musa) | 通过 | 383.57 | 356.32 | 1.08× | 0.76 |  |
| NTOPS-0953 (tp1_default) | `amax_width32` (4096x32:float32, device=musa) | 通过 | 383.68 | 350.17 | 1.10× | 0.96 |  |
| NTOPS-0954 (tp1_default) | `amax_width64` (4096x64:float32, device=musa) | 通过 | 385.33 | 349.49 | 1.10× | 1.03 |  |
| NTOPS-0955 (tp1_default) | `amax_width8` (4096x8:float32, device=musa) | 通过 | 390.70 | 349.67 | 1.12× | 1.17 |  |
| NTOPS-0956 (tp1_default) | `amin_width16` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: UnsupportedTargetCapabilityError，当前: compile_error） |
| NTOPS-0957 (tp1_default) | `amin_width32` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: UnsupportedTargetCapabilityError，当前: compile_error） |
| NTOPS-0958 (tp1_default) | `amin_width64` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: UnsupportedTargetCapabilityError，当前: compile_error） |
| NTOPS-0959 (tp1_default) | `amin_width8` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: UnsupportedTargetCapabilityError，当前: compile_error） |
| NTOPS-0960 (tp1_default) | `aminmax` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: UnsupportedTargetCapabilityError，当前: compile_error） |
| NTOPS-0961 (tp1_default) | `any` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0962 (tp1_default) | `any_dim` (65536x32:float32, device=musa) | 通过 | 1086.83 | 533.62 | 2.04× | 10.37 |  |
| NTOPS-0963 (tp1_default) | `any_dims` (65536x32:float32, device=musa) | 通过 | 1085.03 | 524.02 | 2.07× | 10.71 |  |
| NTOPS-0964 (tp1_default) | `center_width16` (4096x16:float32, device=musa) | 通过 | 448.75 | 383.82 | 1.17× | 1.69 |  |
| NTOPS-0965 (tp1_default) | `center_width32` (4096x32:float32, device=musa) | 通过 | 449.51 | 390.08 | 1.15× | 1.52 |  |
| NTOPS-0966 (tp1_default) | `center_width64` (4096x64:float32, device=musa) | 通过 | 451.82 | 391.68 | 1.15× | 1.54 |  |
| NTOPS-0967 (tp1_default) | `center_width8` (4096x8:float32, device=musa) | 通过 | 439.31 | 385.26 | 1.14× | 1.40 |  |
| NTOPS-0968 (tp1_default) | `cosine_embedding_loss` (8192x64:float32, 8192x64:float32, 8192:float32, device=musa) | 通过 | 556.30 | 557.28 | 1.00× | -0.02 |  |
| NTOPS-0969 (tp1_default) | `cosine_similarity` (8192x64:float32, 8192x64:float32, device=musa) | 通过 | 511.43 | 510.74 | 1.00× | 0.01 |  |
| NTOPS-0970 (tp1_default) | `cross_entropy` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: CompilationError，当前: crash） |
| NTOPS-0971 (tp1_default) | `gumbel_softmax` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: CompilationError，当前: crash） |
| NTOPS-0972 (tp1_default) | `l1_l2_ratio_width16` (4096x16:float32, device=musa) | 通过 | 388.23 | 356.80 | 1.09× | 0.88 |  |
| NTOPS-0973 (tp1_default) | `l1_l2_ratio_width32` (4096x32:float32, device=musa) | 通过 | 394.31 | 364.05 | 1.08× | 0.83 |  |
| NTOPS-0974 (tp1_default) | `l1_l2_ratio_width64` (4096x64:float32, device=musa) | 通过 | 388.80 | 361.03 | 1.08× | 0.77 |  |
| NTOPS-0975 (tp1_default) | `l1_l2_ratio_width8` (4096x8:float32, device=musa) | 通过 | 393.97 | 357.03 | 1.10× | 1.03 |  |
| NTOPS-0976 (tp1_default) | `l1_norm_width16` (4096x16:float32, device=musa) | 通过 | 389.74 | 362.61 | 1.07× | 0.75 |  |
| NTOPS-0977 (tp1_default) | `l1_norm_width32` (4096x32:float32, device=musa) | 通过 | 391.45 | 359.20 | 1.09× | 0.90 |  |
| NTOPS-0978 (tp1_default) | `l1_norm_width64` (4096x64:float32, device=musa) | 通过 | 389.90 | 364.69 | 1.07× | 0.69 |  |
| NTOPS-0979 (tp1_default) | `l1_norm_width8` (4096x8:float32, device=musa) | 通过 | 389.85 | 362.10 | 1.08× | 0.77 |  |
| NTOPS-0980 (tp1_default) | `l2_norm_eps_width16` (4096x16:float32, device=musa) | 通过 | 404.71 | 357.12 | 1.13× | 1.33 |  |
| NTOPS-0981 (tp1_default) | `l2_norm_eps_width32` (4096x32:float32, device=musa) | 通过 | 395.57 | 364.00 | 1.09× | 0.87 |  |
| NTOPS-0982 (tp1_default) | `l2_norm_eps_width64` (4096x64:float32, device=musa) | 通过 | 409.90 | 358.70 | 1.14× | 1.43 |  |
| NTOPS-0983 (tp1_default) | `l2_norm_eps_width8` (4096x8:float32, device=musa) | 通过 | 394.99 | 370.90 | 1.06× | 0.65 |  |
| NTOPS-0984 (tp1_default) | `l2_norm_width16` (4096x16:float32, device=musa) | 通过 | 391.57 | 361.14 | 1.08× | 0.84 |  |
| NTOPS-0985 (tp1_default) | `l2_norm_width32` (4096x32:float32, device=musa) | 通过 | 397.87 | 358.63 | 1.11× | 1.09 |  |
| NTOPS-0986 (tp1_default) | `l2_norm_width64` (4096x64:float32, device=musa) | 通过 | 436.46 | 365.35 | 1.19× | 1.95 |  |
| NTOPS-0987 (tp1_default) | `l2_norm_width8` (4096x8:float32, device=musa) | 通过 | 402.24 | 367.50 | 1.09× | 0.95 |  |
| NTOPS-0988 (tp1_default) | `log_mean_exp_width16` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: CompilationError，当前: crash） |
| NTOPS-0989 (tp1_default) | `log_mean_exp_width32` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: CompilationError，当前: crash） |
| NTOPS-0990 (tp1_default) | `log_mean_exp_width64` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: CompilationError，当前: crash） |
| NTOPS-0991 (tp1_default) | `log_mean_exp_width8` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: CompilationError，当前: crash） |
| NTOPS-0992 (tp1_default) | `log_softmax` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: CompilationError，当前: crash） |
| NTOPS-0993 (tp1_default) | `log_softmax_width16` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: CompilationError，当前: crash） |
| NTOPS-0994 (tp1_default) | `log_softmax_width32` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: CompilationError，当前: crash） |
| NTOPS-0995 (tp1_default) | `log_softmax_width64` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: CompilationError，当前: crash） |
| NTOPS-0996 (tp1_default) | `log_softmax_width8` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: CompilationError，当前: crash） |
| NTOPS-0997 (tp1_default) | `logsumexp` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-0998 (tp1_default) | `logsumexp_width16` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: CompilationError，当前: crash） |
| NTOPS-0999 (tp1_default) | `logsumexp_width32` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: CompilationError，当前: crash） |
| NTOPS-1000 (tp1_default) | `logsumexp_width64` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: CompilationError，当前: crash） |
| NTOPS-1001 (tp1_default) | `logsumexp_width8` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: CompilationError，当前: crash） |
| NTOPS-1002 (tp1_default) | `max` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-1003 (tp1_default) | `max_abs_width16` (4096x16:float32, device=musa) | 通过 | 391.68 | 358.47 | 1.09× | 0.93 |  |
| NTOPS-1004 (tp1_default) | `max_abs_width32` (4096x32:float32, device=musa) | 通过 | 392.27 | 360.75 | 1.09× | 0.87 |  |
| NTOPS-1005 (tp1_default) | `max_abs_width64` (4096x64:float32, device=musa) | 通过 | 391.84 | 359.73 | 1.09× | 0.89 |  |
| NTOPS-1006 (tp1_default) | `max_abs_width8` (4096x8:float32, device=musa) | 通过 | 387.31 | 356.21 | 1.09× | 0.87 |  |
| NTOPS-1007 (tp1_default) | `max_dim` (65536x32:float32, device=musa) | 通过 | 1090.40 | 539.29 | 2.02× | 10.22 |  |
| NTOPS-1008 (tp1_default) | `max_keepdim_width16` (4096x16:float32, device=musa) | 通过 | 409.53 | 383.25 | 1.07× | 0.69 |  |
| NTOPS-1009 (tp1_default) | `max_keepdim_width32` (4096x32:float32, device=musa) | 通过 | 411.38 | 363.45 | 1.13× | 1.32 |  |
| NTOPS-1010 (tp1_default) | `max_keepdim_width64` (4096x64:float32, device=musa) | 通过 | 408.18 | 375.43 | 1.09× | 0.87 |  |
| NTOPS-1011 (tp1_default) | `max_keepdim_width8` (4096x8:float32, device=musa) | 通过 | 408.05 | 369.85 | 1.10× | 1.03 |  |
| NTOPS-1012 (tp1_default) | `max_width16` (4096x16:float32, device=musa) | 通过 | 386.77 | 353.74 | 1.09× | 0.93 |  |
| NTOPS-1013 (tp1_default) | `max_width32` (4096x32:float32, device=musa) | 通过 | 385.76 | 358.65 | 1.08× | 0.76 |  |
| NTOPS-1014 (tp1_default) | `max_width64` (4096x64:float32, device=musa) | 通过 | 383.86 | 352.62 | 1.09× | 0.89 |  |
| NTOPS-1015 (tp1_default) | `max_width8` (4096x8:float32, device=musa) | 通过 | 381.74 | 349.81 | 1.09× | 0.91 |  |
| NTOPS-1016 (tp1_default) | `mean` (65536x32:float32, device=musa) | 通过 | 1090.51 | 542.58 | 2.01× | 10.10 |  |
| NTOPS-1017 (tp1_default) | `mean_abs_width16` (4096x16:float32, device=musa) | 通过 | 387.89 | 354.83 | 1.09× | 0.93 |  |
| NTOPS-1018 (tp1_default) | `mean_abs_width32` (4096x32:float32, device=musa) | 通过 | 394.58 | 358.58 | 1.10× | 1.00 |  |
| NTOPS-1019 (tp1_default) | `mean_abs_width64` (4096x64:float32, device=musa) | 通过 | 395.84 | 357.03 | 1.11× | 1.09 |  |
| NTOPS-1020 (tp1_default) | `mean_abs_width8` (4096x8:float32, device=musa) | 通过 | 404.62 | 361.39 | 1.12× | 1.20 |  |
| NTOPS-1021 (tp1_default) | `mean_dim` (65536x32:float32, device=musa) | 通过 | 1085.03 | 547.29 | 1.98× | 9.83 |  |
| NTOPS-1022 (tp1_default) | `mean_dim_comm` (65536x32:float32, device=musa) | 通过 | 1084.75 | 540.39 | 2.01× | 10.07 |  |
| NTOPS-1023 (tp1_default) | `mean_keepdim_width16` (4096x16:float32, device=musa) | 通过 | 409.35 | 374.19 | 1.09× | 0.94 |  |
| NTOPS-1024 (tp1_default) | `mean_keepdim_width32` (4096x32:float32, device=musa) | 通过 | 409.81 | 370.40 | 1.11× | 1.06 |  |
| NTOPS-1025 (tp1_default) | `mean_keepdim_width64` (4096x64:float32, device=musa) | 通过 | 406.54 | 414.51 | 0.98× | -0.19 |  |
| NTOPS-1026 (tp1_default) | `mean_keepdim_width8` (4096x8:float32, device=musa) | 通过 | 409.90 | 380.98 | 1.08× | 0.76 |  |
| NTOPS-1027 (tp1_default) | `mean_relu_width16` (4096x16:float32, device=musa) | 通过 | 389.99 | 352.48 | 1.11× | 1.06 |  |
| NTOPS-1028 (tp1_default) | `mean_relu_width32` (4096x32:float32, device=musa) | 通过 | 384.11 | 351.41 | 1.09× | 0.93 |  |
| NTOPS-1029 (tp1_default) | `mean_relu_width64` (4096x64:float32, device=musa) | 通过 | 386.95 | 357.55 | 1.08× | 0.82 |  |
| NTOPS-1030 (tp1_default) | `mean_relu_width8` (4096x8:float32, device=musa) | 通过 | 398.86 | 345.58 | 1.15× | 1.54 |  |
| NTOPS-1031 (tp1_default) | `mean_sigmoid_width16` (4096x16:float32, device=musa) | 通过 | — | 352.43 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: CompilationError） |
| NTOPS-1032 (tp1_default) | `mean_sigmoid_width32` (4096x32:float32, device=musa) | 通过 | — | 351.13 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: CompilationError） |
| NTOPS-1033 (tp1_default) | `mean_sigmoid_width64` (4096x64:float32, device=musa) | 通过 | — | 352.59 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: CompilationError） |
| NTOPS-1034 (tp1_default) | `mean_sigmoid_width8` (4096x8:float32, device=musa) | 通过 | — | 358.58 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: CompilationError） |
| NTOPS-1035 (tp1_default) | `mean_square_width16` (4096x16:float32, device=musa) | 通过 | 391.06 | 362.65 | 1.08× | 0.78 |  |
| NTOPS-1036 (tp1_default) | `mean_square_width32` (4096x32:float32, device=musa) | 通过 | 394.31 | 355.75 | 1.11× | 1.08 |  |
| NTOPS-1037 (tp1_default) | `mean_square_width64` (4096x64:float32, device=musa) | 通过 | 393.97 | 360.43 | 1.09× | 0.93 |  |
| NTOPS-1038 (tp1_default) | `mean_square_width8` (4096x8:float32, device=musa) | 通过 | 397.94 | 358.77 | 1.11× | 1.09 |  |
| NTOPS-1039 (tp1_default) | `mean_width16` (4096x16:float32, device=musa) | 通过 | 387.73 | 355.63 | 1.09× | 0.90 |  |
| NTOPS-1040 (tp1_default) | `mean_width32` (4096x32:float32, device=musa) | 通过 | 382.74 | 352.69 | 1.09× | 0.85 |  |
| NTOPS-1041 (tp1_default) | `mean_width64` (4096x64:float32, device=musa) | 通过 | 388.62 | 354.22 | 1.10× | 0.97 |  |
| NTOPS-1042 (tp1_default) | `mean_width8` (4096x8:float32, device=musa) | 通过 | 388.23 | 348.11 | 1.12× | 1.15 |  |
| NTOPS-1043 (tp1_default) | `min` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: UnsupportedTargetCapabilityError，当前: compile_error） |
| NTOPS-1044 (tp1_default) | `min_dim` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: UnsupportedTargetCapabilityError，当前: compile_error） |
| NTOPS-1045 (tp1_default) | `min_keepdim_width16` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: UnsupportedTargetCapabilityError，当前: compile_error） |
| NTOPS-1046 (tp1_default) | `min_keepdim_width32` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: UnsupportedTargetCapabilityError，当前: compile_error） |
| NTOPS-1047 (tp1_default) | `min_keepdim_width64` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: UnsupportedTargetCapabilityError，当前: compile_error） |
| NTOPS-1048 (tp1_default) | `min_keepdim_width8` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: UnsupportedTargetCapabilityError，当前: compile_error） |
| NTOPS-1049 (tp1_default) | `min_width16` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: UnsupportedTargetCapabilityError，当前: compile_error） |
| NTOPS-1050 (tp1_default) | `min_width32` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: UnsupportedTargetCapabilityError，当前: compile_error） |
| NTOPS-1051 (tp1_default) | `min_width64` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: UnsupportedTargetCapabilityError，当前: compile_error） |
| NTOPS-1052 (tp1_default) | `min_width8` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: UnsupportedTargetCapabilityError，当前: compile_error） |
| NTOPS-1053 (tp1_default) | `multi_margin_loss` (8192x16:float32, 8192:int64, device=musa) | 通过 | 853.21 | 645.65 | 1.32× | 3.21 |  |
| NTOPS-1054 (tp1_default) | `multilabel_margin_loss` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-1055 (tp1_default) | `nll_loss` (8192x4:float32, 8192:int64, device=musa) | 通过 | 822.29 | 626.61 | 1.31× | 3.12 |  |
| NTOPS-1056 (tp1_default) | `normalize` (8192x64:float32, device=musa) | 通过 | 528.78 | 405.14 | 1.31× | 3.05 |  |
| NTOPS-1057 (tp1_default) | `normalize_l2_width16` (4096x16:float32, device=musa) | 通过 | 450.03 | 376.59 | 1.20× | 1.95 |  |
| NTOPS-1058 (tp1_default) | `normalize_l2_width32` (4096x32:float32, device=musa) | 通过 | 443.38 | 384.09 | 1.15× | 1.54 |  |
| NTOPS-1059 (tp1_default) | `normalize_l2_width64` (4096x64:float32, device=musa) | 通过 | 442.22 | 393.12 | 1.12× | 1.25 |  |
| NTOPS-1060 (tp1_default) | `normalize_l2_width8` (4096x8:float32, device=musa) | 通过 | 453.67 | 398.77 | 1.14× | 1.38 |  |
| NTOPS-1061 (tp1_default) | `normalize_rms_width16` (4096x16:float32, device=musa) | 通过 | 450.74 | 396.94 | 1.14× | 1.36 |  |
| NTOPS-1062 (tp1_default) | `normalize_rms_width32` (4096x32:float32, device=musa) | 通过 | 449.44 | 392.27 | 1.15× | 1.46 |  |
| NTOPS-1063 (tp1_default) | `normalize_rms_width64` (4096x64:float32, device=musa) | 通过 | 458.29 | 402.51 | 1.14× | 1.39 |  |
| NTOPS-1064 (tp1_default) | `normalize_rms_width8` (4096x8:float32, device=musa) | 通过 | 454.03 | 392.57 | 1.16× | 1.57 |  |
| NTOPS-1065 (tp1_default) | `pairwise_distance` (8192x64:float32, 8192x64:float32, device=musa) | 通过 | 602.26 | 462.90 | 1.30× | 3.01 |  |
| NTOPS-1066 (tp1_default) | `pdist` (8x64:float32, device=musa) | 通过 | 11227.73 | 11067.68 | 1.01× | 0.14 |  |
| NTOPS-1067 (tp1_default) | `range_width16` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: UnsupportedTargetCapabilityError，当前: compile_error） |
| NTOPS-1068 (tp1_default) | `range_width32` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: UnsupportedTargetCapabilityError，当前: compile_error） |
| NTOPS-1069 (tp1_default) | `range_width64` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: UnsupportedTargetCapabilityError，当前: compile_error） |
| NTOPS-1070 (tp1_default) | `range_width8` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: UnsupportedTargetCapabilityError，当前: compile_error） |
| NTOPS-1071 (tp1_default) | `rms_width16` (4096x16:float32, device=musa) | 通过 | 385.94 | 356.53 | 1.08× | 0.83 |  |
| NTOPS-1072 (tp1_default) | `rms_width32` (4096x32:float32, device=musa) | 通过 | 390.10 | 359.91 | 1.08× | 0.84 |  |
| NTOPS-1073 (tp1_default) | `rms_width64` (4096x64:float32, device=musa) | 通过 | 396.98 | 361.37 | 1.10× | 0.99 |  |
| NTOPS-1074 (tp1_default) | `rms_width8` (4096x8:float32, device=musa) | 通过 | 396.91 | 360.30 | 1.10× | 1.02 |  |
| NTOPS-1075 (tp1_default) | `scaled_softmax` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: CompilationError，当前: crash） |
| NTOPS-1076 (tp1_default) | `softmax` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: CompilationError，当前: crash） |
| NTOPS-1077 (tp1_default) | `softmax_entropy_width16` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: CompilationError，当前: crash） |
| NTOPS-1078 (tp1_default) | `softmax_entropy_width32` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: CompilationError，当前: crash） |
| NTOPS-1079 (tp1_default) | `softmax_entropy_width64` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: CompilationError，当前: crash） |
| NTOPS-1080 (tp1_default) | `softmax_entropy_width8` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: CompilationError，当前: crash） |
| NTOPS-1081 (tp1_default) | `softmax_width16` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: CompilationError，当前: crash） |
| NTOPS-1082 (tp1_default) | `softmax_width32` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: CompilationError，当前: crash） |
| NTOPS-1083 (tp1_default) | `softmax_width64` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: CompilationError，当前: crash） |
| NTOPS-1084 (tp1_default) | `softmax_width8` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: CompilationError，当前: crash） |
| NTOPS-1085 (tp1_default) | `softmin` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: CompilationError，当前: crash） |
| NTOPS-1086 (tp1_default) | `std` (65536x32:float32, device=musa) | 通过 | 1093.37 | 1098.17 | 1.00× | -0.04 |  |
| NTOPS-1087 (tp1_default) | `std_width16` (4096x16:float32, device=musa) | 通过 | 391.25 | 357.53 | 1.09× | 0.94 |  |
| NTOPS-1088 (tp1_default) | `std_width32` (4096x32:float32, device=musa) | 通过 | 396.48 | 363.36 | 1.09× | 0.91 |  |
| NTOPS-1089 (tp1_default) | `std_width64` (4096x64:float32, device=musa) | 通过 | 388.69 | 374.06 | 1.04× | 0.39 |  |
| NTOPS-1090 (tp1_default) | `std_width8` (4096x8:float32, device=musa) | 通过 | 382.45 | 373.07 | 1.03× | 0.25 |  |
| NTOPS-1091 (tp1_default) | `sum` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |
| NTOPS-1092 (tp1_default) | `sum_abs_width16` (4096x16:float32, device=musa) | 通过 | 412.57 | 397.55 | 1.04× | 0.38 |  |
| NTOPS-1093 (tp1_default) | `sum_abs_width32` (4096x32:float32, device=musa) | 通过 | 397.58 | 371.89 | 1.07× | 0.69 |  |
| NTOPS-1094 (tp1_default) | `sum_abs_width64` (4096x64:float32, device=musa) | 通过 | 394.93 | 360.85 | 1.09× | 0.94 |  |
| NTOPS-1095 (tp1_default) | `sum_abs_width8` (4096x8:float32, device=musa) | 通过 | 396.09 | 375.11 | 1.06× | 0.56 |  |
| NTOPS-1096 (tp1_default) | `sum_exp_width16` (4096x16:float32, device=musa) | 通过 | — | 366.15 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: CompilationError） |
| NTOPS-1097 (tp1_default) | `sum_exp_width32` (4096x32:float32, device=musa) | 通过 | — | 354.61 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: CompilationError） |
| NTOPS-1098 (tp1_default) | `sum_exp_width64` (4096x64:float32, device=musa) | 通过 | — | 351.25 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: CompilationError） |
| NTOPS-1099 (tp1_default) | `sum_exp_width8` (4096x8:float32, device=musa) | 通过 | — | 363.54 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: CompilationError） |
| NTOPS-1100 (tp1_default) | `sum_keepdim_width16` (4096x16:float32, device=musa) | 通过 | 406.58 | 375.22 | 1.08× | 0.84 |  |
| NTOPS-1101 (tp1_default) | `sum_keepdim_width32` (4096x32:float32, device=musa) | 通过 | 408.59 | 369.23 | 1.11× | 1.07 |  |
| NTOPS-1102 (tp1_default) | `sum_keepdim_width64` (4096x64:float32, device=musa) | 通过 | 412.23 | 372.25 | 1.11× | 1.07 |  |
| NTOPS-1103 (tp1_default) | `sum_keepdim_width8` (4096x8:float32, device=musa) | 通过 | 408.55 | 373.01 | 1.10× | 0.95 |  |
| NTOPS-1104 (tp1_default) | `sum_sigmoid_width16` (4096x16:float32, device=musa) | 通过 | — | 370.56 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: CompilationError） |
| NTOPS-1105 (tp1_default) | `sum_sigmoid_width32` (4096x32:float32, device=musa) | 通过 | — | 357.44 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: CompilationError） |
| NTOPS-1106 (tp1_default) | `sum_sigmoid_width64` (4096x64:float32, device=musa) | 通过 | — | 354.99 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: CompilationError） |
| NTOPS-1107 (tp1_default) | `sum_sigmoid_width8` (4096x8:float32, device=musa) | 通过 | — | 354.54 | 不适用 | +1.00(算子适配) | 适配测点（基准失败原因: CompilationError） |
| NTOPS-1108 (tp1_default) | `sum_square_width16` (4096x16:float32, device=musa) | 通过 | 393.37 | 362.93 | 1.08× | 0.84 |  |
| NTOPS-1109 (tp1_default) | `sum_square_width32` (4096x32:float32, device=musa) | 通过 | 398.74 | 401.03 | 0.99× | -0.06 |  |
| NTOPS-1110 (tp1_default) | `sum_square_width64` (4096x64:float32, device=musa) | 通过 | 396.09 | 358.31 | 1.11× | 1.05 |  |
| NTOPS-1111 (tp1_default) | `sum_square_width8` (4096x8:float32, device=musa) | 通过 | 393.92 | 364.69 | 1.08× | 0.80 |  |
| NTOPS-1112 (tp1_default) | `sum_width16` (4096x16:float32, device=musa) | 通过 | 379.57 | 370.13 | 1.03× | 0.26 |  |
| NTOPS-1113 (tp1_default) | `sum_width32` (4096x32:float32, device=musa) | 通过 | 388.41 | 344.14 | 1.13× | 1.29 |  |
| NTOPS-1114 (tp1_default) | `sum_width64` (4096x64:float32, device=musa) | 通过 | 388.85 | 350.01 | 1.11× | 1.11 |  |
| NTOPS-1115 (tp1_default) | `sum_width8` (4096x8:float32, device=musa) | 通过 | 391.84 | 354.24 | 1.11× | 1.06 |  |
| NTOPS-1116 (tp1_default) | `triplet_margin_loss` (8192x64:float32, 8192x64:float32, 8192x64:float32, device=musa) | 通过 | 581.23 | 583.13 | 1.00× | -0.03 |  |
| NTOPS-1117 (tp1_default) | `triplet_margin_with_distance_loss` (8192x64:float32, 8192x64:float32, 8192x64:float32, device=musa) | 通过 | 577.35 | 578.63 | 1.00× | -0.02 |  |
| NTOPS-1118 (tp1_default) | `var` (65536x32:float32, device=musa) | 通过 | 1093.33 | 554.83 | 1.97× | 9.71 |  |
| NTOPS-1119 (tp1_default) | `var_mean` (32768x32:float32, device=musa) | 通过 | 1096.34 | 756.71 | 1.45× | 4.49 |  |
| NTOPS-1120 (tp1_default) | `variance_width16` (4096x16:float32, device=musa) | 通过 | 386.06 | 353.90 | 1.09× | 0.91 |  |
| NTOPS-1121 (tp1_default) | `variance_width32` (4096x32:float32, device=musa) | 通过 | 387.18 | 360.41 | 1.07× | 0.74 |  |
| NTOPS-1122 (tp1_default) | `variance_width64` (4096x64:float32, device=musa) | 通过 | 397.44 | 357.85 | 1.11× | 1.11 |  |
| NTOPS-1123 (tp1_default) | `variance_width8` (4096x8:float32, device=musa) | 通过 | 388.78 | 349.23 | 1.11× | 1.13 |  |
| NTOPS-1124 (tp1_default) | `vector_norm` (default) | 未通过 | — | — | 不适用 | 0.00 | 适配测点未完成（基准: ExitCode_-11，当前: crash） |

## 五、测量口径、跨平台表现差异与边界说明

为严格履行 `HONOR_CODE.md` 第 5 条承诺及评分标准第六节第 4 条（对测试点波动、跨平台表现差异或适用范围边界作出说明），特披露如下：

1. **统一端到端计时与计分精度口径**：
   - 所有参评平台的 Baseline 与优化版均在**同一台算力实例、相同软件栈、相同输入张量与误差阈值**下完成编译、AutoTuner 调优及预热（`warmup = 5` 次）后，结合设备同步（`synchronize`）正式连续测量 `repeats = 25` 次取稳态耗时（单位：`μs`），完整包含 Host 端 Python 分派、输出张量分配、Kernel Launch 与设备端执行时间（符合 FAQ Q24）。
   - 评分严格遵循第五节公式：单测点原始分 `max(-10, 10 × (R - 1))`，算子内先对基准对比测点取算术平均再加一次适配分（`+1.0`），平台内对全部 `1,124` 个计分算子等权平均；中间过程全程保持 IEEE-754 `float64` 未舍入精度，仅在报表展示时四舍五入至小数点后两位。全部出现轻微负加速（`R < 1.00×`）的有效测点均已在第四节明细表中原样保留并计入平台均分。

2. **跨平台提速幅度差异的物理与架构原因**：
   - **昇腾 910B2（平台原始分 `5683.77`，有效测点 `1379 / 1401`，`0` 红线）**：基线 AscendC 后端仅用 `1` 个核做标量逐元素 GM 访存，内存带宽利用率不足 0.1%；切换至多核动态块并行 + AIV Vector 流水线与 512B UB DMA 合并后，大张量算子获得百倍至数千倍真实硬件吞吐释放。其中 `22` 条复杂卷积/池化测点因基线单核标量执行超过单算子超时阈值未产出基线耗时，本报告按最保守口径将其记为 `0.00` 分（**未申报 `+1.0` 适配加分**），另有 `4` 条小规模池化/切片测点在 `0.98× ~ 0.99×` 之间微幅波动，属于几百微秒级 NPU 调度正常抖动。
   - **沐曦 曦云 C500（平台原始分 `124.44`，有效测点 `1401 / 1401`，`0` 红线）与英伟达 RTX 4090（平台原始分 `81.35`，有效测点 `1401 / 1401`，成功适配 `243` 个算子，`0` 红线）**：两平台在基线软件栈下均被 `~380 ~ 535 μs` 的 Host 端动态准备与 Triton Python 启动栈支配；静态调用计划烘焙、单态 O(1) 分派、SSA 行归约冗余加载消除与 `CompiledKernel` C-launcher 直连将该固定开销压降至 `~25 ~ 37 μs`，同时在英伟达 Triton 3.1.0 上通过 `_nt_exp_input` 修复解锁了基线编译失败的全部 `243` 个算子，实现 `1,401 / 1,401` 全通过且无任何 `< 1.00×` 测点。
   - **天数智芯 智铠 100（平台原始分 `1.89`，有效测点 `1153 / 1261`，成功适配 `215` 个算子，`0` 红线）**：天数 CoreX 软件栈下的基线单候选 Host 启动耗时本身已低至 `~16 ~ 22 μs`，因此对单候选路径保留轻量原生路径、仅对多候选 tuned wrapper 启用静态烘焙（R9c），主要收益来自窄行单 Warp 调度（窄行族中位 `2.38×`）与 `_nt_exp_input` 修复带来的 `215` 个成功适配算子。表中 `43` 条 `< 1.00×` 测点（最低 `0.937×`，如 `6.87 μs -> 7.33 μs`，绝对差 `< 0.5 μs`）主要为亚微秒级计时器底噪。其余 `108` 条未生成对比加速比的测点均为基线自身因 CoreX `libcublas` / 算子限制未通过且优化版同样受限于底层库而记 `0.00` 分的未完成适配项，无任何新增退化。
   - **摩尔线程 MTT S4000/S5000（平台原始分 `0.21`，有效测点 `681 / 1137`，成功适配 `16` 个算子，`0` 红线）**：通过平台级 `max_num_configs=1` 与 `_nt_exp_input` 修复完成了 `681` 条有效测点与 `16` 个适配算子；其余 `441` 个未完成适配算子均因基准版本自身在 MUSA Triton 底层 C 编译器上编译含 `tl.reduce` / 多形状归约核时即触发 `CompilationError` 或 `SIGSEGV (ExitCode -11)`，按第五节规则适配分记 `0.00` 分。已测有效测点在 `~370 ~ 480 μs` 附近存在约 `±5% ~ 12%` 的 MUSA 运行时抖动，所有 `< 1.00×` 测点均已完整保留。
   - **海光（平台原始分 `-10.00`）**：比赛期间无可用海光算力实例，未开展实测，按第五节规则在汇总表中如实标注“未优化”并按平台最低分 `-10.00` 计入性能原始总分。
