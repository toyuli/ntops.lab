# 引用与参考（REFERENCE）

## 一、官方赛题基准仓库与锁定版本

| 项目 | 官方仓库 | 锁定基准 commit | 许可协议 |
| :--- | :--- | :--- | :--- |
| `ntops.lab`（参赛算子与测试规范基线） | `https://github.com/InfiniTensor/ntops.lab` | `17b1dbd602fbbc84f35a5d37849becf6d8d72532` | Apache-2.0 |
| `ninetoothed`（九齿编译器基线） | `https://github.com/InfiniTensor/ninetoothed` | `4295e9c767805b619418f9ab8d0692f186772b1b` | Apache-2.0 |

## 二、参赛提交分支与关联仓库

| 项目 | 提交分支仓库链接 | 作用说明 |
| :--- | :--- | :--- |
| `toyuli/ntops.lab`（主 PR 来源分支） | `https://github.com/toyuli/ntops.lab/tree/2026-autumn-toyuli-1-2` | 主 PR 提交分支（算子与测试源码树保持 `17b1dbd6` 零改动，附完整五平台实测报告 `PR_REPORT_1_2.md`、`HONOR_CODE.md` 与 `REFERENCE.md`） |
| `toyuli/ninetoothed`（关联编译器分支） | `https://github.com/toyuli/ninetoothed/tree/2026-autumn-toyuli-1-2` | 九齿编译器跨平台通用优化实现（CPython `tp_vectorcall` C++ 多态内联缓存启动器、SSA 归约与多维掩码区间化简、2D 多行块协同归约与周期 Kronecker-Delta 直接 gather 降级、运行时 6 平台硬件画像自动识别、AscendC 多核 AIV 向量流水线生成、国产异构后端适配） |

## 三、技术文档与异构软件栈参考资料

1. **NineToothed 官方代码与文档**：InfiniTensor `ninetoothed/compiler`（SSA IR、算术化简、缓存键）与 `ninetoothed/backends`（Triton / AscendC Emitter & Materializer）源码与设计文档。
2. **OpenAI Triton 与 CPython / PyTorch C++ 扩展接口文档**：Triton 3.0 ～ 3.6+ `@triton.jit` AST 生成器、`JITFunction._make_launcher` / `CompiledKernel` C-launcher 参数绑定约定、`knobs.runtime.launch_enter_hook`（`HookChain`）运行时回调契约，以及 CPython PEP 590 Vectorcall 协议（`Py_TPFLAGS_HAVE_VECTORCALL` / `PyType_FromSpecWithBases`）与 PyTorch `libtorch_python` `THPVariable_Unpack` C++ 张量元数据接口说明。
3. **华为昇腾 CANN / AscendC 编程指南**：CANN 9.0.0 AscendC `GetBlockIdx()` / `GetBlockNum()` 多核切分语义、Unified Buffer（UB）32B/512B DMA 对齐约束以及 AIV Vector 流水线指令（`Add`/`Mul`/`Exp`/`Ln`/`Compare`/`Select`）规范。
4. **沐曦（MetaX MACA / HPCC）软件栈文档**：曦云 C500 / C550 系列 GPU 上 MACA 3.2 与 HPCC 3.8.2.5（PyTorch 2.10.0 / Triton 3.6.0）软件栈、64-lane Wavefront 调度特性与 Kernel Launch 运行时接口约定。
5. **天数智芯（Iluvatar CoreX）软件栈文档**：智铠 100 / 天垓系列 GPU 上 CoreX CUDA 兼容层、Triton 代码生成约束与 `libcublas` 动态库查找路径约定。
6. **摩尔线程（Moore Threads MUSA）软件栈文档**：MTT S4000 / S5000 系列 GPU 上 `torch_musa` 与 MUSA Triton 编译器的自动调参候选约束与运行时行为说明。
7. **2026 秋季启元人工智能大赛官方规范**：《2026秋季启元人工智能大赛指南》《赛题1-2-九齿（NineToothed）编译器优化评分标准说明》《赛题1-2-算子测试清单.xlsx》及《服务器平台使用说明》。
