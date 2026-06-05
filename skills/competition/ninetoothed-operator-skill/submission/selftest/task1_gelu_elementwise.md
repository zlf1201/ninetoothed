# Task 1: Elementwise / Broadcast Smoke Test

## 任务类型
逐元素 / 广播类算子 correctness test。

## 输入任务说明
要求 AI 智能体先阅读并遵循：

`skills/competition/ninetoothed-operator-skill/SKILL.md`

然后在当前 NineToothed 仓库中完成一个最小冒烟任务：为 broadcast add 或 relu 类逐元素算子补充 correctness test。

要求包括：
1. 解析输入、输出、shape、dtype、broadcast 和边界条件。
2. 阅读仓库中相似 arrangement、application、tests 和 examples。
3. 只做最小补丁，不做无关重构。
4. 补 correctness test，并与 PyTorch 或已有参考实现对齐。
5. 给出验证命令和测试结果。
6. 失败时记录失败现象、诊断路径、根因和下一步修复建议。

## AI 执行摘要
AI 智能体先阅读了 skill，并探索 NineToothed 仓库结构、相关 tests、tensor expand API、JIT decorator、matmul / add 等相似模式。

随后新增两个测试文件：
- `tests/test_relu.py`
- `tests/test_broadcast_add.py`

`test_relu.py` 使用 `@ninetoothed.jit` 和 `Tensor(1).tile((BLOCK_SIZE,))` 模式，实现 ReLU correctness test，并与 `torch.relu` 对齐。

`test_broadcast_add.py` 最终使用 `@ninetoothed.jit` 和 `Tensor(2).tile((BLOCK_SIZE, BLOCK_SIZE))` 模式，实现 matrix + vector 的 correctness test。由于直接使用 NineToothed expand/broadcast 时发现 generated source mask 问题，最终采用 Python 侧 `vector.unsqueeze(0).expand(m, -1).contiguous()` 作为 workaround，再传入 kernel。

## 产生的代码 / 补丁摘要
新增：
- `tests/test_relu.py`
- `tests/test_broadcast_add.py`

测试覆盖：
- ReLU size: 256, 1024, 98432
- Broadcast add shape: (32, 256), (128, 512), (100, 98432)
- dtype: float32
- device: CUDA

## Correctness 测试命令

```bash
python3 -m pytest tests/test_relu.py tests/test_broadcast_add.py -v
