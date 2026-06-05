# Task 2: Row-wise Max Reduction Selftest

## 任务类型

归约 / 分块类算子 correctness test。

## 输入任务说明

要求 AI 智能体先阅读并遵循：

`skills/competition/ninetoothed-operator-skill/SKILL.md`

然后在当前 NineToothed 仓库中完成第二个自测任务：为 row-wise max 或 softmax / layernorm 类归约算子补充 correctness test。

要求包括：

1. 解析输入、输出、shape、dtype、归约维度和边界条件。
2. 阅读仓库中相似 reduction、tile、mask、tests 和 examples。
3. 只做最小补丁，不做无关重构。
4. 补 correctness test，并与 PyTorch 参考实现对齐。
5. 覆盖至少一个非 2 的幂维度或 block 边界场景。
6. 给出验证命令和测试结果。
7. 如果失败，记录失败现象、generated source 或 kernel 诊断路径、根因和 workaround。

## AI 执行摘要

AI 智能体先阅读了 skill，并探索 NineToothed 仓库中 reduction、tile、mask、tests 和 examples 的相关模式。

随后新增：

* `tests/test_rowwise_max.py`

该测试实现 row-wise max 归约 correctness test，并与 PyTorch `torch.max(input, dim=-1, keepdim=True)` 对齐。

## 产生的代码 / 补丁摘要

新增文件：

* `tests/test_rowwise_max.py`

核心实现模式：

* 使用 `@ninetoothed.jit`
* 使用 `Tensor(2, other=float("-inf")).tile((1, BLOCK_SIZE))`
* 使用 `ntl.max(input_row)` 做最后一维归约
* 使用 `BLOCK_SIZE = Symbol("BLOCK_SIZE", constexpr=True)`
* 调用时传入 `BLOCK_SIZE=input.shape[-1]`

设计理由：

* `other=float("-inf")` 用作 max 归约的 padding 单位元，避免越界位置影响最大值。
* `BLOCK_SIZE` 使用 `constexpr=True`，因为归约维度必须与输入最后一维精确匹配。
* 输出与 PyTorch 参考结果通过 `expand_as(input)` 对齐，便于和 kernel 输出 shape 比较。

## 测试覆盖

测试覆盖以下场景：

| 测试用例                                 |       输入规模 | 覆盖点                         |
| ------------------------------------ | ---------: | --------------------------- |
| `test_rowwise_max_non_power_of_two`  | 128 × 1000 | 非 2 的幂维度，tail block masking |
| `test_rowwise_max_odd_dimension`     |  256 × 781 | 奇数维度，不可整除边界                 |
| `test_rowwise_max_single_element`    |     64 × 1 | 单元素归约退化场景                   |
| `test_rowwise_max_single_row`        |   1 × 1024 | 单行输入，grid 只有一个 block        |
| `test_rowwise_max_large_non_aligned` | 1823 × 781 | 大规模非对齐输入                    |

dtype：

* `torch.float32`

device：

* CUDA

## Correctness 测试命令

```bash
python -m pytest tests/test_rowwise_max.py -v
```

## Correctness 测试结果

```text
5 passed in 1.89s
```

## 回归测试命令

```bash
python -m pytest tests/test_softmax.py tests/test_relu.py tests/test_rowwise_max.py -v
```

## 回归测试结果

```text
9 passed in 4.79s
```

## 失败现象与诊断

本任务未出现最终失败。新增 row-wise max 测试全部通过，且与已有 softmax / relu 测试一起运行时无回归。

## 根因判断

无失败根因。测试说明该 skill 能引导 AI 正确复用仓库中已有 reduction / softmax 风格，选择合适的 tile、padding 和 PyTorch reference 对齐方式。

## 修复或规避建议

无 workaround。后续如扩展到 softmax / layernorm 等更复杂归约，应继续检查：

* 数值稳定性；
* 非 2 的幂维度；
* tail mask；
* padding identity；
* generated source 中是否存在冗余 load/store 或错误 mask。

## 最终结论

本任务通过。skill 能引导 AI 完成归约 / 分块类算子的 correctness test，包括需求分析、仓库模式查阅、最小测试补丁、PyTorch reference 对齐、边界场景覆盖和验证闭环。

