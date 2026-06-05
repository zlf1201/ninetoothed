# Task 3: Non-contiguous / Stride / Offset Selftest

## 任务类型

布局敏感算子 correctness test，覆盖 non-contiguous、stride 和 storage offset 场景。

## 输入任务说明

要求 AI 智能体先阅读并遵循：

`skills/competition/ninetoothed-operator-skill/SKILL.md`

然后在当前 NineToothed 仓库中完成第三个自测任务：为一个已有 elementwise 或 matmul 类算子补充 non-contiguous / stride / offset 输入 correctness test。

要求包括：

1. 解析输入、输出、shape、dtype、layout、stride 和 offset 风险。
2. 阅读仓库中相似 non-contiguous、stride、transpose、slice、load/store、tests 和 examples。
3. 只做最小补丁，不做无关重构。
4. 构造至少一种非连续输入，例如 transpose、slice、narrow、as_strided 或带 offset 的 view。
5. 与 PyTorch 参考结果对齐。
6. 给出验证命令和测试结果。
7. 如果失败，记录失败现象、stride / offset 诊断路径、根因和 workaround。

## AI 执行摘要

AI 智能体先阅读了 skill，并探索 NineToothed 仓库中与 non-contiguous、stride、transpose、slice、load/store 和测试相关的模式。

随后新增：

* `tests/test_relu_noncontiguous.py`

该测试以 ReLU 逐元素算子为对象，验证 NineToothed 在不同 stride、offset 和 non-contiguous layout 下的 correctness。

## 产生的代码 / 补丁摘要

新增文件：

* `tests/test_relu_noncontiguous.py`

核心实现包括：

* `relu(input)`：1D ReLU kernel，使用 `Tensor(1).tile((BLOCK_SIZE,))`
* `relu_2d(input)`：2D ReLU kernel，使用 `Tensor(2).tile((BLOCK_SIZE, BLOCK_SIZE))`
* 使用 `ntl.where(input > 0, input, 0)` 与 `torch.relu(input)` 对齐
* 输出使用 `torch.empty_like(input)`，使输出继承输入 shape / layout 相关信息

## Layout / Stride / Offset 风险分析

| 维度     | 分析                                            |
| ------ | --------------------------------------------- |
| 输入     | 1D 或 2D tensor，可能是 non-contiguous             |
| 输出     | `torch.empty_like(input)`，与输入 shape 对齐        |
| Shape  | 1D: `(N,)`；2D: `(M, N)`                       |
| Dtype  | `torch.float32`                               |
| Layout | 输入可能来自 transpose、slice、as_strided             |
| Stride | 可能出现 stride 不等于 contiguous 默认值                |
| Offset | `storage_offset != 0` 时需要正确处理 data pointer 偏移 |

AI 诊断认为 NineToothed 通过 stride 符号机制处理非连续布局：`stride_string(dim)` 生成 stride 符号，Torchifier 转为 `.stride(dim)`，最终通过 `data_ptr + offsets * stride` 形式进行指针计算，因此可以支持 non-contiguous 输入。

## 测试覆盖

| 测试用例                           | 非连续构造方式                                 | 覆盖点                           |
| ------------------------------ | --------------------------------------- | ----------------------------- |
| `test_relu_1d_stride_2`        | `torch.as_strided(storage, (N,), (2,))` | 1D 非单位 stride                 |
| `test_relu_1d_stride_2_offset` | `as_strided(..., storage_offset=10)`    | 1D stride + 非零 storage offset |
| `test_relu_2d_transposed`      | `matrix.t()`                            | 2D transpose，交换 stride        |
| `test_relu_2d_row_stride`      | `storage[::2]`                          | 2D 行方向 stride 扩大              |
| `test_relu_2d_as_strided`      | `as_strided((M, N), (N * 2, 2))`        | 2D 自定义 stride                 |

测试规模包括：

* 1D size: 1024, 98432
* 2D transposed: 128 × 512, 100 × 98432
* 2D row stride: 64 × 512, 50 × 98432
* 2D as_strided: 64 × 256, 100 × 1000

dtype：

* `torch.float32`

device：

* CUDA

## Correctness 测试命令

```bash
python -m pytest tests/test_relu_noncontiguous.py -v
```

## Correctness 测试结果

```text
tests/test_relu_noncontiguous.py::test_relu_1d_stride_2[1024-dtype0-cuda] PASSED
tests/test_relu_noncontiguous.py::test_relu_1d_stride_2[98432-dtype0-cuda] PASSED
tests/test_relu_noncontiguous.py::test_relu_1d_stride_2_offset[1024-dtype0-cuda] PASSED
tests/test_relu_noncontiguous.py::test_relu_1d_stride_2_offset[98432-dtype0-cuda] PASSED
tests/test_relu_noncontiguous.py::test_relu_2d_transposed[128-512-dtype0-cuda] PASSED
tests/test_relu_noncontiguous.py::test_relu_2d_transposed[100-98432-dtype0-cuda] PASSED
tests/test_relu_noncontiguous.py::test_relu_2d_row_stride[64-512-dtype0-cuda] PASSED
tests/test_relu_noncontiguous.py::test_relu_2d_row_stride[50-98432-dtype0-cuda] PASSED
tests/test_relu_noncontiguous.py::test_relu_2d_as_strided[64-256-dtype0-cuda] PASSED
tests/test_relu_noncontiguous.py::test_relu_2d_as_strided[100-1000-dtype0-cuda] PASSED
============================== 10 passed in 12.41s ==============================
```

## 回归测试

同时验证已有测试不受影响：

```bash
python -m pytest tests/test_relu.py -v
python -m pytest tests/test_clone.py -v
```

结果：

```text
test_relu.py: 3 passed
test_clone.py: 4 passed
```

## 失败现象与诊断

初始生成的 `tests/test_relu_noncontiguous.py` 存在 Python 语法错误：kernel 函数参数列表中缺少逗号。

修复后重新运行测试，全部通过。

## 根因判断

语法错误属于测试代码生成细节问题，不是 NineToothed non-contiguous 支持问题。

修复后，测试结果说明当前 ReLU elementwise kernel 能正确处理以下布局：

* 1D stride 非 1；
* 1D storage offset 非 0；
* 2D transpose；
* 2D row slicing；
* 2D custom as_strided。

## 修复或规避建议

本任务无需算法 workaround。需要注意的是，新增 non-contiguous 测试时应检查：

* kernel 函数参数列表语法；
* `torch.empty_like(input)` 是否符合预期输出布局；
* PyTorch reference 是否和 kernel 输出 shape 对齐；
* 大 shape 的 transpose / stride 测试是否会引入过长编译时间。

## 最终结论

本任务通过。skill 能引导 AI 完成布局敏感任务，包括需求分析、仓库 stride 机制查阅、non-contiguous 测试构造、最小补丁、PyTorch reference 对齐、语法错误修复和 correctness 验证闭环。

