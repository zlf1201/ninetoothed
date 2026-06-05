# Task 4: Generated Source Mask Optimization / Performance Diagnosis

## 任务类型

性能 / 诊断 / generated source 优化案例。

## 输入任务说明

要求 AI 智能体先阅读并遵循：

`skills/competition/ninetoothed-operator-skill/SKILL.md`

然后在当前 NineToothed 仓库中完成第四个自测任务：围绕 generated source、AOT build、benchmark 或性能回退，完成一个性能 / 诊断案例。

要求包括：

1. 说明诊断目标，例如 mask 冗余、generated source 复杂度、benchmark 卡住、AOT build 配置或 non-contiguous 开销。
2. 阅读仓库中 generated source、benchmark、AOT、JIT/autotune 或 performance 相关代码。
3. 只做最小补丁，不做无关重构。
4. 给出至少一个可离线运行的诊断脚本或 benchmark 命令。
5. 说明 baseline、输入规模、运行命令、结果和性能结论。
6. 如果发现失败或性能回退，记录失败现象、根因判断、修复或 fallback 方案。
7. 最终给出验证命令和结果。

## 诊断目标

本任务选择 generated source 中的 mask 冗余作为性能 / 诊断目标。

具体问题：

NineToothed 在生成 Triton kernel 时，mask 表达式中存在冗余的 `True & expr` 前缀。例如：

```python
mask = True & (index < size) & (index >= 0)
```

其中 `True & expr` 是恒等表达式，会增加 generated source 的表达式复杂度，并影响后续编译器优化和可读性。

## AI 执行摘要

AI 智能体先阅读了 skill，并探索了 NineToothed 仓库中 generated source、JIT/autotune、AOT、benchmark 和 performance 相关代码。

随后完成以下工作：

1. 编写 generated source 诊断脚本 `diagnose_mask_redundancy.py`。
2. 检查 generated Triton source 中的 mask 表达式复杂度。
3. 定位 `_BinOpSimplifier` 未处理 `ast.BitAnd`。
4. 在 `src/ninetoothed/generation.py` 中添加最小补丁，支持：

   * `True & expr -> expr`
   * `expr & True -> expr`
5. 发现并回滚一个不安全优化：`0 * x -> 0`。
6. 重新运行诊断脚本和测试，验证无回归。

## 产生的代码 / 补丁摘要

### 新增诊断脚本

新增：

* `diagnose_mask_redundancy.py`

用途：

* 生成 1D ReLU、2D RowMax、Tiled Matmul 等 kernel；
* 读取 generated Triton source；
* 统计 mask 表达式中的 `<`、`>=`、`&` 等操作符数量；
* 检查是否存在 `True &`、`(0 >= 0)`、`0 + expr` 等冗余模式；
* 输出性能 / generated source 复杂度诊断结果。

### 核心源码最小补丁

修改：

* `src/ninetoothed/generation.py`

核心补丁逻辑：

```python
if isinstance(node.op, ast.BitAnd):
    left = Symbol(node.left)
    right = Symbol(node.right)

    if left == True:  # noqa: E712
        return node.right

    if right == True:  # noqa: E712
        return node.left
```

该补丁只增加 `ast.BitAnd` 恒等式简化，不改变算子语义。

## Baseline 与输入规模

诊断对象包括：

| Kernel             | 类型              | 输入 / 场景                     |
| ------------------ | --------------- | --------------------------- |
| 1D ReLU symbolic   | elementwise     | symbolic shape              |
| 1D ReLU concrete   | elementwise     | concrete size               |
| 2D RowMax symbolic | reduction       | symbolic row-wise reduction |
| 2D RowMax concrete | reduction       | concrete row-wise reduction |
| Tiled Matmul       | tiled / blocked | matmul generated source     |

Baseline：

* 修复前 generated source 中保留 `True & expr`。
* 修复后 generated source 应消除 `True & expr`。

## 诊断命令

```bash
python diagnose_mask_redundancy.py
```

## 结果对比

| Kernel             | 修复前 `&` 数 | 修复后 `&` 数 | 减少 | `True &` 状态 |
| ------------------ | --------: | --------: | -: | ----------- |
| 1D ReLU symbolic   |        18 |        15 | -3 | 已消除         |
| 1D ReLU concrete   |        18 |        15 | -3 | 已消除         |
| 2D RowMax symbolic |        20 |        18 | -2 | 已消除         |
| 2D RowMax concrete |        20 |        18 | -2 | 已消除         |
| Tiled Matmul       |        60 |        57 | -3 | 已消除         |

结论：

* 每个 kernel 减少 2 到 3 个冗余 `&` 操作；
* generated source 中的 `True &` mask 前缀已消除；
* 该优化改善 generated source 简洁度，降低 mask 表达式复杂度；
* 该优化不是直接 latency benchmark，但属于 generated source / compiler-facing performance hygiene 优化。

## 失败现象与诊断

### 失败现象

初始尝试中，AI 智能体额外加入了 `0 * x -> 0` 简化。

该优化导致 `test_expand` 失败。

### 根因判断

当 tensor shape 为 `(0,)` 时，expand 可能产生 stride 为 0 的 view。

原表达式类似：

```python
pointer + index * 0 * stride
```

如果直接将 `0 * x` 简化为 `0`，可能生成：

```python
pointer + 0
```

Triton 不支持 `pointer + integer` 形式的运算，导致相关测试失败。

### 修复方式

移除 `0 * x -> 0` 简化，只保留安全的 `BitAnd` 恒等式简化：

* `True & expr -> expr`
* `expr & True -> expr`

## 验证命令与结果

### 全量测试命令

排除需要 nvcc 的 AOT 测试后运行：

```bash
python -m pytest tests/ -x -q --ignore=tests/test_aot.py --ignore=tests/test_aot_auto_tuning.py
```

结果：

```text
221 passed in 766.36s
```

### 诊断脚本命令

```bash
python diagnose_mask_redundancy.py
```

结果：

```text
Total redundant expressions found: 0
All tested kernels are clean for True & mask redundancy.
```

## 性能结论

本任务没有以 latency 作为主要指标，而是以 generated source 复杂度作为性能意识指标。

结论：

1. 修复前，多个 kernel 的 generated source 中存在 `True & expr` 冗余。
2. 修复后，1D ReLU、2D RowMax、Tiled Matmul 等 generated source 的 `True &` 已消除。
3. 每个 kernel 的 mask 表达式减少 2 到 3 个 `&` 操作。
4. 该优化减少 generated source 复杂度，有利于后续编译器优化、generated source 审查和性能诊断。
5. 不安全的 `0 * x -> 0` 简化已被回滚，避免破坏 expand / zero-stride 场景。

## 最终结论

本任务通过。skill 能引导 AI 完成性能 / 诊断类任务，包括：

* 选择 generated source mask 冗余作为诊断目标；
* 阅读 codegen、JIT、benchmark、AOT/performance 相关代码；
* 编写可离线运行的诊断脚本；
* 给出 baseline 与修复后对比；
* 实施最小源码补丁；
* 发现不安全优化造成的测试失败；
* 回滚不安全优化并保留安全修复；
* 运行全量测试和诊断脚本完成验证闭环。

