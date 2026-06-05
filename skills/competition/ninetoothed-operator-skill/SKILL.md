# NineToothed Operator Development Skill

指导 AI 智能体完成 NineToothed 算子开发全流程：需求分析 → 代码实现 → 测试验证 → 性能诊断 → 文档补齐。

---

## 触发场景

当任务涉及以下任一情况时激活本技能：

- 为 NineToothed 编写新算子（逐元素、归约、矩阵乘法、池化等）
- 调试现有算子的正确性或性能问题
- 分析 generated source 的代码质量
- 编写或补充 correctness test 和 benchmark
- 诊断 AOT build 或 JIT 编译失败
- 补齐算子文档、示例或不支持场景说明

## 不适用范围

- 非 Triton 后端（ROCm、MLU）的算子开发
- 动态 shape 场景下的 AOT 编译（AOT 需固定 shape）
- 超出 NineToothed DSL 能力的复杂控制流（动态循环次数依赖运行时值）
- 多 GPU 通信算子（NCCL 等）

---

## 工作流总览

```
步骤 1: 需求分析          → 提取输入/输出/shape/dtype/广播/边界
步骤 2: 阅读仓库代码       → 按优先级阅读核心抽象和相似算子
步骤 3: 设计 Arrangement   → 选择 tile/expand/squeeze/permute 组合
步骤 4: 编写 Application   → 使用 ntl.* 原语定义计算
步骤 5: 组装与调用         → make(arrangement, application, tensors)
步骤 6: 编写 Correctness Test → pytest 参数化 + torch.allclose
步骤 7: 检查 Generated Source → 验证 mask/pointer/stride 表达式
步骤 8: 性能诊断与优化     → benchmark + generated source 分析
步骤 9: 失败诊断           → 错误现象 → 根因 → 最小修复 → 验证
步骤 10: 文档与不支持场景  → 声明限制和使用说明
```

---

## 步骤 1：需求分析

从算子需求中提取以下信息：

| 维度 | 问题 | 决策影响 |
|------|------|----------|
| 输入/输出 | 有几个输入张量？几个输出？标量参数？ | 决定 tensors 元组大小 |
| Shape | 各张量的 ndim？具体 shape 或符号 shape？ | 决定 tile 层数和 Symbol 使用 |
| Dtype | float16/float32/bfloat16/int8？ | 影响容差和 accumulation 策略 |
| 广播 | 输入之间是否有 size-1 维度需要广播？ | 使用 expand() 而非复制 |
| 边界条件 | tile 不能整除时如何处理？ | 使用 other= 填充或 mask |
| 归约维度 | 是否有 sum/max/mean？沿哪个维度？ | 决定 tile 形状和循环结构 |
| 性能要求 | 是否需要 benchmark？是否 latency-sensitive？ | 决定是否使用 meta=True 调优 |

**输出**：明确的算子签名和约束列表。

### Dtype 容差参考

| Dtype | atol (一般) | atol (累积运算) | 说明 |
|-------|------------|----------------|------|
| float32 | 1e-5 | 1e-4 | 默认精度 |
| float16 | 1e-3 | 1e-2 ~ 0.075 | exp/dot 累积误差较大 |
| bfloat16 | 1e-2 | 5e-2 | 精度低于 float16 |

---

## 步骤 2：阅读仓库代码

按以下优先级阅读：

### 第一优先级：核心抽象

```
src/ninetoothed/tensor.py    → Tensor 类、元操作（tile/expand/squeeze/permute/flatten/ravel/pad）
src/ninetoothed/symbol.py    → Symbol 类、block_size() 工厂
src/ninetoothed/make.py      → make(arrangement, application, tensors) 入口
src/ninetoothed/language.py  → ntl.* 原语和 libdevice.* 函数
```

### 第二优先级：代码生成

```
src/ninetoothed/generation.py → CodeGenerator、load/store 生成、mask/pointer 表达式
src/ninetoothed/jit.py        → JIT 编译路径
src/ninetoothed/aot.py        → AOT 编译路径、variant 枚举
```

### 第三优先级：相似算子参考

按算子类型选择参考：

| 算子类型 | 参考文件 | 关键模式 |
|----------|----------|----------|
| 逐元素 | `tests/test_add.py`, `tests/test_gelu.py` | `@ninetoothed.jit` + `tile((BLOCK_SIZE,))` |
| 归约 | `tests/test_softmax.py` | `tile((1, BLOCK_SIZE))` + `ntl.max`/`ntl.sum` |
| 矩阵乘法 | `tests/test_matmul.py` | 三级 tile + `ntl.dot` + 归约循环 |
| 池化 | `tests/test_max_pool2d.py` | `tile` + `ravel` + `flatten` + `ntl.max` |
| 注意力 | `tests/test_attention.py` | flash attention + online softmax + causal mask |
| 卷积 | `tests/test_conv2d.py` | `functools.partial` 复用 matmul arrangement |
| 克隆/拷贝 | `tests/test_clone.py` | 多种 application 风格对比 |

---

## 步骤 3：设计 Arrangement

Arrangement 函数将逻辑张量重塑为分层块结构。

### 常用模式

**逐元素（1D）**：
```python
def arrangement(input, output, BLOCK_SIZE=block_size()):
    return input.tile((BLOCK_SIZE,)), output.tile((BLOCK_SIZE,))
```

**按行归约（2D）**：
```python
def arrangement(input, output, BLOCK_SIZE=block_size()):
    return input.tile((1, BLOCK_SIZE)), output.tile((1, BLOCK_SIZE))
```

**矩阵乘法（三级 tile）**：
```python
def arrangement(lhs, rhs, output, BLOCK_SIZE_M=64, BLOCK_SIZE_N=64, BLOCK_SIZE_K=64):
    output_tiled = output.tile((BLOCK_SIZE_M, BLOCK_SIZE_N))
    lhs_tiled = lhs.tile((BLOCK_SIZE_M, BLOCK_SIZE_K)).tile((1, -1)).expand((-1, output_tiled.shape[1]))
    lhs_tiled.dtype = lhs_tiled.dtype.squeeze(0)
    rhs_tiled = rhs.tile((BLOCK_SIZE_K, BLOCK_SIZE_N)).tile((-1, 1)).expand((output_tiled.shape[0], -1))
    rhs_tiled.dtype = rhs_tiled.dtype.squeeze(1)
    return lhs_tiled, rhs_tiled, output_tiled
```

### 关键决策点

| 选项 | 何时使用 | 示例 |
|------|----------|------|
| `Symbol("X", meta=True)` | 需要自动调优最优值 | BLOCK_SIZE for elementwise |
| `Symbol("X", constexpr=True)` | 运行时已知但编译时未知 | SEQUENCE_LENGTH, hidden_dim |
| 固定值 | 不参与调优 | BLOCK_SIZE_K=64 for matmul |
| `Tensor(ndim, other=val)` | 边界 padding 需要填充值 | softmax 的 `-inf` |
| `Tensor(0, constexpr=True, value=True)` | 标量 constexpr 参数 | dropout 的 `is_causal` |

### 广播处理

```python
# 方法 1: expand（推荐，不复制数据）
lhs_tiled = lhs.tile((M, 1)).expand((-1, N))

# 方法 2: squeeze + 直接使用（当 size=1 维度可消除时）
input_tiled = input.tile((1, BLOCK_SIZE)).squeeze(0)  # 消除 size-1 维度
```

---

## 步骤 4：编写 Application

Application 定义每个线程块的计算，使用 `ninetoothed.language`（`ntl`）原语。

### 常用原语

| 原语 | 用途 | 示例 |
|------|------|------|
| `ntl.exp(x)` | 指数 | softmax: `ntl.exp(x - max_val)` |
| `ntl.sum(x)` | 求和归约 | softmax: `ntl.sum(exp_x)` |
| `ntl.max(x)` | 最大值归约 | softmax: `ntl.max(x)` |
| `ntl.dot(a, b)` | 矩阵乘法 | matmul: `ntl.dot(lhs[k], rhs[k])` |
| `ntl.where(cond, a, b)` | 条件选择 | attention: causal mask |
| `ntl.zeros(shape, dtype)` | 零初始化 | matmul: accumulator |
| `ntl.full(shape, val, dtype)` | 常量填充 | — |
| `ntl.trans(x)` | 转置 | attention: QK^T |
| `x.to(dtype)` | 类型转换 | fp32 accumulation → fp16 output |
| `input.offsets(dim)` | 块内索引 | causal mask, 位置编码 |

### libdevice 函数

对于 `ntl` 中没有直接提供的数学函数，使用 `libdevice`：

```python
from ninetoothed.language import libdevice

# 在 application 中使用
output = libdevice.sqrt(x)
output = libdevice.pow(base, exp)
output = libdevice.tanh(x)
```

**注意**：不要使用 `ntl.libdevice.xxx` 语法（Tritonizer AST 变换会路径错误）。直接 import `libdevice` 并调用。

### 规范

- 输出通过 `output = result` 赋值，最后一行加 `# noqa: F841`
- 使用 `ntl.*` 而非 Python 内置函数
- 归约循环使用 `for k in range(tensor.shape[0])`
- 可调用其他已定义的 application 函数（算子组合）

---

## 步骤 5：组装与调用

### 方式 1：@ninetoothed.jit（简单算子）

```python
import ninetoothed
from ninetoothed import Symbol, Tensor

BLOCK_SIZE = Symbol("BLOCK_SIZE", meta=True)

@ninetoothed.jit
def my_kernel(
    input: Tensor(1).tile((BLOCK_SIZE,)),
    output: Tensor(1).tile((BLOCK_SIZE,)),
):
    output = ntl.exp(input)  # noqa: F841

output = torch.empty_like(input)
my_kernel(input, output)
```

### 方式 2：ninetoothed.make（复杂算子）

```python
tensors = (Tensor(2), Tensor(2), Tensor(2))
kernel = ninetoothed.make(arrangement, application, tensors)
kernel(lhs, rhs, output)
```

### 方式 3：ninetoothed.build（生产级，带 auto-tuning）

```python
def premake(size, dtype, block_size):
    # 返回 (arrangement, application, tensors)
    ...

configs = [
    ((size, dtype, 64), {}, {"num_warps": 4}),
    ((size, dtype, 128), {}, {"num_warps": 8}),
]
kernel = ninetoothed.build(premake, configs, meta_parameters=("block_size",))
```

### Tensor 构造选项

| 构造 | 用途 |
|------|------|
| `Tensor(ndim)` | 通用符号张量 |
| `Tensor(shape=(1, 256))` | 具体 shape（启用 concrete 优化） |
| `Tensor(ndim, dtype=ninetoothed.float16)` | 指定 dtype |
| `Tensor(ndim, other=float("-inf"))` | padding 填充值 |
| `Tensor(0, constexpr=True, value=True)` | 标量 constexpr |
| `Tensor(ndim, shape_options=({}, {"constexpr": True}))` | 维度级 constexpr |

---

## 步骤 6：编写 Correctness Test

```python
import pytest
import torch
import ninetoothed
from ninetoothed import Tensor
from tests.utils import get_available_devices

@pytest.mark.parametrize("device", get_available_devices())
@pytest.mark.parametrize("dtype", (torch.float32,))
@pytest.mark.parametrize("size", (256, 1024, 98432))
def test_my_op(size, dtype, device):
    input = torch.randn(size, dtype=dtype, device=device)
    output = my_op(input)
    expected = torch_reference(input)
    assert torch.allclose(output, expected, atol=1e-5, rtol=1e-5)
```

### 测试覆盖建议

- **小 size**（如 256）：验证 tail block 处理
- **非 2 的幂**（如 98432）：验证非整除边界
- **多种 dtype**：至少 float32，可选 float16
- **多种 shape**：验证 ndim 兼容性

---

## 步骤 7：检查 Generated Source

当需要验证特化是否生效或诊断问题时：

```python
kernel = ninetoothed.make(arrangement, application, tensors, kernel_name="my_kernel")
with open(kernel._source) as f:
    source = f.read()

# 检查 mask 简化
assert "(0 < 1)" not in source        # concrete size-1 应被消除
assert "(0 >= 0)" not in source       # concrete offset 0 应被消除

# 检查 mask 复杂度
mask_ampersand_count = source.count("&")  # 越少越简洁

# 检查 pointer 表达式
print(source)  # 完整查看
```

---

## 步骤 8：性能诊断与优化

### Benchmark 模式

```python
def benchmark(fn, *args, warmup=10, rep=100):
    for _ in range(warmup):
        fn(*args)
    torch.cuda.synchronize()
    start = time.time()
    for _ in range(rep):
        fn(*args)
    torch.cuda.synchronize()
    return (time.time() - start) / rep * 1000  # ms
```

### 常见优化方向

| 问题 | 诊断方法 | 优化思路 |
|------|----------|----------|
| 冗余 mask | 检查 source 中 `<` 和 `>=` 数量 | 利用 concrete size-1 / divisible tile 消除 |
| 冗余 stride | 检查 pointer 表达式中的 `* stride` | 确保 contiguous 维度不产生多余乘法 |
| 不必要广播 | 检查 `expand` 产生的 `0 * index` | 对 size-1 维度用 squeeze 而非 expand+tile |
| Tile 配置不当 | benchmark 不同 block_size | 使用 `meta=True` 自动调优 |
| 类型转换 | 检查 `.to()` 调用 | accumulation 用 fp32，最后转回 fp16 |

### 性能回退定位流程

1. 对比 baseline 和当前版本的 generated source
2. 识别新增的 mask/stride/pointer 表达式
3. 确认是否为特化条件误判
4. 检查 AOT variant 是否命中次优变体
5. 运行 benchmark 量化回退幅度

---

## 步骤 9：失败诊断

### Triton 编译错误

```
现象：triton.compiler.errors.CompilationError
诊断：
  1. 检查 generated source 中的类型不匹配（int vs float）
  2. 检查 mask 表达式是否包含不支持的操作
  3. 检查 pointer 是否正确 broadcast 到 load/store 形状
修复：调整 arrangement 的 tile/expand/squeeze 组合
```

### 数值不正确

```
现象：torch.allclose 失败
诊断：
  1. 增大 atol/rtol 确认是精度问题还是逻辑错误
  2. 检查归约循环是否覆盖所有元素
  3. 检查 padding/边界条件
  4. 检查 dtype 转换是否丢失精度
修复：调整 application 计算逻辑或 arrangement 的 tile 形状
```

### libdevice 路径错误

```
现象：AttributeError: module 'triton.language' has no attribute 'libdevice'
根因：Tritonizer 将 ntl.libdevice.xxx 替换为 triton.language.libdevice.xxx（路径错误）
修复：使用 from ninetoothed.language import libdevice，然后调用 libdevice.xxx()
```

### 性能回退

```
现象：benchmark 显示 slowdown
诊断：
  1. 对比 generated source 的行数和 mask 复杂度
  2. 检查 auto-tuner 是否选中次优配置
  3. 检查 AOT variant 分发是否正确
修复：调整 block_size 范围或特化条件
```

---

## 步骤 10：不支持场景说明

在算子文档中声明以下限制：

| 场景 | 状态 | 说明 |
|------|------|------|
| 特定 dtype（int8/bf16） | 部分支持 | 取决于 Triton 后端 |
| 动态 shape | JIT 支持 | AOT 需固定 shape |
| 非连续布局 | 支持但有开销 | stride 非 1 时 pointer 表达式更复杂 |
| Jagged 张量 | 支持 | 需设置 `jagged_dim` |
| 空张量 | 需特殊处理 | shape 含 0 时 grid 为 0 |
| 超大维度 | AOT int64 fallback | JIT 自动处理 |

---

## 约束

1. 不删除、跳过或弱化任何既有测试
2. 不通过识别测试文件名或输入尺寸进行硬编码
3. 特化条件不满足时自动 fallback 到通用路径
4. 不引入未声明的闭源依赖
5. 不包含 API key、账号凭据或隐藏评测答案
