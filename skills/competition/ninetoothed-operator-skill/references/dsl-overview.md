# NineToothed DSL 概述

## 核心范式：Arrange-and-Apply

NineToothed 是基于 Triton 的 DSL，引入 **tensor-oriented meta-programming (TOM)**。核心范式是 **arrange-and-apply**：

### 三个组件

1. **Arrangement（编排）**：接收符号 Tensor 对象，通过元操作（tile/expand/squeeze/permute/flatten/ravel/pad）将其重塑为分层块结构。编译器根据最外层 tensor shape 启动 GPU 程序。

2. **Application（应用）**：定义每个程序（线程块）对其分配的 tile 执行的计算。使用 `ninetoothed.language`（`ntl`）原语。

3. **Tensors（张量描述）**：`Tensor` 对象的元组，描述每个参数的符号 shape/ndim/dtype。

### 集成入口

```python
kernel = ninetoothed.make(arrangement, application, tensors)
```

内部流程：
1. 调用 `arrangement(*tensors)` 获取 arranged types
2. 用 arranged types 注解 `application` 函数
3. 委托给 `jit()`（Torch 调用者）或 `aot()`（CUDA 调用者）

---

## 元操作（Meta-operations）

元操作在 `Tensor` 类上定义，用于在编译期重塑张量的逻辑结构。

| 元操作 | 作用 | 示例 |
|--------|------|------|
| `tile((M, N))` | 将维度分割为块，创建 2 级层次 | `tensor.tile((64, 64))` |
| `expand((M, -1))` | 广播 singleton 维度 | `tensor.expand((-1, N))` |
| `squeeze(dim)` | 移除 singleton 维度 | `tensor.squeeze(0)` |
| `unsqueeze(dim)` | 插入 singleton 维度 | `tensor.unsqueeze(1)` |
| `permute(dims)` | 重排维度 | `tensor.permute(1, 0)` |
| `flatten(start, end)` | 展平维度范围 | `tensor.flatten(1, 2)` |
| `ravel()` | 完全展平所有层次 | `tensor.ravel()` |
| `pad(pad)` | 添加 padding | `tensor.pad((0, 16))` |
| `tensor[offsets]` | 切片索引 | `tensor[1:, :N]` |

### 元操作的内部机制

每个元操作通过 `@_meta_operation` 装饰器包装，会：
- 深拷贝 tensor（如果是 source tensor）
- 创建新的 Tensor，修改 shape
- 计算 `_offsets` 函数（从新 tensor 映射回 source 的索引）
- 更新 `_levels` 层次结构
- 记录 `_history` 操作链

### Tile 的层次结构

`tile()` 是最核心的元操作。它创建 2 级层次：

```python
tensor = Tensor(2)  # shape: (M, N)
tiled = tensor.tile((64, 64))
# tiled.shape: (ceil(M/64), ceil(N/64), 64, 64)
# 外层 shape 决定 grid 大小
# 内层 shape 是每个 block 处理的 tile
```

多级 tile 创建更深的层次：

```python
tiled = tensor.tile((M, K)).tile((1, -1)).expand((-1, N))
# 第一级：(ceil(M/M), ceil(N/K), M, K)
# 第二级：(ceil(M/M), ceil(N/K), 1, K, M, -1)
# expand：广播到目标形状
```

---

## Tensor 构造

| 构造 | 用途 | 示例 |
|------|------|------|
| `Tensor(ndim)` | 通用符号张量 | `Tensor(2)` |
| `Tensor(shape=(...))` | 具体 shape | `Tensor(shape=(1, 256))` |
| `Tensor(ndim, dtype=...)` | 指定 dtype | `Tensor(2, dtype=ninetoothed.float16)` |
| `Tensor(ndim, other=val)` | 填充值 | `Tensor(2, other=float("-inf"))` |
| `Tensor(0, constexpr=True, value=True)` | 标量 constexpr | `Tensor(0, constexpr=True, value=True)` |
| `Tensor(ndim, jagged_dim=d)` | Jagged 张量 | `Tensor(2, jagged_dim=1)` |

---

## 编译路径

### JIT（Just-In-Time）

```python
@ninetoothed.jit
def kernel(input: Tensor(1).tile((BLOCK_SIZE,)), output: Tensor(1).tile((BLOCK_SIZE,))):
    output = ntl.exp(input)  # noqa: F841

kernel(input, output)
```

- 运行时编译，结果缓存到 `~/.ninetoothed/`
- 支持动态 shape
- 适合开发和测试

### AOT（Ahead-Of-Time）

```python
kernel = ninetoothed.make(arrangement, application, tensors, caller="cuda")
```

- 预编译为 C/PTX
- 生成 C++ dispatcher，根据 tensor 属性选择最优 variant
- 支持 variant 枚举（divisibility/contiguity hints）
- 适合生产部署

### Build（带 auto-tuning）

```python
kernel = ninetoothed.build(premake, configs, meta_parameters=("block_size",))
```

- 并行编译多个配置
- 使用 `triton.testing.do_bench` 自动选择最优配置
- 缓存调优结果到 JSON
- 适合性能敏感的生产算子
