# NineToothed 算子模式

## 模式 1：逐元素算子

**适用**：add, relu, gelu, sigmoid, exp, pow 等。

**特征**：输入输出同 shape，无归约，每个元素独立计算。

### Arrangement

```python
BLOCK_SIZE = Symbol("BLOCK_SIZE", meta=True)

def arrangement(input, output, BLOCK_SIZE=BLOCK_SIZE):
    return input.tile((BLOCK_SIZE,)), output.tile((BLOCK_SIZE,))
```

### Application

```python
def application(input, output):
    output = ntl.exp(input)  # noqa: F841
```

### 简写（@ninetoothed.jit）

```python
@ninetoothed.jit
def kernel(
    input: Tensor(1).tile((BLOCK_SIZE,)),
    output: Tensor(1).tile((BLOCK_SIZE,)):
    output = ntl.exp(input)
```

### 参考

- `tests/test_add.py` — 最简逐元素
- `tests/test_gelu.py` — 带常量的逐元素

---

## 模式 2：按行归约算子

**适用**：softmax, layer_norm, row-wise max/sum/mean 等。

**特征**：2D 输入，沿最后一维归约。

### Arrangement

```python
BLOCK_SIZE = Symbol("BLOCK_SIZE", constexpr=True)

def arrangement(input, output, BLOCK_SIZE=BLOCK_SIZE):
    return input.tile((1, BLOCK_SIZE)), output.tile((1, BLOCK_SIZE))
```

### Application（softmax 示例）

```python
def application(input, output):
    row_max = ntl.max(input)
    exp_x = ntl.exp(input - row_max)
    sum_exp = ntl.sum(exp_x)
    output = exp_x / sum_exp  # noqa: F841
```

### 关键点

- `tile((1, BLOCK_SIZE))` 使每个程序处理一行
- BLOCK_SIZE 通常等于 hidden_dim，作为 constexpr 传入
- 使用 `other=float("-inf")` 处理尾块 padding
- 归约使用 `ntl.max()` 和 `ntl.sum()`

### 参考

- `tests/test_softmax.py` — 经典按行归约

---

## 模式 3：矩阵乘法

**适用**：matmul, linear, addmm 等。

**特征**：三级 tile，归约循环，ntl.dot。

### Arrangement

```python
def arrangement(lhs, rhs, output, BLOCK_SIZE_M=64, BLOCK_SIZE_N=64, BLOCK_SIZE_K=64):
    output_tiled = output.tile((BLOCK_SIZE_M, BLOCK_SIZE_N))

    # lhs: (M, K) → tile → (M/64, K/64, 64, 64) → 再 tile → expand
    lhs_tiled = lhs.tile((BLOCK_SIZE_M, BLOCK_SIZE_K)).tile((1, -1)).expand((-1, output_tiled.shape[1]))
    lhs_tiled.dtype = lhs_tiled.dtype.squeeze(0)

    # rhs: (K, N) → tile → (K/64, N/64, 64, 64) → 再 tile → expand
    rhs_tiled = rhs.tile((BLOCK_SIZE_K, BLOCK_SIZE_N)).tile((-1, 1)).expand((output_tiled.shape[0], -1))
    rhs_tiled.dtype = rhs_tiled.dtype.squeeze(1)

    return lhs_tiled, rhs_tiled, output_tiled
```

### Application

```python
def application(lhs, rhs, output):
    acc = ntl.zeros(output.shape, dtype=ntl.float32)
    for k in range(lhs.shape[0]):
        acc += ntl.dot(lhs[k], rhs[k])
    output = acc.to(ntl.float16)  # noqa: F841
```

### 关键点

- 三级 tile：输出 (M,N) → lhs (M,K) → (1,-1) expand → rhs (K,N) → (-1,1) expand
- `squeeze` 移除 singleton 维度简化索引
- accumulation 用 fp32，输出转回 fp16
- `ntl.dot` 是 Triton 的矩阵乘法原语

### 参考

- `tests/test_matmul.py` — 经典三级 tile
- `tests/test_addmm.py` — 基于 matmul 的组合算子

---

## 模式 4：池化算子

**适用**：max_pool2d, avg_pool2d 等。

**特征**：窗口内归约，ravel + flatten 重塑。

### Arrangement（max_pool2d）

```python
def arrangement(input, output):
    # input: (batch, channels, height, width)
    # output: (batch, channels, height//pool_h, width//pool_w)
    input_tiled = input.tile((1, 1, POOL_H, POOL_W)).ravel().flatten(2, 3)
    output_arranged = output.tile((1, 1, 1, 1))  # 每个程序处理一个输出元素
    return input_tiled, output_arranged
```

### Application

```python
def application(input, output):
    output = ntl.max(input, axis=1)  # noqa: F841
```

### 参考

- `tests/test_max_pool2d.py` — max pooling

---

## 模式 5：带标量参数的算子

**适用**：dropout, scaled_dot_product 等。

### 标量 constexpr

```python
is_causal = Tensor(0, constexpr=True, value=True)

def application(q, k, v, output, is_causal):
    # is_causal 是编译时常量
    if is_causal:
        mask = q.offsets(-2) >= k.offsets(-2)
        score = ntl.where(mask, score, float("-inf"))
```

### 标量 Tensor(0)

```python
def application(input, output, p, seed):
    # p 和 seed 是运行时标量
    rand_val = ntl.rand(seed, input.offsets())
    output = ntl.where(rand_val > p, input / (1 - p), 0)  # noqa: F841
```

### 参考

- `tests/test_dropout.py` — 标量参数 + 随机数
- `tests/test_attention.py` — constexpr + causal mask

---

## 模式 6：组合算子

**适用**：conv2d（im2col + matmul）, multi-head attention 等。

### 通过 functools.partial 复用 arrangement

```python
import functools

def conv2d_arrangement(input, weight, output, ...):
    # 将卷积转换为矩阵乘法
    input_transformed = input.tile(...).ravel().flatten(...).permute(...)
    # 复用 matmul arrangement
    matmul_arr = functools.partial(matmul.arrangement, BLOCK_SIZE_M=64, BLOCK_SIZE_N=64, BLOCK_SIZE_K=64)
    return matmul_arr(input_transformed, weight, output)
```

### 参考

- `tests/test_conv2d.py` — conv → im2col → matmul 组合

---

## 模式 7：非连续输入

**适用**：转置矩阵、permuted 张量等 stride 非 1 的场景。

### 处理方式

```python
# 直接传入转置后的张量
lhs_t = lhs.t()  # stride 从 (K, 1) 变为 (1, M)
kernel(lhs_t, rhs, output)
```

### 影响

- Generated source 中 stride 从编译时常量变为运行时值
- Pointer 表达式更复杂
- 可能阻止 Triton 编译器的内存访问优化
- 预期 overhead 5-20%

### 参考

- `tests/test_clone.py` — 多种 application 风格，包含 strided 访问
