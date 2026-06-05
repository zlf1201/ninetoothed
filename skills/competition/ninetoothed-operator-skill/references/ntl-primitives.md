# ntl.* 原语速查

## 基本数学

| 原语 | 用途 | 示例 |
|------|------|------|
| `ntl.exp(x)` | 自然指数 e^x | `ntl.exp(x - max_val)` |
| `ntl.exp2(x)` | 2^x | `ntl.exp2(x)` |
| `ntl.where(cond, a, b)` | 条件选择 | `ntl.where(mask, val, 0)` |

## 归约

| 原语 | 用途 | 示例 |
|------|------|------|
| `ntl.sum(x)` | 求和 | `ntl.sum(exp_x)` |
| `ntl.sum(x, axis=d)` | 沿轴求和 | `ntl.sum(x, axis=1)` |
| `ntl.max(x)` | 最大值 | `ntl.max(input)` |
| `ntl.max(x, axis=d)` | 沿轴最大值 | `ntl.max(input, axis=1)` |
| `ntl.maximum(a, b)` | 逐元素最大值 | `ntl.maximum(current_max, new_val)` |

## 矩阵运算

| 原语 | 用途 | 示例 |
|------|------|------|
| `ntl.dot(a, b)` | 矩阵乘法 | `ntl.dot(lhs[k], rhs[k])` |
| `ntl.trans(x)` | 转置 | `ntl.trans(q)` |

## 张量创建

| 原语 | 用途 | 示例 |
|------|------|------|
| `ntl.zeros(shape, dtype)` | 零初始化 | `ntl.zeros(output.shape, dtype=ntl.float32)` |
| `ntl.full(shape, val, dtype)` | 常量填充 | `ntl.full(output.shape, 1.0, dtype=ntl.float32)` |

## 内存访问

| 原语 | 用途 | 示例 |
|------|------|------|
| `ntl.load(ptr, mask, other)` | 显式加载 | `ntl.load(ptr, mask=mask, other=0.0)` |
| `ntl.store(ptr, val, mask)` | 显式存储 | `ntl.store(ptr, val, mask=mask)` |

## 随机数

| 原语 | 用途 | 示例 |
|------|------|------|
| `ntl.rand(seed, offsets)` | 随机数生成 | `ntl.rand(seed, input.offsets())` |

## 原子操作

| 原语 | 用途 | 示例 |
|------|------|------|
| `ntl.atomic_add(ptr, val)` | 原子加法 | `ntl.atomic_add(ptr, val)` |

## 类型转换

| 原语 | 用途 | 示例 |
|------|------|------|
| `x.to(dtype)` | 类型转换 | `acc.to(ntl.float16)` |

## Tensor 属性和方法

| 方法 | 用途 | 示例 |
|------|------|------|
| `input.offsets(dim)` | 块内索引 | `input.offsets(-2)` — 行索引 |
| `input.data_ptr()` | 原始指针 | `input.data_ptr()` |
| `input.source.stride(dim)` | 获取 stride | `input.source.stride(0)` |
| `input.shape` | 当前层次的 shape | `input.shape[0]` |
| `input.source` | 源 tensor | `input.source` |

## libdevice 函数

通过 `from ninetoothed.language import libdevice` 导入：

```python
from ninetoothed.language import libdevice

# 在 application 中使用
output = libdevice.sqrt(x)
output = libdevice.pow(base, exp)
output = libdevice.tanh(x)
output = libdevice.sin(x)
output = libdevice.cos(x)
output = libdevice.log(x)
output = libdevice.abs(x)
output = libdevice.erf(x)
output = libdevice.rsqrt(x)  # 1/sqrt(x)
```

### 常用 libdevice 函数

| 函数 | 用途 |
|------|------|
| `libdevice.sqrt(x)` | 平方根 |
| `libdevice.rsqrt(x)` | 倒数平方根 1/√x |
| `libdevice.pow(x, y)` | 幂 x^y |
| `libdevice.log(x)` | 自然对数 |
| `libdevice.exp(x)` | 指数（同 ntl.exp） |
| `libdevice.tanh(x)` | 双曲正切 |
| `libdevice.erf(x)` | 误差函数 |
| `libdevice.abs(x)` | 绝对值 |
| `libdevice.sin(x)` | 正弦 |
| `libdevice.cos(x)` | 余弦 |
| `libdevice.floor(x)` | 向下取整 |
| `libdevice.ceil(x)` | 向上取整 |

**重要**：不要使用 `ntl.libdevice.xxx` 语法。直接 import `libdevice` 并调用。

---

## ntl 中没有但 libdevice 有的函数

以下函数在 `ntl` 中没有直接提供，需要通过 `libdevice` 访问：

| 需求 | 解决方案 |
|------|----------|
| `sqrt` | `libdevice.sqrt(x)` |
| `pow` | `libdevice.pow(x, y)` |
| `tanh` | `libdevice.tanh(x)` |
| `erf` | `libdevice.erf(x)` |
| `log` | `libdevice.log(x)` |
| `sin/cos` | `libdevice.sin(x)` / `libdevice.cos(x)` |
| `rsqrt` | `libdevice.rsqrt(x)` |
