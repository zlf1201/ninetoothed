# NineToothed 性能优化指南

## Benchmark 方法论

### 基本模式

```python
import torch
import time

def benchmark(fn, *args, warmup=10, rep=100):
    """Benchmark a function with CUDA synchronization."""
    for _ in range(warmup):
        fn(*args)
    torch.cuda.synchronize()
    start = time.time()
    for _ in range(rep):
        fn(*args)
    torch.cuda.synchronize()
    return (time.time() - start) / rep * 1000  # ms
```

### Benchmark 设计原则

1. **Warmup**：至少 10 次，确保 GPU 频率稳定
2. **重复次数**：至少 100 次，减少噪声
3. **同步**：每次测量前后 `torch.cuda.synchronize()`
4. **对比基线**：与 PyTorch 原生实现对比
5. **多种 size**：测试小（256）、中（1024）、大（98432+）size

### 输入规模选择

| 场景 | 推荐 size | 说明 |
|------|-----------|------|
| 逐元素 1D | 1024, 98432 | 小 + 非 2 的幂 |
| 归约 2D | (32, 768), (128, 4096) | batch × hidden |
| 矩阵乘法 | (512, 512, 512), (2048, 2048, 2048) | 方阵 + 大矩阵 |
| 池化 | (1, 64, 56, 56) | 典型 CNN feature map |

---

## Generated Source 分析

### 检查 mask 复杂度

```python
kernel = ninetoothed.make(arrangement, application, tensors, kernel_name="my_kernel")
with open(kernel._source) as f:
    source = f.read()

# 统计 mask 表达式复杂度
lt_count = source.count("<")       # 下界检查
gte_count = source.count(">=")     # 上界检查
amp_count = source.count("&")      # mask 合并

print(f"下界检查: {lt_count}, 上界检查: {gte_count}, mask 合并: {amp_count}")
```

### 检查冗余表达式

```python
# concrete size-1 维度应被消除
assert "(0 < 1)" not in source, "Redundant (0 < 1) found"
assert "(0 >= 0)" not in source, "Redundant (0 >= 0) found"

# 检查 stride 表达式
stride_mul_count = source.count("* stride")
print(f"Stride 乘法: {stride_mul_count}")
```

### 检查 pointer 表达式

```python
# 搜索 pointer 计算行
for line in source.split("\n"):
    if "pointer" in line.lower() or "ptr" in line.lower():
        print(line)
```

---

## 常见优化策略

### 1. 消除冗余 mask

**问题**：concrete size-1 维度仍生成 mask 检查。

**解决**：使用 `Tensor(shape=(1, N))` 启用 concrete 优化。

**效果**：mask 表达式减少 33%，代码行数减少 ~10%。

### 2. 选择合适的 tile 大小

| 策略 | 何时使用 | 示例 |
|------|----------|------|
| `meta=True` | 需要自动调优 | 逐元素算子的 BLOCK_SIZE |
| `constexpr=True` | 运行时已知 | 归约的 hidden_dim |
| 固定值 | 不需要调优 | matmul 的 BLOCK_SIZE_K |

### 3. 减少不必要的类型转换

```python
# 不好：多次类型转换
acc = ntl.zeros(shape, dtype=ntl.float16)
acc += ntl.dot(lhs, rhs)  # fp16 accumulation 精度低

# 好：fp32 accumulation
acc = ntl.zeros(shape, dtype=ntl.float32)
acc += ntl.dot(lhs, rhs)
output = acc.to(ntl.float16)  # 只在最后转换一次
```

### 4. 避免不必要的广播

```python
# 不好：expand 产生额外的 index 计算
lhs_tiled = lhs.tile((M, 1)).expand((-1, N))

# 好：squeeze 消除 singleton 维度
lhs_tiled = lhs.tile((1, BLOCK_SIZE)).squeeze(0)
```

### 5. 利用 contiguous 信息

当输入是 contiguous 时，stride=1 的维度不需要乘法。确保：
- 不要对 contiguous 维度做 permute
- 使用 `Tensor(shape=(...))` 启用 concrete stride 优化

---

## 性能回退定位

### 流程

1. **量化**：运行 benchmark，记录 baseline vs 当前
2. **对比 source**：diff 优化前后的 generated source
3. **定位差异**：找出新增的 mask/stride/pointer 表达式
4. **判断原因**：
   - 特化条件误判？
   - Tile 配置不当？
   - 不必要的类型转换？
5. **验证**：修复后重新 benchmark

### 对比工具

```python
def compare_sources(source_before, source_after):
    """Compare two generated sources and report differences."""
    lines_before = set(source_before.split("\n"))
    lines_after = set(source_after.split("\n"))

    added = lines_after - lines_before
    removed = lines_before - lines_after

    if added:
        print("新增行:")
        for line in sorted(added):
            print(f"  + {line}")

    if removed:
        print("移除行:")
        for line in sorted(removed):
            print(f"  - {line}")

    if not added and not removed:
        print("无差异")
```

---

## Auto-tuning

### 使用 ninetoothed.build

```python
def premake(size, dtype, block_size):
    """Return (arrangement, application, tensors) for given config."""
    def arrangement(input, output, BLOCK_SIZE=block_size):
        return input.tile((BLOCK_SIZE,)), output.tile((BLOCK_SIZE,))

    def application(input, output):
        output = ntl.exp(input)  # noqa: F841

    return arrangement, application, (Tensor(1), Tensor(1))

# 定义配置
configs = [
    ((size, dtype, 64), {}, {"num_warps": 4}),
    ((size, dtype, 128), {}, {"num_warps": 8}),
    ((size, dtype, 256), {}, {"num_warps": 8}),
]

# 构建带 auto-tuning 的 kernel
kernel = ninetoothed.build(premake, configs, meta_parameters=("block_size",))
```

### 调优结果缓存

- 缓存位置：`~/.ninetoothed/auto_tuning_cache/`
- 缓存 key：输入 shape + dtype 的 SHA-256
- 新配置会自动重新调优
