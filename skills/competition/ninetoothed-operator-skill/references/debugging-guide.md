# NineToothed 失败诊断决策树

## 诊断流程

```
失败发生
  ├─ 编译错误？
  │   ├─ Triton 编译错误 → 见 §1
  │   ├─ Python 语法错误 → 见 §2
  │   └─ AOT 编译错误 → 见 §3
  ├─ 运行时错误？
  │   ├─ CUDA 错误 → 见 §4
  │   └─ 形状/类型不匹配 → 见 §5
  ├─ 数值不正确？
  │   ├─ 完全错误 → 见 §6
  │   ├─ 精度不够 → 见 §7
  │   └─ 边界条件 → 见 §8
  └─ 性能回退？
      ├─ Generated source 变差 → 见 §9
      └─ Runtime 回退 → 见 §10
```

---

## §1 Triton 编译错误

### 现象

```
triton.compiler.errors.CompilationError: ...
```

### 常见原因和修复

| 错误信息 | 原因 | 修复 |
|----------|------|------|
| `module 'triton.language' has no attribute 'libdevice'` | Tritonizer AST 变换路径错误 | 使用 `from ninetoothed.language import libdevice` 直接导入 |
| `Cannot broadcast` | load/store 形状不匹配 | 检查 arrangement 的 tile/expand 组合 |
| `Type mismatch` | int vs float 混用 | 添加显式类型转换 `.to(dtype)` |
| `Invalid mask shape` | mask 与 pointer 形状不匹配 | 检查 squeeze/expand 是否正确 |

### 诊断步骤

1. 查看 generated source：`open(kernel._source).read()`
2. 定位报错行
3. 检查类型和形状是否匹配

---

## §2 Python 语法错误

### 常见原因

| 错误 | 原因 | 修复 |
|------|------|------|
| `SyntaxError` in generated source | CodeGenerator 生成的代码有语法问题 | 检查 application 函数的 AST 结构 |
| `NameError` in application | 使用了未导入的函数 | 确保使用 `ntl.*` 或 `libdevice.*` |

---

## §3 AOT 编译错误

### 现象

```
nvcc compilation failed
```

### 常见原因

| 错误 | 原因 | 修复 |
|------|------|------|
| `nvcc not found` | 环境缺少 CUDA toolkit | 安装 CUDA toolkit 或使用 JIT 模式 |
| `undefined reference` | 链接错误 | 检查 AOT 输出目录和库路径 |
| `kernel name conflict` | 重复的 kernel name | 使用唯一的 `kernel_name` |

---

## §4 CUDA 运行时错误

### 常见现象

| 现象 | 原因 | 修复 |
|------|------|------|
| `CUDA error: an illegal memory access` | 越界访问 | 检查 mask 和边界条件 |
| `CUDA error: misaligned address` | 内存对齐问题 | 检查 tile 大小是否合理 |
| `CUDA error: too many resources` | 寄存器溢出 | 减小 block_size 或 num_warps |

---

## §5 形状/类型不匹配

### 现象

```
RuntimeError: shape mismatch
TypeError: expected float32, got float16
```

### 诊断步骤

1. 检查输入 tensor 的 shape 和 dtype
2. 检查 tensors 元组中的 Tensor 描述是否匹配
3. 检查 output tensor 的 shape 是否正确预分配

---

## §6 数值完全错误

### 现象

`torch.allclose` 失败，误差很大（>1.0）

### 诊断步骤

1. **增大 atol**：如果 atol=100 仍失败，是逻辑错误
2. **打印中间值**：在 application 中添加调试输出
3. **检查 arrangement**：确认 tile 索引映射正确
4. **检查归约循环**：确认覆盖所有元素
5. **检查广播**：确认 expand/squeeze 正确

### 常见原因

| 症状 | 原因 |
|------|------|
| 全零输出 | output 未赋值或 store 失败 |
| 部分正确 | 尾块处理不当 |
| 转置后错误 | permute 索引错误 |

---

## §7 精度不够

### 现象

`torch.allclose` 失败，但误差在 0.01 ~ 0.1 范围

### 诊断步骤

1. 增大 atol/rtol 重试
2. 检查是否使用了低精度中间值（fp16 accumulation）
3. 检查是否有大量 exp/log 运算（精度敏感）

### 修复

- accumulation 使用 fp32：`acc = ntl.zeros(..., dtype=ntl.float32)`
- 最后转换：`output = acc.to(ntl.float16)`
- 调整容差：fp32 用 `atol=1e-5`，fp16 用 `atol=1e-3 ~ 0.075`

---

## §8 边界条件

### 现象

- 小 size 正确，大 size 错误
- 2 的幂正确，非 2 的幂错误
- 整除正确，非整除错误

### 诊断步骤

1. 测试非 2 的幂 size（如 98432）
2. 测试不能被 BLOCK_SIZE 整除的 size
3. 检查 `other=` 填充值是否正确

### 修复

- 使用 `Tensor(ndim, other=fill_value)` 指定填充值
- 确保 mask 正确处理边界

---

## §9 Generated source 变差

### 现象

- Mask 表达式更复杂（更多 `&`）
- Pointer 表达式更长
- 代码行数增加

### 诊断步骤

1. 对比优化前后的 generated source
2. 统计 `<`、`>=`、`&` 的出现次数
3. 检查 concrete size-1 维度是否被消除

### 常见原因

| 症状 | 原因 | 修复 |
|------|------|------|
| `(0 < 1)` 仍存在 | concrete size-1 未消除 | 使用 `Tensor(shape=(...))` |
| stride 表达式冗余 | contiguous 信息未利用 | 确保 stride=1 的维度不产生乘法 |
| 广播产生 `0 * index` | expand 不必要 | 使用 squeeze 替代 |

---

## §10 Runtime 性能回退

### 诊断流程

1. 运行 benchmark 量化回退幅度
2. 检查 generated source 是否变差
3. 检查 auto-tuner 是否选中次优配置
4. 检查 AOT variant 分发是否正确
5. 检查是否有不必要的类型转换

### 常见优化

| 问题 | 优化 |
|------|------|
| Tile 太小 | 增大 BLOCK_SIZE |
| Tile 太大 | 减小 BLOCK_SIZE（寄存器溢出） |
| 冗余 load/store | 合并操作 |
| 不必要的 broadcast | 使用 squeeze |
| 类型转换频繁 | 在 accumulation 中使用 fp32 |
