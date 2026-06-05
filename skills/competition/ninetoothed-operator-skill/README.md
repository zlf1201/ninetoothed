# NineToothed Operator Development Skill

一个可复用的 `.skill` 包，指导 AI 智能体完成 NineToothed 算子开发、验证、优化、调试和报告任务。

## 安装

将 `ninetoothed-operator-skill/` 目录复制到项目中，或通过 Claude Code 的 skill 机制安装：

```bash
# 方式 1：直接复制
cp -r ninetoothed-operator-skill/ /path/to/project/

# 方式 2：Claude Code skill（将 SKILL.md 内容复制到 .claude/skills/）
cp ninetoothed-operator-skill/SKILL.md .claude/skills/ninetoothed-operator-dev.md
```

## 依赖

- Python >= 3.10
- triton >= 3.0.0
- torch (CUDA)
- ninetoothed (本仓库)
- pytest (测试)

所有依赖均可离线安装，无需 API key 或网络访问。

## 包结构

```
ninetoothed-operator-skill/
  SKILL.md                    ← 主技能文件（AI 智能体入口）
  README.md                   ← 本文件
  references/
    dsl-overview.md           ← NineToothed DSL 概念
    operator-patterns.md      ← 常用算子模式
    ntl-primitives.md         ← ntl.* 原语速查
    debugging-guide.md        ← 失败诊断决策树
    performance-guide.md      ← 性能优化指南
  scripts/
    benchmark.py              ← 可复用 benchmark 工具
    verify_generated_source.py ← 检查 generated source 质量
    run_selftests.sh          ← 运行所有自测任务
  examples/
    gelu_elementwise.py       ← 逐元素算子完整示例
    softmax_reduction.py      ← 归约算子完整示例
    transposed_matmul.py      ← 非连续输入完整示例
  tests/
    test_skill_validity.py    ← 技能包完整性验证
```

## 使用方式

### AI 智能体使用

1. 阅读 `SKILL.md` 了解完整工作流
2. 按需查阅 `references/` 中的参考文档
3. 参考 `examples/` 中的完整示例
4. 使用 `scripts/` 中的工具进行 benchmark 和验证
5. 运行 `tests/` 验证技能包本身的有效性

### 自测任务

```bash
# 运行所有自测任务
bash ninetoothed-operator-skill/scripts/run_selftests.sh

# 运行单个自测
python -m pytest tests/test_gelu.py -v
python -m pytest tests/test_layernorm.py -v
python -m pytest tests/test_transposed_matmul.py -v
python -m pytest tests/test_specialization.py -v
```

### Benchmark

```bash
python ninetoothed-operator-skill/scripts/benchmark.py
```

### 验证 Generated Source

```bash
python ninetoothed-operator-skill/scripts/verify_generated_source.py
```

## 适用范围

- NineToothed 框架内的 Triton GPU kernel 开发
- 现有算子的调试和优化
- 代码生成质量分析
- Correctness test 和 benchmark 编写

## 不适用范围

- 非 Triton 后端（ROCm、MLU）
- 动态 shape AOT 编译
- 多 GPU 通信算子
- 超出 NineToothed DSL 能力的复杂控制流

## 引用

- NineToothed 仓库源码：`src/ninetoothed/`
- 测试参考：`tests/test_*.py`
- Triton 文档：https://triton-lang.org
