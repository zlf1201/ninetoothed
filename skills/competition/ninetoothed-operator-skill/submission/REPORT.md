# NineToothed Operator Skill Report

## Skill 目标
本 skill 用于指导 AI 智能体完成 NineToothed 算子开发、测试、调试、性能分析和集成任务。

## 包结构
- SKILL.md
- README.md
- references/
- scripts/
- examples/
- tests/
- submission/

## 自测任务
1. GELU elementwise
2. LayerNorm reduction
3. Transposed matmul / non-contiguous layout
4. Mask optimization benchmark

## 当前状态
待补充真实自测运行记录、benchmark 结果和失败诊断案例。

## 安全与合规
不包含 API key、账号凭据、隐藏评测答案或绕过测试逻辑。

## 自测任务完成情况

Task 1: Elementwise / Broadcast
- 新增 test_relu.py 和 test_broadcast_add.py
- 结果：6 passed in 6.46s
- 发现 expand broadcast mask 限制，使用 Python 侧 expand().contiguous() workaround

Task 2: Reduction / Blocked
- 新增 test_rowwise_max.py
- 结果：5 passed in 1.89s；回归 9 passed in 4.79s
- 覆盖非 2 的幂、奇数维度、单元素、单行、大规模非对齐

Task 3: Non-contiguous / Stride / Offset
- 新增 test_relu_noncontiguous.py
- 结果：10 passed in 12.41s
- 覆盖 stride=2、storage_offset、transpose、row stride、as_strided

Task 4: Performance / Generated Source Diagnosis
- 新增 diagnose_mask_redundancy.py
- 诊断 generated source 中 True & mask 冗余
- 最小补丁为 BitAnd 恒等式简化
- 验证：run_selftests.sh、generated source 检查、quick benchmark 均通过
