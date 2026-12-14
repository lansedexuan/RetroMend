# tests/ — 可信性测试（P0 优先）

| 测试 | 状态 | 验证什么 |
|---|---|---|
| `test_dataset_window.py` | **已实现（7 项）** | `X=t-L+1..t`，`Y=t+1..t+H`；复现 P0-1 |
| `test_ckpt_roundtrip.py` | **已实现（4 项）** | 保存→`strict=True` 加载→权重逐项相等；含真实 1×1 ckpt |
| `test_obs_shapes.py` | 待写 | 1×1/1×6/Dublin 的 TL/CAV obs 维度与 wrapper 一致 |
| `test_metrics.py` | 待写 | 手算样例验证 delay/TTC/skill |
| `test_smoke_1x1.py` | 待写 | 1×1 跑 5 iterations 不崩 |

> P0 smoke 已手工验证：1×1 采集/训练/评估、1×6 ITS 1-iteration、独立评估 1 episode、runner 端到端。
> 新增回归点：wrapper 的 `_x_cpu` 必须与 `_x_np` 共享内存（`pin_memory` 拷贝会导致 NaN）。

运行：

```bash
pytest tests/ -q
```

规则：
- 每个 P0 修复必须配一个测试；测试先失败，再修复。
- 测试不依赖网络、不依赖 GPU、尽量不依赖 SUMO（除 smoke）。
- 大数据用小 fixture（随机小轨迹），不要加载 1GB 输出。
