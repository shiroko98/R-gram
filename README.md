# R-gram

R-gram 推理代码与 RWKV-7 记忆增强实验项目。仓库保留独立的 Base 与 R-gram 评测入口、核心推理实现、原生扩展源码、上游依赖代码及源代码测试。

## 目录

- `run_base.sh`、`run_rgram.sh`：Base 与 R-gram 两个运行入口。
- `src/npu_runtime.py`、`src/evaluate_npu.py`、`src/rwkv_rosa/native/`：RWKV-7 NPU 推理和 CPU 记忆增强实现。
- `src/tests/`：算法和运行逻辑的源代码测试。
- `src/third_party/`、`src/vendor/`：依赖代码及对应许可证。
- `evaluation_manifest.json`：当前实验样例与模型/检查点引用配置。
- `cases/`、`manifest.json`：归档复算模式使用的已保存样例。
- `experiments/logs/`：从原工作目录复制的运行日志，不纳入 Git。

## 运行

```bash
bash run_base.sh
bash run_rgram.sh
```

默认评测入口使用 NPU 4、5、6、7，每卡 batch size 为 4；可通过 `--device`、`--devices` 和 `--batch-size` 覆盖。运行依赖目标机上已配置的 CANN、`rgram` conda 环境、RWKV-7 基座权重和 R-gram 检查点。权重不存放在本仓库；具体路径记录于 `evaluation_manifest.json`。

环境依赖清单见 `conda-environment.yml`、`requirements-lock.txt` 及 `src/requirements*.txt`。
