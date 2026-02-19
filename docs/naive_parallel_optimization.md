# NaiveRewardManager 并行化优化记录

**修改日期**: 2026-02-06
**修改文件**: `/home/jovyan/verl/verl/workers/reward_manager/naive.py`
**修改目的**: 优化 GRPO 训练中 reward 计算的性能瓶颈

---

## 背景

### 问题描述

在 CodeContests+ GRPO 训练中，`timing_s/reward` 占用了训练时间的 85%+：
- Step 1: reward 计算约 20 分钟，整体约 23 分钟
- Step 2: reward 计算约 18 分钟，整体约 19 分钟

### 根本原因

原始实现中，`naive.py` 串行调用 `compute_score`：

```python
# 原始实现 - 串行
for i in range(len(data)):
    data_item = data[i]
    # ... 预处理 ...
    score = self.compute_score(...)  # 逐个调用，64个样本串行执行
```

每个样本需要调用 SandboxFusion 执行代码测试，串行处理 64 个样本导致巨大延迟。

---

## 修改内容

### 1. 新增导入

```python
# 新增
from concurrent.futures import ThreadPoolExecutor, as_completed
```

### 2. 修改 `__init__` 方法

```python
# 原始
def __init__(self, tokenizer, num_examine, compute_score=None, reward_fn_key="data_source") -> None:

# 修改后
def __init__(self, tokenizer, num_examine, compute_score=None, reward_fn_key="data_source", max_workers=64) -> None:
    # ... 原有初始化 ...
    self.max_workers = max_workers  # 新增：最大并行 worker 数
```

### 3. 重构 `__call__` 方法

将原来的串行处理重构为三阶段并行处理：

#### 第一阶段：串行预处理（快速）

```python
tasks = []
for i in range(len(data)):
    data_item = data[i]
    # ... 解码 prompt 和 response ...
    tasks.append({
        "index": i,
        "valid_response_length": int(valid_response_length),  # 转为 int 避免线程问题
        "data_source": data_source,
        "solution_str": response_str,
        "ground_truth": ground_truth,
        "extra_info": extra_info,
        "prompt_str": prompt_str,
    })
```

#### 第二阶段：并行计算 score

```python
def compute_single(task):
    score = self.compute_score(
        data_source=task["data_source"],
        solution_str=task["solution_str"],
        ground_truth=task["ground_truth"],
        extra_info=task["extra_info"],
    )
    return task["index"], task["valid_response_length"], score, task

results = []
with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
    futures = [executor.submit(compute_single, task) for task in tasks]
    for future in as_completed(futures):
        results.append(future.result())
```

#### 第三阶段：收集结果

```python
# 按 index 排序确保顺序一致
results.sort(key=lambda x: x[0])

reward_extra_info = defaultdict(list)
already_print_data_sources = {}

for idx, valid_response_length, score, task in results:
    # 处理 score（可能是 dict 或标量）
    if isinstance(score, dict):
        reward = score["score"]
        for key, value in score.items():
            reward_extra_info[key].append(value)
    else:
        reward = score

    reward_tensor[idx, valid_response_length - 1] = reward
    # ... 调试打印 ...
```

---

## 完整修改后的代码

```python
# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# ...

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

import torch

from verl import DataProto
from verl.utils.reward_score import default_compute_score
from verl.workers.reward_manager import register
from verl.workers.reward_manager.abstract import AbstractRewardManager


@register("naive")
class NaiveRewardManager(AbstractRewardManager):
    """The reward manager."""

    def __init__(self, tokenizer, num_examine, compute_score=None, reward_fn_key="data_source", max_workers=64) -> None:
        self.tokenizer = tokenizer
        self.num_examine = num_examine
        self.compute_score = compute_score or default_compute_score
        self.reward_fn_key = reward_fn_key
        self.max_workers = max_workers

    def __call__(self, data: DataProto, return_dict: bool = False) -> torch.Tensor | dict[str, Any]:
        reward_from_rm_scores = self._extract_reward_from_rm_scores(data, return_dict)
        if reward_from_rm_scores is not None:
            return reward_from_rm_scores

        reward_tensor = torch.zeros_like(data.batch["responses"], dtype=torch.float32)

        # Step 1: Preprocess
        tasks = []
        for i in range(len(data)):
            data_item = data[i]
            prompt_ids = data_item.batch["prompts"]
            prompt_length = prompt_ids.shape[-1]
            valid_prompt_length = data_item.batch["attention_mask"][:prompt_length].sum()
            valid_prompt_ids = prompt_ids[-valid_prompt_length:]
            response_ids = data_item.batch["responses"]
            valid_response_length = data_item.batch["attention_mask"][prompt_length:].sum()
            valid_response_ids = response_ids[:valid_response_length]

            prompt_str = self.tokenizer.decode(valid_prompt_ids, skip_special_tokens=True)
            response_str = self.tokenizer.decode(valid_response_ids, skip_special_tokens=True)

            ground_truth = data_item.non_tensor_batch["reward_model"]["ground_truth"]
            data_source = data_item.non_tensor_batch[self.reward_fn_key]
            extra_info = data_item.non_tensor_batch.get("extra_info", {})
            num_turns = data_item.non_tensor_batch.get("__num_turns__", None)
            rollout_reward_scores = data_item.non_tensor_batch.get("reward_scores", {})
            extra_info["num_turns"] = num_turns
            extra_info["rollout_reward_scores"] = rollout_reward_scores

            tasks.append({
                "index": i,
                "valid_response_length": int(valid_response_length),
                "data_source": data_source,
                "solution_str": response_str,
                "ground_truth": ground_truth,
                "extra_info": extra_info,
                "prompt_str": prompt_str,
            })

        # Step 2: Parallel compute
        def compute_single(task):
            score = self.compute_score(
                data_source=task["data_source"],
                solution_str=task["solution_str"],
                ground_truth=task["ground_truth"],
                extra_info=task["extra_info"],
            )
            return task["index"], task["valid_response_length"], score, task

        results = []
        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            futures = [executor.submit(compute_single, task) for task in tasks]
            for future in as_completed(futures):
                results.append(future.result())

        # Step 3: Collect results
        results.sort(key=lambda x: x[0])

        reward_extra_info = defaultdict(list)
        already_print_data_sources = {}

        for idx, valid_response_length, score, task in results:
            if isinstance(score, dict):
                reward = score["score"]
                for key, value in score.items():
                    reward_extra_info[key].append(value)
            else:
                reward = score

            reward_tensor[idx, valid_response_length - 1] = reward

            data_source = task["data_source"]
            if data_source not in already_print_data_sources:
                already_print_data_sources[data_source] = 0

            if already_print_data_sources[data_source] < self.num_examine:
                already_print_data_sources[data_source] += 1
                print("[prompt]", task["prompt_str"])
                print("[response]", task["solution_str"])
                print("[ground_truth]", task["ground_truth"])
                if isinstance(score, dict):
                    for key, value in score.items():
                        print(f"[{key}]", value)
                else:
                    print("[score]", score)

        if return_dict:
            return {"reward_tensor": reward_tensor, "reward_extra_info": reward_extra_info}
        else:
            return reward_tensor
```

---

## 线程安全分析

| 组件 | 风险 | 说明 |
|------|------|------|
| `compute_score` | ✅ 安全 | 无状态函数，每次调用独立 |
| `task` dict | ✅ 安全 | 每个线程处理不同 task，参数只读 |
| `reward_tensor[idx, ...]` | ✅ 安全 | 每个线程写不同索引，无竞争 |
| SandboxFusion HTTP | ✅ 安全 | HTTP 调用天然支持并发 |
| `reward_extra_info` | ✅ 安全 | 并行完成后串行填充 |
| 调试打印 | ⚠️ 乱序 | 不影响正确性，仅日志顺序可能不一致 |

---

## 预期效果

| 指标 | 优化前 | 优化后 | 加速比 |
|------|--------|--------|--------|
| 64 样本 reward 计算 | 18-20 分钟 | 1-3 分钟 | 6-20x |
| 单步训练时间 | ~20 分钟 | ~5 分钟 | ~4x |

---

## 验证方法

```bash
# 运行 2 步训练
TOTAL_TRAIN_STEPS=2 bash examples/grpo_trainer/run_ccplus_grpo.sh

# 查看日志中的 timing_s/reward 指标
# 对比优化前后的值
```

---

## 调试指南

### 如果出现问题

1. **降低并行度**：修改 `max_workers` 参数
   ```python
   # 在调用处或配置中设置更小的值
   reward_manager = NaiveRewardManager(..., max_workers=16)
   ```

2. **回滚到串行版本**：设置 `max_workers=1`

3. **查看线程错误**：检查是否有未捕获的异常
   ```python
   for future in as_completed(futures):
       try:
           results.append(future.result())
       except Exception as e:
           print(f"Error in thread: {e}")
           raise
   ```

### 常见问题

1. **内存占用增加**：64 个并行任务可能增加内存使用，如有 OOM 可降低 `max_workers`

2. **SandboxFusion 过载**：如果 SandboxFusion 服务无法承受 64 并发，考虑：
   - 降低 `max_workers`
   - 增加 SandboxFusion 实例数

3. **结果不一致**：检查 `compute_score` 是否真正无状态

---

## 相关文件

- 修改的文件: `/home/jovyan/verl/verl/workers/reward_manager/naive.py`
- 训练脚本: `/home/jovyan/verl/examples/grpo_trainer/run_ccplus_grpo.sh`
- SandboxFusion 服务: `/home/jovyan/SandboxFusion/`
