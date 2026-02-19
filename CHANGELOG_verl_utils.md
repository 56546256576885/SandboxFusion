# verl/utils 修改记录

## 2026-02-06: Sandbox API 请求超时重试优化

### 修改文件
`/home/jovyan/verl/verl/utils/reward_score/sandbox_fusion/utils.py`

### 问题描述
`call_sandbox_api` 函数的重试逻辑有缺陷：当发生 HTTP 请求超时（如 `ReadTimeout`）时，代码直接退出重试循环，导致本来可能正确的样本被错判为 0 分。

**修改前的代码 (第 159-161 行):**
```python
except requests.exceptions.RequestException as e:
    last_error = f"{log_prefix}API Request Error: {e}"
    break  # ❌ 直接退出，不重试
```

### 两种超时的区别

| 类型 | 原因 | 是否应重试 |
|------|------|-----------|
| `ReadTimeout` | HTTP 请求超时（网络/服务端压力） | ✅ 应该重试 |
| `TimeLimitExceeded` | 代码在沙箱中运行超时 | ❌ 不应重试（代码问题） |

### 修改内容

将异常处理逻辑改为对可重试错误进行重试：

```python
except requests.exceptions.Timeout as e:
    # 超时错误（ReadTimeout, ConnectTimeout）应该重试
    last_error = f"{log_prefix}API Request Timeout: {e}"
    logger.warning(last_error)
    if attempt < MAX_RETRIES - 1:
        delay = INITIAL_RETRY_DELAY * (attempt + 1)
        logger.info(f"{log_prefix}Retrying after {delay} seconds...")
        time.sleep(delay)
    continue  # 继续重试
except requests.exceptions.ConnectionError as e:
    # 连接错误也应该重试（可能是临时网络问题）
    last_error = f"{log_prefix}API Connection Error: {e}"
    logger.warning(last_error)
    if attempt < MAX_RETRIES - 1:
        delay = INITIAL_RETRY_DELAY * (attempt + 1)
        logger.info(f"{log_prefix}Retrying after {delay} seconds...")
        time.sleep(delay)
    continue  # 继续重试
except requests.exceptions.RequestException as e:
    # 其他请求错误（如 InvalidURL）不重试
    last_error = f"{log_prefix}API Request Error: {e}"
    break  # Exit retry loop on non-504 request errors
```

### 可重试 vs 不可重试错误

| 错误类型 | 重试 | 说明 |
|---------|------|------|
| `Timeout` (ReadTimeout, ConnectTimeout) | ✅ | 网络/服务端压力 |
| `ConnectionError` | ✅ | 临时网络问题 |
| 504 Gateway Timeout | ✅ | 服务端超时（已有逻辑） |
| `InvalidURL`, `MissingSchema` 等 | ❌ | 配置错误 |
| `JSONDecodeError` | ❌ | 响应格式错误 |

### 验证方法

1. 重启沙箱服务
2. 运行训练：`TOTAL_TRAIN_STEPS=2 bash examples/grpo_trainer/run_ccplus_grpo.sh`
3. 观察日志：
   - 应该看到 "Retrying after X seconds..." 的重试日志
   - API error 数量应该减少
4. 确认训练正常完成

### 验证结果 (2026-02-06 02:21)

- **训练状态**: 成功完成 (2/2 steps)
- **训练时间**: 24 分 50 秒
- **Step 1**: reward 计算 604s，得分 0.439
- **Step 2**: reward 计算 527s，得分 0.484
- **重试触发**: 本次训练沙箱响应正常，未触发超时重试
- **结论**: 代码修改无问题，重试逻辑会在网络/沙箱压力大时生效

**训练日志**: `/home/jovyan/verl/logs/ccplus_grpo_20260206_015408.log`

---

## 如何确认重试生效

在训练日志中搜索以下关键字：
```bash
grep -E "Retrying after|API Request Timeout|API Connection Error" /home/jovyan/verl/logs/*.log
```
