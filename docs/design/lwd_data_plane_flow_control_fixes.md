# LWD 边云数据面缺陷修复实现说明（①②③⑤）

> 对应分支：`releases/v0.30.0`（vllm 仓 `vllm_main_base`）。本文记录对今日定位出的
> 四个数据面缺陷（①溢出死锁、②无超时挂死、③注入无界、⑤可观测性不足）的实现；
> 缺陷④的落地分析见 [lwd_edge_down_consumption_analysis.md](lwd_edge_down_consumption_analysis.md)。

## 1. 背景与根因

根因定性（今日结论）：

- **直接原因**：`_deliver()` 溢出时静默逐出全局最老帧，丢掉了消费者 0.3 秒后要
  接收的 `tag=21043`。
- **根本原因**：系统没有端到端流控。云侧发送速率只由自身 cloud-step 节奏决定，
  边侧消费速率由引擎 step 预算与 NPU 竞争决定，二者之间唯一的"耦合"是 early
  store——它只有 4096 容量、无背压、无准入、溢出即丢数据。

本变更集在不改动线协议的前提下，把"静默丢数据 / 永久挂死 / 只打日志"升级为
"fail-fast + 可恢复 + 可观测"，并为注入侧增加一个默认关闭的实验性门控。

## 2. 修复总览

| 缺陷 | 现象 | 修复 | 主要文件 |
| --- | --- | --- | --- |
| ① | `_deliver()` 溢出静默逐出队头 → 死锁 | 溢出 fail-fast（`_fail_all_pending` 断链重连），绝不静默丢帧 | `vllm/v1/lwd_comm/data_comm/ucx_channel.py` |
| ② | expect/recv 无超时 → 丢帧永久挂死 | 新增 recv deadline（`expect_timeout_s`），到期 fail 链路；skip 丢弃预投剥离出 `_expects` | `ucx_channel.py` |
| ③ | `lwd_edge_notify_range` 无在途门控 → 注入无界 | 实验性 DOWN 在途门控（默认关闭），按 c2e backlog 限额 HOLD prefill 门 | `lwd_cloud_dp_account.py`、`lwd_edge_scheduler.py`、`lwd_edge_engine.py` |
| ⑤ | 溢出仅 WARNING、stuck 只打日志 | 溢出/超时升级为 ERROR 并实际处置，日志补齐诊断字段 | `ucx_channel.py` |

传输层配置透传（daemon 模式）：`ucx_port.py` / `ucx_daemon.py` 透传
`expect_timeout_s`，并把 `CMD_RECV_DISCARD` 改为调用 `recv_discard`。

## 3. 详细设计

### 3.1 缺陷①：early store 溢出 fail-fast

`_deliver()` 原逻辑：`_early_count >= _early_max` 时 `next(t for t, dq in
self._early.items() if dq)` 取全局最老 tag 并 `popleft()` 丢弃 + `logger.warning`。

改动后：溢出即 `logger.error`（带 `count/cap/tag`）+ `_fail_all_pending(RuntimeError(...))`，
并 `return`（不再 park 该帧、不再丢弃任何帧）。`_fail_all_pending` 会：

- 失败所有在途 send 与所有等待配对的 expect；
- 清空 `_early`/`_discard`/请求路由表；
- 置 `_broken` 并触发 `on_broken`，connect 侧自动重连、serve 侧等待重连。

效果：丢帧不再静默腐蚀 tag 流，而是变成显式断链，等待中的消费者收到明确 error
（配合 3.2 的 deadline，任何丢帧都收敛为"可见错误 + 可恢复"而非"永久挂死"）。
该 error 在边端 `execute_lwd_unembed` 被**就地捕获并转成请求级失败**（见 3.5），
不再穿透 worker/引擎把实例带崩。

### 3.2 缺陷②：recv deadline + discard 剥离

**deadline**：`LwdUcxConfig` 新增 `expect_timeout_s: float = 5.0`（`0` 关闭）。
IO 循环每轮调用新增的 `_enforce_expect_timeout(now)`：当 `_expects` 非空且
`now - _expects_t0 >= expect_timeout_s`，取 `oldest = min(self._expects)`，打 ERROR
并 `_fail_all_pending`。默认 5s 与旧 `_EXPECTS_STUCK_S` 的判断一致（"帧通常毫秒级
到达"），但由"只打日志"升级为"实际 fail"。

**discard 剥离**：skip 路径（abort 的 seqno，对端可能根本没发）原先走普通
`recv(tag, cb=lambda op: None)`，会占用 `_expects` 槽并悬空——一旦启用 deadline 就会
被误判为丢帧而误断链。新增：

- `LwdUcxChannel.recv_discard(tag)`：入队 `("discard", tag)` 任务；
- `_do_discard(tag)`：有 early 帧则直接丢弃，否则 `self._discard[tag] += 1`；
- `_deliver()` 在配对 `_expects` 之后、落 early store 之前，先消费 `_discard`（命中
  则丢弃该帧）；
- `_discard` 在 `close`/`_fail_all_pending`/`_adopt_link` 时清空。

`_discard` 不计入 `_expects`、不参与 deadline，因此悬空无害（随链路重置清空）。

daemon 侧 `CMD_RECV_DISCARD` 从 `self._ch.recv(tag, cb=None)` 改为
`self._ch.recv_discard(tag)`，与 embedded 侧行为一致。

### 3.3 缺陷③：实验性 DOWN 在途门控

**信号**：每条 c2e notify 对应一帧已发送的 DOWN 帧（云端先发 DOWN 数据、再发
c2e notify），因此 `unembed_notify_queue` 长度 ≈ DOWN early store 压力，是一个滞后
但可用的粗粒度代理。

**实现**（默认关闭）：

- `LwdCloudDpAccount` 新增 `down_inflight` 计数、`max_down_inflight`（模块常量
  `LWD_MAX_DOWN_INFLIGHT = 0` 表示关闭）、`note_c2e_enqueued()` / `note_c2e_consumed()`
  / `down_gated()`；
- `is_gated()` 末尾追加 `return self.down_gated()`：当 `down_inflight >=
  max_down_inflight`（且 `max_down_inflight > 0`）时 HOLD 该 connection 的 prefill 门，
  从而暂停 `lwd_edge_notify_range` 的新宣告；
- `LwdEdgeEngineCore._lwd_dispatch_message` 收 c2e 时 `lwd_note_c2e_received(...)` +1，
  `LwdEdgeScheduler._lwd_schedule_unembed` 消费时 -1。

**局限**（代码注释已标注）：这是粗粒度、滞后的门控，只限制"新 prefill 宣告"，不能
立刻停下云端对已宣告 chunk 的解码输出；真正的端到端 DOWN credit/ACK 限窗（缺陷④
方案 C）需 RFC。默认关闭，通过拓扑配置
`deployment.data_plane_host.max_down_inflight` 开启（见 §4）。

### 3.4 缺陷⑤：可观测性

- 溢出：`logger.warning` → `logger.error`（含 `count/cap/tag`，见 3.1）；
- stuck：`logger.error`（只打日志）→ `logger.error` + 实际 `_fail_all_pending`（见 3.2），
  日志补齐 `oldest_tag / deadline / tags / early` 字段；
- 删除已无用的 `_EXPECTS_STUCK_S` 常量与 `_log_state` 里的"只打日志"分支。

### 3.5 请求级失败 containment（告警、不挂死、不崩实例）

传输层 fail-fast 的致命副作用是：`_fail_all_pending` 会让在途 recv 的 future 进入
ERROR，而边端 `execute_lwd_unembed` 原先对 `recv_future.result()` **无捕获**，异常会
穿透 worker → executor → 引擎 core（`RuntimeError("Worker failed ...")`），把实例带崩。

修复（`vllm_ascend/worker/lwd_edge_model/lwd_edge_model_runner.py`）：

- 对 `submit_recv → wait_on_current_stream → result` 的等待段包 `try/except RuntimeError`；
- 失败时走 vllm `logger.error` 打**告警**（`[LWD] ... seqno / dp_idx / reqs / err`，真实
  故障不受 `VLLM_LWD_LOG_LEVEL` 开关影响）；
- 返回空 token 输出（`sampled_token_ids = [[] for _ in req_ids]`），调度器
  `_lwd_deliver_unembed` 依 `_lwd_row_disposition` 把 `accepted>0` 的行标成
  `FinishReason.ERROR`，即受影响请求**就地失败**，实例继续运行。

云端 UP 侧（`_report_irecv_completions`）本就 `except Exception → _lwd_fail_early_recv_connection`
做连接级降级，不崩实例；因此本修复补齐了唯一会崩的边端 DOWN 路径。

## 4. 配置与调参

- `expect_timeout_s`：预投 recv 的等待上限，默认 `5.0`，`0` 关闭。若部署存在单步
  embed >5s 的长尾，可调大或置 `0`。ascend 侧 `ucx_io.py` 未显式传该值，即用默认。
- `deployment.data_plane_host.max_down_inflight`：实验性 DOWN 门控上限，默认 `0`
  （关闭）。设为正数（建议 <4096，与 early store 压测联动定参）即在边端启用：当某
  connection 的 c2e backlog 达到该值时，`is_gated` HOLD 该 connection 的新 prefill
  宣告。示例（拓扑 yaml）：
  ```yaml
  deployment:
    data_plane_comm: host
    data_plane_host:
      down_buffer_size: 32
      max_down_inflight: 2048
  ```

## 5. 测试清单（请审查）

- 新增 `tests/v1/lwd_comm/test_lwd_ucx_deliver_guard.py`（10 例，覆盖溢出 fail-fast、
  discard 剥离、deadline 触发/豁免/关闭）；
- 更新 `tests/v1/lwd_comm/test_lwd_ucx_state_log.py`（移除已迁移的 stuck 断言）；
- 扩展 `tests/v1/lwd_control/test_lwd_cloud_dp_account.py`（新增实验性门控的触发与
  默认关闭两例）。

## 6. 验证情况与风险

- 已做：全部改动 Python 文件 `ast.parse` 语法通过；新增/改动行宽 ≤88。
- 未做（需真机）：pytest（本机 `.venv` 无 vllm/torch/NPU）、UCX 链路行为、4096 溢出
  复现与 deadline 误触发压测。
- 风险点：
  - `expect_timeout_s=5s` 对极慢 UP 预投场景的误触发可能（云端侧会走
    `_lwd_fail_early_recv_connection` 做连接级降级，不崩实例），需真机长稳确认；
  - 边端 DOWN 溢出/超时已改为请求级失败 + 告警，不再崩实例；但断链-重连窗口内该
    connection 的在途 decode 会集中失败，需与 ③ 门控一起用才能止住
    "溢出-重连-再溢出"的抖动；
  - ③ 的 `down_inflight` 计数跨 IO/调度线程为粗粒度读写（与既有 `unembed_notify_queue`
    共享模式一致），仅用于实验门控。

## 7. 后续工作

- ③ 的门控值接入 `lwd_config`（遵循 7.9 配置优先），并做真机压测定参；
- 缺陷④ 方案 A（消费线程/流解耦）+ 方案 C（DOWN credit 流控）走 RFC issue 后再落地；
- bugfix 回归测试在真机环境跑通后，按团队规范起草 commit（英文祈使句、`(lwd)` 前缀、
  按功能拆分）。
