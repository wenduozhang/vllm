# LWD DOWN Credit 流控设计（缺陷④ 方案 C 展开）

> 状态：**实验性实现 + 设计稿**。默认关闭（`down_credit_window = 0`）。对应 host 数据面
> 无端到端背压、early store 溢出导致断链/请求失败的根因。落地后需真机压测定参。

## 1. 目标与机制

host 模式 UCX eager 发送方无背压（见 `lwd_down_batching_design.md` / `lwd_edge_down_consumption_analysis.md`），
因此必须显式引入**端到端滑动窗口**：边端把"已消费水位"回给云端，云端只在
`水位 + 窗口` 内发送 DOWN，超出就**停止调度 decode**，等边端 ACK 再放行。

```
granted = acked_watermark + window
cloud 每发一个 down_seqno -> sent_watermark++
cloud 调度时若 (sent_watermark - acked_watermark) >= window  -> 停调度 decode（背压）
edge 每消费一个 down_seqno -> acked_watermark++ -> 周期回 ACK
```

## 2. 关键设计决策：门控放在云调度器，而非 worker

DOWN 发送在云 worker（`sample_tokens`），但 ACK 由云 engine（控制面 IO 线程）接收。
若让 worker 在 `sample_tokens` 里阻塞等 credit，会死锁：worker 阻塞 → RPC 不返回 →
engine step 不前进 → 新 ACK 无法被 engine 处理 → credit 永不推进。

因此门控放在**云调度器**（与 engine 同进程）：

- 调度器已知 `sent_watermark`（`_lwd_append_carrier_c2e` 里每条 carrier 的 `down_seqno`）；
- 调度器收到 ACK 即更新 `acked_watermark`；
- `_lwd_schedule_step` 在产 batch 前判断 `sent - acked >= window`，是则**清空 decode_ids**
  （只跑 prefill、不发 decode → 不产 DOWN），既不阻塞 RPC、又能自然背压。

```mermaid
flowchart LR
    E[Edge scheduler] -->|LwdDownAck watermark| CE[Cloud engine IO]
    CE --> CS[Cloud scheduler]
    CS -->|sent/acked 差 >= window| HOLD[清空 decode_ids]
    CS -->|差 < window| D[调度 decode]
    D --> W[Cloud worker send DOWN]
```

## 3. 消息与状态

### 3.1 消息（边 → 云，复用控制面）

```python
class LwdDownAck(msgspec.Struct, gc=False, tag=True):
    watermark: int   # 该 connection 已消费的最高 down_seqno
```

connection 由对端 peer 推导（与 `LwdRangeNotify` 同路），消息本身只带 `watermark`。
加入 `LwdEdgeToCloudMessage` 联合。

### 3.2 边端状态（`LwdEdgeScheduler`）

- `_lwd_down_consumed: dict[ConnectionId, int]`：已消费水位（`update_from_output` 每
  UNEMBED 结算后 `max(watermark, down_seqno)`）；
- `_lwd_down_last_acked: dict[ConnectionId, int]`：上次 ACK 的水位；
- 当 `consumed - last_acked >= ack_batch`（`ack_batch = max(1, window // 4)`）时，
  `lwd_send_to_cloud(connection, LwdDownAck(consumed))` 并推进 `last_acked`。

### 3.3 云端状态（`LwdCloudScheduler`）

- `_lwd_down_acked: dict[ConnectionId, int]`（engine 收到 ACK 经 `lwd_note_down_ack` 写入）；
- `_lwd_down_sent: dict[ConnectionId, int]`（`_lwd_append_carrier_c2e` 里 `max(sent, down_seqno)`）；
- `_lwd_down_window: int`（来自配置 `deployment.data_plane_host.down_credit_window`，0=关）；
- `_lwd_schedule_step` 顶部：若 `window > 0` 且 `sum(sent - acked) >= window` → `decode_ids = []`。

## 4. 窗口定参与边界

- `down_credit_window`：云端可领先边端的在途 DOWN 条数。必须 **< 4096**（early store 容量），
  起步建议 2048，真机压测再收紧；
- `ack_batch = window // 4`：ACK 合批，避免每条 c2e 对一条 ACK；
- finish/abort 跨窗：decode 被 hold 时 prefill 仍可调度（只停 decode、不停 prefill），
  请求生命周期不受影响；
- 断链重连：watermark 随 transport 会话语义（现有重连不清 seqno，见既有缺口）。

## 5. 影响面（均在 vllm 仓）

- `vllm/v1/lwd_control/lwd_comm/lwd_messages.py`：`LwdDownAck` + 联合；
- `vllm/config/lwd/topology.py`：`LwdHostDataPlane.down_credit_window`；
- `vllm/v1/lwd_control/control_edge_scheduler/lwd_edge_scheduler.py`：水位 + ACK 发送；
- `vllm/v1/lwd_control/control_cloud_scheduler/lwd_cloud_engine.py`：ACK 接收；
- `vllm/v1/lwd_control/control_cloud_scheduler/lwd_cloud_scheduler.py`：sent/acked 跟踪 +
  decode 门控。

## 6. 实验性与验证

- 默认关闭（`down_credit_window = 0`），两仓同版本启用（新消息类型需两端同 build）；
- 真机验证：8边8云 host 压测下 early store 峰值 < 4096、无 `early store overflow`、
  吞吐/首 token 延迟影响、finish/abort 时序；
- 与缺陷③（`max_down_inflight`）的关系：③是滞后的"新 prefill 宣告"门控，本方案是
  "已消费水位"驱动的真端到端 credit，二者可叠加（③兜底、本方案主控）。
