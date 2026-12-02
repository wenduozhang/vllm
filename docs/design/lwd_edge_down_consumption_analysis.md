# LWD 边端 DOWN 消费解耦分析（缺陷④）

> 状态：**仅分析，未落地代码**。本文记录缺陷④（"消费与 prefill/decode 同线程同
> NPU 竞争，且 8 链路串行"）的根因与修复方案。任一方案落地都属于 worker /
> model-runner 路径上的架构性改动（>500 LOC），需先开 RFC issue 并在真机
> （Ascend 910B/C）验证后再评审。

## 问题

边端引擎在消费云端 DOWN 流（解码后的 hidden states）时，与 prefill/decode
共用同一个线程、同一条 NPU 计算流，内联执行。因此云端可以比边端消费更快地注入
DOWN 帧，这正是传输层 `ucx_channel` early store 溢出的直接触发源（见缺陷
①②③⑤）。

两个相互独立的症状：

1. **线程 / NPU 竞争。** `LwdEdgeModelRunner.execute_lwd_unembed` 在引擎 step
   线程与计算流上串行执行 `submit_recv` → `wait_on_current_stream` → `lm_head`
   → `select_token_batch`。一次慢的 DOWN 到达或一次大的 `lm_head`，会阻塞本该去跑
   下一批 prefill 的那条流——于是边端的**生产能力**恰好在**消费负载**上升时下降，
   形成 42% 的缺口，必然导致溢出。
2. **链路串行。** `_lwd_schedule_unembed` 每步最多从 `unembed_notify_queue` 弹出
   一条 c2e notify，因此 N 个云 DP（当前 8 个）在同一个引擎 step 上被轮询排空。
   一条链路卡住会阻塞全局排空；吞吐不随链路数扩展。

```mermaid
sequenceDiagram
    participant C as 云端 (DP 0..7)
    participant DP as DOWN 数据面
    participant E as 边端引擎线程
    participant NPU as 边端 NPU 计算流

    loop 每个边端 step（单线程）
        E->>E: prefill/decode（embed）批
        E->>E: 弹出 1 条 c2e notify（8 链路串行）
        E->>DP: submit_recv(down_seqno)
        E->>NPU: wait_on_current_stream + lm_head
    end
    C-->>DP: DOWN 帧（按云端 step 节奏发送，无背压）
    Note over DP: early store(4096) 在云端快于边端时溢出
```

## 候选方案

### 方案 A —— 独立 DOWN 消费线程 + 独立流（推荐）

把边端 worker 拆成两个角色：

- **计算线程/流**：仅 prefill/decode（embed），与现状一致。
- **消费线程/流**：独立的循环，排空 `unembed_notify_queue`，提交 DOWN receive，
  在私有流上跑 `lm_head`/采样，再通过现有的 `done`/`tokens` 回调（已经 MQ 跨线程
  安全）把完成 token 交回调度器。

```mermaid
flowchart LR
    subgraph 边端
        CT[计算线程] -->|embed 批| N1[NPU 计算流]
        UT[消费线程] -->|unembed 批| N2[NPU 消费流]
        Q[(unembed_notify_queue)] --> UT
        UT -->|edge_tokens_delivered| S[调度器]
    end
    DP[DOWN 数据面] -->|submit_recv| UT
```

- **优点**：消除竞争（消费线程在自有流上等待，计算流继续 prefill）；单链路变慢不再
  阻塞 prefill。
- **缺点**：双 NPU 流 + 流间顺序需仔细审计（device tensor、`record_stream`、
  `wait_stream`）；调度器 `update_from_output` 的 UNEMBED 收割路径需能从消费线程
  触达；需 RFC + 真机 profiling。

### 方案 B —— 每链路并行消费

把单一消费者扇出为每个云 DP（或每条 connection）一个消费任务，各自排空自己的
c2e notify FIFO，使 8 条链路并行排空、消除队头阻塞。

- **优点**：直接解决"8 链路串行"症状；吞吐随链路数扩展。
- **缺点**：N 条流/线程及其调度开销；顺序更复杂（每请求 token 仍需按序到达
  frontend）；与方案 A 重叠，最好在 A 之上再实现。

### 方案 C —— 传输层 DOWN credit/ACK 限窗

边端在 DOWN 通道上回显显式的 DOWN credit（或 ACK watermark），使云端按边端消费
节奏限制其解码输出。这是系统真正缺失的端到端流控，也是①②③的持久修复；与 A/B
正交（A/B 提升消费能力，C 限制注入）。

- **优点**：无论消费能力如何，都能限制 early store。
- **缺点**：线协议变更（两端必须同时支持）；需 RFC。

## 建议

落地 **方案 C（DOWN credit 流控）** 作为正确性修复，**方案 A（消费线程/流解耦）**
作为容量修复；方案 B 作为 A 之上的后续性能优化。此外，消息碎片化/量纲错配（云侧无
攒批、按条数计量）的专项设计见 [lwd_down_batching_design.md](lwd_down_batching_design.md)。
本次变更集均未落地，每一项都需要 RFC issue + 真机验证。

## 影响面

- 主代码位置：`vllm_ascend/worker/lwd_edge_model/lwd_edge_model_runner.py`
  （`execute_lwd_unembed`）。
- 次代码位置：`vllm/v1/lwd_control/control_edge_scheduler/lwd_edge_scheduler.py`
  （`_lwd_schedule_unembed`、`update_from_output`），是方案 A/B 的调度器交接点。
- 控制面 `unembed_notify_queue` 当前由 IO 线程与调度线程共享，方案 B 需改为显式的
  每链路队列。
