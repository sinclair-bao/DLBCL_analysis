# ResearchDesk 训练监控接口与生产部署

本文用于将实际训练任务接入 ResearchDesk 的“计算监控”页面。工作站主动上报硬件摘要和训练事件；ResearchDesk 不 SSH 登录工作站、不扫描训练目录、不上传原始数据。

## 架构与边界

```text
compute-monitor-agent.mjs --POST--> /api/compute-monitor/agent --> compute_nodes
training_reporter.py     --POST--> /api/compute-monitor/agent --> training_runs / events
```

允许上报：节点显示名、CPU 压力、内存/磁盘百分比、GPU 利用率/显存/温度、训练状态、epoch、step、有限数值指标和已审核的结果逻辑引用。

禁止上报：受试者 ID、原始路径、样本表、DICOM/NIfTI、模型权重、完整日志、命令行参数、密钥或异常堆栈。

## 服务端配置

在 Ubuntu 服务端 `/home/sun/services/research-desk/.dev.vars` 中设置独立密钥：

```bash
COMPUTE_AGENT_SECRET=<long-random-secret>
```

它不能与 `SYNC_AGENT_SECRET`、`WECOM_AGENT_SECRET` 或 API 密钥混用。配置后执行：

```bash
chmod 600 /home/sun/services/research-desk/.dev.vars
systemctl --user restart research-desk.service
```

生产访问地址为 `https://sun-ms-7e06.tail837427.ts.net`。所有工作站应在同一 Tailnet；MagicDNS 解析失败时仍保留此 HTTPS 地址，并使用 `connect_ip` 指定服务器 Tailnet IP，不能改为跳过 TLS 的连接。

## 每台工作站安装硬件代理

### 凭据与身份

```bash
mkdir -p ~/.config/research-desk
chmod 700 ~/.config/research-desk

cat > ~/.config/research-desk/compute-agent.env <<'EOF'
RESEARCH_DESK_URL=https://sun-ms-7e06.tail837427.ts.net
RESEARCH_DESK_NODE_ID=compute-100-78-137-49
RESEARCH_DESK_NODE_NAME=GPU Workstation
RESEARCH_DESK_TAILNET_IP=100.78.137.49
# 仅 MagicDNS 无法解析时填写：
# RESEARCH_DESK_CONNECT_IP=100.x.x.x
EOF

printf '%s' '<COMPUTE_AGENT_SECRET>' > ~/.config/research-desk/compute-agent.secret
chmod 600 ~/.config/research-desk/compute-agent.env ~/.config/research-desk/compute-agent.secret
```

密钥文件仅保存密钥值；`RESEARCH_DESK_NODE_ID` 必须固定且唯一。训练代码必须使用同一个节点 ID。

### 手工验证

将本仓库 `compute-monitor-agent.mjs` 放在工作站，例如 `~/researchdesk-agent/`，运行：

```bash
set -a
. ~/.config/research-desk/compute-agent.env
set +a

node ~/researchdesk-agent/compute-monitor-agent.mjs \
  --endpoint "$RESEARCH_DESK_URL" \
  --secret-file ~/.config/research-desk/compute-agent.secret \
  --node-id "$RESEARCH_DESK_NODE_ID" \
  --name "$RESEARCH_DESK_NODE_NAME" \
  --tailnet-ip "$RESEARCH_DESK_TAILNET_IP" \
  --interval 30
```

最低周期为 15 秒。代理通过 `nvidia-smi` 读取 NVIDIA GPU 摘要；无 GPU 或未安装 `nvidia-smi` 时 CPU、内存和磁盘仍会正常上报。

### 用户级 systemd 常驻服务

创建 `~/.config/systemd/user/research-desk-compute-agent.service`：

```ini
[Unit]
Description=ResearchDesk compute monitor agent
After=network-online.target

[Service]
Type=simple
EnvironmentFile=%h/.config/research-desk/compute-agent.env
ExecStart=/usr/bin/node %h/researchdesk-agent/compute-monitor-agent.mjs --endpoint ${RESEARCH_DESK_URL} --secret-file %h/.config/research-desk/compute-agent.secret --node-id ${RESEARCH_DESK_NODE_ID} --name ${RESEARCH_DESK_NODE_NAME} --tailnet-ip ${RESEARCH_DESK_TAILNET_IP} --interval 30
Restart=always
RestartSec=15
NoNewPrivileges=true
UMask=0077

[Install]
WantedBy=default.target
```

如需直连服务器 Tailnet IP，在 `ExecStart` 尾部增加 `--connect-ip ${RESEARCH_DESK_CONNECT_IP}`。安装与查看：

```bash
systemctl --user daemon-reload
systemctl --user enable --now research-desk-compute-agent.service
sudo loginctl enable-linger "$USER"
systemctl --user status research-desk-compute-agent.service
journalctl --user -u research-desk-compute-agent.service -f
```

用户退出后 `linger` 保持代理运行。节点超过 150 秒没有上报会在网页显示离线。

## 训练事件接口

```text
POST /api/compute-monitor/agent
Authorization: Bearer <COMPUTE_AGENT_SECRET>
Content-Type: application/json
```

最小请求：

```json
{
  "type": "training",
  "nodeId": "compute-100-78-137-49",
  "nodeName": "GPU Workstation",
  "runId": "unique-run-id",
  "runName": "PD classification baseline",
  "state": "running"
}
```

| 字段 | 约束 |
| --- | --- |
| `type` | 固定 `training` |
| `nodeId`、`runId`、`runName`、`state` | 必填；`state` 为 `running`、`completed`、`failed` 或 `stopped` |
| `projectId` | 可选，但必须是已有 ResearchDesk 项目 ID |
| `epoch`、`step` | 可选有限数值 |
| `metrics` | 最多 30 个有限数值标量；不接受数组、NaN 或 Infinity |
| `artifactRefs` | 最多 20 个逻辑引用，如 `figure:roc-v3`，不用绝对路径 |
| `message` | 最多 500 字符，使用经审查的短说明 |
| `eventId` | 可选；重传同一事件时保持不变 |
| `sequence` | 可选递增正整数，用于乱序保护 |
| `occurredAt` | 可选 Unix 毫秒时间戳 |

服务端以 `runId:eventId` 去重；未指定 `eventId` 时使用请求摘要。`runId` 不能跨节点复用，终态后不能重新启动；较小 `sequence` 的迟到事件不会覆盖更新的运行状态。HTTP `200` 仅表示事件已被工作台接收。

## Python 训练模板

将仓库根目录 `training_reporter.py` 加入训练项目或 `PYTHONPATH`。该上报器只用标准库，HTTP 超时为 10 秒。分布式训练仅由 rank 0 上报：

```python
import os
import uuid
from pathlib import Path
from training_reporter import ResearchDeskReporter

secret = (Path.home() / ".config/research-desk/compute-agent.secret").read_text().strip()
reporter = ResearchDeskReporter(
    endpoint=os.environ["RESEARCH_DESK_URL"],
    secret=secret,
    node_id=os.environ["RESEARCH_DESK_NODE_ID"],
    run_name="PD classification baseline",
    project_id=os.environ.get("RESEARCH_DESK_PROJECT_ID") or None,
    run_id=f"pd-baseline-{uuid.uuid4()}",
    connect_ip=os.environ.get("RESEARCH_DESK_CONNECT_IP") or None,
)

def report_safely(state: str, **payload: object) -> None:
    if int(os.environ.get("RANK", "0")) != 0:
        return
    try:
        reporter.report(state, **payload)
    except Exception as error:
        # 监控网络异常不能终止训练；不输出异常详情。
        print(f"ResearchDesk report skipped: {type(error).__name__}")

last_metrics = {}
best_auc = None
try:
    for epoch in range(1, epochs + 1):
        loss = float(train_one_epoch(model, train_loader, optimizer))
        auc = float(validate(model, val_loader))
        best_auc = auc if best_auc is None else max(best_auc, auc)
        last_metrics = {"train_loss": loss, "val_auc": auc}
        report_safely("running", epoch=epoch, step=epoch * len(train_loader), metrics=last_metrics, message="Epoch completed")
    report_safely("completed", epoch=epochs, metrics={"best_val_auc": best_auc}, artifact_refs=["figure:roc-v3"], message="Validation completed")
except KeyboardInterrupt:
    report_safely("stopped", metrics=last_metrics, message="Training interrupted")
    raise
except Exception as error:
    report_safely("failed", metrics=last_metrics, message=f"Training failed: {type(error).__name__}")
    raise
```

指标先转换为 `float`，不要直接发送张量。建议按 epoch、固定步数或至少 15 秒上报，不要每 batch 请求网络。当前实现没有离线缓存：`report_safely` 会保护训练主流程，但不会自动补发失败事件。

## 生产验收与排障

1. 先在网页确认工作站节点和 GPU 摘要出现。
2. 运行短训练或模拟脚本，确认 completed 和 failed 运行、事件及项目关联出现。
3. 确认相同终态重传后未创建重复运行或事件。

```bash
python3 scripts/test-training-notifications.py --send --node-id "$RESEARCH_DESK_NODE_ID" --secret-file ~/.config/research-desk/compute-agent.secret
```

| 现象 | 检查顺序 |
| --- | --- |
| 401 | 密钥、`Authorization: Bearer` 格式、服务端重启 |
| 400 | 必填字段、状态、项目 ID、NaN/Infinity 指标 |
| 节点离线 | systemd、Tailnet、30 秒周期和 150 秒阈值 |
| HTTPS 失败 | MagicDNS；必要时使用 `connect_ip`，但保留 HTTPS endpoint |
| 训练被网络错误中止 | 使用 `report_safely`，不要让上报异常向训练主循环传播 |
