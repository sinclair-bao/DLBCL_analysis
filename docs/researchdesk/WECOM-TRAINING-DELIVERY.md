# ResearchDesk 企业微信训练推送接口与生产部署

本文说明 ResearchDesk 如何将已接收的训练状态推送到企业微信。训练代码只调用训练监控接口；企业微信凭据、消息队列、节流与重试均留在服务器，不进入训练工作站。

## 发送链路

```text
训练脚本 -> POST /api/compute-monitor/agent -> training_runs / notification_outbox
                                                       |
个人机器人: research-desk-wecom-bot.service -> /api/notifications/agent -> 企业微信 WSS
群 Webhook:  research-desk-notifications.timer -> /api/notifications -> 企业微信 HTTPS
```

训练机器只保存 `COMPUTE_AGENT_SECRET`。不得安装企业微信 SDK，也不得保存 `WECOM_BOT_SECRET`、`WECOM_AGENT_SECRET` 或 `WECHAT_WEBHOOK_URL`。

## 推送数据和规则

“科研配置 → 企业微信通知”默认关闭。开启后可选择是否发送运行名称、数值指标和进度消息。

| 项目 | 实际规则 |
| --- | --- |
| 结束状态 | `completed`、`failed`、`stopped` 各运行各状态最多入队一次 |
| 进度状态 | 间隔为 `0` 时关闭；有效范围 5–1440 分钟 |
| 进度合并 | 同一运行按分钟窗口合并；需要持续上报 `running` |
| 允许内容 | 状态、运行 ID 前 8 位、epoch/step；可选名称和前 6 个指标 |
| 明确排除 | `message`、结果引用、日志、路径、附件、原始数据、权重和患者信息 |
| 历史事件 | 超过 24 小时的上报不再生成通知 |
| 关闭或解绑 | 取消尚未发送的任务；已发送和传输中的消息不可撤回 |

终态通知以 `runId:state` 去重。企业微信接口确认丢失时可能发生安全重试，因此不能保证端到端绝对一次投递。

## 推荐方案：个人智能机器人长连接

适合单人接收，无需企业微信群，也无需开放服务器回调地址。ResearchDesk 服务器主动建立企业微信 WSS 连接；机器人只处理绑定命令，不执行训练或文件操作。

### 企业微信配置

1. 创建或编辑智能机器人，选择 **API 模式**。
2. 选择 **使用长连接** 与 **仅个人使用**。
3. 保存 Bot ID 和 Secret。旧 URL 回调 Token / EncodingAESKey 不能用于长连接。

### Ubuntu 服务器安装

将凭据写入 `/home/sun/services/research-desk/.dev.vars`：

```bash
WECOM_BOT_ID=<bot-id>
WECOM_BOT_SECRET=<bot-secret>
# 由 prepare-wecom.py 在缺失时生成；不能与 COMPUTE_AGENT_SECRET 共用
WECOM_AGENT_SECRET=<private-bridge-secret>
```

```bash
chmod 600 /home/sun/services/research-desk/.dev.vars
cd /home/sun/services/research-desk
python3 deploy/ubuntu/prepare-wecom.py
npm ci --ignore-scripts --prefix services/wecom-bot
mkdir -p ~/.config/systemd/user
cp deploy/ubuntu/research-desk-wecom-bot.service ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user restart research-desk.service
systemctl --user enable --now research-desk-wecom-bot.service
sudo loginctl enable-linger sun
```

只运行一个相同 Bot ID 的长连接实例。多个实例会竞争连接，网页将显示连接冲突。

### 绑定与启用

1. 在 ResearchDesk“科研配置 → 企业微信通知”选择“个人智能机器人 · 长连接”。
2. 确认显示“机器人已连接”，点击“生成绑定码”。
3. 在与机器人**单聊**中发送页面生成的完整命令：`绑定 ResearchDesk <24位绑定码>`。
4. 绑定码 10 分钟内有效且仅可使用一次。刷新网页应显示已绑定。
5. 启用通知，设置进度间隔和允许外发字段，保存后点击“发送测试”。

机器人只接受精确的绑定命令；群聊、普通消息、过期码或已绑定后的再次绑定都不会变更设置。

### 长连接服务行为

`research-desk-wecom-bot.service` 每 15 秒更新连接状态并领取消息。每批最多 3 条，使用 65 秒全局锁；单条租约 120 秒，失败最多 5 次，并采用指数退避，最长等待 1 小时。

```bash
systemctl --user status research-desk-wecom-bot.service
journalctl --user -u research-desk-wecom-bot.service -n 80 --no-pager
```

日志只能包含连接状态，不应出现密钥、绑定码、用户 ID 或正文。

## 备选方案：企业微信群机器人 Webhook

适合多人接收。将群机器人 Webhook 写入服务器私有环境文件：

```bash
WECHAT_WEBHOOK_URL=https://qyapi.weixin.qq.com/cgi-bin/webhook/send?key=<secret>
```

ResearchDesk 仅接受官方 HTTPS 域名、固定路径和含 `key` 的地址。安装调度器：

```bash
cd /home/sun/services/research-desk
cp deploy/ubuntu/research-desk-notifications.{service,timer} ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user enable --now research-desk-notifications.timer
systemctl --user start research-desk-notifications.service
```

timer 约每 90 秒调用本机 `/api/notifications`，使用 `COMPUTE_AGENT_SECRET` 鉴权。网页一次仅选择一个通知通道，不要同时启用 Webhook 与个人机器人。

```bash
systemctl --user status research-desk-notifications.timer
journalctl --user -u research-desk-notifications.service -n 80 --no-pager
```

## 训练代码如何触发推送

无需在训练代码中编写企业微信逻辑。只要服务端通知已启用，训练监控上报会自动创建队列项：

```python
# 进度通知的前提：网页中设置了非零进度间隔，并持续调用 running。
reporter.running(
    epoch=epoch,
    step=global_step,
    metrics={"train_loss": float(loss), "val_auc": float(auc)},
    message="Epoch completed",  # 只在网页中显示，不会外发
)

reporter.completed(
    epoch=epochs,
    step=global_step,
    metrics={"best_val_auc": float(best_auc)},
    artifact_refs=["figure:roc-v3"],  # 不会外发
    message="Validation completed",
)

# 只上报异常类别，禁止传完整异常或文件路径。
except Exception as error:
    reporter.failed(message=f"Training failed: {type(error).__name__}")
    raise
```

进度间隔若为 30 分钟，30 分钟内多次 `running()` 最多生成一条进度消息。短训练或仅提交终态的训练一般只有结束通知。

## 验收步骤

1. 先检查计算监控页面已出现运行状态和指标，证明训练接口已接收事件。
2. 检查“科研配置 → 企业微信通知”队列：`pending` 为等待、`processing` 为发送中、`sent` 为企业微信接口确认、`failed` 为最终失败。
3. 在企业微信客户端确认实际收到；`sent` 表示接口确认，不等同于所有设备界面已显示。
4. 使用不读取科研数据的模拟脚本验证：

```bash
cd /home/sun/services/research-desk
python3 scripts/test-training-notifications.py \
  --send \
  --node-id sun-ms-7e06 \
  --endpoint http://127.0.0.1:8787 \
  --secret-file "$HOME/.config/research-desk/compute-agent.secret"
```

脚本会生成一个正常结束和一个刻意失败的 TEST 运行，并重复提交终态以测试去重；其中 failed 是预期测试状态，不是实际训练故障。

## 安全检查和故障排查

- 先审查运行名称和指标名，再启用名称/指标外发，确保不含患者信息、检查号、内部路径或未公开结果。
- `.dev.vars` 必须为 `600`，凭据不得进入 Git、日志、截图、实验记录或命令历史。
- 泄露时立即在企业微信吊销机器人 Secret 或 Webhook，更新服务器配置并重启相关服务。

| 现象 | 优先检查 |
| --- | --- |
| 机器人未连接 | Bot ID/Secret、长连接配置、服务状态、是否有旧实例抢占 |
| 无法启用个人通知 | 机器人已连接且已完成单聊绑定 |
| 队列持续 pending | 长连接服务或 Webhook timer、服务器本机 API、出站网络 |
| 队列 failed | `last_error`、凭据、Webhook、机器人状态和企业微信网络 |
| 完成训练未通知 | 当时通知是否开启、事件是否超过 24 小时、是否为重复终态 |
| 没有进度消息 | 间隔需为非零且至少 5 分钟，并持续发送 `running` |
