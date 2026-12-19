#!/usr/bin/env python3
"""把早停这一轮 5 折微调的进度上报到 ResearchDesk。

企业微信由 ResearchDesk 服务端按通知设置转发。这里不保存微信凭据，
也不读取受试者、路径或权重。上报失败只记错误类型，不中断训练。
"""

from __future__ import annotations

import json
import os
import re
import sys
import time
import uuid
from pathlib import Path

sys.path.insert(0, "/home/sun/services/research-desk")
from training_reporter import ResearchDeskReporter  # noqa: E402

LOG_DIR = Path("/home/sun/Documents/DLBCL/logs/finetune_train")
DRIVER_LOG = LOG_DIR / "driver_es.log"
PID_FILE = LOG_DIR / "train.pid"
STATE_FILE = LOG_DIR / "researchdesk_state_es.json"
RESULT_ROOT = Path(
    "/home/sun/Documents/DLBCL/autoPET/nnUNet_results/Dataset501_DLBCL_Lesion/"
    "autoPET3_Trainer_DLBCL_ES_LR1e4__nnUNetResEncUNetLPlansMultiTalent__3d_fullres"
)
RUN_NAME = "DLBCL lesion finetune early stop"
NODE_ID = "sun-ms-7e06"
EPOCHS_PER_FOLD = 80


def _reporter(run_id: str) -> ResearchDeskReporter:
    env_file = Path.home() / ".config/research-desk/compute-agent.env"
    endpoint = ""
    for line in env_file.read_text(encoding="utf-8").splitlines():
        if line.startswith("RESEARCH_DESK_URL="):
            endpoint = line.split("=", 1)[1].strip()
    secret = (Path.home() / ".config/research-desk/compute-agent.secret").read_text(encoding="utf-8").strip()
    if not endpoint or not secret:
        raise RuntimeError("Missing ResearchDesk endpoint or secret")
    reporter = ResearchDeskReporter(endpoint, secret, NODE_ID, RUN_NAME, run_id=run_id)
    reporter.node_name = "Sun工作站"
    return reporter


def _post(reporter: ResearchDeskReporter, state: str, *, epoch: int, step: int, metrics: dict, message: str, event_id: str, sequence: int) -> None:
    payload = {
        "type": "training",
        "nodeId": reporter.node_id,
        "nodeName": getattr(reporter, "node_name", "Sun工作站"),
        "runId": reporter.run_id,
        "runName": reporter.run_name,
        "state": state,
        "epoch": epoch,
        "step": step,
        "metrics": metrics,
        "message": message,
        "eventId": event_id,
        "sequence": sequence,
    }
    # 复用官方上报器的 HTTPS 发送，只补上事件编号和序号。
    original = reporter.report

    def send(reported_state: str, **kwargs: object) -> None:
        if reported_state != state:
            raise RuntimeError("state mismatch")
        import json as _json
        import urllib.error
        import urllib.request
        body = _json.dumps(payload).encode("utf-8")
        request = urllib.request.Request(
            f"{reporter.endpoint}/api/compute-monitor/agent",
            data=body,
            headers={"Authorization": f"Bearer {reporter.secret}", "Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=10) as response:
                if response.status >= 300:
                    raise RuntimeError(f"Research Desk returned {response.status}")
        except urllib.error.HTTPError as error:
            detail = error.read().decode("utf-8", "replace")[:180]
            raise RuntimeError(f"HTTP {error.code} {detail}") from error

    reporter.report = send  # type: ignore[method-assign]
    try:
        reporter.report(state)
    finally:
        reporter.report = original  # type: ignore[method-assign]


def _load_state() -> dict:
    if STATE_FILE.is_file():
        return json.loads(STATE_FILE.read_text(encoding="utf-8"))
    return {"run_id": f"dlbcl-finetune-{uuid.uuid4()}", "sequence": 0, "sent": [], "terminal": False}


def _save_state(state: dict) -> None:
    STATE_FILE.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")


def _process_alive() -> bool:
    if not PID_FILE.is_file():
        return False
    try:
        pid = int(PID_FILE.read_text().strip())
        os.kill(pid, 0)
    except (OSError, ValueError):
        return False
    cmdline = Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\x00", b" ").decode("utf-8", "replace")
    return "run_all_folds_detached.sh" in cmdline


def _current_fold(driver: str) -> int:
    started = [int(n) for n in re.findall(r"START_FOLD (\d+)", driver)]
    ended = [int(n) for n in re.findall(r"END_FOLD (\d+)", driver)]
    if not started:
        return 0
    if len(ended) >= len(started):
        return started[-1]
    return started[-1]


def _latest_training_log(fold: int) -> Path | None:
    folder = RESULT_ROOT / f"fold_{fold}"
    logs = sorted(folder.glob("training_log_*.txt"))
    return logs[-1] if logs else None


def _parse_epochs(text: str) -> list[dict]:
    epochs: list[dict] = []
    current: dict | None = None
    best = None
    for line in text.splitlines():
        if "New best EMA pseudo Dice:" in line or "New best val Tversky:" in line:
            best = float(line.rsplit(":", 1)[1].strip())
            if epochs:
                epochs[-1]["best_ema_dice"] = best
            continue
        match = re.search(r"Epoch (\d+)\s*$", line)
        if match:
            current = {"epoch": int(match.group(1))}
            continue
        if current is None:
            continue
        if "Current learning rate:" in line:
            current["learning_rate"] = float(line.rsplit(":", 1)[1].strip())
        elif "train_loss" in line:
            current["train_loss"] = float(line.rsplit(None, 1)[1])
        elif "val_loss" in line:
            current["val_loss"] = float(line.rsplit(None, 1)[1])
        elif "Pseudo dice" in line:
            numbers = re.findall(r"float\d+\(([-+]?\d+(?:\.\d+)?)\)", line)
            if numbers:
                current["pseudo_dice"] = float(numbers[0])
        elif "Val Tversky " in line and "New best" not in line:
            current["val_tversky"] = float(line.rsplit(None, 1)[1])
        elif "Val FN rate " in line:
            current["val_fn_rate"] = float(line.rsplit(None, 1)[1])
        elif "Epoch time:" in line:
            current["epoch_seconds"] = float(line.split("Epoch time:", 1)[1].split("s", 1)[0].strip())
            if "train_loss" in current and "pseudo_dice" in current:
                if best is not None:
                    current["best_ema_dice"] = best
                epochs.append(current)
            current = None
    return epochs


def _metrics(fold: int, row: dict) -> dict[str, float]:
    ordered = {
        "fold": float(fold),
        "pseudo_dice": row.get("pseudo_dice"),
        "val_tversky": row.get("val_tversky"),
        "val_fn_rate": row.get("val_fn_rate"),
        "train_loss": row.get("train_loss"),
        "val_loss": row.get("val_loss"),
        "best_ema_dice": row.get("best_ema_dice"),
        "epoch_seconds": row.get("epoch_seconds"),
        "learning_rate": row.get("learning_rate"),
    }
    return {key: float(value) for key, value in ordered.items() if isinstance(value, (int, float))}


def _send(state: dict, reporter: ResearchDeskReporter, report_state: str, epoch: int, metrics: dict, message: str, event_id: str) -> None:
    if event_id in state["sent"] or state.get("terminal"):
        return
    state["sequence"] = int(state["sequence"]) + 1
    step = int(metrics.get("fold", 0)) * EPOCHS_PER_FOLD + epoch
    try:
        _post(
            reporter,
            report_state,
            epoch=epoch,
            step=step,
            metrics=metrics,
            message=message,
            event_id=event_id,
            sequence=state["sequence"],
        )
    except Exception as error:  # noqa: BLE001
        state["sequence"] -= 1
        print(f"ResearchDesk report skipped: {type(error).__name__}: {error}", flush=True)
        return
    state["sent"].append(event_id)
    if report_state != "running":
        state["terminal"] = True
    _save_state(state)
    print(f"reported {report_state} {event_id}", flush=True)


def _this_run(driver: str) -> str:
    # 日志按次追加。只看最近一次 driver start 之后的内容，避免读到上一轮的 EVAL_DONE。
    marker = driver.rfind("driver start ")
    return driver[marker:] if marker >= 0 else driver


def once(state: dict, reporter: ResearchDeskReporter) -> bool:
    raw = DRIVER_LOG.read_text(encoding="utf-8", errors="replace") if DRIVER_LOG.is_file() else ""
    driver = _this_run(raw)
    fold = _current_fold(driver)
    log_path = _latest_training_log(fold)
    rows = _parse_epochs(log_path.read_text(encoding="utf-8", errors="replace")) if log_path else []
    if rows:
        last = rows[-1]
        _send(
            state,
            reporter,
            "running",
            int(last["epoch"]),
            _metrics(fold, last),
            f"Fold {fold} epoch completed",
            f"fold{fold}-epoch{last['epoch']}",
        )
    if "EVAL_DONE" in driver:
        metrics = _metrics(fold, rows[-1]) if rows else {"fold": float(fold)}
        epoch = int(rows[-1]["epoch"]) if rows else EPOCHS_PER_FOLD - 1
        _send(state, reporter, "completed", epoch, metrics, "Five-fold training finished", "run-completed")
        return True
    if not _process_alive() and "EVAL_DONE" not in driver:
        metrics = _metrics(fold, rows[-1]) if rows else {"fold": float(fold)}
        epoch = int(rows[-1]["epoch"]) if rows else 0
        _send(state, reporter, "failed", epoch, metrics, "Training process exited", "run-failed")
        return True
    return False


def main() -> None:
    state = _load_state()
    reporter = _reporter(state["run_id"])
    while True:
        if once(state, reporter):
            return
        time.sleep(30)


if __name__ == "__main__":
    main()
