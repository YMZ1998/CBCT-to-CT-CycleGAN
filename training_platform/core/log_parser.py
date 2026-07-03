import json
import re
from pathlib import Path


EPOCH_LOSS_RE = re.compile(r"\[train epoch\s+(\d+)\]\s+loss:\s*([0-9.eE+-]+)")
GEN_LR_RE = re.compile(r"Generator LR:\s*([0-9.eE+-]+)")
DISC_LR_RE = re.compile(r"Discriminator LR:\s*([0-9.eE+-]+)")
RESUME_RE = re.compile(r"Resumed from epoch\s+(\d+)\.\s+Next epoch:\s+(\d+)")
EPOCH_SUMMARY_RE = re.compile(r"Epoch\s+(\d+)/(\d+).*?loss_G:\s*([0-9.eE+-]+)")


def read_log(path, max_chars=None):
    path = Path(path)
    if not path.exists():
        return ""
    text = path.read_text(encoding="utf-8", errors="replace")
    if max_chars and len(text) > max_chars:
        return text[-max_chars:]
    return text


def parse_training_log_text(text):
    latest = {}
    metrics = []

    for match in RESUME_RE.finditer(text):
        latest["resumed_from_epoch"] = int(match.group(1))
        latest["next_epoch"] = int(match.group(2))

    for match in EPOCH_LOSS_RE.finditer(text.replace("\r", "\n")):
        metric = {
            "epoch": int(match.group(1)),
            "loss": float(match.group(2)),
        }
        metrics.append(metric)
        latest.update(metric)

    for match in EPOCH_SUMMARY_RE.finditer(text.replace("\r", "\n")):
        metric = {
            "epoch": int(match.group(1)),
            "n_epochs": int(match.group(2)),
            "loss": float(match.group(3)),
        }
        metrics.append(metric)
        latest.update(metric)

    for match in GEN_LR_RE.finditer(text):
        latest["generator_lr"] = float(match.group(1))
        if metrics:
            metrics[-1]["generator_lr"] = latest["generator_lr"]

    for match in DISC_LR_RE.finditer(text):
        latest["discriminator_lr"] = float(match.group(1))
        if metrics:
            metrics[-1]["discriminator_lr"] = latest["discriminator_lr"]

    return latest, metrics


def parse_training_log(path):
    return parse_training_log_text(read_log(path))


def write_metrics_jsonl(log_path, metrics_path):
    latest, metrics = parse_training_log(log_path)
    metrics_path = Path(metrics_path)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with metrics_path.open("w", encoding="utf-8") as handle:
        for metric in metrics:
            handle.write(json.dumps(metric, ensure_ascii=False) + "\n")
    return latest, metrics

