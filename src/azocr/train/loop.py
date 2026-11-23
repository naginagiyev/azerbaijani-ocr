import os
import csv
import copy
import json
import math
import time
import torch
import numpy as np
import torch.nn as nn
from pathlib import Path
from azocr.data.shards import LinePack, open_source
from torch.utils.data import DataLoader
from azocr.train.augment import augment
from azocr.decode.greedy import ctc_greedy
from azocr.models.tinycrnn import build_model
from azocr.infer.preprocess import pad_batch
from azocr.eval.metrics import aggregate, line_stats
from azocr.train.batches import LineBatches, plan_epoch

def learning_rate(step, total_steps, config):
    warmup = config["warmup_steps"]
    if step < warmup:
        return config["lr"] * (step + 1) / warmup
    progress = (step - warmup) / max(1, total_steps - warmup)
    return config["lr"] * 0.5 * (1 + math.cos(math.pi * progress))

def update_ema(ema, model, decay):
    source = model.state_dict()
    with torch.no_grad():
        for name, value in ema.state_dict().items():
            if value.is_floating_point():
                value.lerp_(source[name], 1 - decay)
            else:
                value.copy_(source[name])

def to_input(images, device):
    return images.to(device, non_blocking=True).float() / 255

def predict(model, pack, itos, device, batch_size=64):
    model.eval()
    order = np.argsort(pack.widths, kind="stable")
    texts = [""] * len(pack)
    for start in range(0, len(order), batch_size):
        part = order[start:start + batch_size]
        images, frames = pad_batch(pack.read(part), model.stride)
        with torch.no_grad():
            logits = model((to_input(torch.from_numpy(images), device) - 0.5) / 0.5).float().cpu().numpy()
        for row, index in enumerate(part):
            texts[index] = ctc_greedy(logits[row][:frames[row]], itos)
    return texts

def evaluate(model, packs, itos, device):
    result = {}
    for name, pack in packs.items():
        refs = ["".join(itos[i] for i in pack.label(index)) for index in range(len(pack))]
        hyps = predict(model, pack, itos, device)
        result[name] = aggregate([line_stats(ref, hyp) for ref, hyp in zip(refs, hyps)])
    return result

def save_checkpoint(path, model, ema, optimizer, scaler, position, best, config, itos):
    state = {"model": model.state_dict(), "ema": ema.state_dict(), "optimizer": optimizer.state_dict(),
             "scaler": scaler.state_dict(), "position": position, "best": best, "config": config, "itos": itos,
             "rng": torch.get_rng_state()}
    if torch.cuda.is_available():
        state["cuda_rng"] = torch.cuda.get_rng_state_all()
    temporary = Path(f"{path}.tmp")
    torch.save(state, temporary)
    os.replace(temporary, path)

def run(config, packs_dir, run_dir, itos, resume=None):
    torch.manual_seed(config["seed"])
    start_time = time.time()
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_amp = config["amp"] and device == "cuda"
    sources = [open_source(packs_dir, source, itos) for source in config["sources"]]
    weights = [source["weight"] for source in config["sources"]]
    widths = [pack.widths for pack in sources]
    eval_packs = {name: LinePack(Path(packs_dir) / name) for name in config["eval"]}
    model = build_model(config["model"], len(itos), sources[0].height).to(device)
    ema = copy.deepcopy(model)
    if ema.rnn is not None:
        ema.rnn.flatten_parameters()
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["lr"], weight_decay=config["weight_decay"])
    scaler = torch.amp.GradScaler(device, enabled=use_amp)
    criterion = nn.CTCLoss(blank=0, zero_infinity=True)
    steps_per_epoch = len(plan_epoch(widths, weights, config["lines_per_epoch"], config["batch_size"], config["seed"], 0))
    total_steps = steps_per_epoch * config["epochs"]
    position = {"step": 0, "epoch": 0, "batch": 0}
    best = None
    if resume:
        state = torch.load(resume, map_location=device, weights_only=True)
        model.load_state_dict(state["model"])
        ema.load_state_dict(state["ema"])
        optimizer.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        position, best = state["position"], state["best"]
        torch.set_rng_state(state["rng"].cpu())
        if device == "cuda":
            torch.cuda.set_rng_state_all([value.cpu() for value in state["cuda_rng"]])
        print(f"resumed at step {position['step']} of {total_steps}", flush=True)
    latest_path = run_dir / "latest.pt"
    parameters = sum(parameter.numel() for parameter in model.parameters())
    print(f"device {device}, parameters {parameters}, steps per epoch {steps_per_epoch}, total {total_steps}", flush=True)
    log_file = open(run_dir / "log.csv", "a", newline="", encoding="utf-8")
    log = csv.writer(log_file)
    status, trained_lines, train_seconds, loss_sum, loss_count = "finished", 0, 0.0, 0.0, 0

    def checkpoint():
        save_checkpoint(latest_path, model, ema, optimizer, scaler, position, best, config, itos)

    for epoch in range(position["epoch"], config["epochs"]):
        position["epoch"] = epoch
        batches = plan_epoch(widths, weights, config["lines_per_epoch"], config["batch_size"], config["seed"], epoch)
        dataset = LineBatches(sources, batches[position["batch"]:], model.stride)
        loader = DataLoader(dataset, batch_size=None, num_workers=config["workers"], pin_memory=device == "cuda",
                            generator=torch.Generator())
        model.train()
        step_start = time.time()
        for images, frames, targets, target_sizes in loader:
            for group in optimizer.param_groups:
                group["lr"] = learning_rate(position["step"], total_steps, config)
            with torch.no_grad():
                inputs = (augment(to_input(images, device), config["augment"]) - 0.5) / 0.5
            with torch.autocast(device, dtype=torch.float16, enabled=use_amp):
                logits = model(inputs)
            log_probs = logits.float().log_softmax(2).permute(1, 0, 2)
            loss = criterion(log_probs, targets.to(device), frames.to(device), target_sizes.to(device))
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), config["clip"])
            scaler.step(optimizer)
            scaler.update()
            position["step"] += 1
            position["batch"] += 1
            update_ema(ema, model, min(config["ema_decay"], (1 + position["step"]) / (10 + position["step"])))
            trained_lines += len(images)
            loss_sum += loss.item()
            loss_count += 1
            train_seconds = train_seconds + time.time() - step_start
            step_start = time.time()
            if position["step"] % config["log_steps"] == 0:
                print(f"step {position['step']}/{total_steps} loss {loss_sum / loss_count:.4f} "
                      f"lines/s {trained_lines / train_seconds:.0f} min {(time.time() - start_time) / 60:.1f}", flush=True)
                log.writerow(["train", position["step"], loss_sum / loss_count, trained_lines / train_seconds])
                log_file.flush()
                loss_sum, loss_count = 0.0, 0
            if position["step"] % config["checkpoint_steps"] == 0:
                checkpoint()
            over_time = (time.time() - start_time) / 60 >= config["max_minutes"]
            if over_time or position["step"] == config.get("stop_step"):
                status = "stopped_early"
                break
        del loader
        if status == "stopped_early":
            break
        position["batch"] = 0
        position["epoch"] = epoch + 1
        scores = evaluate(ema, eval_packs, itos, device)
        print(f"epoch {epoch + 1}/{config['epochs']}", json.dumps(scores), flush=True)
        for name, values in scores.items():
            log.writerow(["eval", position["step"], name, values["cer"], values["wer"], values["diacritics_cer"]])
        log_file.flush()
        score = scores[config["select"]]["cer"]
        if best is None or score < best["cer"]:
            best = {"cer": score, "epoch": epoch + 1, "scores": scores}
            torch.save({"model": ema.state_dict(), "config": config, "itos": itos}, run_dir / "best.pt")
        checkpoint()
    checkpoint()
    log_file.close()
    summary = {"run_id": config["run_id"], "status": status, "position": position, "total_steps": total_steps,
               "parameters": parameters, "best": best, "lines_per_second": trained_lines / max(train_seconds, 1e-9),
               "minutes": (time.time() - start_time) / 60, "device": device}
    (run_dir / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary
