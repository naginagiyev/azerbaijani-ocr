import json
import torch
import traceback
from pathlib import Path
from azocr.data.shards import LinePack
from azocr.train.loop import predict, run
from azocr.models.tinycrnn import build_model

def save_predictions(run_dir, config, packs_dir, itos):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    state = torch.load(run_dir / "best.pt", map_location=device, weights_only=True)
    pack = LinePack(Path(packs_dir) / config["select"])
    model = build_model(config["model"], len(itos), pack.height).to(device)
    model.load_state_dict(state["model"])
    hyps = predict(model, pack, itos, device)
    refs = ["".join(itos[i] for i in pack.label(index)) for index in range(len(pack))]
    pairs = [{"ref": ref, "hyp": hyp} for ref, hyp in zip(refs, hyps)]
    text = json.dumps(pairs, ensure_ascii=False, indent=0) + "\n"
    (run_dir / "predictions.json").write_text(text, encoding="utf-8")

def run_recipe(recipe, base, overrides, packs_dir, output_dir, itos, models_dir=None):
    config = {**base, **overrides, **recipe}
    if models_dir and "model_name" in recipe:
        config["model"] = json.loads((Path(models_dir) / f"{recipe['model_name']}.json").read_text(encoding="utf-8"))
    run_dir = Path(output_dir) / recipe["run_id"]
    print(f"=== recipe {recipe['run_id']} ===", flush=True)
    try:
        summary = run(config, packs_dir, run_dir, itos)
        save_predictions(run_dir, config, packs_dir, itos)
    except Exception:
        traceback.print_exc()
        summary = {"run_id": recipe["run_id"], "status": "failed", "best": None}
    torch.cuda.empty_cache()
    return summary

def run_recipes(base, plan, packs_dir, output_dir, itos, models_dir=None):
    overrides = {key: plan[key] for key in ["epochs", "max_minutes"]}
    results = [run_recipe(recipe, base, overrides, packs_dir, output_dir, itos, models_dir) for recipe in plan["runs"]]
    scored = [result for result in results if result["best"]]
    if scored:
        winner = min(scored, key=lambda result: result["best"]["cer"])
        if winner["run_id"] in plan["add_if_best"]:
            results.append(run_recipe(plan["extra"], base, overrides, packs_dir, output_dir, itos))
    path = Path(output_dir) / "recipes.json"
    path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    return results
