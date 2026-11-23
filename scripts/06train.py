import json
import argparse
from pathlib import Path
from azocr import paths, charset
from azocr.train.recipes import run_recipes

parser = argparse.ArgumentParser(description="Train the models listed in a run plan.")
parser.add_argument("--plan", type=Path, default=paths.train_configs_dir / "tiny2m.json")
parser.add_argument("--packs", type=Path, default=paths.packs_dir / "h32")
parser.add_argument("--output", type=Path, default=paths.artifacts_dir / "runs")
args = parser.parse_args()
base = json.loads((paths.train_configs_dir / "base.json").read_text(encoding="utf-8"))
plan = json.loads(args.plan.read_text(encoding="utf-8"))
itos = charset.load_charset(paths.charset_path)
results = run_recipes(base, plan, args.packs, args.output, itos, paths.model_configs_dir)
print(json.dumps(results, indent=2))
