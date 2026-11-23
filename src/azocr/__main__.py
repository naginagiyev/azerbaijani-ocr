import argparse
from PIL import Image
from azocr.infer.page import read_page
from azocr.infer.recognize import Recognizer

parser = argparse.ArgumentParser(prog="python -m azocr", description="Read Azerbaijani text lines from images.")
parser.add_argument("images", nargs="+", help="line images")
parser.add_argument("--model", required=True, help="path to the .onnx model; its .json card must be next to it")
parser.add_argument("--threads", type=int, default=1)
parser.add_argument("--page", action="store_true", help="the images are whole pages: find the lines first")
args = parser.parse_args()
recognizer = Recognizer(args.model, threads=args.threads)
if args.page:
    for path in args.images:
        boxes, lines, text = read_page(recognizer, Image.open(path))
        print(text)
    raise SystemExit
texts = recognizer.read_batch([Image.open(path) for path in args.images])
for path, text in zip(args.images, texts):
    print(f"{path}\t{text}" if len(args.images) > 1 else text)
