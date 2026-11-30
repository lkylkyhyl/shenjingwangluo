"""Run the trained model on a local image and an English question."""

import json
from pathlib import Path

from vqa.experiments import VARIANTS, load_checkpoint, run_identity
from vqa.files import parser, prepared_path, read_json
from vqa.model import OnlineModel, device_for_run, load_clip, load_processor, read_image


if __name__ == "__main__":
    cli = parser(__doc__)
    cli.add_argument("--variant", choices=tuple(VARIANTS), default="C")
    cli.add_argument("--image", type=Path, required=True)
    cli.add_argument("--question", required=True)
    cli.add_argument("--top-k", type=int, default=3)
    args = cli.parse_args()
    config = read_json(args.config)
    vocabulary = read_json(prepared_path(args.data_root, config) / "vocabulary.json")
    if not args.question.strip() or not 1 <= args.top_k <= len(vocabulary):
        cli.error("Enter a question and a valid top-k.")
    _, run = run_identity(args.data_root, config)
    device = device_for_run()
    model = OnlineModel(
        load_clip(args.data_root, config), load_processor(args.data_root, config), config,
        load_checkpoint(run / args.variant / "best.pt"), device, vocabulary,
    )
    print(json.dumps(model.predict(args.question, read_image(args.image), args.top_k), ensure_ascii=False, indent=2))
