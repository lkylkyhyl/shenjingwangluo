"""Build the VQA v2 manifests and fetch the selected COCO 2014 images."""

from vqa.data import download_images, download_metadata, prepare
from vqa.files import SPLIT_SOURCES, parser, read_json


def main():
    cli = parser(__doc__)
    cli.add_argument("phase", choices=("metadata", "prepare", "images", "all"), nargs="?", default="all")
    cli.add_argument("--splits", nargs="+", choices=tuple(SPLIT_SOURCES), default=list(SPLIT_SOURCES))
    cli.add_argument("--workers", type=int, default=48)
    cli.add_argument("--limit", type=int, help="Optional maximum number of selected images to fetch")
    args = cli.parse_args()
    config = read_json(args.config)
    if args.phase in ("metadata", "all"):
        download_metadata(args.data_root)
    if args.phase in ("prepare", "all"):
        prepare(args.data_root, config)
    if args.phase in ("images", "all"):
        download_images(args.data_root, config, args.workers, args.splits, args.limit)


if __name__ == "__main__":
    main()
