"""Run the Spark integration demos from the repository root."""
import argparse
from importlib import import_module

from spark import Compiler


def main():
    names = ("sql", "image", "inference", "signals", "search")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("demo", choices=(*names, "all"), nargs="?", default="all")
    parser.add_argument("--gpu", action="store_true", help="also run on the active CuPy device")
    args = parser.parse_args()
    cp = None
    targets = (80, 89, 90)
    if args.gpu:
        try:
            import cupy as cp
        except ImportError:
            parser.error("--gpu requires CuPy and an NVIDIA GPU")
        sm = int(cp.cuda.Device().compute_capability)
        if sm not in targets:
            parser.error(f"No matching pack for SM{sm}")
        targets = (sm,)
    for sm in targets:
        print(f"SM{sm}: decoded SASS on CPU" + (" and GPU execution" if cp else " (no GPU execution)"))
        with Compiler(f"packs/sm{sm}.pack") as compiler:
            for name in names if args.demo == "all" else [args.demo]:
                import_module(f"demos.{name}").run(compiler, cp)


if __name__ == "__main__":
    main()
