"""Kept so that `torchrun run.py` from a clone works as before; the code is cctorch/run.py (`torchrun -m cctorch.run`)."""
from cctorch.run import get_args_parser, main

if __name__ == "__main__":
    main(get_args_parser().parse_args())
