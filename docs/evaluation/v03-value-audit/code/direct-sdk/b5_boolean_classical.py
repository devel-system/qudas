"""Direct: 3変数 Boolean 制約の古典全探索。"""

from __future__ import annotations

import itertools


def satisfies(bits):
    # clause: (x0 OR NOT x1)
    x0, x1, x2 = bits
    return bool(x0 or (not x1))


def main() -> None:
    print("style=direct-classical-boolean")
    sols = [bits for bits in itertools.product([0, 1], repeat=3) if satisfies(bits)]
    print(f"num_solutions={len(sols)} solutions={sols}")
    print("note=Grover/BBHT_search_same_feasibility_space_with_different_algorithm")


if __name__ == "__main__":
    main()
