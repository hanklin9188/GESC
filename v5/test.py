from itertools import product

from .allocate import expand, solve


def check():
    costs = [[2, 0, -4], [1, 0, -1], [3, 0, -2]]
    p = solve([[[v] * 4 for v in row] for row in costs])

    def cost(xs):
        return sum(r[x + 1] for r, x in zip(costs, xs))

    assert cost(p) == min(cost(a) for a in product((-1, 0, 1), repeat=3) if not sum(a))
    assert sum(expand(p, 2016)) == 12 * 2016
    assert sum(map(abs, solve([[[0] * 4] * 3] * 7))) == 2
    print("PASS exhaustive budget check and tie handling")


if __name__ == "__main__":
    check()
