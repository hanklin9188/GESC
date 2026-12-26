import triton
import triton.language as tl


@triton.jit(do_not_specialize=["start", "stop", "size"])
def _level(
    Left, Right, C, Penalty, Val, Num, Split, start, stop, size, B: tl.constexpr
):
    h = tl.program_id(1)
    node = start + tl.program_id(0) * B + tl.arange(0, B)
    valid = node < stop
    a = tl.load(Left + node, valid, 0) + h * size
    b = tl.load(Right + node, valid, 0) + h * size
    i = h * size + node
    lam = tl.load(Penalty + h)
    joint = tl.load(C + i, valid, 0.0) + lam
    sep = tl.load(Val + a) + tl.load(Val + b)
    split = sep < joint
    tl.store(Split + i, split, valid)
    tl.store(Val + i, tl.minimum(joint, sep), valid)
    tl.store(Num + i, tl.where(split, tl.load(Num + a) + tl.load(Num + b), 1), valid)


def level(tree, C, penalty, J, num, split, lo, hi):
    _level[(triton.cdiv(hi - lo, 128), C.size(0))](
        tree.left, tree.right, C, penalty, J, num, split, lo, hi, C.size(1), 128
    )
