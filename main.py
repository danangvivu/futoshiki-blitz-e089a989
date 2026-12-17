import os
import sys

# Futoshiki solver built for speed in pure Python.
#
# Each cell's possible values are a bitmask (bit v means value v+1).
# Propagation is queue-driven: a cell reduced to one value removes that
# value from its row and column, and every inequality trims the smaller
# cell below the larger cell's maximum and the larger cell above the
# smaller cell's minimum, carrying bounds through empty cells.  After
# the queue drains, rows and columns touched by a change are scanned
# for hidden singles (a value that fits in only one cell of the unit),
# found with a once/twice bit trick.  Search then branches on the
# cell with the fewest remaining values, ties broken by inequality
# degree.  Tables that depend only on the grid size are cached across
# the puzzles of a batch.

POP = [bin(i).count("1") for i in range(256)]
_CACHE = {}


def _cache(n):
    t = _CACHE.get(n)
    if t is None:
        peers = []
        for r in range(n):
            for c in range(n):
                p = [r * n + cc for cc in range(n) if cc != c]
                p += [rr * n + c for rr in range(n) if rr != r]
                peers.append(tuple(p))
        units = [tuple(r * n + c for c in range(n)) for r in range(n)]
        units += [tuple(r * n + c for r in range(n)) for c in range(n)]
        full = (1 << n) - 1
        # GT[mask]: bits above mask's lowest set bit.
        # LT[mask]: bits below mask's highest set bit.
        # BOUNDS[mask]: encodes (lowest, highest) to detect bound changes.
        GT = [full ^ ((1 << (mask & -mask).bit_length()) - 1) if mask else 0
              for mask in range(256)]
        LT = [(1 << (mask.bit_length() - 1)) - 1 if mask else 0
              for mask in range(256)]
        BOUNDS = [((mask & -mask).bit_length() << 3) | mask.bit_length()
                  for mask in range(256)]
        dirty_bit = [(1 << (i // n)) | (1 << (n + i % n))
                     for i in range(n * n)]
        unit_of_bit = {1 << u: units[u] for u in range(2 * n)}
        t = (tuple(peers), full, GT, LT, BOUNDS, dirty_bit, unit_of_bit)
        _CACHE[n] = t
    return t


def solve(n, givens, ineqs):
    peers, full, GT, LT, BOUNDS, dirty_bit, unit_of_bit = _cache(n)
    m = n * n
    smaller_adj = [[] for _ in range(m)]  # neighbours greater than the cell
    larger_adj = [[] for _ in range(m)]   # neighbours smaller than the cell
    for a, b in ineqs:
        smaller_adj[a].append(b)
        larger_adj[b].append(a)
    deg = [len(smaller_adj[i]) + len(larger_adj[i]) for i in range(m)]
    dom0 = [full] * m
    stack0 = []
    for i, g in enumerate(givens):
        if g:
            dom0[i] = 1 << (g - 1)
            stack0.append(i)
    for a, b in ineqs:
        stack0.append(a)
        stack0.append(b)

    def propagate(dom, stack, dirty):
        # state[i]: bounds code in low 7 bits, singleton-processed flag on top
        state = bytearray(b"\x7f" * m)
        inq = bytearray(m)
        for i in stack:
            inq[i] = 1
        push = stack.append
        pop = stack.pop
        peers_ = peers
        smaller_ = smaller_adj
        larger_ = larger_adj
        GT_ = GT
        LT_ = LT
        BOUNDS_ = BOUNDS
        dirty_bit_ = dirty_bit
        unit_of_bit_ = unit_of_bit
        full_ = full
        while True:
            while stack:
                i = pop()
                inq[i] = 0
                di = dom[i]
                if not di:
                    return False
                st = state[i]
                if di & (di - 1) == 0 and not st & 128:
                    state[i] = st | 128
                    for p in peers_[i]:
                        dp = dom[p]
                        if dp & di:
                            dp &= ~di
                            if not dp:
                                return False
                            dom[p] = dp
                            dirty |= dirty_bit_[p]
                            if not inq[p]:
                                inq[p] = 1
                                push(p)
                code = BOUNDS_[di]
                if code == st & 127:
                    continue
                state[i] = (state[i] & 128) | code
                for other in smaller_[i]:  # i < other
                    do = dom[other]
                    di = dom[i]
                    no = do & GT_[di]
                    ni = di & LT_[do]
                    if not no or not ni:
                        return False
                    if no != do:
                        dom[other] = no
                        dirty |= dirty_bit_[other]
                        if not inq[other]:
                            inq[other] = 1
                            push(other)
                    if ni != di:
                        dom[i] = ni
                        dirty |= dirty_bit_[i]
                        if not inq[i]:
                            inq[i] = 1
                            push(i)
                for other in larger_[i]:  # i > other
                    do = dom[other]
                    di = dom[i]
                    no = do & LT_[di]
                    ni = di & GT_[do]
                    if not no or not ni:
                        return False
                    if no != do:
                        dom[other] = no
                        dirty |= dirty_bit_[other]
                        if not inq[other]:
                            inq[other] = 1
                            push(other)
                    if ni != di:
                        dom[i] = ni
                        dirty |= dirty_bit_[i]
                        if not inq[i]:
                            inq[i] = 1
                            push(i)
            if not dirty:
                return True
            scan = dirty
            dirty = 0
            while scan:
                bit_u = scan & -scan
                scan ^= bit_u
                unit = unit_of_bit_[bit_u]
                once = 0
                twice = 0
                for i in unit:
                    d = dom[i]
                    twice |= once & d
                    once |= d
                if once != full_:
                    return False
                hidden = once & ~twice
                while hidden:
                    bit = hidden & -hidden
                    hidden ^= bit
                    for i in unit:
                        if dom[i] & bit:
                            if dom[i] != bit:
                                dom[i] = bit
                                dirty |= dirty_bit_[i]
                                if not inq[i]:
                                    inq[i] = 1
                                    push(i)
                            break
            if not stack and not dirty:
                return True

    def search(dom):
        best = -1
        best_c = n + 1
        best_deg = -1
        best_mask = 0
        deg_ = deg
        for i, d in enumerate(dom):
            c = POP[d]
            if c > 1 and (c < best_c or (c == best_c and deg_[i] > best_deg)):
                best_c = c
                best_deg = deg_[i]
                best = i
                best_mask = d
        if best < 0:
            return dom
        mm = best_mask
        while mm:
            bit = mm & -mm
            mm ^= bit
            child = dom[:]
            child[best] = bit
            if propagate(child, [best], dirty_bit[best]):
                r = search(child)
                if r is not None:
                    return r
        return None

    if not propagate(dom0, stack0, (1 << (2 * n)) - 1):
        return None
    sol = search(dom0)
    return [d.bit_length() for d in sol]


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    try:
        names = sorted(x for x in os.listdir(in_dir) if x.endswith(".in"))
    except OSError:
        names = []
    if names:
        name = names[0]
        with open(os.path.join(in_dir, name), "rb") as f:
            data = f.read()
    else:
        name = None
        data = sys.stdin.buffer.read()
    nums = list(map(int, data.split()))
    pos = 0
    t = nums[pos]
    pos += 1
    out_lines = []
    for _ in range(t):
        n = nums[pos]
        k = nums[pos + 1]
        pos += 2
        givens = nums[pos:pos + n * n]
        pos += n * n
        ineqs = []
        for _ in range(k):
            r1, c1, r2, c2 = nums[pos:pos + 4]
            pos += 4
            ineqs.append((r1 * n + c1, r2 * n + c2))
        sol = solve(n, givens, ineqs)
        for r in range(n):
            out_lines.append(" ".join(map(str, sol[r * n:(r + 1) * n])))
    text = "\n".join(out_lines) + "\n"
    if name is not None:
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, name[:-3] + ".out"), "w") as f:
            f.write(text)
    else:
        sys.stdout.write(text)


if __name__ == "__main__":
    main()
