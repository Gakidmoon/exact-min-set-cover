#!/usr/bin/env python3
"""Exact minimum set cover: lower bounds + iterative-deepening branch and bound."""
import os


def solve_instance(U, raw):
    full = (1 << U) - 1
    masks = []
    seen = set()
    for m in raw:
        if m and m not in seen:
            seen.add(m)
            masks.append(m)
    if not masks:
        return -1
    union = 0
    for m in masks:
        union |= m
    if union != full:
        return -1

    # Remove subsets dominated by a superset (never needed for a minimum cover).
    masks.sort(key=int.bit_count, reverse=True)
    kept = []
    for m in masks:
        for k in kept:
            if m & k == m:
                break
        else:
            kept.append(m)
    masks = kept
    n = len(masks)

    # For each element: bitmask of subsets covering it, and bitmask of
    # elements that share at least one subset with it.
    cover = [0] * U
    conflict = [0] * U
    for j, m in enumerate(masks):
        bit = 1 << j
        x = m
        while x:
            lb = x & -x
            e = lb.bit_length() - 1
            cover[e] |= bit
            conflict[e] |= m
            x ^= lb

    max_size = masks[0].bit_count()
    # Sum of the t largest subsets must reach U, so t is a lower bound.
    s = 0
    lb_size = 0
    for m in masks:
        s += m.bit_count()
        lb_size += 1
        if s >= U:
            break
    el_order = sorted(range(U), key=lambda e: cover[e].bit_count())
    order_bits = [1 << e for e in el_order]
    order_conf = [conflict[e] for e in el_order]

    def lower_bound(rem, depth_left):
        if rem == 0:
            return 0
        cnt = rem.bit_count()
        lb = (cnt + max_size - 1) // max_size
        if lb < lb_size and cnt == U:
            lb = lb_size
        if lb > depth_left:
            return lb
        blocked = 0
        indep = 0
        for bit, cf in zip(order_bits, order_conf):
            if rem & bit and not (blocked & bit):
                indep += 1
                if indep > lb:
                    lb = indep
                    if lb > depth_left:
                        return lb
                blocked |= cf
        return lb

    lb = lower_bound(full, U)
    order = sorted(range(n), key=lambda j: -masks[j].bit_count())
    ordered_masks = [masks[j] for j in order]
    rank = [0] * n
    for r, j in enumerate(order):
        rank[j] = r
    cover_r = [0] * U
    for e in range(U):
        c = cover[e]
        cr = 0
        while c:
            b = c & -c
            cr |= 1 << rank[b.bit_length() - 1]
            c ^= b
        cover_r[e] = cr
    order_pairs = [(order_bits[i], cover_r[e]) for i, e in enumerate(el_order)]

    fail_cache = {}

    def dfs(rem, depth):
        if rem == 0:
            return True
        if depth == 0:
            return False
        prev = fail_cache.get(rem)
        if prev is not None and depth <= prev:
            return False
        if lower_bound(rem, depth) > depth:
            fail_cache[rem] = depth
            return False
        if depth >= 3:
            cnt = rem.bit_count()
            hist = [0] * (max_size + 1)
            for m in ordered_masks:
                hist[(m & rem).bit_count()] += 1
            s2 = 0
            t2 = 0
            for g in range(max_size, 0, -1):
                c2 = hist[g]
                if c2:
                    need = (cnt - s2 + g - 1) // g
                    if need <= c2:
                        t2 += need
                        s2 = cnt
                        break
                    t2 += c2
                    s2 += c2 * g
            if t2 > depth:
                fail_cache[rem] = depth
                return False

        best_avail = 0
        best_count = 1000
        for bit, cr in order_pairs:
            if rem & bit:
                best_avail = cr
                best_count = cr.bit_count()
                break
        if best_count == 0:
            fail_cache[rem] = U
            return False

        if best_count == 1:
            m = ordered_masks[best_avail.bit_length() - 1]
            if dfs(rem & ~m, depth - 1):
                return True
            fail_cache[rem] = depth
            return False

        cands = []
        a = best_avail
        while a:
            b = a & -a
            j = b.bit_length() - 1
            cands.append(((ordered_masks[j] & rem).bit_count(), j))
            a ^= b
        cands.sort(reverse=True)
        tried = set()
        for _, j in cands:
            m = ordered_masks[j]
            if m in tried:
                continue
            tried.add(m)
            if dfs(rem & ~m, depth - 1):
                return True
        fail_cache[rem] = depth
        return False

    for k in range(lb, U + 1):
        if dfs(full, k):
            return k
    return -1


def main():
    in_dir = os.environ.get('MAKEFUN_INPUT_DIR', '/input')
    out_dir = os.environ.get('MAKEFUN_OUTPUT_DIR', '/output')
    name = sorted(os.listdir(in_dir))[0]
    with open(os.path.join(in_dir, name), 'rb') as f:
        nums = list(map(int, f.read().split()))
    p = 0
    T = nums[p]
    p += 1
    ans = []
    solve = solve_instance
    for _ in range(T):
        U = nums[p]
        M = nums[p + 1]
        p += 2
        raw = []
        for _ in range(M):
            k = nums[p]
            p += 1
            m = 0
            for j in range(k):
                m |= 1 << nums[p + j]
            p += k
            raw.append(m)
        ans.append(str(solve(U, raw)))
    os.makedirs(out_dir, exist_ok=True)
    out_name = name[:-3] + '.out' if name.endswith('.in') else name + '.out'
    with open(os.path.join(out_dir, out_name), 'wb') as f:
        f.write(('\n'.join(ans) + '\n').encode())


if __name__ == '__main__':
    main()
