#left and rigth teeth can look alike so we use where the box is to number them
#left side of the x-ray is the patient's right
QUADRANT = {("upper", "left"): 1, ("upper", "right"): 2,
            ("lower", "right"): 3, ("lower", "left"): 4}
GAP_FACTOR = 1.55


#uses the middle of the box as the tooth's position
def _centre(box):
    return (box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0


def flat_line_helper(pts):
    #a flat line at the average height
    heights = []
    for _, point_y in pts:
        heights.append(point_y)
    return (0.0, 0.0, sum(heights) / len(pts))


def power_sums_helper(pts):
    #add up the powers of x that the curve fit needs
    sum_x_pow = [0.0] * 5
    sum_y_xpow = [0.0] * 3
    for point_x, point_y in pts:
        for power in range(5):
            sum_x_pow[power] += point_x ** power
        for power in range(3):
            sum_y_xpow[power] += point_y * point_x ** power
    return sum_x_pow, sum_y_xpow


def eliminate_helper(matrix, rhs):
    #returns False if the equations cant be solved
    for i in range(3):
        #use the row with the biggest number in this column
        pivot = i
        pivot_val = abs(matrix[i][i])
        for row in range(i + 1, 3):
            if abs(matrix[row][i]) > pivot_val:
                pivot = row
                pivot_val = abs(matrix[row][i])
        if abs(matrix[pivot][i]) < 1e-12:
            return False
        matrix[i], matrix[pivot] = matrix[pivot], matrix[i]
        rhs[i], rhs[pivot] = rhs[pivot], rhs[i]

        #clear this column in the rows below
        for row in range(i + 1, 3):
            factor = matrix[row][i] / matrix[i][i]
            for col in range(i, 3):
                matrix[row][col] -= factor * matrix[i][col]
            rhs[row] -= factor * rhs[i]
    return True


def back_substitute_helper(matrix, rhs):
    #solve the last equation first and work back up
    coeffs = [0.0] * 3
    for i in (2, 1, 0):
        terms = []
        for col in range(i + 1, 3):
            terms.append(matrix[i][col] * coeffs[col])
        remaining = rhs[i] - sum(terms)
        coeffs[i] = remaining / matrix[i][i]
    return coeffs


#fits y = ax² + bx + c thruogh the centers since the teeth curve around
def _fit_quadratic(pts):
    n_points = len(pts)
    if n_points == 0:
        return None
    if n_points < 3:
        return flat_line_helper(pts)

    sum_x_pow, sum_y_xpow = power_sums_helper(pts)
    matrix = [[sum_x_pow[2], sum_x_pow[1], sum_x_pow[0]],
              [sum_x_pow[3], sum_x_pow[2], sum_x_pow[1]],
              [sum_x_pow[4], sum_x_pow[3], sum_x_pow[2]]]
    rhs = [sum_y_xpow[0], sum_y_xpow[1], sum_y_xpow[2]]

    #solves for a, b and c. uses a flat line if it cant solve them
    solved = eliminate_helper(matrix, rhs)
    if not solved:
        return flat_line_helper(pts)

    coeffs = back_substitute_helper(matrix, rhs)
    return (coeffs[0], coeffs[1], coeffs[2])


#gets the y value on the curve for this x
def _eval(quad, x):
    coef_a, coef_b, coef_c = quad
    return coef_a * x * x + coef_b * x + coef_c


#fits the top and bottom curves again until the teeth stop switching rows
def split_arches(centres, iters=8):
    if len(centres) < 2:
        return ["upper"] * len(centres)
    y_values = sorted(point_y for _, point_y in centres)
    cut = y_values[len(y_values) // 2]
    side = ["upper" if point_y < cut else "lower" for _, point_y in centres]
    for _ in range(iters):
        upper_pts = []
        lower_pts = []
        for point, arch in zip(centres, side):
            if arch == "upper":
                upper_pts.append(point)
            elif arch == "lower":
                lower_pts.append(point)
        if not upper_pts or not lower_pts:
            break
        upper_fit, lower_fit = _fit_quadratic(upper_pts), _fit_quadratic(lower_pts)
        #choose the closer curve for each tooth
        new = []
        for x, y in centres:
            upper_gap = abs(y - _eval(upper_fit, x))
            lower_gap = abs(y - _eval(lower_fit, x))
            if upper_gap <= lower_gap:
                new.append("upper")
            else:
                new.append("lower")
        if new == side:
            break
        side = new
    return side


#uses where the curve turns to estimate the middle of the mouth
def find_midline(centres, side):
    x_values = sorted(point_x for point_x, _ in centres)
    if not x_values:
        return 0.0
    med = x_values[len(x_values) // 2]
    lo_x, hi_x = x_values[0], x_values[-1]
    span = hi_x - lo_x
    votes = []
    for arch in ("upper", "lower"):
        pts = [point for point, arch_label in zip(centres, side) if arch_label == arch]
        if len(pts) < 5:
            continue
        coef_a, coef_b, _ = _fit_quadratic(pts)
        if abs(coef_a) < 1e-9:
            continue
        vertex = -coef_b / (2 * coef_a)
        if lo_x + 0.25 * span < vertex < hi_x - 0.25 * span:
            votes.append(vertex)
    return sum(votes) / len(votes) if votes else med


def quadrant_members_helper(side, centres, mid, arch, hand):
    #the boxes in this arch on this side of the middle
    pairs = []
    for i, arch_label in enumerate(side):
        on_left = centres[i][0] < mid
        if arch_label == arch and (on_left == (hand == "left")):
            distance = abs(centres[i][0] - mid)
            pairs.append((distance, i))

    #closest to the middle first
    pairs.sort()
    members = []
    for distance, i in pairs:
        members.append(i)
    return members


def typical_gap_helper(members, centres):
    #the middle sized gap between neighbouring teeth
    steps = []
    for pos in range(1, len(members)):
        current = members[pos]
        previous = members[pos - 1]
        gap = abs(centres[current][0] - centres[previous][0])
        steps.append(gap)
    base = 0.0
    if steps:
        middle = len(steps) // 2
        base = sorted(steps)[middle]
    return base


def number_quadrant_helper(out, members, centres, base, quadrant_num):
    idx = 1
    for pos, box_index in enumerate(members):
        #a big gap means one or more teeth are missing
        if pos and base > 0:
            step = abs(centres[box_index][0] - centres[members[pos - 1]][0])
            if step > GAP_FACTOR * base:
                idx += max(1, int(round(step / base)) - 1)
        if idx > 8:
            break
        out[box_index] = f"{quadrant_num}{idx}"
        idx += 1


#numbers outward from 1 and skips a nubmer if there's a big enough gap
def assign_fdi(boxes):
    if not boxes:
        return []
    centres = []
    for box in boxes:
        centres.append(_centre(box))
    side = split_arches(centres)
    mid = find_midline(centres, side)

    out = [None] * len(boxes)
    for arch in ("upper", "lower"):
        for hand in ("left", "right"):
            members = quadrant_members_helper(side, centres, mid, arch, hand)
            if not members:
                continue
            quadrant_num = QUADRANT[(arch, hand)]
            base = typical_gap_helper(members, centres)
            number_quadrant_helper(out, members, centres, base, quadrant_num)
    return out


#just the codes ending in 8 from counting outward
def wisdom_teeth(boxes):
    codes = assign_fdi(boxes)
    return wisdom_codes_helper(codes)


def wisdom_codes_helper(codes):
    #a wisdom tooth has 8 as its last digit
    wisdom = []
    for code in codes:
        if code and code.endswith("8"):
            wisdom.append(code)
    return sorted(wisdom)


#a missing tooth should leave a gap without changing the numbers behind it
#adds up 24 short lines to estimate the distance around the curve
def _arc_len(quad, x0, x1, steps=24):
    coef_a, coef_b, _ = quad
    lo_x, hi_x = (x0, x1) if x1 >= x0 else (x1, x0)
    step_size = (hi_x - lo_x) / steps
    total = 0.0
    for i in range(steps):
        mid_x = lo_x + step_size * (i + 0.5)
        slope = 2 * coef_a * mid_x + coef_b
        total += step_size * (1.0 + slope * slope) ** 0.5
    return total if x1 >= x0 else -total


#divide by tooth width so a bigger image doesnt throw off the distance
def tooth_positions(boxes):
    if not boxes:
        return []
    centres = [_centre(box) for box in boxes]
    side = split_arches(centres)
    mid = find_midline(centres, side)
    widths = sorted(abs(box[2] - box[0]) for box in boxes)
    unit = widths[len(widths) // 2] or 1.0

    fits = {}
    for arch in ("upper", "lower"):
        pts = [point for point, arch_label in zip(centres, side) if arch_label == arch]
        fits[arch] = _fit_quadratic(pts) if len(pts) >= 3 else (0.0, 0.0, 0.0)

    out = []
    for (center_x, _), arch_label in zip(centres, side):
        hand = "left" if center_x < mid else "right"
        dist = abs(_arc_len(fits[arch_label], mid, center_x)) / unit
        out.append((QUADRANT[(arch_label, hand)], dist))
    return out


def quadrant_teeth_helper(pos, quadrant_num):
    #the teeth in this quadrant, closest to the middle first
    pairs = []
    for i, (tooth_q, distance) in enumerate(pos):
        if tooth_q == quadrant_num:
            pairs.append((distance, i))
    pairs.sort()

    members = []
    dists = []
    for distance, i in pairs:
        members.append(i)
        dists.append(distance)
    return members, dists


def match_slots_helper(dists, expected):
    n_teeth, n_slots = len(dists), 8
    INF = float("inf")

    #best[i][slot] is the lowest cost of fitting the first i teeth into the first slots
    best = []
    back = []
    for _ in range(n_teeth + 1):
        best.append([INF] * (n_slots + 1))
        back.append([None] * (n_slots + 1))
    for slot in range(n_slots + 1):
        best[0][slot] = 0.0

    for i in range(1, n_teeth + 1):
        for slot in range(1, n_slots + 1):
            skip = best[i][slot - 1]
            take = best[i - 1][slot - 1] + abs(dists[i - 1] - expected[slot - 1])
            if take <= skip:
                best[i][slot], back[i][slot] = take, "take"
            else:
                best[i][slot], back[i][slot] = skip, "skip"
    return back


#try this number or skip it for a missng tooth. keep whichever costs less
def assign_fdi_positional(boxes, prior):
    pos = tooth_positions(boxes)
    expected = []
    for slot in range(1, 9):
        expected.append(prior[str(slot)])

    out = [None] * len(boxes)
    for quadrant_num in (1, 2, 3, 4):
        members, dists = quadrant_teeth_helper(pos, quadrant_num)
        if not members:
            continue
        back = match_slots_helper(dists, expected)

        #works backward from position 8 to see which numbers we actually used
        i, slot = len(dists), 8
        while i > 0 and slot > 0:
            if back[i][slot] == "take":
                out[members[i - 1]] = f"{quadrant_num}{slot}"
                i -= 1
            slot -= 1
    return out


#keeps only the wisdom teeth after numbering by position
def wisdom_teeth_positional(boxes, prior):
    codes = assign_fdi_positional(boxes, prior)
    return wisdom_codes_helper(codes)
