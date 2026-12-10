"""Where the character errors of a paragraph model come from: the lines the attention finds, or the
reading of each line.

Input: the lines_<set>_<epoch>.json files written by main_pg_va.py --save_lines. In each paragraph,
the predicted lines are aligned with the ground-truth lines by dynamic programming, with five
operations and their cost in character edits:

    match    a predicted line for a ground-truth line: edit distance between the two
    missed   a ground-truth line without a predicted line: its number of characters
    extra    a predicted line without a ground-truth line (a line read twice, a blank region): its length
    merged   one predicted line for two ground-truth lines: edit distance with the two joined
    split    two predicted lines for one ground-truth line: edit distance with the two joined

A matched line with a CER above 50% counts as misread: the attention most likely read other rows
or a mix of two lines. Missed, extra, merged, split and misread lines are line-level errors; the
other matched lines hold the within-line errors. Each line is compared after the space handling
of the paragraph CER (repeated spaces merged, spaces at both ends removed), so a space that the
model puts at the start or the end of a line costs nothing, as in the paragraph CER. The total of
the alignment is then close to the character errors of the paragraph CER, which is printed next
to it; the two can still differ by a few edits where characters move across a line boundary.

    python3 line_errors.py outputs/P_L6_1000_seed1111/results/lines_IAM-test_790.json

Several files can be given (for example two runs, or valid and test). Uses editdistance when it is
installed, otherwise a slower edit distance in Python.
"""
import json
import os
import re
import sys

try:
    from editdistance import eval as edit
except ImportError:
    def edit(a, b):
        prev = list(range(len(b) + 1))
        for i, ca in enumerate(a, 1):
            cur = [i]
            for j, cb in enumerate(b, 1):
                cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
            prev = cur
        return prev[-1]

MISREAD = 0.5


def align(gt, pred):
    """Cheapest alignment of the ground-truth lines gt with the predicted lines pred: [(op, gt lines, pred lines, cost)]."""
    n, m = len(gt), len(pred)
    inf = float("inf")
    cost = [[inf] * (m + 1) for _ in range(n + 1)]
    back = [[None] * (m + 1) for _ in range(n + 1)]
    cost[0][0] = 0
    for i in range(n + 1):
        for j in range(m + 1):
            if i == 0 and j == 0:
                continue
            options = []
            if i > 0 and j > 0:
                options.append((cost[i - 1][j - 1] + edit(gt[i - 1], pred[j - 1]), "match", 1, 1))
            if i > 0:
                options.append((cost[i - 1][j] + len(gt[i - 1]), "missed", 1, 0))
            if j > 0:
                options.append((cost[i][j - 1] + len(pred[j - 1]), "extra", 0, 1))
            if i > 1 and j > 0:
                options.append((cost[i - 2][j - 1] + edit(gt[i - 2] + " " + gt[i - 1], pred[j - 1]), "merged", 2, 1))
            if i > 0 and j > 1:
                options.append((cost[i - 1][j - 2] + edit(gt[i - 1], pred[j - 2] + " " + pred[j - 1]), "split", 1, 2))
            best = min(options, key=lambda o: o[0])
            cost[i][j] = best[0]
            back[i][j] = best[1:]
    ops = []
    i, j = n, m
    while i > 0 or j > 0:
        op, di, dj = back[i][j]
        ops.append((op, gt[i - di:i], pred[j - dj:j], cost[i][j] - cost[i - di][j - dj]))
        i, j = i - di, j - dj
    return ops[::-1]


def joined(lines):
    return re.sub("( )+", " ", " ".join(lines).strip(" "))


def analyse(path):
    with open(path, encoding="utf8") as f:
        paragraphs = json.load(f)
    kinds = ["within", "misread", "missed", "extra", "merged", "split"]
    lines = {k: 0 for k in kinds}
    errors = {k: 0 for k in kinds}
    matched_chars = 0
    nb_gt = nb_pred = wrong_count = 0
    paragraph_edits = paragraph_chars = 0
    worst = []
    for p in paragraphs:
        gt, pred = [joined([l]) for l in p["gt"]], [joined([l]) for l in p["pred"]]
        nb_gt += len(gt)
        nb_pred += len(pred)
        wrong_count += len(gt) != len(pred)
        gt_text = joined(gt).replace("  ", " ")
        paragraph_edits += edit(gt_text, joined(pred))
        paragraph_chars += len(gt_text)
        line_level = 0
        for op, g, q, c in align(gt, pred):
            if op == "match":
                misread = c > MISREAD * max(1, len(g[0]))
                kind = "misread" if misread else "within"
                if not misread:
                    matched_chars += len(g[0])
            else:
                kind = op
            lines[kind] += 1
            errors[kind] += c
            if kind != "within":
                line_level += c
        worst.append((line_level, p["name"], len(gt), len(pred)))
    total = sum(errors.values())
    print(os.path.basename(path))
    print("  {} paragraphs, {} ground-truth lines, {} predicted lines, {} paragraphs with a wrong number of lines".format(
        len(paragraphs), nb_gt, nb_pred, wrong_count))
    print("  paragraph CER {:.2f}% ({} edits); line alignment {} edits".format(
        100 * paragraph_edits / max(1, paragraph_chars), paragraph_edits, total))
    print("  {:<9} {:>6} {:>7} {:>9}".format("", "lines", "edits", "of edits"))
    for k in kinds:
        print("  {:<9} {:>6} {:>7} {:>8.1f}%".format(k, lines[k], errors[k], 100 * errors[k] / max(1, total)))
    line_level = total - errors["within"]
    print("  line-level errors: {:.1f}% of the edits, {:.2f} CER points".format(
        100 * line_level / max(1, total), 100 * line_level / max(1, paragraph_chars)))
    print("  CER of the lines read without a line-level error: {:.2f}%".format(100 * errors["within"] / max(1, matched_chars)))
    worst = sorted(worst, reverse=True)[:10]
    if worst and worst[0][0] > 0:
        print("  most line-level edits (edits, paragraph, ground-truth lines, predicted lines):")
        for c, name, n, m in worst:
            if c > 0:
                print("    {:>4}  {}  {} {}".format(c, name, n, m))
    print()


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    for path in sys.argv[1:]:
        analyse(path)
