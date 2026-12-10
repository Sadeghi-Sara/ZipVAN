"""Compares paragraph models on the same test set, from the lines_<set>_<epoch>.json files written by
main_pg_va.py --save_lines.

For each file it prints the CER and WER, computed as in the paragraph metrics of the code (lines joined
with a space, repeated spaces merged, punctuation counted as words for the WER), so they can be checked
against the predict_*.txt files. With --examples N, it also shows line by line, for every file after the
first one (the reference), the N paragraphs where it gains most over the reference and its N worst
paragraphs.

    python3 compare_systems.py VAN_lines.json ZipVAN_lines.json [more files] [--examples 3]

Uses editdistance when it is installed, otherwise a slower edit distance in Python.
"""
import json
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


def joined(lines):
    return re.sub("( )+", " ", " ".join(lines).strip(" "))


def wer_words(text):
    # the same pattern as format_string_for_wer in basic/utils.py
    text = re.sub('([\\[\\]{}/\\()"\'&+*=<>?.;:,!\\-—_€#%°])', r" \1 ", text)
    return re.sub("([ \n])+", " ", text).strip().split(" ")


def load(path):
    with open(path, encoding="utf8") as f:
        paragraphs = json.load(f)
    out = {}
    for p in paragraphs:
        gt, pred = joined(p["gt"]), joined(p["pred"])
        out[p["name"]] = {
            "chars": len(gt), "char_edits": edit(gt, pred),
            "words": len(wer_words(gt)), "word_edits": edit(wer_words(gt), wer_words(pred)),
            "gt": p["gt"], "pred": p["pred"],
        }
    return out


def show(name, ref, model, title):
    print("    {}: {} ({} ground-truth lines, reference {} lines, model {} lines)".format(
        title, name, len(model["gt"]), len(ref["pred"]), len(model["pred"])))
    for k in range(max(len(model["gt"]), len(ref["pred"]), len(model["pred"]))):
        g = model["gt"][k] if k < len(model["gt"]) else ""
        r = ref["pred"][k] if k < len(ref["pred"]) else ""
        m = model["pred"][k] if k < len(model["pred"]) else ""
        if g.strip() != r.strip() or g.strip() != m.strip():
            print("      line {}\n        truth:     {}\n        reference: {}\n        model:     {}".format(k + 1, g, r, m))


def main(paths, nb_examples):
    systems = [(p, load(p)) for p in paths]
    ref_name, ref = systems[0]
    names = sorted(ref)
    for path, data in systems[1:]:
        if sorted(data) != names:
            sys.exit("{} does not hold the same paragraphs as {}".format(path, ref_name))
    chars = sum(ref[n]["chars"] for n in names)
    words = sum(ref[n]["words"] for n in names)
    print("{} paragraphs, {} characters, {} words\n".format(len(names), chars, words))
    for path, data in systems:
        print("{}\n  CER {:.2f}%  WER {:.2f}%".format(
            path, 100 * sum(data[n]["char_edits"] for n in names) / chars,
            100 * sum(data[n]["word_edits"] for n in names) / words))
    if nb_examples:
        for path, data in systems[1:]:
            print("\nExamples for {} (reference {}):".format(path, ref_name))
            gain = sorted(names, key=lambda n: data[n]["char_edits"] - ref[n]["char_edits"])
            for n in gain[:nb_examples]:
                show(n, ref[n], data[n], "gain of {} edits".format(ref[n]["char_edits"] - data[n]["char_edits"]))
            worst = sorted(names, key=lambda n: data[n]["char_edits"], reverse=True)
            for n in worst[:nb_examples]:
                show(n, ref[n], data[n], "worst, {} edits (reference {})".format(data[n]["char_edits"], ref[n]["char_edits"]))


if __name__ == "__main__":
    args = sys.argv[1:]
    examples = 0
    if "--examples" in args:
        k = args.index("--examples")
        examples = int(args[k + 1])
        del args[k:k + 2]
    if len(args) < 2:
        sys.exit(__doc__)
    main(args, examples)
