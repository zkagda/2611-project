"""Analyse top-2 activated axes for homonymous words in SCDTour dim-reduced embeddings.

For each target word, each time period, and each (lambda, merging_alpha, k) config,
find the two most activated axes in the dimension-reduced space, list their
representative words, and evaluate whether the two axes align to different
WordNet senses.
"""

import argparse
import os
import pickle
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.stats import skew

import nltk
nltk.download("wordnet", quiet=True)
nltk.download("omw-1.4", quiet=True)
from nltk.corpus import wordnet as wn


# ---------------------------------------------------------------------------
# Vector helpers (from SCDTour analyse_axes_sgns.py)
# ---------------------------------------------------------------------------

def obtain_axis2words(
    WV: np.ndarray, word2id: Dict[str, int], k: int = 5
) -> Dict[int, List[str]]:
    """For each axis, find the top-k words with the highest value."""
    axes = WV.T
    id2word = {wid: w for w, wid in word2id.items()}
    axis2words = {}
    for axis_id in range(len(axes)):
        topk_ids = np.argsort(-1 * axes[axis_id])[:k]
        axis2words[axis_id] = [id2word[i] for i in topk_ids]
    return axis2words


def preprocess(WV: np.ndarray) -> np.ndarray:
    """Skewness sign correction + L2 normalization (matches original pipeline)."""
    WV = WV * np.sign(skew(WV, axis=0))
    norms = np.linalg.norm(WV, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    WV = WV / norms
    return WV


# ---------------------------------------------------------------------------
# WordNet sense alignment
# ---------------------------------------------------------------------------

def get_homonym_pair(word: str) -> Optional[Tuple]:
    """Return the pair of noun synsets with lowest Wu-Palmer similarity."""
    synsets = wn.synsets(word, pos=wn.NOUN)
    if len(synsets) < 2:
        return None
    best_pair = None
    min_sim = 1.0
    for i, s1 in enumerate(synsets):
        for s2 in synsets[i + 1 :]:
            sim = s1.wup_similarity(s2)
            if sim is not None and sim < min_sim:
                min_sim = sim
                best_pair = (s1, s2)
    return best_pair


def align_axis_to_sense(
    axis_words: List[str], sense_pair: Tuple
) -> Tuple[int, List[float]]:
    """Determine which of two synsets an axis's representative words are closer to.

    Returns (sense_index, [score_for_sense0, score_for_sense1]).
    """
    scores = []
    for synset in sense_pair:
        score = 0.0
        for w in axis_words:
            w_syns = wn.synsets(w, pos=wn.NOUN)
            if w_syns:
                score += max((synset.wup_similarity(ws) or 0.0) for ws in w_syns)
        scores.append(score)
    return (0 if scores[0] >= scores[1] else 1), scores


# ---------------------------------------------------------------------------
# Core analysis
# ---------------------------------------------------------------------------

def analyse_top2(
    WV: np.ndarray,
    word2id: Dict[str, int],
    target_words: List[str],
    rep_k: int = 5,
) -> List[Dict]:
    """Analyse top-2 axes for each target word across both time periods.

    Parameters
    ----------
    WV : ndarray, shape [2*V, k]
        Dimension-reduced word vectors (t1 stacked on top of t2).
    word2id : dict
        Shared vocabulary mapping.
    target_words : list of str
    rep_k : int
        Number of representative words per axis.

    Returns list of result dicts.
    """
    V = len(word2id)
    WV = preprocess(WV)
    WV_t1, WV_t2 = WV[:V], WV[V:]

    results = []
    for time_id, WV_t in enumerate([WV_t1, WV_t2]):
        axis2words = obtain_axis2words(WV_t, word2id, rep_k)

        for word in target_words:
            if word not in word2id:
                continue
            vec = WV_t[word2id[word]]
            top2_ids = np.argsort(-1 * vec)[:2]

            sense_pair = get_homonym_pair(word)

            for rank, axis_id in enumerate(top2_ids):
                words = axis2words[int(axis_id)]
                aligned_sense = None
                sense_scores = None
                if sense_pair is not None:
                    aligned_sense, sense_scores = align_axis_to_sense(
                        words, sense_pair
                    )
                results.append({
                    "word": word,
                    "time": "t{}".format(time_id + 1),
                    "axis_rank": rank + 1,
                    "axis_id": int(axis_id),
                    "activation": float(vec[axis_id]),
                    "representative_words": words,
                    "aligned_sense": aligned_sense,
                    "sense_scores": sense_scores,
                    "sense_pair": sense_pair,
                })
    return results


# ---------------------------------------------------------------------------
# Output formatting
# ---------------------------------------------------------------------------

def write_tsv(
    all_results: List[Dict],
    output_path: str,
):
    """Write all results to a TSV file."""
    with open(output_path, "w") as fp:
        fp.write(
            "word\tsense1\tsense2\tlambda\tmerging_alpha\tk\t"
            "time\taxis_rank\taxis_id\tactivation\t"
            "representative_words\taligned_sense\tsense0_score\tsense1_score\n"
        )
        for r in all_results:
            sp = r["sense_pair"]
            s1_def = sp[0].definition() if sp else ""
            s2_def = sp[1].definition() if sp else ""
            words_str = ", ".join(r["representative_words"])
            scores = r["sense_scores"] or [0, 0]
            fp.write(
                "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{:.4f}\t{}\t{}\t{:.3f}\t{:.3f}\n".format(
                    r["word"], s1_def, s2_def,
                    r["lambda"], r["merging_alpha"], r["k"],
                    r["time"], r["axis_rank"], r["axis_id"],
                    r["activation"], words_str,
                    r["aligned_sense"], scores[0], scores[1],
                )
            )
    print("Wrote {} rows to {}".format(len(all_results), output_path))


def print_table(all_results: List[Dict]):
    """Print a Table 3-style qualitative display grouped by word."""
    current_config = None
    for r in all_results:
        config_key = (r["lambda"], r["merging_alpha"], r["k"])
        if config_key != current_config:
            current_config = config_key
            print("\n" + "=" * 100)
            print("lambda={}, merging_alpha={}, k={}".format(*config_key))
            print("=" * 100)
            print(
                "{:<15s} {:<5s} {:<6s} {:<6s} {:<8s} {:<50s} {:<8s}".format(
                    "WORD", "TIME", "RANK", "AXIS", "ACTIV.", "REPRESENTATIVE WORDS", "SENSE"
                )
            )
            print("-" * 100)

        sp = r["sense_pair"]
        sense_label = ""
        if r["aligned_sense"] is not None and sp is not None:
            sense_label = sp[r["aligned_sense"]].name().split(".")[0]

        print(
            "{:<15s} {:<5s} {:<6d} {:<6d} {:<8.4f} {:<50s} {:<8s}".format(
                r["word"],
                r["time"],
                r["axis_rank"],
                r["axis_id"],
                r["activation"],
                ", ".join(r["representative_words"]),
                sense_label,
            )
        )


def compute_separation_summary(all_results: List[Dict]):
    """For each (word, lambda, merging_alpha, k, time), check if the top-2
    axes align to different senses. Print a summary table."""
    from collections import defaultdict

    groups = defaultdict(list)
    for r in all_results:
        key = (r["word"], r["lambda"], r["merging_alpha"], r["k"], r["time"])
        groups[key].append(r)

    print("\n" + "=" * 100)
    print("SENSE SEPARATION SUMMARY")
    print("=" * 100)
    print(
        "{:<15s} {:<8s} {:<12s} {:<5s} {:<5s} {:<12s}".format(
            "WORD", "LAMBDA", "MERGE_ALPHA", "K", "TIME", "SEPARATED?"
        )
    )
    print("-" * 60)

    sep_counts = {}
    total_counts = {}

    for key, rows in sorted(groups.items()):
        word, lam, malpha, k, time = key
        if len(rows) < 2:
            continue
        s0 = rows[0]["aligned_sense"]
        s1 = rows[1]["aligned_sense"]
        separated = "YES" if (s0 is not None and s1 is not None and s0 != s1) else "NO"
        print(
            "{:<15s} {:<8s} {:<12s} {:<5d} {:<5s} {:<12s}".format(
                word, lam, malpha, k, time, separated
            )
        )

        config_key = (lam, malpha, k)
        sep_counts[config_key] = sep_counts.get(config_key, 0) + (1 if separated == "YES" else 0)
        total_counts[config_key] = total_counts.get(config_key, 0) + 1

    print("\n--- Separation rate by config ---")
    for ck in sorted(sep_counts.keys()):
        rate = sep_counts[ck] / total_counts[ck] if total_counts[ck] > 0 else 0
        print(
            "lambda={}, merge_alpha={}, k={}: {}/{} = {:.1%}".format(
                ck[0], ck[1], ck[2], sep_counts[ck], total_counts[ck], rate
            )
        )


# ---------------------------------------------------------------------------
# File discovery
# ---------------------------------------------------------------------------

def discover_configs(
    dimred_dir: str,
    lambdas: List[str],
    merging_alphas: List[str],
    ks: List[int],
) -> List[Tuple[str, str, str, int, str]]:
    """Find all existing (lambda, merging_alpha, k) npy files.

    Returns list of (lambda_str, merging_alpha, k, filepath).
    """
    configs = []
    for lam in lambdas:
        lam_dir = os.path.join(dimred_dir, "alpha{}".format(lam))
        if not os.path.isdir(lam_dir):
            print("WARNING: directory not found: {}".format(lam_dir))
            continue
        for ma in merging_alphas:
            for k in ks:
                pattern = "semeval_a{}_axistour_alpha-{}_d-{}.npy".format(lam, ma, k)
                path = os.path.join(lam_dir, pattern)
                if os.path.isfile(path):
                    configs.append((lam, ma, k, path))
                else:
                    print("WARNING: file not found: {}".format(path))
    return configs


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def cli_main():
    parser = argparse.ArgumentParser(
        description="Analyse top-2 axes for homonymous words in SCDTour dim-reduced embeddings."
    )
    parser.add_argument(
        "--word2id_path", required=True, help="Path to word2id.pkl"
    )
    parser.add_argument(
        "--dimred_dir", required=True,
        help="Path to results/axistours/ directory containing alpha* subdirs",
    )
    parser.add_argument(
        "--target_path", required=True, help="Path to homonymous_targets.txt"
    )
    parser.add_argument(
        "--lambdas", nargs="+", default=["0.00", "0.25", "0.5", "0.75", "1.00"],
        help="Lambda values (TSP weight) to analyse (default: all five)",
    )
    parser.add_argument(
        "--merging_alphas", nargs="+", default=["zero", "curt", "sqrt", "one"],
        help="Merging alpha names to analyse (default: all four)",
    )
    parser.add_argument(
        "--ks", nargs="+", type=int, default=[20, 50, 100],
        help="Reduced dimensions to analyse (default: 20 50 100)",
    )
    parser.add_argument(
        "--rep_k", type=int, default=5,
        help="Number of representative words per axis (default: 5)",
    )
    parser.add_argument(
        "--output", default="result_homonymy_analysis.tsv",
        help="Output TSV path",
    )
    args = parser.parse_args()

    word2id = pickle.load(open(args.word2id_path, "rb"))
    target_words = []
    with open(args.target_path) as fp:
        for line in fp:
            w = line.strip()
            if w:
                target_words.append(w)

    missing = [w for w in target_words if w not in word2id]
    if missing:
        print("WARNING: target words not in vocabulary: {}".format(missing))
    target_words = [w for w in target_words if w in word2id]
    print("Analysing {} target words: {}".format(len(target_words), target_words))

    configs = discover_configs(
        args.dimred_dir, args.lambdas, args.merging_alphas, args.ks
    )
    print("Found {} (lambda, merging_alpha, k) configurations\n".format(len(configs)))

    all_results = []
    for lam, ma, k, path in configs:
        print("Processing lambda={}, merge_alpha={}, k={} ...".format(lam, ma, k))
        WV = np.load(path)
        results = analyse_top2(WV, word2id, target_words, rep_k=args.rep_k)
        for r in results:
            r["lambda"] = lam
            r["merging_alpha"] = ma
            r["k"] = k
        all_results.extend(results)

    print_table(all_results)
    compute_separation_summary(all_results)
    write_tsv(all_results, args.output)


if __name__ == "__main__":
    cli_main()
