"""Select homonymous nouns from the shared vocabulary using WordNet.

Homonyms are words with 2+ noun synsets that have LOW Wu-Palmer similarity
(< max_sim threshold), indicating semantically unrelated senses.
"""

import argparse
import pickle
from typing import Dict, List, Optional, Tuple

import nltk
nltk.download("wordnet", quiet=True)
nltk.download("omw-1.4", quiet=True)
from nltk.corpus import wordnet as wn


def is_homonym(
    word: str, max_sim: float = 0.3, min_synsets: int = 2
) -> Tuple[bool, List, Optional[Tuple]]:
    """Check whether a word is a homonym based on WordNet noun synsets.

    A word qualifies if it has at least `min_synsets` noun synsets and
    at least one pair has Wu-Palmer similarity <= `max_sim`.

    Returns (is_homonym, all_synsets, best_pair_with_lowest_similarity).
    """
    synsets = wn.synsets(word, pos=wn.NOUN)
    if len(synsets) < min_synsets:
        return False, [], None

    min_pair_sim = 1.0
    best_pair = None
    for i, s1 in enumerate(synsets):
        for s2 in synsets[i + 1 :]:
            sim = s1.wup_similarity(s2)
            if sim is not None and sim < min_pair_sim:
                min_pair_sim = sim
                best_pair = (s1, s2)

    if min_pair_sim <= max_sim and best_pair:
        return True, synsets, best_pair
    return False, [], None


def find_homonyms(
    vocabulary: List[str], max_sim: float = 0.3
) -> Dict[str, Tuple]:
    """Scan vocabulary for homonymous nouns.

    Returns dict mapping word -> (min_sim, best_pair, all_noun_synsets).
    """
    homonyms = {}
    for word in vocabulary:
        found, synsets, best_pair = is_homonym(word, max_sim=max_sim)
        if found:
            sim = best_pair[0].wup_similarity(best_pair[1])
            homonyms[word] = (sim, best_pair, synsets)
    return homonyms


def print_candidates(homonyms: Dict[str, Tuple], top_n: int = 30) -> str:
    """Print ranked candidates and return formatted output string."""
    ranked = sorted(homonyms.items(), key=lambda x: x[1][0])

    lines = []
    header = "{:<20s} {:<8s} {:<40s} {:<40s}".format(
        "WORD", "SIM", "SENSE 1", "SENSE 2"
    )
    lines.append(header)
    lines.append("-" * len(header))

    for word, (sim, (s1, s2), _synsets) in ranked[:top_n]:
        lines.append(
            "{:<20s} {:<8.3f} {:<40s} {:<40s}".format(
                word, sim, s1.definition()[:40], s2.definition()[:40]
            )
        )

    output = "\n".join(lines)
    print(output)
    return output


def write_targets(homonyms: Dict[str, Tuple], output_path: str, top_n: int = 30):
    """Write target word file (one word per line) and a detailed TSV companion."""
    ranked = sorted(homonyms.items(), key=lambda x: x[1][0])[:top_n]

    with open(output_path, "w") as fp:
        for word, _ in ranked:
            fp.write(word + "\n")

    tsv_path = output_path.replace(".txt", "_details.tsv")
    with open(tsv_path, "w") as fp:
        fp.write("word\tmin_sim\tsynset1\tdefinition1\tsynset2\tdefinition2\n")
        for word, (sim, (s1, s2), _synsets) in ranked:
            fp.write(
                "{}\t{:.4f}\t{}\t{}\t{}\t{}\n".format(
                    word, sim, s1.name(), s1.definition(), s2.name(), s2.definition()
                )
            )

    print("Wrote {} target words to {}".format(len(ranked), output_path))
    print("Wrote details to {}".format(tsv_path))


def cli_main():
    parser = argparse.ArgumentParser(
        description="Select homonymous nouns from a shared vocabulary via WordNet."
    )
    parser.add_argument(
        "--word2id_path", required=True, help="Path to word2id.pkl from the pipeline"
    )
    parser.add_argument(
        "--output",
        default="homonymous_targets.txt",
        help="Output path for target word list",
    )
    parser.add_argument(
        "--max_sim",
        type=float,
        default=0.3,
        help="Maximum Wu-Palmer similarity to qualify as homonym (default 0.3)",
    )
    parser.add_argument(
        "--top_n",
        type=int,
        default=30,
        help="Number of top candidates to output (default 30)",
    )
    args = parser.parse_args()

    word2id = pickle.load(open(args.word2id_path, "rb"))
    vocabulary = list(word2id.keys())
    print("Vocabulary size: {}".format(len(vocabulary)))

    homonyms = find_homonyms(vocabulary, max_sim=args.max_sim)
    print("Found {} homonymous nouns\n".format(len(homonyms)))

    print_candidates(homonyms, top_n=args.top_n)
    print()
    write_targets(homonyms, args.output, top_n=args.top_n)


if __name__ == "__main__":
    cli_main()
