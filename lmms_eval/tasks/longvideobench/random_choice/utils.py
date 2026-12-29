# LongVideoBench Random Choice Setting Utils
import random
import zlib

import datasets

from lmms_eval.tasks.longvideobench.utils import (  # noqa: F401
    longvideobench_aggregate_results,
    longvideobench_doc_to_text,
    longvideobench_doc_to_visual_v,
    longvideobench_process_results,
)


def longvideobench_process_docs_random_choice(dataset: datasets.Dataset) -> datasets.Dataset:
    """Shuffle options and update answer accordingly."""

    def shuffle_options(example):
        # A row has 3 to 5 options in option0 to option4; the unused columns at the end hold "N/A".
        options = [example[f"option{i}"] for i in range(5) if example[f"option{i}"] != "N/A"]

        # crc32 because the hash() of a str changes in every process
        order = list(range(len(options)))
        random.Random(zlib.crc32(example["id"].encode("utf-8"))).shuffle(order)

        shuffled = {f"option{new}": options[old] for new, old in enumerate(order)}
        return {**shuffled, "correct_choice": order.index(example["correct_choice"])}

    # map() keeps the columns that a row does not return, so the "N/A" options stay.
    return dataset.map(shuffle_options)
