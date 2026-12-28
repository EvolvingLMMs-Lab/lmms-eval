# VideoMMMU Random Choice Setting Utils
import random
import zlib

import datasets

from lmms_eval.tasks.videommmu.utils import (  # noqa: F401
    option_texts,
    videommmu_aggregate_results,
    videommmu_doc_to_answer,
    videommmu_doc_to_text_adaptation,
    videommmu_doc_to_text_perception_comprehension,
    videommmu_doc_to_visual,
    videommmu_process_results,
)


def videommmu_process_docs_random_choice(dataset: datasets.Dataset) -> datasets.Dataset:
    """Shuffle options and update answer accordingly for MCQ questions."""

    def shuffle_options(example):
        if example["question_type"] != "multiple-choice":
            return example

        options = option_texts(example["options"])
        answer_idx = ord(example["answer"]) - ord("A")

        # crc32 because the hash() of a str changes in every process
        order = list(range(len(options)))
        random.Random(zlib.crc32(example["id"].encode("utf-8"))).shuffle(order)

        return {"options": [options[i] for i in order], "answer": chr(ord("A") + order.index(answer_idx))}

    return dataset.map(shuffle_options)
