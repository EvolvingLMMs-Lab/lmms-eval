# LVBench Random Choice Setting Utils
import random
import re
import zlib

import datasets

from lmms_eval.tasks.lvbench.utils import lvbench_doc_to_text, lvbench_doc_to_visual, lvbench_process_results  # noqa: F401

# LVBench has no `options` column: the options are inline in `question`, one per line, as "(A) ...".
_OPTION_SPLIT = re.compile(r"\n\(([A-Z])\) ")


def lvbench_process_docs_random_choice(dataset: datasets.Dataset) -> datasets.Dataset:
    """Shuffle the inline options of `question` and update `answer` accordingly."""

    def shuffle_options(example):
        # "stem\n(A) a\n(B) b" -> [stem, "A", a, "B", b]
        parts = _OPTION_SPLIT.split(example["question"])
        stem, letters, contents = parts[0], parts[1::2], parts[2::2]
        answer = example["answer"].strip().upper()
        if len(contents) < 2 or letters != [chr(ord("A") + i) for i in range(len(contents))] or answer not in letters:
            return example

        answer_content = contents[letters.index(answer)]

        # Fixed seed (crc32, not hash(): str hash changes per process) so the shuffle is reproducible
        rng = random.Random(zlib.crc32(f"{example.get('uid', '')}|{example['question']}".encode("utf-8")))
        indices = list(range(len(contents)))
        rng.shuffle(indices)
        new_contents = [contents[i] for i in indices]

        new_question = stem + "".join(f"\n({letters[i]}) {c}" for i, c in enumerate(new_contents))
        new_answer = letters[new_contents.index(answer_content)]
        return {"question": new_question, "answer": new_answer}

    return dataset.map(shuffle_options)
