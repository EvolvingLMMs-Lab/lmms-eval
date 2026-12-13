import io

import datasets
from PIL import Image

from lmms_eval.tasks.mtvqa import utils


def _png(color):
    buffer = io.BytesIO()
    Image.new("RGB", (4, 4), color).save(buffer, format="PNG")
    return buffer.getvalue()


def _dataset():
    features = datasets.Features({"id": datasets.Value("string"), "lang": datasets.Value("string"), "qa_pairs": datasets.Value("string"), "image": datasets.Image()})
    return datasets.Dataset.from_dict(
        {
            "id": ["kr_1", "", "th_1"],
            "lang": ["KR", "JA", "TH"],
            "qa_pairs": [
                "[{'question': '가게 이름은?', 'answer': '서울식당'}, {'question': '전화번호는?', 'answer': '02-123-4567'}]",
                "[{'question': '駅の名前は?', 'answer': '東京'}]",
                "",
            ],
            "image": [{"bytes": _png("red"), "path": None}, {"bytes": _png("blue"), "path": None}, {"bytes": _png("green"), "path": None}],
        },
        features=features,
    )


def test_one_doc_per_qa_pair_with_its_image():
    docs = utils.mtvqa_process_docs(_dataset())
    assert docs["question_id"] == ["kr_1_0", "kr_1_1", "mtvqa_1_0"]
    assert docs["category"] == ["KR", "KR", "JA"]
    assert docs["answer"] == ["서울식당", "02-123-4567", "東京"]
    colors = [utils.mtvqa_doc_to_visual(doc)[0].getpixel((0, 0)) for doc in docs]
    assert colors == [(255, 0, 0), (255, 0, 0), (0, 0, 255)]


def test_images_keep_their_stored_bytes():
    docs = utils.mtvqa_process_docs(_dataset())
    assert docs[0]["image"]["bytes"] == _png("red")


def test_no_qa_pairs_gives_an_empty_dataset():
    empty = _dataset().select([2])
    assert len(utils.mtvqa_process_docs(empty)) == 0


def test_rows_in_later_map_batches_keep_their_ids_and_images():
    # 130 rows span three map batches of 64. Row 100 has no id, so its id is built from the row
    # number in the whole dataset, not from its place in the batch.
    count = 130
    features = datasets.Features({"id": datasets.Value("string"), "lang": datasets.Value("string"), "qa_pairs": datasets.Value("string"), "image": datasets.Image()})
    data = {
        "id": ["" if i == 100 else f"r{i}" for i in range(count)],
        "lang": ["KR"] * count,
        "qa_pairs": [f"[{{'question': 'q{i}', 'answer': 'a{i}'}}]" for i in range(count)],
        "image": [{"bytes": _png((i, 0, 0)), "path": None} for i in range(count)],
    }
    docs = utils.mtvqa_process_docs(datasets.Dataset.from_dict(data, features=features))
    assert len(docs) == count
    assert docs[100]["question_id"] == "mtvqa_100_0"
    assert docs[129]["question_id"] == "r129_0"
    assert [utils.mtvqa_doc_to_visual(docs[i])[0].getpixel((0, 0))[0] for i in (0, 64, 100, 129)] == [0, 64, 100, 129]
