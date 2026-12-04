from datasets import Dataset
from datasets import Image as DatasetImage
from PIL import Image

from lmms_eval.tasks.screenspot_v2.utils import screenspot_v2_process_docs, screenspot_v2_process_results


def test_pixel_predictions_use_dimensions_without_image_in_scoring_doc(tmp_path):
    paths = []
    for width, height in [(100, 200), (200, 100)]:
        path = tmp_path / f"{width}x{height}.png"
        Image.new("RGB", (width, height)).save(path)
        paths.append(str(path))
    dataset = Dataset.from_dict(
        {
            "image": paths,
            "bbox": [[0.4, 0.4, 0.6, 0.6], [0.4, 0.4, 0.6, 0.6]],
        }
    ).cast_column("image", DatasetImage())

    docs = screenspot_v2_process_docs(dataset).remove_columns("image")
    for doc, prediction in zip(docs, ["[50, 100]", "[100, 50]"]):
        metric = "screenspot_v2_action_acc"
        assert screenspot_v2_process_results(doc, [prediction])[metric]["correct"]
        assert screenspot_v2_process_results(doc, ["[0.5, 0.5]"])[metric]["correct"]
        assert not screenspot_v2_process_results(doc, ["[0.1, 0.1]"])[metric]["correct"]
