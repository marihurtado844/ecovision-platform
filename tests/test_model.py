import torch

from app.model import MODEL_ARCH, Classifier, build_resnet18


def test_predict_returns_top_k_sorted(fake_classifier, sample_image):
    predictions = fake_classifier.predict(sample_image, top_k=2)

    assert [p.label for p in predictions] == ["glass", "metal"]
    assert predictions[0].confidence > predictions[1].confidence


def test_probabilities_sum_to_one(fake_classifier, sample_image):
    predictions = fake_classifier.predict(sample_image, top_k=10)

    assert len(predictions) == 3
    assert abs(sum(p.confidence for p in predictions) - 1.0) < 1e-5


def test_predict_accepts_grayscale_images(fake_classifier, sample_image):
    predictions = fake_classifier.predict(sample_image.convert("L"), top_k=1)

    assert predictions[0].label == "glass"


def test_checkpoint_round_trip(tmp_path, sample_image):
    classes = ["paper", "plastic"]
    model = build_resnet18(len(classes))
    path = tmp_path / "checkpoint.pt"
    torch.save({"arch": MODEL_ARCH, "classes": classes, "model_state": model.state_dict()}, path)

    classifier = Classifier.from_checkpoint(path, device=torch.device("cpu"))
    predictions = classifier.predict(sample_image, top_k=5)

    assert classifier.classes == classes
    assert {p.label for p in predictions} == set(classes)
