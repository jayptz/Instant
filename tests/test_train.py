from receipts.config import Config
from receipts.train import train_kwargs


def test_train_defaults_favor_small_objects_and_do_not_flip_the_court():
    kwargs = train_kwargs("data.yaml", Config())
    assert kwargs["imgsz"] == 1280
    assert kwargs["flipud"] == 0.0
    assert kwargs["fliplr"] == 0.0
    assert kwargs["degrees"] <= 5.0
    assert kwargs["shear"] == 0.0
    assert kwargs["perspective"] == 0.0
    assert kwargs["project"] == "models"
    assert kwargs["data"] == "data.yaml"


def test_epochs_and_batch_can_be_overridden_without_leaving_the_preset():
    kwargs = train_kwargs("data.yaml", Config(), epochs=3, batch=2)
    assert kwargs["epochs"] == 3
    assert kwargs["batch"] == 2
    assert kwargs["imgsz"] == 1280
    assert kwargs["flipud"] == 0.0
