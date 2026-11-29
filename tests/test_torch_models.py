from digit_recognition.models.torch_models import CNN
from digit_recognition.tune_cnn import choose_smallest_near_best


def parameter_count(model):
    return sum(parameter.numel() for parameter in model.parameters())


def test_narrower_cnn_uses_fewer_parameters():
    assert parameter_count(CNN(width=4)) < parameter_count(CNN(width=8))


def test_selection_prefers_smallest_model_close_to_best_score():
    trials = [
        {"width": 8, "parameters": 26000, "validation_accuracy": 0.9868},
        {"width": 16, "parameters": 105000, "validation_accuracy": 0.9888},
    ]
    assert choose_smallest_near_best(trials, 0.005)["width"] == 8
