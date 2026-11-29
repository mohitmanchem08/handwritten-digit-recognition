import numpy as np
import torch

from digit_recognition.data import as_numpy_batch


def test_numpy_batch_flattens_images_and_preserves_labels():
    images = torch.zeros((2, 1, 28, 28))
    labels = torch.tensor([2, 9])
    x, y = as_numpy_batch(images, labels)
    assert x.shape == (2, 784)
    assert x.dtype == np.float32
    np.testing.assert_array_equal(y, [2, 9])
