from surge3d.smoke import check_surge_gradients


def test_surge_loss_is_finite_positive_and_differentiable():
    assert check_surge_gradients() > 0
