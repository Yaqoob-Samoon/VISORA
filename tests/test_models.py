import torch
import torch.nn.functional as F

from ml.training.models import (
    build_model,
    build_loss,
    build_optimizer,
    count_parameters,
    MulticlassHingeLoss
)

from ml.training.training_config import (
    DEVICE,
    MODEL_CONFIGS,
    INPUT_DIM,
    NUM_CLASSES,
    set_seed
)


def test_architectures():

    set_seed()

    print("=" * 60)
    print("VISORA - MODEL ARCHITECTURE TESTING")
    print("=" * 60)

    print("Device:", DEVICE)

    batch_size = 128

    inputs = torch.randn(
        batch_size,
        INPUT_DIM,
        device=DEVICE
    )

    inputs = F.normalize(inputs, dim=1)

    targets = torch.randint(
        low=0,
        high=NUM_CLASSES,
        size=(batch_size,),
        device=DEVICE
    )

    for model_name in MODEL_CONFIGS:

        print("\n" + "=" * 60)
        print("TESTING:", model_name.upper())
        print("=" * 60)

        model = build_model(model_name).to(DEVICE)

        criterion = build_loss(model_name)

        optimizer = build_optimizer(
            model,
            model_name
        )

        print("\nArchitecture:")
        print(model)

        print(
            "\nTrainable parameters:",
            f"{count_parameters(model):,}"
        )

        model.train()

        previous_weights = next(
            model.parameters()
        ).detach().clone()

        optimizer.zero_grad(set_to_none=True)

        outputs = model(inputs)

        assert outputs.shape == (
            batch_size,
            NUM_CLASSES
        )

        assert torch.isfinite(outputs).all().item()

        print("[PASS] Forward propagation")
        print("Output shape:", tuple(outputs.shape))

        loss = criterion(outputs, targets)

        assert torch.isfinite(loss).item()

        print("[PASS] Loss calculation")
        print("Synthetic loss:", round(loss.item(), 6))

        loss.backward()

        for parameter in model.parameters():

            if parameter.requires_grad:

                assert parameter.grad is not None

                assert torch.isfinite(
                    parameter.grad
                ).all().item()

        print("[PASS] Backpropagation")
        print("[PASS] Gradient verification")

        optimizer.step()

        updated_weights = next(
            model.parameters()
        ).detach()

        assert not torch.equal(
            previous_weights,
            updated_weights
        )

        print("[PASS] Parameter update")

        model.eval()

        with torch.inference_mode():

            prediction = model(inputs)

            assert torch.isfinite(
                prediction
            ).all().item()

            predicted_classes = prediction.argmax(
                dim=1
            )

            assert predicted_classes.shape == (
                batch_size,
            )

            assert predicted_classes.min().item() >= 0

            assert predicted_classes.max().item() < NUM_CLASSES

            top5 = prediction.topk(
                5,
                dim=1
            ).indices

            assert top5.shape == (batch_size, 5)

        print("[PASS] Inference")
        print("[PASS] Top-5 prediction")
        print("[PASS] Numerical stability")

        print("\nMODEL TEST PASSED")


def test_hinge_loss():

    criterion = MulticlassHingeLoss(margin=1.0)

    scores = torch.tensor([
        [3.0, 1.0, 0.0],
        [1.0, 2.0, 4.0]
    ])

    targets = torch.tensor([0, 1])

    loss = criterion(scores, targets)

    assert abs(loss.item() - 1.5) < 1e-6

    print("[PASS] Hinge loss mathematical verification")


if __name__ == "__main__":

    test_architectures()
    test_hinge_loss()

    print("\n" + "=" * 60)
    print("ALL MODEL ARCHITECTURE TESTS PASSED")
    print("=" * 60)
