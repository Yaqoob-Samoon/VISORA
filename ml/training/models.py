import torch
import torch.nn as nn
import torch.nn.functional as F

from ml.training.training_config import MODEL_CONFIGS


class LogisticRegression(nn.Module):

    def __init__(self, input_dim, num_classes):
        super().__init__()

        self.linear = nn.Linear(
            input_dim,
            num_classes
        )

    def forward(self, x):
        return self.linear(x)


class LinearSVM(nn.Module):

    def __init__(self, input_dim, num_classes):
        super().__init__()

        self.linear = nn.Linear(
            input_dim,
            num_classes
        )

    def forward(self, x):
        return self.linear(x)


class MulticlassHingeLoss(nn.Module):

    def __init__(self, margin=1.0):
        super().__init__()

        self.margin = margin

    def forward(self, scores, targets):

        correct_scores = scores.gather(
            1,
            targets.unsqueeze(1)
        ).squeeze(1)

        incorrect_scores = scores.clone()

        incorrect_scores.scatter_(
            1,
            targets.unsqueeze(1),
            float("-inf")
        )

        highest_incorrect = incorrect_scores.max(
            dim=1
        ).values

        losses = F.relu(
            self.margin
            + highest_incorrect
            - correct_scores
        )

        return losses.mean()


class SceneMLP(nn.Module):

    def __init__(
        self,
        input_dim,
        num_classes,
        hidden_layers,
        dropout,
        batch_normalization=True
    ):
        super().__init__()

        layers = []

        previous_dim = input_dim

        for hidden_dim in hidden_layers:

            layers.append(
                nn.Linear(previous_dim, hidden_dim)
            )

            if batch_normalization:
                layers.append(
                    nn.BatchNorm1d(hidden_dim)
                )

            layers.append(nn.ReLU())

            layers.append(
                nn.Dropout(dropout)
            )

            previous_dim = hidden_dim

        layers.append(
            nn.Linear(previous_dim, num_classes)
        )

        self.network = nn.Sequential(*layers)

    def forward(self, x):

        return self.network(x)


def build_model(model_name):

    if model_name not in MODEL_CONFIGS:
        raise ValueError(
            f"Unknown model: {model_name}"
        )

    config = MODEL_CONFIGS[model_name]

    if model_name == "logistic_regression":

        return LogisticRegression(
            input_dim=config["input_dim"],
            num_classes=config["num_classes"]
        )

    if model_name == "linear_svm":

        return LinearSVM(
            input_dim=config["input_dim"],
            num_classes=config["num_classes"]
        )

    if model_name == "mlp":

        return SceneMLP(
            input_dim=config["input_dim"],
            num_classes=config["num_classes"],
            hidden_layers=config["hidden_layers"],
            dropout=config["dropout"],
            batch_normalization=config[
                "batch_normalization"
            ]
        )

    raise ValueError("Invalid architecture")


def build_loss(model_name):

    config = MODEL_CONFIGS[model_name]

    if config["loss"] == "cross_entropy":
        return nn.CrossEntropyLoss()

    if config["loss"] == "multiclass_hinge":

        return MulticlassHingeLoss(
            margin=config["margin"]
        )

    raise ValueError("Unsupported loss function")


def build_optimizer(model, model_name):

    config = MODEL_CONFIGS[model_name]

    return torch.optim.AdamW(
        model.parameters(),
        lr=config["learning_rate"],
        weight_decay=config["weight_decay"]
    )


def count_parameters(model):

    return sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )
