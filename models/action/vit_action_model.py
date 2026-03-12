import torch
import torch.nn as nn
import timm


class ActionViT(nn.Module):

    def __init__(self):

        super().__init__()

        self.labels = [
            "walk",
            "run",
            "stand"
        ]

        self.model = timm.create_model(
            "vit_base_patch16_224",
            pretrained=True
        )

        in_features = self.model.head.in_features

        # classifier now matches number of labels
        self.model.head = nn.Linear(in_features, len(self.labels))


    def forward(self, x):

        return self.model(x)


    def predict(self, tensor):

        with torch.no_grad():

            out = self.model(tensor)

            idx = torch.argmax(out).item()

            if idx >= len(self.labels):
                return "unknown"

            return self.labels[idx]