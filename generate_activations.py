"""Generate predictions and activation visualizations for sample images."""

from pathlib import Path

import matplotlib.pyplot as plt
import torch
from PIL import Image, ImageOps
import torchvision.transforms as transforms
from torchvision.utils import make_grid, save_image

from model import CifarCNN


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    project_dir = Path(__file__).resolve().parent
    checkpoint_path = project_dir / "checkpoints" / "cifar10_cnn_state_dict.pth"

    model = CifarCNN().to(device)
    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=True,
    )
    model.load_state_dict(checkpoint)

    weights = sum(
        parameter.numel()
        for name, parameter in model.named_parameters()
        if name.endswith(".weight")
    )
    biases = sum(
        parameter.numel()
        for name, parameter in model.named_parameters()
        if name.endswith(".bias")
    )

    print(f"Weights: {weights:,}")
    print(f"Biases: {biases:,}")
    print(f"Total parameters: {weights + biases:,}")

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(
            (0.4914, 0.4822, 0.4465),
            (0.2470, 0.2435, 0.2616),
        ),
    ])

    test_images = {
        "deer": project_dir / "assets" / "inputs" / "deer_original.png",
        "frog": project_dir / "assets" / "inputs" / "frog_original.webp",
    }
    image_tensors = {}

    for name, input_path in test_images.items():
        with Image.open(input_path) as source:
            image_32x32 = ImageOps.fit(source.convert("RGB"), (32, 32))

        output_dir = project_dir / "assets" / "generated" / name
        output_dir.mkdir(parents=True, exist_ok=True)

        output_path = output_dir / f"{name}_input_32x32.png"
        image_32x32.save(output_path)
        image_tensors[name] = transform(image_32x32).unsqueeze(0).to(device)

        print(f"{name}: image saved in {output_path}")
        print(f"Tensor normalized shape: {image_tensors[name].shape}")

    class_names = [
        "airplane", "automobile", "bird", "cat", "deer",
        "dog", "frog", "horse", "ship", "truck",
    ]
    expected_classes = {"deer": "deer", "frog": "frog"}

    model.eval()
    layer_configs = {
        0: "conv1",
        1: "relu1",
        2: "maxpool1",
        3: "conv2",
        4: "relu2",
        5: "maxpool2",
    }
    activations = {}
    hooks = []
    capture_layer_indices = [*layer_configs, 7, 8]

    for layer_index in capture_layer_indices:
        def capture_layer(_module, _inputs, output, layer_index=layer_index):
            activations[layer_index] = output[0].detach().cpu()

        hooks.append(
            model.layers[layer_index].register_forward_hook(capture_layer)
        )

    try:
        for name, image_tensor in image_tensors.items():
            with torch.inference_mode():
                logits = model(image_tensor)
                probabilities = torch.softmax(logits, dim=1)[0]

            predicted_index = probabilities.argmax().item()
            predicted_class = class_names[predicted_index]
            score = probabilities[predicted_index].item()

            for layer_index, layer_name in layer_configs.items():
                maps = activations[layer_index]
                grid = make_grid(
                    maps.unsqueeze(1),
                    nrow=8,
                    padding=3,
                    pad_value=0.25,
                    normalize=True,
                    scale_each=False,
                )

                output_path = (
                    project_dir / "assets" / "generated" / name
                    / f"{name}_{layer_name}_maps.png"
                )
                save_image(grid, output_path)
                print(f"{name} {layer_name} maps saved in {output_path}")

            linear_values = activations[7].tolist()
            relu_values = activations[8].tolist()
            probability_values = probabilities.cpu().tolist()

            green = "#78A86B"
            lime = "#C6E98B"
            soft_red = "#C87979"
            background = "#1e1e1e"
            fig, axes = plt.subplots(
                1,
                3,
                figsize=(18, 4),
                facecolor=background,
            )

            for ax in axes:
                ax.set_facecolor(background)
                ax.tick_params(colors="white")
                ax.xaxis.label.set_color("white")
                ax.yaxis.label.set_color("white")
                ax.title.set_color("white")

            linear_colors = [
                green if value >= 0 else soft_red
                for value in linear_values
            ]
            axes[0].bar(range(128), linear_values, color=linear_colors)
            axes[0].axhline(0, color="white", linewidth=0.8)
            axes[0].set_title("Linear1 — Before ReLU")
            axes[0].set_xlabel("Neuron")
            axes[0].set_ylabel("Activation")

            relu_colors = [green] * 128
            top_indices = torch.topk(activations[8], k=5).indices.tolist()
            for index in top_indices:
                if relu_values[index] > 0:
                    relu_colors[index] = lime

            axes[1].bar(range(128), relu_values, color=relu_colors)
            axes[1].set_title("After ReLU — 128 neurons")
            axes[1].set_xlabel("Neuron")
            axes[1].set_ylabel("Activation")

            expected_index = class_names.index(expected_classes[name])
            class_colors = [green] * len(class_names)
            class_colors[predicted_index] = lime

            bars = axes[2].bar(class_names, probability_values, color=class_colors)
            if expected_index != predicted_index:
                bars[expected_index].set_edgecolor("white")
                bars[expected_index].set_linewidth(2)

            axes[2].set_title("Probability by class")
            axes[2].set_xlabel("Class")
            axes[2].set_ylabel("Probability")
            axes[2].set_ylim(0, 1)
            axes[2].tick_params(axis="x", labelrotation=45)

            fig.tight_layout()

            output_path = (
                project_dir / "assets" / "generated" / name
                / f"{name}_dense_activations.png"
            )
            fig.savefig(
                output_path,
                dpi=150,
                facecolor=background,
                bbox_inches="tight",
            )
            plt.close(fig)

            print(f"Dense-layer charts saved in {output_path}")
            print(
                f"{name}: expected={expected_classes[name]}, "
                f"predicted={predicted_class}, score={score:.1%}"
            )
    finally:
        for hook in hooks:
            hook.remove()


if __name__ == "__main__":
    main()