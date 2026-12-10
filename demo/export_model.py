"""Export the trained Keras classifier as a TensorFlow.js Layers model."""

import io
import json
import shutil
from pathlib import Path
from zipfile import ZipFile

import h5py


ROOT = Path(__file__).resolve().parent.parent
OUTPUT = ROOT / "demo" / "public" / "model"
LAYER_FIELDS = {
    "Conv2D": (
        "filters", "kernel_size", "strides", "padding", "data_format",
        "dilation_rate", "activation", "use_bias",
    ),
    "BatchNormalization": ("axis", "momentum", "epsilon", "center", "scale"),
    "Activation": ("activation",),
    "MaxPooling2D": ("pool_size", "strides", "padding", "data_format"),
    "GlobalAveragePooling2D": ("data_format",),
    "Dense": ("units", "activation", "use_bias"),
}


def weight_names(kind, config):
    if kind in ("Conv2D", "Dense"):
        return ["kernel", "bias"] if config["use_bias"] else ["kernel"]
    if kind == "BatchNormalization":
        names = []
        if config["scale"]:
            names.append("gamma")
        if config["center"]:
            names.append("beta")
        return [*names, "moving_mean", "moving_variance"]
    return []


def export():
    model_path = ROOT / "models" / "handwritten_cnn_final.keras"
    labels_path = ROOT / "models" / "class_names.json"
    labels = json.loads(labels_path.read_text(encoding="utf-8"))
    with ZipFile(model_path) as archive:
        model = json.loads(archive.read("config.json"))["config"]
        weight_file = io.BytesIO(archive.read("model.weights.h5"))

    input_layer, *source_layers = model["layers"]
    input_config = input_layer["config"]
    if input_config["batch_shape"] != [None, 64, 64, 1]:
        raise ValueError("Expected model input of shape [None, 64, 64, 1].")

    layers = []
    specs = []
    binary = io.BytesIO()
    with h5py.File(weight_file) as weights:
        by_name = {
            group["vars"].attrs["name"]: group["vars"]
            for group in weights["layers"].values()
        }
        for source in source_layers:
            kind = source["class_name"]
            config = source["config"]
            name = config["name"]
            # These layers are identity operations with training=False.
            if kind == "Dropout" or (kind == "Sequential" and name == "data_augmentation"):
                continue
            if kind == "Conv2D" and config["groups"] != 1:
                raise ValueError(f"Unexpected grouped convolution: {name}")

            target = {field: config[field] for field in LAYER_FIELDS[kind]}
            target["name"] = name
            if not layers:
                target["batch_input_shape"] = input_config["batch_shape"]
            layers.append({"class_name": kind, "config": target})

            names = weight_names(kind, config)
            variables = by_name[name]
            if len(variables) != len(names):
                raise ValueError(f"Unexpected weight count for {name}.")
            for index, weight_name in enumerate(names):
                array = variables[str(index)][()].astype("<f4", copy=False)
                specs.append({
                    "name": f"{name}/{weight_name}",
                    "shape": list(array.shape),
                    "dtype": "float32",
                })
                binary.write(array.tobytes())

    if layers[-1]["config"]["units"] != len(labels):
        raise ValueError("Output size does not match class_names.json.")

    manifest = {
        "format": "layers-model",
        "modelTopology": {
            "class_name": "Sequential",
            "config": {"name": model["name"], "layers": layers},
        },
        "weightsManifest": [{"paths": ["weights.bin"], "weights": specs}],
    }
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "weights.bin").write_bytes(binary.getvalue())
    (OUTPUT / "model.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    shutil.copyfile(labels_path, OUTPUT / "class_names.json")
    print(f"Exported {len(labels)} classes to {OUTPUT.relative_to(ROOT)}")


if __name__ == "__main__":
    export()
