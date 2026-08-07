from pathlib import Path

import torch
from PIL import Image
from torchvision.models import ResNet18_Weights, resnet18


def get_device():
    """Selecciona automáticamente el mejor dispositivo disponible."""
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# Seleccionamos el dispositivo
device = get_device()

# Cargamos el modelo preentrenado
weights = ResNet18_Weights.DEFAULT
model = resnet18(weights=weights)
model = model.to(device)
model.eval()

# Cargamos la imagen
image_path = Path("sample_images/bottle.jpg")
image = Image.open(image_path).convert("RGB")

# Aplicamos las transformaciones necesarias
preprocess = weights.transforms()
input_tensor = preprocess(image).unsqueeze(0).to(device)

# Predicción
with torch.no_grad():
    output = model(input_tensor)

probabilities = torch.nn.functional.softmax(output[0], dim=0)

confidence, predicted_class = torch.max(probabilities, 0)

label = weights.meta["categories"][predicted_class.item()]

print("\n----- RESULTADO -----")
print(f"Imagen: {image_path.name}")
print(f"Predicción: {label}")
print(f"Confianza: {confidence.item()*100:.2f}%")
print(f"Dispositivo: {device}")