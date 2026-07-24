import gradio as gr
import torch
import cv2
import numpy as np
from torchvision import transforms, models
from PIL import Image

# device setup
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# load model
model = models.resnet18()
model.fc = torch.nn.Linear(model.fc.in_features, 2)

model.load_state_dict(torch.load("model/deepfake_model.pth", map_location=device))
model = model.to(device)
model.eval()

# preprocessing
transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],
                         [0.229,0.224,0.225])
])

# label order (must match training)
labels = ["fake", "real"]
def classify_image(image):

    image = np.array(image)
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)

    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
    )

    faces = face_cascade.detectMultiScale(gray, 1.1, 4)

    if len(faces) > 0:
        x, y, w, h = faces[0]
        image = image[y:y+h, x:x+w]

    image = Image.fromarray(image).convert("RGB")
    img = transform(image).unsqueeze(0).to(device)

    # ✅ correct indentation
    with torch.no_grad():
        outputs = model(img)
        probs = torch.softmax(outputs, dim=1)[0]

    fake_prob = float(probs[0])
    real_prob = float(probs[1])

    result = {
        labels[0]: round(fake_prob, 2),
        labels[1]: round(real_prob, 2)
    }

    return result


# UI
iface = gr.Interface(
    fn=classify_image,
    inputs=gr.Image(type="numpy", label="Upload face image"),
    outputs=gr.Label(num_top_classes=2, label="Deepfake Detection"),
    title="AI Deepfake Detection",
    description="Upload an image to detect whether the face is REAL or FAKE."
)

if __name__ == "__main__":
    iface.launch(share=True)
       