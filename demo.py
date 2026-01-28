import torch
import torch.nn.functional as F
import numpy as np
import cv2
import os
from fastapi import FastAPI, UploadFile, File
from fastapi.responses import HTMLResponse
from twilio.rest import Client
from torchvision import models, transforms
from learner import Learner
from learner2 import Learner2
import argparse
from VIS.models.model import generate_model

# Twilio Credentials (Replace with yours)
TWILIO_ACCOUNT_SID = os.getenv("TWILIO_ACCOUNT_SID")
TWILIO_AUTH_TOKEN = os.getenv("TWILIO_AUTH_TOKEN")
TWILIO_PHONE_NUMBER = os.getenv("TWILIO_PHONE_NUMBER")
SECURITY_PHONE_NUMBER = os.getenv("SECURITY_PHONE_NUMBER")

app = FastAPI()

device = 'cuda' if torch.cuda.is_available() else 'cpu'

model = generate_model().to(device)
classifier = Learner().to(device)

model_checkpoint = torch.load('VIS/weight/RGB_Kinetics_16f.pth', map_location=device, weights_only=False)
model.load_state_dict(model_checkpoint['state_dict'])
classifier_checkpoint = torch.load('VIS/weight/ckpt.pth', map_location=device, weights_only=False)
classifier.load_state_dict(classifier_checkpoint['net'])

model.eval()
classifier.eval()


def extract_features(frames):
    transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    features = []
    for frame in frames:
        frame_tensor = transform(frame).unsqueeze(0).to(device)
        with torch.no_grad():
            feature = model(frame_tensor)
        features.append(feature.cpu().numpy().squeeze())
    
    return np.array(features)  # Convert to .npy format

def preprocess_video(video_path):
    cap = cv2.VideoCapture(video_path)
    frames = []
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(frame)
    
    cap.release()

    if len(frames) < 16:
        frames += [frames[-1]] * (16 - len(frames))
    
    video_features = extract_features(frames[:16])
    np.save(video_path.replace('.mp4', '.npy'), video_features)  # Save as .npy
    return torch.tensor(video_features).unsqueeze(0).to(device)

def detect_anomaly(video_tensor):
    inputs = torch.tensor(video_tensor, device=device)
        
    with torch.no_grad():
        output, feature = model(inputs)
        feature = F.normalize(feature, p=2, dim=1)
        out = classifier(feature)
        anomaly_score = out.item()
        
    return anomaly_score > 0.7, anomaly_score

def send_sms_alert(video_name, anomaly_score):
    """Send SMS alerts using Twilio."""
    client = Client(TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN)
    message_body = f"Anomaly Alert! Detected in {video_name} (Score: {anomaly_score:.2f}). Check immediately!"
    
    message = client.messages.create(
        body=message_body,
        from_=TWILIO_PHONE_NUMBER,
        to=SECURITY_PHONE_NUMBER
    )
    
    print(f"Alert sent! Message SID: {message.sid}")


@app.get("/", response_class=HTMLResponse)
async def serve_ui():
    return """
    <!DOCTYPE html>
    <html lang='en'>
    <head>
        <meta charset='UTF-8'>
        <meta name='viewport' content='width=device-width, initial-scale=1.0'>
        <title>Anomaly Detection</title>
    </head>
    <body>
        <h2>Upload a Video for Anomaly Detection</h2>
        <input type='file' id='videoFile' accept='video/*'>
        <button onclick='uploadVideo()'>Detect Anomaly</button>
        <p id='result'></p>
        
        <script>
            async function uploadVideo() {
                let fileInput = document.getElementById('videoFile');
                if (fileInput.files.length === 0) {
                    alert('Please select a video file.');
                    return;
                }
                let formData = new FormData();
                formData.append('file', fileInput.files[0]);
                let response = await fetch('/detect/', {
                    method: 'POST',
                    body: formData
                });
                let result = await response.json();
                document.getElementById('result').innerText = `Status: ${result.status}, Anomaly Score: ${result.anomaly_score}`;
                if (result.status === 'alert_sent') {
                    alert('Anomaly Detected! Security Alert Sent.');
                }
            }
        </script>
    </body>
    </html>
    """

@app.post("/detect/")
async def upload_video(file: UploadFile = File(...)):
    video_name = file.filename
    video_path = f"temp_{video_name}"
    
    with open(video_path, "wb") as buffer:
        buffer.write(await file.read())

    video_tensor = preprocess_video(video_path)
    npy_path = video_path.replace('.mp4', '.npy')
    os.remove(video_path)

    is_anomaly, anomaly_score = detect_anomaly(video_tensor)

    if is_anomaly:
        send_sms_alert(video_name, anomaly_score)
        return {"status": "alert_sent", "anomaly_score": anomaly_score, "npy_path": npy_path}
    
    return {"status": "normal", "anomaly_score": anomaly_score, "npy_path": npy_path}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8001)