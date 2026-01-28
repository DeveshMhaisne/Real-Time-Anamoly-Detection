# import torch
# import torch.nn.functional as F
# import numpy as np
# import cv2
# import os
# from fastapi import FastAPI, UploadFile, File
# from fastapi.responses import HTMLResponse
# from twilio.rest import Client
# from torchvision import models, transforms
# from learner import Learner
# from learner2 import Learner2
# import argparse
# from VIS.models.model import generate_model

# # Twilio Credentials (Replace with yours)
# TWILIO_ACCOUNT_SID = os.getenv("TWILIO_ACCOUNT_SID")
# TWILIO_AUTH_TOKEN = os.getenv("TWILIO_AUTH_TOKEN")
# TWILIO_PHONE_NUMBER = os.getenv("TWILIO_PHONE_NUMBER")
# SECURITY_PHONE_NUMBER = os.getenv("SECURITY_PHONE_NUMBER")

# app = FastAPI()

# device = 'cuda' if torch.cuda.is_available() else 'cpu'

# # parser = argparse.ArgumentParser(description='PyTorch MIL Inference')
# # parser.add_argument('--input_dim', default=2048, type=int, help='input_dim')
# # parser.add_argument('--drop', default=0.6, type=float, help='dropout_rate')
# # parser.add_argument('--FFC', '-r', action='store_true', help='Use FFC model')
# # args, unknown = parser.parse_known_args()

# # if args.FFC:
# #     model = Learner2(input_dim=args.input_dim, drop_p=args.drop).to(device)
# # else:
# #     model = Learner(input_dim=args.input_dim, drop_p=args.drop).to(device)

# # checkpoint_path = './checkpoint/ckpt.pth'
# # if os.path.exists(checkpoint_path):
# #     checkpoint = torch.load(checkpoint_path, map_location=device)
# #     model.load_state_dict(checkpoint['net'])
# #     print("Model Loaded Successfully")
# # else:
# #     raise FileNotFoundError("Trained model checkpoint not found.")

# # model.eval()

# # # Load ResNeXt101 model for feature extraction
# # feature_extractor = generate_model().to(device)cls
# # feature_extractor.load_state_dict(torch.load('./checkpoint/ckpt.pth', map_location=device))
# # feature_extractor.eval()

#   # Wrap model in DataParallel


# model = generate_model().to(device)
# model = torch.nn.DataParallel(model)
# checkpoint_path = './checkpoint/ckpt.pth'
# if os.path.exists(checkpoint_path):
#     checkpoint = torch.load(checkpoint_path, map_location=torch.device('cpu'))
#     model.load_state_dict(checkpoint['net'])
#     print("Model Loaded Successfully")
# else:
#     raise FileNotFoundError("Trained model checkpoint not found.")

# model.eval()

# def extract_features(frames):
#     transform = transforms.Compose([
#         transforms.ToPILImage(),
#         transforms.Resize((224, 224)),
#         transforms.ToTensor(),
#         transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
#     ])
    
#     features = []
#     for frame in frames:
#         frame_tensor = transform(frame).unsqueeze(0).to(device)
#         with torch.no_grad():
#             feature = model(frame_tensor)
#         features.append(feature.cpu().numpy().squeeze())
    
#     return np.array(features)  # Convert to .npy format

# def preprocess_video(video_path):
#     cap = cv2.VideoCapture(video_path)
#     frames = []
    
#     while cap.isOpened():
#         ret, frame = cap.read()
#         if not ret:
#             break
#         frames.append(frame)
    
#     cap.release()

#     if len(frames) < 16:
#         frames += [frames[-1]] * (16 - len(frames))
    
#     video_features = extract_features(frames[:16])
#     np.save(video_path.replace('.mp4', '.npy'), video_features)  # Save as .npy
#     return torch.tensor(video_features).unsqueeze(0).to(device)

# def detect_anomaly(video_tensor):
#     with torch.no_grad():
#         scores = model(video_tensor)
#         anomaly_score = torch.sigmoid(scores).max().item()
#         is_anomaly = anomaly_score > 0.7
    
#     return is_anomaly, anomaly_score

# def send_sms_alert(video_name, anomaly_score):
#     """Send SMS alerts using Twilio."""
#     client = Client(TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN)
#     message_body = f"Anomaly Alert! Detected in {video_name} (Score: {anomaly_score:.2f}). Check immediately!"
    
#     message = client.messages.create(
#         body=message_body,
#         from_=TWILIO_PHONE_NUMBER,
#         to=SECURITY_PHONE_NUMBER
#     )
    
#     print(f"Alert sent! Message SID: {message.sid}")


# @app.get("/", response_class=HTMLResponse)
# async def serve_ui():
#     return """
#     <!DOCTYPE html>
#     <html lang='en'>
#     <head>
#         <meta charset='UTF-8'>
#         <meta name='viewport' content='width=device-width, initial-scale=1.0'>
#         <title>Anomaly Detection</title>
#     </head>
#     <body>
#         <h2>Upload a Video for Anomaly Detection</h2>
#         <input type='file' id='videoFile' accept='video/*'>
#         <button onclick='uploadVideo()'>Detect Anomaly</button>
#         <p id='result'></p>
        
#         <script>
#             async function uploadVideo() {
#                 let fileInput = document.getElementById('videoFile');
#                 if (fileInput.files.length === 0) {
#                     alert('Please select a video file.');
#                     return;
#                 }
#                 let formData = new FormData();
#                 formData.append('file', fileInput.files[0]);
#                 let response = await fetch('/detect/', {
#                     method: 'POST',
#                     body: formData
#                 });
#                 let result = await response.json();
#                 document.getElementById('result').innerText = `Status: ${result.status}, Anomaly Score: ${result.anomaly_score}`;
#                 if (result.status === 'alert_sent') {
#                     alert('Anomaly Detected! Security Alert Sent.');
#                 }
#             }
#         </script>
#     </body>
#     </html>
#     """

# @app.post("/detect/")
# async def upload_video(file: UploadFile = File(...)):
#     video_name = file.filename
#     video_path = f"temp_{video_name}"
    
#     with open(video_path, "wb") as buffer:
#         buffer.write(await file.read())

#     video_tensor = preprocess_video(video_path)
#     npy_path = video_path.replace('.mp4', '.npy')
#     os.remove(video_path)

#     is_anomaly, anomaly_score = detect_anomaly(video_tensor)

#     if is_anomaly:
#         send_sms_alert(video_name, anomaly_score)
#         return {"status": "alert_sent", "anomaly_score": anomaly_score, "npy_path": npy_path}
    
#     return {"status": "normal", "anomaly_score": anomaly_score, "npy_path": npy_path}

# if __name__ == "__main__":
#     import uvicorn
#     uvicorn.run(app, host="127.0.0.1", port=8001)

import torch
import torch.nn.functional as F
import numpy as np
import cv2
import os
from PIL import Image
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


# def extract_features(frames):
#     transform = transforms.Compose([
#         transforms.ToPILImage(),
#         transforms.Resize((224, 224)),
#         transforms.ToTensor(),
#         transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
#     ])
    
#     features = []
#     for frame in frames:
#         frame_tensor = transform(frame).unsqueeze(0).to(device)
#         with torch.no_grad():
#             feature = model(frame_tensor)
#         features.append(feature.cpu().numpy().squeeze())
    
#     return np.array(features)  # Convert to .npy format

# def preprocess_video(video_path):
#     cap = cv2.VideoCapture(video_path)
#     frames = []
    
#     while cap.isOpened():
#         ret, frame = cap.read()
#         if not ret:
#             break
#         frames.append(frame)
    
#     cap.release()

#     if len(frames) < 16:
#         frames += [frames[-1]] * (16 - len(frames))
    
#     video_features = extract_features(frames[:16])
#     np.save(video_path.replace('.mp4', '.npy'), video_features)  # Save as .npy
#     return torch.tensor(video_features).unsqueeze(0).to(device)

def process_video(video_path):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return "Error: Could not open video file"
    
    # os.makedirs(save_path, exist_ok=True)
    
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    frame_list = []
    frame_count = 0
    y_pred = []
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = Image.fromarray(frame)
        frame_list.append(transform(image))
        frame_count += 1
    
    cap.release()
    
    if frame_count < 16:
        return "Error: Video too short for processing"
    
    inputs = torch.zeros((1, 3, 16, 224, 224))
    for num, frame_tensor in enumerate(frame_list):
        if num < 16:
            inputs[:, :, num, :, :] = frame_tensor
        else:
            inputs[:, :, :15, :, :] = inputs[:, :, 1:, :, :]
            inputs[:, :, 15, :, :] = frame_tensor
            
            inputs = inputs.cpu()
    return inputs

def detect_anomaly(inputs):
    inputs = torch.tensor(inputs, device=device)
    print("Feature Shape Before Passing to Classifier:", inputs.shape)

        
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

    print("AFTER PREPROCESS")
    video_tensor = process_video(video_path)
    print("AFTER PREPROCESS")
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
