import streamlit as st
import torch
import torch.nn as nn
import torchvision.transforms as transforms
from PIL import Image
import joblib

# Set page configuration for a premium look
st.set_page_config(
    page_title="CNN Classifier Pro",
    page_icon="🤖",
    layout="centered"
)

# Custom CSS for a beautiful, modern UI
st.markdown("""
    <style>
    .main {
        background-color: #0e1117;
        color: #fafafa;
        font-family: 'Inter', sans-serif;
    }
    .stApp {
        background-image: linear-gradient(135deg, #0e1117 0%, #1a1e28 100%);
    }
    .title-wrapper {
        text-align: center;
        padding-bottom: 2rem;
    }
    .title-wrapper h1 {
        font-weight: 800;
        background: -webkit-linear-gradient(45deg, #FF6B6B, #4ECDC4);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 3rem;
        margin-bottom: 0.5rem;
    }
    .title-wrapper p {
        color: #a0aabf;
        font-size: 1.1rem;
    }
    .prediction-box {
        background: rgba(255, 255, 255, 0.05);
        border-radius: 15px;
        padding: 20px;
        backdrop-filter: blur(10px);
        border: 1px solid rgba(255, 255, 255, 0.1);
        text-align: center;
        margin-top: 2rem;
        animation: fadeIn 0.5s ease-in-out;
    }
    @keyframes fadeIn {
        from { opacity: 0; transform: translateY(10px); }
        to { opacity: 1; transform: translateY(0); }
    }
    </style>
""", unsafe_allow_html=True)

st.markdown('<div class="title-wrapper"><h1>CNN Image Classifier</h1><p>Upload an image and our Deep Learning model will identify it.</p></div>', unsafe_allow_html=True)

# Define the CNN architecture (must match the training exactly)
class SimpleCNN(nn.Module):
    def __init__(self):
        super(SimpleCNN, self).__init__()
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1)
        self.relu1 = nn.ReLU()
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)
        
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.relu2 = nn.ReLU()
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)
        
        self.conv3 = nn.Conv2d(64, 64, kernel_size=3, padding=1)
        self.relu3 = nn.ReLU()
        self.pool3 = nn.MaxPool2d(kernel_size=2, stride=2)
        
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(64 * 4 * 4, 64)
        self.relu4 = nn.ReLU()
        self.fc2 = nn.Linear(64, 10)

    def forward(self, x):
        x = self.pool1(self.relu1(self.conv1(x)))
        x = self.pool2(self.relu2(self.conv2(x)))
        x = self.pool3(self.relu3(self.conv3(x)))
        x = self.flatten(x)
        x = self.relu4(self.fc1(x))
        x = self.fc2(x)
        return x

# Cache the model loading
@st.cache_resource
def load_model():
    model = SimpleCNN()
    try:
        # Load using joblib as requested
        state_dict = joblib.load('cnn_model.joblib')
        model.load_state_dict(state_dict)
        model.eval()
        return model
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None

model = load_model()

# CIFAR-10 Classes
classes = ('Airplane', 'Automobile', 'Bird', 'Cat', 'Deer', 
           'Dog', 'Frog', 'Horse', 'Ship', 'Truck')

# Transformation pipeline
transform = transforms.Compose([
    transforms.Resize((32, 32)),
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
])

uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Display the uploaded image nicely
    image = Image.open(uploaded_file).convert('RGB')
    
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        st.image(image, caption='Uploaded Image', use_container_width=True)
    
    # Process the image and predict
    with st.spinner("Analyzing image features..."):
        img_tensor = transform(image).unsqueeze(0)  # Add batch dimension
        
        if model is not None:
            with torch.no_grad():
                outputs = model(img_tensor)
                _, predicted = torch.max(outputs, 1)
                predicted_class = classes[predicted.item()]
                confidence = torch.nn.functional.softmax(outputs, dim=1)[0][predicted.item()].item() * 100
                
            st.markdown(f"""
                <div class="prediction-box">
                    <h2 style="margin:0; color:#4ECDC4;">Prediction: {predicted_class}</h2>
                    <p style="margin-top:10px; font-size:1.1rem;">Confidence: {confidence:.2f}%</p>
                </div>
            """, unsafe_allow_html=True)
        else:
            st.error("Model could not be loaded. Please ensure cnn_model.joblib is present.")

