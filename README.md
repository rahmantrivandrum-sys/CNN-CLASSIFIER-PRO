# CNN-CLASSIFIER-PRO

CNN Image Classifier (Streamlit App)

A modern and interactive Image Classification Web App built using Streamlit and PyTorch.
Upload an image and the trained Convolutional Neural Network (CNN) will predict the object in real time.

🚀 Features
📷 Upload images (jpg, jpeg, png)
⚡ Fast real-time predictions
🎯 Displays predicted class with confidence score
🎨 Beautiful modern UI with custom styling
🧠 Uses a trained CNN model (CIFAR-10 dataset)
🧠 Model Details
Architecture: Custom SimpleCNN
Framework: PyTorch
Dataset: CIFAR-10
Classes:
Airplane
Automobile
Bird
Cat
Deer
Dog
Frog
Horse
Ship
Truck
🏗️ Project Structure
├── app.py               # Main Streamlit application
├── cnn_model.joblib    # Trained CNN model (required)
└── README.md          # Project documentation
⚙️ Installation
Clone the repository:
git clone <your-repo-link>
cd <your-project-folder>
Install dependencies:
pip install -r requirements.txt

If no requirements file, install manually:

pip install streamlit torch torchvision pillow joblib
