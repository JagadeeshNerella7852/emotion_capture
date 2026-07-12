import streamlit as st
import os
import time
import numpy as np
import pandas as pd
from PIL import Image
import matplotlib.pyplot as plt
import seaborn as sns

# Set page config
st.set_page_config(
    page_title="Emotion Capture - Face Expression Recognition",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Premium Styling
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700;800&display=swap');

/* Global Font Override */
html, body, [class*="css"] {
    font-family: 'Outfit', sans-serif;
}

/* Glassmorphism containers */
.glass-card {
    background: rgba(17, 25, 40, 0.65);
    backdrop-filter: blur(12px) saturate(180%);
    -webkit-backdrop-filter: blur(12px) saturate(180%);
    border-radius: 16px;
    border: 1px solid rgba(255, 255, 255, 0.075);
    padding: 24px;
    margin-bottom: 20px;
    box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.37);
}

.glowing-border {
    border-left: 5px solid #00ffcc;
}

/* Gradient text */
.gradient-text {
    background: linear-gradient(135deg, #00FFCC 0%, #0099FF 50%, #7928CA 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    font-weight: 800;
}

/* Hero Section */
.hero-title {
    font-size: 3.2rem;
    line-height: 1.2;
    margin-bottom: 10px;
    font-weight: 800;
}

.hero-subtitle {
    font-size: 1.2rem;
    color: #94A3B8;
    margin-bottom: 30px;
}

/* Metrics badge */
.emotion-badge {
    display: inline-block;
    padding: 8px 16px;
    border-radius: 30px;
    font-weight: 700;
    text-transform: uppercase;
    font-size: 0.9rem;
    letter-spacing: 1px;
    margin-top: 10px;
}

/* Custom styled horizontal bar */
.bar-container {
    width: 100%;
    background-color: rgba(255, 255, 255, 0.05);
    border-radius: 8px;
    margin-bottom: 12px;
}

.bar-fill {
    height: 10px;
    border-radius: 8px;
    background: linear-gradient(90deg, #00FFCC 0%, #0099FF 100%);
    transition: width 0.5s ease-in-out;
}

.label-row {
    display: flex;
    justify-content: space-between;
    font-size: 0.9rem;
    margin-bottom: 4px;
}
</style>
""", unsafe_allow_html=True)

# Import model & utils after setting page configs (lazy loading to prevent import errors if packages aren't ready yet)
try:
    from model import Predictor, train_model, evaluate_model, EMOTION_LABELS, EMOTIONS
    from utils import detect_faces, draw_bounding_boxes
    PACKAGES_READY = True
except ImportError as e:
    PACKAGES_READY = False
    IMPORT_ERROR = str(e)

# Emoji mapping for emotions
EMOJI_MAP = {
    'Angry': '😠',
    'Contempt': '😒',
    'Disgust': '🤢',
    'Fear': '😨',
    'Happy': '😄',
    'Sad': '😢',
    'Surprise': '😲'
}

def render_sidebar():
    with st.sidebar:
        st.markdown(f"## <span class='gradient-text'>🧠 System Status</span>", unsafe_allow_html=True)
        
        if not PACKAGES_READY:
            st.error("⚠️ Dependencies are being installed. Please wait...")
            st.info(f"Details: {IMPORT_ERROR}")
            return
            
        model_exists = os.path.exists('emotion_model.pth')
        if model_exists:
            st.success("✅ Emotion Model Loaded")
            st.info("EfficientNet-B0 fine-tuned classifier is ready for inference.")
        else:
            st.warning("⚠️ Model weights not found!")
            st.info("Please head over to the **'Model Training'** tab to train a model, or make sure 'emotion_model.pth' is present in the workspace directory.")
            
        st.markdown("---")
        st.markdown("### ⚙️ Quick Info")
        st.markdown("""
        - **Dataset Size**: 981 images
        - **Format**: 48x48 PNG (Grayscale)
        - **Classes**: 7 emotions
        - **Architecture**: EfficientNet-B0 (Transfer Learning)
        """)

def render_predictor_tab(predictor):
    st.markdown("<div class='glass-card glowing-border'>", unsafe_allow_html=True)
    st.markdown("### 📷 Face Emotion Inference")
    st.write("Upload an image file or take a snapshot with your webcam to classify facial expressions instantly.")
    st.markdown("</div>", unsafe_allow_html=True)
    
    input_source = st.radio("Choose Input Source:", ["Upload Image File", "Use Webcam Snap"], horizontal=True)
    
    img_to_process = None
    
    if input_source == "Upload Image File":
        uploaded_file = st.file_uploader("Upload Image (PNG, JPG, JPEG):", type=["png", "jpg", "jpeg"])
        if uploaded_file is not None:
            img_to_process = Image.open(uploaded_file)
    else:
        cam_snap = st.camera_input("Capture Photo:")
        if cam_snap is not None:
            img_to_process = Image.open(cam_snap)
            
    if img_to_process is not None:
        col1, col2 = st.columns([3, 2])
        
        with col1:
            st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
            st.markdown("#### 🖼️ Face & Emotion Visualizer")
            
            with st.spinner("Analyzing image for faces..."):
                faces, img_np = detect_faces(img_to_process)
                
            if len(faces) == 0:
                st.warning("No faces detected in the image. Try another image or adjust lighting.")
                st.image(img_to_process, use_container_width=True)
            else:
                st.info(f"Detected {len(faces)} face(s) in the frame.")
                
                # Check if model is trained
                if not predictor or not predictor.model_loaded:
                    st.error("Model weights are missing. You can only view face detection bounding boxes. Go to the 'Model Training' tab to train the model first!")
                    # Draw boxes with dummy prediction
                    predictions = [("No Model", 0.0) for _ in faces]
                    drawn_img = draw_bounding_boxes(img_np, faces, predictions)
                    st.image(drawn_img, use_container_width=True)
                else:
                    predictions = []
                    face_crops = []
                    
                    for (x, y, w, h) in faces:
                        # Extract crop
                        face_crop_np = img_np[y:y+h, x:x+w]
                        face_crop = Image.fromarray(face_crop_np)
                        face_crops.append(face_crop)
                        
                        # Predict
                        pred_label, prob_dict = predictor.predict(face_crop)
                        predictions.append((pred_label, prob_dict[pred_label]))
                        
                    drawn_img = draw_bounding_boxes(img_np, faces, predictions)
                    st.image(drawn_img, use_container_width=True)
            st.markdown("</div>", unsafe_allow_html=True)
            
        with col2:
            st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
            st.markdown("#### 📊 Analysis Results")
            
            if len(faces) > 0 and predictor and predictor.model_loaded:
                for idx, (face_crop, (label, confidence)) in enumerate(zip(face_crops, predictions)):
                    st.markdown(f"##### **Face #{idx + 1}**")
                    
                    # Display face crop and emotion details side by side
                    sc1, sc2 = st.columns([1, 3])
                    with sc1:
                        st.image(face_crop, width=80)
                    with sc2:
                        emoji = EMOJI_MAP.get(label, '❓')
                        st.markdown(f"<span style='font-size: 1.5rem; font-weight:700;'>{emoji} {label}</span>", unsafe_allow_html=True)
                        st.write(f"Confidence: **{confidence*100:.1f}%**")
                    
                    # Get complete probabilities dict
                    _, prob_dict = predictor.predict(face_crop)
                    
                    # Sort emotions by probability
                    sorted_probs = sorted(prob_dict.items(), key=lambda x: x[1], reverse=True)
                    
                    # Render progress bars for predictions
                    for emo, prob in sorted_probs:
                        st.markdown(f"""
                        <div class="label-row">
                            <span>{emo}</span>
                            <span>{prob*100:.1f}%</span>
                        </div>
                        <div class="bar-container">
                            <div class="bar-fill" style="width: {prob*100}%;"></div>
                        </div>
                        """, unsafe_allow_html=True)
                    
                    st.markdown("---")
            else:
                if len(faces) == 0:
                    st.write("Awaiting image with face(s)...")
                else:
                    st.write("Please train the model to enable emotion classification.")
            st.markdown("</div>", unsafe_allow_html=True)

def render_trainer_tab():
    st.markdown("<div class='glass-card glowing-border'>", unsafe_allow_html=True)
    st.markdown("### 📈 Model Training Dashboard")
    st.write("Fine-tune a pre-trained EfficientNet-B0 architecture on the dataset. Adjust hyperparameters, launch training, and see performance metrics in real-time.")
    st.markdown("</div>", unsafe_allow_html=True)
    
    col1, col2 = st.columns([1, 2])
    
    with col1:
        st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
        st.markdown("#### ⚙️ Hyperparameters")
        
        epochs = st.slider("Epochs", min_value=12, max_value=50, value=15)
        batch_size = st.select_slider("Batch Size", options=[8, 16, 32, 64], value=32)
        lr = st.selectbox("Learning Rate", options=[1e-4, 5e-4, 1e-3, 3e-3, 1e-2], index=2)
        
        train_btn = st.button("🚀 Start Model Training", use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)
        
    with col2:
        st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
        st.markdown("#### 📊 Live Training Metrics")
        
        if train_btn:
            status_holder = st.empty()
            progress_holder = st.progress(0)
            
            chart_container = st.empty()
            eval_container = st.empty()
            
            metrics_history = []
            
            # Epoch end callback to update Streamlit UI live!
            def on_epoch_end(epoch, train_loss, train_acc, val_loss, val_acc):
                progress = epoch / epochs
                progress_holder.progress(progress)
                status_holder.info(f"🏃 Training Epoch {epoch}/{epochs}... (Train Acc: {train_acc:.2f} | Val Acc: {val_acc:.2f})")
                
                metrics_history.append({
                    'Epoch': epoch,
                    'Train Loss': train_loss,
                    'Val Loss': val_loss,
                    'Train Accuracy': train_acc,
                    'Val Accuracy': val_acc
                })
                df = pd.DataFrame(metrics_history)
                
                # Render line charts
                with chart_container.container():
                    c1, c2 = st.columns(2)
                    with c1:
                        st.markdown("**Loss Curves**")
                        st.line_chart(df.set_index('Epoch')[['Train Loss', 'Val Loss']])
                    with c2:
                        st.markdown("**Accuracy Curves**")
                        st.line_chart(df.set_index('Epoch')[['Train Accuracy', 'Val Accuracy']])
            
            with st.spinner("Initializing Training Dataset & Model..."):
                try:
                    # Run training
                    model, history = train_model(
                        epochs=epochs,
                        lr=lr,
                        batch_size=batch_size,
                        model_save_path='emotion_model.pth',
                        on_epoch_end=on_epoch_end
                    )
                    
                    status_holder.success(f"🎉 Training Completed! Best Validation Accuracy: {max(history['val_acc'])*100:.2f}%")
                    
                    # Run evaluation
                    with st.spinner("Generating Confusion Matrix & Reports..."):
                        report, cm = evaluate_model(model)
                        
                    with eval_container.container():
                        st.markdown("---")
                        st.markdown("#### 📐 Evaluation Reports")
                        
                        col_m1, col_m2 = st.columns(2)
                        
                        with col_m1:
                            st.markdown("**Classification Report**")
                            # Format report dict as DataFrame for pretty display
                            report_df = pd.DataFrame(report).transpose()
                            st.dataframe(report_df.style.format(precision=3), use_container_width=True)
                            
                        with col_m2:
                            st.markdown("**Confusion Matrix**")
                            # Plot CM
                            fig, ax = plt.subplots(figsize=(6, 5))
                            target_names = [EMOTION_LABELS[e] for e in EMOTIONS]
                            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                                        xticklabels=target_names, yticklabels=target_names)
                            plt.ylabel('Actual Label')
                            plt.xlabel('Predicted Label')
                            plt.tight_layout()
                            st.pyplot(fig)
                            
                except Exception as e:
                    st.error(f"Error during training: {e}")
                    
        else:
            st.info("Awaiting model training execution. Click 'Start Model Training' to begin.")
        st.markdown("</div>", unsafe_allow_html=True)

def render_dataset_tab():
    st.markdown("<div class='glass-card glowing-border'>", unsafe_allow_html=True)
    st.markdown("### 📊 Dataset Explorer & Insights")
    st.write("Browse the Cohn-Kanade / CK+ formatted dataset, view class balance statistics, and explore image counts across different categories.")
    st.markdown("</div>", unsafe_allow_html=True)
    
    # Dataset statistics
    dataset_dir = 'dataset'
    if not os.path.exists(dataset_dir):
        st.error(f"Dataset directory '{dataset_dir}' not found!")
        return
        
    classes = [c for c in os.listdir(dataset_dir) if os.path.isdir(os.path.join(dataset_dir, c))]
    counts = {c: len(os.listdir(os.path.join(dataset_dir, c))) for c in classes}
    
    col1, col2 = st.columns([2, 3])
    
    with col1:
        st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
        st.markdown("#### 📈 Class Balance Chart")
        
        # Display as a dataframe
        df_counts = pd.DataFrame({
            'Emotion (Folder)': counts.keys(),
            'Emotion Label': [EMOTION_LABELS.get(k, k).capitalize() for k in counts.keys()],
            'Image Count': counts.values()
        }).sort_values(by='Image Count', ascending=False)
        
        st.dataframe(df_counts, use_container_width=True, hide_index=True)
        
        # Display bar chart
        st.bar_chart(df_counts.set_index('Emotion Label')['Image Count'])
        st.markdown("</div>", unsafe_allow_html=True)
        
    with col2:
        st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
        st.markdown("#### 🖼️ Image Gallery by Emotion")
        
        selected_class = st.selectbox("Select Emotion Class to Explore:", sorted(classes))
        
        class_dir = os.path.join(dataset_dir, selected_class)
        all_imgs = [f for f in os.listdir(class_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        
        st.write(f"Showing sample images for **{EMOTION_LABELS.get(selected_class, selected_class)}** ({len(all_imgs)} images total):")
        
        if len(all_imgs) > 0:
            # Let the user sample randomly or look at first few
            sample_num = min(15, len(all_imgs))
            sampled_fnames = np.random.choice(all_imgs, size=sample_num, replace=False)
            
            # Display in grid layout
            cols = st.columns(5)
            for i, fname in enumerate(sampled_fnames):
                col_idx = i % 5
                img_path = os.path.join(class_dir, fname)
                img = Image.open(img_path)
                with cols[col_idx]:
                    st.image(img, use_container_width=True, caption=fname)
        else:
            st.warning("No images found in this class folder.")
            
        st.markdown("</div>", unsafe_allow_html=True)

def main():
    # Hero Title Header
    st.markdown("<h1 class='hero-title'><span class='gradient-text'>Emotion Capture</span></h1>", unsafe_allow_html=True)
    st.markdown("<p class='hero-subtitle'>Real-time facial expression analysis utilizing Computer Vision and Deep Learning transfer models</p>", unsafe_allow_html=True)
    
    # Initialize Predictor
    predictor = None
    if PACKAGES_READY:
        predictor = Predictor(model_path='emotion_model.pth')
        
    render_sidebar()
    
    # Tab selection
    tab1, tab2, tab3 = st.tabs([
        "📷 Real-Time Inference",
        "📈 Model Training Dashboard",
        "📊 Dataset Explorer"
    ])
    
    with tab1:
        if PACKAGES_READY:
            render_predictor_tab(predictor)
        else:
            st.error("Cannot load predictor tab because packages are not yet available.")
            
    with tab2:
        if PACKAGES_READY:
            render_trainer_tab()
        else:
            st.error("Cannot load training tab because packages are not yet available.")
            
    with tab3:
        if PACKAGES_READY:
            render_dataset_tab()
        else:
            st.error("Cannot load dataset explorer tab because packages are not yet available.")

if __name__ == "__main__":
    main()
