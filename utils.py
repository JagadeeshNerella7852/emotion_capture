import cv2
import numpy as np
from PIL import Image

def detect_faces(image):
    """
    Detect faces in a PIL Image or numpy array.
    Returns:
        List of bounding boxes: [(x, y, w, h), ...]
        Grayscale image (numpy array) for cropping/visualization.
    """
    # Convert PIL Image to numpy array if needed
    if isinstance(image, Image.Image):
        image_np = np.array(image)
    else:
        image_np = image.copy()
        
    # Convert RGB/RGBA to BGR for OpenCV
    if len(image_np.shape) == 3:
        if image_np.shape[2] == 4:
            # RGBA to BGR
            image_bgr = cv2.cvtColor(image_np, cv2.COLOR_RGBA2BGR)
        elif image_np.shape[2] == 3:
            # RGB to BGR
            image_bgr = cv2.cvtColor(image_np, cv2.COLOR_RGB2BGR)
        elif image_np.shape[2] == 1:
            # Grayscale with channel dim (H, W, 1)
            image_bgr = cv2.cvtColor(image_np.squeeze(-1), cv2.COLOR_GRAY2BGR)
        else:
            # Fallback
            image_bgr = cv2.cvtColor(image_np, cv2.COLOR_RGB2BGR)
    else:
        # Grayscale (H, W)
        image_bgr = cv2.cvtColor(image_np, cv2.COLOR_GRAY2BGR)
        
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    
    # Load OpenCV Haar Cascade
    cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
    face_cascade = cv2.CascadeClassifier(cascade_path)
    
    # Detect faces with higher sensitivity parameters
    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.05,  # More scale steps to catch different sizes
        minNeighbors=3,    # Lenient detection to prevent missing faces
        minSize=(20, 20),  # Detect smaller faces
        flags=cv2.CASCADE_SCALE_IMAGE
    )
    
    return faces, image_np

def draw_bounding_boxes(image_np, faces, predictions_list):
    """
    Draw custom styled bounding boxes and emotion predictions on the image.
    Args:
        image_np: original RGB numpy array.
        faces: list of (x, y, w, h) bounding boxes.
        predictions_list: list of tuples (emotion_label, confidence_score) corresponding to each face.
    """
    # Copy to avoid modifying the original array
    drawn_img = image_np.copy()
    
    # Ensure it's in BGR for cv2 drawing if we want to work with cv2,
    # but we can also draw on RGB directly since it's just pixel coordinates.
    # Note: cv2 functions like rectangle work on RGB as well, just that the color tuple is (R, G, B) instead of (B, G, R).
    
    for (x, y, w, h), (label, confidence) in zip(faces, predictions_list):
        # Premium design color: neon teal/cyan for bounding box
        # RGB: (0, 255, 204)
        color = (0, 255, 204)
        
        # Bounding box thickness
        cv2.rectangle(drawn_img, (x, y), (x + w, y + h), color, 3)
        
        # Draw a beautiful glassmorphic-style text tag above or below the face
        label_text = f"{label} ({confidence * 100:.1f}%)"
        
        # Text settings
        font = cv2.FONT_HERSHEY_DUPLEX
        font_scale = max(0.5, w / 300.0)  # Scale font based on face size
        thickness = 1 if font_scale < 0.8 else 2
        
        # Get text dimensions
        (text_w, text_h), baseline = cv2.getTextSize(label_text, font, font_scale, thickness)
        
        # Determine label position (try top, fallback to bottom if too close to border)
        label_y = y - 10 if y - 10 - text_h > 0 else y + h + text_h + 10
        
        # Draw background label rectangle
        cv2.rectangle(
            drawn_img,
            (x, label_y - text_h - 6),
            (x + text_w + 10, label_y + baseline - 2),
            (20, 24, 33),  # Deep charcoal background
            -1
        )
        # Draw border for text label
        cv2.rectangle(
            drawn_img,
            (x, label_y - text_h - 6),
            (x + text_w + 10, label_y + baseline - 2),
            color,
            1
        )
        
        # Draw text
        cv2.putText(
            drawn_img,
            label_text,
            (x + 5, label_y - 2),
            font,
            font_scale,
            color,
            thickness,
            cv2.LINE_AA
        )
        
    return drawn_img
