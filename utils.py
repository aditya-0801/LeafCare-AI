"""Shared helpers: image preprocessing, prediction, class-name formatting, treatment tips."""
import json
import re
from pathlib import Path

import numpy as np
from PIL import Image

IMG_SIZE = (224, 224)
MODEL_DIR = Path(__file__).parent / "models"
MODEL_PATH = MODEL_DIR / "plant_model.keras"
CLASS_NAMES_PATH = MODEL_DIR / "class_names.json"

# Keyword -> (disease type, basic advice). The first keyword found in the class name wins,
# so more specific keywords are listed first. Advice is general guidance only.
_GENERAL_CARE = (
    "Remove and bin badly infected leaves (do not compost them), avoid watering the leaves, "
    "give plants room for airflow, and keep tools clean."
)
TIPS = [
    ("healthy", ("Healthy", "The leaf looks healthy. Keep up regular watering, balanced feeding and routine checks.")),
    ("late_blight", ("Fungal-like (oomycete)", "Spreads fast in cool, wet weather. Remove infected plants/leaves quickly, avoid overhead watering and improve airflow. Ask your local agriculture office which protective spray is approved for your area.")),
    ("early_blight", ("Fungal", "Remove lower infected leaves, mulch the soil to stop splashing, rotate crops next season, and water at the base. A suitable fungicide can help if it keeps spreading; check with your local agriculture office.")),
    ("powdery_mildew", ("Fungal", "Improve airflow and sunlight, avoid crowding, remove badly affected leaves. Sulphur-based or other approved products may help; confirm locally.")),
    ("bacterial_spot", ("Bacterial", "Avoid working with wet plants, remove infected leaves, use clean seed/seedlings and rotate crops. Copper-based sprays are often suggested; confirm locally.")),
    ("leaf_mold", ("Fungal", "Lower humidity, increase ventilation (especially in greenhouses), remove affected leaves and avoid wetting foliage.")),
    ("septoria", ("Fungal", "Remove infected lower leaves, mulch, avoid overhead watering and rotate crops. Fungicide may be needed if it spreads.")),
    ("spider_mites", ("Pest (mites)", "Rinse leaves with a strong stream of water, encourage natural predators and consider neem/soap sprays. Check the underside of leaves regularly.")),
    ("target_spot", ("Fungal", "Remove infected leaves, improve airflow, avoid overhead watering and rotate crops.")),
    ("yellow_leaf_curl", ("Viral (spread by whiteflies)", "No cure once infected. Remove infected plants, control whiteflies (yellow sticky traps, netting) and use resistant varieties next time.")),
    ("mosaic", ("Viral", "No cure once infected. Remove infected plants, wash hands/tools, control insects that spread it and use certified disease-free seed.")),
    ("haunglongbing", ("Bacterial (citrus greening)", "No cure. Report to your local agriculture office, remove infected trees as advised and control psyllid insects.")),
    ("citrus_greening", ("Bacterial (citrus greening)", "No cure. Report to your local agriculture office and control psyllid insects.")),
    ("black_rot", ("Fungal", "Remove infected leaves/fruit and mummified fruit, prune for airflow and keep the area clean. Fungicide may be needed; confirm locally.")),
    ("esca", ("Fungal (wood disease)", "Prune out and destroy infected wood in dry weather and disinfect pruning tools. There is no full cure, so ask a local expert.")),
    ("isariopsis", ("Fungal", "Remove infected leaves, improve airflow and avoid overhead watering.")),
    ("leaf_blight", ("Fungal", "Remove infected leaves, improve airflow and avoid overhead watering.")),
    ("leaf_scorch", ("Fungal", "Remove infected leaves, avoid overhead watering and give plants space. Replace old plants if it keeps returning.")),
    ("cedar_apple_rust", ("Fungal", "Remove nearby juniper/cedar hosts if possible, remove infected leaves and use resistant varieties.")),
    ("rust", ("Fungal", "Remove infected leaves early, avoid dense planting and use resistant varieties. Fungicide may help if it spreads; confirm locally.")),
    ("scab", ("Fungal", "Rake up and destroy fallen leaves, prune for airflow and avoid wetting the leaves.")),
    ("cercospora", ("Fungal", "Rotate crops, bury or remove crop residue, and avoid overhead watering.")),
    ("northern_leaf_blight", ("Fungal", "Use resistant varieties, rotate crops and manage crop residue.")),
    ("gray_leaf_spot", ("Fungal", "Rotate crops, manage residue and use resistant varieties.")),
]
DEFAULT_TIP = ("Unknown", "Isolate the plant, remove badly affected leaves and show the plant to your local agriculture office for a confirmed diagnosis.")
DISCLAIMER = (
    "This tool gives a quick AI estimate from a photo, not a confirmed diagnosis. "
    "Please confirm with a local agriculture expert before spraying anything."
)


def load_class_names(path=CLASS_NAMES_PATH):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def pretty_name(class_name: str):
    """'Tomato___Early_blight' -> ('Tomato', 'Early blight')."""
    crop, _, disease = class_name.partition("___")
    clean = lambda s: re.sub(r"\s+", " ", s.replace("_", " ")).strip()
    return clean(crop), clean(disease) or "Unknown"


def get_tip(class_name: str):
    key = class_name.lower()
    for keyword, tip in TIPS:
        if keyword in key:
            return tip
    return DEFAULT_TIP


def preprocess_image(image: Image.Image) -> np.ndarray:
    """PIL image -> float32 array of shape (1, 224, 224, 3), values 0-255.
    The model rescales to [-1, 1] internally, so no extra scaling is needed here."""
    image = image.convert("RGB").resize(IMG_SIZE)
    return np.expand_dims(np.asarray(image, dtype="float32"), axis=0)


def predict(model, image: Image.Image, class_names, top_k=3):
    """Return a list of (class_name, probability) sorted from most to least likely."""
    probs = model.predict(preprocess_image(image), verbose=0)[0]
    order = np.argsort(probs)[::-1][:top_k]
    return [(class_names[i], float(probs[i])) for i in order]
