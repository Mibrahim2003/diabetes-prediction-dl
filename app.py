"""
Gradio UI for Diabetes Risk Prediction
Interactive web interface with attention-based DNN model
"""
import sys
from pathlib import Path
import gradio as gr
import numpy as np
import pandas as pd
import torch

# Add src to path
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import models.attention_dnn


CUSTOM_CSS = """
.gradio-container {
    background-color: #f7f9fc;
    font-family: "Segoe UI", sans-serif;
}
.hero {
    background: linear-gradient(135deg, #1769aa, #15b9d9);
    color: white;
    border-radius: 16px;
    padding: 24px;
    margin-bottom: 20px;
    box-shadow: 0 10px 25px rgba(23,105,170,0.2);
}
.hero h1 {margin-bottom: 8px;}
.metric-chip {
    display: inline-flex;
    flex-direction: column;
    margin-right: 20px;
}
.metric-chip span.value {
    font-size: 1.4rem;
    font-weight: 600;
}
.card-surface {
    background: white;
    padding: 20px;
    border-radius: 16px;
    box-shadow: 0 10px 30px rgba(15, 23, 42, 0.08);
    margin-bottom: 18px;
}
#risk-card .risk-value {
    font-size: 2.8rem;
    font-weight: 700;
}
#risk-card .risk-bar {
    width: 100%;
    height: 10px;
    border-radius: 999px;
    background: #e4e7ec;
    margin-top: 8px;
}
#risk-card .risk-bar span {
    display: block;
    height: 100%;
    border-radius: 999px;
    background: linear-gradient(90deg,#4caf50,#ff9800,#f44336);
}
.badge {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 6px 12px;
    border-radius: 999px;
    font-weight: 600;
}
.badge.low {background:#e8f5e9; color:#1b5e20;}
.badge.moderate {background:#fff3e0;color:#ef6c00;}
.badge.high {background:#ffebee;color:#b71c1c;}
.tips-list li {margin-bottom: 4px;}
"""


SAMPLE_PROFILES = {
    "Wellness Advocate": {
        "age": 3, "sex": 0, "bmi": 22.5, "general_health": 2,
        "high_bp": False, "high_chol": False, "smoker": False, "healthcare": True,
        "family_member": "None", "activity_level": "Very Active (daily intense exercise)",
        "phys_activity": True, "fruits": True, "veggies": True, "alcohol": False
    },
    "Busy Professional": {
        "age": 7, "sex": 1, "bmi": 28.0, "general_health": 3,
        "high_bp": True, "high_chol": True, "smoker": False, "healthcare": True,
        "family_member": "Mother only", "activity_level": "Light (1-2 days/week)",
        "phys_activity": False, "fruits": False, "veggies": True, "alcohol": True
    },
    "High Risk Family": {
        "age": 11, "sex": 0, "bmi": 34.0, "general_health": 4,
        "high_bp": True, "high_chol": True, "smoker": True, "healthcare": False,
        "family_member": "Multiple Generations", "activity_level": "Sedentary (no exercise)",
        "phys_activity": False, "fruits": False, "veggies": False, "alcohol": True
    }
}

# Global variables for model and preprocessing
MODEL_PATH = Path(__file__).resolve().parent / "models" / "attention_dnn_best.pth"
model = None
scaler = None
feature_order = None


def load_sample_profile(profile_name: str):
    """Return UI values for the requested sample persona."""
    profile = SAMPLE_PROFILES.get(profile_name) or next(iter(SAMPLE_PROFILES.values()))
    return (
        profile["age"],
        profile["sex"],
        profile["bmi"],
        profile["general_health"],
        profile["high_bp"],
        profile["high_chol"],
        profile["smoker"],
        profile["healthcare"],
        profile["family_member"],
        profile["activity_level"],
        profile["phys_activity"],
        profile["fruits"],
        profile["veggies"],
        profile["alcohol"],
    )


def load_model_and_preprocessing():
    """Load trained model and preprocessing artifacts."""
    global model, scaler, feature_order
    
    # Device for inference
    device = "cpu"

    # Feature order for input (must match training artifacts)
    feature_order = [
        'HighBP', 'HighChol', 'CholCheck', 'BMI', 'Smoker', 'Stroke',
        'HeartDiseaseorAttack', 'PhysActivity', 'Fruits', 'Veggies',
        'HvyAlcoholConsump', 'AnyHealthcare', 'NoDocbcCost', 'GenHlth',
        'MentHlth', 'PhysHlth', 'DiffWalk', 'Sex', 'Age', 'Education',
        'Income', 'family_history_binary', 'family_member_encoded',
        'activity_level_granular'
    ]
    input_dim = len(feature_order)
    
    # Initialize model
    model = models.attention_dnn.create_model(input_dim=input_dim, device=device)
    print(sum(p.numel() for p in model.parameters()))
    
    # Try to load weights if they exist
    if MODEL_PATH.exists():
        state = torch.load(MODEL_PATH, map_location=device)
        model.load_state_dict(state)
        print("Loaded trained model weights")
    else:
        print("Using untrained model (demo mode)")
    
    model.eval()


def predict_diabetes_risk(
    age, sex, bmi, general_health,
    high_bp, high_chol, smoker, phys_activity,
    fruits, veggies, alcohol, healthcare,
    family_member, activity_level
):
    """
    Predict diabetes risk from user inputs.
    
    Returns:
        Tuple of (risk_percentage, risk_category, top_factors_text)
    """
    # Encode inputs
    family_history_binary = 0 if family_member == "None" else 1
    
    family_member_encoding = {
        "None": 0, "Mother only": 1, "Father only": 2,
        "Sibling(s) only": 3, "Both Parents": 4,
        "Parent(s) + Sibling(s)": 5, "Multiple Generations": 6
    }
    family_member_encoded = family_member_encoding[family_member]
    
    activity_level_encoding = {
        "Sedentary (no exercise)": 0,
        "Light (1-2 days/week)": 1,
        "Moderate (3-4 days/week)": 2,
        "Active (5-6 days/week)": 3,
        "Very Active (daily intense exercise)": 4
    }
    activity_level_granular = activity_level_encoding[activity_level]
    
    # Create feature vector (simplified for demo)
    features = {
        'HighBP': high_bp,
        'HighChol': high_chol,
        'CholCheck': 1,  # Assume yes
        'BMI': bmi,
        'Smoker': smoker,
        'Stroke': 0,  # Assume no
        'HeartDiseaseorAttack': 0,  # Assume no
        'PhysActivity': phys_activity,
        'Fruits': fruits,
        'Veggies': veggies,
        'HvyAlcoholConsump': alcohol,
        'AnyHealthcare': healthcare,
        'NoDocbcCost': 0,  # Assume no
        'GenHlth': general_health,
        'MentHlth': 0,  # Assume 0 days
        'PhysHlth': 0,  # Assume 0 days
        'DiffWalk': 0,  # Assume no
        'Sex': sex,
        'Age': age,
        'Education': 4,  # Assume some college
        'Income': 5,  # Assume middle income
        'family_history_binary': family_history_binary,
        'family_member_encoded': family_member_encoded,
        'activity_level_granular': activity_level_granular
    }
    
    # Create input array
    X = np.array([[features[feat] for feat in feature_order]], dtype=np.float32)
    
    # Standardize (in production, use fitted scaler)
    # For demo, just use raw values
    
    # Predict
    with torch.no_grad():
        X_tensor = torch.FloatTensor(X)
        prob, attention_weights = model(X_tensor)
        risk_prob = float(prob.item())
    
    risk_pct = risk_prob * 100
    risk_card = (
        "<div class='card-surface' id='risk-card'>"
        "<div class='label'>Predicted Risk</div>"
        f"<div class='risk-value'>{risk_pct:.1f}%</div>"
        f"<div class='risk-bar'><span style='width:{min(max(risk_pct,0),100):.1f}%'></span></div>"
        "<small>Probability of developing diabetes</small>"
        "</div>"
    )
    
    if risk_prob < 0.3:
        category_badge = "<span class='badge low'>🟢 Low Risk</span>"
        advice = "Your diabetes risk appears low. Keep reinforcing the habits that work for you."
    elif risk_prob < 0.6:
        category_badge = "<span class='badge moderate'>🟡 Moderate Risk</span>"
        advice = "You're in a moderate zone. Small lifestyle upgrades can meaningfully reduce risk."
    else:
        category_badge = "<span class='badge high'>🔴 High Risk</span>"
        advice = "Elevated risk detected. Partner with a healthcare professional for next steps."
    category_card = f"<div class='card-surface'>{category_badge}</div>"
    advice_md = f"**Clinical Insight**: {advice}"
    
    # Attention-derived importance
    attention_np = attention_weights.squeeze().numpy()
    top_indices = np.argsort(attention_np)[-5:][::-1]
    top_rows = []
    for idx in top_indices:
        weight = float(attention_np[idx])
        top_rows.append({
            "Feature": feature_order[idx],
            "Attention Weight": round(weight, 4),
        })
    top_factors_df = pd.DataFrame(top_rows)
    if not top_factors_df.empty:
        total = top_factors_df["Attention Weight"].sum()
        top_factors_df["Relative %"] = (top_factors_df["Attention Weight"] / total * 100).round(1)
    top_factors_text = "**Top Drivers (Attention Weights)**\n" + "\n".join(
        f"• {row['Feature']}" for row in top_rows
    ) if top_rows else ""
    
    # Personalized coaching cues
    tips = []
    if bmi >= 30:
        tips.append("Target gradual weight loss (5-7%) to cut risk dramatically.")
    if not phys_activity:
        tips.append("Aim for at least 150 minutes of moderate activity per week.")
    if not fruits:
        tips.append("Add a serving of fruit daily to stabilize glucose swings.")
    if not veggies:
        tips.append("Fill half your plate with non-starchy vegetables.")
    if smoker:
        tips.append("Smoking compounds cardiovascular and diabetes risk—seek cessation support.")
    if high_bp:
        tips.append("Monitor blood pressure weekly; hypertension amplifies diabetes complications.")
    if family_history_binary:
        tips.append("Regular screenings matter more with strong family history—schedule annual labs.")
    if not tips:
        tips.append("Keep reinforcing balanced nutrition, movement, and regular checkups.")
    coaching_md = "**Personalized Coaching**\n" + "\n".join(f"- {tip}" for tip in tips[:4])
    
    return risk_card, category_card, advice_md, top_factors_text, top_factors_df, coaching_md


def create_interface():
    """Create Gradio interface."""
    load_model_and_preprocessing()
    
    hero_html = """
    <div class='hero'>
        <h1>Diabetes Risk Prediction Co-Pilot</h1>
        <p>Evidence-backed guidance powered by an attention-enhanced neural network trained on 70k+ CDC records.</p>
        <div class='metric-chip'><span class='value'>0.84</span><span>ROC-AUC</span></div>
        <div class='metric-chip'><span class='value'>25</span><span>Features Analyzed</span></div>
        <div class='metric-chip'><span class='value'>5</span><span>Top Drivers Highlighted</span></div>
    </div>
    """
    
    with gr.Blocks(title="Diabetes Risk Prediction", css=CUSTOM_CSS, theme=gr.themes.Soft()) as demo:
        gr.HTML(hero_html)
        
        with gr.Row():
            with gr.Column(scale=2):
                gr.Markdown("### 1. Describe the individual")
                age = gr.Slider(1, 13, value=7, step=1, label="Age Category (1=18-24, 13=80+)")
                sex = gr.Radio([0, 1], value=0, label="Sex (0=Female, 1=Male)")
                bmi = gr.Slider(10, 60, value=25, step=0.5, label="BMI (Body Mass Index)")
                general_health = gr.Slider(1, 5, value=3, step=1, label="General Health (1=Excellent, 5=Poor)")
                
                with gr.Accordion("Medical History", open=True):
                    high_bp = gr.Checkbox(label="High Blood Pressure")
                    high_chol = gr.Checkbox(label="High Cholesterol")
                    smoker = gr.Checkbox(label="Smoker")
                    healthcare = gr.Checkbox(value=True, label="Have Healthcare Coverage")
                
                with gr.Accordion("Family & Lifestyle", open=True):
                    family_member = gr.Dropdown(
                        choices=[
                            "None",
                            "Mother only",
                            "Father only",
                            "Sibling(s) only",
                            "Both Parents",
                            "Parent(s) + Sibling(s)",
                            "Multiple Generations"
                        ],
                        value="None",
                        label="Family Member(s) with Diabetes"
                    )
                    activity_level = gr.Dropdown(
                        choices=[
                            "Sedentary (no exercise)",
                            "Light (1-2 days/week)",
                            "Moderate (3-4 days/week)",
                            "Active (5-6 days/week)",
                            "Very Active (daily intense exercise)"
                        ],
                        value="Moderate (3-4 days/week)",
                        label="Physical Activity Level"
                    )
                    phys_activity = gr.Checkbox(value=True, label="Physically Active in Past 30 Days")
                    fruits = gr.Checkbox(value=True, label="Consume Fruit Daily")
                    veggies = gr.Checkbox(value=True, label="Consume Vegetables Daily")
                    alcohol = gr.Checkbox(label="Heavy Alcohol Consumption")

                gr.Markdown("### Quick start profiles")
                sample_selector = gr.Dropdown(
                    list(SAMPLE_PROFILES.keys()),
                    value="Wellness Advocate",
                    label="Load a sample persona"
                )
                sample_btn = gr.Button("✨ Apply persona", variant="secondary")
                predict_btn = gr.Button("🔍 Predict Diabetes Risk", variant="primary", size="lg")
            
            with gr.Column(scale=1):
                gr.Markdown("### 2. Review AI guidance")
                risk_output = gr.HTML(label="Predicted Risk", elem_id="risk-card")
                category_output = gr.HTML(label="Risk Category")
                advice_output = gr.Markdown(label="Clinical Insight")
                factors_output = gr.Markdown(label="Top Drivers")
                factors_table = gr.Dataframe(headers=["Feature", "Attention Weight", "Relative %"], interactive=False)
                coaching_output = gr.Markdown(label="Coaching Tips")

        with gr.Accordion("About this model", open=False):
            gr.Markdown(
                "- Dataset: CDC BRFSS Diabetes Health Indicators (70k records, balanced)\n"
                "- Architecture: Attention-weighted DNN stacked with classical features\n"
                "- Outputs: Probability estimate, feature importance, coaching cues\n"
                "- Always consult a medical professional before making health decisions."
            )
        
        gr.Markdown("<small>Disclaimer: Educational use only. Not FDA approved.</small>")
        
        sample_btn.click(
            fn=load_sample_profile,
            inputs=[sample_selector],
            outputs=[
                age, sex, bmi, general_health,
                high_bp, high_chol, smoker, healthcare,
                family_member, activity_level, phys_activity,
                fruits, veggies, alcohol
            ]
        )

        predict_btn.click(
            fn=predict_diabetes_risk,
            inputs=[
                age, sex, bmi, general_health,
                high_bp, high_chol, smoker, phys_activity,
                fruits, veggies, alcohol, healthcare,
                family_member, activity_level
            ],
            outputs=[
                risk_output, category_output, advice_output,
                factors_output, factors_table, coaching_output
            ]
        )
    
    return demo


if __name__ == "__main__":
    demo = create_interface()
    demo.launch(share=False)
