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
        Tuple of (risk_percentage, risk_category, advice, factors_text)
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
    
    # Create feature vector
    features = {
        'HighBP': high_bp,
        'HighChol': high_chol,
        'CholCheck': 1,
        'BMI': bmi,
        'Smoker': smoker,
        'Stroke': 0,
        'HeartDiseaseorAttack': 0,
        'PhysActivity': phys_activity,
        'Fruits': fruits,
        'Veggies': veggies,
        'HvyAlcoholConsump': alcohol,
        'AnyHealthcare': healthcare,
        'NoDocbcCost': 0,
        'GenHlth': general_health,
        'MentHlth': 0,
        'PhysHlth': 0,
        'DiffWalk': 0,
        'Sex': sex,
        'Age': age,
        'Education': 4,
        'Income': 5,
        'family_history_binary': family_history_binary,
        'family_member_encoded': family_member_encoded,
        'activity_level_granular': activity_level_granular
    }
    
    X = np.array([[features[feat] for feat in feature_order]], dtype=np.float32)
    
    # Predict
    with torch.no_grad():
        X_tensor = torch.FloatTensor(X)
        prob, attention_weights = model(X_tensor)
        risk_prob = float(prob.item())
    
    risk_pct = risk_prob * 100
    risk_percentage = f"{risk_pct:.1f}%"
    
    # Risk category
    if risk_prob < 0.3:
        risk_category = "🟢 LOW RISK - Excellent! Keep up healthy habits."
        advice = "Your diabetes risk appears low. Continue with balanced diet, regular exercise, and annual checkups."
    elif risk_prob < 0.6:
        risk_category = "🟡 MODERATE RISK - Some caution needed."
        advice = "You have moderate risk. Focus on weight management, increase physical activity, and monitor blood sugar levels regularly."
    else:
        risk_category = "🔴 HIGH RISK - Consult healthcare provider."
        advice = "Your risk is elevated. Please consult a healthcare professional immediately. Early intervention can prevent diabetes development."
    
    # Top contributing factors
    attention_np = attention_weights.squeeze().numpy()
    top_indices = np.argsort(attention_np)[-5:][::-1]
    top_factors_list = [f"{i+1}. {feature_order[idx]}" for i, idx in enumerate(top_indices)]
    top_factors_text = "\n".join(top_factors_list)
    
    # Personalized recommendations
    tips = []
    if bmi >= 30:
        tips.append("Weight Loss: Target 5-10% reduction through diet & exercise")
    if not phys_activity:
        tips.append("Activity: Aim for 150 min/week of moderate exercise")
    if not fruits:
        tips.append("Nutrition: Add fruits daily for fiber & antioxidants")
    if not veggies:
        tips.append("Nutrition: Increase vegetable intake, aim for 5 servings/day")
    if smoker:
        tips.append("Smoking: Quit smoking—greatly reduces diabetes risk")
    if high_bp:
        tips.append("Blood Pressure: Monitor weekly, aim for <130/80 mmHg")
    if general_health >= 4:
        tips.append("Health: Schedule regular medical checkups")
    if family_history_binary:
        tips.append("Screening: Annual diabetes screening due to family history")
    
    if not tips:
        tips = ["Maintain current healthy lifestyle", "Schedule annual preventive checkups"]
    
    recommendations = "\n".join([f"• {tip}" for tip in tips[:5]])
    
    return risk_percentage, risk_category, advice, top_factors_text, recommendations


def create_interface():
    """Create Gradio interface."""
    load_model_and_preprocessing()
    
    with gr.Blocks(title="Diabetes Risk Prediction") as demo:
        gr.Markdown("# 🏥 Diabetes Risk Prediction")
        gr.Markdown("**AI-powered assessment** | Trained on 70,000+ CDC health records | ROC-AUC: 0.845")
        
        with gr.Row():
            with gr.Column(scale=1):
                gr.Markdown("### Enter Health Information")
                
                with gr.Group():
                    gr.Markdown("**Demographics**")
                    age = gr.Slider(1, 13, value=7, step=1, label="Age Category")
                    sex = gr.Radio([0, 1], value=0, label="Sex (0=Female, 1=Male)")
                    bmi = gr.Slider(10, 60, value=25, step=0.5, label="BMI")
                    general_health = gr.Slider(1, 5, value=3, step=1, label="General Health (1=Excellent, 5=Poor)")
                
                with gr.Group():
                    gr.Markdown("**Medical Conditions**")
                    high_bp = gr.Checkbox(label="High Blood Pressure")
                    high_chol = gr.Checkbox(label="High Cholesterol")
                    smoker = gr.Checkbox(label="Smoker")
                    healthcare = gr.Checkbox(value=True, label="Have Healthcare Coverage")
                
                with gr.Group():
                    gr.Markdown("**Family & Lifestyle**")
                    family_member = gr.Dropdown(
                        choices=["None", "Mother only", "Father only", "Sibling(s) only", 
                                "Both Parents", "Parent(s) + Sibling(s)", "Multiple Generations"],
                        value="None",
                        label="Diabetes in Family"
                    )
                    activity_level = gr.Dropdown(
                        choices=["Sedentary (no exercise)", "Light (1-2 days/week)", 
                                "Moderate (3-4 days/week)", "Active (5-6 days/week)", 
                                "Very Active (daily intense exercise)"],
                        value="Moderate (3-4 days/week)",
                        label="Physical Activity Level"
                    )
                    phys_activity = gr.Checkbox(value=True, label="Active in Past 30 Days")
                    fruits = gr.Checkbox(value=True, label="Eat Fruits Daily")
                    veggies = gr.Checkbox(value=True, label="Eat Vegetables Daily")
                    alcohol = gr.Checkbox(label="Heavy Alcohol Use")
                
                gr.Markdown("---")
                gr.Markdown("**Quick Examples:**")
                sample_selector = gr.Dropdown(
                    list(SAMPLE_PROFILES.keys()),
                    value="Wellness Advocate",
                    label="Load sample profile"
                )
                sample_btn = gr.Button("📋 Load Profile", variant="secondary", size="sm")
                predict_btn = gr.Button("🔍 Predict Risk", variant="primary", size="lg")
            
            with gr.Column(scale=1):
                gr.Markdown("### Your Results")
                risk_output = gr.Textbox(label="Risk Probability", interactive=False)
                category_output = gr.Textbox(label="Risk Level", interactive=False)
                advice_output = gr.Textbox(label="Recommendation", interactive=False, lines=3)
                factors_output = gr.Textbox(label="Top 5 Risk Factors", interactive=False, lines=4)
                recommendations_output = gr.Textbox(label="Action Items", interactive=False, lines=4)
        
        gr.Markdown("---")
        with gr.Accordion("About This Tool", open=False):
            gr.Markdown(
                "• **Model**: Attention-Enhanced Deep Neural Network\n"
                "• **Data**: 70,692 CDC BRFSS records\n"
                "• **Performance**: 0.845 ROC-AUC\n"
                "• **Output**: Risk probability + top factors\n"
                "• **Disclaimer**: Educational use only. Not a medical diagnosis."
            )
        
        sample_btn.click(
            fn=load_sample_profile,
            inputs=[sample_selector],
            outputs=[age, sex, bmi, general_health, high_bp, high_chol, smoker, healthcare,
                    family_member, activity_level, phys_activity, fruits, veggies, alcohol]
        )

        predict_btn.click(
            fn=predict_diabetes_risk,
            inputs=[age, sex, bmi, general_health, high_bp, high_chol, smoker, phys_activity,
                   fruits, veggies, alcohol, healthcare, family_member, activity_level],
            outputs=[risk_output, category_output, advice_output, factors_output, recommendations_output]
        )
    
    return demo


if __name__ == "__main__":
    demo = create_interface()
    demo.launch(share=False)
