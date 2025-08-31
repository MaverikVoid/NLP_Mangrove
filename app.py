import gradio as gr
from transformers import pipeline
import torch

# Load your model
classifier = pipeline(
    "text-classification",
    model="./nlp_model_deforestation",  # Path to your model files
    device=0 if torch.cuda.is_available() else -1
)

# Define class names (update with your actual classes)
class_names = ["Deforestation Report", "Healthy Mangrove", "Irrelevant Content"]

def predict_text(text):
    """Make prediction and return formatted results"""
    try:
        result = classifier(text)[0]
        label_index = int(result['label'].split('_')[-1])
        
        return {
            "prediction": class_names[label_index],
            "confidence": f"{result['score']:.2%}",
            "is_alert": label_index == 0  # True if deforestation
        }
    except Exception as e:
        return {"error": str(e)}

# Create Gradio interface
def create_interface():
    with gr.Blocks(title="Mangrove Deforestation Detector") as demo:
        gr.Markdown("# 🌿 Mangrove Deforestation Detection AI")
        gr.Markdown("Enter text to detect deforestation reports")
        
        with gr.Row():
            text_input = gr.Textbox(
                label="Enter text", 
                placeholder="e.g., 'Illegal logging in mangrove area'",
                lines=3
            )
        
        with gr.Row():
            predict_btn = gr.Button("Analyze Text", variant="primary")
        
        with gr.Row():
            output = gr.JSON(label="Analysis Results")
        
        # Examples
        gr.Examples(
            examples=[
                ["Illegal cutting of mangrove trees observed"],
                ["Healthy mangrove forest with diverse wildlife"],
                ["Weather forecast for coastal areas"]
            ],
            inputs=text_input
        )
        
        predict_btn.click(
            fn=predict_text,
            inputs=text_input,
            outputs=output
        )
    
    return demo

# Launch the app
if __name__ == "__main__":
    demo = create_interface()
    demo.launch(server_name="0.0.0.0", server_port=7860)