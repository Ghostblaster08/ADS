import os
from docx import Document
from docx.shared import Inches

def build_report():
    doc = Document()
    doc.add_heading("Multimodal Autoencoder Project Report", 0)

    # Aim
    doc.add_heading("1. Aim", level=1)
    doc.add_paragraph(
        "The objective of this project is to empirically prove the robustness of Multimodal Autoencoders (MMAEs) compared to Baseline MLPs under missing modality scenarios. "
        "It aims to demonstrate that when a crucial modality (such as Text) drops out during inference, MMAEs can maintain high predictive accuracy by "
        "hallucinating the missing modality via a shared semantic latent space, whereas standard Baseline MLPs collapse."
    )

    # Theory
    doc.add_heading("2. Theory", level=1)
    doc.add_paragraph(
        "Standard multi-layer perceptron (MLP) classifiers expect all active inputs concurrently. If trained on [Audio, Text], receiving [Audio, Zeros] at runtime "
        "causes their internal matrix multipliers to plummet, destroying performance."
    )
    doc.add_paragraph(
        "Autoencoder Imputation: An MMAE solves this by independently encoding each modality into a shared semantic latent space. "
        "During training, 'Modality Dropout' destroys random modalities to prevent the network from memorizing input distributions. "
        "At inference, if the Text modality drops, the MMAE maps the surviving Audio signal through the shared manifold to dynamically impute "
        "the missing textual arrays, keeping downstream predictions intact."
    )

    # Implementation
    doc.add_heading("3. Implementation", level=1)
    doc.add_paragraph(
        "Our experiment uses a custom interactive Streamlit dashboard backed by PyTorch models."
    )
    doc.add_paragraph(
        "Dataset Engineering: We synthesize a 2000-sample surrogate multimodal dataset. It contains highly correlated 32-dimensional Audio features "
        "and 64-dimensional Text features, mapping mathematically to a 16-dimensional emotional semantic base."
    )
    doc.add_paragraph(
        "Model Architectures: Two primary networks are trained simultaneously: a BaselineMLP and a MultimodalAE. "
        "The MultimodalAE employs discrete sequential encoding pathways that converge into an intermediate fusion bottleneck (tanh activated) "
        "which serves as the shared latent space, while minimizing Mean Squared Error against reconstructions and Categorical Cross Entropy for classification."
    )

    # Screenshots
    doc.add_heading("4. Screenshots of the Project", level=1)
    
    script_dir = os.path.dirname(__file__)
    
    # 4.1 Theory screen
    theory_path = os.path.join(script_dir, "shot_theory.png")
    if os.path.exists(theory_path):
        doc.add_heading("4.1. General Theory and Overview Interface", level=2)
        doc.add_picture(theory_path, width=Inches(6.0))
        
    # 4.2 Training screen
    train_path = os.path.join(script_dir, "shot_training.png")
    if os.path.exists(train_path):
        doc.add_heading("4.2. Live Dual Training Pipeline", level=2)
        doc.add_picture(train_path, width=Inches(6.0))

    # 4.3 Evaluation screen
    eval_path = os.path.join(script_dir, "shot_evaluation.png")
    if os.path.exists(eval_path):
        doc.add_heading("4.3. Inference and Signal Hallucination Evaluator", level=2)
        doc.add_picture(eval_path, width=Inches(6.0))

    # Limitations
    doc.add_heading("5. Limitations Found", level=1)
    doc.add_paragraph(
        "1. Synthetic/Surrogate Dataset: The project relies strictly on normally distributed synthetic features engineered through simulated signal offsets, rather than extracting complexities from real-world multimodal datasets."
    )
    doc.add_paragraph(
        "2. Simplified Architecture Depth: The implementation utilizes basic sequential Multi-Layer Perceptrons (MLPs). True audio waveforms and natural language token inputs typically necessitate advanced sequential computing layers (LSTMs or Transformers)."
    )
    doc.add_paragraph(
        "3. Complete Missing Settings vs Partial Modality: The current mechanism zeroes out the entire input sequence for a dropped modality, bypassing 'partial destruction' (where only certain frames or words drop out) which is more common in production environments."
    )

    # Rectifications
    doc.add_heading("6. Rectifications", level=1)
    doc.add_paragraph(
        "1. Adopt Real-World Benchmarks: Transition data pipelines to genuine benchmark setups like IEMOCAP or CMU-MOSEI to validate Autoencoder robustness against authentic noisy speech tokens."
    )
    doc.add_paragraph(
        "2. Architecture Upgrade: Replace the superficial Dense encoders with parallel recurrent structures (e.g., LSTMs over frame-level embeddings) or Attention-based multi-head Transformer encoders."
    )
    doc.add_paragraph(
        "3. Fusion Strategies: Move from deterministic Tanh-layer intermediate concatenations towards cross-modal attention mechanisms that can better localize missing correlations at a temporal granularity."
    )

    save_path = os.path.join(script_dir, "Project_Report.docx")
    doc.save(save_path)
    print("Report generated successfully at:", save_path)

if __name__ == "__main__":
    build_report()
