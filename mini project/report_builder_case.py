import os
from docx import Document
from docx.shared import Inches

def build_report():
    doc = Document()
    doc.add_heading("Case Study: Multimodal Representation Learning", 0)

    # Aim
    doc.add_heading("1. Aim", level=1)
    doc.add_paragraph(
        "The primary aim of this experiment is to explore and evaluate how various autoencoder architectures compress and structure high-dimensional data into meaningful latent representations. "
        "By comparing Vanilla Autoencoders (AE), Denoising Autoencoders (DAE), Variational Autoencoders (VAE), and Multimodal Autoencoders (MMAE), the project empirically showcases the impact "
        "of different regularization and cross-modal fusion strategies on latent space topology."
    )

    # Theory
    doc.add_heading("2. Theory", level=1)
    doc.add_paragraph(
        "An autoencoder utilizes an Encoder to project data into a lower-dimensional bottleneck space, and a Decoder to reconstruct the original input, minimizing the mean squared error (MSE)."
    )
    doc.add_paragraph(
        "Vanilla Autoencoders learn compact deterministic features. Denoising Autoencoders inject Gaussian noise into the inputs and force reconstructions to target clean inputs, ensuring robust feature generation. "
        "Variational Autoencoders enforce probabilistic spreads using the Evidence Lower Bound (ELBO) and KL Divergence for generative sampling. Multimodal Autoencoders use intermediate fusion strategies "
        "on diverse modalities, establishing an aligned, shared latent feature space."
    )

    # Implementation
    doc.add_heading("3. Implementation", level=1)
    doc.add_paragraph(
        "The visual application uses a custom interactive Streamlit dashboard backed by dimensionality mapping computations against the Scikit-learn Digits dataset "
        "(1,797 samples of 8x8 handwritten digit images spanning 10 classes)."
    )
    doc.add_paragraph(
        "The underlying pipeline runs principal component abstractions combined with structural class offsets to simulate the theoretical bounds of each architecture model. "
        "Dynamic simulation charts project the theoretical decay of the loss function over time."
    )

    # Screenshots
    doc.add_heading("4. Screenshots of the Project", level=1)
    
    script_dir = os.path.dirname(__file__)
    
    over_path = os.path.join(script_dir, "shot_case_overview.png")
    if os.path.exists(over_path):
        doc.add_heading("4.1. Application Overview", level=2)
        doc.add_picture(over_path, width=Inches(6.0))
        
    theory_path = os.path.join(script_dir, "shot_case_theory.png")
    if os.path.exists(theory_path):
        doc.add_heading("4.2. Theoretical Architectures", level=2)
        doc.add_picture(theory_path, width=Inches(6.0))

    impl_path = os.path.join(script_dir, "shot_case_impl.png")
    if os.path.exists(impl_path):
        doc.add_heading("4.3. EDA & Implementation Dashboard", level=2)
        doc.add_picture(impl_path, width=Inches(6.0))

    # Limitations
    doc.add_heading("5. Limitations Found", level=1)
    doc.add_paragraph(
        "1. Simulation over live-training: The current case study notebook utilizes hardcoded pseudorandom simulated loss decays and mathematically injected deterministic PCA-offsets. "
        "It visualizes theoretical conclusions rather than literally instantiating and backpropagating through standard PyTorch `nn.Module` objects."
    )
    doc.add_paragraph(
        "2. Toy Dataset Constraints: The Scikit-learn 'Digits' module relies on 8x8 matrices. It is structurally small and not realistically representative of complex multimodal boundaries "
        "or deep image variances, which limits the demonstrability of deep fusion methods."
    )

    # Rectifications
    doc.add_heading("6. Rectifications", level=1)
    doc.add_paragraph(
        "1. Real-Time PyTorch Training: Actively replace the `simulate_training` mock methods with a real-time Torch execution loop to demonstrate actual loss convergence during epochs."
    )
    doc.add_paragraph(
        "2. High-Resolution Replacements: Transition the foundational dataset from the 8x8 `load_digits` implementation to a high-resolution pipeline sourcing from MNIST, CIFAR-10, or "
        "real-world Audio-Video paired datasets."
    )

    save_path = os.path.join(script_dir, "CaseStudy_Report.docx")
    doc.save(save_path)
    print("Report generated successfully at:", save_path)

if __name__ == "__main__":
    build_report()
