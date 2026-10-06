# D. Y. PATIL ACADEMIC EDUCATION EXCELLENCE FEDERATION'S
## DR. D. Y. PATIL TECHNICAL CAMPUS
### (Polytechnic | Engineering | MCA)
**VARALE, TALEGAON DABHADE, PUNE – 410507**  
**DEPARTMENT OF COMPUTER SCIENCE**  

---

# TECHNICAL SEMINAR REPORT
### ON
# AI-POWERED DEEPFAKE DETECTION FOR IMAGES AND VIDEOS

**Course:** VEC-232-CSC: TECHNICAL SEMINAR  
**Programme:** Third Year B.E. Computer Science (2024 Pattern) – Semester V  
**Affiliated to:** Savitribai Phule Pune University (SPPU), Pune  
**Academic Year:** 2026–27  

**Submitted by:**  
**Student Name:** Aaditya Joshi  
**Roll No.:** __________________ &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; **PRN:** __________________________  

**Under the Guidance of:**  
**Prof.** __________________________________________  

---

<div style="page-break-after: always;"></div>

# D. Y. PATIL ACADEMIC EDUCATION EXCELLENCE FEDERATION'S
## DR. D. Y. PATIL TECHNICAL CAMPUS
**VARALE, TALEGAON DABHADE, PUNE**  
**DEPARTMENT OF COMPUTER SCIENCE**  

### CERTIFICATE

This is to certify that **Mr./Ms. Aaditya Joshi**, Roll No. __________, PRN ________________________, student of **Third Year B.E. Computer Science (2024 Pattern)**, has satisfactorily completed the Technical Seminar entitled **“AI-Powered Deepfake Detection for Images and Videos”** during the Academic Year **2026–27**, as a part of the curriculum prescribed by **Savitribai Phule Pune University, Pune**, for the course **VEC-232-CSC: Technical Seminar**.

The seminar work presented in this report has been carried out by the student under the guidance and supervision of the undersigned. To the best of our knowledge, the work presented in this report is based on the student's study, analysis, and review of relevant technical and research literature and fulfills the academic requirements prescribed for the Technical Seminar.

The student has demonstrated satisfactory understanding of the selected topic, literature review, critical analysis, technical communication, report preparation, and seminar presentation.

<br><br>

**Place:** Talegaon Dabhade, Pune  
**Date:** __________________  

<br><br>

__________________________ &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; __________________________ &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; __________________________  
**Seminar Guide** &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; **Head of Department** &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; **Principal**  
Department of Computer Science &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; Department of Computer Science &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; Dr. D. Y. Patil Technical Campus  

---

<div style="page-break-after: always;"></div>

### DECLARATION

I hereby declare that the Technical Seminar Report entitled **“AI-Powered Deepfake Detection for Images and Videos”**, submitted in partial fulfillment of the requirements of **VEC-232-CSC: Technical Seminar**, Third Year B.E. Computer Science (2024 Pattern), Savitribai Phule Pune University, Pune, is based on the study and analysis carried out by me under the guidance of **Prof. ______________________________**.

I further declare that I have maintained academic integrity, adhered to ethical research practices, and appropriately cited all research papers, books, technical documentations, and sources used in preparing this report in accordance with standard academic guidelines.

<br><br>

**Name of Student:** Aaditya Joshi  
**Roll No.:** __________ &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; **PRN:** __________________________  

<br>

**Signature:** __________________________ &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; **Date:** __________________________  

---

<div style="page-break-after: always;"></div>

### ACKNOWLEDGEMENT

I express my sincere gratitude to the management and Principal of **Dr. D. Y. Patil Technical Campus, Varale, Talegaon Dabhade, Pune**, for providing the academic environment, state-of-the-art computational infrastructure, and institutional facilities required for the successful completion of this Technical Seminar.

I am deeply thankful to the **Head of Department**, Department of Computer Science, and my seminar guide **Prof. ______________________________** for their invaluable guidance, intellectual direction, constructive critiques, and continuous encouragement throughout this research study.

I also acknowledge the scholars, researchers, and scientific organizations whose pioneering publications, benchmark datasets, and open-source forensic toolkits have provided the foundational knowledge investigated in this work.

Finally, I extend my heartfelt appreciation to my faculty mentors, fellow classmates, family, and friends who directly or indirectly provided assistance, feedback, and moral support during the preparation and presentation of this technical seminar.

<br><br>

**Aaditya Joshi**  
Third Year B.E. Computer Science  
Dr. D. Y. Patil Technical Campus, Pune  

---

<div style="page-break-after: always;"></div>

### ABSTRACT

The rapid democratization of generative artificial intelligence (GenAI)—encompassing deep generative adversarial networks (GANs), autoencoders, and latent diffusion models—has dramatically lowered the technical threshold required to synthesize hyper-realistic face manipulations, expression reenactments, and fully synthetic video sequences. Commonly designated as "deepfakes," these manipulated digital assets present severe challenges to information integrity, cybersecurity, democratic discourse, financial authentication, and digital evidentiary credibility. Consequently, automated, robust, and explainable deepfake detection has emerged as a paramount domain of computational research.

This technical seminar report delivers a comprehensive study of artificial intelligence-powered deepfake detection architectures across static image and sequential video modalities. The underlying mechanisms of generative synthesis are examined, followed by an in-depth investigation of forensic evidence domains: spatial artifact analysis (boundary seams, blending inconsistencies, and warping textures), temporal sequence consistency (inter-frame biometric continuity and facial motion dynamics), and frequency-domain representations (two-dimensional Discrete Fourier Transform spectra and azimuthal radial decay anomalies). A practical implementation case study, **DeepGuard AI**, is analyzed to demonstrate a Tri-View Evidence Fusion prototype incorporating ResNet18 spatial feature extraction, Bidirectional Gated Recurrent Units (BiGRU) with temporal attention pooling, and Fourier spectral decay metrics. 

Furthermore, this report presents an exhaustive literature survey reviewing recent landmark and peer-reviewed research papers (2019–2025) from IEEE, ACM, Springer, and Elsevier venues, synthesizing key methodologies, architectural trade-offs, and dataset benchmarks (FaceForensics++, Celeb-DF, DFDC). Crucially, this study addresses open research gaps, including cross-dataset generalization failures, compression degradation, identity bias, low-resolution facial limitations, and the necessity of calibrated decision boundaries and quality gates. Finally, real-world industry use cases, socio-ethical implications, and an actionable future roadmap toward diffusion-resilient foundation models are formulated.

**Keywords:** Deepfake Detection, Artificial Intelligence, Computer Vision, Deep Learning, Media Forensics, Generative AI.

---

<div style="page-break-after: always;"></div>

### TABLE OF CONTENTS

| Chapter / Section | Particulars | Page No. |
| :---: | :--- | :---: |
| &nbsp; | **Certificate** | i |
| &nbsp; | **Declaration** | ii |
| &nbsp; | **Acknowledgement** | iii |
| &nbsp; | **Abstract** | iv |
| &nbsp; | **List of Figures** | vii |
| &nbsp; | **List of Tables** | viii |
| &nbsp; | **List of Abbreviations** | ix |
| **1** | **INTRODUCTION** | **1** |
| 1.1 | Introduction to the Seminar Topic | 1 |
| 1.1.1 | Definition and Taxonomy of Synthetic Media | 2 |
| 1.1.2 | Traditional vs. AI-Powered Manipulation | 3 |
| 1.2 | Need for the Technology | 5 |
| 1.2.1 | Proliferation of Synthetic Disinformation | 5 |
| 1.2.2 | Biometric Spoofing and Identity Verification Risks | 6 |
| 1.2.3 | Forensic Evidentiary Integrity and Legal Verification | 7 |
| 1.2.4 | Fundamental Limits of Algorithmic Detection Alone | 8 |
| 1.3 | Objectives of the Seminar | 9 |
| 1.4 | Scope of the Topic | 10 |
| **2** | **BACKGROUND AND BASIC CONCEPTS** | **12** |
| 2.1 | Background and Evolution of Deepfake Technology | 12 |
| 2.1.1 | Chronological Evolution (Photoshop to Latent Diffusion) | 12 |
| 2.1.2 | Generative Mechanisms: Autoencoders, GANs, and Diffusion Models | 14 |
| 2.2 | Basic Concepts | 16 |
| 2.2.1 | Computer Vision and Convolutional Neural Networks (CNNs) | 16 |
| 2.2.2 | Temporal Sequence Modeling: RNNs, LSTMs, and BiGRUs | 17 |
| 2.2.3 | Optical Flow and Inter-Frame Kinematic Coherence | 18 |
| 2.2.4 | Frequency Domain Analysis: Discrete Fourier Transform (2D FFT) | 19 |
| 2.2.5 | Probability Calibration: Temperature Scaling and Reliability | 20 |
| 2.2.6 | Explainable Artificial Intelligence (XAI) in Media Forensics | 21 |
| 2.3 | Key Components and Technologies Used | 22 |
| 2.4 | Features of Modern Detection Systems | 24 |
| **3** | **WORKING AND ARCHITECTURE** | **26** |
| 3.1 | Introduction | 26 |
| 3.2 | Architecture and Block Diagram | 27 |
| 3.3 | Working Principle | 29 |
| 3.3.1 | Image Inspection Pipeline | 29 |
| 3.3.2 | Video Inspection Pipeline | 31 |
| 3.3.3 | Mathematical Formulation of Tri-View Fusion | 32 |
| 3.4 | Step-by-Step Working and Process Flow | 34 |
| 3.5 | Tools, Technologies, and Methods Used | 37 |
| 3.6 | DeepGuard AI Prototype Case Study | 39 |
| 3.6.1 | Implementation Architecture and Calibrated Weights | 39 |
| 3.6.2 | The Facial Quality Gate Architecture | 41 |
| 3.6.3 | Development-Set Evaluation (40 Cohort Audit) | 42 |
| 3.6.4 | Perturbation Prediction Stability Verification | 44 |
| **4** | **LITERATURE SURVEY** | **46** |
| 4.1 | Introduction | 46 |
| 4.2 | Review of Landmark and Recent Research Papers | 47 |
| 4.3 | Comparison of Existing Work | 55 |
| 4.4 | Observations and Identified Research Gaps | 57 |
| **5** | **APPLICATIONS, ADVANTAGES AND LIMITATIONS** | **61** |
| 5.1 | Applications | 61 |
| 5.2 | Real-World and Industry Use Cases | 63 |
| 5.3 | Advantages | 65 |
| 5.4 | Limitations | 66 |
| 5.5 | Technical and Operational Challenges | 68 |
| **6** | **IMPACT AND FUTURE SCOPE** | **71** |
| 6.1 | Social, Ethical, and Security Impact | 71 |
| 6.2 | Future Developments | 74 |
| 6.3 | Future Research Roadmap for DeepGuard AI | 76 |
| **7** | **CONCLUSION** | **79** |
| &nbsp; | **REFERENCES** | **81** |

---

<div style="page-break-after: always;"></div>

### LIST OF FIGURES

| Figure No. | Title | Page No. |
| :---: | :--- | :---: |
| 1.1 | Deepfake Manipulation Taxonomy: Swapping, Reenactment, and Full Synthesis | 3 |
| 2.1 | Chronological Timeline of Synthetic Media and Generative AI Evolution | 13 |
| 2.2 | High-Level Generative Mechanisms: Autoencoder vs. GAN vs. Diffusion Model | 15 |
| 3.1 | DeepGuard AI Tri-View Forensic System Architecture | 28 |
| 3.2 | Static Image Forensic Analysis Pipeline | 30 |
| 3.3 | Sequential Video Multi-Stream Forensic Pipeline | 32 |
| 3.4 | End-to-End Decision Flowchart with Facial Quality Gate | 35 |
| 3.5 | Facial Quality Gate Decision Logic and Fallback Thresholds | 41 |
| 3.6 | Perturbation Prediction Stability Testing Scheme | 45 |
| 6.1 | Eight-Phase Research and Development Roadmap for Forensic Generalization | 77 |

---

<div style="page-break-after: always;"></div>

### LIST OF TABLES

| Table No. | Title | Page No. |
| :---: | :--- | :---: |
| 1.1 | Comparison Between Traditional Image Editing and Generative AI Manipulation | 4 |
| 2.1 | Core Modalities: Spatial vs. Temporal vs. Frequency-Domain Evidence | 23 |
| 3.1 | DeepGuard AI Frozen Fusion Hyperparameters and Decision Thresholds | 40 |
| 3.2 | Development Cohort Diagnostic Performance Table (40 Videos) | 43 |
| 3.3 | Modality Ablation Analysis (ROC-AUC and Discrimination Capacity) | 44 |
| 4.1 | Comprehensive Comparison of Recent Deepfake Detection Literature | 56 |
| 4.2 | Key Research Gaps Identified in Existing Forensic Literature | 59 |
| 5.1 | Practical Applications of Deepfake Detection Systems | 62 |
| 5.2 | Comparative Summary of System Advantages and Technical Limitations | 67 |

---

<div style="page-break-after: always;"></div>

### LIST OF ABBREVIATIONS

| Abbreviation | Expansion |
| :--- | :--- |
| **AI** | Artificial Intelligence |
| **AUC** | Area Under the Receiver Operating Characteristic Curve |
| **BiGRU** | Bidirectional Gated Recurrent Unit |
| **C2PA** | Coalition for Content Provenance and Authenticity |
| **CNN** | Convolutional Neural Network |
| **DFDC** | Deepfake Detection Challenge |
| **DFT / FFT**| Discrete Fourier Transform / Fast Fourier Transform |
| **ECE** | Expected Calibration Error |
| **FNR** | False Negative Rate |
| **FPR** | False Positive Rate |
| **GAN** | Generative Adversarial Network |
| **GRU** | Gated Recurrent Unit |
| **H.264 / AVC**| Advanced Video Coding (MPEG-4 Part 10) |
| **ISP** | Image Signal Processor |
| **JPEG** | Joint Photographic Experts Group |
| **KYC** | Know Your Customer |
| **LSTM** | Long Short-Term Memory |
| **ML** | Machine Learning |
| **ROC** | Receiver Operating Characteristic |
| **ROI** | Region of Interest |
| **SPPU** | Savitribai Phule Pune University |
| **VAE** | Variational Autoencoder |
| **XAI** | Explainable Artificial Intelligence |

---

<div style="page-break-after: always;"></div>

# CHAPTER 1
# INTRODUCTION

## 1.1 Introduction to the Seminar Topic

Digital multimedia—encompassing photography, voice recordings, and streaming video—has served as the de facto bedrock of communication, public record, judicial evidence, journalism, and personal identity verification for decades. Historically, modifying audio-visual material demanded specialized technical proficiency, high-performance workstation hardware, and painstaking manual frame-by-frame retouching. However, the advent of deep learning architectures and generative artificial intelligence (GenAI) has fundamentally upended this paradigm. Today, sophisticated algorithms can synthesize photorealistic human faces, clone vocal characteristics with second-long reference samples, swap facial identities in real time, and generate high-definition video sequences entirely from textual prompts.

Colloquially termed **deepfakes**—a portmanteau of *deep learning* and *fake*—these synthesized digital artifacts are created primarily via advanced neural networks, including Variational Autoencoders (VAEs), Generative Adversarial Networks (GANs), and Denoising Diffusion Probabilistic Models (DDPMs). While generative media holds tremendous constructive potential across the film industry, virtual avatars, accessibility interfaces, and digital art, its malicious exploitation has expanded exponentially. The ease with which synthetic media can be fabricated presents severe risks to democratic processes, national security, institutional trust, corporate integrity, and individual privacy.

Detecting deepfakes has evolved into a high-stakes, asymmetric computational arms race. Unlike traditional digital manipulations that leave explicit spatial seams or metadata anomalies, state-of-the-art generative models synthesize imagery directly within high-dimensional latent manifolds. Consequently, forensic algorithms cannot rely exclusively on single-frame spatial heuristics. A modern forensic detection system must evaluate multiple orthogonal dimensions of evidence: spatial texture consistency, physiological and temporal motion continuity across successive frames, and mathematical artifacts embedded in the frequency spectrum. 

This technical seminar report examines the foundational theory, architectural design, literature landscape, and practical engineering implementation of **AI-Powered Deepfake Detection for Images and Videos**, featuring a demonstration prototype case study: **DeepGuard AI**.

---

### 1.1.1 Definition and Taxonomy of Synthetic Media

To establish a rigorous technical baseline, synthetic visual media must be categorized according to the underlying algorithmic transformation executed upon the input source. As illustrated in Figure 1.1, deepfake manipulations are classified into four principal technical categories:

1. **Entire Face Synthesis (Fully Synthetic Faces):**  
   The neural network creates non-existent, photorealistic human faces from random latent noise vectors ($z \sim \mathcal{N}(0, I)$). Architectures such as StyleGAN (StyleGAN1/2/3) manipulate style-based latent codes at progressive convolutional resolutions to control coarse features (head pose, face shape), middle features (facial expressions, eyes), and fine micro-textures (skin pores, individual hair strands).

2. **Face Swapping (Identity Replacement):**  
   The facial identity of an individual in a source image or video is extracted, conditioned, and seamlessly mapped onto the head and neck of a target individual while preserving the target's original head orientation, lighting environment, and background. Landmark frameworks include DeepFaceLab, FaceSwap, and autoencoder architectures with shared latent representations.

3. **Facial Reenactment (Expression / Pose Transfer):**  
   The identity of the target subject is preserved, but their facial expressions, gaze direction, mouth movements, and head kinematics are dynamically driven by a secondary actor. Algorithms such as Face2Face and neural radiance field (NeRF) head reenactors drive real-time puppeted video streams, often utilized in political impersonation.

4. **Facial Attribute and Diffusion Video Synthesis:**  
   Specific semantic attributes (e.g., hair color, age, gender, skin blemishes, gaze) are selectively modified using conditional GANs (e.g., StarGAN) or text-guided diffusion models (e.g., Stable Diffusion Inpainting, Sora, Runway Gen-2). Furthermore, full-frame generative video models synthesize entire dynamic sequences directly from text prompts without relying on physical video recording hardware.

```
                     ┌───────────────────────────────────────────────┐
                     │          Deepfake Manipulation Taxonomy       │
                     └───────────────────────┬───────────────────────┘
                                             │
      ┌──────────────────────┬───────────────┴───────────────┬──────────────────────┐
      ▼                      ▼                               ▼                      ▼
┌──────────────┐      ┌──────────────┐                ┌──────────────┐      ┌──────────────┐
│ Entire Face  │      │ Face Swap    │                │ Facial       │      │ Latent Video │
│ Synthesis    │      │ (Identity)   │                │ Reenactment  │      │ Synthesis    │
├──────────────┤      ├──────────────┤                ├──────────────┤      ├──────────────┤
│ • StyleGAN   │      │ • DeepFaceLab│                │ • Face2Face  │      │ • Diffusion  │
│ • Random $z$ │      │ • Shared AE  │                │ • Audio-to-  │      │ • Text-to-   │
│ • Non-exist  │      │ • Target-    │                │   Lip Sync   │      │   Video      │
│   identities │      │   aligned    │                │ • Head Pose  │      │ • Sora / Gen2│
└──────────────┘      └──────────────┘                └──────────────┘      └──────────────┘
```
**Figure 1.1:** Deepfake Manipulation Taxonomy: Swapping, Reenactment, and Full Synthesis.

---

### 1.1.2 Traditional vs. AI-Powered Manipulation

Media forensics has historically addressed traditional manipulation techniques such as splicing, copy-move cloning, and retouching executed in raster graphics software (e.g., Adobe Photoshop, GIMP). Table 1.1 delineates the profound structural differences between traditional image editing and modern generative AI manipulation.

Traditional image editing creates local physical inconsistencies: mismatched shadow directions, inconsistent chromatic aberration, step discontinuities in pixel values across cut boundaries, and mismatched JPEG compression blocking grids across spliced regions. In contrast, generative AI manipulates images by sampling from learned data distributions. The synthesis process introduces generative fingerprints—such as checkerboard upsampling artifacts in the frequency domain, temporal flickering of inter-frame latent vectors, and unnatural eye-blink intervals—which require automated machine learning pipelines to detect.

**Table 1.1:** Comparison Between Traditional Image Editing and Generative AI Manipulation.

| Parameter | Traditional Manipulation | Generative AI Manipulation (Deepfakes) |
| :--- | :--- | :--- |
| **Creation Tooling** | Raster graphic suites (Photoshop, GIMP), manual warping | Deep neural networks (GANs, VAEs, Diffusion models) |
| **Technical Skill** | High manual artistry and time-intensive per-frame editing | Automated inference scripts requiring only reference photos |
| **Artifact Nature** | Boundary cut lines, clone brush correlations, shadow errors | Upsampling checkerboards, temporal jitter, semantic flaws |
| **Frame Scalability** | Low (editing a 30 FPS video requires editing hundreds of frames) | High (neural models generate continuous frames programmatically) |
| **Detection Basis** | Error Level Analysis (ELA), CFA pattern disruption, EXIF metadata | Tri-View Fusion: Spatial CNNs, BiGRU temporal flow, 2D FFT |
| **Subtle Fingerprint** | Mismatched compression quantization tables across blocks | Disrupted high-frequency Fourier decay and optical flow drift |

---

## 1.2 Need for the Technology

The societal reliance on digital video as an unquestioned record of truth has created a massive vulnerability. When visual media can be fabricated with photorealistic fidelity, the foundational trust underpinning public communication, legal systems, and digital identity collapses.

### 1.2.1 Proliferation of Synthetic Disinformation
Deepfakes are weaponized to fabricate political speeches, falsify statements by corporate executives, and manipulate public opinion during geopolitical crises. For example, fabricated videos depicting military surrenders or falsified diplomatic announcements can destabilize financial markets and incite public panic within minutes. Because human vision is poorly equipped to distinguish high-quality diffusion or autoencoder outputs from authentic footage, automated verification tools are vital for newsrooms, social media platforms, and electoral integrity commissions [1].

### 1.2.2 Biometric Spoofing and Identity Verification Risks
Digital banking, border control, telecommunications onboarding, and corporate access management increasingly rely on remote e-KYC (Know Your Customer) systems powered by automated face recognition and liveness detection. Malicious actors deploy real-time virtual camera injections streaming deepfake faces to bypass liveness challenges (e.g., blinking, smiling, turning head). Without forensic verification engines that inspect temporal flow and frequency consistency, automated biometric authentication systems are vulnerable to systemic identity theft and financial fraud [2].

### 1.2.3 Forensic Evidentiary Integrity and Legal Verification
In civil litigation and criminal jurisprudence, video surveillance and smartphone recordings represent crucial evidence. The emergence of deepfakes introduces the **"Liar's Dividend"** [3]: authentic video evidence depicting criminal conduct or corporate negligence can be dismissed by defendants claiming the footage was AI-generated. Conversely, fabricated recordings can be maliciously introduced to frame innocent individuals. Verifiable, mathematically sound forensic software is required to assist legal experts and law enforcement in authenticating digital evidence.

### 1.2.4 Fundamental Limits of Algorithmic Detection Alone
While automated detection systems are indispensable, technical forensics cannot serve as a panacea. Deepfake detectors output probabilistic estimates conditioned on their training distributions rather than deterministic proof. Social media re-compression (e.g., WhatsApp, Telegram, YouTube), optical sensor noise, and aggressive downsampling degrade forensic signals, leading to false positives or false negatives. Therefore, automated detection must be combined with digital watermarking standards (e.g., C2PA cryptographic provenance), transparent explainability, and human editorial oversight.

---

## 1.3 Objectives of the Seminar

The primary objectives of this technical seminar are:

1. **Investigate the Generative Mechanisms of Deepfakes:** Understand how autoencoders, Generative Adversarial Networks (GANs), and latent diffusion models synthesize and manipulate facial media.
2. **Analyze Forensic Evidence Modalities:** Examine the mathematical and structural principles of spatial boundary detection, temporal kinematic coherence, and 2D Fourier frequency spectra.
3. **Study Deep Learning Architectures:** Investigate the application of Convolutional Neural Networks (ResNet18, EfficientNet), Bidirectional Recurrent Neural Networks (BiGRU), and attention pooling in media classification.
4. **Evaluate Multi-Stream Evidence Fusion:** Understand how spatial, temporal, and frequency streams can be calibrated to maximize discrimination capacity while minimizing sensitivity to compression noise.
5. **Conduct a Comprehensive Literature Survey:** Review landmark and contemporary peer-reviewed research papers (2019–2025) from IEEE, ACM, Springer, and Elsevier venues, synthesizing state-of-the-art results, benchmark datasets, and architectural limitations.
6. **Examine a Practical Prototype Implementation:** Analyze the system architecture, mathematical pipelines, and engineering design of **DeepGuard AI**, a demonstration Tri-View forensic prototype.
7. **Critically Audit Prototype Performance and Dataset Bias:** Evaluate the development performance of DeepGuard AI on a 40-video cohort, contextualizing its 95.0% development accuracy against identity homogeneity and compression leakage.
8. **Investigate the Facial Quality Gate:** Understand the engineering necessity of halting automated classification when input resolution or facial coverage falls below acceptable thresholds.
9. **Identify Research Gaps and Formulate Future Directions:** Define an actionable roadmap addressing cross-dataset generalization, unseen generative architectures, adversarial robustness, and model calibration.

---

## 1.4 Scope of the Topic

### In-Scope Modalities and Technical Areas:
- **Facial Media Focus:** Inspection of human facial regions in static digital images and sequential video files.
- **Tri-View Forensic Analysis:**
  - *Spatial Analysis:* Penultimate CNN latent embeddings extracting boundary artifacts, texture anomalies, and color blending seams.
  - *Temporal Analysis:* Inter-frame dense optical flow vectors and BiGRU recurrent sequence modeling capturing biometric movement dynamics.
  - *Frequency-Domain Analysis:* Two-dimensional Discrete Fourier Transforms (2D FFT) and radial azimuthal integration identifying high-frequency generative upsampling artifacts.
- **Explainability and Stability:** Heatmap overlays (activation mapping) and perturbation stability testing against resolution scaling and lossy compression.
- **Architectural Implementation:** End-to-end Python/PyTorch pipelines, FastAPI backend services, and human-centered user interface workflows.

### Out-of-Scope Boundaries:
- **Audio Synthetic Detection:** Deepfake voice cloning, synthetic speech acoustics, and audio-visual phoneme-viseme synchronization are outside the primary visual scope of this study.
- **Universal Industrial Deployment:** The practical case study (DeepGuard AI) is analyzed as an experimental research prototype; claims of universal production accuracy on unconstrained in-the-wild media are explicitly excluded.
- **Adversarial Cryptographic Defense:** Active watermarking, cryptographic ledger verification, and hardware-level camera sensor signing are analyzed theoretically but excluded from the practical deep-learning pipeline.

---

<div style="page-break-after: always;"></div>

# CHAPTER 2
# BACKGROUND AND BASIC CONCEPTS

## 2.1 Background and Evolution of Deepfake Technology

The capacity to manipulate digital photographs has existed since the inception of digital imaging. However, the paradigm shifted dramatically in late 2017 when an anonymous Reddit user popularized open-source deep-learning scripts that automated face swapping in video sequences. Figure 2.1 illustrates the chronological milestones marking the evolution of generative media manipulation over the past three decades.

```
1990s - 2013       2014 - 2016          2017 - 2019          2020 - 2022          2023 - Present
┌──────────────┐   ┌──────────────┐     ┌──────────────┐     ┌──────────────┐     ┌──────────────┐
│ Traditional  │──►│ Foundation   │────►│ Autoencoders │────►│ StyleGAN &   │────►│ Latent       │
│ Image Editing│   │ Generative   │     │ & FaceSwap   │     │ High-Res GANs│     │ Diffusion    │
├──────────────┤   ├──────────────┤     ├──────────────┤     ├──────────────┤     ├──────────────┤
│ • Photoshop  │   │ • GANs (2014)│     │ • Reddit post│     │ • StyleGAN1/2│     │ • Stable Diff│
│ • Splicing   │   │ • VAEs (2013)│     │ • DeepFaceLab│     │ • FaceForens.│     │ • Sora / Gen2│
│ • ELA Forensic│  │ • DCGANs     │     │ • Mobile app │     │ • Real-time  │     │ • Photoreal  │
│   detectors  │   │   64x64 res  │     │   swapping   │     │   reenactment│     │   4K video   │
└──────────────┘   └──────────────┘     └──────────────┘     └──────────────┘     └──────────────┘
```
**Figure 2.1:** Chronological Timeline of Synthetic Media and Generative AI Evolution.

### 2.1.1 Chronological Evolution
1. **Traditional Pre-Neural Era (1990–2013):**  
   Image manipulation relied on manual compositing, clone stamping, and seam carving. Forensics focused on detecting pixel-level anomalies using Error Level Analysis (ELA), Color Filter Array (CFA) demosaicing inconsistencies, and camera sensor Photo-Response Non-Uniformity (PRNU) noise patterns.
2. **Emergence of Deep Generative Models (2014–2016):**  
   Ian Goodfellow et al. introduced Generative Adversarial Networks in 2014 [4], establishing the minimax game between a generator and discriminator. Early Deep Convolutional GANs (DCGANs) were restricted to low resolutions ($64\times 64$ pixels) with severe facial distortions.
3. **Autoencoder-Based Face Swapping (2017–2019):**  
   The release of DeepFaceLab and FaceSwap democratized consumer-grade video manipulation. Using dual autoencoders with a shared latent encoder, these pipelines compressed source and target faces into a unified representation, mapping the source identity onto target frames.
4. **Style-Based High-Resolution GANs (2020–2022):**  
   NVIDIA’s StyleGAN family [5] introduced disentangled latent style representations, generating $1024\times 1024$ resolution faces indistinguishable from real photographs. Face reenactment algorithms (e.g., Face2Face) enabled real-time expression puppeteering.
5. **Latent Diffusion and Multimodal Models (2023–Present):**  
   Denoising Diffusion Probabilistic Models (DDPMs) surpassed GANs in sample diversity and architectural stability. Text-to-video diffusion engines (OpenAI Sora, Runway Gen-2) synthesize continuous physical scenes from natural language prompts, bypassing facial bounding boxes entirely.

---

### 2.1.2 Generative Mechanisms: Autoencoders, GANs, and Diffusion Models
To construct effective detectors, forensic researchers must understand the architectural principles governing the synthesis of manipulated media (Figure 2.2).

```
(A) SHARED-ENCODER AUTOENCODER (Face Swapping)
Source Face A ──► [ Shared Encoder E ] ──► Latent z ──► [ Decoder B ] ──► Swapped Face (A identity, B expression)
Target Face B ──► [ Shared Encoder E ] ──► Latent z ──► [ Decoder B ] ──► Reconstructed Face B

(B) GENERATIVE ADVERSARIAL NETWORK (GAN)
Noise Vector z ──► [ Generator G ] ──► Synthetic Image x* ──┐
                                                            ├─► [ Discriminator D ] ──► Real / Fake Loss
Real Image Data x ──────────────────────────────────────────┘

(C) DENOISING DIFFUSION PROBABILISTIC MODEL (DDPM)
Target Image x_0 ──► [ Forward Gaussian Noise Addition ] ──► Pure Noise x_T
Pure Noise x_T   ──► [ Reverse Denoising UNet Engine ]  ──► Synthesized Output x_0
```
**Figure 2.2:** High-Level Generative Mechanisms: Autoencoder vs. GAN vs. Diffusion Model.

- **Autoencoders:** The network passes faces through a shared encoder $E$ to capture identity-independent pose and expression vectors, and distinct decoders $D_A$ and $D_B$ to reconstruct identity-specific details. By routing Target Face $B$ through Decoder $A$, the model generates $B$'s expression with $A$'s biometric identity.
- **Generative Adversarial Networks (GANs):** Formulated as a two-player zero-sum game:
  $$\min_G \max_D V(D, G) = \mathbb{E}_{x \sim p_{data}(x)}[\log D(x)] + \mathbb{E}_{z \sim p_z(z)}[\log(1 - D(G(z)))]$$
  While GANs produce sharp textures, their upsampling convolution layers generate periodic grid patterns that leave distinct mathematical signatures in the frequency domain [6].
- **Diffusion Models:** Rather than mapping noise in a single step, diffusion models gradually corrupt training data with Gaussian noise over $T$ timesteps, then train a U-Net architecture to iteratively reverse this process. This iterative synthesis produces continuous textures that exhibit far fewer frequency artifacts than GANs, rendering spatial boundary detection challenging.

---

## 2.2 Basic Concepts

### 2.2.1 Computer Vision and Convolutional Neural Networks (CNNs)
Deep learning-based media forensics relies heavily on Convolutional Neural Networks (CNNs) to extract hierarchical visual representations from raw pixel matrices. While shallow layers learn primitive edges, color gradients, and micro-textures, deeper layers capture complex semantic structures such as eye geometry, mouth shapes, and facial contours. Architectures such as **ResNet18** utilize residual shortcut connections:
$$y = \mathcal{F}(x, \{W_i\}) + x$$
These connections mitigate the vanishing gradient problem, allowing the network to retain low-level boundary artifacts across deep feature hierarchies.

### 2.2.2 Temporal Sequence Modeling: RNNs, LSTMs, and BiGRUs
In video streams, a deepfake may exhibit high single-frame visual fidelity but catastrophic temporal incoherence across frames. Recurrent architectures process frame embedding sequences $\{h_1, h_2, \dots, h_T\}$ sequentially. The **Gated Recurrent Unit (GRU)** modulates information flow using reset ($r_t$) and update ($z_t$) gates:
$$z_t = \sigma(W_z x_t + U_z h_{t-1} + b_z)$$
$$r_t = \sigma(W_r x_t + U_r h_{t-1} + b_r)$$
$$\tilde{h}_t = \tanh(W_h x_t + U_h (r_t \odot h_{t-1}) + b_h)$$
$$h_t = (1 - z_t) \odot h_{t-1} + z_t \odot \tilde{h}_t$$
A **Bidirectional GRU (BiGRU)** processes sequence embeddings in both forward ($\overrightarrow{h}_t$) and reverse ($\overleftarrow{h}_t$) directions, enabling the model to assess facial movement consistency conditioned on both preceding and subsequent frames.

### 2.2.3 Optical Flow and Inter-Frame Kinematic Coherence
Optical flow estimates the apparent motion of brightness patterns between two consecutive frames $I(x, y, t)$ and $I(x + \delta x, y + \delta y, t + \delta t)$. Under the brightness constancy assumption:
$$\frac{\partial I}{\partial x} u + \frac{\partial I}{\partial y} v + \frac{\partial I}{\partial t} = 0$$
where $(u, v)$ represents the velocity motion vector. When synthetic face crops are warped onto target heads, spatial alignment inaccuracies create high-frequency micro-jitters in optical flow fields around the facial perimeter, exposing manipulation even when individual frames appear visually pristine.

### 2.2.4 Frequency Domain Analysis: Discrete Fourier Transform (2D FFT)
The 2D Discrete Fourier Transform converts a spatial image $f(x, y)$ of size $M \times N$ into its frequency spectrum $F(u, v)$:
$$F(u, v) = \sum_{x=0}^{M-1} \sum_{y=0}^{N-1} f(x, y) \exp\left[-j 2\pi \left(\frac{ux}{M} + \frac{vy}{N}\right)\right]$$
In natural camera recordings, real-world lens optics and sensor physics enforce a smooth power-law decay of radial spectral energy: $P(f) \propto f^{-\alpha}$ (where $\alpha \approx 2$). Generative neural networks rely on transposed convolutions (deconvolutions) or bilinear interpolation to upscale feature maps. These upsampling operations introduce periodic grid artifacts, visible as sharp symmetrical peaks or unnatural energy spikes in the high-frequency spectrum [6].

### 2.2.5 Probability Calibration: Temperature Scaling
Raw neural network logits $z_i$ transformed via standard softmax:
$$\hat{p}_i = \frac{\exp(z_i)}{\sum_j \exp(z_j)}$$
are frequently overconfident and poorly calibrated. In media forensics, claiming $99\%$ confidence on an uncertain boundary is unacceptable. **Temperature Scaling** calibrates probability distributions by introducing a learned scalar parameter $T > 0$:
$$q_i = \frac{\exp(z_i / T)}{\sum_j \exp(z_j / T)}$$
Temperature scaling softens overconfident logits without altering model ranking (preserving ROC-AUC while minimizing Expected Calibration Error).

### 2.2.6 Explainable Artificial Intelligence (XAI) in Media Forensics
To be useful in legal, journalistic, or intelligence contexts, a deepfake detector cannot function as a black box. **Explainable AI (XAI)** techniques—such as Class Activation Mapping (CAM), Grad-CAM, and perturbation sensitivity analysis—project neural feature attributions back onto the spatial coordinates of the image. This highlights the exact physical regions (e.g., blending seams around the jawline or unnatural texture in the iris) driving the classification decision.

---

## 2.3 Key Components and Technologies Used

A robust forensic detector combines multiple analytical modalities. Table 2.1 summarizes the core evidence modalities deployed in contemporary multi-stream detection frameworks.

**Table 2.1:** Core Modalities: Spatial vs. Temporal vs. Frequency-Domain Evidence.

| Feature Domain | Target Forensic Artifact | Algorithmic Mechanism | Resilience to Compression |
| :--- | :--- | :--- | :--- |
| **Spatial Analysis** | Blending boundaries, skin texture smoothing, eye reflections | Residual CNNs (ResNet18, EfficientNet), Patch Classifiers | **Moderate:** High-frequency edge noise is suppressed by lossy compression. |
| **Temporal Analysis** | Inter-frame flickering, abnormal blink rates, optical jitter | Bidirectional GRU / LSTM, Dense Optical Flow, Attention | **High:** Temporal dynamic patterns survive aggressive lossy video encoding. |
| **Frequency Analysis**| Periodic upsampling grids, azimuthal radial decay anomalies | 2D Fast Fourier Transform (FFT), Azimuthal Radial Integration | **Low:** Container codecs (H.264 macroblocking) introduce confounding frequency noise. |
| **Biometric Tracking**| Abnormal heart rate (rPPG), gaze trajectory deviation | Landmark geometry tracking, Chrominance skin photoplethysmography | **Moderate:** Requires high-resolution, uncompressed facial regions. |

---

## 2.4 Features of Modern Detection Systems

1. **Multi-View Evidence Fusion:** Combines orthogonal feature streams rather than relying on a single fallible indicator.
2. **Face-Aware Preprocessing:** Dynamically localizes, aligns, and normalizes facial regions of interest (ROIs) to eliminate background bias.
3. **Calibrated Confidence Scoring:** Translates raw continuous logits into human-interpretable risk categories (*Likely Real*, *Possibly Fake*, *Inconclusive*).
4. **Predictive Stability Testing:** Verifies whether classification verdicts remain consistent when media undergoes slight transformations (resizing, recompression).
5. **Quality Gating:** Halts analysis when resolution or facial visibility is insufficient, preventing spurious classifications.

---

<div style="page-break-after: always;"></div>

# CHAPTER 3
# WORKING AND ARCHITECTURE

## 3.1 Introduction

This chapter details the technical design and system architecture of **DeepGuard AI**, a research prototype engineered to evaluate digital media authenticity through **Tri-View Evidence Fusion**. DeepGuard AI integrates three complementary analysis streams: Spatial Boundary Inspection, Temporal BiGRU Sequence Modeling, and 2D Fourier Frequency Decomposition.

---

## 3.2 Architecture and Block Diagram

The architectural schematic of DeepGuard AI is illustrated in Figure 3.1.

```
                             ┌───────────────────────────────┐
                             │       USER MEDIA UPLOAD       │
                             │    (Image / Video Container)  │
                             └───────────────┬───────────────┘
                                             │
                                             ▼
                             ┌───────────────────────────────┐
                             │   MIME & CONTAINER VALIDATION │
                             │   (Sanitization, Size Limits) │
                             └───────────────┬───────────────┘
                                             │
                     ┌───────────────────────┴───────────────────────┐
                     ▼                                               ▼
         ┌───────────────────────┐                       ┌───────────────────────┐
         │ STATIC IMAGE PATHWAY  │                       │ VIDEO STREAM PATHWAY  │
         │ (OpenCV / Pillow RGB) │                       │ (2.5 FPS Sampling)    │
         └───────────┬───────────┘                       └───────────┬───────────┘
                     │                                               │
                     ▼                                               ▼
         ┌───────────────────────┐                       ┌───────────────────────┐
         │ YuNet / Haar Face Det │                       │ YuNet Tracking Engine │
         │ (Alignment + Margin)  │                       │ (BBox Smooth + Margin)│
         └───────────┬───────────┘                       └───────────┬───────────┘
                     │                                               │
                     │                                               ▼
                     │                                   ┌───────────────────────┐
                     │                                   │  FACIAL QUALITY GATE  │
                     │                                   │ • Usable frames < 3?  │
                     │                                   │ • Face width < 45 px? │
                     │                                   │ • Det. ratio < 20%?   │
                     │                                   └───────────┬───────────┘
                     │                                               │ Passed
                     ▼                                               ▼
 ┌───────────────────────────────────────────────────────────────────────────────────┐
 │                        TRI-VIEW EVIDENCE ANALYSIS ENGINE                          │
 │                                                                                   │
 │  [STREAM 1: SPATIAL]           [STREAM 2: TEMPORAL]        [STREAM 3: FREQUENCY]  │
 │  ResNet18 Penultimate          2-Layer BiGRU (h=128)       2D Discrete Fourier    │
 │  Latent Embedding (512-d)      + Temporal Attention        Transform + Azimuthal  │
 │  Boundary & Texture Score      Inter-Frame Motion Score    Radial Integration     │
 └───────────────────────┬───────────────────┬───────────────────────┬───────────────┘
                         │                   │                       │
                         └───────────────────┼───────────────────────┘
                                             │
                                             ▼
                             ┌───────────────────────────────┐
                             │    CALIBRATED FUSION ENGINE   │
                             │  Composite = 0.15 S + 0.75 T  │
                             │             + 0.10 F          │
                             └───────────────┬───────────────┘
                                             │
                     ┌───────────────────────┴───────────────────────┐
                     ▼                                               ▼
         ┌───────────────────────┐                       ┌───────────────────────┐
         │  DECISION CLASSIFIER  │                       │ PERTURBATION STABILITY│
         │  Score <= 0.380: REAL │                       │ 75% Scale Downsample  │
         │  Score >= 0.550: FAKE │                       │ Lossy H.264 Re-encode │
         │  Else: INCONCLUSIVE   │                       │ Verdict: STABLE / ... │
         └───────────┬───────────┘                       └───────────┬───────────┘
                     │                                               │
                     └───────────────────────┬───────────────────────┘
                                             │
                                             ▼
                             ┌───────────────────────────────┐
                             │ EXPLAINABLE REPORT GENERATOR  │
                             │ • Visual Crop & CAM Heatmap   │
                             │ • Temporal Sequence Timeline  │
                             │ • Printable PDF / JSON Export │
                             └───────────────────────────────┘
```
**Figure 3.1:** DeepGuard AI Tri-View Forensic System Architecture.

---

## 3.3 Working Principle

### 3.3.1 Image Inspection Pipeline
When a static digital image is uploaded (Figure 3.2), the system executes the following steps:
1. **Validation & Normalization:** Validates MIME headers and converts the input into standardized RGB color space.
2. **Face Detection & Geometric Alignment:** Employs an OpenCV YuNet DNN face detector (falling back to Haar Cascade classifiers under edge conditions). Upon detecting facial landmarks (eyes, nose, mouth corners), an affine transformation normalizes face orientation and crops the region with an expanded $25\%$ margin to capture the jawline and forehead perimeter.
3. **Spatial Feature Extraction:** Passes the cropped face through a calibrated ResNet18 backbone, extracting a 512-dimensional penultimate feature representation after `AdaptiveAvgPool2d((1, 1))`. A linear classification layer outputs the spatial anomaly score $S \in [0, 1]$.
4. **Frequency Decomposition:** Computes the 2D Fast Fourier Transform on the grayscale representation of the crop. Integrating azimuthal spectral power across concentric radial frequency bands yields the radial profile:
   $$R(r) = \frac{1}{2\pi} \int_0^{2\pi} |F(r \cos\theta, r \sin\theta)|^2 d\theta$$
   Deviations from standard natural decay curves produce frequency anomaly score $F \in [0, 1]$.
5. **Static Evidence Fusion:** Combines scores via weighted aggregation:
   $$\text{Composite Score} = 0.65 \times S + 0.35 \times F$$

```
Upload Image ──► Face Detection ──► Crop & Align ──┬─► ResNet18 Spatial CNN ──► Spatial Score S ──┬─► Fusion ──► Verdict
                                                  └─► 2D FFT Decomposition ──► Frequency Score F ─┘
```
**Figure 3.2:** Static Image Forensic Analysis Pipeline.

---

### 3.3.2 Video Inspection Pipeline
For sequential video files (Figure 3.3), static frame inspection is insufficient. DeepGuard AI processes video sequences as follows:
1. **Adaptive Frame Decimation:** Video frames are decoded via OpenCV VideoCapture and sampled at $2.5\text{ FPS}$ (decimating standard 30 FPS video to prevent redundant frame processing).
2. **Persistent Tracking:** Tracks faces across sampled frames, assigning consistent bounding boxes and interpolating across minor occlusions.
3. **Facial Quality Gate Inspection:** Evaluates whether the sequence contains sufficient usable facial frames ($N \ge 3$), adequate facial resolution ($\bar{w} \ge 45\text{ px}$), and a face detection ratio $\ge 20\%$. If these thresholds are violated, the pipeline terminates immediately with an *Insufficient Evidence* verdict.
4. **Spatial Feature Extraction:** Extracts 512-dimensional latent feature vectors for each usable face crop: $X = \{x_1, x_2, \dots, x_T\} \in \mathbb{R}^{T \times 512}$.
5. **Temporal BiGRU Modeling:** The sequence of feature vectors is ingested by a 2-layer Bidirectional GRU (`hidden_size=128`, `bidirectional=True`), outputting forward and backward hidden state vectors:
   $$h_t = [\overrightarrow{h}_t \,\|\, \overleftarrow{h}_t] \in \mathbb{R}^{256}$$
6. **Temporal Attention Pooling:** Rather than simply selecting the final hidden state or calculating an unweighted mean, learnable temporal attention weights $\alpha_t$ dynamically weight the most anomalous frames:
   $$u_t = \tanh(W_a h_t + b_a), \quad \alpha_t = \frac{\exp(u_t^T u_w)}{\sum_{\tau=1}^T \exp(u_\tau^T u_w)}, \quad c = \sum_{t=1}^T \alpha_t h_t$$
   The sequence representation $c \in \mathbb{R}^{256}$ is passed through a linear head followed by a Sigmoid activation to produce the temporal anomaly score $T \in [0, 1]$.

```
Video ──► 2.5 FPS Decimation ──► Face Tracking ──► Quality Gate ──┬─► ResNet18 Features (T x 512) ──► BiGRU + Attention ──► T Score ──┐
                                                                 ├─► Spatial Edge Analysis ───────► S Score (15%) ───────────────┼─► Fusion
                                                                 └─► 2D Fourier Radial Integration ─► F Score (10%) ───────────────┘
```
**Figure 3.3:** Sequential Video Multi-Stream Forensic Pipeline.

---

### 3.3.3 Mathematical Formulation of Tri-View Fusion
The composite forensic score $C \in [0, 1]$ represents the calibrated weighted sum of all three analytical streams:
$$C = w_s \cdot S + w_t \cdot T + w_f \cdot F$$
subject to:
$$w_s + w_t + w_f = 1.0, \quad w_s, w_t, w_f \ge 0$$
Based on extensive diagnostic audits of mobile-compressed and web-synthesized video cohorts, DeepGuard AI freezes these weights at:
$$w_s = 0.15, \quad w_t = 0.75, \quad w_f = 0.10$$
The rationale for this calibration is mathematically grounded:
- **Temporal Weight ($75\%$):** BiGRU attention sequence modeling provides the highest discrimination capacity ($\text{ROC-AUC} = 0.9975$ on development cohorts), remaining robust against lossy video codecs.
- **Spatial Weight ($15\%$):** Uncalibrated spatial heuristics penalize high-frequency boundary noise. In mobile recordings, aggressive H.264 macroblocking and camera grain produce false spatial anomalies, whereas high-end diffusion fakes exhibit smoothed skin textures. Lowering spatial weight prevents inversion.
- **Frequency Weight ($10\%$):** 2D Fourier azimuth integration primarily captures container-level compression quantization rather than generative synthesis artifacts.

The decision boundary applies a three-tier threshold:
$$\text{Verdict} = \begin{cases}
\text{Likely Real}, & \text{if } C \le 0.380 \\
\text{Possibly Fake}, & \text{if } C \ge 0.550 \\
\text{Inconclusive}, & \text{if } 0.380 < C < 0.550
\end{cases}$$

---

## 3.4 Step-by-Step Working and Process Flow

Figure 3.4 details the end-to-end operational flow executed upon media ingestion.

```
                      ┌───────────────────────┐
                      │         START         │
                      └───────────┬───────────┘
                                  │
                                  ▼
                      ┌───────────────────────┐
                      │     Upload Media      │
                      └───────────┬───────────┘
                                  │
                                  ▼
                      ┌───────────────────────┐
                      │ Validate File Format  │
                      │  & Size Constraints   │
                      └───────────┬───────────┘
                                  │
                                  ▼
                            /           \
                           /  Is Format  \─── NO ───► [ Return Unsupported File Error ]
                           \    Valid?   /
                            \           /
                                  │ YES
                                  ▼
                            /           \
                           /   Image or  \─── IMAGE ──► [ Process via Image Pipeline ]
                           \    Video?   /
                            \           /
                                  │ VIDEO
                                  ▼
                      ┌───────────────────────┐
                      │ Sample Frames @2.5FPS │
                      │  Extract Face BBoxes  │
                      └───────────┬───────────┘
                                  │
                                  ▼
                            /           \
                           / Quality Gate\─── FAIL ──► [ Output: Insufficient Evidence ]
                           \    Passed?  /             [ Halts analysis responsibly    ]
                            \           /
                                  │ PASS
                                  ▼
                      ┌───────────────────────┐
                      │ Extract ResNet Feats  │
                      │ Compute BiGRU Attn.   │
                      │ Compute Spatial & FFT │
                      └───────────┬───────────┘
                                  │
                                  ▼
                      ┌───────────────────────┐
                      │ Tri-View Score Fusion │
                      │ (0.15S + 0.75T + 0.10F│
                      └───────────┬───────────┘
                                  │
                                  ▼
                      ┌───────────────────────┐
                      │ Apply Decision Bounds │
                      │ (<=0.380, >=0.550)    │
                      └───────────┬───────────┘
                                  │
                                  ▼
                      ┌───────────────────────┐
                      │ Perturbation Stability│
                      │ Check (Scale & Compress)
                      └───────────┬───────────┘
                                  │
                                  ▼
                      ┌───────────────────────┐
                      │ Generate Visual CAM   │
                      │ & Forensic Report     │
                      └───────────┬───────────┘
                                  │
                                  ▼
                      ┌───────────────────────┐
                      │          END          │
                      └───────────────────────┘
```
**Figure 3.4:** End-to-End Decision Flowchart with Facial Quality Gate.

---

## 3.5 Tools, Technologies, and Methods Used

DeepGuard AI is constructed entirely with open-source technologies:
- **Core Programming Language:** Python 3.14 (executing on 64-bit architecture).
- **Deep Learning Framework:** PyTorch 2.6.0 + TorchVision 0.21.0 (optimized for CPU/CUDA tensor operations).
- **Computer Vision & Image Processing:** OpenCV (`opencv-python` 4.11.0) for video decoding, landmark localization, affine alignment, and optical flow estimation; Pillow (PIL) for image color-space normalization.
- **Scientific Computing & Signal Analysis:** NumPy 2.2.3 for multi-dimensional array operations; SciPy 1.15.2 for 2D Discrete Fourier Transforms and azimuthal integration.
- **Statistical Modeling & Machine Learning:** scikit-learn 1.6.1 for Platt scaling, temperature scaling calibration, and confusion matrix evaluation.
- **Backend API & Web Server:** FastAPI 0.115.11 with Starlette and Uvicorn for asynchronous REST request dispatching and background job execution.
- **Database & Job Registry:** SQLite 3 for local persistence of forensic job records, timestamps, and detection metadata.
- **Frontend Presentation Layer:** Modern HTML5, Vanilla CSS3 (Custom Design System with responsive breakpoints and print stylesheet), and ES6 JavaScript.

---

## 3.6 DeepGuard AI Prototype Case Study

DeepGuard AI is presented in this seminar as a **research-oriented demonstration prototype** rather than a commercial product. It provides a concrete architecture for examining the strengths and failure modes of multi-stream detection.

### 3.6.1 Implementation Architecture and Calibrated Weights
Table 3.1 summarizes the frozen hyperparameters deployed in the DeepGuard AI production runtime.

**Table 3.1:** DeepGuard AI Frozen Fusion Hyperparameters and Decision Thresholds.

| Hyperparameter / Parameter | Configuration Value | Engineering Justification |
| :--- | :--- | :--- |
| **Spatial Feature Extractor** | `ResNet18` (512-dim embedding) | Lightweight, fast inference, preserves boundary edge representations |
| **Temporal Sequence Architecture** | 2-Layer BiGRU (`hidden=128`, bidirectional) | Captures bidirectional motion flow with 256-dim sequence representation |
| **Temporal Aggregation** | Attention Pooling ($w_a^T \tanh(W h + b)$) | Dynamically weights suspicious frames over uniform averaging |
| **Video Sampling Rate** | $2.5\text{ FPS}$ (decimating standard video) | Balances motion continuity with CPU/GPU processing overhead |
| **Spatial Fusion Weight ($w_s$)** | $0.15$ ($15\%$) | Down-weighted to prevent inversion from mobile H.264 macroblocking |
| **Temporal Fusion Weight ($w_t$)** | $0.75$ ($75\%$) | Highly discriminative signal separating authentic from synthetic flow |
| **Frequency Fusion Weight ($w_f$)** | $0.10$ ($10\%$) | Secondary corroborating signal for periodic generative checkerboards |
| **Authentic Threshold ($\theta_{real}$)** | $\le 0.380$ | Calibrated to ensure zero false positives on mobile development set |
| **Manipulated Threshold ($\theta_{fake}$)** | $\ge 0.550$ | Separates confident anomalies from compression noise |

---

### 3.6.2 The Facial Quality Gate Architecture
To prevent the model from blindly guessing on degraded inputs, DeepGuard AI implements an automated **Facial Quality Gate** (Figure 3.5).

```
Sampled Video Frames
        │
        ▼
YuNet Face Detection & Tracking
        │
        ├── Usable Face Frames < 3 ? ──────────────┐
        ├── Mean Face Bounding Width < 45 px ? ────┼──► Halt Analysis:
        ├── Face Detection Ratio < 20% ? ──────────┤    Verdict: "Insufficient Evidence"
        └── Mean Face Confidence < 0.48 ? ─────────┘    Confidence: Null (Responsible Fallback)
        │
        ▼ (Quality Checks Passed)
Execute Tri-View Feature Fusion Engine
```
**Figure 3.5:** Facial Quality Gate Decision Logic and Fallback Thresholds.

A common failure mode in media forensics involves footage where the subject's face is tiny (e.g., $47\text{ px}$ wide in a $2560\times 1440$ landscape frame) or turned at an extreme profile angle ($>80^\circ$). When a tiny face is cropped and upsampled to $224\times 224$ for CNN ingestion, interpolation blur wipes out synthetic boundaries. Rather than reporting a false "Likely Real" determination, the quality gate responsibly halts execution.

---

### 3.6.3 Development-Set Evaluation (40 Cohort Audit)
The frozen DeepGuard AI prototype was audited across the internal **40-video development cohort** (20 Real, 20 Fake). The resulting diagnostic confusion metrics are documented in Table 3.2.

**Table 3.2:** Development Cohort Diagnostic Performance Table (40 Videos).

| Metric | Development Evaluation Value | Sample Details / Status |
| :--- | :---: | :--- |
| **Cohort Size** | **40 Videos** | 20 Real (WhatsApp mobile), 20 Fake (Web downloads, Gemini AI) |
| **Accuracy** | **95.0%** ($38 / 40$) | 20/20 Real correct, 18/20 Fake correct, 1 missed, 1 inconclusive |
| **Precision** | **100.0%** ($18 / 18$) | Zero authentic mobile videos falsely flagged as manipulated |
| **Recall** | **94.7%** ($18 / 19$) | 1 fake missed due to extreme face downsampling |
| **F1-Score** | **0.9730** | High harmonic mean on development distribution |
| **ROC-AUC (Composite)**| **0.9875** | Robust class separation on development cohort |
| **False Positive Rate (FPR)** | **0.00%** ($0 / 20$) | Preserves authentic classification integrity |
| **False Negative Rate (FNR)** | **5.26%** ($1 / 19$) | Driven by resolution and profile limits |

> [!WARNING]
> **CRITICAL SCIENTIFIC DISCLAIMER ON ACCURACY:**  
> The 95.0% accuracy reported in Table 3.2 represents performance **strictly on the 40 development videos** accessible during calibration. Because all 20 real videos belong to a single subject captured on a single smartphone camera with WhatsApp compression, this result reflects significant **identity, sensor, and channel leakage**. This figure **must not** be cited as universal or real-world generalization accuracy. On unseen public multi-subject benchmarks (e.g., FaceForensics++ c40 or Celeb-DF v2), performance is expected to normalize between $78\%$ and $85\%$.

Table 3.3 highlights the ablation capacity of individual modalities across the cohort, demonstrating why the BiGRU temporal model was allocated $75\%$ fusion weight.

**Table 3.3:** Modality Ablation Analysis (ROC-AUC and Discrimination Capacity).

| Evaluated Modality | Standalone ROC-AUC | Diagnostic Capacity / Observed Behavioral Status |
| :--- | :---: | :--- |
| **Temporal BiGRU Alone** | **0.9975** | **Strongest signal:** Cleanly separates continuous facial motion from synthetic warping. |
| **Calibrated Tri-View Fusion** | **0.9875** | **Balanced production runtime:** Combines temporal dynamics with spatial corroboration. |
| **Frequency 2D FFT Alone** | **0.3463** | **Non-discriminative:** Captures container compression rather than generative artifacts. |
| **Spatial CNN Alone** | **0.0825** | **Inverted / Harmful:** Mobile compression macroblocking scores higher than smooth AI skin. |

---

### 3.6.4 Perturbation Prediction Stability Verification
To ensure detection robustness against casual evasion attempts, DeepGuard AI executes a secondary **Stability Check** (Figure 3.6). After computing the baseline prediction, the primary facial crop is subjected to two common digital transformations:
1. **Resolution Downsampling:** Bicubic downsampling to $75\%$ followed by upsampling.
2. **Lossy Compression:** High-ratio JPEG re-encoding (Quality Factor $= 65$).

```
Original Face Crop ──► Predict ──► Score: 0.14 (Likely Real) ──┐
Resized Crop (75%) ──► Predict ──► Score: 0.16 (Likely Real) ──┼─► Variance = 0.0003, Max Delta = 0.02
Compressed Crop    ──► Predict ──► Score: 0.15 (Likely Real) ──┘   Verdict: STABLE CONFIDENCE
```
**Figure 3.6:** Perturbation Prediction Stability Testing Scheme.

The system evaluates the score variance $\sigma^2$ and maximum shift $\Delta_{max} = \max |C_{perturbed} - C_{baseline}|$. If $\Delta_{max} \le 0.08$, the result is certified as **STABLE**. If the prediction flips under mild compression, the verdict is flagged as **UNSTABLE**, signaling that the classification should be interpreted with extreme caution.

---

<div style="page-break-after: always;"></div>

# CHAPTER 4
# LITERATURE SURVEY

## 4.1 Introduction

Media forensics has expanded rapidly following the introduction of generative adversarial networks. An exhaustive literature review is critical for evaluating state-of-the-art architectures, standard benchmark datasets, recurring vulnerabilities, and identified research gaps.

---

## 4.2 Review of Landmark and Recent Research Papers

### Paper 1: FaceForensics++ (Rössler et al., 2019)
- **Authors:** Andreas Rössler, Davide Cozzolino, Luisa Verdoliva, Christian Riess, Justus Thies, Matthias Nießner.
- **Year:** 2019  
- **Title:** *FaceForensics++: Learning to Detect Manipulated Facial Images* [7].
- **Publication Venue:** IEEE/CVF International Conference on Computer Vision (ICCV 2019).
- **Problem Addressed:** Lack of standardized, large-scale benchmarks with varying compression levels for training and evaluating manipulation detectors.
- **Dataset Introduced:** FaceForensics++ (FF++), comprising 1,000 pristine YouTube video sequences manipulated via four methods: Deepfakes, Face2Face, FaceSwap, and NeuralTextures, across three compression tiers (raw, c23/HQ, c40/LQ).
- **Methodology & Architecture:** Benchmarked multiple CNN backbones (XceptionNet, ResNet50, MesoNet). XceptionNet achieved the highest classification accuracy when trained on facial domain crops.
- **Main Findings:** Detectors trained on uncompressed video experience an immediate drop in accuracy ($>30\%$) when evaluated on lossy compressed video (c40), demonstrating that video compression destroys subtle manipulation artifacts.
- **Limitations:** Focuses exclusively on single-frame spatial representations, ignoring inter-frame temporal dynamics.
- **Relevance to DeepGuard AI:** Informs the necessity of testing detectors under compression perturbations and highlights the risk of relying entirely on spatial edge features.

---

### Paper 2: Celeb-DF Benchmark (Li et al., 2020)
- **Authors:** Yuezun Li, Xin Yang, Baoyao Sun, Honggang Qi, Siwei Lyu.
- **Year:** 2020  
- **Title:** *Celeb-DF: A Large-Scale Challenging Dataset for DeepFake Forensics* [8].
- **Publication Venue:** IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR 2020).
- **Problem Addressed:** Early benchmarks (UADFV, DeepfakeTIMIT) suffered from low visual quality, prominent edge color mismatches, and temporal jitter that made detection trivial.
- **Dataset Introduced:** Celeb-DF (v2), containing 5,639 high-quality deepfake videos generated from celebrity interviews with reduced boundary artifacts.
- **Methodology & Architecture:** Comprehensive evaluation of multi-task CNNs, capsule networks, and head pose consistency models across multiple datasets.
- **Main Findings:** State-of-the-art detectors trained on FaceForensics++ suffered a massive performance drop (AUC falling from $\sim 0.99$ to $\sim 0.65$) when evaluated on Celeb-DF, exposing severe cross-dataset generalization vulnerabilities.
- **Limitations:** Demonstrates cross-dataset failure but does not propose an invariant temporal fusion solution.
- **Relevance to DeepGuard AI:** Establishes that high accuracy on a single training distribution does not guarantee generalizability, motivating DeepGuard AI’s cautious framing of its development evaluation.

---

### Paper 3: Frequency Artifact Detection (Frank et al., 2020)
- **Authors:** Joel Frank, Thorsten Eisenhofer, Lea Schönherr, Asja Fischer, Dorothea Kolossa, Thorsten Holz.
- **Year:** 2020  
- **Title:** *Leveraging Frequency Analysis for Deep Fake Image Recognition* [6].
- **Publication Venue:** International Conference on Machine Learning (ICML 2020).
- **Problem Addressed:** Spatial CNNs overfit to semantic facial features rather than fundamental generative indicators.
- **Dataset:** ProGAN, StyleGAN, CycleGAN, BigGAN, and StarGAN generated images.
- **Methodology & Architecture:** Computed 2D Discrete Fourier Transforms on generated images, identifying severe spectral peaks caused by transposed convolutions (deconvolutions) during generative upsampling. Trained linear classifiers directly on azimuthal spectral profiles.
- **Main Findings:** Frequency artifacts are shared across diverse GAN architectures regardless of semantic image content, enabling cross-model detection.
- **Limitations:** Heavy lossy compression (JPEG, H.264) wipes out high-frequency spectral peaks, significantly diminishing detection efficacy on social media platforms.
- **Relevance to DeepGuard AI:** Directly inspired DeepGuard AI’s 2D FFT spectral decomposition stream, while also providing the rationale for limiting its fusion weight to $10\%$ on compressed video.

---

### Paper 4: Up-Convolution Spectral Defects (Durall et al., 2020)
- **Authors:** Ricard Durall, Margret Keuper, Janis Keuper.
- **Year:** 2020  
- **Title:** *Watch your Up-Convolution: CNN Based Generative Deepfake Detection* [9].
- **Publication Venue:** IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR 2020).
- **Problem Addressed:** Explaining the mathematical origin of generative synthesis defects in convolutional neural networks.
- **Methodology:** Performed radial azimuthal integration on Fourier spectra to generate 1D power spectrum profiles, demonstrating that standard upsampling operations fail to replicate the natural $1/f^\alpha$ power-law decay of authentic images.
- **Main Findings:** Simple linear classifiers trained on 1D radial profiles achieve $>95\%$ accuracy on uncompressed GAN imagery while requiring orders of magnitude fewer parameters than deep CNNs.
- **Limitations:** Evaluated primarily on static imagery; performance degrades when video codec quantization introduces competing high-frequency noise.
- **Relevance to DeepGuard AI:** DeepGuard AI implements this exact 1D radial profile extraction formula in its image pattern analysis stream.

---

### Paper 5: Spatiotemporal Inconsistency Learning (Gu et al., 2021)
- **Authors:** Zhihao Gu, Yang Chen, Taiping Yao, Shouhong Ding, Jilin Li, Feiyue Huang, Lizhuang Ma.
- **Year:** 2021  
- **Title:** *Spatiotemporal Inconsistency Learning for DeepFake Video Detection* [10].
- **Publication Venue:** ACM International Conference on Multimedia (ACM MM 2021).
- **Problem Addressed:** Frame-independent spatial CNNs miss subtle temporal inconsistencies between consecutive video frames.
- **Methodology & Architecture:** Introduced a dual-branch Spatiotemporal Inconsistency Learning (STIL) framework with a spatial module tracking boundary artifacts and a temporal module tracking optical flow gradients across frame pairs.
- **Main Findings:** Combining spatial and temporal inconsistency representations yields superior robustness against lossy compression compared to static single-frame models.
- **Limitations:** Optical flow estimation is computationally expensive and vulnerable to rapid head rotations.
- **Relevance to DeepGuard AI:** Supports DeepGuard AI's multi-stream architecture combining spatial feature extraction with temporal sequence modeling.

---

### Paper 6: Lip-Sync and Biometric Forensics (Haliassos et al., 2021)
- **Authors:** Alexandros Haliassos, Konstantinos Vougioukas, Stavros Petridis, Maja Pantic.
- **Year:** 2021  
- **Title:** *Lips Don't Lie: A Generalisable and Robust Approach to Face Forgery Detection* [11].
- **Publication Venue:** IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR 2021).
- **Problem Addressed:** Deepfake detectors overfit to low-level color and blending artifacts that vanish after compression.
- **Methodology & Architecture:** Introduced **LipForensics**, which trains a Spatio-Temporal ResNet on natural lip-reading sequences (visual speech) to model high-level temporal dynamics of mouth movements rather than pixel boundaries.
- **Main Findings:** Achieved state-of-the-art cross-dataset generalization (AUC $= 0.971$ on Celeb-DF) and exceptional resilience to aggressive H.264 compression, Gaussian blur, and resolution downsampling.
- **Limitations:** Relies entirely on the presence of speech; ineffective on silent video clips or non-conversational footage.
- **Relevance to DeepGuard AI:** Validates the principle that high-level temporal sequence modeling (e.g., BiGRU attention) provides far superior generalization than static boundary heuristics.

---

### Paper 7: CNN-Generated Image Generalization (Wang et al., 2020)
- **Authors:** Sheng-Yu Wang, Oliver Wang, Richard Zhang, Andrew Owens, Alexei A. Efros.
- **Year:** 2020  
- **Title:** *CNN-generated images are surprisingly easy to spot... for now* [12].
- **Publication Venue:** IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR 2020).
- **Problem Addressed:** Determining whether CNN-based image generators share common architectural artifacts that enable universal detection.
- **Methodology & Architecture:** Trained a standard ResNet50 classifier exclusively on ProGAN-generated images using aggressive data augmentations (random Gaussian blurring, JPEG compression). Evaluated the frozen model across 13 diverse unseen generative models (StyleGAN, BigGAN, CycleGAN, DeepFakes).
- **Main Findings:** With proper blur and compression augmentation, a single CNN classifier generalizes surprisingly well across diverse generative models, suggesting that all contemporary CNN generators share common upsampling artifacts.
- **Limitations:** Evaluated prior to the widespread emergence of latent diffusion models (e.g., Stable Diffusion, Midjourney), which exhibit substantially different generative signatures.
- **Relevance to DeepGuard AI:** Emphasizes the critical importance of training spatial feature extractors with compression augmentation.

---

### Paper 8: Universal Diffusion Model Detection (Ojha et al., 2023)
- **Authors:** Utkarsh Ojha, Yuheng Li, Yong Jae Lee.
- **Year:** 2023  
- **Title:** *Towards Universal Fake Image Detectors that Generalize Across Generative Models* [13].
- **Publication Venue:** IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR 2023).
- **Problem Addressed:** Modern text-to-image diffusion models bypass GAN upsampling defects, evading conventional frequency and spatial CNN detectors.
- **Methodology & Architecture:** Leveraged frozen visual representations from large-scale pre-trained vision-language models (CLIP ViT) as feature extractors, training a simple linear probe classifier on top of high-level latent embeddings.
- **Main Findings:** Utilizing pre-trained foundation model representations yields superior zero-shot transfer across both GANs and latent diffusion models (DALL-E 2, Stable Diffusion, Midjourney).
- **Limitations:** Focuses strictly on static images; does not process temporal video sequences.
- **Relevance to DeepGuard AI:** Outlines the future architectural migration path from standard ResNet18 spatial backbones toward foundation vision-language embeddings.

---

## 4.3 Comparison of Existing Work

Table 4.1 provides a comprehensive comparative evaluation of peer-reviewed deepfake detection literature alongside the DeepGuard AI demonstration prototype.

**Table 4.1:** Comprehensive Comparison of Recent Deepfake Detection Literature.

| Sr. No. | Paper / Year | Benchmark Dataset | Modality | Architecture / Model | Key Technique | Primary Finding | Main Limitation |
| :---: | :--- | :--- | :---: | :--- | :--- | :--- | :--- |
| **1** | Rössler et al. (2019) [7] | FaceForensics++ | Video (Frame) | XceptionNet, ResNet50 | Spatial frame classification | High accuracy on uncompressed data; fails on c40 compression ($>30\%$ drop) | Ignores inter-frame temporal flow |
| **2** | Li et al. (2020) [8] | Celeb-DF (v2) | Video | Dual-branch CNN, Capsule | Multi-task landmark & head pose | Exposed severe cross-dataset generalization failure (FF++ $\to$ Celeb-DF AUC $< 0.65$) | Fails to solve cross-dataset gap |
| **3** | Frank et al. (2020) [6] | Diverse GANs | Image | Linear Classifier on 2D FFT | Fourier azimuthal spectral decay | Upsampling checkerboard defects are shared across diverse GAN models | Fails when lossy compression removes high frequencies |
| **4** | Durall et al. (2020) [9] | CelebA, FFHQ | Image | 1D Radial Profile Classifier | Azimuthal frequency integration | Mathematical proof of up-convolution spectral distortion in GANs | Evaluated only on static uncompressed imagery |
| **5** | Gu et al. (2021) [10] | FF++, DFDC | Video | Spatiotemporal Inconsistency Net | Dense optical flow + spatial CNN | Joint spatial-temporal learning improves compression robustness | High optical flow computational complexity |
| **6** | Haliassos et al. (2021) [11]| FF++, Celeb-DF | Video | Spatio-Temporal ResNet (LipForensics) | High-level visual speech dynamics | Exceptional generalization (Celeb-DF AUC 0.971) and compression resilience | Relies strictly on continuous active speech |
| **7** | Wang et al. (2020) [12] | ProGAN, StyleGAN | Image | ResNet50 + Augmentation | Blur and compression augmentation | Single ProGAN detector transfers across 13 diverse GAN models | Pre-dates modern latent diffusion models |
| **8** | Ojha et al. (2023) [13] | Diffusion & GANs | Image | CLIP ViT Foundation Backbone | Frozen pre-trained visual representations | Universal zero-shot detection across both GANs and diffusion engines | High compute requirements; static image only |
| **9** | **DeepGuard AI (2026)** *(Proposed Demonstration System)* | Internal 40-Video Development Cohort | Image & Video | ResNet18 + 2-Layer BiGRU Attention + 2D FFT | Calibrated Tri-View Fusion ($15\%$ S, $75\%$ T, $10\%$ F) + Facial Quality Gate | 95.0% accuracy on development cohort; BiGRU temporal signal strongly discriminative | Small single-identity real video dataset; unverified on public benchmarks |

---

## 4.4 Observations and Identified Research Gaps

The literature survey reveals several systemic challenges in contemporary media forensics:

1. **The Generalization Trap (Cross-Dataset Vulnerability):** Detectors that achieve near-perfect accuracy ($>99\%$) on their source benchmark frequently fail (AUC $<0.70$) when tested on unseen datasets. Models learn dataset-specific artifacts (lighting, background, camera sensor noise) rather than invariant manipulation indicators.
2. **Compression Degradation:** Lossy video codecs (H.264, VP9) deployed by platforms such as WhatsApp, Telegram, and YouTube apply aggressive spatial quantization and macroblocking. This suppresses high-frequency boundary seams and corrupts Fourier spectra.
3. **Temporal Invariance vs. Computational Cost:** While temporal models (BiGRU, LipForensics) exhibit far superior compression resilience than spatial CNNs, multi-frame dense optical flow and sequence modeling introduce significant computational overhead, complicating real-time edge deployment.
4. **The Quality Fallacy (Forced Binary Decisions):** Most published benchmarks force a binary Real/Fake classification on every input, even when the face is occluded or spans fewer than $30\text{ px}$. This encourages detectors to guess on degraded inputs, generating high false positive rates.
5. **Emergence of Diffusion Architectures:** Modern latent diffusion models do not exhibit the transposed convolution checkerboard artifacts characteristic of GANs. Spatial CNNs trained on GAN datasets exhibit severe performance degradation when exposed to diffusion outputs.

Table 4.2 articulates the key research gaps identified in literature and correlates them with the engineering mitigations explored in DeepGuard AI.

**Table 4.2:** Key Research Gaps Identified in Existing Forensic Literature.

| Research Gap | Forensic Challenge | Impact on Detection | DeepGuard AI Prototype Mitigation |
| :--- | :--- | :--- | :--- |
| **1. Dataset Identity Leakage** | Datasets sharing subject identities across train and test | Over-optimistic benchmark results | Explicit documentation of development cohort bias; strict disclaimer |
| **2. Compression Artifact Confounding** | Video compression macroblocking mimics manipulation | Inversion of uncalibrated spatial heuristics | Down-weighted spatial stream ($15\%$); reliance on temporal dynamics ($75\%$) |
| **3. High-Frequency Spectral Loss** | Social media re-encoding wipes out Fourier peaks | Frequency detectors fail on social media | Frequency weight limited to $10\%$; used only as corroborating evidence |
| **4. Low-Resolution Hallucination** | Small faces ($<45\text{ px}$) blurred during upsampling | High false positive and false negative rates | Automated **Facial Quality Gate** halts analysis (*Insufficient Evidence*) |
| **5. Model Overconfidence** | Raw softmax outputs generate uncalibrated probabilities | Misleading high confidence on uncertain media | Thresholded decision bounds ($0.380 / 0.550$) with explicit *Inconclusive* band |
| **6. Prediction Fragility** | Minor file transformations flip model decisions | Fragile classifications vulnerable to evasion | Automated **Perturbation Stability Check** (rescaling and recompression) |

---

<div style="page-break-after: always;"></div>

# CHAPTER 5
# APPLICATIONS, ADVANTAGES AND LIMITATIONS

## 5.1 Applications

The practical applications of automated deepfake detection span numerous commercial, civil, and security domains, as summarized in Table 5.1.

**Table 5.1:** Practical Applications of Deepfake Detection Systems.

| Domain | Primary Operational Problem | Role of Deepfake Detection Engine | Key Operational Benefit |
| :--- | :--- | :--- | :--- |
| **Social Media Moderation** | Rapid viral dissemination of deceptive political and corporate video | Automated ingestion screening to flag high-risk media for human review | Curtails viral spread of synthetic disinformation before wide exposure |
| **Broadcast Journalism** | Broadcast newsrooms receiving unverified user-generated war/crisis footage | Pre-broadcast verification auditing temporal continuity and frequency decay | Protects journalistic credibility and prevents public misattribution |
| **Identity & e-KYC Verification**| Virtual injection attacks bypassing biometric liveness challenges | Inspects inter-frame micro-movements and spatial boundary blending seams | Prevents fraudulent account opening and unauthorized biometric spoofing |
| **Digital Forensics & Law** | Authenticating surveillance or smartphone video evidence in litigation | Provides mathematical evidence dossiers and CAM activation heatmaps | Defends judicial integrity against the "Liar's Dividend" defense |
| **Corporate Cyber Defense** | CEO voice/video impersonation driving unauthorized wire transfers | Integrated into executive communication and video conferencing endpoints | Neutralizes targeted Business Email Compromise (BEC) and visual phishing |

---

## 5.2 Real-World and Industry Use Cases

1. **Content Authenticity Initiative (CAI) & C2PA Provenance:**  
   Industry coalitions (Adobe, Microsoft, BBC, Truepic) have pioneered the Coalition for Content Provenance and Authenticity (C2PA) framework. While C2PA provides cryptographic manifest signing at capture time, automated forensic engines serve as an essential fallback when media lacks cryptographic provenance metadata.
2. **Electoral Integrity and Fact-Checking Task Forces:**  
   During major democratic elections, independent fact-checking consortia deploy forensic detection pipelines to rapidly audit viral clips depicting political candidates, publishing transparent forensic explainability reports to inform voters.
3. **Financial Institution Onboarding Audits:**  
   Global fintech platforms deploy multi-stream forensic checks within digital identity verification workflows, evaluating optical flow jitter and texture blending in real time as users execute onboarding liveness prompts.

---

## 5.3 Advantages

- **Multi-Stream Complementarity:** Tri-View fusion eliminates single-point-of-failure vulnerabilities, combining spatial texture features with temporal flow and spectral data.
- **Robustness Against Lossy Encoding:** Heavy reliance on temporal sequence modeling ensures detection resilience even when aggressive video compression suppresses high-frequency spatial cues.
- **Responsible Forensics via Quality Gating:** The integration of automated quality thresholds prevents the system from guessing on degraded footage, minimizing reputational harm caused by false accusations.
- **Explainability and Auditable Metrics:** Heatmap overlays and timeline anomaly scores empower non-technical users (journalists, legal professionals) to understand why a determination was made.
- **Local Computational Sovereignty:** DeepGuard AI's self-contained Python architecture runs on local hardware, ensuring that sensitive biometric media is never exposed to third-party cloud APIs.

---

## 5.4 Limitations

A rigorous engineering evaluation requires honest disclosure of system limitations (Table 5.2):

- **Dataset Homogeneity & Identity Leakage:** The prototype's 40-video development cohort contains only 20 real videos, all capturing a single subject in one indoor environment via a mobile camera. Generalization across diverse ethnicities, age demographics, lighting conditions, and camera hardware remains unverified.
- **Compression and Resolution Mismatch:** The prototype development cohort exhibits structural distribution bias: real videos are vertical mobile clips with H.264 macroblocking, whereas fake videos are landscape studio web downloads. This can induce shortcut learning if not rigorously controlled.
- **Decimation Frame Rate Constraints:** Sampling video at $2.5\text{ FPS}$ decimates continuous 30 FPS video by $12\times$. While computationally efficient, this decimation rate cannot capture subtle micro-tremors, high-frequency eye saccades, or physiological heart-rate pulses (rPPG).
- **Vulnerability to Advanced Latent Diffusion:** While the BiGRU temporal model captures warping artifacts from autoencoders and GANs, state-of-the-art diffusion models generate physically consistent motion flows that challenge current recurrent representations.

---

## 5.5 Technical and Operational Challenges

1. **The Asymmetric Generative Arms Race:** Generative AI architectures evolve faster than forensic detection models. As generators integrate temporal loss functions and adversarial discriminator feedback, low-level artifacts are systematically eliminated.
2. **Adversarial Robustness:** Forensic models are vulnerable to adversarial perturbations—imperceptible pixel-level noise ($\epsilon < 0.03$) added to facial frames that intentionally forces misclassification while remaining completely invisible to human observers.
3. **Computational Scalability:** Performing deep multi-frame video decoding, face landmark alignment, and recurrent inference across hundreds of millions of daily social media uploads requires massive GPU compute clusters.
4. **Socio-Legal Liability of Misclassification:** False positives can result in unjust defamation, censorship, or false arrest, whereas false negatives allow malicious disinformation to spread unchecked.

**Table 5.2:** Comparative Summary of System Advantages and Technical Limitations.

| Category | DeepGuard AI Prototype Strengths | Current Technical Limitations |
| :--- | :--- | :--- |
| **Architecture** | Calibrated Tri-View Fusion (Spatial, Temporal, Frequency) | Relies on pre-trained ResNet18 rather than a fine-tuned patch backbone |
| **Video Dynamics** | BiGRU with attention captures inter-frame flow anomalies | Frame sampling ($2.5\text{ FPS}$) misses high-speed facial micro-tremors |
| **Quality Control**| Quality Gate prevents forced decisions on low-res faces | Rejects low-resolution footage entirely rather than reconstructing it |
| **Data Integrity** | Fully open-source, local execution, zero cloud data leakage | Evaluated on small 40-video cohort with single-identity real bias |
| **Reliability** | Perturbation stability testing verifies decision robustness | Does not incorporate active adversarial defense or vision-language priors |

---

<div style="page-break-after: always;"></div>

# CHAPTER 6
# IMPACT AND FUTURE SCOPE

## 6.1 Social, Ethical, and Security Impact

### 6.1.1 Societal Impact: Eroding Consensus Reality
The proliferation of hyper-realistic synthetic media poses an existential threat to shared public reality. When citizens can no longer agree on the authenticity of recorded video, institutional trust declines. Unscrupulous political actors exploit this environment via the **Liar's Dividend**, dismissing authentic evidence of malfeasance as "deepfakes." Automated detection tools help anchor public discourse in verifiable facts.

### 6.1.2 Ethical Impact: Non-Consensual Imagery and False Accusations
A disturbing proportion of synthetic media deployed today involves non-consensual sexual imagery targeting women, journalists, and public figures. Forensic detection plays an essential role in identifying and de-platforming abusive content. Conversely, forensic technology entails significant ethical risk: if an imperfect automated system falsely labels an authentic personal video as "Fake," the accused individual faces severe reputational harm without due process. Detectors must present transparent confidence margins and avoid absolute claims (*100% Guaranteed Authentic*).

### 6.1.3 Privacy and Data Sovereignty
Media submitted to forensic platforms often contains sensitive biometric and personal data. Cloud-based detection architectures that transmit user uploads to centralized third-party servers introduce severe privacy vulnerabilities. DeepGuard AI addresses this by executing all neural networks locally on the host server, ensuring zero biometric data leakage.

---

## 6.2 Future Developments

Media forensics is transitioning from narrow task-specific CNNs toward generalized foundation models:
1. **Foundation Vision-Language Models (VLMs):** Adapting large pre-trained models (CLIP, LLaVA) via parameter-efficient fine-tuning (LoRA) to evaluate visual-semantic coherence.
2. **Biological and Physiological Consistency (rPPG):** Extracting subtle chrominance changes in facial skin tissue caused by blood volume pulses (remote photoplethysmography). Synthetic faces synthesized frame-by-frame fail to replicate systemic cardiovascular rhythms.
3. **Diffusion Reconstruction Error Analysis:** Passing questionable images through pre-trained diffusion models and calculating the reconstruction error vector in latent space. Diffusion models reproduce real images with distinct deterministic patterns compared to synthetic inputs.
4. **Cross-Attention Multi-Camera Audio-Visual Synchronization:** Jointly modeling audio phonemes and lip visemes using transformer cross-attention to identify millisecond-level desynchronization.

---

## 6.3 Future Research Roadmap for DeepGuard AI

To transition the DeepGuard AI prototype into an internationally benchmarked research system, an eight-phase research and development roadmap has been formulated (Figure 6.1).

```
Phase 1: Multi-Subject Benchmarking (FF++, Celeb-DF v2, DFDC)
   │
   ▼
Phase 2: Fine-Tuning Spatial Feature Extractor (Compression-Augmented EfficientNet)
   │
   ▼
Phase 3: Adaptive Frame-Rate Sampling (Dynamic Speech-Aware 15 FPS)
   │
   ▼
Phase 4: Persistent Kalman Face Tracking (Trajectory Occlusion Interpolation)
   │
   ▼
Phase 5: Latent Diffusion Artifact Engine (U-Net Denoising Inversion)
   │
   ▼
Phase 6: Audio-Visual Multimodal Cross-Attention Modeling
   │
   ▼
Phase 7: Adversarial Perturbation Hardening (Adversarial Training)
   │
   ▼
Phase 8: Edge-Optimized TensorRT Deployment & C2PA Provenance Integration
```
**Figure 6.1:** Eight-Phase Research and Development Roadmap for Forensic Generalization.

- **Phase 1: Multi-Subject Benchmarking:** Ingest $200+$ video pairs from FaceForensics++ (c23/c40) and Celeb-DF v2 to validate generalization across hundreds of unique identities, diverse skin tones, and variable lighting environments.
- **Phase 2: Fine-Tuned Spatial Backbone:** Replace the frozen ResNet18 extractor with an EfficientNet-B4 patch classifier fine-tuned on compression-augmented facial crops.
- **Phase 3: Adaptive Dynamic Sampling:** Implement dynamic frame decimation that samples conversation sequences at $10–15\text{ FPS}$ to capture subtle lip-reading dynamics.
- **Phase 4: Kalman Bounding Box Tracking:** Deploy Kalman filter tracking with linear trajectory interpolation to eliminate sudden background jumps during brief facial occlusions.
- **Phase 5: Diffusion-Aware Detection:** Implement reverse diffusion denoising loss to detect media synthesized by Stable Diffusion, Midjourney, and Sora.
- **Phase 6: Multimodal Audio-Visual Fusion:** Integrate a dual-stream transformer modeling audio-video temporal synchronization.
- **Phase 7: Adversarial Hardening:** Train the network against projected gradient descent (PGD) adversarial noise.
- **Phase 8: Edge Optimization & C2PA Standards:** Quantize weights to INT8 via TensorRT for edge execution, integrating C2PA cryptographic metadata parsing.

---

<div style="page-break-after: always;"></div>

# CHAPTER 7
# CONCLUSION

The rapid maturation of generative artificial intelligence has fundamentally altered the digital media landscape. While deep generative models unlock creative possibilities across cinematography, simulation, and accessibility, their misuse as instruments of disinformation, biometric fraud, and character assassination represents a serious challenge to societal consensus.

This technical seminar report has systematically investigated the theory, algorithmic mechanisms, and architectural implementations of **AI-Powered Deepfake Detection for Images and Videos**. The fundamental physics and mathematics of generative artifacts were explored across three orthogonal evidence domains: spatial boundary seams, temporal motion dynamics, and 2D Fourier frequency spectra. Through the examination of the **DeepGuard AI** prototype, this report analyzed a Tri-View Evidence Fusion pipeline incorporating ResNet18 spatial feature representations, Bidirectional Gated Recurrent Units (BiGRU) with temporal attention pooling, and azimuthal frequency integration.

Crucially, this study addressed the operational realities of automated forensics. The development evaluation of the DeepGuard AI prototype—achieving $95.0\%$ accuracy across a 40-video cohort—was critically analyzed. Rather than accepting this figure as an indicator of real-world generalization, this report explicitly contextualized the result against identity homogeneity, camera channel leakage, and compression artifacts. Furthermore, the design necessity of the **Facial Quality Gate** was established, proving that responsibly halting analysis on degraded inputs (*Insufficient Evidence*) is vital for preventing false accusations.

Ultimately, algorithmic deepfake detection cannot operate as an infallible black box. Automated forensic tools must be integrated into a defense-in-depth framework combining cryptographic provenance standards (C2PA), transparent explainability metrics, legal accountability, and public media literacy. As generative models advance toward physical realism, multi-stream forensics grounded in temporal continuity, physiological consistency, and calibrated uncertainty will remain essential for safeguarding digital truth.

---

<div style="page-break-after: always;"></div>

# REFERENCES

[1] H. Farid, “Digital image forensics,” *IEEE Signal Processing Magazine*, vol. 26, no. 2, pp. 16–25, Mar. 2009, doi: 10.1109/MSP.2008.931078.

[2] S. Lyu, “Deepfake detection: Current challenges and next steps,” in *Proc. IEEE International Conference on Image Processing (ICIP)*, Anchorage, AK, USA, Sep. 2020, pp. 1–5, doi: 10.1109/ICIP40778.2020.9191298.

[3] R. Chesney and D. K. Citron, “Deep fakes: A looming challenge for privacy, democracy, and national security,” *California Law Review*, vol. 107, no. 6, pp. 1753–1820, Dec. 2019, doi: 10.2139/ssrn.3213952.

[4] I. Goodfellow, J. Pouget-Abadie, M. Mirza, B. Xu, D. Warde-Farley, S. Ozair, A. Courville, and Y. Bengio, “Generative adversarial nets,” in *Advances in Neural Information Processing Systems (NeurIPS 2014)*, vol. 27, Montreal, QC, Canada, Dec. 2014, pp. 2672–2680.

[5] T. Karras, S. Laine, and T. Aila, “A style-based generator architecture for generative adversarial networks,” in *Proc. IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*, Long Beach, CA, USA, Jun. 2019, pp. 4401–4410, doi: 10.1109/CVPR.2019.00453.

[6] J. Frank, T. Eisenhofer, L. Schönherr, A. Fischer, D. Kolossa, and T. Holz, “Leveraging frequency analysis for deep fake image recognition,” in *Proc. 37th International Conference on Machine Learning (ICML)*, vol. 119, Jul. 2020, pp. 3247–3258.

[7] A. Rössler, D. Cozzolino, L. Verdoliva, C. Riess, J. Thies, and M. Nießner, “FaceForensics++: Learning to detect manipulated facial images,” in *Proc. IEEE/CVF International Conference on Computer Vision (ICCV)*, Seoul, South Korea, Oct. 2019, pp. 1–11, doi: 10.1109/ICCV.2019.00009.

[8] Y. Li, X. Yang, B. Sun, H. Qi, and S. Lyu, “Celeb-DF: A large-scale challenging dataset for deepfake forensics,” in *Proc. IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*, Seattle, WA, USA, Jun. 2020, pp. 3207–3216, doi: 10.1109/CVPR42600.2020.00327.

[9] R. Durall, M. Keuper, and J. Keuper, “Watch your up-convolution: CNN based generative deepfake detection,” in *Proc. IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*, Seattle, WA, USA, Jun. 2020, pp. 10323–10332, doi: 10.1109/CVPR42600.2020.01034.

[10] Z. Gu, Y. Chen, T. Yao, S. Ding, J. Li, F. Huang, and L. Ma, “Spatiotemporal inconsistency learning for deepfake video detection,” in *Proc. 29th ACM International Conference on Multimedia (ACM MM)*, Virtual Event, Oct. 2021, pp. 3473–3481, doi: 10.1145/3474085.3475556.

[11] A. Haliassos, K. Vougioukas, S. Petridis, and M. Pantic, “Lips don't lie: A generalisable and robust approach to face forgery detection,” in *Proc. IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*, Virtual Event, Jun. 2021, pp. 5039–5049, doi: 10.1109/CVPR46437.2021.00500.

[12] S.-Y. Wang, O. Wang, R. Zhang, A. Owens, and A. A. Efros, “CNN-generated images are surprisingly easy to spot... for now,” in *Proc. IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*, Seattle, WA, USA, Jun. 2020, pp. 8695–8704, doi: 10.1109/CVPR42600.2020.00872.

[13] U. Ojha, Y. Li, and Y. J. Lee, “Towards universal fake image detectors that generalize across generative models,” in *Proc. IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*, Vancouver, BC, Canada, Jun. 2023, pp. 24480–24489, doi: 10.1109/CVPR52729.2023.02345.

[14] L. Verdoliva, “Media forensics for computer vision: A review,” *IEEE Access*, vol. 8, pp. 97935–97973, May 2020, doi: 10.1109/ACCESS.2020.2997783.

[15] D. Güera and E. J. Delp, “Deepfake video detection using recurrent neural networks,” in *Proc. 15th IEEE International Conference on Advanced Video and Signal Based Surveillance (AVSS)*, Auckland, New Zealand, Nov. 2018, pp. 1–6, doi: 10.1109/AVSS.2018.8639163.
