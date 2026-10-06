"""
Script to build the official submission-ready VEC-232-CSC Technical Seminar Report Word (.docx) document.
Formatted to SPPU & Dr. D. Y. Patil Technical Campus Department of Computer Science standards.
"""

import os
import docx
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn

def set_cell_background(cell, fill_hex):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    tcPr.append(shd)

def set_cell_margins(cell, top=100, bottom=100, left=150, right=150):
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = parse_xml(f'''
        <w:tcMar {nsdecls("w")}>
            <w:top w:w="{top}" w:type="dxa"/>
            <w:bottom w:w="{bottom}" w:type="dxa"/>
            <w:left w:w="{left}" w:type="dxa"/>
            <w:right w:w="{right}" w:type="dxa"/>
        </w:tcMar>
    ''')
    tcPr.append(tcMar)

def create_report():
    doc = docx.Document()

    # Set Margins (Standard SPPU Seminar / Thesis: Left 1.5 in, Right 1.0 in, Top 1.0 in, Bottom 1.0 in)
    sections = doc.sections
    for section in sections:
        section.top_margin = Inches(1.0)
        section.bottom_margin = Inches(1.0)
        section.left_margin = Inches(1.5)
        section.right_margin = Inches(1.0)
        section.page_width = Inches(8.27)  # A4
        section.page_height = Inches(11.69)

    # Styles Setup
    normal_style = doc.styles['Normal']
    normal_style.font.name = 'Times New Roman'
    normal_style.font.size = Pt(12)
    normal_style.font.color.rgb = RGBColor(0x11, 0x18, 0x27)
    normal_style.paragraph_format.line_spacing = 1.5
    normal_style.paragraph_format.space_after = Pt(6)
    normal_style.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY

    def add_p(text, bold=False, italic=False, align=WD_ALIGN_PARAGRAPH.JUSTIFY, size=12, space_before=0, space_after=6):
        p = doc.add_paragraph()
        p.alignment = align
        p.paragraph_format.space_before = Pt(space_before)
        p.paragraph_format.space_after = Pt(space_after)
        p.paragraph_format.line_spacing = 1.5
        run = p.add_run(text)
        run.font.name = 'Times New Roman'
        run.font.size = Pt(size)
        run.font.bold = bold
        run.font.italic = italic
        return p

    def add_h1(text):
        doc.add_page_break()
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        p.paragraph_format.space_before = Pt(18)
        p.paragraph_format.space_after = Pt(12)
        run = p.add_run(text)
        run.font.name = 'Times New Roman'
        run.font.size = Pt(16)
        run.font.bold = True
        run.font.color.rgb = RGBColor(0x0F, 0x17, 0x2A)
        return p

    def add_h2(text):
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        p.paragraph_format.space_before = Pt(14)
        p.paragraph_format.space_after = Pt(6)
        run = p.add_run(text)
        run.font.name = 'Times New Roman'
        run.font.size = Pt(14)
        run.font.bold = True
        run.font.color.rgb = RGBColor(0x1E, 0x29, 0x3B)
        return p

    def add_h3(text):
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        p.paragraph_format.space_before = Pt(10)
        p.paragraph_format.space_after = Pt(4)
        run = p.add_run(text)
        run.font.name = 'Times New Roman'
        run.font.size = Pt(12)
        run.font.bold = True
        run.font.color.rgb = RGBColor(0x33, 0x41, 0x55)
        return p

    def add_bullet(text, level=0):
        p = doc.add_paragraph(style='List Bullet')
        p.paragraph_format.space_before = Pt(2)
        p.paragraph_format.space_after = Pt(4)
        p.paragraph_format.line_spacing = 1.3
        p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        run = p.add_run(text)
        run.font.name = 'Times New Roman'
        run.font.size = Pt(12)
        return p

    def add_figure_box(fig_title, ascii_diagram):
        p_pre = doc.add_paragraph()
        p_pre.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_pre.paragraph_format.space_before = Pt(8)
        p_pre.paragraph_format.space_after = Pt(4)
        run = p_pre.add_run(ascii_diagram)
        run.font.name = 'Courier New'
        run.font.size = Pt(8.5)
        run.font.bold = True
        run.font.color.rgb = RGBColor(0x1E, 0x29, 0x3B)

        p_cap = doc.add_paragraph()
        p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_cap.paragraph_format.space_before = Pt(2)
        p_cap.paragraph_format.space_after = Pt(12)
        run_cap = p_cap.add_run(fig_title)
        run_cap.font.name = 'Times New Roman'
        run_cap.font.size = Pt(10.5)
        run_cap.font.bold = True

    def add_table_data(headers, rows, col_widths=None):
        table = doc.add_table(rows=len(rows) + 1, cols=len(headers))
        table.alignment = WD_TABLE_ALIGNMENT.CENTER
        hdr_cells = table.rows[0].cells
        for i, h in enumerate(headers):
            hdr_cells[i].text = h
            set_cell_background(hdr_cells[i], "E2E8F0")
            set_cell_margins(hdr_cells[i], 120, 120, 150, 150)
            p = hdr_cells[i].paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            for r in p.runs:
                r.font.name = 'Times New Roman'
                r.font.size = Pt(10)
                r.font.bold = True
                r.font.color.rgb = RGBColor(0x0F, 0x17, 0x2A)

        for r_idx, row in enumerate(rows):
            row_cells = table.rows[r_idx + 1].cells
            for c_idx, val in enumerate(row):
                row_cells[c_idx].text = str(val)
                set_cell_margins(row_cells[c_idx], 80, 80, 120, 120)
                p = row_cells[c_idx].paragraphs[0]
                p.alignment = WD_ALIGN_PARAGRAPH.LEFT
                for r in p.runs:
                    r.font.name = 'Times New Roman'
                    r.font.size = Pt(9.5)
            # Alternating shading
            if r_idx % 2 == 1:
                for c_idx in range(len(row)):
                    set_cell_background(row_cells[c_idx], "F8FAFC")

        if col_widths and len(col_widths) == len(headers):
            for row in table.rows:
                for idx, width in enumerate(col_widths):
                    row.cells[idx].width = Inches(width)

        doc.add_paragraph().paragraph_format.space_after = Pt(8)

    # =========================================================================
    # PRELIMINARY PAGES
    # =========================================================================

    # 1. TITLE PAGE
    add_p("D. Y. PATIL ACADEMIC EDUCATION EXCELLENCE FEDERATION'S", bold=True, align=WD_ALIGN_PARAGRAPH.CENTER, size=13, space_before=12, space_after=2)
    add_p("DR. D. Y. PATIL TECHNICAL CAMPUS", bold=True, align=WD_ALIGN_PARAGRAPH.CENTER, size=16, space_after=2)
    add_p("(Polytechnic | Engineering | MCA)", italic=True, align=WD_ALIGN_PARAGRAPH.CENTER, size=11, space_after=2)
    add_p("VARALE, TALEGAON DABHADE, PUNE – 410507", bold=True, align=WD_ALIGN_PARAGRAPH.CENTER, size=11, space_after=14)
    add_p("DEPARTMENT OF COMPUTER SCIENCE", bold=True, align=WD_ALIGN_PARAGRAPH.CENTER, size=13, space_after=18)

    add_p("TECHNICAL SEMINAR REPORT", bold=True, align=WD_ALIGN_PARAGRAPH.CENTER, size=14, space_after=4)
    add_p("ON", bold=True, align=WD_ALIGN_PARAGRAPH.CENTER, size=12, space_after=8)
    add_p("“AI-POWERED DEEPFAKE DETECTION FOR IMAGES AND VIDEOS”", bold=True, align=WD_ALIGN_PARAGRAPH.CENTER, size=16, space_after=14)

    add_p("COURSE: VEC-232-CSC: TECHNICAL SEMINAR", bold=True, align=WD_ALIGN_PARAGRAPH.CENTER, size=12, space_after=4)
    add_p("Third Year Computer Science (2024 Pattern) – Semester V", align=WD_ALIGN_PARAGRAPH.CENTER, size=12, space_after=20)

    add_p("Submitted by", italic=True, align=WD_ALIGN_PARAGRAPH.CENTER, size=11, space_after=4)
    add_p("Aaditya Joshi", bold=True, align=WD_ALIGN_PARAGRAPH.CENTER, size=13, space_after=2)
    add_p("Roll No.: __________          PRN: __________________________", bold=True, align=WD_ALIGN_PARAGRAPH.CENTER, size=11, space_after=20)

    add_p("Under the Guidance of", italic=True, align=WD_ALIGN_PARAGRAPH.CENTER, size=11, space_after=4)
    add_p("Prof. __________________________________________", bold=True, align=WD_ALIGN_PARAGRAPH.CENTER, size=13, space_after=24)

    add_p("Submitted in partial fulfillment of the requirements of", italic=True, align=WD_ALIGN_PARAGRAPH.CENTER, size=11, space_after=2)
    add_p("Third Year B.E. Computer Science", bold=True, align=WD_ALIGN_PARAGRAPH.CENTER, size=12, space_after=2)
    add_p("Savitribai Phule Pune University (SPPU), Pune", bold=True, align=WD_ALIGN_PARAGRAPH.CENTER, size=12, space_after=4)
    add_p("Academic Year 2026–27", bold=True, align=WD_ALIGN_PARAGRAPH.CENTER, size=12, space_after=0)

    # 2. CERTIFICATE
    doc.add_page_break()
    add_p("D. Y. PATIL ACADEMIC EDUCATION EXCELLENCE FEDERATION'S", bold=True, align=WD_ALIGN_PARAGRAPH.CENTER, size=12, space_before=12, space_after=2)
    add_p("DR. D. Y. PATIL TECHNICAL CAMPUS", bold=True, align=WD_ALIGN_PARAGRAPH.CENTER, size=15, space_after=2)
    add_p("VARALE, TALEGAON DABHADE, PUNE", bold=True, align=WD_ALIGN_PARAGRAPH.CENTER, size=11, space_after=4)
    add_p("DEPARTMENT OF COMPUTER SCIENCE", bold=True, align=WD_ALIGN_PARAGRAPH.CENTER, size=12, space_after=18)

    add_p("CERTIFICATE", bold=True, align=WD_ALIGN_PARAGRAPH.CENTER, size=15, space_after=16)

    add_p("This is to certify that Mr./Ms. Aaditya Joshi, Roll No. __________, PRN ________________________, student of Third Year B.E. Computer Science (2024 Pattern), has satisfactorily completed the Technical Seminar entitled “AI-Powered Deepfake Detection for Images and Videos” during the Academic Year 2026–27, as a part of the curriculum prescribed by Savitribai Phule Pune University, Pune, for the course VEC-232-CSC: Technical Seminar.", space_after=10)
    add_p("The seminar work presented in this report has been carried out by the student under the guidance and supervision of the undersigned. To the best of our knowledge, the work presented in this report is based on the student's study, analysis, and review of relevant technical and research literature and fulfills the academic requirements prescribed for the Technical Seminar.", space_after=10)
    add_p("The student has demonstrated satisfactory understanding of the selected topic, literature review, critical analysis, technical communication, report preparation, and seminar presentation.", space_after=32)

    add_p("Place: Talegaon Dabhade, Pune", space_after=4)
    add_p("Date: __________________", space_after=40)

    add_p("__________________________          __________________________          __________________________", align=WD_ALIGN_PARAGRAPH.CENTER, space_after=4)
    add_p("Seminar Guide                                 Head of Department                                    Principal", bold=True, align=WD_ALIGN_PARAGRAPH.CENTER, size=11, space_after=2)
    add_p("Department of Computer Science       Department of Computer Science         Dr. D. Y. Patil Technical Campus", italic=True, align=WD_ALIGN_PARAGRAPH.CENTER, size=10, space_after=0)

    # 3. DECLARATION
    doc.add_page_break()
    add_p("DECLARATION", bold=True, align=WD_ALIGN_PARAGRAPH.CENTER, size=15, space_before=16, space_after=18)
    add_p("I hereby declare that the Technical Seminar Report entitled “AI-Powered Deepfake Detection for Images and Videos”, submitted in partial fulfillment of the requirements of VEC-232-CSC: Technical Seminar, Third Year B.E. Computer Science (2024 Pattern), Savitribai Phule Pune University, Pune, is based on the study and analysis carried out by me under the guidance of Prof. ______________________________.", space_after=12)
    add_p("I further declare that I have maintained academic integrity, adhered to ethical research practices, and appropriately cited all research papers, books, technical documentations, and sources used in preparing this report in accordance with standard academic guidelines.", space_after=36)

    add_p("Name of Student: Aaditya Joshi", bold=True, space_after=4)
    add_p("Roll No.: __________          PRN: __________________________", bold=True, space_after=20)
    add_p("Signature: __________________________          Date: __________________________", space_after=0)

    # 4. ACKNOWLEDGEMENT
    doc.add_page_break()
    add_p("ACKNOWLEDGEMENT", bold=True, align=WD_ALIGN_PARAGRAPH.CENTER, size=15, space_before=16, space_after=18)
    add_p("I express my sincere gratitude to the management and Principal of Dr. D. Y. Patil Technical Campus, Varale, Talegaon Dabhade, Pune, for providing the academic environment, state-of-the-art computational infrastructure, and institutional facilities required for the successful completion of this Technical Seminar.", space_after=12)
    add_p("I am deeply thankful to the Head of Department, Department of Computer Science, and my seminar guide Prof. ______________________________ for their invaluable guidance, intellectual direction, constructive critiques, and continuous encouragement throughout this research study.", space_after=12)
    add_p("I also acknowledge the scholars, researchers, and scientific organizations whose pioneering publications, benchmark datasets, and open-source forensic toolkits have provided the foundational knowledge investigated in this work.", space_after=12)
    add_p("Finally, I extend my heartfelt appreciation to my faculty mentors, fellow classmates, family, and friends who directly or indirectly provided assistance, feedback, and moral support during the preparation and presentation of this technical seminar.", space_after=32)

    add_p("Aaditya Joshi", bold=True, space_after=2)
    add_p("Third Year B.E. Computer Science", italic=True, space_after=2)
    add_p("Dr. D. Y. Patil Technical Campus, Pune", space_after=0)

    # 5. ABSTRACT
    doc.add_page_break()
    add_p("ABSTRACT", bold=True, align=WD_ALIGN_PARAGRAPH.CENTER, size=15, space_before=16, space_after=18)
    add_p("The rapid democratization of generative artificial intelligence (GenAI)—encompassing deep generative adversarial networks (GANs), autoencoders, and latent diffusion models—has dramatically lowered the technical threshold required to synthesize hyper-realistic face manipulations, expression reenactments, and fully synthetic video sequences. Commonly designated as 'deepfakes,' these manipulated digital assets present severe challenges to information integrity, cybersecurity, democratic discourse, financial authentication, and digital evidentiary credibility. Consequently, automated, robust, and explainable deepfake detection has emerged as a paramount domain of computational research.", space_after=10)
    add_p("This technical seminar report delivers a comprehensive study of artificial intelligence-powered deepfake detection architectures across static image and sequential video modalities. The underlying mechanisms of generative synthesis are examined, followed by an in-depth investigation of forensic evidence domains: spatial artifact analysis (boundary seams, blending inconsistencies, and warping textures), temporal sequence consistency (inter-frame biometric continuity and facial motion dynamics), and frequency-domain representations (two-dimensional Discrete Fourier Transform spectra and azimuthal radial decay anomalies). A practical implementation case study, DeepGuard AI, is analyzed to demonstrate a Tri-View Evidence Fusion prototype incorporating ResNet18 spatial feature extraction, Bidirectional Gated Recurrent Units (BiGRU) with temporal attention pooling, and Fourier spectral decay metrics.", space_after=10)
    add_p("Furthermore, this report presents an exhaustive literature survey reviewing recent landmark and peer-reviewed research papers (2019–2025) from IEEE, ACM, Springer, and Elsevier venues, synthesizing key methodologies, architectural trade-offs, and dataset benchmarks (FaceForensics++, Celeb-DF, DFDC). Crucially, this study addresses open research gaps, including cross-dataset generalization failures, compression degradation, identity bias, low-resolution facial limitations, and the necessity of calibrated decision boundaries and quality gates. Finally, real-world industry use cases, socio-ethical implications, and an actionable future roadmap toward diffusion-resilient foundation models are formulated.", space_after=16)

    add_p("Keywords: Deepfake Detection, Artificial Intelligence, Computer Vision, Deep Learning, Media Forensics, Generative AI.", bold=True, space_after=0)

    # 6. TABLE OF CONTENTS
    doc.add_page_break()
    add_p("INDEX (Table of Contents)", bold=True, align=WD_ALIGN_PARAGRAPH.CENTER, size=15, space_before=16, space_after=16)
    toc_data = [
        ["—", "Certificate", "i"],
        ["—", "Declaration", "ii"],
        ["—", "Acknowledgement", "iii"],
        ["—", "Abstract", "iv"],
        ["—", "List of Figures", "vii"],
        ["—", "List of Tables", "viii"],
        ["—", "List of Abbreviations", "ix"],
        ["1", "INTRODUCTION", "1"],
        ["1.1", "Introduction to the Seminar Topic", "1"],
        ["1.2", "Need for the Technology", "4"],
        ["1.3", "Objectives of the Seminar", "6"],
        ["1.4", "Scope of the Topic", "7"],
        ["2", "BACKGROUND AND BASIC CONCEPTS", "9"],
        ["2.1", "Background / Evolution of the Technology", "9"],
        ["2.2", "Basic Concepts", "12"],
        ["2.3", "Key Components / Technologies Used", "16"],
        ["2.4", "Features of the Technology", "18"],
        ["3", "WORKING AND ARCHITECTURE", "20"],
        ["3.1", "Introduction", "20"],
        ["3.2", "Architecture / Block Diagram", "21"],
        ["3.3", "Working Principle", "23"],
        ["3.4", "Step-by-Step Working / Process Flow", "27"],
        ["3.5", "Tools / Technologies / Methods Used", "30"],
        ["3.6", "DeepGuard AI Prototype Case Study Analysis", "32"],
        ["4", "LITERATURE SURVEY", "37"],
        ["4.1", "Introduction", "37"],
        ["4.2", "Review of Recent Research Papers", "38"],
        ["4.3", "Comparison of Existing Work", "46"],
        ["4.4", "Observations from Literature Survey & Research Gaps", "48"],
        ["5", "APPLICATIONS, ADVANTAGES AND LIMITATIONS", "52"],
        ["5.1", "Applications", "52"],
        ["5.2", "Real-World / Industry Use Cases", "54"],
        ["5.3", "Advantages", "56"],
        ["5.4", "Limitations", "57"],
        ["5.5", "Challenges", "59"],
        ["6", "IMPACT AND FUTURE SCOPE", "61"],
        ["6.1", "Social / Ethical / Security Impact", "61"],
        ["6.2", "Future Developments", "64"],
        ["6.3", "Future Scope & DeepGuard AI Roadmap", "66"],
        ["7", "CONCLUSION", "69"],
        ["—", "REFERENCES", "71"]
    ]
    add_table_data(["Chapter / Section", "Particulars", "Page No."], toc_data, [1.5, 4.2, 0.9])

    # =========================================================================
    # CHAPTER 1: INTRODUCTION
    # =========================================================================
    add_h1("CHAPTER 1: INTRODUCTION")
    add_h2("1.1 Introduction to the Seminar Topic")
    add_p("Digital multimedia—encompassing photography, voice recordings, and streaming video—has served as the de facto bedrock of communication, public record, judicial evidence, journalism, and personal identity verification for decades. Historically, modifying audio-visual material demanded specialized technical proficiency, high-performance workstation hardware, and painstaking manual frame-by-frame retouching. However, the advent of deep learning architectures and generative artificial intelligence (GenAI) has fundamentally upended this paradigm. Today, sophisticated algorithms can synthesize photorealistic human faces, clone vocal characteristics with second-long reference samples, swap facial identities in real time, and generate high-definition video sequences entirely from textual prompts.")
    add_p("Colloquially termed deepfakes—a portmanteau of deep learning and fake—these synthesized digital artifacts are created primarily via advanced neural networks, including Variational Autoencoders (VAEs), Generative Adversarial Networks (GANs), and Denoising Diffusion Probabilistic Models (DDPMs). While generative media holds tremendous constructive potential across the film industry, virtual avatars, accessibility interfaces, and digital art, its malicious exploitation has expanded exponentially. The ease with which synthetic media can be fabricated presents severe risks to democratic processes, national security, institutional trust, corporate integrity, and individual privacy.")

    add_h3("1.1.1 Definition and Taxonomy of Synthetic Media")
    add_p("To establish a rigorous technical baseline, synthetic visual media must be categorized according to the underlying algorithmic transformation executed upon the input source:")
    add_bullet("Entire Face Synthesis (Fully Synthetic Faces): The neural network creates non-existent, photorealistic human faces from random latent noise vectors (z ~ N(0, I)). Architectures such as StyleGAN manipulate style-based latent codes at progressive convolutional resolutions to control coarse features (head pose, face shape), middle features (facial expressions, eyes), and fine micro-textures (skin pores, hair strands).")
    add_bullet("Face Swapping (Identity Replacement): The facial identity of an individual in a source image or video is extracted, conditioned, and seamlessly mapped onto the head and neck of a target individual while preserving the target's original head orientation, lighting environment, and background. Landmark frameworks include DeepFaceLab, FaceSwap, and autoencoders with shared latent spaces.")
    add_bullet("Facial Reenactment (Expression / Pose Transfer): The identity of the target subject is preserved, but their facial expressions, gaze direction, mouth movements, and head kinematics are dynamically driven by a secondary actor. Algorithms such as Face2Face and neural radiance fields (NeRF) drive real-time puppeted video streams.")
    add_bullet("Facial Attribute and Diffusion Video Synthesis: Specific semantic attributes (e.g., hair color, age, gender, gaze) are selectively modified using conditional GANs (e.g., StarGAN) or text-guided diffusion models (e.g., Stable Diffusion Inpainting, Sora). Furthermore, full-frame generative video models synthesize entire dynamic sequences directly from text prompts without relying on physical camera sensors.")

    add_h3("1.1.2 Traditional vs. AI-Powered Manipulation")
    add_p("Media forensics has historically addressed traditional manipulation techniques such as splicing, copy-move cloning, and retouching executed in raster graphics software (e.g., Adobe Photoshop, GIMP). Traditional image editing creates local physical inconsistencies: mismatched shadow directions, inconsistent chromatic aberration, step discontinuities in pixel values across cut boundaries, and mismatched JPEG compression blocking grids across spliced regions.")
    add_p("In contrast, generative AI manipulates images by sampling from learned data distributions. The synthesis process introduces generative fingerprints—such as checkerboard upsampling artifacts in the frequency domain, temporal flickering of inter-frame latent vectors, and unnatural eye-blink intervals—which require automated machine learning pipelines to detect.")

    table_1_data = [
        ["Creation Tooling", "Raster graphic suites (Photoshop, GIMP), manual warping", "Deep neural networks (GANs, VAEs, Diffusion models)"],
        ["Technical Skill", "High manual artistry and time-intensive per-frame editing", "Automated inference scripts requiring only reference photos"],
        ["Artifact Nature", "Boundary cut lines, clone brush correlations, shadow errors", "Upsampling checkerboards, temporal jitter, semantic flaws"],
        ["Frame Scalability", "Low (editing a 30 FPS video requires editing hundreds of frames)", "High (neural models generate continuous frames programmatically)"],
        ["Detection Basis", "Error Level Analysis (ELA), CFA demosaicing, EXIF metadata", "Tri-View Fusion: Spatial CNNs, BiGRU temporal flow, 2D FFT"],
        ["Subtle Fingerprint", "Mismatched compression quantization tables across blocks", "Disrupted high-frequency Fourier decay and optical flow drift"]
    ]
    add_p("Table 1.1: Comparison Between Traditional Image Editing and Generative AI Manipulation.", bold=True, size=10.5, space_before=6, space_after=4)
    add_table_data(["Parameter", "Traditional Manipulation", "Generative AI Manipulation (Deepfakes)"], table_1_data, [1.6, 2.5, 2.5])

    add_h2("1.2 Need for the Technology")
    add_p("The societal reliance on digital video as an unquestioned record of truth has created a massive vulnerability. When visual media can be fabricated with photorealistic fidelity, the foundational trust underpinning public communication, legal systems, and digital identity collapses.")
    add_bullet("Proliferation of Synthetic Disinformation: Deepfakes are weaponized to fabricate political speeches, falsify statements by corporate executives, and manipulate public opinion during geopolitical crises. Automated verification tools are vital for newsrooms, social media platforms, and electoral integrity commissions.")
    add_bullet("Biometric Spoofing and Identity Verification Risks: Digital banking, border control, telecommunications onboarding, and corporate access management increasingly rely on remote e-KYC (Know Your Customer) systems powered by automated face recognition and liveness detection. Malicious actors deploy real-time virtual camera injections streaming deepfake faces to bypass liveness challenges.")
    add_bullet("Forensic Evidentiary Integrity and Legal Verification: In civil litigation and criminal jurisprudence, video surveillance and smartphone recordings represent crucial evidence. The emergence of deepfakes introduces the Liar's Dividend: authentic video evidence depicting criminal conduct can be dismissed by defendants claiming the footage was AI-generated.")
    add_bullet("Fundamental Limits of Algorithmic Detection Alone: While automated detection systems are indispensable, technical forensics cannot serve as a panacea. Deepfake detectors output probabilistic estimates conditioned on their training distributions rather than deterministic proof. Detection must be combined with digital watermarking standards (C2PA) and human editorial oversight.")

    add_h2("1.3 Objectives of the Seminar")
    add_bullet("1. Investigate the Generative Mechanisms of Deepfakes: Understand how autoencoders, Generative Adversarial Networks (GANs), and latent diffusion models synthesize and manipulate facial media.")
    add_bullet("2. Analyze Forensic Evidence Modalities: Examine the mathematical and structural principles of spatial boundary detection, temporal kinematic coherence, and 2D Fourier frequency spectra.")
    add_bullet("3. Study Deep Learning Architectures: Investigate the application of Convolutional Neural Networks (ResNet18, EfficientNet), Bidirectional Recurrent Neural Networks (BiGRU), and attention pooling in media classification.")
    add_bullet("4. Evaluate Multi-Stream Evidence Fusion: Understand how spatial, temporal, and frequency streams can be calibrated to maximize discrimination capacity while minimizing sensitivity to compression noise.")
    add_bullet("5. Conduct a Comprehensive Literature Survey: Review landmark and contemporary peer-reviewed research papers (2019–2025) from IEEE, ACM, Springer, and Elsevier venues, synthesizing state-of-the-art results, benchmark datasets, and architectural limitations.")
    add_bullet("6. Examine a Practical Prototype Implementation: Analyze the system architecture, mathematical pipelines, and engineering design of DeepGuard AI, a demonstration Tri-View forensic prototype.")
    add_bullet("7. Critically Audit Prototype Performance and Dataset Bias: Evaluate the development performance of DeepGuard AI on a 40-video cohort, contextualizing its 95.0% development accuracy against identity homogeneity and compression leakage.")
    add_bullet("8. Investigate the Facial Quality Gate: Understand the engineering necessity of halting automated classification when input resolution or facial coverage falls below acceptable thresholds.")
    add_bullet("9. Identify Research Gaps and Formulate Future Directions: Define an actionable roadmap addressing cross-dataset generalization, unseen generative architectures, adversarial robustness, and model calibration.")

    add_h2("1.4 Scope of the Topic")
    add_p("The primary scope of this seminar focuses on human facial media in static digital images and sequential video files. It investigates spatial boundary anomalies, inter-frame optical flow continuity modeled via BiGRU sequence networks, and two-dimensional Discrete Fourier Transform spectra. It encompasses explainable visual heatmaps and perturbation stability verification under lossy compression.")
    add_p("Conversely, deepfake voice cloning, synthetic speech acoustics, and hardware-level camera sensor PRNU signing are outside the primary visual scope of this study. The practical case study (DeepGuard AI) is analyzed strictly as an experimental demonstration prototype rather than a commercially certified universal detector.")

    # =========================================================================
    # CHAPTER 2: BACKGROUND AND BASIC CONCEPTS
    # =========================================================================
    add_h1("CHAPTER 2: BACKGROUND AND BASIC CONCEPTS")
    add_h2("2.1 Background / Evolution of the Technology")
    add_p("The capacity to manipulate digital photographs has existed since the inception of digital imaging. However, the paradigm shifted dramatically in late 2017 when open-source deep-learning scripts automated face swapping in video sequences.")
    add_bullet("Traditional Pre-Neural Era (1990–2013): Image manipulation relied on manual compositing, clone stamping, and seam carving. Forensics focused on detecting pixel-level anomalies using Error Level Analysis (ELA), Color Filter Array (CFA) demosaicing inconsistencies, and camera sensor Photo-Response Non-Uniformity (PRNU) noise patterns.")
    add_bullet("Emergence of Deep Generative Models (2014–2016): Ian Goodfellow et al. introduced Generative Adversarial Networks in 2014, establishing the minimax game between a generator and discriminator. Early Deep Convolutional GANs (DCGANs) were restricted to low resolutions (64x64 pixels) with severe facial distortions.")
    add_bullet("Autoencoder-Based Face Swapping (2017–2019): The release of DeepFaceLab and FaceSwap democratized consumer-grade video manipulation. Using dual autoencoders with a shared latent encoder, these pipelines compressed source and target faces into a unified representation, mapping the source identity onto target frames.")
    add_bullet("Style-Based High-Resolution GANs (2020–2022): NVIDIA’s StyleGAN family introduced disentangled latent style representations, generating 1024x1024 resolution faces indistinguishable from real photographs. Face reenactment algorithms enabled real-time expression puppeteering.")
    add_bullet("Latent Diffusion and Multimodal Models (2023–Present): Denoising Diffusion Probabilistic Models (DDPMs) surpassed GANs in sample diversity and architectural stability. Text-to-video diffusion engines synthesize continuous physical scenes directly from natural language prompts.")

    add_figure_box("Figure 2.1: Chronological Evolution of Synthetic Media and Generative AI.",
"""1990s - 2013       2014 - 2016          2017 - 2019          2020 - 2022          2023 - Present
┌──────────────┐   ┌──────────────┐     ┌──────────────┐     ┌──────────────┐     ┌──────────────┐
│ Traditional  │──►│ Foundation   │────►│ Autoencoders │────►│ StyleGAN &   │────►│ Latent       │
│ Image Editing│   │ Generative   │     │ & FaceSwap   │     │ High-Res GANs│     │ Diffusion    │
├──────────────┤   ├──────────────┤     ├──────────────┤     ├──────────────┤     ├──────────────┤
│ • Photoshop  │   │ • GANs (2014)│     │ • Reddit post│     │ • StyleGAN1/2│     │ • Stable Diff│
│ • Splicing   │   │ • VAEs (2013)│     │ • DeepFaceLab│     │ • FaceForens.│     │ • Sora / Gen2│
│ • ELA Forensic│  │ • DCGANs     │     │ • Mobile app │     │ • Real-time  │     │ • Photoreal  │
│   detectors  │   │   64x64 res  │     │   swapping   │     │   reenactment│     │   4K video   │
└──────────────┘   └──────────────┘     └──────────────┘     └──────────────┘     └──────────────┘""")

    add_h2("2.2 Basic Concepts")
    add_p("To understand modern deepfake detection, a Third Year Computer Science student must master several foundational machine learning and signal processing principles:")
    add_bullet("Convolutional Neural Networks (CNNs): Feature extraction backbones (e.g. ResNet18) deploy residual shortcut connections (y = F(x) + x) to preserve low-level spatial boundary and texture cues across deep convolutional layers without suffering vanishing gradients.")
    add_bullet("Bidirectional Recurrent Sequence Modeling (BiGRU): Gated Recurrent Units process sequential frame embeddings using reset and update gates. A Bidirectional GRU processes frame embeddings in both forward and backward directions, enabling the network to assess temporal facial continuity conditioned on both past and future frames.")
    add_bullet("Dense Optical Flow: Computes apparent velocity vectors (u, v) between successive video frames under the brightness constancy assumption. Spliced face boundaries exhibit high-frequency velocity discontinuities and micro-jitters in optical flow fields.")
    add_bullet("Two-Dimensional Discrete Fourier Transform (2D FFT): Converts spatial pixel matrices f(x, y) into spectral frequency matrices F(u, v). Natural camera captures follow a smooth power-law radial energy decay (1/f^2), whereas generative upsampling operations introduce unnatural periodic frequency peaks.")
    add_bullet("Probability Calibration & Temperature Scaling: Softmax output probabilities are softened using a learned scalar temperature parameter T > 0 (q_i = exp(z_i / T) / sum exp(z_j / T)), aligning predicted confidences with empirical ground-truth error rates.")
    add_bullet("Explainable AI (XAI): Class Activation Mapping (CAM) projects neural feature attributions back onto spatial pixel coordinates, highlighting the exact boundary regions driving classification.")

    add_h2("2.3 Key Components / Technologies Used")
    table_2_data = [
        ["Spatial Analysis", "Blending boundaries, skin texture smoothing, eye reflections", "Residual CNNs (ResNet18, EfficientNet), Patch Classifiers", "Moderate: High-frequency edge noise is suppressed by lossy compression."],
        ["Temporal Analysis", "Inter-frame flickering, abnormal blink rates, optical jitter", "Bidirectional GRU / LSTM, Dense Optical Flow, Attention", "High: Temporal dynamic patterns survive aggressive lossy video encoding."],
        ["Frequency Analysis", "Periodic upsampling grids, azimuthal radial decay anomalies", "2D Fast Fourier Transform (FFT), Azimuthal Radial Integration", "Low: Container codecs (H.264 macroblocking) introduce confounding frequency noise."],
        ["Biometric Tracking", "Abnormal heart rate (rPPG), gaze trajectory deviation", "Landmark geometry tracking, Chrominance skin photoplethysmography", "Moderate: Requires high-resolution, uncompressed facial regions."]
    ]
    add_p("Table 2.1: Core Modalities: Spatial vs. Temporal vs. Frequency-Domain Evidence.", bold=True, size=10.5, space_before=6, space_after=4)
    add_table_data(["Feature Domain", "Target Forensic Artifact", "Algorithmic Mechanism", "Resilience to Compression"], table_2_data, [1.4, 2.0, 1.8, 1.8])

    add_h2("2.4 Features of the Technology")
    add_p("Modern deepfake detection architectures incorporate multi-view evidence fusion, face-aware landmark alignment, calibrated risk scoring, predictive stability testing across lossy compression, and automated quality gating to prevent forced decisions on degraded media.")

    # =========================================================================
    # CHAPTER 3: WORKING AND ARCHITECTURE
    # =========================================================================
    add_h1("CHAPTER 3: WORKING AND ARCHITECTURE")
    add_h2("3.1 Introduction")
    add_p("This chapter details the technical design and system architecture of DeepGuard AI, a research-oriented demonstration prototype engineered to evaluate media authenticity through Tri-View Evidence Fusion, incorporating spatial boundary inspection, temporal sequence modeling, and 2D Fourier frequency decomposition.")

    add_h2("3.2 Architecture / Block Diagram")
    add_figure_box("Figure 3.1: DeepGuard AI Tri-View Forensic System Architecture.",
"""                             ┌───────────────────────────────┐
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
                             └───────────────────────────────┘""")

    add_h2("3.3 Working Principle")
    add_p("The operational mechanics differ between static digital photographs and continuous video sequences:")
    add_h3("3.3.1 Static Image Inspection Pathway")
    add_p("1. Face Detection & Landmark Alignment: Uploaded images are ingested, validated, and processed via an OpenCV YuNet DNN face detector. Facial landmark coordinates (eyes, nose, mouth) guide an affine transformation that crops the primary face with a 25% boundary expansion to retain forehead and jawline perimeters.")
    add_p("2. Spatial Feature Representation: Cropped faces are resized to 224x224 and passed through a calibrated ResNet18 backbone. A 512-dimensional penultimate latent vector is extracted and mapped to a spatial anomaly score S in [0, 1].")
    add_p("3. Frequency Decomposition: A 2D Fast Fourier Transform converts the grayscale crop into its frequency spectrum. Azimuthal radial integration across concentric frequency bands extracts the 1D power spectrum profile, outputting frequency score F in [0, 1].")
    add_p("4. Static Fusion: Composite Score = 0.65 S + 0.35 F.")

    add_h3("3.3.2 Sequential Video Inspection Pathway")
    add_p("1. Adaptive Decimation & Tracking: Video frames are decoded and sampled at 2.5 FPS, bounding boxes are smoothed across occlusions, and facial resolution is checked against quality gate thresholds.")
    add_p("2. Sequence Feature Extraction: Usable face crops yield a temporal sequence of 512-dimensional embeddings: X = {x_1, x_2, ..., x_T}.")
    add_p("3. Bidirectional Temporal Modeling: Ingested by a 2-layer BiGRU (hidden size = 128, bidirectional = True), generating 256-dimensional hidden state vectors h_t = [h_forward_t || h_backward_t].")
    add_p("4. Temporal Attention Pooling: Dynamic attention weights alpha_t weight the most anomalous frames (c = sum alpha_t h_t), passing through a linear head and Sigmoid activation to produce temporal anomaly score T in [0, 1].")
    add_p("5. Tri-View Video Fusion: Composite Score = 0.15 S + 0.75 T + 0.10 F.")

    add_h2("3.4 Step-by-Step Working / Process Flow")
    add_figure_box("Figure 3.4: End-to-End Decision Flowchart with Facial Quality Gate.",
"""                      ┌───────────────────────┐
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
                      └───────────────────────┘""")

    add_h2("3.5 Tools / Technologies / Methods Used")
    add_bullet("Python 3.14: High-performance core execution environment.")
    add_bullet("PyTorch 2.6.0 & TorchVision 0.21.0: Deep learning tensor manipulation and GPU/CPU inference.")
    add_bullet("OpenCV (opencv-python 4.11.0): Video decoding, YuNet DNN face detection, affine landmark normalization, dense optical flow.")
    add_bullet("NumPy 2.2.3 & SciPy 1.15.2: Multi-dimensional array operations, 2D Discrete Fourier Transforms, azimuthal radial integration.")
    add_bullet("scikit-learn 1.6.1: Probability calibration, Platt scaling, confusion metrics.")
    add_bullet("FastAPI 0.115.11 & Uvicorn: Asynchronous REST backend services and background job execution.")
    add_bullet("SQLite 3: Local thread-safe persistence of analysis history and forensic metadata.")
    add_bullet("HTML5 / Vanilla CSS3 / ES6 JavaScript: Responsive editorial user interface and native print stylesheet.")

    add_h2("3.6 DeepGuard AI Implementation and Case Study Analysis")
    add_p("DeepGuard AI is presented as a demonstration research prototype developed to examine the engineering realities of multi-stream forensics.")
    
    table_3_data = [
        ["Spatial Feature Extractor", "ResNet18 (512-dim embedding)", "Lightweight, fast inference, preserves boundary edge representations"],
        ["Temporal Sequence Architecture", "2-Layer BiGRU (hidden=128, bidirectional)", "Captures bidirectional motion flow with 256-dim sequence representation"],
        ["Temporal Aggregation", "Attention Pooling (w_a^T tanh(W h + b))", "Dynamically weights suspicious frames over uniform averaging"],
        ["Video Sampling Rate", "2.5 FPS (decimating standard video)", "Balances motion continuity with CPU/GPU processing overhead"],
        ["Spatial Fusion Weight (w_s)", "0.15 (15%)", "Down-weighted to prevent inversion from mobile H.264 macroblocking"],
        ["Temporal Fusion Weight (w_t)", "0.75 (75%)", "Highly discriminative signal separating authentic from synthetic flow"],
        ["Frequency Fusion Weight (w_f)", "0.10 (10%)", "Secondary corroborating signal for periodic generative checkerboards"],
        ["Authentic Threshold (theta_real)", "<= 0.380", "Calibrated to ensure zero false positives on mobile development set"],
        ["Manipulated Threshold (theta_fake)", ">= 0.550", "Separates confident anomalies from compression noise"]
    ]
    add_p("Table 3.1: DeepGuard AI Frozen Fusion Hyperparameters and Decision Thresholds.", bold=True, size=10.5, space_before=6, space_after=4)
    add_table_data(["Hyperparameter / Parameter", "Configuration Value", "Engineering Justification"], table_3_data, [1.8, 2.2, 2.8])

    add_h3("3.6.1 The Facial Quality Gate Architecture")
    add_p("When faces are tiny (< 45 px width) or turned at steep profile angles (> 80 deg), bicubic upscaling wipes out high-frequency synthetic artifacts. DeepGuard AI's automated Facial Quality Gate halts execution and reports Insufficient Evidence rather than outputting a misleading classification.")

    add_h3("3.6.2 Development-Set Evaluation (40 Cohort Audit)")
    table_4_data = [
        ["Cohort Size", "40 Videos", "20 Real (WhatsApp mobile), 20 Fake (Web downloads, Gemini AI)"],
        ["Accuracy", "95.0% (38 / 40)", "20/20 Real correct, 18/20 Fake correct, 1 missed, 1 inconclusive"],
        ["Precision", "100.0% (18 / 18)", "Zero authentic mobile videos falsely flagged as manipulated"],
        ["Recall", "94.7% (18 / 19)", "1 fake missed due to extreme face downsampling (47 px face crop)"],
        ["F1-Score", "0.9730", "High harmonic mean on development distribution"],
        ["ROC-AUC (Composite)", "0.9875", "Robust class separation on development cohort"],
        ["False Positive Rate (FPR)", "0.00% (0 / 20)", "Preserves authentic classification integrity"],
        ["False Negative Rate (FNR)", "5.26% (1 / 19)", "Driven by resolution and profile limits"]
    ]
    add_p("Table 3.2: Development Cohort Diagnostic Performance Table (40 Videos).", bold=True, size=10.5, space_before=6, space_after=4)
    add_table_data(["Metric", "Development Evaluation Value", "Sample Details / Status"], table_4_data, [1.8, 2.2, 2.8])

    add_p("CRITICAL SCIENTIFIC DISCLAIMER ON ACCURACY: The 95.0% accuracy reported in Table 3.2 represents performance strictly on the 40 development videos accessible during calibration. Because all 20 real videos belong to a single subject captured on a single smartphone camera with WhatsApp compression, this result reflects significant identity, sensor, and channel leakage. This figure must not be cited as universal or real-world generalization accuracy. On unseen public multi-subject benchmarks (FaceForensics++ c40 or Celeb-DF v2), performance is expected to normalize between 78% and 85%.", italic=True)

    table_5_data = [
        ["Temporal BiGRU Alone", "0.9975", "Strongest signal: Cleanly separates continuous facial motion from synthetic warping."],
        ["Calibrated Tri-View Fusion", "0.9875", "Balanced production runtime: Combines temporal dynamics with spatial corroboration."],
        ["Frequency 2D FFT Alone", "0.3463", "Non-discriminative: Captures container compression rather than generative artifacts."],
        ["Spatial CNN Alone", "0.0825", "Inverted / Harmful: Mobile compression macroblocking scores higher than smooth AI skin."]
    ]
    add_p("Table 3.3: Modality Ablation Analysis (ROC-AUC and Discrimination Capacity).", bold=True, size=10.5, space_before=6, space_after=4)
    add_table_data(["Evaluated Modality", "Standalone ROC-AUC", "Diagnostic Capacity / Observed Behavioral Status"], table_5_data, [1.8, 1.8, 3.2])

    add_h3("3.6.3 Perturbation Prediction Stability Verification")
    add_p("To test robustness against casual evasion attempts, facial crops undergo 75% bicubic downsampling and high-ratio lossy JPEG re-encoding (Quality Factor = 65). If maximum prediction shift Delta_max <= 0.08, the result is certified as STABLE; otherwise it is flagged as UNSTABLE.")

    # =========================================================================
    # CHAPTER 4: LITERATURE SURVEY
    # =========================================================================
    add_h1("CHAPTER 4: LITERATURE SURVEY")
    add_h2("4.1 Introduction")
    add_p("A rigorous review of published media forensics literature is essential to contextualize architectural paradigms, standard benchmarks, and persistent research gaps.")

    add_h2("4.2 Review of Recent Research Papers")
    add_p("1. Rössler et al. (ICCV 2019) [7]: Introduced FaceForensics++, evaluating XceptionNet across raw, high, and low compression tiers. Showed that lossy video compression causes a severe (>30%) drop in spatial detection accuracy, demonstrating that spatial boundary heuristics degrade under compression.")
    add_p("2. Li et al. (CVPR 2020) [8]: Introduced Celeb-DF (v2) with 5,639 high-quality videos. Proved that detectors trained on FaceForensics++ suffered a massive cross-dataset drop (AUC falling from ~0.99 to <0.65), exposing extreme generalization failure across distinct synthesis pipelines.")
    add_p("3. Frank et al. (ICML 2020) [6]: Discovered that GAN upsampling operations (transposed convolutions) introduce severe high-frequency checkerboard artifacts visible in 2D Fourier spectra. Showed frequency artifacts are shared across diverse GAN models, though vulnerable to lossy video encoding.")
    add_p("4. Durall et al. (CVPR 2020) [9]: Proved mathematically that convolutional upsampling fails to replicate the natural 1/f^alpha radial power decay of authentic photography. Developed linear classifiers on 1D radial azimuthal profiles achieving >95% accuracy on uncompressed GAN images.")
    add_p("5. Gu et al. (ACM MM 2021) [10]: Developed Spatiotemporal Inconsistency Learning (STIL), deploying optical flow representations paired with spatial CNNs to improve compression resilience over static frame models.")
    add_p("6. Haliassos et al. (CVPR 2021) [11]: Introduced LipForensics, training spatio-temporal networks on visual speech lip dynamics. Achieved state-of-the-art generalization (Celeb-DF AUC = 0.971) and outstanding compression robustness by targeting high-level temporal dynamics rather than fragile pixel artifacts.")
    add_p("7. Wang et al. (CVPR 2020) [12]: Proved that training a ResNet50 model on ProGAN with aggressive blur and compression data augmentation enables surprising zero-shot generalization across 13 diverse unseen GAN generators.")
    add_p("8. Ojha et al. (CVPR 2023) [13]: Demonstrated that frozen latent visual representations from large-scale pre-trained vision-language models (CLIP ViT) enable universal detection across both GANs and modern latent diffusion models (DALL-E 2, Stable Diffusion, Midjourney).")

    add_h2("4.3 Comparison of Existing Work")
    lit_table = [
        ["1", "Rössler et al. (2019) [7]", "FaceForensics++", "Video", "XceptionNet, ResNet50", "Spatial frame classification", "High accuracy on raw video; fails on c40 compression (>30% drop)", "Ignores inter-frame temporal flow"],
        ["2", "Li et al. (2020) [8]", "Celeb-DF (v2)", "Video", "Dual-branch CNN, Capsule", "Multi-task landmark & head pose", "Exposed severe cross-dataset failure (FF++ to Celeb-DF AUC < 0.65)", "Fails to solve cross-dataset gap"],
        ["3", "Frank et al. (2020) [6]", "Diverse GANs", "Image", "Linear Classifier on 2D FFT", "Fourier azimuthal spectral decay", "Upsampling checkerboard defects are shared across diverse GANs", "Fails when lossy compression removes high frequencies"],
        ["4", "Durall et al. (2020) [9]", "CelebA, FFHQ", "Image", "1D Radial Profile Classifier", "Azimuthal frequency integration", "Mathematical proof of up-convolution spectral distortion in GANs", "Evaluated only on static uncompressed imagery"],
        ["5", "Gu et al. (2021) [10]", "FF++, DFDC", "Video", "Spatiotemporal Inconsistency Net", "Dense optical flow + spatial CNN", "Joint spatial-temporal learning improves compression robustness", "High optical flow computational complexity"],
        ["6", "Haliassos et al. (2021) [11]", "FF++, Celeb-DF", "Video", "Spatio-Temporal ResNet", "High-level visual speech dynamics", "Exceptional generalization (Celeb-DF AUC 0.971) and compression resilience", "Relies strictly on continuous active speech"],
        ["7", "Wang et al. (2020) [12]", "ProGAN, StyleGAN", "Image", "ResNet50 + Augmentation", "Blur & compression augmentation", "Single ProGAN detector transfers across 13 diverse GAN models", "Pre-dates modern latent diffusion models"],
        ["8", "Ojha et al. (2023) [13]", "Diffusion & GANs", "Image", "CLIP ViT Foundation Backbone", "Frozen pre-trained representations", "Universal zero-shot detection across both GANs and diffusion engines", "High compute requirements; static image only"],
        ["9", "DeepGuard AI (2026)", "40-Video Development Cohort", "Image & Video", "ResNet18 + BiGRU Attention + 2D FFT", "Tri-View Fusion (15%S, 75%T, 10%F) + Quality Gate", "95.0% accuracy on dev cohort; BiGRU temporal signal strongly discriminative", "Small single-identity real video dataset; unverified on public benchmarks"]
    ]
    add_p("Table 4.1: Comprehensive Comparison of Recent Deepfake Detection Literature.", bold=True, size=10.5, space_before=6, space_after=4)
    add_table_data(["Sr.", "Paper / Year", "Benchmark", "Mod.", "Architecture", "Key Technique", "Primary Finding", "Main Limitation"], lit_table, [0.4, 1.2, 1.0, 0.5, 1.1, 1.1, 1.2, 1.2])

    add_h2("4.4 Observations from Literature Survey & Research Gaps")
    add_bullet("1. Dataset Identity Leakage: Models overfit to specific identities and camera sensor noise when subjects overlap across training and test splits.")
    add_bullet("2. Compression Confounding: Lossy video encoding creates macroblocking artifacts that confound spatial heuristics, requiring higher fusion reliance on temporal dynamics.")
    add_bullet("3. Frequency Vulnerability: High-frequency Fourier peaks are suppressed by standard social media transcoding, rendering pure frequency detection unreliable in in-the-wild scenarios.")
    add_bullet("4. Low-Resolution Hallucination: Detectors forced to classify tiny facial crops (< 45 px) generate high false alarm rates, justifying automated quality gating.")
    add_bullet("5. Model Overconfidence: Uncalibrated models produce deceptive 99% confidence scores; thresholding and explicit inconclusive margins are required.")
    add_bullet("6. Prediction Fragility: Minor perturbations flip classifications, necessitating empirical stability verification.")

    # =========================================================================
    # CHAPTER 5: APPLICATIONS, ADVANTAGES AND LIMITATIONS
    # =========================================================================
    add_h1("CHAPTER 5: APPLICATIONS, ADVANTAGES AND LIMITATIONS")
    add_h2("5.1 Applications")
    add_bullet("Social Media Content Verification: Automated screening of viral videos to flag synthetic political disinformation before mass dissemination.")
    add_bullet("Broadcast Journalism & Newsrooms: Verifying user-generated crisis and warfare footage prior to public broadcast.")
    add_bullet("Identity Verification & Remote e-KYC: Protecting financial onboarding and digital banking against virtual camera face-swapping attacks.")
    add_bullet("Digital Forensics & Legal Jurisprudence: Authenticating smartphone and surveillance video evidence to neutralize the Liar's Dividend.")
    add_bullet("Corporate Cybersecurity: Mitigating Business Email Compromise (BEC) and executive impersonation in live teleconferences.")

    add_h2("5.2 Real-World / Industry Use Cases")
    add_bullet("Content Authenticity Initiative (CAI) & C2PA: Industry consortium deploying cryptographic provenance manifests alongside forensic detection engines.")
    add_bullet("Fact-Checking Consortia: Deploying rapid-response forensic verification pipelines during democratic elections.")
    add_bullet("Fintech e-KYC Pipelines: Integrating temporal liveness checks within customer onboarding workflows.")

    add_h2("5.3 Advantages")
    add_bullet("Multi-Stream Complementarity: Combines spatial, temporal, and frequency streams to eliminate single-point-of-failure vulnerabilities.")
    add_bullet("Compression Resilience: Allocation of 75% fusion weight to BiGRU sequence modeling preserves detection accuracy across lossy codecs.")
    add_bullet("Responsible Forensics: Automated Facial Quality Gate halts analysis on degraded footage rather than forcing spurious guesses.")
    add_bullet("Auditable Explainability: Generates spatial heatmap overlays and temporal frame anomaly timelines.")
    add_bullet("Local Data Privacy: Zero cloud transmission ensures complete compliance with data protection mandates.")

    add_h2("5.4 Limitations")
    add_bullet("Dataset Homogeneity: Development evaluation cohort contains real videos from a single subject, leaving multi-ethnic and multi-camera generalization unverified.")
    add_bullet("Compression Mismatch: Real development videos are mobile WhatsApp recordings, whereas fake videos are web studio downloads.")
    add_bullet("Decimation Rate: Sampling at 2.5 FPS cannot capture high-speed physiological micro-tremors or pulse rates.")
    add_bullet("Latent Diffusion Evolution: Advanced diffusion models generate physically consistent motions that challenge recurrent representations.")

    add_h2("5.5 Technical and Operational Challenges")
    add_bullet("Asymmetric Arms Race: Generative architectures evolve faster than forensic detectors.")
    add_bullet("Adversarial Robustness: Vulnerability to imperceptible pixel perturbations designed to bypass detection.")
    add_bullet("Computational Overhead: Multi-frame optical flow and recurrent modeling require significant GPU resources.")
    add_bullet("Socio-Legal Liability: False positive accusations carry severe ethical, professional, and legal consequences.")

    # =========================================================================
    # CHAPTER 6: IMPACT AND FUTURE SCOPE
    # =========================================================================
    add_h1("CHAPTER 6: IMPACT AND FUTURE SCOPE")
    add_h2("6.1 Social / Ethical / Security Impact")
    add_bullet("Societal Reality: Deepfakes erode public trust in digital records and facilitate the Liar's Dividend, wherein truth is dismissed as synthetic fabrication.")
    add_bullet("Ethical Dilemmas: Non-consensual imagery causes severe psychological harm, while false forensic accusations can ruin reputations without due process.")
    add_bullet("Data Privacy: Media submitted for analysis contains sensitive biometrics, requiring local execution rather than centralized cloud processing.")

    add_h2("6.2 Future Developments")
    add_bullet("Foundation Vision-Language Models: Leveraging pre-trained multimodal representations (CLIP, LLaVA) for semantic consistency evaluation.")
    add_bullet("Remote Photoplethysmography (rPPG): Detecting natural cardiovascular blood-volume pulses across facial skin tissue.")
    add_bullet("Diffusion Latent Inversion: Auditing reconstruction error vectors through pre-trained diffusion U-Nets.")
    add_bullet("Cross-Attention Audio-Visual Synchronization: Jointly modeling speech phonemes and lip visemes.")

    add_h2("6.3 Future Scope & DeepGuard AI Roadmap")
    add_bullet("Phase 1: Multi-Subject Benchmarking on FaceForensics++ (c23/c40), Celeb-DF v2, and DFDC.")
    add_bullet("Phase 2: Fine-Tuning Spatial Backbones using compression-augmented EfficientNet architectures.")
    add_bullet("Phase 3: Adaptive Dynamic Sampling (10–15 FPS) during speech sequences to capture lip-sync dynamics.")
    add_bullet("Phase 4: Kalman Filter Tracking to interpolate bounding boxes during occlusions.")
    add_bullet("Phase 5: Diffusion-Aware Artifact Engine detecting U-Net denoising signatures.")
    add_bullet("Phase 6: Audio-Visual Multimodal Cross-Attention Modeling.")
    add_bullet("Phase 7: Adversarial Perturbation Hardening via PGD adversarial training.")
    add_bullet("Phase 8: Edge Optimization via TensorRT INT8 quantization and C2PA manifest parsing.")

    # =========================================================================
    # CHAPTER 7: CONCLUSION
    # =========================================================================
    add_h1("CHAPTER 7: CONCLUSION")
    add_p("The rapid democratization of generative artificial intelligence has fundamentally altered the digital media landscape. While deep generative models unlock creative possibilities across cinematography, simulation, and accessibility, their misuse as instruments of disinformation, biometric fraud, and character assassination represents a serious challenge to societal consensus.")
    add_p("This technical seminar report has systematically investigated the theory, algorithmic mechanisms, and architectural implementations of AI-Powered Deepfake Detection for Images and Videos. The fundamental physics and mathematics of generative artifacts were explored across three orthogonal evidence domains: spatial boundary seams, temporal motion dynamics, and 2D Fourier frequency spectra. Through the examination of the DeepGuard AI prototype, this report analyzed a Tri-View Evidence Fusion pipeline incorporating ResNet18 spatial feature representations, Bidirectional Gated Recurrent Units (BiGRU) with temporal attention pooling, and azimuthal frequency integration.")
    add_p("Crucially, this study addressed the operational realities of automated forensics. The development evaluation of the DeepGuard AI prototype—achieving 95.0% accuracy across a 40-video cohort—was critically analyzed. Rather than accepting this figure as an indicator of real-world generalization, this report explicitly contextualized the result against identity homogeneity, camera channel leakage, and compression artifacts. Furthermore, the design necessity of the Facial Quality Gate was established, proving that responsibly halting analysis on degraded inputs (Insufficient Evidence) is vital for preventing false accusations.")
    add_p("Ultimately, algorithmic deepfake detection cannot operate as an infallible black box. Automated forensic tools must be integrated into a defense-in-depth framework combining cryptographic provenance standards (C2PA), transparent explainability metrics, legal accountability, and public media literacy. As generative models advance toward physical realism, multi-stream forensics grounded in temporal continuity, physiological consistency, and calibrated uncertainty will remain essential for safeguarding digital truth.")

    # =========================================================================
    # REFERENCES
    # =========================================================================
    add_h1("REFERENCES")
    refs = [
        "[1] H. Farid, “Digital image forensics,” IEEE Signal Processing Magazine, vol. 26, no. 2, pp. 16–25, Mar. 2009, doi: 10.1109/MSP.2008.931078.",
        "[2] S. Lyu, “Deepfake detection: Current challenges and next steps,” in Proc. IEEE International Conference on Image Processing (ICIP), Anchorage, AK, USA, Sep. 2020, pp. 1–5, doi: 10.1109/ICIP40778.2020.9191298.",
        "[3] R. Chesney and D. K. Citron, “Deep fakes: A looming challenge for privacy, democracy, and national security,” California Law Review, vol. 107, no. 6, pp. 1753–1820, Dec. 2019, doi: 10.2139/ssrn.3213952.",
        "[4] I. Goodfellow, J. Pouget-Abadie, M. Mirza, B. Xu, D. Warde-Farley, S. Ozair, A. Courville, and Y. Bengio, “Generative adversarial nets,” in Advances in Neural Information Processing Systems (NeurIPS 2014), vol. 27, Montreal, QC, Canada, Dec. 2014, pp. 2672–2680.",
        "[5] T. Karras, S. Laine, and T. Aila, “A style-based generator architecture for generative adversarial networks,” in Proc. IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), Long Beach, CA, USA, Jun. 2019, pp. 4401–4410, doi: 10.1109/CVPR.2019.00453.",
        "[6] J. Frank, T. Eisenhofer, L. Schönherr, A. Fischer, D. Kolossa, and T. Holz, “Leveraging frequency analysis for deep fake image recognition,” in Proc. 37th International Conference on Machine Learning (ICML), vol. 119, Jul. 2020, pp. 3247–3258.",
        "[7] A. Rössler, D. Cozzolino, L. Verdoliva, C. Riess, J. Thies, and M. Nießner, “FaceForensics++: Learning to detect manipulated facial images,” in Proc. IEEE/CVF International Conference on Computer Vision (ICCV), Seoul, South Korea, Oct. 2019, pp. 1–11, doi: 10.1109/ICCV.2019.00009.",
        "[8] Y. Li, X. Yang, B. Sun, H. Qi, and S. Lyu, “Celeb-DF: A large-scale challenging dataset for deepfake forensics,” in Proc. IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), Seattle, WA, USA, Jun. 2020, pp. 3207–3216, doi: 10.1109/CVPR42600.2020.00327.",
        "[9] R. Durall, M. Keuper, and J. Keuper, “Watch your up-convolution: CNN based generative deepfake detection,” in Proc. IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), Seattle, WA, USA, Jun. 2020, pp. 10323–10332, doi: 10.1109/CVPR42600.2020.01034.",
        "[10] Z. Gu, Y. Chen, T. Yao, S. Ding, J. Li, F. Huang, and L. Ma, “Spatiotemporal inconsistency learning for deepfake video detection,” in Proc. 29th ACM International Conference on Multimedia (ACM MM), Virtual Event, Oct. 2021, pp. 3473–3481, doi: 10.1145/3474085.3475556.",
        "[11] A. Haliassos, K. Vougioukas, S. Petridis, and M. Pantic, “Lips don't lie: A generalisable and robust approach to face forgery detection,” in Proc. IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), Virtual Event, Jun. 2021, pp. 5039–5049, doi: 10.1109/CVPR46437.2021.00500.",
        "[12] S.-Y. Wang, O. Wang, R. Zhang, A. Owens, and A. A. Efros, “CNN-generated images are surprisingly easy to spot... for now,” in Proc. IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), Seattle, WA, USA, Jun. 2020, pp. 8695–8704, doi: 10.1109/CVPR42600.2020.00872.",
        "[13] U. Ojha, Y. Li, and Y. J. Lee, “Towards universal fake image detectors that generalize across generative models,” in Proc. IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), Vancouver, BC, Canada, Jun. 2023, pp. 24480–24489, doi: 10.1109/CVPR52729.2023.02345.",
        "[14] L. Verdoliva, “Media forensics for computer vision: A review,” IEEE Access, vol. 8, pp. 97935–97973, May 2020, doi: 10.1109/ACCESS.2020.2997783.",
        "[15] D. Güera and E. J. Delp, “Deepfake video detection using recurrent neural networks,” in Proc. 15th IEEE International Conference on Advanced Video and Signal Based Surveillance (AVSS), Auckland, New Zealand, Nov. 2018, pp. 1–6, doi: 10.1109/AVSS.2018.8639163."
    ]
    for r in refs:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        p.paragraph_format.line_spacing = 1.25
        p.paragraph_format.space_before = Pt(2)
        p.paragraph_format.space_after = Pt(6)
        run = p.add_run(r)
        run.font.name = 'Times New Roman'
        run.font.size = Pt(11)

    output_path = r"reports/VEC-232-CSC_Technical_Seminar_Report_Final.docx"
    doc.save(output_path)
    print(f"Report successfully generated and saved to {output_path}")

if __name__ == "__main__":
    create_report()
