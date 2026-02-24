### Project name
ContextRAD — Agentic Radiology Reporting Powered by MedGemma 1.5

### Your team
Ahmed Abdelrahman — Radiologist & AI developer. Designed the clinical workflow, agentic architecture, prompt engineering, and full-stack implementation.

### Problem statement

Radiology diagnosis is never made from images alone. Every clinical interpretation depends on context — patient history, prior imaging, laboratory results, pathology findings, and the trajectory of disease over time. Yet most medical AI tools analyze images in isolation: single image in, single prediction out. This disconnect between how AI operates and how radiologists actually reason is the fundamental barrier to clinical adoption.

In resource-limited settings — rural clinics, mobile screening units, low-infrastructure hospitals — radiologists may not have access to prior studies, lab systems, or pathology records at the point of interpretation. Even in well-equipped hospitals, integrating data from disparate EHR systems, PACS archives, and laboratory databases is a manual, time-consuming process that introduces delays and diagnostic errors.

If deployed, ContextRAD would enable: (1) Edge-deployable contextual reporting on a single GPU — with built-in quantization options to fit resource-constrained environments, (2) structured AI-assisted reports for teleradiology where specialists are unavailable, (3) reduced data integration burden so radiologists can focus on interpretation, and (4) transparent pipeline traces as educational tools for radiology residents.

### Overall solution

ContextRAD deploys MedGemma 1.5 4B as the reasoning backbone across 6 distinct roles within a dynamic agentic pipeline of 13 tools:

1. Radiology image analysis — independent structured FINDINGS/IMPRESSION reports per study
2. Finding localization — anatomical location extraction with GradCAM attention heatmaps from SigLIP's vision encoder
3. Histopathology analysis — pathology slide reports leveraging SigLIP's histopathology pre-training
4. EHR parsing — structured JSON extraction from free-text clinical narratives
5. Comparison synthesis — text integration of independent study reports with GradCAM attention difference maps
6. Overall analysis — comprehensive two-stage integration of all clinical sources into a field-by-field final report with anti-hallucination constraints

MedASR (HAI-DEF) provides clinical speech recognition for voice-based input of clinical history and radiologist comments. OCR extraction handles uploaded clinical documents (PDFs, scanned images).

The agent dynamically selects which tools to invoke based on available inputs — a single-study case activates a subset of tools; a two-study comparison with pathology and documents activates all 13. Every tool call is recorded with reasoning, inputs, outputs, and timing for full auditability.

### Technical details

Anti-hallucination architecture: Final report fields use extraction-based prompts (e.g., "copy words from the report," "use only words from the reports") with 50–80 token limits per field. Each study is analyzed independently — MedGemma never sees two images simultaneously. Longitudinal comparison uses deterministic GradCAM attention difference maps from SigLIP's vision encoder, not text generation. Multi-stage post-processing removes disclaimers, chain-of-thought leakage, and block repetitions.

Human-in-the-loop: Every AI-generated section has inline edit buttons. The quality gate always flags requires_human_review=True. The AI drafts; the clinician decides.

Edge AI: Three quantization modes via BitsAndBytes — bfloat16, INT8, INT4 — with built-in quantization options to fit resource-constrained environments. All processing runs locally with zero data transmission.

GradCAM visualization: Hooks into Q/K projections of SigLIP's last 4 encoder layers (16 heads) with border patch suppression, log-scale normalization, warm-only colormap, and 80th-percentile thresholding. Attention difference maps highlight increased (red) vs decreased (blue) attention between studies.

Multi-modal inputs: DICOM, NIfTI, PNG/JPEG, PDF documents (OCR via pdfplumber + pytesseract), audio (MedASR), histopathology slides.

Stack: Streamlit, PyTorch + Transformers, SimpleITK, pdfplumber + pytesseract, pydicom + nibabel. ~5,200 lines across 10 Python modules.

---

**Links:**
- Video: https://www.youtube.com/watch?v=JHrPuwBjrmM
- Code: https://github.com/ahmedouves/contextrad
- Live demo: https://contextrad.irad.app
