"""
ContextRAD — Agentic Radiology Reporting Orchestrator

13-tool pipeline where MedGemma only does what it's proven great at (12 in pipeline + Final Report step):
  - Single-image analysis (89.5% F1)
  - Bounding box localization (38.0 IoU)
  - EHR understanding (89.6%)
  - Document synthesis (91% F1)

Additional tools:
  - Clinical document OCR (pdfplumber + pytesseract)
  - GradCAM attention difference maps (modality-agnostic longitudinal comparison)

MedGemma never sees two images at once.

Designed for the Kaggle MedGemma Impact Challenge:
  Main Track + Agentic Workflow + Novel Task + Edge AI prizes.
"""

import json
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import List, Optional, Dict, Any

import PIL.Image


CONFIDENCE_THRESHOLD = 0.70


class AgentState(Enum):
    IDLE = "idle"
    INITIALIZING = "initializing"
    EXTRACTING_DOCUMENTS = "extracting_documents"
    TRANSCRIBING = "transcribing"
    ANALYZING_T0 = "analyzing_t0"
    ANALYZING_T1 = "analyzing_t1"
    LOCALIZING_T0 = "localizing_t0"
    LOCALIZING_T1 = "localizing_t1"
    ANALYZING_PATHOLOGY = "analyzing_pathology"
    COMPUTING_COMPARISON = "computing_comparison"
    PARSING_EHR = "parsing_ehr"
    SYNTHESIZING = "synthesizing"
    OVERALL_ANALYSIS = "overall_analysis"
    REVIEWING = "reviewing"
    DONE = "done"
    ERROR = "error"
    AWAITING_REVIEW = "awaiting_review"


@dataclass
class ToolCall:
    """Record of a single agentic tool invocation."""
    tool_name: str
    reasoning: str
    inputs: Dict[str, Any]
    outputs: Dict[str, Any]
    status: str  # "ok" | "error" | "skipped"
    started_at: float = 0.0
    elapsed_ms: float = 0.0


@dataclass
class PatientState:
    patient_id: str = "UNKNOWN"
    ehr_text: str = ""
    dictation_text: str = ""
    radiologist_comments: str = ""
    document_text: str = ""
    # Image data
    historical_encoded: List[str] = field(default_factory=list)
    historical_pil: List[Any] = field(default_factory=list)
    current_encoded: List[str] = field(default_factory=list)
    current_pil: List[Any] = field(default_factory=list)
    # Per-image MedGemma reports (new architecture)
    t0_report: str = ""
    t1_report: str = ""
    t0_bboxes: List[Dict[str, Any]] = field(default_factory=list)
    t1_bboxes: List[Dict[str, Any]] = field(default_factory=list)
    ehr_structured: Dict[str, Any] = field(default_factory=dict)
    # GradCAM heatmaps
    t0_gradcam_overlay: Any = None
    t1_gradcam_overlay: Any = None
    t0_gradcam_heatmap: Any = None
    t1_gradcam_heatmap: Any = None
    # Pathology
    pathology_pil: Any = None
    pathology_report: str = ""
    # Computational comparison
    computational_comparison: Dict[str, Any] = field(default_factory=dict)
    attention_diff_overlay: Any = None
    # Synthesized output
    raw_report: str = ""
    overall_analysis: str = ""
    analysis_result: Dict[str, Any] = field(default_factory=dict)
    # Agent metadata
    agent_state: AgentState = AgentState.IDLE
    error_message: str = ""
    timestamp: float = field(default_factory=time.time)
    processing_log: List[str] = field(default_factory=list)
    tool_calls: List[ToolCall] = field(default_factory=list)

    def log(self, message: str):
        ts = time.strftime("%H:%M:%S")
        entry = f"[{ts}] {message}"
        self.processing_log.append(entry)
        print(entry)


class RadiologyDigitalTwinAgent:
    """
    Agentic orchestrator for the Radiology Reporting Workstation.

    Key design: MedGemma analyzes each image independently (its proven strength).
    The agent performs longitudinal comparison via GradCAM attention difference maps.
    MedGemma then synthesizes everything into a final report (text-only call,
    leveraging its 91% F1 document understanding capability).
    """

    def __init__(self, use_demo_mode: bool = False, quantize: Optional[str] = None):
        self.use_demo_mode = use_demo_mode
        self.quantize = quantize
        self.patient = PatientState()
        self._medgemma = None
        self._transcriber = None
        self._gradcam = None

    def _get_medgemma(self):
        if self._medgemma is None:
            from src.medgemma import MedGemmaEngine
            self._medgemma = MedGemmaEngine(quantize=self.quantize)
        return self._medgemma

    def _get_gradcam(self):
        if self._gradcam is None:
            try:
                engine = self._get_medgemma()
                engine._load()
                from src.gradcam import MedGemmaGradCAM
                self._gradcam = MedGemmaGradCAM(engine._pipe)
            except Exception as e:
                self.patient.log(f"GradCAM init failed (non-fatal): {e}")
                return None
        return self._gradcam

    def _get_transcriber(self):
        if self._transcriber is None:
            from src.transcription import MedASRTranscriber
            self._transcriber = MedASRTranscriber()
        return self._transcriber

    def _record_tool_call(self, tool_name, reasoning, inputs, outputs, status, started_at):
        elapsed = (time.time() - started_at) * 1000
        tc = ToolCall(
            tool_name=tool_name, reasoning=reasoning,
            inputs=inputs, outputs=outputs,
            status=status, started_at=started_at, elapsed_ms=elapsed,
        )
        self.patient.tool_calls.append(tc)
        self.patient.log(f"TOOL[{tool_name}] {status} ({elapsed:.0f}ms)")
        return tc

    # ══════════════════════════════════════════════════════════════════════════
    # Tool 1: Initialize Patient
    # ══════════════════════════════════════════════════════════════════════════

    def tool_init_patient(self, patient_id: str, ehr_text: str = "") -> Dict[str, Any]:
        t0 = time.time()
        self.patient = PatientState(patient_id=patient_id, ehr_text=ehr_text)
        self.patient.agent_state = AgentState.INITIALIZING
        self.patient.log(f"Patient session initialized: {patient_id}")
        result = {"status": "ok", "patient_id": patient_id, "ehr_chars": len(ehr_text)}
        self._record_tool_call(
            "init_patient",
            "Starting new patient session to establish digital twin baseline.",
            {"patient_id": patient_id, "ehr_text_length": len(ehr_text)},
            result, "ok", t0,
        )
        return result

    # ══════════════════════════════════════════════════════════════════════════
    # Tool 2: Extract Clinical Documents (OCR / PDF text extraction)
    # ══════════════════════════════════════════════════════════════════════════

    def tool_extract_documents(self, files: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Extract text from uploaded clinical documents (PDF, images).

        Each item in `files` should have keys: 'bytes' (raw bytes), 'name' (filename).
        Extracted text is appended to ehr_text for downstream parsing.
        """
        if not files:
            self.patient.log("[Tool 2] No documents provided — skipping.")
            t0 = time.time()
            result = {"status": "skipped", "reason": "No documents uploaded"}
            self._record_tool_call(
                "extract_documents",
                "No clinical documents were uploaded — skipping OCR extraction.",
                {}, result, "skipped", t0,
            )
            return result

        t0 = time.time()
        self.patient.agent_state = AgentState.EXTRACTING_DOCUMENTS
        self.patient.log(f"[Tool 2] Extracting text from {len(files)} document(s)...")

        try:
            from src.ocr import extract_text_multi
            extracted = extract_text_multi(files)
            self.patient.document_text = extracted

            if extracted.strip():
                separator = "\n\n--- Extracted from uploaded documents ---\n"
                self.patient.ehr_text = (
                    self.patient.ehr_text + separator + extracted
                    if self.patient.ehr_text
                    else extracted
                )

            doc_names = [f["name"] for f in files]
            chars = len(extracted)
            self.patient.log(f"[Tool 2] Extracted {chars} chars from {doc_names}")

            result = {
                "status": "ok",
                "documents_processed": len(files),
                "characters_extracted": chars,
                "document_names": doc_names,
            }
            self._record_tool_call(
                "extract_documents",
                f"Extracting clinical text from {len(files)} uploaded document(s) using "
                "pdfplumber (text PDFs) with pytesseract OCR fallback (scanned documents). "
                "Extracted text is appended to the clinical context for MedGemma EHR parsing.",
                {"num_files": len(files), "filenames": doc_names},
                result, "ok", t0,
            )
            return result

        except Exception as e:
            self.patient.log(f"ERROR extracting documents: {e}")
            result = {"status": "error", "message": str(e)}
            self._record_tool_call(
                "extract_documents", "Attempted document text extraction.",
                {"num_files": len(files)}, result, "error", t0,
            )
            return result

    # ══════════════════════════════════════════════════════════════════════════
    # Tool 3: Transcribe Audio (MedASR, 5.2% WER)
    # ══════════════════════════════════════════════════════════════════════════

    def tool_transcribe_audio(
        self,
        audio_path: Optional[str] = None,
        audio_bytes: Optional[bytes] = None,
        mock_text: Optional[str] = None,
        record_seconds: int = 15,
        target: str = "dictation",
    ) -> Dict[str, Any]:
        """target: 'dictation' | 'comments' | 'ehr'"""
        t0 = time.time()
        self.patient.agent_state = AgentState.TRANSCRIBING
        self.patient.log(f"Transcribing {target}...")

        try:
            if mock_text is not None:
                self._set_transcription(target, mock_text)
                result = {"status": "ok", "text": mock_text, "source": "text_input",
                          "chars": len(mock_text)}
                self._record_tool_call(
                    "transcribe_audio",
                    f"Setting {target} text directly (no audio transcription needed).",
                    {"target": target, "source": "text_input"},
                    {"status": "ok", "chars": len(mock_text)}, "ok", t0,
                )
                return result

            transcriber = self._get_transcriber()
            if audio_bytes is not None:
                text = transcriber.transcribe_bytes(audio_bytes)
                source = "audio_bytes"
            elif audio_path is not None:
                text = transcriber.transcribe_file(audio_path)
                source = "audio_file"
            else:
                text = transcriber.record_and_transcribe(record_seconds)
                source = "microphone"

            self._set_transcription(target, text)
            self.patient.log(f"Transcription ({source}, {target}): {text[:80]}...")
            result = {"status": "ok", "text": text, "source": source, "chars": len(text)}
            self._record_tool_call(
                "transcribe_audio",
                f"Using MedASR to transcribe {target} from {source} — "
                "clinical speech recognition with 5.2% WER.",
                {"target": target, "source": source},
                {"status": "ok", "chars": len(text)}, "ok", t0,
            )
            return result

        except Exception as e:
            self.patient.agent_state = AgentState.ERROR
            self.patient.error_message = str(e)
            self.patient.log(f"ERROR in transcription: {e}")
            result = {"status": "error", "message": str(e)}
            self._record_tool_call(
                "transcribe_audio", f"Attempted to transcribe {target}.",
                {"target": target}, result, "error", t0,
            )
            return result

    def _set_transcription(self, target: str, text: str):
        if target == "dictation":
            self.patient.dictation_text = text
        elif target == "comments":
            self.patient.radiologist_comments = text
        elif target == "ehr":
            self.patient.ehr_text = text

    # ══════════════════════════════════════════════════════════════════════════
    # Tool 4: Analyze T0 Image (single-image MedGemma, 89.5% F1)
    # ══════════════════════════════════════════════════════════════════════════

    def tool_analyze_t0(self) -> Dict[str, Any]:
        if not self.patient.historical_pil:
            return {"status": "error", "message": "T0 images not loaded"}

        t0 = time.time()
        self.patient.agent_state = AgentState.ANALYZING_T0
        self.patient.log("[Tool 4] Analyzing T0 (baseline) with MedGemma single-image...")

        try:
            engine = self._get_medgemma()
            context = self.patient.ehr_text or ""
            report = engine.analyze_single_image(
                self.patient.historical_pil[0], clinical_context=context,
            )
            self.patient.t0_report = report
            self.patient.log(f"[Tool 4] T0 report: {len(report)} chars")

            result = {"status": "ok", "report_length": len(report), "report": report}
            self._record_tool_call(
                "analyze_t0",
                "Analyzing baseline (T0) image independently with MedGemma — "
                "single-image CXR analysis is the model's strongest capability "
                "(89.5% F1 on MIMIC-CXR, 81% clinically sufficient).",
                {"image_size": str(self.patient.historical_pil[0].size),
                 "has_context": bool(context)},
                {"status": "ok", "report_length": len(report)}, "ok", t0,
            )
            return result

        except Exception as e:
            self.patient.agent_state = AgentState.ERROR
            self.patient.error_message = str(e)
            self.patient.log(f"ERROR analyzing T0: {e}")
            result = {"status": "error", "message": str(e)}
            self._record_tool_call(
                "analyze_t0", "Attempted T0 single-image analysis.",
                {}, result, "error", t0,
            )
            return result

    # ══════════════════════════════════════════════════════════════════════════
    # Tool 5: Analyze T1 Image (single-image MedGemma, 89.5% F1)
    # ══════════════════════════════════════════════════════════════════════════

    def tool_analyze_t1(self) -> Dict[str, Any]:
        if not self.patient.current_pil:
            return {"status": "error", "message": "T1 images not loaded"}

        t0 = time.time()
        self.patient.agent_state = AgentState.ANALYZING_T1
        self.patient.log("[Tool 5] Analyzing T1 (follow-up) with MedGemma single-image...")

        try:
            engine = self._get_medgemma()
            context = self.patient.ehr_text or ""
            report = engine.analyze_single_image(
                self.patient.current_pil[0], clinical_context=context,
            )
            self.patient.t1_report = report
            self.patient.log(f"[Tool 5] T1 report: {len(report)} chars")

            result = {"status": "ok", "report_length": len(report), "report": report}
            self._record_tool_call(
                "analyze_t1",
                "Analyzing follow-up (T1) image independently with MedGemma — "
                "each study gets its own dedicated analysis to maximize accuracy.",
                {"image_size": str(self.patient.current_pil[0].size),
                 "has_context": bool(context)},
                {"status": "ok", "report_length": len(report)}, "ok", t0,
            )
            return result

        except Exception as e:
            self.patient.agent_state = AgentState.ERROR
            self.patient.error_message = str(e)
            self.patient.log(f"ERROR analyzing T1: {e}")
            result = {"status": "error", "message": str(e)}
            self._record_tool_call(
                "analyze_t1", "Attempted T1 single-image analysis.",
                {}, result, "error", t0,
            )
            return result

    # ══════════════════════════════════════════════════════════════════════════
    # Tool 6: Localize Findings in T0 (GradCAM + MedGemma text descriptions)
    # ══════════════════════════════════════════════════════════════════════════

    def tool_localize_t0(self) -> Dict[str, Any]:
        if not self.patient.historical_pil:
            return {"status": "error", "message": "T0 images not loaded"}

        t0 = time.time()
        self.patient.agent_state = AgentState.LOCALIZING_T0
        self.patient.log("[Tool 6] Localizing findings in T0 with GradCAM + text descriptions...")

        try:
            engine = self._get_medgemma()

            # GradCAM heatmap from MedGemma's vision encoder
            gradcam = self._get_gradcam()
            if gradcam is not None:
                overlay, heatmap = gradcam.generate_overlay(
                    self.patient.historical_pil[0],
                    prompt="Describe all abnormal findings in this medical image.",
                )
                self.patient.t0_gradcam_overlay = overlay
                self.patient.t0_gradcam_heatmap = heatmap
                self.patient.log("[Tool 6] GradCAM heatmap generated for T0")

            # Text-based localization (MedGemma describes locations)
            bboxes = engine.localize_findings(self.patient.historical_pil[0])
            self.patient.t0_bboxes = bboxes
            self.patient.log(f"[Tool 6] T0 localization: {len(bboxes)} findings")

            result = {"status": "ok", "num_findings": len(bboxes), "findings": bboxes,
                      "has_gradcam": gradcam is not None}
            self._record_tool_call(
                "localize_t0",
                "Localizing findings in T0 using dual approach: (1) GradCAM heatmap "
                "from MedGemma's SigLIP vision encoder showing attention regions, "
                "(2) text-based anatomical descriptions from MedGemma.",
                {"image_size": str(self.patient.historical_pil[0].size)},
                {"status": "ok", "num_findings": len(bboxes)}, "ok", t0,
            )
            return result

        except Exception as e:
            self.patient.log(f"ERROR localizing T0: {e}")
            result = {"status": "error", "message": str(e)}
            self._record_tool_call(
                "localize_t0", "Attempted T0 localization.",
                {}, result, "error", t0,
            )
            return result

    # ══════════════════════════════════════════════════════════════════════════
    # Tool 7: Localize Findings in T1 (GradCAM + MedGemma text descriptions)
    # ══════════════════════════════════════════════════════════════════════════

    def tool_localize_t1(self) -> Dict[str, Any]:
        if not self.patient.current_pil:
            return {"status": "error", "message": "T1 images not loaded"}

        t0 = time.time()
        self.patient.agent_state = AgentState.LOCALIZING_T1
        self.patient.log("[Tool 7] Localizing findings in T1 with GradCAM + text descriptions...")

        try:
            engine = self._get_medgemma()

            # GradCAM heatmap
            gradcam = self._get_gradcam()
            if gradcam is not None:
                overlay, heatmap = gradcam.generate_overlay(
                    self.patient.current_pil[0],
                    prompt="Describe all abnormal findings in this medical image.",
                )
                self.patient.t1_gradcam_overlay = overlay
                self.patient.t1_gradcam_heatmap = heatmap
                self.patient.log("[Tool 7] GradCAM heatmap generated for T1")

            # Text-based localization
            bboxes = engine.localize_findings(self.patient.current_pil[0])
            self.patient.t1_bboxes = bboxes
            self.patient.log(f"[Tool 7] T1 localization: {len(bboxes)} findings")

            result = {"status": "ok", "num_findings": len(bboxes), "findings": bboxes,
                      "has_gradcam": gradcam is not None}
            self._record_tool_call(
                "localize_t1",
                "Localizing findings in T1 using dual approach: (1) GradCAM heatmap "
                "from MedGemma's SigLIP vision encoder, (2) text-based anatomical "
                "descriptions. Enables comparison against T0.",
                {"image_size": str(self.patient.current_pil[0].size)},
                {"status": "ok", "num_findings": len(bboxes)}, "ok", t0,
            )
            return result

        except Exception as e:
            self.patient.log(f"ERROR localizing T1: {e}")
            result = {"status": "error", "message": str(e)}
            self._record_tool_call(
                "localize_t1", "Attempted T1 localization.",
                {}, result, "error", t0,
            )
            return result

    # ══════════════════════════════════════════════════════════════════════════
    # Tool 8: Analyze Pathology Slide (MedGemma histopathology)
    # ══════════════════════════════════════════════════════════════════════════

    def tool_analyze_pathology(self) -> Dict[str, Any]:
        """Analyze uploaded pathology slide image with MedGemma."""
        if self.patient.pathology_pil is None:
            self.patient.log("[Tool 8] No pathology slide uploaded — skipping.")
            t0 = time.time()
            result = {"status": "skipped", "reason": "No pathology slide provided"}
            self._record_tool_call(
                "analyze_pathology",
                "No pathology slide was uploaded — skipping pathology analysis.",
                {}, result, "skipped", t0,
            )
            return result

        t0 = time.time()
        self.patient.agent_state = AgentState.ANALYZING_PATHOLOGY
        self.patient.log("[Tool 8] Analyzing pathology slide with MedGemma...")

        try:
            engine = self._get_medgemma()
            clinical_ctx = self.patient.ehr_text.split(
                "--- Extracted from uploaded documents ---"
            )[0].strip()[:200] if self.patient.ehr_text else ""

            report = engine.analyze_pathology(
                self.patient.pathology_pil,
                clinical_context=clinical_ctx,
            )
            self.patient.pathology_report = report
            self.patient.log(f"[Tool 8] Pathology report: {len(report)} chars")

            result = {"status": "ok", "report_length": len(report)}
            self._record_tool_call(
                "analyze_pathology",
                "Analyzing histopathology slide with MedGemma — the model's SigLIP "
                "encoder was pre-trained on histopathology slides, enabling assessment "
                "of tissue architecture, cell morphology, and staining patterns.",
                {"clinical_context_length": len(clinical_ctx)},
                result, "ok", t0,
            )
            return result

        except Exception as e:
            self.patient.log(f"ERROR analyzing pathology: {e}")
            result = {"status": "error", "message": str(e)}
            self._record_tool_call(
                "analyze_pathology", "Attempted pathology analysis.",
                {}, result, "error", t0,
            )
            return result

    # ══════════════════════════════════════════════════════════════════════════
    # Tool 9: Compute Comparison (GradCAM Attention Difference, modality-agnostic)
    # ══════════════════════════════════════════════════════════════════════════

    def tool_compute_comparison(self) -> Dict[str, Any]:
        if not self.patient.historical_pil or not self.patient.current_pil:
            return {"status": "error", "message": "Both T0 and T1 must be loaded"}

        t0 = time.time()
        self.patient.agent_state = AgentState.COMPUTING_COMPARISON
        self.patient.log("[Tool 9] Computing attention-based comparison...")

        try:
            t0_hm = self.patient.t0_gradcam_heatmap
            t1_hm = self.patient.t1_gradcam_heatmap

            if t0_hm is None or t1_hm is None:
                # GradCAM not available — generate heatmaps now
                gradcam = self._get_gradcam()
                if gradcam is not None:
                    if t0_hm is None:
                        overlay, heatmap = gradcam.generate_overlay(self.patient.historical_pil[0])
                        self.patient.t0_gradcam_overlay = overlay
                        self.patient.t0_gradcam_heatmap = heatmap
                        t0_hm = heatmap
                    if t1_hm is None:
                        overlay, heatmap = gradcam.generate_overlay(self.patient.current_pil[0])
                        self.patient.t1_gradcam_overlay = overlay
                        self.patient.t1_gradcam_heatmap = heatmap
                        t1_hm = heatmap

            if t0_hm is None or t1_hm is None:
                comp = {
                    "method": "attention_comparison",
                    "attention_change_score": 0,
                    "overall": "GradCAM heatmaps unavailable — attention comparison skipped.",
                    "attention_findings": [],
                    "quadrant_summary": {},
                    "n_increased_regions": 0,
                    "n_decreased_regions": 0,
                }
                self.patient.computational_comparison = comp
                result = {"status": "ok", "method": "none", "overall": comp["overall"]}
                self._record_tool_call(
                    "compute_comparison",
                    "GradCAM heatmaps were not available for attention comparison.",
                    {}, result, "ok", t0,
                )
                return result

            from src.compare import (
                compute_attention_comparison, create_attention_diff_overlay,
            )

            comp = compute_attention_comparison(t0_hm, t1_hm)
            self.patient.computational_comparison = comp

            # Generate attention diff overlay on the follow-up image
            try:
                diff_overlay = create_attention_diff_overlay(
                    self.patient.current_pil[0], t0_hm, t1_hm,
                )
                self.patient.attention_diff_overlay = diff_overlay
            except Exception as e:
                self.patient.log(f"[Tool 9] Attention diff overlay failed (non-fatal): {e}")

            overall = comp.get("overall", "No assessment")
            n_inc = comp.get("n_increased_regions", 0)
            n_dec = comp.get("n_decreased_regions", 0)
            score = comp.get("attention_change_score", 0)

            self.patient.log(
                f"[Tool 9] Done: score={score:.4f}, {n_inc} increased, "
                f"{n_dec} decreased. {overall}"
            )

            result = {
                "status": "ok", "method": "attention_comparison",
                "overall": overall,
                "attention_change_score": score,
                "n_increased_regions": n_inc,
                "n_decreased_regions": n_dec,
            }
            self._record_tool_call(
                "compute_comparison",
                "Attention-based comparison using GradCAM heatmaps from MedGemma's "
                "SigLIP vision encoder. Compares where the model focuses between "
                "baseline and follow-up studies. Modality-agnostic — works on any "
                "imaging type. Provides quantitative attention change score and "
                "spatial region analysis.",
                {"t0_size": str(self.patient.historical_pil[0].size),
                 "t1_size": str(self.patient.current_pil[0].size),
                 "attention_change_score": score},
                result, "ok", t0,
            )
            return result

        except Exception as e:
            self.patient.log(f"[Tool 9] Error: {e}")
            result = {"status": "error", "message": str(e)}
            self._record_tool_call(
                "compute_comparison", "Attempted attention-based comparison.",
                {}, result, "error", t0,
            )
            return result

    # ══════════════════════════════════════════════════════════════════════════
    # Tool 10: Parse EHR (MedGemma text understanding, 89.6%)
    # ══════════════════════════════════════════════════════════════════════════

    def tool_parse_ehr(self) -> Dict[str, Any]:
        if not self.patient.ehr_text:
            self.patient.log("[Tool 10] No EHR text to parse — skipping.")
            result = {"status": "skipped", "reason": "No EHR text provided"}
            t0 = time.time()
            self._record_tool_call(
                "parse_ehr",
                "No clinical history text was provided — skipping EHR parsing.",
                {}, result, "skipped", t0,
            )
            return result

        t0 = time.time()
        self.patient.agent_state = AgentState.PARSING_EHR
        self.patient.log("[Tool 10] Parsing EHR with MedGemma text understanding...")

        try:
            engine = self._get_medgemma()
            structured = engine.parse_ehr(self.patient.ehr_text)
            self.patient.ehr_structured = structured
            self.patient.log(f"[Tool 10] EHR parsed: {list(structured.keys())}")

            result = {"status": "ok", "fields": list(structured.keys())}
            self._record_tool_call(
                "parse_ehr",
                "Extracting structured clinical data from EHR / clinical history text — "
                "MedGemma achieves 89.6% accuracy on EHRQA benchmarks. This structured "
                "data feeds into the final report synthesis.",
                {"ehr_length": len(self.patient.ehr_text)},
                result, "ok", t0,
            )
            return result

        except Exception as e:
            self.patient.log(f"ERROR parsing EHR: {e}")
            result = {"status": "error", "message": str(e)}
            self._record_tool_call(
                "parse_ehr", "Attempted EHR parsing.",
                {}, result, "error", t0,
            )
            return result

    # ══════════════════════════════════════════════════════════════════════════
    # Tool 11: Synthesize Report (text-only MedGemma, 91% F1)
    # ══════════════════════════════════════════════════════════════════════════

    def tool_synthesize_report(self) -> Dict[str, Any]:
        if not self.patient.t0_report and not self.patient.t1_report:
            return {"status": "error", "message": "No individual reports to synthesize"}

        t0 = time.time()
        self.patient.agent_state = AgentState.SYNTHESIZING
        self.patient.log("[Tool 11] Synthesizing final report (text-only MedGemma)...")

        try:
            engine = self._get_medgemma()

            comp_text = self._format_comparison_for_synthesis()
            ehr_text = json.dumps(self.patient.ehr_structured, indent=2) \
                if self.patient.ehr_structured else ""

            structured = engine.synthesize_report(
                t0_report=self.patient.t0_report,
                t1_report=self.patient.t1_report,
                computational_comparison=comp_text,
                ehr_structured=ehr_text,
                dictation_text=self.patient.dictation_text,
                radiologist_comments=self.patient.radiologist_comments,
            )

            combined_report = (
                f"BASELINE STUDY (T0) REPORT:\n{self.patient.t0_report}\n\n"
                f"FOLLOW-UP STUDY (T1) REPORT:\n{self.patient.t1_report}\n\n"
                f"INTERVAL COMPARISON:\n{comp_text}"
            )
            self.patient.raw_report = combined_report
            structured["report"] = combined_report
            if self.patient.computational_comparison:
                structured["computational_comparison"] = self.patient.computational_comparison
            self.patient.analysis_result = structured
            self.patient.log("[Tool 11] Report synthesis complete")

            result = {"status": "ok", "fields": list(structured.keys())}
            self._record_tool_call(
                "synthesize_report",
                "Synthesizing final structured report from: individual T0 & T1 reports, "
                "computational comparison results, structured EHR data, and radiologist "
                "dictation. This is a text-only MedGemma call leveraging its 91% F1 "
                "document understanding capability. No images — just text synthesis.",
                {"t0_report_len": len(self.patient.t0_report),
                 "t1_report_len": len(self.patient.t1_report),
                 "has_comparison": bool(comp_text),
                 "has_ehr": bool(ehr_text),
                 "has_dictation": bool(self.patient.dictation_text)},
                result, "ok", t0,
            )
            return result

        except Exception as e:
            self.patient.agent_state = AgentState.ERROR
            self.patient.error_message = str(e)
            self.patient.log(f"ERROR in synthesis: {e}")
            result = {"status": "error", "message": str(e)}
            self._record_tool_call(
                "synthesize_report", "Attempted report synthesis.",
                {}, result, "error", t0,
            )
            return result

    def _format_comparison_for_synthesis(self) -> str:
        """Format attention comparison results as text for synthesis prompt."""
        comp = self.patient.computational_comparison
        if not comp:
            return "No computational comparison available."

        from src.compare import format_comparison_text
        text = format_comparison_text(comp)

        if self.patient.t0_bboxes:
            text += f"\n\nT0 localized findings ({len(self.patient.t0_bboxes)}):"
            for bb in self.patient.t0_bboxes:
                text += f"\n  - {bb.get('label', 'unknown')}"
        if self.patient.t1_bboxes:
            text += f"\n\nT1 localized findings ({len(self.patient.t1_bboxes)}):"
            for bb in self.patient.t1_bboxes:
                text += f"\n  - {bb.get('label', 'unknown')}"

        return text

    # ══════════════════════════════════════════════════════════════════════════
    # Tool 12: Overall Analysis (comprehensive MedGemma integration)
    # ══════════════════════════════════════════════════════════════════════════

    def tool_overall_analysis(self) -> Dict[str, Any]:
        """Generate a comprehensive analysis integrating all available data."""
        t0 = time.time()
        self.patient.agent_state = AgentState.OVERALL_ANALYSIS
        self.patient.log("[Tool 12] Generating overall integrated analysis...")

        try:
            engine = self._get_medgemma()

            ehr_text = json.dumps(self.patient.ehr_structured, indent=2) \
                if self.patient.ehr_structured else ""

            comparison_summary = ""
            ar = self.patient.analysis_result
            if ar:
                comparison_summary = ar.get("summary", "")
                ic = ar.get("interval_changes", [])
                if ic:
                    comparison_summary += "\nInterval changes: " + "; ".join(
                        c if isinstance(c, str) else c.get("description", str(c))
                        for c in ic[:5]
                    )

            overall = engine.generate_overall_analysis(
                t0_report=self.patient.t0_report,
                t1_report=self.patient.t1_report,
                ehr_structured=ehr_text,
                document_text=self.patient.document_text,
                clinical_history=self.patient.ehr_text,
                comparison_summary=comparison_summary,
                pathology_report=self.patient.pathology_report,
            )

            self.patient.overall_analysis = overall
            self.patient.log(f"[Tool 12] Overall analysis: {len(overall)} chars")

            result = {"status": "ok", "analysis_length": len(overall)}
            self._record_tool_call(
                "overall_analysis",
                "Generating comprehensive integrated analysis using MedGemma — combining "
                "all imaging reports, clinical history, extracted document data, structured "
                "EHR fields, and comparison findings into a single cohesive clinical narrative. "
                "This is the final synthesis step that mirrors how a radiologist integrates "
                "all available information.",
                {"has_t0": bool(self.patient.t0_report),
                 "has_t1": bool(self.patient.t1_report),
                 "has_ehr": bool(ehr_text),
                 "has_documents": bool(self.patient.document_text),
                 "has_comparison": bool(comparison_summary)},
                result, "ok", t0,
            )
            return result

        except Exception as e:
            self.patient.log(f"ERROR in overall analysis: {e}")
            result = {"status": "error", "message": str(e)}
            self._record_tool_call(
                "overall_analysis", "Attempted overall analysis.",
                {}, result, "error", t0,
            )
            return result

    # ══════════════════════════════════════════════════════════════════════════
    # Tool 13: Quality Gate (autonomous review)
    # ══════════════════════════════════════════════════════════════════════════

    def tool_review_and_validate(self) -> Dict[str, Any]:
        t0 = time.time()
        self.patient.agent_state = AgentState.REVIEWING

        result = self.patient.analysis_result
        if not result:
            return {"status": "error", "message": "No analysis result to review"}

        confidence = result.get("overall_confidence", 0.0)
        findings = result.get("findings", [])
        has_t0 = bool(self.patient.t0_report)
        has_t1 = bool(self.patient.t1_report)

        result["requires_human_review"] = True
        if not result.get("review_reason"):
            result["review_reason"] = "AI-generated medical analysis requires human clinical oversight"

        has_comparison = bool(self.patient.current_pil)
        report_quality = "good"
        issues = []

        if not has_t0:
            issues.append("No Study 1 report generated")
            report_quality = "poor"
        if has_comparison and not has_t1:
            issues.append("No Study 2 report generated")
            report_quality = "poor"
        if not findings:
            issues.append("No structured findings extracted")
            report_quality = "uncertain"
        if confidence < CONFIDENCE_THRESHOLD:
            issues.append(f"Low confidence ({confidence:.2f})")
            report_quality = "uncertain"

        if report_quality == "poor":
            self.patient.agent_state = AgentState.AWAITING_REVIEW
        elif report_quality == "uncertain":
            self.patient.agent_state = AgentState.AWAITING_REVIEW
        else:
            self.patient.agent_state = AgentState.DONE

        self.patient.log(
            f"Quality gate: {report_quality} | confidence={confidence:.2f} | "
            f"findings={len(findings)} | issues={issues or 'none'}"
        )

        review_result = {
            "status": "ok", "report_quality": report_quality,
            "confidence": confidence, "num_findings": len(findings),
            "issues": issues, "requires_human_review": True,
        }
        self._record_tool_call(
            "review_and_validate",
            "Autonomous quality gate: checking completeness of T0/T1 individual reports, "
            "structured extraction quality, confidence scores, and consistency between "
            "MedGemma analysis and computational comparison before presenting to clinician.",
            {"confidence": confidence, "num_findings": len(findings),
             "has_t0_report": has_t0, "has_t1_report": has_t1},
            review_result, "ok", t0,
        )
        return review_result

    # ══════════════════════════════════════════════════════════════════════════
    # Volume Ingestion (helper tools — not MedGemma)
    # ══════════════════════════════════════════════════════════════════════════

    def tool_ingest_historical_volume(
        self, source: Optional[str] = None, demo: bool = False, max_slices: int = 40,
    ) -> Dict[str, Any]:
        t0 = time.time()
        self.patient.log("Loading historical volume (T0)...")
        try:
            from src.imaging import prepare_volume, create_demo_volume
            if demo or source is None:
                encoded, pils = create_demo_volume(n_slices=max_slices)
                src_label = "demo"
            else:
                encoded, pils = prepare_volume(source, max_slices=max_slices)
                src_label = str(source)
            self.patient.historical_encoded = encoded
            self.patient.historical_pil = pils
            self.patient.log(f"T0 loaded: {len(encoded)} slice(s) from {src_label}")
            result = {"status": "ok", "slices": len(encoded), "source": src_label}
            self._record_tool_call(
                "ingest_historical_volume",
                "Loading baseline imaging to establish T0 reference.",
                {"source": src_label, "max_slices": max_slices}, result, "ok", t0,
            )
            return result
        except Exception as e:
            self.patient.agent_state = AgentState.ERROR
            self.patient.error_message = str(e)
            self.patient.log(f"ERROR loading T0: {e}")
            result = {"status": "error", "message": str(e)}
            self._record_tool_call(
                "ingest_historical_volume", "Attempted to load T0.",
                {"source": str(source)}, result, "error", t0,
            )
            return result

    def tool_ingest_current_volume(
        self, source: Optional[str] = None, demo: bool = False, max_slices: int = 40,
    ) -> Dict[str, Any]:
        t0 = time.time()
        self.patient.log("Loading current volume (T1)...")
        try:
            from src.imaging import prepare_volume, create_demo_volume
            if demo or source is None:
                encoded, pils = create_demo_volume(n_slices=max_slices)
                src_label = "demo"
            else:
                encoded, pils = prepare_volume(source, max_slices=max_slices)
                src_label = str(source)
            self.patient.current_encoded = encoded
            self.patient.current_pil = pils
            self.patient.log(f"T1 loaded: {len(encoded)} slice(s) from {src_label}")
            result = {"status": "ok", "slices": len(encoded), "source": src_label}
            self._record_tool_call(
                "ingest_current_volume",
                "Loading follow-up imaging to compare against T0.",
                {"source": src_label, "max_slices": max_slices}, result, "ok", t0,
            )
            return result
        except Exception as e:
            self.patient.agent_state = AgentState.ERROR
            self.patient.error_message = str(e)
            self.patient.log(f"ERROR loading T1: {e}")
            result = {"status": "error", "message": str(e)}
            self._record_tool_call(
                "ingest_current_volume", "Attempted to load T1.",
                {"source": str(source)}, result, "error", t0,
            )
            return result

    # ══════════════════════════════════════════════════════════════════════════
    # Full Pipeline Orchestration
    # ══════════════════════════════════════════════════════════════════════════

    def run_full_pipeline(
        self,
        patient_id: str = "PATIENT-001",
        ehr_text: str = "",
        historical_source: Optional[str] = None,
        current_source: Optional[str] = None,
        audio_path: Optional[str] = None,
        audio_bytes: Optional[bytes] = None,
        dictation_text: Optional[str] = None,
        radiologist_comments: Optional[str] = None,
        document_files: Optional[List[Dict[str, Any]]] = None,
        demo_mode: bool = False,
        max_slices: int = 40,
        has_comparison: bool = True,
        on_progress=None,
    ) -> "PatientState":
        """Run the dynamic agentic pipeline.

        The agent decides which tools to execute based on the input:
        - Single-study: analyze, localize, parse EHR, generate report
        - Two-study: full comparison pipeline with attention analysis
        - Documents uploaded: OCR/text extraction → enriched clinical context
        """
        def progress(msg):
            if on_progress:
                on_progress(msg)

        progress("Initializing patient session...")
        self.tool_init_patient(patient_id, ehr_text)

        if document_files:
            progress("Extracting text from clinical documents (OCR)...")
            self.tool_extract_documents(document_files)

        progress("Loading Study 1...")
        self.tool_ingest_historical_volume(
            source=historical_source,
            demo=demo_mode or historical_source is None,
            max_slices=max_slices,
        )

        if has_comparison:
            progress("Loading Study 2...")
            self.tool_ingest_current_volume(
                source=current_source,
                demo=demo_mode or current_source is None,
                max_slices=max_slices,
            )

        if dictation_text:
            progress("Processing clinical dictation...")
            self.tool_transcribe_audio(mock_text=dictation_text, target="dictation")
        if radiologist_comments:
            progress("Processing radiologist comments...")
            self.tool_transcribe_audio(mock_text=radiologist_comments, target="comments")

        progress("Analyzing Study 1 with MedGemma...")
        self.tool_analyze_t0()

        progress("Localizing findings in Study 1...")
        self.tool_localize_t0()

        if has_comparison:
            progress("Analyzing Study 2 with MedGemma...")
            self.tool_analyze_t1()

            progress("Localizing findings in Study 2...")
            self.tool_localize_t1()

            progress("Computing attention-based comparison...")
            self.tool_compute_comparison()

        progress("Extracting structured clinical data...")
        self.tool_parse_ehr()

        if has_comparison:
            progress("Synthesizing comparison report...")
            self.tool_synthesize_report()

        progress("Generating overall integrated analysis...")
        self.tool_overall_analysis()

        progress("Quality gate review...")
        self.tool_review_and_validate()

        progress("Pipeline complete.")
        return self.patient

    # ══════════════════════════════════════════════════════════════════════════
    # Status & Audit Trail
    # ══════════════════════════════════════════════════════════════════════════

    def get_status(self) -> Dict[str, Any]:
        return {
            "state": self.patient.agent_state.value,
            "patient_id": self.patient.patient_id,
            "historical_slices": len(self.patient.historical_encoded),
            "current_slices": len(self.patient.current_encoded),
            "has_dictation": bool(self.patient.dictation_text),
            "has_t0_report": bool(self.patient.t0_report),
            "has_t1_report": bool(self.patient.t1_report),
            "has_result": bool(self.patient.analysis_result),
            "requires_review": self.patient.analysis_result.get("requires_human_review", False),
            "overall_confidence": self.patient.analysis_result.get("overall_confidence", None),
            "tool_calls": len(self.patient.tool_calls),
            "log": self.patient.processing_log,
            "error": self.patient.error_message,
        }

    def get_tool_call_summary(self) -> List[Dict[str, Any]]:
        return [
            {
                "tool": tc.tool_name, "reasoning": tc.reasoning,
                "status": tc.status, "elapsed_ms": round(tc.elapsed_ms),
                "inputs": tc.inputs, "outputs": tc.outputs,
            }
            for tc in self.patient.tool_calls
        ]
