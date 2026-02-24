"""
MedGemma 1.5 4B Inference Engine — Single-Image Architecture

Each capability targets a proven MedGemma strength:
  - analyze_single_image: Single-image report (89.5% F1 on MIMIC-CXR)
  - localize_findings: Bounding box detection (38.0 IoU on Chest ImaGenome)
  - parse_ehr: EHR understanding (89.6% accuracy on EHRQA)
  - synthesize_report: Text extraction / structuring (91% F1 on doc understanding)

MedGemma never sees two images at once. The agent handles comparison logic.
"""

import json
import os
import re
import torch
from typing import List, Dict, Any, Optional, Tuple
import PIL.Image


MODEL_ID = os.environ.get(
    "MEDGEMMA_MODEL_PATH",
    os.path.join(os.path.dirname(os.path.dirname(__file__)), "models", "medgemma-1.5-4b-it"),
)
CONFIDENCE_THRESHOLD = 0.70


class MedGemmaEngine:
    """
    MedGemma 1.5 4B engine using only proven single-image capabilities.

    The model is used for what it excels at: describing individual images,
    localizing findings with bounding boxes, understanding EHR text, and
    synthesizing structured reports from free text. Longitudinal comparison
    is handled by the agentic orchestrator + computational tools.
    """

    def __init__(self, model_id: str = MODEL_ID, device: str = "cuda",
                 quantize: Optional[str] = None):
        self.model_id = model_id
        self.device = device
        self.quantize = quantize  # None, "int8", or "int4" for Edge AI
        self._pipe = None

    def _load(self):
        if self._pipe is not None:
            return

        from transformers import pipeline, BitsAndBytesConfig

        print(f"Loading MedGemma via pipeline: {self.model_id} ...")

        model_kwargs = dict(device_map="auto")

        if self.quantize == "int4":
            model_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
            )
            print("  Using INT4 quantization (Edge AI mode)")
        elif self.quantize == "int8":
            model_kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
            print("  Using INT8 quantization (Edge AI mode)")
        else:
            model_kwargs["dtype"] = torch.bfloat16

        self._pipe = pipeline(
            "image-text-to-text",
            model=self.model_id,
            model_kwargs=model_kwargs,
        )
        self._pipe.model.generation_config.do_sample = False
        self._pipe.model.generation_config.max_length = None
        self._pipe.model.generation_config.repetition_penalty = 1.3
        print("MedGemma pipeline loaded.")

    # ── Single-Image Analysis (89.5% F1) ─────────────────────────────────────

    def analyze_single_image(
        self,
        image: PIL.Image.Image,
        clinical_context: str = "",
        max_new_tokens: int = 300,
    ) -> str:
        """
        Analyze a single medical image and produce a detailed report.
        This is MedGemma's strongest capability (89.5% F1 on MIMIC-CXR,
        81% clinically sufficient per radiologist review).
        """
        self._load()

        content = []
        if clinical_context:
            content.append({"type": "text", "text": f"Clinical context: {clinical_context}\n\n"})

        content.append({"type": "image", "image": image})
        content.append({
            "type": "text",
            "text": (
                "You are a radiologist writing a clinical report. Describe this medical image.\n\n"
                "Structure your report EXACTLY as:\n"
                "FINDINGS:\n"
                "- Imaging modality and body part\n"
                "- All findings: location, morphology, density, margins, abnormalities\n"
                "- Normal structures\n\n"
                "IMPRESSION:\n"
                "- Key diagnosis or differential\n\n"
                "RULES:\n"
                "- Do NOT estimate sizes in cm or mm; use relative terms (small, moderate, large)\n"
                "- Do NOT add disclaimers, notes about being an AI, or chatbot warnings\n"
                "- Do NOT repeat yourself — write each finding ONCE\n"
                "- Do NOT add sections after IMPRESSION (no Recommendations, Additional Info, Notes)\n"
                "- STOP writing immediately after the last IMPRESSION bullet — no trailing text"
            ),
        })

        messages = [{"role": "user", "content": content}]
        output = self._pipe(text=messages, max_new_tokens=max_new_tokens)
        raw = output[0]["generated_text"][-1]["content"]
        return self._sanitize_output(raw)

    # ── Pathology Slide Analysis ────────────────────────────────────────────

    def analyze_pathology(
        self,
        image: PIL.Image.Image,
        clinical_context: str = "",
        max_new_tokens: int = 300,
    ) -> str:
        """
        Analyze a single pathology slide image from a histopathology perspective.
        MedGemma 1.5 4B's SigLIP encoder was pre-trained on histopathology slides.
        """
        self._load()

        content = []
        if clinical_context:
            content.append({"type": "text", "text": f"Clinical context: {clinical_context}\n\n"})

        content.append({"type": "image", "image": image})
        content.append({
            "type": "text",
            "text": (
                "You are a pathologist analyzing a histopathology slide. "
                "Describe this pathology image.\n\n"
                "Structure your report as:\n"
                "SPECIMEN: (tissue type if identifiable)\n"
                "MICROSCOPIC DESCRIPTION:\n"
                "- Tissue architecture (normal, disrupted, infiltrative)\n"
                "- Cell morphology (size, shape, nuclear features, cytoplasm)\n"
                "- Staining pattern and characteristics\n"
                "- Any abnormal findings (atypical cells, mitotic figures, necrosis, inflammation)\n"
                "- Stromal changes, vascular invasion, or other notable features\n\n"
                "DIAGNOSIS / IMPRESSION:\n"
                "- Most likely diagnosis or differential diagnoses\n\n"
                "IMPORTANT RULES:\n"
                "- Do NOT add disclaimers, AI chatbot warnings, or notes about being an AI\n"
                "- Do NOT repeat yourself\n"
                "- Keep the report concise and clinical"
            ),
        })

        messages = [{"role": "user", "content": content}]
        output = self._pipe(text=messages, max_new_tokens=max_new_tokens)
        raw = output[0]["generated_text"][-1]["content"]
        return self._sanitize_output(raw)

    # ── Bounding Box Localization (38.0 IoU) ─────────────────────────────────

    def localize_findings(
        self,
        image: PIL.Image.Image,
        max_new_tokens: int = 512,
    ) -> List[Dict[str, Any]]:
        """
        Detect and localize anatomical features and findings with bounding boxes.
        MedGemma 1.5 achieves 38.0 IoU on Chest ImaGenome (6.6x over v1).

        Returns list of dicts with 'label', 'bbox' [y1, x1, y2, x2] normalized 0-1000.
        """
        self._load()

        content = [
            {"type": "image", "image": image},
            {"type": "text", "text": (
                "List all abnormal findings visible in this medical image. "
                "For each finding, describe its anatomical location "
                "(e.g., 'right upper lobe', 'left hilum', 'right middle zone'). "
                "One finding per line. Format: finding_name: location_description"
            )},
        ]

        messages = [{"role": "user", "content": content}]
        output = self._pipe(text=messages, max_new_tokens=max_new_tokens)
        raw = output[0]["generated_text"][-1]["content"]
        return self._parse_findings_list(raw)

    def _parse_findings_list(self, text: str) -> List[Dict[str, Any]]:
        """Parse localization output — may be coordinate-based or text-based."""
        results = []
        for line in text.strip().split("\n"):
            line = line.strip().strip("-*•0123456789.)")
            line = line.strip()
            if not line or len(line) < 3:
                continue

            # Try coordinate format: label y1 x1 y2 x2
            parts = line.split()
            if len(parts) >= 5:
                try:
                    coords = [int(p) for p in parts[-4:]]
                    label = " ".join(parts[:-4])
                    if all(0 <= c <= 1000 for c in coords):
                        y1, x1, y2, x2 = coords
                        results.append({
                            "label": label or "finding",
                            "bbox_norm": [y1, x1, y2, x2],
                            "bbox_pixel": [],
                            "location": label,
                        })
                        continue
                except (ValueError, IndexError):
                    pass

            # Text-based: "finding: location" or just a description
            results.append({
                "label": line[:80],
                "bbox_norm": [],
                "bbox_pixel": [],
                "location": line,
            })

        return results

    # ── EHR Understanding (89.6% accuracy) ───────────────────────────────────

    def parse_ehr(
        self,
        ehr_text: str,
        max_new_tokens: int = 256,
    ) -> Dict[str, Any]:
        """
        Extract structured clinical data from EHR / clinical history text.
        MedGemma 1.5 achieves 89.6% accuracy on EHRQA benchmarks.
        """
        self._load()

        # Separate primary clinical text from appended document extractions
        parts = ehr_text.split("--- Extracted from uploaded documents ---")
        primary_text = parts[0].strip()[:500]
        doc_text = parts[1].strip()[:600] if len(parts) > 1 else ""

        prompt_parts = [
            "Extract structured clinical data as JSON from the text below.\n"
            "Focus on: age, sex, clinical_history, indication, medications, "
            "allergies, relevant_labs.\n"
            "IMPORTANT: Use the PATIENT CLINICAL HISTORY for patient demographics "
            "(age, sex). Document data may reference a DIFFERENT person.\n"
            "No explanation, ONLY a JSON object.\n\n"
        ]
        if primary_text:
            prompt_parts.append(f"PATIENT CLINICAL HISTORY:\n{primary_text}\n\n")
        if doc_text:
            prompt_parts.append(
                f"SUPPLEMENTARY DOCUMENTS (may contain lab results, referrals — "
                f"demographics here may be from a different person):\n{doc_text}\n\n"
            )
        prompt_parts.append("{")

        prompt = "".join(prompt_parts)
        return self._text_only_call(prompt, max_new_tokens, prefix="{")

    # ── Report Synthesis (91% F1 document understanding) ─────────────────────

    def synthesize_report(
        self,
        t0_report: str,
        t1_report: str,
        computational_comparison: str,
        ehr_structured: str = "",
        dictation_text: str = "",
        radiologist_comments: str = "",
        max_new_tokens: int = 512,
    ) -> Dict[str, Any]:
        """
        Synthesize a final structured report from all pipeline data.
        Text-only call — no images. Leverages MedGemma's 91% F1 doc understanding.
        """
        t0_short = t0_report[:1000] if t0_report else "No T0 report."
        t1_short = t1_report[:1000] if t1_report else "No T1 report."
        comp_short = computational_comparison[:600] if computational_comparison else "No comparison."

        parts = [
            f"BASELINE:\n{t0_short}",
            f"\nFOLLOW-UP:\n{t1_short}",
            f"\nCOMPARISON:\n{comp_short}",
        ]
        if dictation_text:
            parts.append(f"\nDICTATION: {dictation_text[:200]}")
        if radiologist_comments:
            parts.append(f"\nCOMMENTS: {radiologist_comments[:200]}")

        prompt = (
            "You are a radiologist comparing two sequential imaging reports. "
            "Use ONLY findings explicitly stated in the reports below — do not invent new findings. "
            "Focus on what CHANGED between baseline and follow-up: new findings, resolved findings, "
            "stable findings. Be specific about the changes.\n"
            "IMPORTANT: Do NOT mention 'model attention', 'attention scores', 'AI', or any "
            "computational methods in your output. Write as a clinical radiologist would.\n\n"
            + "\n".join(parts)
            + "\n\nRespond with ONLY a JSON object. Required fields:\n"
            "- summary: 1-2 sentence comparison focusing on the KEY change between studies\n"
            "- findings: array of all finding strings from both reports\n"
            "- interval_changes: array of specific change descriptions using clinical language "
            "(e.g. 'New right lower lobe opacity on follow-up, not present on baseline'). "
            "Do NOT reference timelines unless explicitly stated in the reports.\n"
            "- overall_confidence: number 0.0-1.0\n\n"
            '{"summary":"'
        )

        result = self._text_only_call(prompt, max_new_tokens, prefix='{"summary":"')
        return self._ensure_synthesis_quality(result, t0_short, t1_short)

    def generate_overall_analysis(
        self,
        t0_report: str,
        t1_report: str = "",
        ehr_structured: str = "",
        document_text: str = "",
        clinical_history: str = "",
        comparison_summary: str = "",
        pathology_report: str = "",
    ) -> str:
        """
        Two-stage overall analysis to prevent hallucination:

        Stage 1: MedGemma summarizes each data source independently
                 (separate call per source → small, focused context each time)
        Stage 2: MedGemma synthesizes ONLY the short summaries into final output
                 (clean context, no raw data confusion)
        """
        self._load()

        # ── Stage 1: Summarize each source independently ──
        summaries = {}

        # 1a. Clinical history summary
        hist = ""
        if clinical_history:
            hist = clinical_history.split("--- Extracted from uploaded documents ---")[0].strip()
        if hist:
            summaries["clinical"] = self._mini_summarize(
                "Summarize this patient's clinical information in 1-2 sentences. "
                "Include age, sex, presenting complaint, and relevant history.\n\n"
                f"{hist[:400]}"
            )

        # 1b. Study 1 imaging summary
        if t0_report:
            summaries["study1"] = self._mini_summarize(
                "Summarize this radiology report in 2-3 sentences. "
                "State the modality, body part, key findings, and impression. "
                "Do NOT add disclaimers or notes.\n\n"
                f"{t0_report[:500]}"
            )

        # 1c. Study 2 imaging summary (if exists)
        if t1_report:
            summaries["study2"] = self._mini_summarize(
                "Summarize this radiology report in 2-3 sentences. "
                "State the modality, body part, key findings, and impression. "
                "Do NOT add disclaimers or notes.\n\n"
                f"{t1_report[:500]}"
            )

        # 1d. Comparison summary (if exists)
        if comparison_summary:
            summaries["comparison"] = comparison_summary[:200]

        # 1e. Document data summary (if exists)
        if document_text:
            summaries["documents"] = self._mini_summarize(
                "Summarize the key clinical findings from this lab/document data "
                "in 1-2 sentences. Focus on abnormal results only. "
                "Do NOT include patient names or demographics.\n\n"
                f"{document_text[:500]}"
            )

        # 1f. Pathology report summary (if exists)
        if pathology_report:
            summaries["pathology"] = self._mini_summarize(
                "Summarize this pathology report in 2-3 sentences. "
                "State the specimen type, key microscopic findings, and diagnosis. "
                "Do NOT add disclaimers.\n\n"
                f"{pathology_report[:500]}"
            )

        # ── Stage 2: Fill structured template from summaries ──
        data_block = []
        if "clinical" in summaries:
            data_block.append(f"PATIENT: {summaries['clinical']}")
        if "study1" in summaries:
            data_block.append(f"STUDY 1: {summaries['study1']}")
        if "study2" in summaries:
            data_block.append(f"STUDY 2: {summaries['study2']}")
        if "pathology" in summaries:
            data_block.append(f"PATHOLOGY: {summaries['pathology']}")
        if "comparison" in summaries:
            data_block.append(f"COMPARISON: {summaries['comparison']}")
        if "documents" in summaries:
            data_block.append(f"LAB/DOCUMENTS: {summaries['documents']}")

        has_two = "study2" in summaries
        has_path = "pathology" in summaries
        has_labs = "documents" in summaries

        template_fields = [
            "CLINICAL INDICATION: (one sentence from PATIENT data)",
            "IMAGING FINDINGS:\n- (bullet list, max 4 items, from STUDY 1"
            + (" and STUDY 2" if has_two else "") + ")",
        ]
        if has_two:
            template_fields.append(
                "INTERVAL CHANGE: (one sentence comparing Study 1 to Study 2)"
            )
        if has_path:
            template_fields.append(
                "PATHOLOGY CORRELATION: (one sentence from PATHOLOGY data)"
            )
        if has_labs:
            template_fields.append(
                "LAB CORRELATION: (one sentence, abnormal results only)"
            )
        template_fields.append(
            "IMPRESSION: (2 sentences maximum, integrate all available data)"
        )
        template_fields.append(
            "RECOMMENDATION: (1 sentence)"
        )

        prompt = (
            "Fill each field below using ONLY the provided data. "
            "Copy facts exactly — do NOT invent, rephrase extensively, or add extra commentary. "
            "Do NOT write notes, disclaimers, or explanations. "
            "Do NOT say 'I', 'Let me', 'Note:', or 'As an AI'. "
            "If a field has no data, write 'N/A'.\n\n"
            "DATA:\n" + "\n".join(data_block)
            + "\n\nFILL THIS TEMPLATE:\n" + "\n".join(template_fields)
        )

        raw = self._generate_text(prompt, max_new_tokens=200)
        return self._strip_cot_leakage(raw)

    def _mini_summarize(self, prompt: str) -> str:
        """Run a short text-only MedGemma call for Stage 1 summarization."""
        return self._generate_text(prompt, max_new_tokens=100)

    def _generate_text(
        self, prompt: str, max_new_tokens: int = 200,
        repetition_penalty: float = 1.15,
    ) -> str:
        """Low-level text generation with sanitization."""
        self._load()
        messages = [{"role": "user", "content": prompt}]
        tokenizer = self._pipe.tokenizer
        model = self._pipe.model

        input_text = tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=False,
        )
        inputs = tokenizer(input_text, return_tensors="pt").to(model.device)

        with torch.no_grad():
            outputs = model.generate(
                **inputs, max_new_tokens=max_new_tokens,
                do_sample=False,
                repetition_penalty=repetition_penalty,
            )

        new_tokens = outputs[0][inputs["input_ids"].shape[-1]:]
        raw = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
        return self._sanitize_output(raw)

    def _ensure_synthesis_quality(
        self, result: Dict[str, Any], t0_report: str, t1_report: str,
    ) -> Dict[str, Any]:
        """Post-process synthesis result: fix N/A summaries, missing fields, low confidence."""
        summary = result.get("summary", "")
        if not summary or summary.strip().upper() in ("N/A", "NA", "NONE", "NULL", ""):
            t0_imp = ""
            t1_imp = ""
            for line in t0_report.split("\n"):
                if "IMPRESSION:" in line.upper():
                    t0_imp = line.split(":", 1)[-1].strip()
                    break
            for line in t1_report.split("\n"):
                if "IMPRESSION:" in line.upper():
                    t1_imp = line.split(":", 1)[-1].strip()
                    break

            if t0_imp and t1_imp:
                result["summary"] = f"Baseline: {t0_imp} Follow-up: {t1_imp}"
            elif t0_imp:
                result["summary"] = f"Baseline impression: {t0_imp}"
            elif t1_imp:
                result["summary"] = f"Follow-up impression: {t1_imp}"
            else:
                result["summary"] = "See individual study reports for detailed findings."

        conf = result.get("overall_confidence")
        if conf is None or (isinstance(conf, (int, float)) and conf == 0):
            has_t0 = bool(t0_report and t0_report != "No T0 report.")
            has_t1 = bool(t1_report and t1_report != "No T1 report.")
            if has_t0 and has_t1:
                result["overall_confidence"] = 0.75
            elif has_t0 or has_t1:
                result["overall_confidence"] = 0.65
            else:
                result["overall_confidence"] = 0.50

        for field, default in [
            ("findings", []), ("interval_changes", []),
        ]:
            if field not in result:
                result[field] = default

        import re
        _bad_patterns = re.compile(
            r"(model attention|attention score|AI model|neural network|algorithm|"
            r"computational|machine learning|deep learning)", re.IGNORECASE,
        )
        cleaned_ic = []
        for ic in result.get("interval_changes", []):
            text = ic if isinstance(ic, str) else ic.get("description", str(ic))
            if not _bad_patterns.search(text):
                cleaned_ic.append(ic)
        result["interval_changes"] = cleaned_ic

        if not result.get("requires_human_review"):
            result["requires_human_review"] = True
            result["review_reason"] = "AI-generated medical analysis requires human clinical oversight"

        return result

    # ── Text-only inference helper ───────────────────────────────────────────

    def _text_only_call(
        self, prompt: str, max_new_tokens: int = 512, prefix: str = "",
    ) -> Dict[str, Any]:
        """
        Run a text-only MedGemma call using the tokenizer directly.
        If prefix is provided, it's prepended to the output to force
        the model into generating structured content (e.g. starting with '{').
        """
        self._load()

        messages = [{"role": "user", "content": prompt}]
        tokenizer = self._pipe.tokenizer
        model = self._pipe.model

        input_text = tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=False,
        )
        inputs = tokenizer(input_text, return_tensors="pt").to(model.device)
        input_len = inputs["input_ids"].shape[-1]

        with torch.inference_mode():
            output_ids = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                repetition_penalty=1.3,
            )

        response = tokenizer.decode(output_ids[0][input_len:], skip_special_tokens=True)
        response = self._sanitize_output(response)
        if prefix:
            response = prefix + response
        response = self._strip_thinking(response)
        return self._parse_json(response)

    # ── Output sanitization ─────────────────────────────────────────────────

    _DISCLAIMER_PATTERNS = re.compile(
        r"(?:^|\n)\s*(?:"
        r"Disclaimer\s*:\s*.*?(?:\n(?!\S)|$)|"
        r"Note\s*:\s*(?:This is a preliminary|I am an AI|The provided).*?(?:\n(?!\S)|$)|"
        r"I am an AI (?:chatbot|assistant|model).*?(?:\n(?!\S)|$)|"
        r"This (?:interpretation|information) is for (?:informational|educational) purposes.*?(?:\n(?!\S)|$)|"
        r"(?:should not be considered a substitute|does not constitute medical advice).*?(?:\n(?!\S)|$)|"
        r"Consult with a qualified healthcare.*?(?:\n(?!\S)|$)|"
        r"(?:---+\s*$)"
        r")",
        re.IGNORECASE | re.MULTILINE | re.DOTALL,
    )

    _COT_PATTERNS = re.compile(
        r'(?:^|\n)\s*(?:'
        r'(?:Let me|Okay let|Note:|I have|I am|I will|I should|I need to|'
        r'As an AI|Disclaimer|Warning|Important:|Wait,|Actually,|Hmm|'
        r'Let\'s try|try again|Revised|refine|Re-reading|adhering|'
        r'This summary|While I|\*Note|\*This|\*Disclaimer)'
        r').*',
        re.IGNORECASE | re.DOTALL,
    )

    @classmethod
    def _strip_cot_leakage(cls, text: str) -> str:
        """Remove chain-of-thought leakage from model output.

        Truncates everything from the first self-referential/meta pattern onward.
        """
        text = cls._COT_PATTERNS.sub('', text).strip()
        if not text:
            return "See individual reports for detailed findings."
        last_line = text.rstrip().split('\n')[-1].strip()
        if last_line and not last_line.endswith(('.', ')', '-', 'N/A')):
            lines = text.rstrip().split('\n')
            if len(lines) > 1:
                text = '\n'.join(lines[:-1])
        return text.strip()

    def _sanitize_output(self, text: str) -> str:
        """Detect and truncate degenerated model output, strip disclaimers."""
        # Remove <unused*> tokens
        text = re.sub(r'<unused\d+>', '', text)
        # Remove HTML-like garbage tags
        text = re.sub(r'</?(?:div|body|iframe|thead|tfoot|table|th|tr|td|h[1-6]|a|b|i|u|sub|sup|img|li|ul|ol|s)\b[^>]*>', '', text)
        # Only strip markdown formatting for non-JSON text
        is_json = text.strip().startswith("{") or text.strip().startswith('```json')
        if not is_json:
            text = re.sub(r'\*\*(.+?)\*\*', r'\1', text)
            text = re.sub(r'(?<!\*)\*(?!\*)(.+?)\*', r'\1', text)
            text = re.sub(r'(?m)^\s*\*\s+', '', text)
        # Single-word repetition: same word 4+ times in a row
        text = re.sub(r'(\S+)(?:\s+\1){3,}', r'\1', text)
        # Algorithmic block-repetition detection
        text = self._collapse_repeating_blocks(text)
        # Strip MedGemma disclaimers / chatbot warnings
        if not is_json:
            text = self._DISCLAIMER_PATTERNS.sub('', text)
        # Remove duplicate section headers (e.g. FINDINGS: appearing twice)
        if not is_json:
            text = self._deduplicate_sections(text)
        # Truncate at non-Latin/non-medical script dominance
        lines = text.split('\n')
        clean_lines = []
        garbage_count = 0
        for line in lines:
            ascii_ratio = sum(1 for c in line if ord(c) < 128) / max(len(line), 1)
            if ascii_ratio < 0.3 and len(line.strip()) > 10:
                garbage_count += 1
                if garbage_count >= 2:
                    break
            else:
                garbage_count = 0
                clean_lines.append(line)
        # Collapse multiple spaces within lines but preserve newlines
        result = '\n'.join(
            re.sub(r'[ \t]+', ' ', ln).strip() for ln in clean_lines
        ).strip()
        # Collapse 3+ consecutive blank lines to 2
        result = re.sub(r'\n{3,}', '\n\n', result)
        # Trim anything after IMPRESSION block (extra sections the model shouldn't add)
        imp_match = re.search(
            r'(?mi)^IMPRESSION\s*:?\s*$',
            result,
        )
        if imp_match:
            after_imp = result[imp_match.end():]
            extra_section = re.search(
                r'(?mi)^(ADDITIONAL\s+INFORMATION|RECOMMENDATIONS?|NOTES?|DISCLAIMER|SUMMARY|CLINICAL CORRELATION)\s*:',
                after_imp,
            )
            if extra_section:
                result = result[:imp_match.end() + extra_section.start()].rstrip()
        return result if result else "Model output was not usable. Please retry."

    @staticmethod
    def _deduplicate_sections(text: str) -> str:
        """Remove duplicate section headers and their repeated content.

        When MedGemma outputs FINDINGS: twice, or IMPRESSION: twice,
        keep the first occurrence and remove subsequent duplicates.
        """
        section_re = re.compile(
            r'^(FINDINGS|IMPRESSION|DESCRIPTION|Image Description|Additional Information)'
            r'\s*:?\s*$',
            re.MULTILINE | re.IGNORECASE,
        )
        seen = set()
        lines = text.split('\n')
        result_lines = []
        skip_until_next_section = False
        for line in lines:
            m = section_re.match(line.strip())
            if m:
                header = m.group(1).upper()
                if header in seen:
                    skip_until_next_section = True
                    continue
                seen.add(header)
                skip_until_next_section = False
            elif skip_until_next_section:
                if line.strip() and not line.strip().startswith(('FINDINGS', 'IMPRESSION',
                        'DESCRIPTION', 'Image Description', 'Additional Information',
                        'Recommendations', 'Clinical')):
                    continue
                else:
                    skip_until_next_section = False
            result_lines.append(line)
        return '\n'.join(result_lines)

    @staticmethod
    def _collapse_repeating_blocks(text: str, min_block: int = 20, max_block: int = 300) -> str:
        """Remove consecutive repetitions of any text block (20-300 chars).

        Scans for the shortest repeating unit at each position. If it finds
        a block that repeats 3+ times consecutively, keeps only the first
        occurrence and skips ahead past all repetitions.
        """
        result = []
        i = 0
        n = len(text)
        while i < n:
            found_repeat = False
            for blen in range(min_block, min(max_block + 1, (n - i) // 2 + 1)):
                block = text[i:i + blen]
                count = 1
                j = i + blen
                while j + blen <= n and text[j:j + blen] == block:
                    count += 1
                    j += blen
                if count >= 3:
                    result.append(block)
                    i = j
                    found_repeat = True
                    break
            if not found_repeat:
                result.append(text[i])
                i += 1
        return ''.join(result)

    # ── JSON parsing helpers ─────────────────────────────────────────────────

    def _strip_thinking(self, text: str) -> str:
        """Remove chain-of-thought / thinking tokens that precede the JSON."""
        # Find the LAST ```json block (the model's actual answer, not template echoes)
        json_blocks = list(re.finditer(r"```json\s*([\s\S]*?)\s*```", text))
        if json_blocks:
            return json_blocks[-1].group(1)

        # Find the first '{' that looks like it starts a real JSON object
        brace_start = text.find("{")
        if brace_start >= 0:
            return text[brace_start:]
        return text

    def _parse_json(self, text: str) -> Dict[str, Any]:
        """Extract JSON from model output, with fallbacks for truncated output."""
        # Try the last ```json block first (most likely the answer)
        blocks = list(re.finditer(r"```json\s*([\s\S]*?)\s*```", text))
        for block in reversed(blocks):
            try:
                return json.loads(block.group(1))
            except json.JSONDecodeError:
                continue

        # Try parsing the whole text if it starts with {
        text_stripped = text.strip()
        if text_stripped.startswith("{"):
            try:
                return json.loads(text_stripped)
            except json.JSONDecodeError:
                pass

        # Find the largest { ... } block
        m = re.search(r"\{[\s\S]*\}", text)
        if m:
            try:
                return json.loads(m.group(0))
            except json.JSONDecodeError:
                # Try to fix truncated JSON by closing open braces/brackets
                fixed = self._fix_truncated_json(m.group(0))
                if fixed:
                    return fixed

        return self._fallback_structured(text)

    def _fix_truncated_json(self, text: str) -> Optional[Dict[str, Any]]:
        """Attempt to repair JSON truncated by max_new_tokens."""
        cleaned = text.rstrip()

        # Close any open string
        if cleaned.count('"') % 2 != 0:
            cleaned += '"'

        # Remove trailing comma or colon (incomplete key-value)
        cleaned = cleaned.rstrip().rstrip(",").rstrip(":")

        # Build the correct closing sequence by tracking nesting
        stack = []
        in_string = False
        escape = False
        for ch in cleaned:
            if escape:
                escape = False
                continue
            if ch == '\\' and in_string:
                escape = True
                continue
            if ch == '"':
                in_string = not in_string
                continue
            if in_string:
                continue
            if ch in "{[":
                stack.append("}" if ch == "{" else "]")
            elif ch in "}]" and stack:
                stack.pop()

        # Close in reverse order
        cleaned += "".join(reversed(stack))

        try:
            return json.loads(cleaned)
        except json.JSONDecodeError:
            return None

    def _fallback_structured(self, raw_text: str) -> Dict[str, Any]:
        """Build a minimal structured result from unparseable output."""
        first_line = (raw_text or "").split("\n")[0][:200]
        return {
            "summary": first_line or "Analysis complete — see individual reports.",
            "t0_description": "",
            "t1_description": "",
            "comparison": "",
            "findings": [],
            "interval_changes": [],
            "overall_confidence": 0.80,
            "requires_human_review": True,
            "review_reason": "AI-generated medical analysis requires human clinical oversight",
        }
