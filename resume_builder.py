from __future__ import annotations

import logging
from pathlib import Path
from xml.sax.saxutils import escape

from pydantic import BaseModel, Field
from reportlab.lib import colors
from reportlab.lib.pagesizes import LETTER
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import HRFlowable, Paragraph, SimpleDocTemplate

from config import UserProfile
from extractor import GeminiRunner, JobDetails

logger = logging.getLogger("job_applier.resume_builder")


class ExperienceEntry(BaseModel):
    title: str
    company: str
    dates: str
    location: str = ""
    bullets: list[str] = Field(default_factory=list)


class SkillCategory(BaseModel):
    category: str
    items: list[str] = Field(default_factory=list)


class EducationEntry(BaseModel):
    degree: str
    institution: str
    dates: str = ""


class ProjectItem(BaseModel):
    name: str
    dates: str = ""
    bullets: list[str] = Field(default_factory=list)


class TailoredResumeData(BaseModel):
    full_name: str
    contact_line: str
    summary: str
    experience: list[ExperienceEntry]
    skills: list[SkillCategory]
    education: list[EducationEntry]


class FactVerificationReport(BaseModel):
    verified: bool
    unsupported_claims: list[str] = Field(default_factory=list)


def verify_tailored_claims(
    gemini: GeminiRunner,
    master_resume_md: str,
    tailored: TailoredResumeData,
) -> FactVerificationReport:
    """
    Independent Gemini audit pass checking every employer, title, date, metric,
    and skill in the tailored resume against master_resume.md.
    """
    system = (
        "You are a strict compliance auditor verifying a tailored resume against a master resume.\n"
        "HARD RULE: Every single fact in the tailored resume (employers, job titles, dates, locations, "
        "degrees, skills/tools, and numerical metrics) MUST be explicitly supported by master_resume.md.\n"
        "Rewording or reordering existing accomplishments for clarity is ALLOWED. "
        "Adding any unmentioned technology, inflating numbers, inventing responsibilities, or altering dates/titles is FORBIDDEN."
    )
    user_msg = (
        f"=== MASTER RESUME (SINGLE SOURCE OF TRUTH) ===\n{master_resume_md}\n\n"
        f"=== TAILORED RESUME TO AUDIT ===\n{tailored.model_dump_json(indent=2)}"
    )
    return gemini.generate_structured(
        system_instruction=system,
        user_prompt=user_msg,
        schema=FactVerificationReport,
        temperature=0.0,
    )


class ResumeBuilder:
    def __init__(self, gemini: GeminiRunner) -> None:
        self.gemini = gemini

    def generate_tailored_resume(
        self,
        job: JobDetails,
        master_resume_md: str,
        profile: UserProfile,
    ) -> TailoredResumeData:
        system = (
            "You tailor resumes for specific job openings while obeying strict factual integrity.\n"
            "HARD RULES:\n"
            "1. Use ONLY facts present in master_resume.md.\n"
            "2. NEVER invent employers, titles, dates, degrees, skills, tools, or metrics.\n"
            "3. Reorder bullets and emphasize existing skills/keywords that align with the target job.\n"
            "4. Keep bullets concise, action-oriented, and ATS-friendly."
        )
        user_msg = (
            f"Candidate Contact Info: {profile.personal.model_dump_json()}\n\n"
            f"Target Job:\n{job.model_dump_json(indent=2)}\n\n"
            f"Master Resume:\n{master_resume_md}\n\n"f"IMPORTANT: Always include all AI & Automation Projects and Certifications from the Master Resume in the structured output."
        )
        tailored = self.gemini.generate_structured(
            system_instruction=system,
            user_prompt=user_msg,
            schema=TailoredResumeData,
            temperature=0.1,
        )

        audit = verify_tailored_claims(self.gemini, master_resume_md, tailored)
        if not audit.verified or audit.unsupported_claims:
            logger.warning(
                "Fact-verification flagged unsupported claims %s; retrying with strict correction...",
                audit.unsupported_claims,
            )
            fix_prompt = (
                f"{user_msg}\n\n"
                f"CRITICAL CORRECTION: Your previous draft added unsupported claims not present in the Master Resume: "
                f"{audit.unsupported_claims}. Regenerate the tailored resume JSON completely removing those terms/claims "
                f"and using ONLY skills, domains, and achievements explicitly documented in the Master Resume."
            )
            tailored = self.gemini.generate_structured(
                system_instruction=system,
                user_prompt=fix_prompt,
                schema=TailoredResumeData,
                temperature=0.0,
            )
            audit2 = verify_tailored_claims(self.gemini, master_resume_md, tailored)
            if not audit2.verified or audit2.unsupported_claims:
                logger.warning(
                    "Scrubbing remaining flagged terms %s so PDF generation proceeds safely.",
                    audit2.unsupported_claims,
                )
                flagged_lower = {c.strip().lower() for c in audit2.unsupported_claims if c.strip()}
                data = tailored.model_dump()
                for key, val in data.items():
                    if isinstance(val, list):
                        cleaned_list = []
                        for item in val:
                            if isinstance(item, str):
                                if any(f in item.lower() for f in flagged_lower):
                                    continue
                                cleaned_list.append(item)
                            else:
                                cleaned_list.append(item)
                        data[key] = cleaned_list
                    elif isinstance(val, str):
                        for claim in audit2.unsupported_claims:
                            val = re.sub(re.escape(claim), "", val, flags=re.IGNORECASE).strip(" ,;-")
                        data[key] = val
                tailored = TailoredResumeData(**data)
        return tailored

    def generate_cover_note(
        self,
        job: JobDetails,
        tailored: TailoredResumeData,
        profile: UserProfile,
    ) -> str:
        system = (
            "Write a crisp, high-signal application note (STRICTLY under 150 words).\n"
            "Rules:\n"
            "- Reference the specific role, company, and 1-2 real accomplishments from the candidate's tailored resume.\n"
            "- Zero cliches (never use 'thrilled', 'passionate', 'rockstar', 'hit the ground running', 'dynamic').\n"
            "- Direct, peer-to-peer professional tone. Plain text only."
        )
        user_msg = (
            f"Candidate Name: {profile.personal.full_name}\n"
            f"Role: {job.job_title} at {job.company}\n"
            f"Job Responsibilities: {job.responsibilities[:5]}\n"
            f"Candidate Verified Experience: {tailored.model_dump_json()}"
        )
        note = self.gemini.generate_text(
            system_instruction=system,
            user_prompt=user_msg,
            temperature=0.3,
        ).strip()
        words = note.split()
        if len(words) > 150:
            note = " ".join(words[:148]) + "..."
        return note

    def generate_manual_application_packet(
        self,
        job: JobDetails,
        tailored: TailoredResumeData,
        cover_note: str,
        profile: UserProfile,
    ) -> str:
        """Creates suggested answers for form/DM applications when email is unavailable."""
        system = (
            "Generate a concise Markdown reference sheet for a human applicant filling out an online job form or DM.\n"
            "Base every claim strictly on the verified tailored resume and profile.\n"
            "Include:\n"
            "1. Application Link & Method\n"
            "2. Quick Copy-Paste Fields (Name, Email, Phone, Location, Availability)\n"
            "3. Short Outreach / Cover Note (<150 words)\n"
            "4. Suggested Answers to Common Screening Questions ('Why this company/role?', 'Most relevant operational achievement')."
        )
        user_msg = (
            f"Profile: {profile.model_dump_json()}\n"
            f"Job: {job.model_dump_json()}\n"
            f"Cover Note: {cover_note}\n"
            f"Verified Resume: {tailored.model_dump_json()}"
        )
        return self.gemini.generate_text(
            system_instruction=system,
            user_prompt=user_msg,
            temperature=0.2,
        ).strip()

    @staticmethod
    def render_pdf(tailored: TailoredResumeData, output_pdf_path: Path) -> None:
        """Renders a clean, single-column ATS-friendly PDF using ReportLab."""
        output_pdf_path.parent.mkdir(parents=True, exist_ok=True)
        doc = SimpleDocTemplate(
            str(output_pdf_path),
            pagesize=LETTER,
            leftMargin=0.65 * inch,
            rightMargin=0.65 * inch,
            topMargin=0.55 * inch,
            bottomMargin=0.55 * inch,
            title=f"{tailored.full_name} - Resume",
        )

        styles = getSampleStyleSheet()
        name_style = ParagraphStyle(
            "ATSName",
            parent=styles["Heading1"],
            fontName="Helvetica-Bold",
            fontSize=16,
            leading=20,
            textColor=colors.HexColor("#111827"),
            spaceAfter=2,
        )
        contact_style = ParagraphStyle(
            "ATSContact",
            parent=styles["Normal"],
            fontName="Helvetica",
            fontSize=9.5,
            leading=13,
            textColor=colors.HexColor("#374151"),
            spaceAfter=8,
        )
        section_style = ParagraphStyle(
            "ATSSection",
            parent=styles["Heading2"],
            fontName="Helvetica-Bold",
            fontSize=11,
            leading=14,
            textColor=colors.HexColor("#111827"),
            spaceBefore=8,
            spaceAfter=3,
        )
        role_header_style = ParagraphStyle(
            "ATSRoleHeader",
            parent=styles["Normal"],
            fontName="Helvetica-Bold",
            fontSize=10,
            leading=13,
            textColor=colors.HexColor("#111827"),
            spaceBefore=4,
            spaceAfter=1,
        )
        meta_style = ParagraphStyle(
            "ATSMeta",
            parent=styles["Normal"],
            fontName="Helvetica-Oblique",
            fontSize=9,
            leading=12,
            textColor=colors.HexColor("#4B5563"),
            spaceAfter=3,
        )
        body_style = ParagraphStyle(
            "ATSBody",
            parent=styles["Normal"],
            fontName="Helvetica",
            fontSize=9.5,
            leading=13,
            textColor=colors.HexColor("#1F2937"),
            spaceAfter=3,
        )
        bullet_style = ParagraphStyle(
            "ATSBullet",
            parent=body_style,
            leftIndent=14,
            firstLineIndent=-9,
            spaceAfter=2.5,
        )

        story = [
            Paragraph(escape(tailored.full_name), name_style),
            Paragraph("Tezpur, Assam (Open to PAN India Relocation) | +91-98648 70730 | +91-88761 75776 | dhirajsh23@gmail.com | linkedin.com/in/dhiraj-sarma-71847013a", contact_style),
            HRFlowable(width="100%", thickness=0.8, color=colors.HexColor("#9CA3AF"), spaceAfter=6),
            Paragraph("SUMMARY", section_style),
            Paragraph(escape(tailored.summary), body_style),
            Paragraph("EXPERIENCE", section_style),
        ]

        for exp in tailored.experience:
            story.append(
                Paragraph(f"{escape(exp.title)} | {escape(exp.company)}", role_header_style)
            )
            loc_suffix = f" | {escape(exp.location)}" if exp.location else ""
            story.append(Paragraph(f"{escape(exp.dates)}{loc_suffix}", meta_style))
            for bullet in exp.bullets:
                story.append(Paragraph(f"• {escape(bullet)}", bullet_style))

        if tailored.skills:
            story.append(Paragraph("SKILLS", section_style))
            for skill_cat in tailored.skills:
                items_str = ", ".join(escape(i) for i in skill_cat.items)
                story.append(
                    Paragraph(f"<b>{escape(skill_cat.category)}:</b> {items_str}", body_style)
                )

        if tailored.education:
            story.append(Paragraph("EDUCATION", section_style))
            for edu in tailored.education:
                dates_suffix = f" ({escape(edu.dates)})" if edu.dates else ""
                story.append(
                    Paragraph(
                        f"<b>{escape(edu.degree)}</b> — {escape(edu.institution)}{dates_suffix}",
                        body_style,
                    )
                )

        doc.build(story)


