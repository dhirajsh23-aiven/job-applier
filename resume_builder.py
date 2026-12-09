from __future__ import annotations

import logging
import re
from pathlib import Path
from xml.sax.saxutils import escape

from typing import Literal

from pydantic import BaseModel, Field
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4, LETTER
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


class CertificationEntry(BaseModel):
    name: str
    issuer: str = ""
    date: str = ""
    details: str = ""


class TailoredResumeData(BaseModel):
    full_name: str
    contact_line: str
    summary: str
    experience: list[ExperienceEntry]
    skills: list[SkillCategory]
    projects: list[ProjectItem] = Field(default_factory=list)
    certifications: list[CertificationEntry] = Field(default_factory=list)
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


def _format_contact_line(profile: UserProfile) -> str:
    p = profile.personal
    parts = [p.location, p.phone, p.email]
    if p.linkedin:
        parts.append(re.sub(r"^https?://(www\.)?", "", p.linkedin.strip()).rstrip("/"))
    if p.portfolio:
        parts.append(re.sub(r"^https?://(www\.)?", "", p.portfolio.strip()).rstrip("/"))
    return " | ".join(part.strip() for part in parts if part and part.strip())


def _scrub_text_claims(text: str, claims: list[str]) -> str:
    cleaned = text
    for claim in claims:
        token = claim.strip()
        if token:
            cleaned = re.sub(re.escape(token), "", cleaned, flags=re.IGNORECASE)
    return re.sub(r"\s{2,}", " ", cleaned).strip(" ,;-")


def _scrub_unsupported_claims(
    tailored: TailoredResumeData,
    unsupported_claims: list[str],
) -> TailoredResumeData:
    """Recursively remove flagged unsupported claims from nested resume sections."""
    claims = [c.strip() for c in unsupported_claims if c.strip()]
    if not claims:
        return tailored
    flagged_lower = [c.lower() for c in claims]

    def _contains_flagged(text: str) -> bool:
        lower = text.lower()
        return any(flag in lower for flag in flagged_lower)

    cleaned_exp = [
        exp.model_copy(
            update={"bullets": [b for b in exp.bullets if not _contains_flagged(b)]}
        )
        for exp in tailored.experience
    ]
    cleaned_skills = []
    for cat in tailored.skills:
        items = [item for item in cat.items if not _contains_flagged(item)]
        if items:
            cleaned_skills.append(cat.model_copy(update={"items": items}))

    cleaned_projects = [
        proj.model_copy(
            update={"bullets": [b for b in proj.bullets if not _contains_flagged(b)]}
        )
        for proj in tailored.projects
        if not _contains_flagged(proj.name)
    ]
    cleaned_certs = [
        cert
        for cert in tailored.certifications
        if not _contains_flagged(f"{cert.name} {cert.issuer} {cert.details}")
    ]
    cleaned_edu = [
        edu
        for edu in tailored.education
        if not _contains_flagged(f"{edu.degree} {edu.institution}")
    ]

    return tailored.model_copy(
        update={
            "summary": _scrub_text_claims(tailored.summary, claims),
            "experience": cleaned_exp,
            "skills": cleaned_skills,
            "projects": cleaned_projects,
            "certifications": cleaned_certs,
            "education": cleaned_edu,
        }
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
            f"Master Resume:\n{master_resume_md}\n\n"
            "IMPORTANT: Always populate the structured `projects` and `certifications` lists using all "
            "AI & Automation Projects and Certifications from the Master Resume."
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
                tailored = _scrub_unsupported_claims(tailored, audit2.unsupported_claims)

        return tailored.model_copy(
            update={
                "full_name": profile.personal.full_name,
                "contact_line": _format_contact_line(profile),
            }
        )

    def generate_cover_note(
        self,
        job: JobDetails,
        tailored: TailoredResumeData,
        profile: UserProfile,
    ) -> str:
        clarity_rule = (
            "- The job post omitted its exact department (role_clarity='ambiguous'). "
            "Do NOT invent or assume an unstated department name; express interest in the advertised position "
            "while highlighting your relevant industry and after-sales/operations leadership experience.\n"
            if job.role_clarity == "ambiguous"
            else ""
        )
        system = (
            "Write a crisp, high-signal application note (STRICTLY under 150 words).\n"
            "Rules:\n"
            "- Reference the specific role, company, and 1-2 real accomplishments from the candidate's tailored resume.\n"
            f"{clarity_rule}"
            "- Zero cliches (never use 'thrilled', 'passionate', 'rockstar', 'hit the ground running', 'dynamic').\n"
            "- Direct, peer-to-peer professional tone. Plain text only.\n"
            "- Do NOT include any closing sign-off, signature, name, phone number, email, or LinkedIn URL at the end (the email signature is appended automatically)."
        )
        user_msg = (
            f"Candidate Name: {profile.personal.full_name}\n"
            f"Role: {job.job_title} at {job.company} (Role clarity: {job.role_clarity})\n"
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
    def _build_pdf_document(
        tailored: TailoredResumeData,
        output_pdf_path: Path,
        page_size: Literal["A4", "LETTER"],
        compact: bool,
    ) -> int:
        pagesize = A4 if page_size.upper() == "A4" else LETTER
        margin_x = (0.55 if compact else 0.65) * inch
        margin_y = (0.45 if compact else 0.55) * inch
        doc = SimpleDocTemplate(
            str(output_pdf_path),
            pagesize=pagesize,
            leftMargin=margin_x,
            rightMargin=margin_x,
            topMargin=margin_y,
            bottomMargin=margin_y,
            title=f"{tailored.full_name} - Resume",
        )

        styles = getSampleStyleSheet()
        body_size = 9.0 if compact else 9.5
        body_leading = 11.5 if compact else 13.0
        name_style = ParagraphStyle(
            "ATSName",
            parent=styles["Heading1"],
            fontName="Helvetica-Bold",
            fontSize=15 if compact else 16,
            leading=18 if compact else 20,
            textColor=colors.HexColor("#111827"),
            spaceAfter=2,
        )
        contact_style = ParagraphStyle(
            "ATSContact",
            parent=styles["Normal"],
            fontName="Helvetica",
            fontSize=9.0 if compact else 9.5,
            leading=12 if compact else 13,
            textColor=colors.HexColor("#374151"),
            spaceAfter=5 if compact else 8,
        )
        section_style = ParagraphStyle(
            "ATSSection",
            parent=styles["Heading2"],
            fontName="Helvetica-Bold",
            fontSize=10.5 if compact else 11,
            leading=13 if compact else 14,
            textColor=colors.HexColor("#111827"),
            spaceBefore=5 if compact else 8,
            spaceAfter=2 if compact else 3,
        )
        role_header_style = ParagraphStyle(
            "ATSRoleHeader",
            parent=styles["Normal"],
            fontName="Helvetica-Bold",
            fontSize=9.5 if compact else 10,
            leading=12 if compact else 13,
            textColor=colors.HexColor("#111827"),
            spaceBefore=2.5 if compact else 4,
            spaceAfter=1,
        )
        meta_style = ParagraphStyle(
            "ATSMeta",
            parent=styles["Normal"],
            fontName="Helvetica-Oblique",
            fontSize=8.5 if compact else 9,
            leading=11 if compact else 12,
            textColor=colors.HexColor("#4B5563"),
            spaceAfter=2 if compact else 3,
        )
        body_style = ParagraphStyle(
            "ATSBody",
            parent=styles["Normal"],
            fontName="Helvetica",
            fontSize=body_size,
            leading=body_leading,
            textColor=colors.HexColor("#1F2937"),
            spaceAfter=2 if compact else 3,
        )
        bullet_style = ParagraphStyle(
            "ATSBullet",
            parent=body_style,
            leftIndent=14,
            firstLineIndent=-9,
            spaceAfter=1.5 if compact else 2.5,
        )

        story = [
            Paragraph(escape(tailored.full_name), name_style),
            Paragraph(escape(tailored.contact_line), contact_style),
            HRFlowable(width="100%", thickness=0.8, color=colors.HexColor("#9CA3AF"), spaceAfter=4 if compact else 6),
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

        if tailored.projects:
            story.append(Paragraph("PROJECTS", section_style))
            for proj in tailored.projects:
                dates_suffix = f" ({escape(proj.dates)})" if proj.dates else ""
                story.append(Paragraph(f"{escape(proj.name)}{dates_suffix}", role_header_style))
                for bullet in proj.bullets:
                    story.append(Paragraph(f"• {escape(bullet)}", bullet_style))

        if tailored.certifications:
            story.append(Paragraph("CERTIFICATIONS", section_style))
            for cert in tailored.certifications:
                issuer_part = f" | {escape(cert.issuer)}" if cert.issuer else ""
                date_part = f" ({escape(cert.date)})" if cert.date else ""
                story.append(
                    Paragraph(f"<b>{escape(cert.name)}</b>{issuer_part}{date_part}", body_style)
                )
                if cert.details:
                    story.append(Paragraph(f"• {escape(cert.details)}", bullet_style))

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
        return doc.page

    @staticmethod
    def render_pdf(
        tailored: TailoredResumeData,
        output_pdf_path: Path,
        page_size: Literal["A4", "LETTER"] = "A4",
        max_pages: int = 2,
    ) -> int:
        """Renders a clean, single-column ATS-friendly PDF using ReportLab, compacting if > max_pages."""
        output_pdf_path.parent.mkdir(parents=True, exist_ok=True)
        pages = ResumeBuilder._build_pdf_document(tailored, output_pdf_path, page_size, compact=False)
        if pages > max_pages:
            logger.info("PDF spanned %d pages; re-rendering with compact layout to target <= %d pages.", pages, max_pages)
            pages = ResumeBuilder._build_pdf_document(tailored, output_pdf_path, page_size, compact=True)
        return pages


