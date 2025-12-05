"""
Resume Builder & Chat Coach — Streamlit (single file)

How to deploy on Streamlit Cloud:
1) Create a new app and point it to this file as `streamlit_app.py`.
2) In the same repo, add a `requirements.txt` with at least:
   streamlit
   openai>=1.3.0
   google-generativeai>=0.8.0
   markdown
3) In Streamlit Cloud, set Secrets:
   - OPENAI_API_KEY: your OpenAI key (if using OpenAI)
   - GOOGLE_API_KEY: your Google Generative AI key (if using Gemini)

Local run:
   pip install -r requirements.txt
   streamlit run streamlit_app.py
"""

import os
import json
from textwrap import dedent
from io import BytesIO
import base64

import streamlit as st

# Optional dependency for HTML export
try:
    import markdown as md_lib
except Exception:
    md_lib = None

# Optional dependency for PDF export
pdf_available = False
pdf_error = None
pdf_method = None  # 'weasyprint' or 'xhtml2pdf'

# Try WeasyPrint first (better quality, but needs system libs)
try:
    from weasyprint import HTML, CSS
    # Test if weasyprint actually works (not just imported)
    try:
        test_html = HTML(string="<html><body>test</body></html>")
        pdf_available = True
        pdf_method = 'weasyprint'
    except Exception as e:
        pdf_available = False
        pdf_error = str(e)
except Exception as e:
    pdf_available = False
    pdf_error = "WeasyPrint not installed or system dependencies missing"

# Fallback to reportlab (pure Python, no system dependencies)
if not pdf_available:
    try:
        from reportlab.lib.pagesizes import letter
        from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
        from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
        from reportlab.lib.units import inch
        pdf_available = True
        pdf_method = 'reportlab'
        pdf_error = None
    except Exception:
        pass

# Optional dependency for image generation
try:
    from PIL import Image, ImageDraw, ImageFont
    from io import BytesIO as PILBytesIO
    pil_available = True
except Exception:
    pil_available = False

# ---------- App Config ----------
st.set_page_config(
    page_title="Resume Builder & Chat Coach",
    page_icon="📄",
    layout="wide",
)

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []  # list of {role, content}
if "profile" not in st.session_state:
    st.session_state.profile = {
        "name": "",
        "email": "",
        "phone": "",
        "location": "",
        "links": [],  # list of strings
        "summary": "",
        "education": [],  # list of {school, degree, start, end, details}
        "skills": [],     # list of strings
        "experiences": [],  # list of {title, org, start, end, bullets}
        "projects": [],   # list of {name, url, start, end, bullets}
        "certs": []       # list of strings
    }
if "generated_md" not in st.session_state:
    st.session_state.generated_md = ""
if "generated_html" not in st.session_state:
    st.session_state.generated_html = ""
if "generated_pdf" not in st.session_state:
    st.session_state.generated_pdf = None
if "selected_template" not in st.session_state:
    st.session_state.selected_template = "modern"

if "job_description" not in st.session_state:
    st.session_state.job_description = ""

# ---------- Helper: Safe Secrets Access ----------


def get_secret(key, default=""):
    """Safely get a secret from Streamlit secrets or return default."""
    try:
        return st.secrets.get(key, default)
    except Exception:
        # Secrets file doesn't exist or key not found
        return default


# ---------- Providers ----------
PROVIDER_OPENAI = "OpenAI"
PROVIDER_GEMINI = "Gemini"


@st.cache_resource(show_spinner=False)
def get_openai_client():
    try:
        from openai import OpenAI
        api_key = os.getenv("OPENAI_API_KEY") or get_secret(
            "OPENAI_API_KEY", "")
        if not api_key:
            return None
        return OpenAI(api_key=api_key)
    except Exception:
        return None


@st.cache_resource(show_spinner=False)
def get_gemini_client():
    try:
        import google.generativeai as genai
        api_key = os.getenv("GOOGLE_API_KEY") or get_secret(
            "GOOGLE_API_KEY", "")
        if not api_key:
            return None
        genai.configure(api_key=api_key)
        return genai
    except Exception:
        return None

# Simple wrapper to call chosen model


def call_llm(provider, model, system_prompt, user_prompt, history=None):
    """Call LLM and return response string, or None if error occurs."""
    history = history or []
    try:
        if provider == PROVIDER_OPENAI:
            client = get_openai_client()
            if client is None:
                return None  # Error will be handled by caller
            # Convert to Chat Completions
            messages = []
            if system_prompt:
                messages.append({"role": "system", "content": system_prompt})
            for m in history:
                if m["role"] in ("user", "assistant"):
                    messages.append(
                        {"role": m["role"], "content": m["content"]})
            messages.append({"role": "user", "content": user_prompt})
            resp = client.chat.completions.create(
                model=model, messages=messages, temperature=0.7)
            return resp.choices[0].message.content

        elif provider == PROVIDER_GEMINI:
            genai = get_gemini_client()
            if genai is None:
                return None  # Error will be handled by caller
            # Build a single prompt (Gemini can accept system in content)
            model_obj = genai.GenerativeModel(model)
            # Convert history into parts
            conv = []
            if system_prompt:
                conv.append({"role": "user", "parts": [
                            f"SYSTEM:\n{system_prompt}"]})
            for m in history:
                role = "user" if m["role"] == "user" else "model"
                conv.append({"role": role, "parts": [m["content"]]})
            conv.append({"role": "user", "parts": [user_prompt]})
            chat = model_obj.start_chat(history=conv)
            resp = chat.send_message(
                "Please respond to the last user message only.")
            return resp.text

        else:
            return None  # Unknown provider
    except Exception as e:
        # Return None on any error - caller will handle it
        return None

# ---------- Prompts ----------


def build_system_prompt():
    return dedent(
        f"""
        You are a concise, ATS-savvy resume writer and coach. Optimize bullet points using strong, specific verbs,
        quantify impact where possible, and follow modern ATS conventions (no tables, no images). Prefer the STAR
        pattern for achievements. Keep content truthful: only rewrite using facts provided by the user profile and chat.
        Keep sentences concise. Output plain Markdown unless specifically asked for HTML.
        """
    ).strip()


def build_resume_instruction(profile_json, style, sections, job_description=""):
    jd_context = ""
    if job_description.strip():
        jd_context = f"""
        \nIMPORTANT: TAILOR THE RESUME FOR THIS JOB DESCRIPTION (JD):
        START JD >>>
        {job_description}
        <<< END JD
        INSTRUCTION:
        1. Analyze the JD for keywords and required skills.
        2. Prioritize experience and projects from the profile that match the JD.
        3. Use similar terminology to the JD where truthful.
        """

    return dedent(
        f"""
        Create a {style} software/tech resume in **Markdown** using ONLY this JSON as the source of truth:
        ```json
        {profile_json}
        ```
        {jd_context}
        
        Sections to include (if non-empty): {", ".join(sections)}.
        Rules:
        - Use a clear Markdown structure with headers (e.g., `# Name`, `## Education`).
        - Name and contact on one line at the top.
        - Experience & projects: use 3-5 bullets each; begin each bullet with a strong verb; quantify when possible.
        - Keep it to one page worth of text (concise). No images, no tables.
        - Do NOT invent content. If data is missing, omit that bullet/section.
        Return only the Markdown.
        """
    ).strip()


# ---------- Resume Templates ----------
TEMPLATE_STYLES = {
    "modern": {
        "name": "Modern",
        "description": "Clean, professional design with subtle colors",
        "css": """
            @page { size: letter; margin: 0.5in; }
            body { 
                font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
                font-size: 11pt;
                line-height: 1.6;
                color: #2c3e50;
                max-width: 8.5in;
                margin: 0 auto;
            }
            h1 { 
                color: #3498db;
                font-size: 24pt;
                margin-bottom: 5pt;
                border-bottom: 3px solid #3498db;
                padding-bottom: 5pt;
            }
            h2 { 
                color: #2c3e50;
                font-size: 14pt;
                margin-top: 15pt;
                margin-bottom: 8pt;
                border-bottom: 1px solid #ecf0f1;
                padding-bottom: 3pt;
            }
            .contact-info {
                text-align: center;
                margin-bottom: 15pt;
                font-size: 10pt;
                color: #7f8c8d;
            }
            ul { margin: 5pt 0; padding-left: 20pt; }
            li { margin: 3pt 0; }
            .section { margin-bottom: 12pt; }
        """
    },
    "classic": {
        "name": "Classic",
        "description": "Traditional format with clear sections",
        "css": """
            @page { size: letter; margin: 0.75in; }
            body { 
                font-family: 'Times New Roman', serif;
                font-size: 11pt;
                line-height: 1.5;
                color: #000;
            }
            h1 { 
                font-size: 22pt;
                text-align: center;
                margin-bottom: 10pt;
                font-weight: bold;
            }
            h2 { 
                font-size: 13pt;
                margin-top: 12pt;
                margin-bottom: 6pt;
                font-weight: bold;
                text-transform: uppercase;
                border-bottom: 2px solid #000;
            }
            .contact-info {
                text-align: center;
                margin-bottom: 12pt;
                font-size: 10pt;
            }
            ul { margin: 4pt 0; padding-left: 25pt; }
            li { margin: 2pt 0; }
        """
    },
    "minimal": {
        "name": "Minimal",
        "description": "Simple, ATS-friendly design",
        "css": """
            @page { size: letter; margin: 0.6in; }
            body { 
                font-family: Arial, Helvetica, sans-serif;
                font-size: 10.5pt;
                line-height: 1.5;
                color: #333;
            }
            h1 { 
                font-size: 20pt;
                margin-bottom: 8pt;
                font-weight: 600;
            }
            h2 { 
                font-size: 12pt;
                margin-top: 10pt;
                margin-bottom: 5pt;
                font-weight: 600;
                text-transform: uppercase;
                letter-spacing: 1px;
            }
            .contact-info {
                margin-bottom: 10pt;
                font-size: 9.5pt;
            }
            ul { margin: 4pt 0; padding-left: 20pt; }
            li { margin: 2pt 0; }
            .section { margin-bottom: 10pt; }
        """
    },
    "creative": {
        "name": "Creative",
        "description": "Modern design with accent colors",
        "css": """
            @page { size: letter; margin: 0.5in; }
            body { 
                font-family: 'Calibri', 'Arial', sans-serif;
                font-size: 11pt;
                line-height: 1.6;
                color: #2c3e50;
            }
            h1 { 
                color: #e74c3c;
                font-size: 26pt;
                margin-bottom: 8pt;
                font-weight: 300;
                letter-spacing: 2px;
            }
            h2 { 
                color: #34495e;
                font-size: 13pt;
                margin-top: 14pt;
                margin-bottom: 7pt;
                padding-left: 10pt;
                border-left: 4px solid #e74c3c;
            }
            .contact-info {
                margin-bottom: 12pt;
                font-size: 9.5pt;
                color: #7f8c8d;
            }
            ul { margin: 5pt 0; padding-left: 22pt; }
            li { margin: 3pt 0; }
            .section { margin-bottom: 12pt; }
        """
    }
}


def get_template_css(template_name):
    """Get CSS for the selected template."""
    return TEMPLATE_STYLES.get(template_name, TEMPLATE_STYLES["modern"])["css"]


def generate_template_preview(template_name):
    """Generate a simple preview image for a template."""
    if not pil_available:
        return None

    try:
        img = Image.new('RGB', (300, 400), color='white')
        draw = ImageDraw.Draw(img)

        # Draw template preview
        template_info = TEMPLATE_STYLES.get(
            template_name, TEMPLATE_STYLES["modern"])

        # Title
        try:
            font_large = ImageFont.truetype(
                "/System/Library/Fonts/Helvetica.ttc", 24)
            font_small = ImageFont.truetype(
                "/System/Library/Fonts/Helvetica.ttc", 14)
        except:
            font_large = ImageFont.load_default()
            font_small = ImageFont.load_default()

        # Draw header
        if template_name == "modern":
            draw.rectangle([0, 0, 300, 60], fill="#3498db")
            draw.text(
                (150, 30), template_info["name"], fill="white", font=font_large, anchor="mm")
        elif template_name == "classic":
            draw.rectangle([0, 0, 300, 50], fill="#000")
            draw.text(
                (150, 25), template_info["name"], fill="white", font=font_large, anchor="mm")
        elif template_name == "minimal":
            draw.line([(0, 40), (300, 40)], fill="#333", width=2)
            draw.text(
                (150, 20), template_info["name"], fill="#333", font=font_large, anchor="mm")
        else:  # creative
            draw.rectangle([0, 0, 300, 60], fill="#e74c3c")
            draw.text(
                (150, 30), template_info["name"], fill="white", font=font_large, anchor="mm")

        # Draw description
        y = 80
        draw.text((150, y), template_info["description"],
                  fill="#666", font=font_small, anchor="mm")

        # Draw sample sections
        y = 120
        sections = ["Contact", "Experience", "Education", "Skills"]
        for section in sections:
            draw.text((20, y), f"• {section}", fill="#333", font=font_small)
            y += 30

        # Convert to base64 for display
        buffered = BytesIO()
        img.save(buffered, format="PNG")
        img_str = base64.b64encode(buffered.getvalue()).decode()
        return f"data:image/png;base64,{img_str}"
    except Exception:
        return None


def generate_pdf_from_html(html_content, template_name="modern"):
    """Generate PDF from HTML content using the selected template."""
    if not pdf_available:
        return None

    try:
        if pdf_method == 'weasyprint':
            from weasyprint import HTML, CSS
            css = CSS(string=get_template_css(template_name))
            pdf_bytes = HTML(string=html_content).write_pdf(stylesheets=[css])
            return pdf_bytes
        elif pdf_method == 'reportlab':
            from reportlab.lib.pagesizes import letter
            from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, PageBreak
            from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
            from reportlab.lib.units import inch
            from reportlab.lib.enums import TA_CENTER, TA_LEFT
            from io import BytesIO
            import re

            # Get markdown content
            md_content = st.session_state.generated_md

            # Create PDF in memory
            buffer = BytesIO()
            doc = SimpleDocTemplate(buffer, pagesize=letter,
                                    rightMargin=0.5*inch, leftMargin=0.5*inch,
                                    topMargin=0.5*inch, bottomMargin=0.5*inch)

            # Styles based on template
            styles = getSampleStyleSheet()

            # Custom styles based on template
            if template_name == "modern":
                title_style = ParagraphStyle('CustomTitle', parent=styles['Heading1'],
                                             fontSize=24, textColor='#3498db', spaceAfter=12, borderWidth=1,
                                             borderColor='#3498db', borderPadding=5)
                heading_style = ParagraphStyle('CustomHeading', parent=styles['Heading2'],
                                               fontSize=14, textColor='#2c3e50', spaceAfter=8, borderWidth=0,
                                               borderPadding=0)
            elif template_name == "classic":
                title_style = ParagraphStyle('CustomTitle', parent=styles['Heading1'],
                                             fontSize=22, alignment=TA_CENTER, spaceAfter=10)
                heading_style = ParagraphStyle('CustomHeading', parent=styles['Heading2'],
                                               fontSize=13, spaceAfter=6)
            elif template_name == "minimal":
                title_style = ParagraphStyle('CustomTitle', parent=styles['Heading1'],
                                             fontSize=20, spaceAfter=8)
                heading_style = ParagraphStyle('CustomHeading', parent=styles['Heading2'],
                                               fontSize=12, spaceAfter=5)
            else:  # creative
                title_style = ParagraphStyle('CustomTitle', parent=styles['Heading1'],
                                             fontSize=26, textColor='#e74c3c', spaceAfter=8)
                heading_style = ParagraphStyle('CustomHeading', parent=styles['Heading2'],
                                               fontSize=13, textColor='#34495e', spaceAfter=7, leftIndent=10)

            # Build story (content)
            story = []

            # Helper function to clean markdown formatting
            def clean_markdown(text):
                """Convert markdown to HTML for ReportLab."""
                text = re.sub(r'\*\*(.*?)\*\*', r'<b>\1</b>', text)
                text = re.sub(r'_(.*?)_', r'<i>\1</i>', text)
                text = re.sub(
                    r'`(.*?)`', r'<font name="Courier">\1</font>', text)
                return text

            # Parse markdown and convert to reportlab elements
            lines = md_content.split('\n')
            i = 0
            while i < len(lines):
                line = lines[i].strip()

                if not line or line.startswith('```'):
                    # Skip empty lines and code blocks
                    i += 1
                    continue
                elif line.startswith('# '):  # H1
                    text = clean_markdown(line[2:].strip())
                    if text:
                        story.append(Paragraph(text, title_style))
                        story.append(Spacer(1, 0.2*inch))
                elif line.startswith('## '):  # H2
                    text = clean_markdown(line[3:].strip())
                    if text:
                        story.append(Paragraph(text, heading_style))
                        story.append(Spacer(1, 0.1*inch))
                elif line.startswith('### '):  # H3
                    text = clean_markdown(line[4:].strip())
                    if text:
                        story.append(Paragraph(text, styles['Heading3']))
                        story.append(Spacer(1, 0.05*inch))
                elif line.startswith('- ') or line.startswith('* '):  # Bullet
                    text = clean_markdown(line[2:].strip())
                    if text:
                        story.append(Paragraph(f"• {text}", styles['Normal']))
                        story.append(Spacer(1, 0.05*inch))
                else:  # Regular text
                    text = clean_markdown(line)
                    if text:
                        story.append(Paragraph(text, styles['Normal']))
                        story.append(Spacer(1, 0.05*inch))

                i += 1

            # Build PDF
            doc.build(story)
            buffer.seek(0)
            return buffer.getvalue()
        else:
            return None
    except Exception as e:
        st.error(f"PDF generation error: {e}")
        return None


def build_html_with_template(md_content, template_name="modern"):
    """Build HTML from markdown with template styling."""
    if md_lib is not None:
        html_body = md_lib.markdown(md_content, extensions=[
                                    "tables", "fenced_code"])
    else:
        html_body = f"<pre>{md_content}</pre>"

    # Extract name for contact info formatting
    profile = st.session_state.profile
    contact_parts = []
    if profile.get("name"):
        contact_parts.append(profile["name"])
    if profile.get("email"):
        contact_parts.append(profile["email"])
    if profile.get("phone"):
        contact_parts.append(profile["phone"])
    if profile.get("location"):
        contact_parts.append(profile["location"])

    contact_html = f'<div class="contact-info">{" | ".join(contact_parts)}</div>' if contact_parts else ""

    html_content = dedent(f"""
    <!doctype html>
    <html lang="en">
    <head>
        <meta charset="utf-8" />
        <meta name="viewport" content="width=device-width, initial-scale=1" />
        <title>Resume</title>
        <style>
        {get_template_css(template_name)}
        </style>
    </head>
    <body>
        {contact_html}
        {html_body}
    </body>
    </html>
    """)

    return html_content


# ---------- UI: Sidebar ----------
with st.sidebar:
    st.header("⚙️ Model Settings")
    provider = st.radio(
        "Provider", [PROVIDER_OPENAI, PROVIDER_GEMINI], index=0)
    if provider == PROVIDER_OPENAI:
        model = st.text_input("OpenAI Model", value="gpt-4o-mini")
        key_ok = bool(os.getenv("OPENAI_API_KEY")
                      or get_secret("OPENAI_API_KEY", ""))
        st.caption("🔑 OPENAI_API_KEY " +
                   ("✅ found" if key_ok else "❌ missing"))
    else:
        model = st.text_input("Gemini Model", value="gemini-flash-latest")
        key_ok = bool(os.getenv("GOOGLE_API_KEY")
                      or get_secret("GOOGLE_API_KEY", ""))
        st.caption("🔑 GOOGLE_API_KEY " +
                   ("✅ found" if key_ok else "❌ missing"))

    st.divider()
    st.header("🧾 Export")
    export_fmt = st.radio("Format", ["Markdown", "HTML"], index=0)
    st.caption("You can always download both after generation.")

# ---------- UI: Main Tabs ----------

st.title("📄 Resume Builder & Chat Coach")
st.write("Describe what you've done. I'll help turn it into a clean, ATS-friendly resume.")

profile_tab, jd_tab, chat_tab, generate_tab, preview_tab = st.tabs([
    "Profile Form",
    "Job Description",
    "Chat Coach",
    "Generate Resume",
    "Preview & Download",
])

# ---------- Profile Form ----------
with profile_tab:
    prof = st.session_state.profile

    # ---------- Contact ----------
    st.subheader("Contact")
    c1, c2 = st.columns(2)
    with c1:
        prof["name"] = st.text_input("Full Name", value=prof.get("name", ""))
        prof["email"] = st.text_input("Email", value=prof.get("email", ""))
        prof["phone"] = st.text_input("Phone", value=prof.get("phone", ""))
    with c2:
        prof["location"] = st.text_input(
            "Location (City, State)", value=prof.get("location", ""))
        links_text = st.text_area(
            "Links (one per line)", value="\n".join(prof.get("links", [])))
        prof["links"] = [l.strip()
                         for l in links_text.splitlines() if l.strip()]

    # ---------- Summary ----------
    st.subheader("Summary (optional)")
    prof["summary"] = st.text_area(
        "1–3 sentences", value=prof.get("summary", ""))

    # ---------- Skills ----------
    st.subheader("Skills (comma-separated)")
    skills_text = st.text_input(
        "e.g., Python, React, SQL, AWS",
        value=", ".join(prof.get("skills", [])),
    )
    prof["skills"] = [s.strip() for s in skills_text.split(",") if s.strip()]

    # ---------- Education ----------
    st.subheader("Education")
    edu_list = prof.get("education", [])
    num_edu = st.number_input(
        "Number of education entries",
        min_value=0,
        max_value=10,
        value=len(edu_list),
        step=1,
        key="num_edu",
    )

    # adjust the list length
    while len(edu_list) < num_edu:
        edu_list.append({
            "school": "",
            "degree": "",
            "start": "",
            "end": "",
            "details": "",
        })
    while len(edu_list) > num_edu:
        edu_list.pop()

    for i, edu in enumerate(edu_list):
        with st.expander(f"Education #{i+1}", expanded=True):
            edu["school"] = st.text_input(
                "School",
                value=edu.get("school", ""),
                key=f"edu_school_{i}",
            )
            edu["degree"] = st.text_input(
                "Degree (e.g. B.A. in Computer Science)",
                value=edu.get("degree", ""),
                key=f"edu_degree_{i}",
            )
            cols = st.columns(2)
            with cols[0]:
                edu["start"] = st.text_input(
                    "Start (e.g. 2023)",
                    value=edu.get("start", ""),
                    key=f"edu_start_{i}",
                )
            with cols[1]:
                edu["end"] = st.text_input(
                    "End (or 'Present')",
                    value=edu.get("end", ""),
                    key=f"edu_end_{i}",
                )
            edu["details"] = st.text_area(
                "Details (GPA, honors, relevant coursework…)",
                value=edu.get("details", ""),
                key=f"edu_details_{i}",
            )
    prof["education"] = edu_list

    # ---------- Projects ----------
    st.subheader("Projects")
    proj_list = prof.get("projects", [])
    num_proj = st.number_input(
        "Number of projects",
        min_value=0,
        max_value=10,
        value=len(proj_list),
        step=1,
        key="num_proj",
    )

    while len(proj_list) < num_proj:
        proj_list.append({
            "name": "",
            "url": "",
            "start": "",
            "end": "",
            "bullets": [],
        })
    while len(proj_list) > num_proj:
        proj_list.pop()

    for i, proj in enumerate(proj_list):
        with st.expander(f"Project #{i+1}", expanded=True):
            proj["name"] = st.text_input(
                "Project name",
                value=proj.get("name", ""),
                key=f"proj_name_{i}",
            )
            proj["url"] = st.text_input(
                "URL (optional)",
                value=proj.get("url", ""),
                key=f"proj_url_{i}",
            )
            cols = st.columns(2)
            with cols[0]:
                proj["start"] = st.text_input(
                    "Start",
                    value=proj.get("start", ""),
                    key=f"proj_start_{i}",
                )
            with cols[1]:
                proj["end"] = st.text_input(
                    "End",
                    value=proj.get("end", ""),
                    key=f"proj_end_{i}",
                )
            bullets_text = st.text_area(
                "Bullets (one per line；write down your notes，AI will edit for you)",
                value="\n".join(proj.get("bullets", [])),
                key=f"proj_bullets_{i}",
            )
            proj["bullets"] = [b.strip()
                               for b in bullets_text.splitlines() if b.strip()]
    prof["projects"] = proj_list

    # ---------- Experience ----------
    st.subheader("Experience")
    exp_list = prof.get("experiences", [])
    num_exp = st.number_input(
        "Number of experience entries",
        min_value=0,
        max_value=10,
        value=len(exp_list),
        step=1,
        key="num_exp",
    )

    while len(exp_list) < num_exp:
        exp_list.append({
            "title": "",
            "org": "",
            "start": "",
            "end": "",
            "bullets": [],
        })
    while len(exp_list) > num_exp:
        exp_list.pop()

    for i, exp in enumerate(exp_list):
        with st.expander(f"Experience #{i+1}", expanded=True):
            exp["title"] = st.text_input(
                "Title",
                value=exp.get("title", ""),
                key=f"exp_title_{i}",
            )
            exp["org"] = st.text_input(
                "Company / Organization",
                value=exp.get("org", ""),
                key=f"exp_org_{i}",
            )
            cols = st.columns(2)
            with cols[0]:
                exp["start"] = st.text_input(
                    "Start",
                    value=exp.get("start", ""),
                    key=f"exp_start_{i}",
                )
            with cols[1]:
                exp["end"] = st.text_input(
                    "End",
                    value=exp.get("end", ""),
                    key=f"exp_end_{i}",
                )
            bullets_text = st.text_area(
                "Bullets (one per line；AI will help you to make it as the professional bullets)",
                value="\n".join(exp.get("bullets", [])),
                key=f"exp_bullets_{i}",
            )
            exp["bullets"] = [b.strip()
                              for b in bullets_text.splitlines() if b.strip()]
    prof["experiences"] = exp_list

    # ---------- Certifications ----------
    st.subheader("Certifications (one per line)")
    certs_text = st.text_area(
        "",
        value="\n".join(prof.get("certs", [])),
        key="certs_text",
    )
    prof["certs"] = [c.strip() for c in certs_text.splitlines() if c.strip()]

    st.success(
        "Profile saved in session (not uploaded). Proceed to Chat or Generate.")

# ---------------Job Description -------------
with jd_tab:
    st.header("🎯 Target Job Description")
    st.markdown("Paste the job description below to tailor your resume.")

    st.session_state.job_description = st.text_area(
        "Paste Job Description here:",
        value=st.session_state.job_description,
        height=300
    )


# ---------- Chat Coach ----------
with chat_tab:
    st.caption(
        "Ask questions like: ‘How do I quantify my tutoring project?’ or paste rough bullets for improvement.")
    # Display history
    for m in st.session_state.chat_history:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])

    user_msg = st.chat_input("Type your question or paste rough bullets…")
    if user_msg:
        st.session_state.chat_history.append(
            {"role": "user", "content": user_msg})
        with st.chat_message("user"):
            st.markdown(user_msg)
        with st.chat_message("assistant"):
            with st.spinner("Thinking…"):
                reply = call_llm(
                    provider,
                    model,
                    build_system_prompt(),
                    user_msg,
                    history=st.session_state.chat_history[:-1],
                )
                if reply is None:
                    error_msg = (
                        f"❌ **API Key Missing**\n\n"
                        f"Please add your {provider} API key to use this feature.\n\n"
                        f"**Option 1:** Set environment variable:\n"
                        f"```bash\n"
                        f"export {'OPENAI_API_KEY' if provider == PROVIDER_OPENAI else 'GOOGLE_API_KEY'}=\"your-key-here\"\n"
                        f"```\n\n"
                        f"**Option 2:** Create `.streamlit/secrets.toml`:\n"
                        f"```toml\n"
                        f"{'OPENAI_API_KEY' if provider == PROVIDER_OPENAI else 'GOOGLE_API_KEY'} = \"your-key-here\"\n"
                        f"```\n\n"
                        f"Then restart the app."
                    )
                    st.session_state.chat_history.append(
                        {"role": "assistant", "content": error_msg})
                    st.error(error_msg)
                else:
                    st.session_state.chat_history.append(
                        {"role": "assistant", "content": reply})
                    st.markdown(reply)

# ---------- Generate Resume ----------
with generate_tab:
    st.subheader("Generate from your profile + chat context")

    # Template Selection
    st.markdown("### 📐 Choose Resume Template")

    template_options = list(TEMPLATE_STYLES.keys())
    template_names = [TEMPLATE_STYLES[k]["name"] for k in template_options]

    # Get current selection index
    current_idx = template_options.index(
        st.session_state.selected_template) if st.session_state.selected_template in template_options else 0

    # Template preview in columns
    template_cols = st.columns(4)
    for idx, template_key in enumerate(template_options):
        with template_cols[idx]:
            template_info = TEMPLATE_STYLES[template_key]
            preview_img = generate_template_preview(template_key)

            if preview_img:
                st.image(preview_img, use_container_width=True)
            else:
                # Fallback: show colored box
                st.markdown(
                    f'<div style="background-color: {"#3498db" if template_key == "modern" else "#000" if template_key == "classic" else "#e74c3c" if template_key == "creative" else "#f0f0f0"}; height: 150px; display: flex; align-items: center; justify-content: center; border-radius: 5px;"><h3 style="color: white;">{template_info["name"]}</h3></div>', unsafe_allow_html=True)

            st.markdown(f"**{template_info['name']}**")
            st.caption(template_info['description'])

    # Template selector
    selected_template_name = st.selectbox(
        "Select Template:",
        options=template_names,
        index=current_idx,
        key="template_selector"
    )
    st.session_state.selected_template = template_options[template_names.index(
        selected_template_name)]

    st.divider()

    style = st.selectbox("Content Style", [
                         "standard ATS", "early-career student", "data/ML focus", "frontend focus"], index=0)

    default_sections = [
        "Contact",
        "Summary",
        "Skills",
        "Education",
        "Experience",
        "Projects",
        "Certifications"
    ]
    sections = st.multiselect(
        "Include sections", default_sections, default=default_sections)

    if st.button("🚀 Generate Resume (PDF + Formats)", type="primary"):
        with st.spinner("Generating resume…"):
            profile_json = json.dumps(
                st.session_state.profile, ensure_ascii=False)
            instruction = build_resume_instruction(
                profile_json, style, sections, job_description=st.session_state.job_description)
            try:
                md_out = call_llm(
                    provider,
                    model,
                    build_system_prompt(),
                    instruction,
                    history=st.session_state.chat_history,
                )
                if md_out is None:
                    error_msg = (
                        f"❌ **API Key Missing**\n\n"
                        f"Please add your {provider} API key to generate resumes.\n\n"
                        f"**Option 1:** Set environment variable:\n"
                        f"```bash\n"
                        f"export {'OPENAI_API_KEY' if provider == PROVIDER_OPENAI else 'GOOGLE_API_KEY'}=\"your-key-here\"\n"
                        f"```\n\n"
                        f"**Option 2:** Create `.streamlit/secrets.toml`:\n"
                        f"```toml\n"
                        f"{'OPENAI_API_KEY' if provider == PROVIDER_OPENAI else 'GOOGLE_API_KEY'} = \"your-key-here\"\n"
                        f"```\n\n"
                        f"Then restart the app."
                    )
                    st.error(error_msg)
                else:
                    st.session_state.generated_md = md_out.strip()

                    # Build HTML with selected template
                    template_name = st.session_state.selected_template
                    st.session_state.generated_html = build_html_with_template(
                        st.session_state.generated_md, template_name
                    )

                    # Generate PDF
                    if pdf_available:
                        pdf_bytes = generate_pdf_from_html(
                            st.session_state.generated_html, template_name
                        )
                        if pdf_bytes:
                            st.session_state.generated_pdf = pdf_bytes
                            st.success(
                                "✅ Resume generated! Check the Preview & Download tab for PDF, HTML, and Markdown formats.")
                        else:
                            st.warning(
                                "⚠️ Resume generated, but PDF creation failed. HTML and Markdown are available.")
                    else:
                        if pdf_method == 'reportlab':
                            error_msg = (
                                "⚠️ **PDF generation failed**\n\n"
                                "There was an error generating the PDF. Please try again or use HTML/Markdown formats."
                            )
                        else:
                            error_msg = (
                                "⚠️ **PDF generation not available**\n\n"
                                "WeasyPrint requires system libraries. The app will try to use ReportLab (pure Python) as a fallback.\n\n"
                                "**To enable WeasyPrint (better quality) on macOS:**\n"
                                "```bash\n"
                                "brew install cairo pango gdk-pixbuf libffi\n"
                                "```\n\n"
                                "**Alternative:** The app will automatically use ReportLab if WeasyPrint is not available.\n\n"
                                "HTML and Markdown formats are always available."
                            )
                        st.warning(error_msg)
                        st.session_state.generated_pdf = None
            except Exception as e:
                st.error(f"Generation error: {e}")

# ---------- Preview & Download ----------
with preview_tab:
    st.subheader("Preview & Download")

    if not st.session_state.generated_md:
        st.info("👆 Generate a resume first using the 'Generate Resume' tab.")
    else:
        # PDF Preview Section (at the top)
        if st.session_state.generated_pdf:
            st.markdown("### 📄 PDF Resume Preview")
            st.caption(
                f"Template: {TEMPLATE_STYLES[st.session_state.selected_template]['name']}")

            # Display PDF preview using base64 embedded iframe
            base64_pdf = base64.b64encode(
                st.session_state.generated_pdf).decode('utf-8')
            pdf_display = f'''
            <div style="width: 100%; height: 800px; border: 1px solid #ddd; border-radius: 5px; overflow: hidden;">
                <iframe src="data:application/pdf;base64,{base64_pdf}" 
                        width="100%" 
                        height="100%" 
                        style="border: none;">
                </iframe>
            </div>
            '''
            st.markdown(pdf_display, unsafe_allow_html=True)

            # PDF Download button
            col_dl1, col_dl2 = st.columns([3, 1])
            with col_dl1:
                st.download_button(
                    "⬇️ Download PDF Resume",
                    data=st.session_state.generated_pdf,
                    file_name=f"resume_{st.session_state.selected_template}.pdf",
                    mime="application/pdf",
                    type="primary",
                    use_container_width=True,
                )
            with col_dl2:
                st.caption("📄 PDF Format")
            st.divider()
        else:
            st.warning("⚠️ PDF not available. Generate a resume to create PDF.")
            st.divider()

        # Preview and other formats (Markdown and HTML)
        st.markdown("### Other Formats")
        col1, col2 = st.columns(2)

        with col1:
            st.markdown("**📝 Markdown**")
            st.code(st.session_state.generated_md, language="markdown")
            st.download_button(
                "Download .md",
                data=st.session_state.generated_md,
                file_name="resume.md",
                mime="text/markdown",
                use_container_width=True,
            )

        with col2:
            st.markdown("**🌐 HTML Preview**")
            if st.session_state.generated_html:
                st.components.v1.html(
                    st.session_state.generated_html, height=600, scrolling=True)
            st.download_button(
                "Download .html",
                data=st.session_state.generated_html,
                file_name="resume.html",
                mime="text/html",
                use_container_width=True,
            )

st.divider()
st.caption("Privacy: nothing is stored server-side by this app beyond Streamlit session state. Add your own persistence if needed.")
