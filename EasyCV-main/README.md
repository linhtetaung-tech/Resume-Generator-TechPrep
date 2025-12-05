# EasyCV

ATS-friendly resume builder & chat coach built with Streamlit.  
Supports OpenAI (GPT-4o-mini) and Google Gemini (1.5-flash).

## Run locally

### Quick Start

1. **Install Python dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Install system dependencies for PDF generation (optional but recommended):**
   - **macOS:** `brew install cairo pango gdk-pixbuf libffi`
   - **Linux:** See [SETUP_PDF.md](SETUP_PDF.md) for instructions
   - **Windows:** See [SETUP_PDF.md](SETUP_PDF.md) for instructions
   
   > **Note:** PDF generation requires system libraries. If you skip this step, you can still export HTML and Markdown formats, or use your browser's "Print to PDF" feature with the HTML export.

3. **Run the app:**
   ```bash
   streamlit run streamlit_app.py
   ```
   
   Or use the provided script:
   ```bash
   ./run.sh
   ```

4. **Access the app:**
   - The app will automatically open in your browser
   - If not, navigate to: **http://localhost:8501** or **http://127.0.0.1:8501**

### Configuration

The app is configured to run on `localhost` (127.0.0.1) on port 8501 by default. This is set in `.streamlit/config.toml`.

### Environment Variables

Set your API keys before running:
```bash
export OPENAI_API_KEY="your-openai-key"
export GOOGLE_API_KEY="your-google-genai-key"
```

Or create a `.streamlit/secrets.toml` file:
```toml
OPENAI_API_KEY="your-openai-key"
GOOGLE_API_KEY="your-google-genai-key"
```
