# PDF Generation Setup

To enable PDF generation in the Resume Generator app, you need to install system dependencies for WeasyPrint.

## macOS (using Homebrew)

1. Make sure you have Homebrew installed:
   ```bash
   brew --version
   ```

2. Install the required libraries:
   ```bash
   brew install cairo pango gdk-pixbuf libffi
   ```

3. Restart your Streamlit app:
   ```bash
   streamlit run streamlit_app.py
   ```

## Linux (Ubuntu/Debian)

```bash
sudo apt-get update
sudo apt-get install python3-cffi python3-brotli libpango-1.0-0 libpangoft2-1.0-0
```

## Linux (Fedora/CentOS)

```bash
sudo dnf install cairo pango gdk-pixbuf2 libffi
```

## Windows

1. Download and install GTK+ runtime from:
   https://github.com/tschoonj/GTK-for-Windows-Runtime-Environment-Installer

2. Restart your Streamlit app after installation.

## Verify Installation

After installing the dependencies, restart your Streamlit app. The PDF generation should work automatically. If you still see warnings, try:

```bash
python -c "from weasyprint import HTML; print('WeasyPrint is working!')"
```

If this command runs without errors, PDF generation should work in the app.

## Alternative: Use HTML Export

If you cannot install the system dependencies, you can still:
- Download the HTML version of your resume
- Open it in a browser
- Use "Print to PDF" (Ctrl+P / Cmd+P) to save as PDF

This works on all systems without additional dependencies.

