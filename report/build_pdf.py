"""Render report/report.html to report/report.pdf with a headless Edge / Chrome.

    python report/build_pdf.py
"""

import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
CANDIDATES = [
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    shutil.which("chromium") or "", shutil.which("google-chrome") or "", shutil.which("msedge") or "",
]


def main():
    browser = next((c for c in CANDIDATES if c and os.path.exists(c)), None)
    if browser is None:
        sys.exit("no Edge / Chrome found: open report/report.html in a browser and print it to PDF")
    html = os.path.join(HERE, "report.html")
    pdf = os.path.join(HERE, "report.pdf")
    if os.path.exists(pdf):
        os.remove(pdf)
    subprocess.run([browser, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                    f"--print-to-pdf={pdf}", "file:///" + html.replace("\\", "/")], check=True)
    import time
    for _ in range(60):                       # the browser may finish writing after it returns
        if os.path.exists(pdf) and os.path.getsize(pdf) > 0:
            time.sleep(1)
            break
        time.sleep(0.5)
    print(f"wrote {pdf}")


if __name__ == "__main__":
    main()
