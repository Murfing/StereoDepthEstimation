"""Kaggle script kernel: compile the TPA report PDF from the public GitHub repo (no local LaTeX needed).
Push: kaggle kernels push -p report/kaggle_build   ->  output: CV_TPA_report.pdf, pdflatex.log"""
import os, shutil, subprocess

def sh(cmd):
    print("$", cmd, flush=True)
    subprocess.run(cmd, shell=True, check=True)

sh("apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq --no-install-recommends "
   "texlive-latex-base texlive-latex-recommended texlive-fonts-recommended texlive-latex-extra > /dev/null")
sh("rm -rf /tmp/repo && git clone --depth 1 https://github.com/Murfing/StereoDepthEstimation.git /tmp/repo")
os.chdir("/tmp/repo/report")
for i in range(2):  # twice for references
    r = subprocess.run("pdflatex -interaction=nonstopmode -halt-on-error CV_TPA_report.tex", shell=True,
                       capture_output=True, text=True)
    open("/kaggle/working/pdflatex.log", "w").write(r.stdout + r.stderr)
    if r.returncode != 0:
        print(r.stdout[-4000:]); raise SystemExit("pdflatex failed")
shutil.copy("CV_TPA_report.pdf", "/kaggle/working/CV_TPA_report.pdf")
log = open("/kaggle/working/pdflatex.log").read()
print("\n".join(l for l in log.splitlines() if "Warning" in l or "Overfull" in l or "Output written" in l)[:4000])

# page previews (PNG) to check the layout without a PDF viewer
sh("DEBIAN_FRONTEND=noninteractive apt-get install -y -qq --no-install-recommends poppler-utils > /dev/null")
os.makedirs("/kaggle/working/pages", exist_ok=True)
sh("pdftoppm -r 70 -png /kaggle/working/CV_TPA_report.pdf /kaggle/working/pages/page")
