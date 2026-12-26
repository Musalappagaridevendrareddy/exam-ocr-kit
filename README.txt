EXAM PAPER OCR KIT

Reads scanned exam papers with the dots.mocr model (llama.cpp server) and
writes one text file per paper. Two ways to run it; both use the same runner
(colab/run_ocr.py), the same model and the same list, and both skip what is
already done:

  - Windows PC with a GPU (the Halo): RUN.cmd, below.
  - Google Colab (T4 GPU): open colab/exam_ocr.ipynb in Colab and Run all.

ALREADY DONE (as of 2026-12-11)
seed/done_2026-12-11.zip holds the 574 papers read so far (the Halo in
November plus the Colab runs, Telangana included). They are not read again.
colab/excluded.txt lists files never read: 17 broken PDFs and 124 short scans
with no questions and no answer key (notices, circulars, tenders, calendars).
Left: 1,488 papers, 33,387 pages (about 115 hours on the Halo at ~12 s/page).
  by state: Andhra 82 papers / 1,859 pages, Karnataka 108 / 5,500,
            Tamil Nadu 2 / 160, Telangana 0.

RUN ON THE HALO
1. In this folder:   git pull
2. Double-click RUN.cmd   (or from a terminal: RUN.cmd)
   One state only:   RUN.cmd -Mode karnataka   (telangana, andhra, karnataka, tamilnadu)
The first run downloads the model server and the dots model into this folder
(the November download is reused if it is still here). Papers not bundled in
the repo are downloaded one at a time just before they are read.

Stop it any time by closing the window. Run the same command again and it
carries on: finished papers are skipped, a paper that failed once is retried
at the end, a paper that failed twice is left alone (see results\failed.csv).
RUN.cmd -Retry reads the failed ones again (use it after a "git pull" that fixes the reader).
If the model server stops answering, RUN.cmd restarts it (up to 5 times).

SEND BACK
results.zip (made at the end of each run; same layout as the Colab zip):
  text\<exam>\...\<paper>.pdf.ocr.txt, failed.csv, report_text.csv, logs\
If the run was stopped by closing the window, zip the results folder by hand.

Nothing is installed outside this folder. Delete the folder to remove it all.
