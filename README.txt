EXAM PAPER OCR KIT

Reads scanned exam papers with the dots.mocr model (llama.cpp server) and
writes one text file per paper. Two ways to run it; both use the same runner
(colab/run_ocr.py), the same model and the same list, and both skip what is
already done:

  - Windows PC with a GPU (the Halo): RUN.cmd, below.
  - Google Colab (T4 GPU): open colab/exam_ocr.ipynb in Colab and Run all.

ALREADY DONE (as of 2026-12-29)
seed/*.zip holds the papers read so far. They are not read again.
colab/excluded.txt lists files never read: 17 broken PDFs and 124 short scans
with no questions and no answer key (notices, circulars, tenders, calendars).

NEW PAPERS (added 2026-12-30), read in this order:
  1. NEET 2021-2026, JEE Advanced 2020-2026          19 files     551 pages
  2. UPSC, TNPSC, CTET, scanned answer keys         122 files   4,426 pages
  3. CSIR NET 2019-2024                              50 files   5,090 pages
  4. GATE 2022-2026                                 162 files   7,467 pages
  5. DSSSB printed booklets                         131 files   5,602 pages
 5b. CTET December 2022 (added 2026-12-31)           60 files   5,160 pages
     -> results_main.zip is written here: send it back, no need to wait for 6
  6. DSSSB online papers (one question a page)      363 files  62,125 pages
Steps 1-5b are about 4.3 days on the Halo at 13 s/page; step 6 alone is about 9 more.
Their PDFs come from this repo's release page (papers-v2), one zip at a time.
Papers with a good text layer, and extra copies of one paper in other languages
or booklet codes, are left out on purpose.

RUN ON THE HALO
Easiest: double-click HALO.cmd (it updates the kit and starts reading). Or by hand:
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
