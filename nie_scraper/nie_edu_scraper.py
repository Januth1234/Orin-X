"""
NIE (National Institute of Education) Sri Lanka - Education Materials Scraper
==============================================================================
Scrapes English, Sinhala, and Tamil materials from www.nie.lk.
EXCLUDES all Grade 1 and Grade 2 content (per requirement).
Output: dataset.jsonl + stats for model training / RAG.

Usage:
  python nie_edu_scraper.py --fetch     # Download PDFs and build dataset
  python nie_edu_scraper.py --list     # List all links (no Grade 1 & 2)
  python nie_edu_scraper.py --stats    # Show dataset stats
"""

import os
import re
import json
import hashlib
import logging
from pathlib import Path
from urllib.parse import urljoin

import requests

# Optional PDF text extraction
try:
    import fitz  # PyMuPDF
    HAS_PDF = True
except ImportError:
    HAS_PDF = False

BASE_URL = "https://www.nie.lk"
OUTPUT_DIR = Path(__file__).resolve().parent / "output"
DATASET_FILE = OUTPUT_DIR / "nie_dataset.jsonl"
STATS_FILE = OUTPUT_DIR / "nie_stats.json"
PDF_CACHE = OUTPUT_DIR / "pdf_cache"

# ---------------------------------------------------------------------------
# Link list: English, Sinhala, Tamil - Grade 1 & 2 REMOVED
# Source: nie.lk "Other Materials" (base domain www.nie.lk)
# ---------------------------------------------------------------------------

ENGLISH_LINKS = [
    ("/pdffiles/other/SBA_GCEOL.pdf", "SBA GCE O/L Programme Investigation 2015"),
    ("/pdffiles/other/ealpim17.pdf", "G.C.E. A/L Practical Instructional Manual Biology English"),
    ("/pdffiles/other/resobk03.pdf", "A basic course for beginners in G.C.E. A/L Mathematics English"),
    ("/pdffiles/other/e13tim53.pdf", "Teacher Training Manual I G.C.E. A/L Combined Mathematics English"),
    ("/pdffiles/other/ealdatabk18.pdf", "Book of Data for Teachers of Chemistry English"),
    ("/pdffiles/other/ALAgri_Question_bank_Eng.pdf", "Agriculture Science Revision Exercises"),
    ("/pdffiles/other/eGr10OM ELC.pdf", "Mathematics Essential Learning Concepts"),
    ("/pdffiles/other/eALOM Biology Practical Handbook.pdf", "G.C.E. A/L Biology Practical Handbook 2017"),
    ("/pdffiles/other/eALOM PysicsPracBook.pdf", "G.C.E. A/L Physics Practical Handbook 2017"),
    ("/pdffiles/other/eALOM Chemistry Practical Handbook.pdf", "Chemistry Practical Handbook Grade 12 and 13"),
    ("/pdffiles/Chemistry Resource Books/Grade 12- Chemistry Resource Book- General & Inorganic Chemistry (Unit 1, 2, 3 & 6)- English.pdf", "Chemistry Resource Book Unit 1 2 3 6"),
    ("/pdffiles/Chemistry Resource Books/Grade 12- Chemistry Resource Book- Physical Chemistry- Part I (Unit 4 & 5)- English.pdf", "Chemistry Resource Book Unit 4 5"),
    ("/pdffiles/Chemistry Resource Books/Grade 12- Chemistry Resource Book- Organic Chemistry (Unit 7, 8, 9 & 10)- English.pdf", "Chemistry Resource Book Unit 7 8 9 10"),
    ("/pdffiles/Chemistry Resource Books/Grade 13- Chemistry Resource Book- Physical Chemistry- Part II (Unit 11, 12 & 13)- English.pdf", "Chemistry Resource Book Unit 11 12 13"),
    ("/pdffiles/Chemistry Resource Books/Grade 13- Chemistry Resource Book- Industrial Chemistry & Enviornmental Pollution (Unit 14)- English.pdf", "Chemistry Resource Book Unit 14"),
    ("/pdffiles/other/eALOM Com Maths Statics -Book-I.pdf", "Combined Mathematics GCE A/L Statics Additional Reading Book I"),
    ("/pdffiles/other/eALOM Com Maths Statics -Book-II.pdf", "Combined Mathematics GCE A/L Statics Additional Reading Book II"),
    ("/pdffiles/other/eALOM Combine Maths Pactical Question.pdf", "Combined Mathematics GCE A/L Practice Questions with Answers"),
    ("/pdffiles/other/TGr6WB_2NL.pdf", "Grade 6 Second Language Tamil Work Book"),
    ("/pdffiles/other/TGr10RB_2NL.pdf", "Grade 10 Second Language Tamil Resource Book"),
    ("/pdffiles/other/eALOM EnglishResoB.pdf", "G.C.E. A/L English Resource Book"),
    ("/pdffiles/other/eALOM Anthology of Poetry.pdf", "G.C.E. A/L English Anthology of Poetry 2017"),
    ("/pdffiles/other/eALOM ShortStories.pdf", "G.C.E. A/L English Short Stories 2017"),
    ("/pdffiles/other/eGr06OM Western Music.pdf", "Western Music Grade 6 2015"),
    ("/pdffiles/other/eGr07OM Western Music.pdf", "Western Music Grade 7 2016"),
    ("/pdffiles/other/eGr08OM Western Music.pdf", "Western Music Grade 8 2017"),
    ("/pdffiles/other/eGr10OM Western Music.pdf", "Western Music Grade 10 2015"),
    ("/pdffiles/other/eGr10OM Question Papers.pdf", "Mathematics Question Papers Grade 10 2016"),
    ("/pdffiles/other/eOMAL ICT Resource book.pdf", "AL ICT Resource Book"),
]

# FlipHTML5 links (external; we log but don't download - would need browser/JS)
ENGLISH_FLIPHTML5 = [
    ("https://online.fliphtml5.com/fpvjb/xjsk/?1657973522922", "Grade 12 Biology Resource Book"),
    ("https://online.fliphtml5.com/fpvjb/nxep/?1658121180280", "Grade 13 Biology Resource Book Unit 5,6"),
    ("https://online.fliphtml5.com/fpvjb/auin/?1658121290965", "Grade 13 Biology Resource Book Unit 7,8"),
    ("https://online.fliphtml5.com/fpvjb/ouns/?1658169964475", "Grade 13 Biology Resource Book Unit 9,10"),
    ("https://online.fliphtml5.com/fpvjb/ojwh/", "Grade 12 Physics Resource Book Unit 1-2"),
    ("https://online.fliphtml5.com/fpvjb/dvpg/", "Grade 12 Physics Resource Book Unit 3"),
    ("https://online.fliphtml5.com/fpvjb/gtor/", "Grade 12 Physics Resource Book Unit 4"),
    ("https://online.fliphtml5.com/fpvjb/pkdo/", "Grade 13 Physics Resource Book Unit 5-8"),
    ("https://online.fliphtml5.com/fpvjb/pptd/", "Grade 13 Physics Resource Book Unit 9"),
    ("https://online.fliphtml5.com/fpvjb/dggm/", "Grade 13 Physics Resource Book Unit 10"),
    ("https://online.fliphtml5.com/fpvjb/utpr/", "Grade 13 Physics Resource Book Unit 11"),
]

SINHALA_LINKS = [
    ("/pdffiles/other/Practicing_Paper_Grade9_Sin.pdf", "9 ශ්‍රේණිය ගණිතය පුහුණු ප්‍රශ්ණ පත්‍ර සංගහය"),
    ("/pdffiles/other/Grade10_Question_Papers_Book_Sin.pdf", "10 ශ්‍රේණිය ගණිතය පුණරීක්ෂණ ප්‍රශ්ණ පත්‍ර සංගහය"),
    ("/pdffiles/other/sALOM AgriQues.pdf", "අ.පො.ස. උ.පෙ. කෘෂි විද්‍යා පුණරීක්ෂණ අභ්‍යාස සංග්‍රහය"),
    ("/pdffiles/other/SBA_GCEOL.pdf", "SBA GCE O/L Classes 2015"),
    ("/pdffiles/other/salpim17.pdf", "G.C.E. A/L Practical Instructional Manual Biology Sinhala"),
    ("/pdffiles/other/biopraguen12.pdf", "G.C.E. A/L Practical Instructional Manual Biology 2012 Onwards Sinhala"),
    ("/pdffiles/other/salpim18.pdf", "Practical Instructional Manual Chemistry Sinhala"),
    ("/pdffiles/other/salpim19.pdf", "Practical Instructional Manual Physics Sinhala"),
    ("/pdffiles/other/pplphy.pdf", "G.C.E. A/L List of Practicals Physics Sinhala"),
    ("/pdffiles/other/pplche.pdf", "G.C.E. A/L List of Practicals Chemistry Sinhala"),
    ("/pdffiles/other/pplbio.pdf", "G.C.E. A/L List of Practicals Biology Sinhala"),
    ("/pdffiles/other/resobk02sin.pdf", "A basic course for beginners in G.C.E. A/L Mathematics Sinhala"),
    ("/pdffiles/other/resobk01.pdf", "Geometry I Resource Book Sinhala"),
    ("/pdffiles/other/s13oth80.pdf", "Bio Resource Technology Reference book Gr-13 Sinhala"),
    ("/pdffiles/other/s13oth84.pdf", "Mechanical Technology Reference book Gr-13 Sinhala"),
    ("/pdffiles/other/AL_BST_PracticalGuide_Sinhala.pdf", "Biosystems Technology Practical Activity Manual"),
    ("/pdffiles/other/s13oth83.pdf", "Electrical Electronic IT Reference book"),
    ("/pdffiles/other/s12oth79.pdf", "කෘෂි විද්‍යාව ප්‍රායෝගික ක්‍රියාකාරකම් සංග්‍රහය"),
    ("/pdffiles/Other/s12oth81.pdf", "කෘෂි විද්‍යාව පරිශීලන ග්‍රන්ථය 12 ශ්‍රේණිය"),
    ("/pdffiles/Other/s13oth81.pdf", "කෘෂි විද්‍යාව පරිශීලන ග්‍රන්ථය 13 ශ්‍රේණිය"),
    ("/pdffiles/other/s12oth82.pdf", "දෘඪ තාක්ෂණවේදය පරිශීලන ග්‍රන්ථය"),
    ("/pdffiles/other/sAL_QuesBan SFT.pdf", "තාක්ෂණවේදය සදහා විද්‍යාව පුනරීක්ෂණ අභ්‍යාස"),
    ("/pdffiles/other/sGr12OM BST PracticalGuideNew.pdf", "12 ශ්‍රේණිය ජෛව පද්ධති තාක්ෂණවේදය ප්‍රායෝගික ක්‍රියාකාරකම් සංග්‍රහය"),
    ("/pdffiles/other/sGr13OM BST PractacalGuideNew.pdf", "13 ශ්‍රේණිය ජෛව පද්ධති තාක්ෂණවේදය ප්‍රායෝගික ක්‍රියාකාරකම් සංග්‍රහය"),
    ("/pdffiles/other/sALOM SFT PracticalGuideNew.pdf", "අ.පො.ස. උසස් පෙළ තාක්ෂණවේදය සදහා විද්‍යාව ප්‍රායෝගික ක්‍රියාකාරකම් සංග්‍රහය"),
    ("/pdffiles/other/sGr12OM SFT ResourceBookNew.pdf", "12 ශ්‍රේණිය තාක්ෂණවේදය සදහා විද්‍යාව සම්පත් පොත"),
    ("/pdffiles/other/sALOM BST QuesB.pdf", "ජෛවපද්ධති තාක්ෂණවේදය පුණරීක්ෂණ අභ්‍යාස සංග්‍රහය"),
    ("/pdffiles/other/sALOM Agri PracGuide.pdf", "කෘෂි විද්‍යාව ප්‍රායෝගික ක්‍රියාකාරකම් සංග්‍රහය"),
    ("/pdffiles/other/sGr12OM EngiTechPracGuide.pdf", "12 ශ්‍රේණිය ඉංජිනේරු තාක්ෂණවේදය ප්‍රායෝගික ක්‍රියාකාරකම් සංග්‍රහය 2017"),
    ("/pdffiles/other/sGr13OM EngiTechPracGuide.pdf", "13 ශ්‍රේණිය ඉංජිනේරු තාක්ෂණවේදය ප්‍රායෝගික ක්‍රියාකාරකම් සංග්‍රහය 2018"),
    ("/pdffiles/Other/s12oth85.pdf", "ගෘහ ආර්ථිකවිද්‍යාව පරිශීලන ග්‍රන්ථය"),
    ("/pdffiles/Other/s12oth148.pdf", "භෞතික විද්‍යාව ප්‍රායෝගික පරිශීලන ග්‍රන්ථය"),
    ("/pdffiles/other/sOM MathsEasy1.pdf", "ගණිතය පහසුවෙන් 1"),
    ("/pdffiles/other/sOM MathsEasy2.pdf", "ගණිතය පහසුවෙන් 2"),
    ("/pdffiles/other/sOM MathsEasy3.pdf", "ගණිතය පහසුවෙන් 3"),
    ("/pdffiles/other/sOM MathsEasy4.pdf", "ගණිතය පහසුවෙන් 4"),
    ("/pdffiles/other/sOM MathsEasy5.pdf", "ගණිතය පහසුවෙන් 5"),
    ("/pdffiles/other/sOM MathsEasy6.pdf", "ගණිතය පහසුවෙන් 6"),
    ("/pdffiles/other/sGr09OM ResReport.pdf", "9 ශ්‍රේණිය ගණිතය හා ගණිතය ඉගැන්වීම පිළිබඳ අධ්‍යයනය"),
    ("/pdffiles/other/salictmodpap1.pdf", "Suggested Answers ICT model paper G.C.E. A/L"),
    ("/pdffiles/other/sOM Geo01.pdf", "ජ්‍යාමිතිය I Resource Book"),
    ("/pdffiles/other/resobks02.pdf", "ජ්‍යාමිතිය II Resource Book"),
    ("/pdffiles/other/sOM AlgebraMaths.pdf", "අනාවරණ පරීක්ෂණ වීජ ගණිතය"),
    ("/pdffiles/other/sOM GeomMaths.pdf", "අනාවරණ පරීක්ෂණ ජ්‍යාමිතිය"),
    ("/pdffiles/other/sOM MeasurMaths.pdf", "අනාවරණ පරීක්ෂණ මිනුම්"),
    ("/pdffiles/other/sOM NumbersMaths.pdf", "අනාවරණ පරීක්ෂණ සංඛ්‍යා"),
    ("/pdffiles/other/sOM StatisticsMaths.pdf", "අනාවරණ පරීක්ෂණ සංඛ්‍යානය කුලක හා සම්භාවිතාව"),
    ("/pdffiles/other/sGr10OM ELC.pdf", "ගණිතය අත්‍යවශ්‍ය ඉගෙනුම් සංකල්ප"),
    ("/pdffiles/other/sGr09OM Maths.pdf", "ගණිතය ශිෂ්‍ය වැඩ පොත 1 9 ශ්‍රේණිය"),
    ("/pdffiles/Chemistry Resource Books/Grade 12- Chemistry Resource Book- General & Inorganic Chemistry (Unit 1, 2, 3 & 6)- Sinhala.pdf", "රසායන විද්‍යාව සම්පත් පොත 1,2,3,6 ඒකක"),
    ("/pdffiles/Chemistry Resource Books/Grade 12- Chemistry Resource Book- Physical Chemistry- Part I (Unit 4 & 5)- Sinhala.pdf", "රසායන විද්‍යාව සම්පත් පොත 4,5 ඒකක"),
    ("/pdffiles/Chemistry Resource Books/Grade 12- Chemistry Resource Book- Organic Chemistry (Unit 7, 8, 9 & 10)- Sinhala.pdf", "රසායන විද්‍යාව සම්පත් පොත 7,8,9,10 ඒකක"),
    ("/pdffiles/Chemistry Resource Books/Grade 13- Chemistry Resource Book- Physical Chemistry- Part II (Unit 11, 12 & 13)- Sinhala.pdf", "රසායන විද්‍යාව සම්පත් පොත 11,12,13 ඒකක"),
    ("/pdffiles/Chemistry Resource Books/Grade 13- Chemistry Resource Book- Industrial Chemistry & Enviornmental Pollution (Unit 14)- Sinhala.pdf", "රසායන විද්‍යාව සම්පත් පොත 14 ඒකක"),
    ("/pdffiles/other/sALOM Biology Practical Handbook.pdf", "අ.පො.ස. උසස් පෙළ ජීව විද්‍යාව ප්‍රායෝගික අත්පොත 2017"),
    ("/pdffiles/other/sALOM Physics - Practical HandBook.pdf", "අ.පො.ස. උසස් පෙළ භෞතික විද්‍යාව ප්‍රායෝගික අත්පොත 2017"),
    ("/pdffiles/other/sOMAL Chemistry Practical Hand book.pdf", "අ.පො.ස. උසස් පෙළ රසායන විද්‍යාව ප්‍රායෝගික අත්පොත 2017"),
    ("/pdffiles/other/sALOM Com Maths Statics -Book-1.pdf", "අ.පො.ස. උසස් පෙළ සංයුක්ත ගණිතය ස්ථිතිතය I අතිරේක කියවීම් පොත"),
    ("/pdffiles/other/sALOM Com Maths Statics -Book-II.pdf", "අ.පො.ස. උසස් පෙළ සංයුක්ත ගණිතය ස්ථිතිතය II අතිරේක කියවීම් පොත"),
    ("/pdffiles/other/sALOM Combine Maths Pactical Question.pdf", "අ.පො.ස. උසස් පෙළ සංයුක්ත ගණිතය පුහුණුවීමේ ප්‍රශ්නාවලිය"),
    ("/pdffiles/other/sALOM LogicResource.pdf", "අ.පො.ස. උසස් පෙළ තර්ක ශාස්ත්‍රය හා විද්‍යාත්මක ක්‍රමය අතිරේක කියවීම් පොත"),
    ("/pdffiles/other/sOMAL ICT Resource book.pdf", "අ.පො.ස. උසස් පෙළ තොරතුරු හා සන්නිවේදන තාක්ෂණය ICT සම්පත් පොත"),
    ("/pdffiles/other/sOM Gr6 Story Book.pdf", "6 ශ්‍රේණිය සිංහල දිවිය දිනන කතා"),
]

SINHALA_FLIPHTML5 = [
    ("https://online.fliphtml5.com/fpvjb/cwhd/", "12 ශ්‍රේණිය භෞතික විද්‍යාව සම්පත් පොත 1-2 ඒකක"),
    ("https://online.fliphtml5.com/fpvjb/dqka/", "12 ශ්‍රේණිය භෞතික විද්‍යාව සම්පත් පොත 3 ඒකකය"),
    ("https://online.fliphtml5.com/fpvjb/qmfw/", "12 ශ්‍රේණිය භෞතික විද්‍යාව සම්පත් පොත 4 ඒකකය"),
    ("https://online.fliphtml5.com/fpvjb/orhh/", "13 ශ්‍රේණිය භෞතික විද්‍යාව සම්පත් පොත 5-8 ඒකක"),
    ("https://online.fliphtml5.com/fpvjb/pbqm/", "13 ශ්‍රේණිය භෞතික විද්‍යාව සම්පත් පොත 9 ඒකකය"),
    ("https://online.fliphtml5.com/fpvjb/dpiu/", "13 ශ්‍රේණිය භෞතික විද්‍යාව සම්පත් පොත 10 ඒකකය"),
    ("https://online.fliphtml5.com/fpvjb/ktuf/", "13 ශ්‍රේණිය භෞතික විද්‍යාව සම්පත් පොත 11 ඒකකය"),
    ("https://online.fliphtml5.com/fpvjb/jlwv/?1657975273277", "12 ශ්‍රේණිය ජීව විද්‍යාව සම්පත් පොත"),
    ("https://online.fliphtml5.com/fpvjb/frvd/?1658170089253", "13 ශ්‍රේණිය ජීව විද්‍යාව සම්පත් පොත 5,6 ඒකක"),
    ("https://online.fliphtml5.com/fpvjb/uoza/?1658170188624", "13 ශ්‍රේණිය ජීව විද්‍යාව සම්පත් පොත 7,8 ඒකක"),
    ("https://online.fliphtml5.com/fpvjb/ndqc/?1658255859572", "13 ශ්‍රේණිය ජීව විද්‍යාව සම්පත් පොත 9,10 ඒකක"),
]

TAMIL_LINKS = [
    ("/pdffiles/other/biopraguta12.pdf", "G.C.E. A/L Practical Instructional Manual Biology Tamil"),
    ("/pdffiles/other/SBA_GCEOL.pdf", "SBA GCE O/L Classes 2015"),
    ("/pdffiles/other/talpim18.pdf", "Practical Instructional Manual Chemistry Tamil"),
    ("/pdffiles/other/talpim19.pdf", "Practical Instructional Manual Physics Tamil"),
    ("/pdffiles/other/resobk02.pdf", "A basic course G.C.E. A/L Mathematics Tamil"),
    ("/pdffiles/other/resobk02tml.pdf", "Geometry I Resource Book Tamil"),
    ("/pdffiles/other/t12oth79.pdf", "Agriculture Practical Activity Manual Gr-12 Tamil"),
    ("/pdffiles/other/t12oth82.pdf", "Hard Technology Reference book"),
    ("/pdffiles/other/t12oth85.pdf", "Home Economics Reference book"),
    ("/pdffiles/other/t12oth81.pdf", "விவசாய விஞ்ஞானம் மீட்டல் பயிற்சி"),
    ("/pdffiles/other/Tamil_Book.pdf", "Tamil Resource book Gr 12 and 13"),
    ("/pdffiles/other/tGr12OM BSTPracGuide.pdf", "Biosystems Technology Practical Activity Manual"),
    ("/pdffiles/other/t13oth80.pdf", "Bio Resource Technology Reference book"),
    ("/pdffiles/other/tGr12OM EngiTechPracGuide.pdf", "Grade 12 Engineering Technology Practical Activity Manual 2017"),
    ("/pdffiles/other/tGr13OM EngiTechPracGuide.pdf", "Grade 13 Engineering Technology Practical Activity Manual 2018"),
    ("/pdffiles/other/Tamil_Resource_book.pdf", "Tamil Language Resource Book 2017"),
    ("/pdffiles/other/TGr6WB_2NL.pdf", "Grade 6 Second Language Tamil Work Book"),
    ("/pdffiles/other/TGr10RB_2NL.pdf", "Grade 10 Second Language Tamil Resource Book"),
    ("/pdffiles/other/TGr12ResourceBook.pdf", "Grade 12 Tamil Resource Book"),
    ("/pdffiles/other/tAL_QuesBan SFT.pdf", "Science for Technology Reference Book"),
    ("/pdffiles/other/TEasy Maths 1- Numbers.pdf", "Easy Maths 1 Numbers"),
    ("/pdffiles/other/TEasy Maths 2- Measurement.pdf", "Easy Maths 2 Measurement"),
    ("/pdffiles/other/TEasy Maths 3- Algebra.pdf", "Easy Maths 3 Algebra"),
    ("/pdffiles/other/TEasy Maths 4- Geometry.pdf", "Easy Maths 4 Geometry"),
    ("/pdffiles/other/TEasy Maths 5- Statistics.pdf", "Easy Maths 5 Statistics"),
    ("/pdffiles/other/TEasy Maths 6- Sets & Probability.pdf", "Easy Maths 6 Sets and Probability"),
    ("/pdffiles/other/TNIE Reserch Report GR 9 Maths.pdf", "NIE Research Report GR 9 Maths"),
    ("/pdffiles/other/tOM AlgebraMaths.pdf", "Diagnostic Tests Algebra"),
    ("/pdffiles/other/tOM GeomMaths.pdf", "Diagnostic Tests Geometry"),
    ("/pdffiles/other/tOM  ProbabilityMaths.pdf", "Diagnostic Tests Probability"),
    ("/pdffiles/other/tOM  NumbersMaths.pdf", "Diagnostic Tests Numbers"),
    ("/pdffiles/other/tOM  MeasurMaths.pdf", "Diagnostic Tests Measurements"),
    ("/pdffiles/other/tALOM Agri Q Bank.pdf", "Agricultural Science Revision Exercises GCE A/L"),
    ("/pdffiles/other/tOM Geo01.pdf", "Geometry I Resource Book Tamil"),
    ("/pdffiles/other/tGr09OM MathsPracticing_Paper.pdf", "Grade 09 Maths Practicing Paper"),
    ("/pdffiles/other/tGr10OM MathsQuestion_Papers.pdf", "Grade 10 Maths Question Papers"),
    ("/pdffiles/other/tGr11OM MathsVibaga_Purva_Puhunu.pdf", "Grade 11 Maths Examinations Papers"),
    ("/pdffiles/other/tGr10OM ELC.pdf", "Mathematics Essential Learning Concepts"),
    ("/pdffiles/other/tALOM Agri PracGuide.pdf", "Agricultural Science Practical Guide"),
    ("/pdffiles/other/tALOM BST QuesB.pdf", "Biosystem Technology Question Book"),
    ("/pdffiles/other/tALOM SFT PracticalGuideNew.pdf", "AL Science for Technology Practical Guide"),
    ("/pdffiles/other/tGr12OM SFT ResourceBookNew.pdf", "Grade 12 Science for Technology Resource Book"),
    ("/pdffiles/other/tGr12OM BST PracticalGuideNew.pdf", "Grade 12 Biosystem Technology Practical Guide"),
    ("/pdffiles/other/tGr13OM BST PractacalGuideNew.pdf", "Grade 13 Biosystem Technology Practical Guide"),
    ("/pdffiles/other/tALOM PhysicsPracticalBook.pdf", "Grade 12 Physics Practical Book"),
    ("/pdffiles/other/tGr09OM Maths.pdf", "Grade 09 Mathematics"),
    ("/pdffiles/other/tGr12OM RBookHindu.pdf", "Grade 12 Hinduism Resource Book"),
    ("/pdffiles/other/tGr12OM RBookHinduCivil.pdf", "Grade 12 Hindu Civilization Resource Book"),
    ("/pdffiles/other/tGr06OM Bharata Reso.pdf", "Grade 06 Bharatha Natyam Resource Book"),
    ("/pdffiles/other/tGr07OM Bharata Reso.pdf", "Grade 07 Bharatha Natyam Resource Book"),
    ("/pdffiles/other/tGr08OM Bharata Reso.pdf", "Grade 08 Bharatha Natyam Resource Book"),
    ("/pdffiles/other/tGr09OM Bharata Reso.pdf", "Grade 09 Bharatha Natyam Resource Book"),
    ("/pdffiles/other/tGr10OM Bharata Reso.pdf", "Grade 10 Bharatha Natyam Resource Book"),
    ("/pdffiles/other/tGr11OM Bharata Reso.pdf", "Grade 11 Bharatha Natyam Resource Book"),
    ("/pdffiles/other/tGr12OM Bharata Reso.pdf", "Grade 12 Bharatha Natyam Resource Book"),
    ("/pdffiles/other/tGr13OM Bharata Reso.pdf", "Grade 13 Bharatha Natyam Resource Book"),
    ("/pdffiles/other/tGr09OM Maths Workbook.pdf", "Grade 09 Mathematics Workbook"),
    ("/pdffiles/Chemistry Resource Books/Grade12- Chemistry Resource Book- General & Inorganic Chemistry (Unit 1, 2, 3 & 6) Tamil.pdf", "Chemistry Resource Book Unit 1 2 3 6 Tamil"),
    ("/pdffiles/Chemistry Resource Books/Grade12- Chemistry Resource Book- Physical Chemistry - I (Unit 4 & 5) Tamil.pdf", "Chemistry Resource Book Unit 4 5 Tamil"),
    ("/pdffiles/Chemistry Resource Books/Grade12- Chemistry Resource Book- Organic Chemistry (Unit 7, 8, 9 & 10) Tamil.pdf", "Chemistry Resource Book Unit 7 8 9 10 Tamil"),
    ("/pdffiles/Chemistry Resource Books/Grade13- Chemistry Resource Book- Physical Chemistry- II (Unit 11,12 & 13) Tamil.pdf", "Chemistry Resource Book Unit 11 12 13 Tamil"),
    ("/pdffiles/Chemistry Resource Books/Grade13- Chemistry Resource Book- Industrial Chemistry (Unit 14) Tamil.pdf", "Chemistry Resource Book Unit 14 Tamil"),
    ("/pdffiles/other/tALOM Biology Practical Handbook.pdf", "G.C.E. A/L Biology Practical Handbook 2017"),
    ("/pdffiles/other/tALOM ChemistryPracticalGuide.pdf", "G.C.E. A/L Chemistry Practical Guide 2018"),
    ("/pdffiles/other/tALOM Com Maths Statics -Book-1.pdf", "Combined Mathematics GCE A/L Statics Additional Reading Book I"),
    ("/pdffiles/other/tALOM Com Maths Statics -Book-II.pdf", "Combined Mathematics GCE A/L Statics Additional Reading Book II"),
    ("/pdffiles/other/tALOM Combine Maths Pactical Question.pdf", "Combined Mathematics GCE A/L Practice Questions with Answers"),
    ("/pdffiles/other/tOLOM Tamillanguage&literature.pdf", "Tamil language and literature Sample Exam Question Papers"),
    ("/pdffiles/other/tOMAL ICT Resource book.pdf", "AL ICT Resource Book"),
    ("/pdffiles/other/tGr13OM TamilResourceBook.pdf", "Grade 13 Tamil Resource Book"),
]

TAMIL_FLIPHTML5 = [
    ("https://online.fliphtml5.com/fpvjb/vjsa/", "Grade 12 Physics Resource Book Unit 1-4"),
    ("https://online.fliphtml5.com/fpvjb/oykq/", "Grade 13 Physics Resource Book Unit 5-8"),
    ("https://online.fliphtml5.com/fpvjb/mitp/", "Grade 13 Physics Resource Book Unit 9"),
    ("https://online.fliphtml5.com/fpvjb/ysrk/", "Grade 13 Physics Resource Book Unit 10"),
    ("https://online.fliphtml5.com/fpvjb/sxko/", "Grade 13 Physics Resource Book Unit 11"),
    ("https://online.fliphtml5.com/fpvjb/aowj/?1657976212674", "Grade 12 Biology Resource Book"),
    ("https://online.fliphtml5.com/fpvjb/cudb/?1658256002581", "Grade 13 Biology Resource Book Unit 5,6"),
    ("https://online.fliphtml5.com/fpvjb/yxdj/?1658256153083", "Grade 13 Biology Resource Book Unit 7,8"),
    ("https://online.fliphtml5.com/fpvjb/vsnh/?1658256233995", "Grade 13 Biology Resource Book Unit 9,10"),
]

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger(__name__)

def clean(text: str) -> str:
    if not text:
        return ""
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", text)
    return text.strip()

def full_url(href: str) -> str:
    if href.startswith("http"):
        return href
    return urljoin(BASE_URL, href)

def url_to_id(url: str) -> str:
    return hashlib.md5(url.encode()).hexdigest()[:12]

def safe_get(url: str, timeout: int = 25) -> requests.Response | None:
    try:
        r = requests.get(url, headers={"User-Agent": "Mozilla/5.0 (compatible; NIE-EduBot/1.0; +https://nie.lk)"}, timeout=timeout)
        r.raise_for_status()
        return r
    except Exception as e:
        log.warning("GET failed: %s - %s", url[:80], e)
        return None

def chunk_text(text: str, chunk_size: int = 350, overlap: int = 50) -> list[str]:
    words = text.split()
    chunks, i = [], 0
    while i < len(words):
        chunk = " ".join(words[i : i + chunk_size])
        if len(chunk.strip()) > 80:
            chunks.append(chunk.strip())
        i += chunk_size - overlap
    return chunks

def make_qa(instruction: str, output: str, lang: str, source: str, subject: str = "education") -> dict:
    return {
        "instruction": clean(instruction),
        "input": "",
        "output": clean(output),
        "lang": lang,
        "subject": subject,
        "source": source,
    }

# ---------------------------------------------------------------------------
# PDF download and extract
# ---------------------------------------------------------------------------

def download_pdf(url: str) -> Path | None:
    PDF_CACHE.mkdir(parents=True, exist_ok=True)
    fid = url_to_id(url)
    ext = ".pdf" if ".pdf" in url.lower() else ".bin"
    local = PDF_CACHE / f"{fid}{ext}"
    if local.exists():
        return local
    r = safe_get(url)
    if not r or "pdf" not in r.headers.get("content-type", "").lower():
        return None
    local.write_bytes(r.content)
    log.info("Downloaded: %s", url.split("/")[-1][:50])
    return local

def extract_pdf_text(path: Path, max_pages: int = 80) -> str:
    if not HAS_PDF:
        return ""
    try:
        doc = fitz.open(str(path))
        parts = []
        for i in range(min(len(doc), max_pages)):
            page = doc.load_page(i)
            text = page.get_text()
            page = None
            if text.strip():
                parts.append(clean(text))
        doc.close()
        return "\n\n".join(parts)
    except Exception as e:
        log.warning("PDF extract failed %s: %s", path.name, e)
        return ""

# ---------------------------------------------------------------------------
# Dataset write and stats
# ---------------------------------------------------------------------------

def append_to_dataset(entry: dict) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(DATASET_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")

def process_pdf_url(href: str, title: str, lang: str) -> int:
    url = full_url(href)
    if "fliphtml5" in url:
        return 0
    local = download_pdf(url)
    if not local:
        return 0
    text = extract_pdf_text(local)
    if len(text) < 100:
        return 0
    count = 0
    for chunk in chunk_text(text, chunk_size=300, overlap=40):
        entry = make_qa(
            instruction=f"{title} - Explain or summarize this content.",
            output=chunk,
            lang=lang,
            source=url,
            subject="nie_education",
        )
        append_to_dataset(entry)
        count += 1
    return count

def run_fetch() -> None:
    if not HAS_PDF:
        log.error("PyMuPDF required. Run: pip install PyMuPDF")
        return
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    if DATASET_FILE.exists():
        DATASET_FILE.unlink()
    total = 0
    for href, title in ENGLISH_LINKS:
        n = process_pdf_url(href, title, "english")
        total += n
    for href, title in SINHALA_LINKS:
        n = process_pdf_url(href, title, "sinhala")
        total += n
    for href, title in TAMIL_LINKS:
        n = process_pdf_url(href, title, "tamil")
        total += n
    stats = compute_stats()
    STATS_FILE.write_text(json.dumps(stats, indent=2, ensure_ascii=False))
    log.info("Done. Total entries: %d. Output: %s", stats["total"], DATASET_FILE)

def compute_stats() -> dict:
    stats = {"total": 0, "by_lang": {}, "by_subject": {}, "sources": 0}
    if not DATASET_FILE.exists():
        return stats
    seen_sources = set()
    with open(DATASET_FILE, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                stats["total"] += 1
                stats["by_lang"][obj.get("lang", "unknown")] = stats["by_lang"].get(obj.get("lang"), 0) + 1
                stats["by_subject"][obj.get("subject", "unknown")] = stats["by_subject"].get(obj.get("subject"), 0) + 1
                seen_sources.add(obj.get("source", ""))
            except json.JSONDecodeError:
                continue
    stats["sources"] = len(seen_sources)
    return stats

def run_list() -> None:
    print("=== English PDFs (Grade 1 & 2 excluded) ===")
    for href, title in ENGLISH_LINKS:
        print(f"  {full_url(href)}")
        print(f"    -> {title[:70]}")
    print("\n=== Sinhala PDFs (Grade 1 & 2 excluded) ===")
    for href, title in SINHALA_LINKS:
        print(f"  {full_url(href)}")
        print(f"    -> {title[:70]}")
    print("\n=== Tamil PDFs ===")
    for href, title in TAMIL_LINKS:
        print(f"  {full_url(href)}")
        print(f"    -> {title[:70]}")
    print("\n=== FlipHTML5 (external; not downloaded by this script) ===")
    for url, title in ENGLISH_FLIPHTML5 + SINHALA_FLIPHTML5 + TAMIL_FLIPHTML5:
        print(f"  {url}  |  {title[:50]}")

def main() -> None:
    import argparse
    import sys
    import io
    # Ensure UTF-8 output on Windows for Sinhala/Tamil
    if sys.platform == "win32" and hasattr(sys.stdout, "buffer"):
        try:
            sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
        except Exception:
            pass
    p = argparse.ArgumentParser(description="NIE nie.lk scraper - no Grade 1 & 2")
    p.add_argument("--fetch", action="store_true", help="Download PDFs and build dataset")
    p.add_argument("--list", action="store_true", help="List all links")
    p.add_argument("--stats", action="store_true", help="Show dataset stats")
    args = p.parse_args()
    if args.fetch:
        run_fetch()
    elif args.list:
        run_list()
    elif args.stats:
        s = compute_stats()
        print(json.dumps(s, indent=2, ensure_ascii=False))
    else:
        p.print_help()

if __name__ == "__main__":
    main()
