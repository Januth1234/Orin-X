"""
Sri Lanka Multi-Source Scraper - 100+ URLs
===========================================
News, government, Wikipedia, education, archives, and more.
Sinhala, Tamil, and English content for AI training.
"""

# Format: {"url", "name", "category", "lang"}
# category: news | gov | wiki | education | archive | social | other
# lang: sinhala | tamil | english | mixed

def _s(url: str, name: str, cat: str, lang: str) -> dict:
    return {"url": url, "name": name, "category": cat, "lang": lang}

SOURCES = [
    # ---- NEWS (Sinhala) ----
    _s("https://www.adaderana.lk", "Ada Derana", "news", "sinhala"),
    _s("https://www.hirunews.lk", "Hiru News", "news", "sinhala"),
    _s("https://www.lankadeepa.lk", "Lankadeepa", "news", "sinhala"),
    _s("https://www.divaina.com", "Divaina", "news", "sinhala"),
    _s("https://www.rivira.lk", "Rivira", "news", "sinhala"),
    _s("https://www.silumina.lk", "Silumina", "news", "sinhala"),
    _s("https://www.dinamina.lk", "Dinamina", "news", "sinhala"),
    _s("https://www.sarasaviya.lk", "Sarasaviya", "news", "sinhala"),
    _s("https://www.mawbima.lk", "Mawbima", "news", "sinhala"),
    _s("https://www.dailynews.lk", "Daily News", "news", "english"),
    # ---- NEWS (Tamil) ----
    ("https://www.virakesari.lk", "Virakesari", "news", "tamil"),
    ("https://www.uthayan.com.lk", "Uthayan", "news", "tamil"),
    ("https://www.thinakaran.lk", "Thinakaran", "news", "tamil"),
    ("https://www.puthiyathalaimurai.com", "Puthiya Thalaimurai", "news", "tamil"),
    ("https://www.dinamalar.com", "Dinamalar", "news", "tamil"),
    ("https://tamil.dailymirror.lk", "Tamil Mirror", "news", "tamil"),
    ("https://www.ibctamil.com", "IBC Tamil", "news", "tamil"),
    ("https://www.tamiltribune.com", "Tamil Tribune", "news", "tamil"),
    ("https://www.tamilnet.com", "TamilNet", "news", "tamil"),
    # ---- NEWS (English / Mixed) ----
    ("https://www.dailymirror.lk", "Daily Mirror", "news", "english"),
    ("https://www.island.lk", "The Island", "news", "english"),
    ("https://www.ceylontoday.lk", "Ceylon Today", "news", "english"),
    ("https://www.ft.lk", "Daily FT", "news", "english"),
    ("https://www.colombopage.com", "ColomboPage", "news", "english"),
    ("https://www.newsfirst.lk", "NewsFirst", "news", "english"),
    ("https://www.derana.lk", "Derana", "news", "mixed"),
    ("https://www.slbc.lk", "SLBC", "news", "mixed"),
    ("https://siyathatv.lk", "Siyatha TV", "news", "sinhala"),
    ("https://www.ceylontoday.lk/tamil", "Ceylon Today Tamil", "news", "tamil"),
    # ---- GOVERNMENT ----
    ("https://www.gov.lk", "Government of Sri Lanka", "gov", "mixed"),
    ("http://www.statistics.gov.lk", "Department of Census & Statistics", "gov", "mixed"),
    ("https://www.parliament.lk", "Parliament of Sri Lanka", "gov", "mixed"),
    ("http://www.archives.gov.lk", "National Archives of Sri Lanka", "gov", "mixed"),
    ("https://www.cbsl.gov.lk", "Central Bank of Sri Lanka", "gov", "mixed"),
    ("https://www.supremecourt.lk", "Supreme Court of Sri Lanka", "gov", "mixed"),
    ("https://www.lawnet.gov.lk", "Sri Lanka Law Reports", "gov", "english"),
    ("https://www.moe.gov.lk", "Ministry of Education", "gov", "mixed"),
    ("https://www.e-thaksalawa.moe.gov.lk", "E-Thaksalawa", "gov", "mixed"),
    ("https://www.natlib.lk", "National Library of Sri Lanka", "gov", "mixed"),
    ("https://www.documents.gov.lk", "Sri Lanka Government Press", "gov", "mixed"),
    ("https://www.slpi.lk", "Sri Lanka Press Institute", "gov", "english"),
    ("https://www.tn.gov.in", "Tamil Nadu Government", "gov", "tamil"),
    ("https://www.tn.gov.in/department/67", "Tamil Nadu Education Dept", "gov", "tamil"),
    ("https://www.tnarchives.tn.gov.in", "Tamil Nadu State Archives", "gov", "tamil"),
    ("https://www.indiagovt.nic.in", "India Government", "gov", "mixed"),
    # ---- WIKIMEDIA ----
    ("https://si.wikipedia.org", "Sinhala Wikipedia", "wiki", "sinhala"),
    ("https://ta.wikipedia.org", "Tamil Wikipedia", "wiki", "tamil"),
    ("https://si.wiktionary.org", "Wiktionary Sinhala", "wiki", "sinhala"),
    ("https://si.wikisource.org", "Wikisource Sinhala", "wiki", "sinhala"),
    ("https://si.wikibooks.org", "Wikibooks Sinhala", "wiki", "sinhala"),
    ("https://ta.wikibooks.org", "Wikibooks Tamil", "wiki", "tamil"),
    ("https://www.wikidata.org", "Wikidata", "wiki", "mixed"),
    ("https://commons.wikimedia.org", "Wikimedia Commons", "wiki", "mixed"),
    # ---- EDUCATION & ACADEMIC ----
    ("https://www.nie.lk", "National Institute of Education", "education", "mixed"),
    ("https://www.textbooksonline.tn.nic.in", "Tamil Nadu Textbook Corporation", "education", "tamil"),
    ("https://www.cmb.ac.lk", "University of Colombo", "education", "mixed"),
    ("https://www.ou.ac.lk", "Open University of Sri Lanka", "education", "mixed"),
    ("https://www.ugc.ac.lk", "University Grants Commission", "education", "mixed"),
    ("https://www.tamilvu.org", "Tamil Virtual Academy", "education", "tamil"),
    ("https://ir.kdu.ac.lk", "KDU Repository", "education", "mixed"),
    ("https://repository.rjt.ac.lk", "RJT Repository", "education", "mixed"),
    ("https://www.nile.lk", "National Institute of Language Education", "education", "mixed"),
    # ---- ARCHIVES & LITERATURE ----
    ("https://www.openstreetmap.org", "OpenStreetMap", "archive", "mixed"),
    ("https://archive.org", "Internet Archive", "archive", "mixed"),
    ("https://www.projectmadurai.org", "Project Madurai", "archive", "tamil"),
    ("https://www.gutenberg.org", "Project Gutenberg", "archive", "mixed"),
    ("https://www.hathitrust.org", "HathiTrust", "archive", "mixed"),
    ("https://www.dli.gov.in", "Digital Library of India", "archive", "tamil"),
    ("https://www.tamilheritage.org", "Tamil Heritage Foundation", "archive", "tamil"),
    ("https://www.tamilnation.org/literature/", "Tamil Nation Literature", "archive", "tamil"),
    ("https://www.thirukkural.org", "Thirukkural Online", "archive", "tamil"),
    ("https://www.projectmadurai.org/pm_etexts/utf8/pmuni0028.html", "Tholkappiyam Archive", "archive", "tamil"),
    ("https://sangamtamil.org", "Sangam Tamil", "archive", "tamil"),
    ("https://tamil.sangam.org", "Tamil Sangam", "archive", "tamil"),
    ("https://www.silvaleela.lk", "SilvaLeela", "archive", "sinhala"),
    ("https://www.sandesaya.org", "Sandesaya", "archive", "sinhala"),
    # ---- INTERNATIONAL NEWS (Sinhala/Tamil) ----
    ("https://www.bbc.com/sinhala", "BBC Sinhala", "news", "sinhala"),
    ("https://www.bbc.com/tamil", "BBC Tamil", "news", "tamil"),
    ("https://www.voanews.com/sinhala", "VOA Sinhala", "news", "sinhala"),
    ("https://www.voanews.com/tamil", "VOA Tamil", "news", "tamil"),
    ("https://www.aljazeera.com", "Al Jazeera", "news", "english"),
    ("https://www.thehindu.com", "The Hindu", "news", "english"),
    ("https://www.manoramaonline.com", "Manorama Online", "news", "tamil"),
    # ---- AGGREGATORS & COMMUNITY ----
    ("https://www.reddit.com/r/Sinhala", "Reddit r/Sinhala", "social", "sinhala"),
    ("https://www.reddit.com/r/tamil", "Reddit r/Tamil", "social", "tamil"),
    ("https://www.quora.com/topic/Sinhala-language", "Quora Sinhala", "social", "sinhala"),
    ("https://www.quora.com/topic/Tamil-language", "Quora Tamil", "social", "tamil"),
    ("https://www.tamilresources.org", "Tamil Internet Resources", "other", "tamil"),
    ("https://www.lankanewsweb.com", "Lankan News Web", "news", "mixed"),
]

# Optional: per-site content selectors (override auto-detection)
# Format: domain -> list of CSS selectors to try for main content
CONTENT_SELECTORS = {
    "adaderana.lk": ["article", ".article-content", ".story-content", ".content", ".post-body"],
    "hirunews.lk": ["article", ".article-body", ".content", ".story-content"],
    "lankadeepa.lk": ["article", ".article-content", ".content", ".post-body"],
    "divaina.com": ["article", ".article-body", ".content"],
    "dailynews.lk": ["article", ".article-content", ".content", ".story-body"],
    "dailymirror.lk": ["article", ".article-content", ".inner-content", ".story-content"],
    "island.lk": ["article", ".article-body", ".content", ".post-content"],
    "ceylontoday.lk": ["article", ".article-content", ".content"],
    "ft.lk": ["article", ".article-body", ".content", ".story-content"],
    "newsfirst.lk": ["article", ".article-content", ".content"],
    "virakesari.lk": ["article", ".article-body", ".content"],
    "gov.lk": [".content", "main", "article", "#content"],
    "parliament.lk": [".content", "main", "article"],
    "cbsl.gov.lk": [".content", "main", "article"],
    "moe.gov.lk": [".content", "main", "article"],
    "wikipedia.org": ["#mw-content-text", ".mw-parser-output"],
    "wikibooks.org": ["#mw-content-text", ".mw-parser-output"],
    "wikisource.org": ["#mw-content-text", ".mw-parser-output"],
    "wiktionary.org": ["#mw-content-text", ".mw-parser-output"],
}
