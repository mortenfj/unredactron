"""Native-resolution ingestion of scanned/redacted PDFs (roadmap 0.2).

Never rasterizes: each page's embedded image is extracted byte-exact, and the
invisible OCR text layer is mapped into that image's pixel grid.
"""

PIPELINE_VERSION = 4  # 4: bars measured on the opened core, rescue of hidden bars
