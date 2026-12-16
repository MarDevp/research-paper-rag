# Design decisions

| Area | Decision | Alternative considered | Why |
|---|---|---|---|
| PDF extraction | PyMuPDF text blocks in native PDF order | Sorting blocks by (y, x) | Sorting interleaves the two columns of many papers; native order follows the reading order of LaTeX PDFs. |
| Hyphenation | Join `a-\nb` into `ab` when both letters are lowercase | Keep every hyphen | Fixes most line-break hyphenation; known limitation: real compounds split across lines (e.g. "state-of-\nthe-art") become "state-ofthe-art". |
| References | Cut the document at the "References"/"Bibliography" heading; keep the text before it on that page; ignore headings in the first 30% of pages | Drop whole pages from the heading onward | Keeps the conclusion text on the same page; the guard prevents false positives. Known limitation: appendices after references are dropped. |
| Empty pages | Skip them but keep original page numbers | Renumber pages | Page numbers must match the PDF for citations. |
