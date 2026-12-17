# Design decisions

| Area | Decision | Alternative considered | Why |
|---|---|---|---|
| PDF extraction | PyMuPDF text blocks in native PDF order | Sorting blocks by (y, x) | Sorting interleaves the two columns of many papers; native order follows the reading order of LaTeX PDFs. |
| Hyphenation | Join `a-\nb` into `ab` when both letters are lowercase | Keep every hyphen | Fixes most line-break hyphenation; known limitation: real compounds split across lines (e.g. "state-of-\nthe-art") become "state-ofthe-art". |
| References | Cut the document at the "References"/"Bibliography" heading; keep the text before it on that page (see the revised detection rule below) | Drop whole pages from the heading onward | Keeps the conclusion text on the same page. Known limitation: appendices after references are dropped. |
| Empty pages | Skip them but keep original page numbers | Renumber pages | Page numbers must match the PDF for citations. |
| References detection (revised) | Trust a "References"/"Bibliography" heading only if it is on page 3 or later AND at least 5 years (e.g. 2019) appear in the next ~3000 characters (or the next page's start). Cut the document there. | Ignore headings in the first 30% of pages (first version) | The 30% rule failed on papers with long appendices (Chain-of-Thought: 43 pages, references around page 10, so the real heading was ignored and ~30 appendix pages were indexed). The year check avoids false positives. Trade-off: appendices after the references are dropped; for CoT this removes pages of example prompts, which are noise for question answering. |
