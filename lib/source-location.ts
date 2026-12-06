/**
 * Where a passage sits in its document: "p. 3", "pp. 3-4", "slide 5", "slides 5-6", or
 * null when the document has no pages (Word, text) or was uploaded before page numbers
 * were kept. Matches source_location in serverless/backend/index.py, which labels the
 * passages the model reads.
 */
export function sourceLocation(
  filename: string,
  pageStart?: number | null,
  pageEnd?: number | null,
): string | null {
  if (!pageStart || pageStart < 1) return null;
  const end = pageEnd && pageEnd > pageStart ? pageEnd : pageStart;
  const isDeck = filename.toLowerCase().endsWith('.pptx');
  if (end === pageStart) return isDeck ? `slide ${pageStart}` : `p. ${pageStart}`;
  return isDeck ? `slides ${pageStart}-${end}` : `pp. ${pageStart}-${end}`;
}
