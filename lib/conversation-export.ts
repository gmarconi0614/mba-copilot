import { sourceLocation } from './source-location.ts';

/** The parts of a chat message a saved conversation uses (see Message in app/types.ts). */
export interface ExportMessage {
  role: 'user' | 'assistant';
  content: string;
  sources?: {
    filename: string;
    score: number;
    page_start?: number | null;
    page_end?: number | null;
  }[];
}

/**
 * A conversation as a Markdown file: each turn under a heading, and after each answer the
 * documents it drew on, with pages and relevance. A source listed twice (two passages from
 * the same pages) is listed once, with its best relevance.
 */
export function conversationMarkdown(
  messages: ExportMessage[],
  title: string,
  savedAt: string,
): string {
  const lines = [`# ${title}: conversation`, '', `Saved ${savedAt}`];
  for (const message of messages) {
    lines.push('', message.role === 'user' ? '## You' : '## Copilot', '', message.content.trim());

    const best = new Map<string, number>();
    for (const source of message.sources ?? []) {
      const location = sourceLocation(source.filename, source.page_start, source.page_end);
      const label = location ? `${source.filename}, ${location}` : source.filename;
      best.set(label, Math.max(best.get(label) ?? 0, source.score));
    }
    if (best.size > 0) {
      lines.push('', '**Sources used**', '');
      for (const [label, score] of best) {
        // Quiz passages are a sample, not a search, so they have no relevance to show.
        lines.push(score > 0 ? `- ${label} (${Math.round(score * 100)}% relevance)` : `- ${label}`);
      }
    }
  }
  return lines.join('\n') + '\n';
}

/** The saved file's name, from the local date and time: copilot-conversation-2026-12-06-1405.md */
export function conversationFilename(when: Date): string {
  const two = (n: number) => String(n).padStart(2, '0');
  const date = `${when.getFullYear()}-${two(when.getMonth() + 1)}-${two(when.getDate())}`;
  return `copilot-conversation-${date}-${two(when.getHours())}${two(when.getMinutes())}.md`;
}
