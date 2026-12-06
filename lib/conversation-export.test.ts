import { test } from 'node:test';
import assert from 'node:assert/strict';
import { conversationFilename, conversationMarkdown } from './conversation-export.ts';

test('a conversation becomes Markdown with its sources', () => {
  const markdown = conversationMarkdown(
    [
      { role: 'user', content: 'What was revenue?' },
      {
        role: 'assistant',
        content: 'Revenue was $5M. (Source: Cases/x.pdf)\n',
        sources: [
          { filename: 'Cases/x.pdf', score: 0.62, page_start: 3, page_end: 4 },
          { filename: 'Cases/x.pdf', score: 0.81, page_start: 3, page_end: 4 },
          { filename: 'Notes.docx', score: 0.4 },
        ],
      },
    ],
    'My Copilot',
    '6 December 2026, 14:05',
  );

  assert.equal(
    markdown,
    [
      '# My Copilot: conversation',
      '',
      'Saved 6 December 2026, 14:05',
      '',
      '## You',
      '',
      'What was revenue?',
      '',
      '## Copilot',
      '',
      'Revenue was $5M. (Source: Cases/x.pdf)',
      '',
      '**Sources used**',
      '',
      '- Cases/x.pdf, pp. 3-4 (81% relevance)',
      '- Notes.docx (40% relevance)',
      '',
    ].join('\n'),
  );
});

test('quiz passages are listed without a relevance', () => {
  const markdown = conversationMarkdown(
    [{ role: 'assistant', content: '1. Q?', sources: [{ filename: 'd.pptx', score: 0, page_start: 2 }] }],
    'C',
    'now',
  );

  assert.ok(markdown.includes('- d.pptx, slide 2\n'));
});

test('the file name carries the local date and time', () => {
  assert.equal(
    conversationFilename(new Date(2026, 11, 6, 9, 5)),
    'copilot-conversation-2026-12-06-0905.md',
  );
});
