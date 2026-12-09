import { describe, expect, test } from 'vitest';

import { aboutHref } from '../src/about';

describe('aboutHref', () => {
  test.each([
    ['/', '/about/'],
    ['/dreamscapes/', '/dreamscapes/about/'],
    ['/dreamscapes', '/dreamscapes/about/'],
    ['./', './about/'],
  ])('base %s links to %s', (base, href) => {
    expect(aboutHref(base)).toBe(href);
  });
});
