/** The link's visible text, which is also its accessible name. */
export const ABOUT_LINK_TEXT = 'about';

/** Where the About page lives: about/index.html, built next to the site's own index.html. */
export function aboutHref(base: string): string {
  return `${base.endsWith('/') ? base : `${base}/`}about/`;
}

/**
 * The faint "about" link in the bottom-right corner, stacked just above the depth counter. It
 * has the morph switch's look (the counter's text, faded at rest, bright under the pointer) and
 * its padded 44 px target. A plain link, so it follows the switch in the tab order and opens the
 * page in the same tab; the browser's back button (or the page's own back link) returns to the
 * same scene and depth. It hides while a transition runs, so it never shows over one.
 */
export function createAboutLink(parent: HTMLElement, base: string): HTMLAnchorElement {
  const link = document.createElement('a');
  link.className = 'chrome about-link';
  link.href = aboutHref(base);
  link.textContent = ABOUT_LINK_TEXT;
  parent.append(link);
  return link;
}
