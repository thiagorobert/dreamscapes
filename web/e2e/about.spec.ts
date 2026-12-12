// The faint "about" link in the bottom-right corner and the static About page it opens.

import { expect, test, type Locator, type Page } from '@playwright/test';

import { ABOUT_LINK_TEXT } from '../src/about';
import { MORPH_TOGGLE_LABEL } from '../src/preference';
import {
  CONTINUE_LABEL,
  WITHOUT_MORPHS,
  advance,
  hashPattern,
  hotspotCentre,
  manifest,
  open,
  press,
  sceneById,
  skipIntro,
  start,
} from './helpers';

/** The path the site is served from, as playwright.config.ts sets it. */
const base = process.env.GITHUB_PAGES === '1' ? '/dreamscapes/' : '/';

function aboutLink(page: Page): Locator {
  return page.getByRole('link', { name: ABOUT_LINK_TEXT, exact: true });
}

test.describe('the about link', () => {
  test.beforeEach(async ({ page }) => {
    await skipIntro(page);
  });

  test('sits in the bottom-right corner, above the counter, with the switch look', async ({
    page,
    viewport,
  }) => {
    await open(page, WITHOUT_MORPHS);
    const link = aboutLink(page);
    await expect(link).toBeVisible();
    await expect(link).toHaveAttribute('href', `${base}about/`);

    const box = await link.boundingBox();
    const counter = await page.locator('.depth').boundingBox();
    const width = viewport?.width ?? 0;
    const height = viewport?.height ?? 0;
    if (!box || !counter) {
      throw new Error('The link or the counter is not laid out');
    }
    // A finger-sized target, inside the window, in its bottom-right quarter.
    expect(box.height).toBeGreaterThanOrEqual(44);
    expect(box.x + box.width).toBeLessThanOrEqual(width);
    expect(box.y + box.height).toBeLessThanOrEqual(height);
    expect(box.x).toBeGreaterThan(width / 2);
    expect(box.y).toBeGreaterThan(height / 2);
    // Its text sits on the line above the counter, right-aligned with it.
    const text = await page.evaluate(() => {
      const element = document.querySelector('.about-link');
      const range = document.createRange();
      if (element) {
        range.selectNodeContents(element);
      }
      const { bottom, right } = range.getBoundingClientRect();
      return { bottom, right };
    });
    expect(text.bottom).toBeLessThanOrEqual(counter.y);
    expect(text.right).toBeCloseTo(counter.x + counter.width, 0);

    const looks = await page.evaluate(() => {
      const style = (selector: string): string[] => {
        const element = document.querySelector(selector);
        if (!element) {
          return [];
        }
        const { fontSize, letterSpacing, fontFamily, color, textDecorationLine } =
          getComputedStyle(element);
        return [fontSize, letterSpacing, fontFamily, color, textDecorationLine];
      };
      return { link: style('.about-link'), toggle: style('.morph-toggle') };
    });
    expect(looks.link).toEqual(looks.toggle);
    // Faded like the switch once it has rested, fully visible under the pointer.
    await expect(link).toHaveCSS('opacity', '0.4', { timeout: 6000 });
    await link.hover();
    await expect(link).toHaveCSS('opacity', '1');
  });

  test('never covers any scene’s bridge object', async ({ page }) => {
    for (const scene of manifest.scenes) {
      await open(page, `${WITHOUT_MORPHS}#/${scene.id}`);
      await expect(page.locator('#app')).toHaveAttribute('data-scene', scene.id);
      // Hide the link and hit-test every few pixels of its padded target: whatever is under it
      // there must not be the object's outline or its touch margin.
      const overlaps = await page.evaluate(() => {
        const link = document.querySelector<HTMLElement>('.about-link');
        if (!link) {
          throw new Error('No about link');
        }
        const box = link.getBoundingClientRect();
        link.style.visibility = 'hidden';
        const hits: string[] = [];
        for (let x = box.left; x <= box.right; x += 3) {
          for (let y = box.top; y <= box.bottom; y += 3) {
            if (document.elementFromPoint(x, y)?.closest('.hotspot')) {
              hits.push(`${String(Math.round(x))},${String(Math.round(y))}`);
            }
          }
        }
        link.style.visibility = '';
        return hits;
      });
      expect(overlaps, `the link covers ${scene.id}'s object`).toEqual([]);
      // And the object's centre still takes the click.
      const centre = await hotspotCentre(page);
      const hit = await page.evaluate(
        ({ x, y }) => document.elementFromPoint(x, y)?.closest('.hotspot') !== null,
        centre,
      );
      expect(hit).toBe(true);
    }
  });

  test('is hidden while a transition runs', async ({ page, hasTouch }) => {
    await open(page, WITHOUT_MORPHS);
    await press(page, hasTouch, await hotspotCentre(page));
    await expect(page.locator('#app')).toHaveAttribute('data-busy', 'true');
    await expect(aboutLink(page)).toBeHidden();
    await expect(page).toHaveURL(hashPattern(start.next));
    await expect(page.locator('#app')).toHaveAttribute('data-busy', 'false');
    await expect(aboutLink(page)).toBeVisible();
  });

  test('Tab reaches it after the Continue button and the switch', async ({ page }) => {
    await open(page, WITHOUT_MORPHS);
    await page.keyboard.press('Tab');
    await expect(page.getByRole('button', { name: CONTINUE_LABEL })).toBeFocused();
    await page.keyboard.press('Tab');
    await expect(page.getByRole('button', { name: MORPH_TOGGLE_LABEL })).toBeFocused();
    await page.keyboard.press('Tab');
    await expect(aboutLink(page)).toBeFocused();
  });

  for (const [name, testId] of [
    ['back link', 'about-back-link'],
    ['link at the bottom', 'about-dream-link'],
  ] as const) {
    test(`opens the About page, and its ${name} returns to the same scene and depth`, async ({
      page,
      hasTouch,
    }) => {
      await open(page, WITHOUT_MORPHS);
      await advance(page, hasTouch);
      await expect(page.locator('.depth')).toHaveText('dream 2');

      await (hasTouch ? aboutLink(page).tap() : aboutLink(page).click());
      await expect(page).toHaveURL(new RegExp(`${base}about/$`));
      await expect(page.getByRole('heading', { name: 'About Dreamscapes' })).toBeVisible();
      // Opening it is not a miss and does not move the dream on.
      expect(new URL(page.url()).pathname).toBe(`${base}about/`);

      await page.getByTestId(testId).click();
      await expect(page).toHaveURL(hashPattern(start.next));
      await expect(page.locator('#app')).toHaveAttribute('data-scene', sceneById(start.next).id);
      await expect(page.locator('.depth')).toHaveText('dream 2');
    });
  }

  test.describe('with reduced motion', () => {
    test.use({ reducedMotion: 'reduce' });

    test('rests faded from the start', async ({ page }) => {
      await open(page, WITHOUT_MORPHS);
      await expect(aboutLink(page)).toHaveCSS('opacity', '0.4');
      await expect(aboutLink(page)).toHaveCSS('animation-name', 'none');
    });
  });
});

test.describe('the About page', () => {
  test('loads under the base path with no outside requests or errors', async ({ page }) => {
    const errors: string[] = [];
    const requests: string[] = [];
    page.on('console', (message) => {
      if (message.type() === 'error') {
        errors.push(message.text());
      }
    });
    page.on('pageerror', (error) => errors.push(error.message));
    page.on('request', (request) => requests.push(request.url()));

    const response = await page.goto('./about/');
    expect(response?.status()).toBe(200);
    expect(new URL(page.url()).pathname).toBe(`${base}about/`);
    await expect(page).toHaveTitle('About · Dreamscapes');
    await expect(page.getByRole('heading', { name: 'About Dreamscapes' })).toBeVisible();
    await expect(page.getByText('Each scene hides one object that takes you')).toBeVisible();
    await expect(page.getByText('— Thiago · one of a few things')).toBeVisible();

    // Everything it needs is inline: the only request is the page itself.
    const origin = new URL(page.url()).origin;
    expect(requests.filter((url) => !url.startsWith('data:'))).toEqual([page.url()]);
    expect(requests.every((url) => url.startsWith('data:') || url.startsWith(origin))).toBe(true);
    expect(errors).toEqual([]);
  });

  for (const [name, testId, text] of [
    ['back link', 'about-back-link', '← Back to the dream'],
    ['link at the bottom', 'about-dream-link', 'Enter the dream →'],
  ] as const) {
    test(`opened directly, its ${name} goes to the dream under the base path`, async ({ page }) => {
      await skipIntro(page);
      await page.goto('./about/');
      const link = page.getByTestId(testId);
      await expect(link).toHaveText(text);
      await link.click();
      await expect(page).toHaveURL(new RegExp(`${base}#/${start.id}$`));
      await expect(page.locator('#app')).toHaveAttribute('data-scene', start.id);
    });

    // Opened from the dream in a new tab (Cmd-click, "Open in new tab"), the tab's history starts
    // at the About page. After a trip to Source and back there is a forward entry but nothing to
    // go back to, so the link must not swallow the click.
    test(`opened from the dream in a new tab, its ${name} still works after Source and back`, async ({
      page,
    }) => {
      await skipIntro(page);
      await page
        .context()
        .route('https://github.com/**', (route) =>
          route.fulfill({ contentType: 'text/html', body: '<title>Source</title>' }),
        );
      await open(page, WITHOUT_MORPHS);
      const opening = page.context().waitForEvent('page');
      await page.evaluate(() => {
        window.open(document.querySelector<HTMLAnchorElement>('.about-link')?.href);
      });
      const tab = await opening;
      await expect(tab).toHaveURL(new RegExp(`${base}about/$`));
      expect(
        await tab.evaluate(() => [history.length, new URL(document.referrer).pathname]),
      ).toEqual([1, base]);

      await tab.getByRole('link', { name: 'Source', exact: true }).click();
      await expect(tab).toHaveURL('https://github.com/thiagorobert/dreamscapes');
      await tab.goBack();
      await expect(tab).toHaveURL(new RegExp(`${base}about/$`));

      await tab.getByTestId(testId).click();
      await expect(tab).toHaveURL(new RegExp(`${base}#/${start.id}$`));
      await expect(tab.locator('#app')).toHaveAttribute('data-scene', start.id);
    });
  }

  test('coming from the dream, a modified click on a dream link opens a new tab', async ({
    page,
    hasTouch,
  }) => {
    test.skip(hasTouch, 'A phone has no modifier keys.');
    await skipIntro(page);
    await open(page, WITHOUT_MORPHS);
    await aboutLink(page).click();
    await expect(page).toHaveURL(new RegExp(`${base}about/$`));

    const opened = page.context().waitForEvent('page');
    await page.getByTestId('about-dream-link').click({ modifiers: ['ControlOrMeta'] });
    await opened;
    await expect(page).toHaveURL(new RegExp(`${base}about/$`));
  });

  test('ends with a links row: back into the dream, and the source on GitHub', async ({ page }) => {
    await page.goto('./about/');
    await expect(page.locator('.links a')).toHaveText(['Enter the dream →', 'Source']);
    await expect(page.getByTestId('about-dream-link')).toHaveAttribute('href', '../');
    await expect(page.getByRole('link', { name: 'Source', exact: true })).toHaveAttribute(
      'href',
      'https://github.com/thiagorobert/dreamscapes',
    );
  });

  for (const scheme of ['light', 'dark'] as const) {
    test(`fits a ${scheme} scheme`, async ({ page }) => {
      await page.emulateMedia({ colorScheme: scheme });
      await page.goto('./about/');
      const background = await page.evaluate(() => getComputedStyle(document.body).backgroundColor);
      expect(background).toBe(scheme === 'light' ? 'rgb(247, 245, 242)' : 'rgb(26, 34, 48)');
      const width = await page.locator('main').evaluate((main) => main.clientWidth);
      expect(width).toBeLessThanOrEqual(38 * 16);
    });
  }
});
