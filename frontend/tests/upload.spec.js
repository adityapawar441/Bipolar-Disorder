import { test, expect } from '@playwright/test';
import { fileURLToPath } from 'node:url';
import { existsSync, readdirSync, readFileSync } from 'node:fs';
import { join } from 'node:path';

const example = fileURLToPath(new URL('../public/images/example-t1.png', import.meta.url));
const scoreFigure = page => page.getByRole('figure', { name: 'How the model assigned this scan' });
const predictRoute = '**/api/imaging/predict*';

async function sampleJpeg(page) {
  const base64 = await page.evaluate(async () => {
    const image = new Image();
    image.src = '/images/example-t1.png';
    await image.decode();
    const canvas = document.createElement('canvas');
    canvas.width = image.naturalWidth;
    canvas.height = image.naturalHeight;
    canvas.getContext('2d').drawImage(image, 0, 0);
    return canvas.toDataURL('image/jpeg', 0.85).split(',')[1];
  });
  return { name: 'axial.jpg', mimeType: 'image/jpeg', buffer: Buffer.from(base64, 'base64') };
}

async function sampleAnimation(locator, name) {
  return locator.evaluate(async (el, name) => {
    const animation = el.getAnimations().find(a => a.animationName === name);
    if (!animation) throw new Error('Missing animation ' + name);
    animation.pause();
    await animation.ready;
    const original = animation.currentTime;
    const { duration, delay } = animation.effect.getTiming();
    const samples = [0.001, 0.999].map(fraction => {
      animation.currentTime = delay + fraction * duration;
      const { x, y, width, height } = el.getBoundingClientRect();
      return { x, y, width, height, clip: getComputedStyle(el).clipPath };
    });
    animation.currentTime = original;
    animation.play();
    return samples;
  }, name);
}

async function holdNextPrediction(page, bytes = readFileSync(example)) {
  let markIntercepted, release, markDelivered;
  const intercepted = new Promise(resolve => { markIntercepted = resolve; });
  const hold = new Promise(resolve => { release = resolve; });
  const delivered = new Promise(resolve => { markDelivered = resolve; });
  await page.route(predictRoute, async route => {
    // Chromium can omit file-backed POST bodies from intercepted requests.
    const response = await route.fetch({ postData: bytes });
    markIntercepted(await response.json());
    await hold;
    try {
      expect(response.ok()).toBeTruthy();
      await route.fulfill({ response });
    } finally {
      markDelivered();
    }
  }, { times: 1 });
  return { intercepted, release, delivered };
}

test('scans the uploaded pixels, reveals the scored grid on the same plate, and replays locally', async ({ page }) => {
  await page.emulateMedia({ reducedMotion: 'no-preference' });
  let postCount = 0;
  page.on('request', request => {
    if (request.method() === 'POST' && new URL(request.url()).pathname.endsWith('/imaging/predict')) postCount++;
  });
  await page.goto('/#imaging');
  // A rotated version makes an accidental substitution of the built-in example visible.
  const source = await page.evaluate(async () => {
    const image = new Image();
    image.src = '/images/example-t1.png';
    await image.decode();
    const canvas = document.createElement('canvas');
    canvas.width = image.naturalHeight;
    canvas.height = image.naturalWidth;
    const ctx = canvas.getContext('2d');
    ctx.translate(canvas.width, 0);
    ctx.rotate(Math.PI / 2);
    ctx.drawImage(image, 0, 0);
    return canvas.toDataURL('image/png');
  });
  const bytes = Buffer.from(source.split(',')[1], 'base64');
  const held = await holdNextPrediction(page, bytes);
  await page.getByLabel('Choose or drop one file').setInputFiles({ name: 'rotated.png', mimeType: 'image/png', buffer: bytes });
  await page.getByRole('button', { name: 'Analyze scan' }).click();
  const panel = page.getByRole('region', { name: 'Scan analysis' });
  const stage = page.locator('.scan-stage');
  const uploaded = stage.getByRole('img', { name: 'Uploaded slice' });
  let sourceNode, stageNode, prediction;
  try {
    prediction = await held.intercepted;
    await expect(panel).toBeVisible();
    await expect(panel).toContainText(/sending scan|analyzing scan/i);
    await expect(scoreFigure(page)).toHaveCount(0);
    await expect(uploaded).toBeVisible();
    expect(await uploaded.evaluate(async image => {
      await image.decode();
      const canvas = document.createElement('canvas');
      canvas.width = image.naturalWidth;
      canvas.height = image.naturalHeight;
      canvas.getContext('2d').drawImage(image, 0, 0);
      return canvas.toDataURL('image/png');
    })).toBe(source);
    sourceNode = await uploaded.elementHandle();
    stageNode = await stage.elementHandle();
    const sweep = stage.locator('.scan-stage__line');
    await expect(sweep).toHaveCSS('animation-name', 'walkthrough-source-scan');
    await page.emulateMedia({ reducedMotion: 'reduce' });
    await expect(sweep).toHaveCSS('animation-name', 'none');
    await expect(panel).toContainText(/sending scan|analyzing scan/i);
    await page.emulateMedia({ reducedMotion: 'no-preference' });
  } finally {
    held.release();
  }
  const result = page.getByRole('region', { name: 'Research result' });
  await expect(scoreFigure(page)).toBeVisible();
  await expect(panel).toHaveCount(0);
  expect(await stage.evaluate((el, previous) => el === previous, stageNode)).toBe(true);
  expect(await uploaded.evaluate((el, previous) => el === previous, sourceNode)).toBe(true);
  const layersOverlap = await stage.evaluate(plate => {
    const source = plate.querySelector('img').getBoundingClientRect();
    const grid = plate.querySelector('.scan-stage__grid canvas').getBoundingClientRect();
    return Math.abs(source.x - grid.x) < 1 && Math.abs(source.y - grid.y) < 1
      && Math.abs(source.width - grid.width) < 1 && Math.abs(source.height - grid.height) < 1;
  });
  expect(layersOverlap).toBe(true);
  const replay = result.getByRole('button', { name: 'Replay walkthrough' });
  await expect(replay).toBeVisible();
  await expect(result).toHaveAttribute('data-phase', 'score');
  const pixels = await stage.locator('.scan-stage__grid canvas').evaluate(canvas => {
    const rgba = canvas.getContext('2d').getImageData(0, 0, canvas.width, canvas.height).data;
    return Array.from(rgba.filter((_, index) => index % 4 === 0));
  });
  expect(pixels).toEqual(prediction.input_grid.pixels.flat());
  await result.evaluate(el => Promise.all(el.getAnimations({ subtree: true })
    .filter(a => a.animationName?.startsWith('walkthrough-')).map(a => a.finished)));
  await replay.click();
  await expect(result).toHaveAttribute('data-phase', 'scan');
  const [lineStart, lineEnd] = await sampleAnimation(stage.locator('.scan-stage__line'), 'walkthrough-source-scan');
  const plate = await uploaded.boundingBox();
  expect(lineStart.x).toBeCloseTo(plate.x, 0);
  expect(lineStart.width).toBeCloseTo(plate.width, 0);
  expect(lineEnd.y - lineStart.y).toBeGreaterThan(plate.height * .75);
  await expect(result).toHaveAttribute('data-phase', 'grid');
  const [gridStart, gridEnd] = await sampleAnimation(stage.locator('.scan-stage__grid'), 'walkthrough-grid-reveal');
  expect(gridStart.clip).not.toBe(gridEnd.clip);
  await expect(result).toHaveAttribute('data-phase', 'score');
  const scale = await scoreFigure(page).locator('.scan-scale').boundingBox();
  const marker = scoreFigure(page).locator('.scan-score-marker');
  const [markerStart, markerEnd] = await sampleAnimation(marker, 'walkthrough-score-land');
  const position = rect => (rect.x + rect.width / 2 - scale.x) / scale.width;
  expect(position(markerStart)).toBeCloseTo(prediction.decision_threshold, 2);
  expect(position(markerEnd)).toBeCloseTo(prediction.model_score, 2);
  expect(postCount).toBe(1);
  await expect(scoreFigure(page)).toBeVisible();

  await page.getByRole('button', { name: 'Analyze scan' }).click();
  await expect(page.locator('.imaging-result')).toHaveAttribute('data-phase', 'scan');
  await expect(result).toHaveAttribute('data-phase', 'grid');
  await expect(result).toHaveAttribute('data-phase', 'score');
  expect(postCount).toBe(2);
});

test('discards a stale scan after a mode change or cancel and retries a rejected scan', async ({ page }) => {
  await page.goto('/#imaging');
  await page.getByLabel('Choose or drop one file').setInputFiles(example);
  const analyze = page.getByRole('button', { name: 'Analyze scan' });
  const panel = page.getByRole('region', { name: 'Scan analysis' });
  for (const action of ['change mode', 'cancel']) {
    const held = await holdNextPrediction(page);
    await analyze.click();
    try {
      await held.intercepted;
      await expect(panel).toBeVisible();
      if (action === 'change mode') {
        await page.getByRole('radio', { name: 'Higher sensitivity' }).check();
      } else {
        await page.getByRole('button', { name: 'Cancel analysis' }).click();
        await expect(analyze).toBeFocused();
      }
      await expect(panel).toHaveCount(0);
    } finally {
      held.release();
    }
    await held.delivered;
    await expect(analyze).toBeEnabled();
    await expect(scoreFigure(page)).toHaveCount(0);
    await expect(page.getByRole('alert')).toHaveCount(0);
  }
  await page.route(predictRoute, route => route.fulfill({
    status: 422, json: { detail: 'This image could not be decoded.' },
  }), { times: 1 });
  await analyze.click();
  await expect(page.getByRole('alert')).toContainText('could not be decoded');
  await expect(panel).toHaveCount(0);
  await expect(scoreFigure(page)).toHaveCount(0);
  await analyze.click();
  await expect(scoreFigure(page)).toBeVisible();
  await expect(page.getByRole('alert')).toHaveCount(0);
});

test('animates a JPEG with a fast response and recovers from an unsupported selection', async ({ page }) => {
  await page.goto('/#imaging');
  const analyze = page.getByRole('button', { name: 'Analyze scan' });
  const upload = page.getByLabel('Choose or drop one file');
  const result = page.getByRole('region', { name: 'Research result' });
  const figure = scoreFigure(page);
  await expect(page.getByRole('heading', { name: 'Independent cohort' })).toBeVisible();
  await expect(figure).toHaveCount(0);
  await expect(analyze).toBeDisabled();
  await expect(page.getByRole('radio', { name: 'Standard comparison' })).toBeChecked();
  await page.getByRole('radio', { name: 'Higher sensitivity' }).check();
  const jpeg = await sampleJpeg(page);
  await upload.setInputFiles(jpeg);
  const prediction = page.waitForResponse(r => new URL(r.url()).pathname.endsWith('/imaging/predict') && r.request().method() === 'POST');
  await analyze.click();
  const uploadPlate = page.locator('.imaging-result');
  await expect(uploadPlate).toHaveAttribute('data-phase', 'scan');
  const firstImage = await uploadPlate.locator('.scan-stage__source').elementHandle();
  const response = await prediction;
  expect(new URL(response.url()).searchParams.get('operating_point')).toBe('high_sensitivity');
  expect(response.ok()).toBeTruthy();
  const replay = await page.request.post(response.url(), { data: jpeg.buffer });
  const { decision_threshold: cutoff, model_score: score, input_grid: grid } = await replay.json();
  await expect(uploadPlate).toHaveAttribute('data-phase', 'grid');
  await expect(uploadPlate).toHaveAttribute('data-phase', 'score');
  expect(await uploadPlate.locator('.scan-stage__source').evaluate((img, first) => img === first, firstImage)).toBe(true);
  const expectedGroup = score >= cutoff ? 'Bipolar study group' : 'Control study group';
  await expect(result).toContainText(expectedGroup);
  await expect(figure.getByText('Scan score', { exact: true })).toBeVisible();
  await expect(figure.getByText('Decision cutoff', { exact: true })).toBeVisible();
  await expect(figure).toContainText(score.toFixed(3));
  await expect(figure).toContainText(cutoff.toFixed(3));
  const positions = await figure.locator('.scan-scale').evaluate(scale => {
    const style = getComputedStyle(scale);
    return ['--scan-score', '--decision-cutoff'].map(name => parseFloat(style.getPropertyValue(name)));
  });
  expect(positions[0]).toBeCloseTo(score * 100, 5);
  expect(positions[1]).toBeCloseTo(cutoff * 100, 5);
  const modelInput = result.getByRole('img', { name: 'Model input' });
  await expect(modelInput).toBeVisible();
  const renderedPixels = await modelInput.evaluate(canvas => {
    const pixels = canvas.getContext('2d').getImageData(0, 0, canvas.width, canvas.height).data;
    return Array.from(pixels.filter((_, index) => index % 4 === 0));
  });
  expect(renderedPixels).toEqual(grid.pixels.flat());
  const cohort = result.getByRole('figure', { name: 'How this mode performed' });
  await expect(cohort).toContainText(/independent/i);
  const reportResponse = await page.request.get(new URL('benchmark', response.url()).href);
  const { external_validation: independent, grmpy_validation: grmpy } = await reportResponse.json();
  const pennsylvania = page.getByRole('region', { name: 'Pennsylvania cohort results' });
  await expect(pennsylvania.getByRole('row', { name: /Standard, Volume/ })).toContainText(
    grmpy.standard.volume.correct + '/' + grmpy.standard.volume.total);
  const { tp, fp, tn } = independent.high_sensitivity.jpeg85.confusion;
  await expect(cohort).toContainText(`${tp} of ${independent.cohort.bipolar}`);
  await expect(cohort).toContainText(`${fp} of ${fp + tn}`);
  await page.getByRole('radio', { name: 'Standard comparison' }).check();
  await expect(figure).toHaveCount(0);
  await expect(cohort).toHaveCount(0);
  await expect(analyze).toBeEnabled();
  const standard = page.waitForResponse(r => new URL(r.url()).searchParams.get('operating_point') === 'standard' && r.request().method() === 'POST');
  await analyze.click();
  const standardResponse = await standard;
  expect(standardResponse.ok()).toBeTruthy();
  await expect(figure).toContainText((await standardResponse.json()).decision_threshold.toFixed(3));
  await upload.setInputFiles({ name: 'notes.txt', mimeType: 'text/plain', buffer: Buffer.from('notes') });
  await expect(page.getByRole('alert')).toContainText('PNG, JPEG or NIfTI');
  await expect(analyze).toBeDisabled();
  await expect(page.getByRole('heading', { name: 'Research result' })).toHaveCount(0);
  await expect(figure).toHaveCount(0);
  await page.getByRole('button', { name: 'Use example image' }).click();
  await expect(analyze).toBeEnabled();
  await analyze.click();
  await expect(figure).toBeVisible();
  await page.getByText('Single slice (PNG or JPEG)', { exact: true }).click();
  await expect(page.getByText('Balanced accuracy', { exact: true }).first()).toBeVisible();
  await expect(page.getByRole('rowheader', { name: 'Higher sensitivity, nested validation', exact: true })).toBeVisible();
});

test('explains a JPEG on a narrow screen even when the independent report is unavailable', async ({ page }) => {
  await page.setViewportSize({ width: 375, height: 812 });
  await page.emulateMedia({ reducedMotion: 'reduce' });
  await page.route('**/api/imaging/benchmark', route => route.fulfill({ status: 503, body: 'Unavailable' }));
  await page.goto('/#imaging');
  await page.getByLabel('Choose or drop one file').setInputFiles(await sampleJpeg(page));
  await page.getByRole('button', { name: 'Analyze scan' }).click();
  await expect(scoreFigure(page)).toBeVisible();
  await expect(page.getByRole('figure', { name: 'How this mode performed' })).toContainText(/original/i);
  await expect(page.getByRole('button', { name: 'Replay walkthrough' })).not.toBeVisible();
  const result = page.getByRole('region', { name: 'Research result' });
  await expect(result).toHaveAttribute('data-phase', 'score');
  await expect(result.getByRole('img', { name: 'Model input' })).toBeVisible();
  expect(await result.evaluate(el => el.getAnimations({ subtree: true })
    .some(a => a.animationName?.startsWith('walkthrough-') && a.playState === 'running'))).toBe(false);
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth)).toBeTruthy();
  await page.getByLabel('Choose or drop one file').setInputFiles(example);
  await expect(scoreFigure(page)).toHaveCount(0);
  await expect(page.getByRole('button', { name: 'Analyze scan' })).toBeEnabled();
});

test('accepts a native volume from the supplied collection', async ({ page }) => {
  const directory = fileURLToPath(new URL('../../mindscreen_imaging/mindscreen_imaging/raw/control/', import.meta.url));
  const sample = existsSync(directory) && readdirSync(directory).find((name) => name.endsWith('.nii.gz'));
  test.skip(!sample, 'Requires the separately supplied T1 collection.');
  await page.goto('/#imaging');
  await page.getByLabel('Choose or drop one file').setInputFiles(join(directory, sample));
  await page.getByRole('button', { name: 'Analyze scan' }).click();
  await expect(scoreFigure(page)).toBeVisible();
  await expect(scoreFigure(page)).toContainText('0.500');
  const modelInput = page.getByRole('img', { name: 'Model input' });
  await expect(modelInput).toBeVisible();
  await expect(modelInput).toHaveAccessibleDescription(/central axial slice.*32 × 32 × 32/i);
  await expect(page.locator('.scan-stage').getByRole('img', { name: 'Uploaded slice' })).toHaveCount(0);
});
