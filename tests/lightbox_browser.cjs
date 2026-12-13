/*
 * Browser coverage for the Streamlit lightbox.
 * From the project root, run `streamlit run app/app.py`, then in another shell:
 *   npm install --prefix artifacts/ui-checks/playwright --no-save playwright axe-core
 *   node tests/lightbox_browser.cjs --full
 * Set LIGHTBOX_URL for a different server or LIGHTBOX_CHROMIUM for a browser path.
 * Omit --full when the evaluation bundle contains only partial results.
 */
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const { createRequire } = require('node:module');

const root = path.resolve(__dirname, '..');
const output = path.join(root, 'artifacts', 'ui-checks');
const toolDirectory = path.join(output, 'playwright');
const requireTool = createRequire(path.join(toolDirectory, 'package.json'));
const { chromium } = requireTool('playwright');
const axe = requireTool('axe-core');
const origin = process.env.LIGHTBOX_URL || 'http://localhost:8501';
const full = process.argv.includes('--full');
const demos = {
  non_1: 'Non demented 1', non_2: 'Non demented 2',
  verymild_1: 'Very mild 1', verymild_2: 'Very mild 2',
  mild_1: 'Mild 1', mild_2: 'Mild 2', moderate_1: 'Moderate 1', moderate_2: 'Moderate 2',
};
const titles = {model1: 'Predict with Model A', model2: 'Predict with Model B', both: 'Predict with Both', compare: 'Compare Models'};
const mobile = {model1: 'Model A', model2: 'Model B', both: 'Both', compare: 'Compare'};
const findings = {full, widths: []};

async function assertLayout(page) {
  const tabs = page.locator('.st-key-desktop-nav a:visible, .st-key-mobile-nav a:visible');
  const rects = await tabs.evaluateAll(links => links.map(link => link.getBoundingClientRect().toJSON()));
  assert.equal(rects.length, 4);
  for (const [i, rect] of rects.entries()) {
    assert.ok(rect.top >= 0 && Math.abs(rect.top - rects[0].top) < 2 && rect.right <= page.viewportSize().width);
    assert.ok(rect.left >= (rects[i - 1]?.right ?? 0));
  }
  const widths = await page.evaluate(() => ({
    viewport: innerWidth, document: document.documentElement.scrollWidth,
    main: document.querySelector('[data-testid="stMain"]').scrollWidth,
  }));
  assert.equal(widths.viewport, widths.document, 'Document overflows horizontally');
  assert.equal(widths.viewport, widths.main, 'Main overflows horizontally');
  assert.equal(await page.locator('[data-testid=stException]').count(), 0, 'Streamlit reported an exception');
}

async function auditContrast(page) {
  await page.addScriptTag({content: axe.source});
  const violations = await page.evaluate(async () => {
    const results = await window.axe.run(document, {runOnly: ['color-contrast']});
    return results.violations.map(issue => ({ id: issue.id, nodes: issue.nodes.map(node => [node.target, node.failureSummary]) }));
  });
  return violations;
}

async function openTab(page, width, key) {
  const label = width > 880 ? titles[key] : mobile[key];
  await page.locator('.st-key-desktop-nav a:visible, .st-key-mobile-nav a:visible').getByText(label, {exact: true}).click();
  await page.getByRole('heading', {name: titles[key], exact: true}).waitFor({timeout: 45000});
}

async function waitForPrediction(page, tab) {
  await page.getByRole('heading', {name: tab === 'both' ? 'Test-set comparison' : 'Test-set report', exact: true}).waitFor({timeout: 45000});
  await page.getByText('Predicted stage', {exact: true}).first().waitFor({timeout: 45000});
  await page.waitForFunction(() => !document.querySelector('[data-stale=true]') && !!document.querySelector('[data-testid=stPlotlyChart] .main-svg'), undefined, {timeout: 45000});
  await assertLayout(page);
}

async function assertSample(page, demo) {
  await page.waitForURL(url => url.searchParams.get('sample') === demo, {timeout: 10000});
  await page.locator('figcaption').getByText(demos[demo], {exact: true}).waitFor();
}

async function inspectLens(page, tab, width) {
  const host = tab === 'both' ? '.st-key-panel-both-cam-model1' : '.st-key-panel-cam';
  const frame = page.frameLocator(`${host} iframe`);
  const canvas = frame.locator('canvas');
  await canvas.scrollIntoViewIfNeeded();
  await canvas.waitFor();
  await canvas.evaluate(node => document.fonts.ready);
  const slider = frame.getByRole('slider', { name: 'Opacity' });
  await slider.press('ArrowRight');
  await frame.locator('output').getByText('59%', {exact:true}).waitFor();
  const before = await canvas.evaluate(node => node.toDataURL());
  await canvas.press('ArrowRight');
  assert.notEqual(await canvas.evaluate(node => node.toDataURL()), before, `${tab} lens responds to the keyboard`);
  const rect = await canvas.boundingBox();
  await page.mouse.move(rect.x + rect.width * 0.45, rect.y + rect.height * 0.48);
  await page.mouse.down();
  await page.mouse.move(rect.x + rect.width * 0.66, rect.y + rect.height * 0.56, {steps: 4});
  await page.mouse.up();
  const checkbox = frame.getByRole('checkbox', { name: 'Lens' });
  await checkbox.uncheck();
  assert.equal(await checkbox.isChecked(), false);
  await checkbox.check();
  if (tab === 'both') {
    await page.getByAltText('Absolute difference between the two Grad-CAM maps').waitFor();
  }
  if (tab === 'model2') {
    await page.getByRole('heading', { name: 'Branch contributions' }).waitFor();
    if (!(await page.locator('.st-key-panel-branches [data-testid=stPlotlyChart]').count())) {
      await page.getByText('This checkpoint does not contain auxiliary branch heads.').waitFor();
    }
  }
  await page.screenshot({path: path.join(output, `${tab}_gradcam_${width}.png`), animations: 'disabled'});
}

async function screenshotAtTop(page, filename) {
  await page.evaluate(() => { document.querySelector('[data-testid=stMain]')?.scrollTo(0, 0); window.scrollTo(0, 0); });
  await page.screenshot({path: path.join(output, filename), animations: 'disabled'});
}

async function compareInteractions(page, width) {
  // The final demo leaves the dashboard open.
  await page.getByRole('heading', { name: 'Evaluation caveats' }).waitFor({timeout: 45000});
  await assertLayout(page);
  await screenshotAtTop(page, `compare_${width}.png`);
  const checks = [
    'Test-set performance', 'Confusion matrices', 'ROC and precisionÃ¢â‚¬â€œrecall', 'Overfitting and training history',
    'Calibration', 'Agreement and statistical significance', 'Misclassified scans', 'Efficiency frontier',
  ];
  for (const name of checks) await page.getByRole('heading', {name, exact:true}).waitFor();
  if (!full) return;
  const summary = JSON.parse(fs.readFileSync(path.join(root, 'outputs', 'metrics', 'summary.json'), 'utf8'));
  const live = await page.getByTestId('stMetricValue').first().innerText();
  assert.equal(live.trim(), `${(summary.results.test.model2.accuracy * 100).toFixed(1)}%`);
  await page.getByRole('button', {name: 'Normalised', exact: true}).click();
  await page.getByText('Percent of scans in each true stage.', {exact: false}).waitFor();
  await page.getByRole('combobox', {name: 'Class filter'}).click();
  await page.getByRole('option', {name: 'Moderate', exact: true}).click();
  await page.locator('.st-key-panel-compare-recall').getByText(/Moderate \(n=\d+/).waitFor();
  await page.getByRole('button', {name: 'PrecisionÃ¢â‚¬â€œrecall', exact: true}).click();
  await page.getByText('The macro curve averages precision', {exact: false}).waitFor();
  await page.getByRole('button', {name: 'Train', exact: true}).click();
  await page.getByText('Train split.', {exact: false}).first().waitFor();
  const download = page.waitForEvent('download');
  await page.getByRole('button', {name: 'Download metrics CSV'}).click();
  assert.equal((await download).suggestedFilename(), 'model_comparison_train.csv');
  await assertLayout(page);
}

(async () => {
  const chrome = 'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe';
  const executablePath = process.env.LIGHTBOX_CHROMIUM || (fs.existsSync(chrome) ? chrome : undefined);
  const browser = await chromium.launch({executablePath, headless: true});
  let activePage;
  try {
    for (const width of [1440, 390]) {
      const page = await browser.newPage({viewport: {width, height: width === 1440 ? 950 : 880}, reducedMotion: 'reduce', acceptDownloads: true});
      activePage = page;
      const errors = [];
      const external = [];
      const violationMap = {};
      page.on('console', msg => { if (msg.type() === 'error') errors.push(msg.text()); });
      page.on('pageerror', err => errors.push(err.message));
      page.on('response', response => { if (response.status() >= 400) errors.push(`${response.status()} ${response.url()}`); });
      await page.route('**/*', route => {
        const url = route.request().url();
        if (url.startsWith(origin) || url.startsWith('data:') || url.startsWith('blob:')) return route.continue();
        external.push(url);
        return route.abort();
      });
      await page.goto(origin);
      await page.getByRole('heading', {name: 'Load a scan to begin'}).waitFor();
      await page.getByText('educational project, not a diagnostic tool', {exact: true}).waitFor();
      await assertLayout(page);
      if (width === 1440) {
        for (const w of [1242, 880, 320, 1440]) {
          await page.setViewportSize({width: w, height: 950});
          await assertLayout(page);
        }
      }
      await screenshotAtTop(page, `empty_${width}.png`);
      let current = 'model1';
      const snapshots = [];
      for (const [demo, label] of Object.entries(demos)) {
        if (current !== 'model1') await openTab(page, width, 'model1');
        await page.getByRole('button', {name: label, exact: true}).click();
        for (const tab of ['model1', 'model2', 'both']) {
          if (tab !== 'model1') await openTab(page, width, tab);
          await assertSample(page, demo);
          await waitForPrediction(page, tab);
          snapshots.push({demo, tab, metrics: (await page.getByTestId('stMetricValue').allInnerTexts()).slice(0, tab === 'both' ? 8 : 3)});
          if (tab === 'both') {
            const [one, two, pair] = snapshots.slice(-3).map(item => item.metrics);
            assert.deepEqual([pair[0], pair[1], pair[4], pair[5]], [one[0], one[1], two[0], two[1]]);
          }
          if (demo === 'moderate_1') {
            await screenshotAtTop(page, `${tab}_${width}.png`);
            await inspectLens(page, tab, width);
            violationMap[tab] = await auditContrast(page);
          }
          current = tab;
        }
        await openTab(page, width, 'compare');
        await page.getByRole('heading', {name: 'Evaluation caveats'}).waitFor({timeout: 45000});
        await page.waitForURL(url => url.searchParams.get('sample') === demo);
        await assertLayout(page);
        assert.equal(await page.getByTestId('stSidebar').filter({visible: true}).count(), 0);
        current = 'compare';
        console.log(`Passed ${width}px ${demo} across all four views`);
      }
      if (full && width === 1440) await page.emulateMedia({reducedMotion: 'no-preference'});
      await compareInteractions(page, width);
      await page.emulateMedia({reducedMotion: 'reduce'});
      violationMap.compare = await auditContrast(page);
      await openTab(page, width, 'model1');
      await assertSample(page, 'moderate_2');
      await page.reload();
      await assertSample(page, 'moderate_2');
      await waitForPrediction(page, 'model1');
      await page.locator('input[type=file]').setInputFiles({name: 'invalid.png', mimeType:'image/png', buffer: Buffer.from('invalid image')});
      await page.getByText('This file could not be opened as a PNG or JPEG.', {exact:false}).waitFor();
      await assertSample(page, 'moderate_2');
      await page.locator('input[type=file]').setInputFiles(path.join(root, 'demo_images', 'mild_1.jpg'));
      await page.locator('figcaption').getByText('mild_1.jpg', {exact:true}).waitFor();
      await openTab(page, width, 'model2');
      await page.locator('figcaption').getByText('mild_1.jpg', {exact:true}).waitFor();
      await page.getByRole('button', {name:'Clear scan'}).click();
      await page.getByRole('heading', {name: 'Load a scan to begin'}).waitFor();
      await page.getByText('educational project, not a diagnostic tool', {exact: true}).waitFor();
      assert.equal(new URL(page.url()).searchParams.get('sample'), null);
      await assertLayout(page);
      findings.widths.push({width, snapshots, errors, external, contrast: violationMap});
      assert.deepEqual(external, [], 'App needs external resources');
      assert.deepEqual(errors, [], 'Console/page errors from in-app navigation');
      assert.ok(Object.values(violationMap).every(violations => violations.length === 0), 'Text colour contrast violations');
      await page.close();
    }
  } catch (error) {
    if (activePage) {
      await activePage.screenshot({path: path.join(output, 'browser-failure.png')});
      console.error('Active URL:', activePage.url());
    }
    throw error;
  } finally {
    fs.writeFileSync(path.join(output, 'browser-results.json'), JSON.stringify(findings, null, 2));
    await browser.close();
  }
})().catch(error => { console.error(error); process.exitCode = 1; });
